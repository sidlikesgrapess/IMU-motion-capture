package org.mocap.headcap.face

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageFormat
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.media.ImageReader
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.util.Log
import android.util.Size
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker
import org.mocap.headcap.Stats
import org.mocap.headcap.proto.ArkitBlendshapes
import org.mocap.headcap.proto.Hcap

/**
 * EXPERIMENTAL (default OFF): face blendshapes from the FRONT camera via MediaPipe Face Landmarker
 * (tasks-vision, outputFaceBlendshapes) while ARCore owns the rear camera.
 *
 * - Front camera opened with Camera2 at a small YUV size (≈320x240..640x480), converted + rotated upright in one pass,
 *   Face Landmarker in VIDEO mode on the camera handler thread.
 * - MediaPipe's 52 + "_neutral" categories are mapped BY NAME into the SPEC's ARKit order.
 * - Failure handling: model missing, no front camera, camera open error / disconnect (typical when the device cannot run
 *   front + rear concurrently), or ARCore losing its camera (detected by ArEngine) → this source stops and the HCAP
 *   flags fall back to 0 with zero blendshapes. Tracking/streaming is never affected beyond a short ARCore restart.
 *
 * NOTE: with the SPEC's chest mount the front camera faces the dancer's sternum, so this is only meaningful if the
 * Android phone is mounted on a helmet boom (like the iPhone). See README / docs/notes/android.md.
 */
class MediaPipeFaceSource(
    private val context: Context,
    private val stats: Stats,
    private val arCameraId: String?,
) : BlendshapeProvider {
    companion object {
        private const val TAG = "FaceSource"
        const val MODEL_ASSET = "face_landmarker.task"
        private const val MAX_AGE_NS = 200_000_000L
    }

    private val lock = Any()
    private val latest = FloatArray(Hcap.N_BLEND)
    private var latestNs = 0L
    private var latestFace = false
    @Volatile private var stopped = false

    /** false once stopped (by the user or by a failure). */
    val isActive: Boolean get() = !stopped

    private var thread: HandlerThread? = null
    private var handler: Handler? = null
    private var device: CameraDevice? = null
    private var captureSession: CameraCaptureSession? = null
    private var reader: ImageReader? = null
    private var landmarker: FaceLandmarker? = null
    private var argb: IntArray? = null
    private var bitmap: Bitmap? = null
    private var rotation = 0
    private var lastTsMs = 0L

    /** @return false (with stats.faceStatus explaining why) if the feature cannot run on this device/config. */
    @SuppressLint("MissingPermission") // CAMERA is granted before streaming can start
    fun start(): Boolean {
        try {
            val assets = context.assets.list("")?.toList() ?: emptyList()
            if (MODEL_ASSET !in assets) {
                stats.faceStatus = "off: model missing — put $MODEL_ASSET into app/src/main/assets (README)"
                return false
            }
            val cm = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
            val frontId = cm.cameraIdList.firstOrNull {
                cm.getCameraCharacteristics(it).get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_FRONT
            }
            if (frontId == null) {
                stats.faceStatus = "off: no front camera"
                return false
            }
            var concurrency = "unknown (API < 30)"
            if (Build.VERSION.SDK_INT >= 30) {
                val combos = cm.concurrentCameraIds
                val ok = combos.any { it.contains(frontId) && (arCameraId == null || it.contains(arCameraId)) }
                concurrency = if (ok) "listed" else "NOT listed (trying anyway)"
            }
            val ch = cm.getCameraCharacteristics(frontId)
            rotation = ((ch.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 270) % 360 + 360) % 360
            val map = ch.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
            val sizes = map?.getOutputSizes(ImageFormat.YUV_420_888) ?: emptyArray()
            val size = sizes.filter { it.width >= 320 && it.height >= 240 && it.width <= 640 }
                .minByOrNull { it.width * it.height } ?: Size(640, 480)

            val base = BaseOptions.builder().setModelAssetPath(MODEL_ASSET).setDelegate(Delegate.CPU).build()
            val opts = FaceLandmarker.FaceLandmarkerOptions.builder()
                .setBaseOptions(base)
                .setRunningMode(RunningMode.VIDEO)
                .setNumFaces(1)
                .setOutputFaceBlendshapes(true)
                .build()
            landmarker = FaceLandmarker.createFromOptions(context, opts)

            val ow = YuvToArgb.outWidth(size.width, size.height, rotation)
            val oh = YuvToArgb.outHeight(size.width, size.height, rotation)
            argb = IntArray(size.width * size.height)
            bitmap = Bitmap.createBitmap(ow, oh, Bitmap.Config.ARGB_8888)

            val t = HandlerThread("face-cam").also { it.start() }
            thread = t
            val h = Handler(t.looper)
            handler = h
            val r = ImageReader.newInstance(size.width, size.height, ImageFormat.YUV_420_888, 2)
            reader = r
            r.setOnImageAvailableListener({ onImage(it) }, h)
            stats.faceStatus = "opening front camera $frontId ${size.width}x${size.height}, concurrency $concurrency"
            cm.openCamera(frontId, object : CameraDevice.StateCallback() {
                override fun onOpened(cd: CameraDevice) {
                    if (stopped) {
                        cd.close()
                        return
                    }
                    device = cd
                    createSession(cd, r, h)
                }

                override fun onDisconnected(cd: CameraDevice) {
                    failAndStop("front camera disconnected (probably taken by ARCore / not concurrent-capable)")
                }

                override fun onError(cd: CameraDevice, error: Int) {
                    failAndStop("front camera error $error (concurrent front+rear likely unsupported)")
                }
            }, h)
            return true
        } catch (e: Throwable) {
            Log.e(TAG, "start failed", e)
            stats.faceStatus = "off: ${e.javaClass.simpleName}: ${e.message}"
            stop()
            return false
        }
    }

    @Suppress("DEPRECATION") // createCaptureSession(List<Surface>, …) is fine for minSdk 26
    private fun createSession(cd: CameraDevice, r: ImageReader, h: Handler) {
        try {
            cd.createCaptureSession(listOf(r.surface), object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(s: CameraCaptureSession) {
                    if (stopped) {
                        s.close()
                        return
                    }
                    captureSession = s
                    val req = cd.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply { addTarget(r.surface) }
                    s.setRepeatingRequest(req.build(), null, h)
                    stats.faceStatus = "running"
                }

                override fun onConfigureFailed(s: CameraCaptureSession) {
                    failAndStop("front camera session configuration failed")
                }
            }, h)
        } catch (e: Exception) {
            failAndStop("front camera session: ${e.message}")
        }
    }

    private fun onImage(r: ImageReader) {
        val img = r.acquireLatestImage() ?: return
        try {
            if (stopped) return
            val lm = landmarker ?: return
            val px = argb ?: return
            val bmp = bitmap ?: return
            val p = img.planes
            YuvToArgb.convert(
                p[0].buffer, p[1].buffer, p[2].buffer, img.width, img.height,
                p[0].rowStride, p[1].rowStride, p[1].pixelStride, rotation, px,
            )
            bmp.setPixels(px, 0, bmp.width, 0, 0, bmp.width, bmp.height)
            val tsMs = maxOf(lastTsMs + 1, img.timestamp / 1_000_000L)
            lastTsMs = tsMs
            val result = lm.detectForVideo(BitmapImageBuilder(bmp).build(), tsMs)
            val now = SystemClock.elapsedRealtimeNanos()
            val faces = result.faceBlendshapes()
            synchronized(lock) {
                if (faces.isPresent && faces.get().isNotEmpty()) {
                    val cats = faces.get()[0]
                    ArkitBlendshapes.mapByName(latest, cats.size, { cats[it].categoryName() }, { cats[it].score() })
                    latestFace = true
                } else {
                    latestFace = false
                }
                latestNs = now
            }
            stats.faceFrames++
        } catch (e: Throwable) {
            Log.e(TAG, "face frame failed", e)
            failAndStop("inference error: ${e.javaClass.simpleName}")
        } finally {
            img.close()
        }
    }

    override fun copyLatest(out: FloatArray, nowBootNs: Long): Int {
        if (stopped) return 0
        synchronized(lock) {
            if (!latestFace || nowBootNs - latestNs > MAX_AGE_NS) return 0
            System.arraycopy(latest, 0, out, 0, Hcap.N_BLEND)
        }
        return Hcap.FLAG_FACE_TRACKED or Hcap.FLAG_BLENDSHAPES_VALID
    }

    private fun failAndStop(msg: String) {
        Log.w(TAG, msg)
        stats.faceStatus = "off: $msg"
        stop()
    }

    @Synchronized
    override fun stop() {
        stopped = true
        try { captureSession?.close() } catch (_: Exception) {}
        captureSession = null
        try { device?.close() } catch (_: Exception) {}
        device = null
        try { reader?.close() } catch (_: Exception) {}
        reader = null
        val t = thread
        thread = null
        handler = null
        val lm = landmarker
        landmarker = null
        if (t != null) {
            // Close the model on the camera thread so it never races an in-flight detectForVideo().
            Handler(t.looper).post {
                try { lm?.close() } catch (_: Exception) {}
            }
            t.quitSafely()
        } else {
            try { lm?.close() } catch (_: Exception) {}
        }
    }
}
