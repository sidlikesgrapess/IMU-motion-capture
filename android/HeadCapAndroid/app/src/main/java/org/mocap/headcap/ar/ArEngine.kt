package org.mocap.headcap.ar

import android.content.Context
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.opengl.EGLSurface
import android.os.Process
import android.os.SystemClock
import android.util.Log
import android.view.Surface
import com.google.ar.core.Camera
import com.google.ar.core.CameraConfig
import com.google.ar.core.CameraConfigFilter
import com.google.ar.core.Config
import com.google.ar.core.Session
import com.google.ar.core.TrackingState
import com.google.ar.core.exceptions.CameraNotAvailableException
import org.mocap.headcap.Stats
import org.mocap.headcap.face.BlendshapeProvider
import org.mocap.headcap.net.UdpSender
import org.mocap.headcap.proto.FrameClock
import org.mocap.headcap.proto.Hcap
import org.mocap.headcap.proto.Mat4
import org.mocap.headcap.proto.TrackingMapper
import java.util.EnumSet
import java.util.Locale
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock

/**
 * ARCore world tracking on a dedicated thread with its own EGL context (pbuffer when no preview is attached), so
 * tracking/streaming does not depend on an Activity or a visible surface. Hosted by StreamController/StreamService.
 *
 * Per new camera frame: T_world_device (see [Mat4.cameraFromDevice]) + FrameClock-mapped timestamp + tracking
 * state → one HCAP v2 packet into the UdpSender ring. Allocation-free on our side except for the objects ARCore's
 * API itself returns (Frame/Camera/Pose).
 *
 * Streamed frame ("device frame", documented in README.md): origin = ARCore's physical camera pose origin (rear
 * camera), axes = Android device/sensor frame: +X towards the right edge of the screen, +Y towards the top edge,
 * +Z out of the screen (rear camera looks along −Z). World = ARCore's native world (Y-up, gravity aligned).
 */
class ArEngine(
    private val session: Session,
    private val sender: UdpSender,
    private val stats: Stats,
    /** SENSOR_ORIENTATION of the ARCore camera, or −1 if it could not be read (then estimated at runtime). */
    sensorOrientation: Int,
) {
    companion object {
        private const val TAG = "ArEngine"
        private const val PREVIEW_MIN_INTERVAL_NS = 33_000_000L // preview ≤ 30 Hz; tracking runs at camera rate
        private const val DIAG_INTERVAL_NS = 1_000_000_000L
        private const val DEFAULT_W = 1080
        private const val DEFAULT_H = 2400

        /**
         * Creates and configures the ARCore session (call on the main thread after the install/permission flow).
         * Throws ARCore's Unavailable* exceptions or SecurityException; the caller shows them.
         */
        fun createSession(context: Context, stats: Stats): Pair<Session, Int> {
            val s = Session(context)
            try {
                val base = CameraConfigFilter(s)
                    .setFacingDirection(CameraConfig.FacingDirection.BACK)
                    .setDepthSensorUsage(EnumSet.of(CameraConfig.DepthSensorUsage.DO_NOT_USE))
                var configs = s.getSupportedCameraConfigs(base.setTargetFps(EnumSet.of(CameraConfig.TargetFps.TARGET_FPS_60)))
                if (configs.isEmpty()) {
                    configs = s.getSupportedCameraConfigs(base.setTargetFps(EnumSet.of(CameraConfig.TargetFps.TARGET_FPS_30)))
                }
                // ARCore returns the list in its order of preference; take the first.
                if (configs.isNotEmpty()) s.cameraConfig = configs[0]

                val cfg = Config(s)
                cfg.setPlaneFindingMode(Config.PlaneFindingMode.DISABLED) // world tracking only
                cfg.setLightEstimationMode(Config.LightEstimationMode.DISABLED)
                cfg.setDepthMode(Config.DepthMode.DISABLED)
                cfg.setInstantPlacementMode(Config.InstantPlacementMode.DISABLED)
                cfg.setCloudAnchorMode(Config.CloudAnchorMode.DISABLED)
                cfg.setAugmentedFaceMode(Config.AugmentedFaceMode.DISABLED)
                // FIXED focus: ARCore's recommended mode for tracking (no focus breathing changing the intrinsics).
                cfg.setFocusMode(Config.FocusMode.FIXED)
                cfg.setUpdateMode(Config.UpdateMode.BLOCKING) // update() waits for the next camera frame
                s.configure(cfg)

                val cc = s.cameraConfig
                val fps = cc.fpsRange
                stats.cameraInfo = "id=${cc.cameraId} fps=${fps.lower}-${fps.upper} " +
                    "cpu=${cc.imageSize.width}x${cc.imageSize.height} gpu=${cc.textureSize.width}x${cc.textureSize.height}"

                var orientation = -1
                try {
                    val cm = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
                    val ch = cm.getCameraCharacteristics(cc.cameraId)
                    orientation = ch.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: -1
                    stats.timestampSource = when (ch.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE)) {
                        CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME -> "REALTIME (elapsedRealtime)"
                        CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE_UNKNOWN -> "UNKNOWN"
                        else -> "?"
                    }
                } catch (e: Exception) {
                    Log.w(TAG, "camera characteristics for ${cc.cameraId} unavailable", e)
                }
                return Pair(s, orientation)
            } catch (e: Exception) {
                s.close()
                throw e
            }
        }
    }

    @Volatile private var running = false
    @Volatile var paused = false
    private var thread: Thread? = null

    /** EXPERIMENTAL face blendshapes; null = feature off (default). */
    @Volatile var blendshapeProvider: BlendshapeProvider? = null

    /** Invoked on the AR thread if ARCore lost its camera while a face provider was active (provider already stopped). */
    @Volatile var onFaceConflict: (() -> Unit)? = null

    val arCameraId: String? = try { session.cameraConfig.cameraId } catch (_: Exception) { null }

    // ---- preview surface hand-off (UI thread → AR thread) ----
    private val surfaceLock = ReentrantLock()
    private val surfaceApplied = surfaceLock.newCondition()
    private var pendingSurface: Surface? = null
    private var pendingW = 0
    private var pendingH = 0
    private var pendingGen = 0
    private var appliedGen = 0

    // ---- AR-thread state (preallocated) ----
    private var sensorOrient = sensorOrientation
    private val camMat = FloatArray(16)
    private val devMat = FloatArray(16)
    private val camToDev = FloatArray(16).also { Mat4.cameraFromDevice(it, if (sensorOrientation >= 0) sensorOrientation else 90) }
    private val dispMat = FloatArray(16)
    private val blend = FloatArray(Hcap.N_BLEND)
    private val clock = FrameClock()
    private val mapper = TrackingMapper()
    private var window: EGLSurface? = null
    private var renderer: BackgroundRenderer? = null

    init {
        stats.sensorOrientation = sensorOrientation
    }

    fun start() {
        if (running) return
        running = true
        thread = Thread(::loop, "ar-engine").apply { start() }
    }

    /** Stops tracking and releases ARCore + GL. Blocks up to 3 s. */
    fun stop() {
        running = false
        thread?.join(3000)
        thread = null
    }

    /**
     * Attach (surface != null) or detach the preview. On detach this blocks (≤ 500 ms) until the AR thread has
     * released its EGL window surface, as required before SurfaceHolder.Callback.surfaceDestroyed returns.
     */
    fun setPreviewSurface(surface: Surface?, width: Int, height: Int) {
        surfaceLock.withLock {
            pendingSurface = surface
            pendingW = width
            pendingH = height
            val gen = ++pendingGen
            val t = thread
            if (surface == null && running && t != null && t.isAlive && Thread.currentThread() !== t) {
                var remaining = 500_000_000L
                while (appliedGen < gen && remaining > 0) remaining = surfaceApplied.awaitNanos(remaining)
            }
        }
    }

    private fun loop() {
        Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_DISPLAY)
        stats.engineState = "starting"
        stats.lastError = null
        val egl = try {
            EglCore()
        } catch (e: Exception) {
            fail("EGL: ${e.message}", e)
            session.close()
            return
        }
        var sessionRunning = false
        try {
            egl.makeCurrent(egl.pbuffer)
            val tex = createCameraTexture()
            session.setCameraTextureName(tex)
            session.setDisplayGeometry(Surface.ROTATION_0, DEFAULT_W, DEFAULT_H)
            clock.reset()
            mapper.reset()

            var lastTs = 0L
            var seq = 0
            var lastDrawNs = 0L
            var lastDiagNs = 0L
            var retryAtNs = 0L
            var winW = DEFAULT_W
            var winH = DEFAULT_H

            while (running) {
                // 1) preview surface changes
                surfaceLock.withLock {
                    if (appliedGen != pendingGen) {
                        egl.makeCurrent(egl.pbuffer)
                        window?.let { egl.destroySurface(it) }
                        window = null
                        val s = pendingSurface
                        if (s != null && s.isValid) {
                            val w = egl.createWindowSurface(s)
                            if (w != null) {
                                window = w
                                egl.makeCurrent(w)
                                egl.disableVsync()
                                winW = pendingW
                                winH = pendingH
                                // Rotation 0 always (activity locked to portrait). Also keeps
                                // getDisplayOrientedPose() == device frame for the cross-check below.
                                session.setDisplayGeometry(Surface.ROTATION_0, winW, winH)
                                if (renderer == null) renderer = BackgroundRenderer(tex)
                            }
                        }
                        appliedGen = pendingGen
                        surfaceApplied.signalAll()
                    }
                }

                // 2) pause / (re)resume
                if (paused) {
                    if (sessionRunning) {
                        session.pause()
                        sessionRunning = false
                    }
                    stats.engineState = "paused (app in background, background mode off)"
                    Thread.sleep(50)
                    continue
                }
                if (!sessionRunning) {
                    val now = SystemClock.elapsedRealtimeNanos()
                    if (now < retryAtNs) {
                        Thread.sleep(20)
                        continue
                    }
                    try {
                        session.resume()
                        sessionRunning = true
                        mapper.reset()
                        stats.engineState = "running"
                    } catch (e: CameraNotAvailableException) {
                        stats.engineState = "camera not available — retrying"
                        retryAtNs = now + 1_000_000_000L
                        continue
                    }
                }

                // 3) next AR frame (BLOCKING: waits for a new camera image)
                val frame = try {
                    session.update()
                } catch (e: CameraNotAvailableException) {
                    stats.cameraLosses++
                    onCameraLost()
                    try {
                        session.pause()
                    } catch (_: Exception) {
                    }
                    sessionRunning = false
                    retryAtNs = SystemClock.elapsedRealtimeNanos() + 500_000_000L
                    stats.engineState = "camera lost — retrying"
                    continue
                }
                val nowBoot = SystemClock.elapsedRealtimeNanos()
                val nowMono = System.nanoTime()
                val r = renderer
                r?.updateGeometry(frame)

                val ts = frame.timestamp
                if (ts != 0L && ts != lastTs) {
                    lastTs = ts
                    val cam = frame.camera
                    val ts0 = cam.trackingState
                    val failure = cam.trackingFailureReason
                    val arState = when (ts0) {
                        TrackingState.TRACKING -> TrackingMapper.ArState.TRACKING
                        TrackingState.PAUSED -> TrackingMapper.ArState.PAUSED
                        else -> TrackingMapper.ArState.STOPPED
                    }
                    mapper.map(arState, failure.ordinal, nowBoot)
                    cam.pose.toMatrix(camMat, 0)
                    Mat4.multiply(devMat, camMat, camToDev)
                    val tBootNs = clock.toBootTimeNs(ts, nowBoot, nowMono)

                    var flags = 0
                    val prov = blendshapeProvider
                    if (prov != null) flags = prov.copyLatest(blend, nowBoot)

                    val buf = sender.acquire()
                    if (buf != null) {
                        Hcap.encodeInto(
                            buf, seq, tBootNs / 1e9, mapper.state, mapper.reason, flags, devMat,
                            if ((flags and Hcap.FLAG_BLENDSHAPES_VALID) != 0) blend else null,
                        )
                        sender.publish()
                    } else {
                        stats.queueDrops++
                    }
                    seq++

                    stats.arFrames++
                    stats.seq = seq
                    stats.trackingCode = mapper.state
                    stats.trackingReasonCode = mapper.reason
                    stats.arTracking = ts0.name
                    stats.arFailureReason = failure.name

                    if (nowBoot - lastDiagNs >= DIAG_INTERVAL_NS) {
                        lastDiagNs = nowBoot
                        diagnostics(cam, ts0 == TrackingState.TRACKING)
                    }
                }

                // 4) optional preview
                val w = window
                if (w != null && r != null && ts != 0L && nowBoot - lastDrawNs >= PREVIEW_MIN_INTERVAL_NS) {
                    lastDrawNs = nowBoot
                    r.draw(winW, winH)
                    if (!egl.swapBuffers(w)) {
                        egl.makeCurrent(egl.pbuffer)
                        egl.destroySurface(w)
                        window = null
                    }
                }
            }
            stats.engineState = "stopped"
        } catch (e: InterruptedException) {
            stats.engineState = "stopped"
        } catch (e: Throwable) {
            fail("${e.javaClass.simpleName}: ${e.message}", e)
        } finally {
            try {
                if (sessionRunning) session.pause()
            } catch (_: Exception) {
            }
            blendshapeProvider?.stop()
            blendshapeProvider = null
            try {
                session.close()
            } catch (_: Exception) {
            }
            renderer?.release()
            renderer = null
            window?.let { egl.destroySurface(it) }
            window = null
            egl.release()
            surfaceLock.withLock {
                appliedGen = pendingGen
                surfaceApplied.signalAll()
            }
        }
    }

    /** Once per second, off the hot path (allocations OK here). */
    private fun diagnostics(cam: Camera, tracking: Boolean) {
        stats.clockMode = clock.mode.name
        stats.clockMinAgeMs = clock.minAgeNs / 1e6
        stats.lastPosition = String.format(Locale.US, "%.3f %.3f %.3f", devMat[12], devMat[13], devMat[14])
        if (!tracking) return
        // Cross-check the streamed device frame against ARCore's display-oriented pose. We always pass display
        // rotation 0 (= natural portrait orientation), so that pose's axes are the Android device frame; the
        // expected angle is ≈ 0°. If SENSOR_ORIENTATION could not be read, it is estimated from the same pair.
        cam.displayOrientedPose.toMatrix(dispMat, 0)
        val est = Mat4.estimateSensorOrientation(camMat, dispMat)
        if (sensorOrient < 0 && est >= 0) {
            sensorOrient = est
            Mat4.cameraFromDevice(camToDev, est)
            Mat4.multiply(devMat, camMat, camToDev)
            Log.w(TAG, "SENSOR_ORIENTATION unknown; estimated $est° from display-oriented pose")
        }
        stats.sensorOrientation = sensorOrient
        stats.frameCheckDeg = Mat4.rotationAngleDeg(devMat, dispMat)
    }

    private fun onCameraLost() {
        val p = blendshapeProvider ?: return
        blendshapeProvider = null
        p.stop()
        stats.faceStatus = "disabled: ARCore lost the rear camera while the front camera was open " +
            "(concurrent cameras not supported here)"
        onFaceConflict?.invoke()
    }

    private fun fail(msg: String, e: Throwable) {
        Log.e(TAG, msg, e)
        stats.lastError = msg
        stats.engineState = "error"
    }
}
