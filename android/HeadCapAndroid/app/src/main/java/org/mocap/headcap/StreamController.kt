package org.mocap.headcap

import android.content.Context
import android.content.SharedPreferences
import android.os.Handler
import android.os.Looper
import android.util.Log
import android.view.Surface
import org.mocap.headcap.ar.ArEngine
import org.mocap.headcap.face.MediaPipeFaceSource
import org.mocap.headcap.net.PingResponder
import org.mocap.headcap.net.UdpSender
import java.net.InetAddress

/**
 * Process-wide owner of the streaming pipeline (AR engine, UDP sender, ping responder, optional face source).
 * All public methods are called on the main thread. The Activity only displays state and forwards UI events;
 * StreamService keeps the process in the foreground (camera FGS + wake/Wi-Fi locks) while streaming.
 */
object StreamController {
    private const val TAG = "StreamController"
    private const val PREFS = "headcap"
    private const val KEY_HOST = "host_ip"
    private const val KEY_BACKGROUND = "background_mode"

    val stats = Stats()
    private lateinit var app: Context
    private lateinit var prefs: SharedPreferences
    private val main = Handler(Looper.getMainLooper())
    private val sender = UdpSender(stats)
    private var ping: PingResponder? = null
    private var engine: ArEngine? = null
    private var face: MediaPipeFaceSource? = null

    private var previewSurface: Surface? = null
    private var previewW = 0
    private var previewH = 0

    @Volatile var streaming = false
        private set

    @Volatile private var hostEmpty = true

    /** Called (main thread) when the host IP was auto-filled from the first HPNG. */
    var onHostAutofilled: ((String) -> Unit)? = null

    /** Called (main thread) when the experimental face feature turned itself off. */
    var onFaceDisabled: (() -> Unit)? = null

    fun init(context: Context) {
        if (::app.isInitialized) return
        app = context.applicationContext
        prefs = app.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
        val h = hostIp
        hostEmpty = h.isBlank()
        sender.setHost(h)
    }

    var hostIp: String
        get() = prefs.getString(KEY_HOST, "") ?: ""
        set(value) {
            val v = value.trim()
            if (v == hostIp) return
            prefs.edit().putString(KEY_HOST, v).apply()
            hostEmpty = v.isEmpty()
            sender.setHost(v)
        }

    /** true (default): keep tracking when the screen turns off / the activity is not visible. */
    var backgroundMode: Boolean
        get() = prefs.getBoolean(KEY_BACKGROUND, true)
        set(value) {
            prefs.edit().putBoolean(KEY_BACKGROUND, value).apply()
        }

    val faceEnabled: Boolean get() = face?.isActive == true

    // ---------------------------------------------------------------- ping responder

    fun ensurePingResponder() {
        if (ping == null) ping = PingResponder(stats, ::onPingFrom).also { it.start() }
    }

    fun stopPingResponderIfIdle() {
        if (!streaming) {
            ping?.stop()
            ping = null
        }
    }

    /** Ping thread. Cheap unless the host field is empty. */
    private fun onPingFrom(addr: InetAddress) {
        if (!hostEmpty) return
        hostEmpty = false
        val s = addr.hostAddress ?: return
        main.post {
            if (hostIp.isBlank()) {
                hostIp = s
                onHostAutofilled?.invoke(s)
            }
        }
    }

    // ---------------------------------------------------------------- streaming

    /**
     * Creates the ARCore session and starts all threads. Called by StreamService after startForeground().
     * @return null on success, else an error message.
     */
    fun startStreaming(): String? {
        if (streaming) return null
        stats.lastError = null
        val (session, orientation) = try {
            ArEngine.createSession(app, stats)
        } catch (e: Exception) {
            Log.e(TAG, "ARCore session failed", e)
            val msg = "ARCore: ${e.javaClass.simpleName}: ${e.message}"
            stats.lastError = msg
            stats.engineState = "error"
            return msg
        }
        ensurePingResponder()
        sender.start()
        val e = ArEngine(session, sender, stats, orientation)
        e.onFaceConflict = { main.post { face = null; onFaceDisabled?.invoke() } }
        engine = e
        streaming = true
        e.start()
        previewSurface?.let { e.setPreviewSurface(it, previewW, previewH) }
        return null
    }

    fun stopStreaming() {
        if (!streaming) return
        setFaceEnabled(false)
        engine?.stop()
        engine = null
        sender.stop()
        streaming = false
        stats.engineState = "idle"
    }

    /** Used when background mode is off: pause ARCore while the activity is not in the foreground. */
    fun setPaused(paused: Boolean) {
        engine?.paused = paused
    }

    fun setPreviewSurface(surface: Surface?, w: Int, h: Int) {
        previewSurface = surface
        previewW = w
        previewH = h
        engine?.setPreviewSurface(surface, w, h)
    }

    // ---------------------------------------------------------------- EXPERIMENTAL face

    /** @return the resulting state (false if it could not be enabled; reason in stats.faceStatus). */
    fun setFaceEnabled(enabled: Boolean): Boolean {
        val e = engine
        if (!enabled || e == null) {
            e?.blendshapeProvider = null
            face?.stop()
            face = null
            stats.faceStatus = if (enabled) "off: start streaming first" else "off"
            return false
        }
        if (face?.isActive == true) return true
        face?.stop()
        val src = MediaPipeFaceSource(app, stats, e.arCameraId)
        if (!src.start()) return false
        face = src
        e.blendshapeProvider = src
        return true
    }
}
