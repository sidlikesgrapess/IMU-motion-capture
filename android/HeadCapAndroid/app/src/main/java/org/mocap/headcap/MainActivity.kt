package org.mocap.headcap

import android.Manifest
import android.annotation.SuppressLint
import android.app.Activity
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.view.KeyEvent
import android.view.MotionEvent
import android.view.SurfaceHolder
import android.view.SurfaceView
import android.view.View
import android.view.WindowManager
import android.view.inputmethod.EditorInfo
import android.widget.Button
import android.widget.EditText
import android.widget.Switch
import android.widget.TextView
import android.widget.Toast
import com.google.ar.core.ArCoreApk
import com.google.ar.core.exceptions.UnavailableDeviceNotCompatibleException
import com.google.ar.core.exceptions.UnavailableUserDeclinedInstallationException
import java.util.Locale

/**
 * UI only: host IP, start/stop, status, preview, touch lock. Orientation is locked to portrait in the manifest.
 * Streaming itself runs in StreamService/StreamController and survives this activity being paused.
 */
@SuppressLint("UseSwitchCompatOrMaterialCode", "SetTextI18n")
class MainActivity : Activity(), SurfaceHolder.Callback {
    companion object {
        private const val REQ_PERMS = 1
        private const val POLL_MS = 500L
    }

    private lateinit var hostIp: EditText
    private lateinit var startStop: Button
    private lateinit var backgroundMode: Switch
    private lateinit var faceToggle: Switch
    private lateinit var lockButton: Button
    private lateinit var status: TextView
    private lateinit var preview: SurfaceView
    private lateinit var lockOverlay: View

    private val ui = Handler(Looper.getMainLooper())
    private var installRequested = false
    private var arReady = false
    private var arStatus = "checking…"
    private var locked = false
    private var syncingFaceSwitch = false

    // rate computation
    private var prevT = 0L
    private var prevFrames = 0L
    private var prevSent = 0L
    private var prevFace = 0L
    private var arHz = 0.0
    private var sendHz = 0.0
    private var faceHz = 0.0
    private var lastSlow = 0L
    private var thermal = "-"
    private var battery = "-"
    private var wifi = "-"
    private var ips = "-"

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        StreamController.init(this)

        hostIp = findViewById(R.id.hostIp)
        startStop = findViewById(R.id.startStop)
        backgroundMode = findViewById(R.id.backgroundMode)
        faceToggle = findViewById(R.id.faceToggle)
        lockButton = findViewById(R.id.lockButton)
        status = findViewById(R.id.status)
        preview = findViewById(R.id.preview)
        lockOverlay = findViewById(R.id.lockOverlay)

        hostIp.setText(StreamController.hostIp)
        hostIp.setOnEditorActionListener { _, actionId, _ ->
            if (actionId == EditorInfo.IME_ACTION_DONE) commitHost()
            false
        }
        hostIp.setOnFocusChangeListener { _, hasFocus -> if (!hasFocus) commitHost() }

        startStop.setOnClickListener { toggleStreaming() }

        backgroundMode.isChecked = StreamController.backgroundMode
        backgroundMode.setOnCheckedChangeListener { _, checked -> StreamController.backgroundMode = checked }

        faceToggle.isChecked = false // EXPERIMENTAL, always starts OFF
        faceToggle.setOnCheckedChangeListener { _, checked ->
            if (syncingFaceSwitch) return@setOnCheckedChangeListener
            val result = StreamController.setFaceEnabled(checked)
            if (result != checked) setFaceSwitch(result)
            if (checked && !result) Toast.makeText(this, StreamController.stats.faceStatus, Toast.LENGTH_LONG).show()
        }

        lockButton.setOnClickListener { setLocked(true) }
        lockOverlay.setOnTouchListener(UnlockGesture())

        preview.holder.addCallback(this)

        StreamController.onHostAutofilled = { ip ->
            if (hostIp.text.isNullOrBlank()) hostIp.setText(ip)
            Toast.makeText(this, "Host IP set from ping: $ip", Toast.LENGTH_SHORT).show()
        }
        StreamController.onFaceDisabled = { setFaceSwitch(false) }
    }

    override fun onResume() {
        super.onResume()
        checkArCoreAndPermissions()
        StreamController.ensurePingResponder()
        if (!StreamController.backgroundMode) StreamController.setPaused(false)
        ui.post(poller)
    }

    override fun onPause() {
        commitHost()
        if (!StreamController.backgroundMode && StreamController.streaming) StreamController.setPaused(true)
        ui.removeCallbacks(poller)
        super.onPause()
    }

    override fun onStop() {
        StreamController.stopPingResponderIfIdle()
        super.onStop()
    }

    override fun onDestroy() {
        StreamController.onHostAutofilled = null
        StreamController.onFaceDisabled = null
        super.onDestroy()
    }

    @Deprecated("Deprecated in Java")
    @Suppress("DEPRECATION")
    override fun onBackPressed() {
        if (locked) return // never leave by accident while dancing
        super.onBackPressed()
    }

    override fun onKeyDown(keyCode: Int, event: KeyEvent?): Boolean {
        // Swallow volume keys while locked so body contact does not change volume / trigger shortcuts.
        if (locked && (keyCode == KeyEvent.KEYCODE_VOLUME_UP || keyCode == KeyEvent.KEYCODE_VOLUME_DOWN)) return true
        return super.onKeyDown(keyCode, event)
    }

    // ------------------------------------------------------------------ ARCore install + permissions

    private fun checkArCoreAndPermissions() {
        try {
            when (ArCoreApk.getInstance().requestInstall(this, !installRequested)) {
                ArCoreApk.InstallStatus.INSTALL_REQUESTED -> {
                    // ARCore's install/update UI is shown; we come back through onResume.
                    installRequested = true
                    arReady = false
                    arStatus = "installing/updating Google Play Services for AR…"
                    return
                }
                ArCoreApk.InstallStatus.INSTALLED -> {
                    arReady = true
                    arStatus = "ok"
                }
                else -> {}
            }
        } catch (e: UnavailableUserDeclinedInstallationException) {
            arReady = false
            arStatus = "ARCore install declined — required"
            return
        } catch (e: UnavailableDeviceNotCompatibleException) {
            arReady = false
            arStatus = "device not ARCore compatible"
            return
        } catch (e: Exception) {
            arReady = false
            arStatus = "ARCore: ${e.javaClass.simpleName}: ${e.message}"
            return
        }
        val needed = ArrayList<String>()
        if (!hasPermission(Manifest.permission.CAMERA)) needed.add(Manifest.permission.CAMERA)
        if (Build.VERSION.SDK_INT >= 33 && !hasPermission(Manifest.permission.POST_NOTIFICATIONS)) {
            needed.add(Manifest.permission.POST_NOTIFICATIONS) // optional: only for the "streaming" notification
        }
        if (needed.isNotEmpty()) requestPermissions(needed.toTypedArray(), REQ_PERMS)
    }

    private fun hasPermission(p: String) = checkSelfPermission(p) == PackageManager.PERMISSION_GRANTED

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQ_PERMS && !hasPermission(Manifest.permission.CAMERA)) {
            val msg = if (shouldShowRequestPermissionRationale(Manifest.permission.CAMERA)) {
                "Camera permission is required for ARCore tracking."
            } else {
                "Camera permission denied permanently — enable it in Settings › Apps › HeadCap › Permissions."
            }
            Toast.makeText(this, msg, Toast.LENGTH_LONG).show()
        }
    }

    // ------------------------------------------------------------------ actions

    private fun commitHost() {
        StreamController.hostIp = hostIp.text?.toString() ?: ""
    }

    private fun toggleStreaming() {
        if (StreamController.streaming) {
            StreamService.stop(this)
            return
        }
        commitHost()
        if (!arReady) {
            Toast.makeText(this, "ARCore not ready: $arStatus", Toast.LENGTH_LONG).show()
            checkArCoreAndPermissions()
            return
        }
        if (!hasPermission(Manifest.permission.CAMERA)) {
            checkArCoreAndPermissions()
            return
        }
        StreamService.start(this)
    }

    private fun setFaceSwitch(on: Boolean) {
        syncingFaceSwitch = true
        faceToggle.isChecked = on
        syncingFaceSwitch = false
    }

    private fun setLocked(on: Boolean) {
        locked = on
        lockOverlay.visibility = if (on) View.VISIBLE else View.GONE
        // Hiding the SurfaceView destroys its surface → the engine stops drawing the preview (saves GPU/heat).
        preview.visibility = if (on) View.INVISIBLE else View.VISIBLE
        val lp = window.attributes
        lp.screenBrightness = if (on) 0.01f else WindowManager.LayoutParams.BRIGHTNESS_OVERRIDE_NONE
        window.attributes = lp
    }

    /** Unlock only by a deliberate diagonal drag bottom-left → top-right; everything else is swallowed. */
    private inner class UnlockGesture : View.OnTouchListener {
        private var armed = false

        @SuppressLint("ClickableViewAccessibility")
        override fun onTouch(v: View, ev: MotionEvent): Boolean {
            val w = v.width.toFloat()
            val h = v.height.toFloat()
            when (ev.actionMasked) {
                MotionEvent.ACTION_DOWN -> armed = ev.x < 0.25f * w && ev.y > 0.75f * h
                MotionEvent.ACTION_POINTER_DOWN -> armed = false // multi-touch = body contact
                MotionEvent.ACTION_UP -> {
                    if (armed && ev.x > 0.75f * w && ev.y < 0.25f * h) setLocked(false)
                    armed = false
                }
                MotionEvent.ACTION_CANCEL -> armed = false
            }
            return true
        }
    }

    // ------------------------------------------------------------------ preview surface

    override fun surfaceCreated(holder: SurfaceHolder) {}

    override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
        StreamController.setPreviewSurface(holder.surface, width, height)
    }

    override fun surfaceDestroyed(holder: SurfaceHolder) {
        StreamController.setPreviewSurface(null, 0, 0) // blocks until the AR thread released it
    }

    // ------------------------------------------------------------------ status polling

    private val poller = object : Runnable {
        override fun run() {
            updateStatus()
            ui.postDelayed(this, POLL_MS)
        }
    }

    private fun updateStatus() {
        val st = StreamController.stats
        val now = SystemClock.elapsedRealtime()
        if (prevT > 0) {
            val dt = (now - prevT) / 1000.0
            if (dt > 0) {
                arHz = (st.arFrames - prevFrames) / dt
                sendHz = (st.packetsSent - prevSent) / dt
                faceHz = (st.faceFrames - prevFace) / dt
            }
        }
        prevT = now
        prevFrames = st.arFrames
        prevSent = st.packetsSent
        prevFace = st.faceFrames
        if (now - lastSlow > 2000) {
            lastSlow = now
            thermal = DeviceStatus.thermal(this)
            battery = DeviceStatus.battery(this)
            wifi = DeviceStatus.wifi(this)
            ips = DeviceStatus.localIpv4()
        }

        val streaming = StreamController.streaming
        startStop.text = if (streaming) "Stop" else "Start"
        if (faceToggle.isChecked != StreamController.faceEnabled) setFaceSwitch(StreamController.faceEnabled)

        val stateName = when (st.trackingCode) {
            2 -> "2 normal"
            1 -> "1 limited (settling)"
            else -> "0 not available"
        }
        val pingAge = if (st.lastPingBootNs == 0L) "never" else String.format(
            Locale.US, "%.1f s ago", (SystemClock.elapsedRealtimeNanos() - st.lastPingBootNs) / 1e9,
        )
        val minAge = if (st.clockMinAgeMs.isNaN()) "-" else String.format(Locale.US, "%.1f ms", st.clockMinAgeMs)
        val check = if (st.frameCheckDeg.isNaN()) "-" else String.format(Locale.US, "%.2f°", st.frameCheckDeg)
        val sb = StringBuilder()
        sb.append("ARCore app : ").append(arStatus).append('\n')
        sb.append("Engine     : ").append(st.engineState).append('\n')
        st.lastError?.let { sb.append("ERROR      : ").append(it).append('\n') }
        sb.append("Tracking   : ").append(st.arTracking).append(" (").append(st.arFailureReason).append(")\n")
        sb.append("HCAP state : ").append(stateName).append(", reason ").append(st.trackingReasonCode).append('\n')
        sb.append(String.format(Locale.US, "AR fps     : %.1f   send: %.1f Hz\n", arHz, sendHz))
        sb.append("Packets    : sent ").append(st.packetsSent).append(", err ").append(st.sendErrors)
            .append(", ring drops ").append(st.queueDrops).append(", seq ").append(st.seq).append('\n')
        sb.append("Host       : ").append(st.hostResolved).append('\n')
        sb.append("Position   : ").append(st.lastPosition).append(" (ARCore world, m)\n")
        sb.append("Camera     : ").append(st.cameraInfo).append('\n')
        sb.append("Sensor ori : ").append(st.sensorOrientation).append("°  frame check ").append(check)
            .append(" (expect ~0)\n")
        sb.append("Clock      : ").append(st.clockMode).append(", min latency ").append(minAge)
            .append(", cam ts src ").append(st.timestampSource).append('\n')
        sb.append("Pings      : ").append(st.pings).append(", last ").append(pingAge).append(" from ")
            .append(st.lastPingFrom).append('\n')
        st.pingError?.let { sb.append("Ping ERROR : ").append(it).append('\n') }
        sb.append("Cam losses : ").append(st.cameraLosses).append('\n')
        sb.append("Face (exp) : ").append(st.faceStatus)
        if (StreamController.faceEnabled) sb.append(String.format(Locale.US, ", %.1f Hz", faceHz))
        sb.append('\n')
        sb.append("Thermal    : ").append(thermal).append('\n')
        sb.append("Battery    : ").append(battery).append('\n')
        sb.append("Wi-Fi      : ").append(wifi).append('\n')
        sb.append("Phone IP   : ").append(ips).append('\n')
        sb.append("Mount      : portrait, screen against chest, rear camera forward, top edge up")
        status.text = sb.toString()

        if (locked) {
            (findViewById<TextView>(R.id.lockText)).text =
                "Touch locked — ${if (streaming) "STREAMING" else "not streaming"}\n" +
                String.format(Locale.US, "%s · %.0f Hz\n\n", st.arTracking, sendHz) +
                "To unlock: drag from the BOTTOM-LEFT corner\nto the TOP-RIGHT corner."
        }
    }
}
