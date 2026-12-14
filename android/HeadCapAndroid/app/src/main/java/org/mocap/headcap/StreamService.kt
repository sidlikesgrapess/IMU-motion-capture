package org.mocap.headcap

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.net.wifi.WifiManager
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import android.util.Log
import android.widget.Toast
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import androidx.core.content.ContextCompat

/**
 * Foreground service (type camera) that keeps streaming alive when the screen is bumped off or the app leaves the
 * foreground: it holds a PARTIAL_WAKE_LOCK (CPU), a Wi-Fi lock (no Wi-Fi power-save latency spikes) and, by being a
 * camera-type FGS started while the app was visible, keeps the app's camera access (Android 11+ "while-in-use").
 * The actual work lives in StreamController/ArEngine.
 */
class StreamService : Service() {
    companion object {
        private const val TAG = "StreamService"
        const val ACTION_START = "org.mocap.headcap.START"
        const val ACTION_STOP = "org.mocap.headcap.STOP"
        private const val CHANNEL = "streaming"
        private const val NOTIF_ID = 1

        fun start(context: Context) {
            ContextCompat.startForegroundService(
                context, Intent(context, StreamService::class.java).setAction(ACTION_START),
            )
        }

        fun stop(context: Context) {
            context.startService(Intent(context, StreamService::class.java).setAction(ACTION_STOP))
        }
    }

    private var wakeLock: PowerManager.WakeLock? = null
    private var wifiLocks = ArrayList<WifiManager.WifiLock>()

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        StreamController.init(this)
        when (intent?.action) {
            ACTION_START -> {
                try {
                    ServiceCompat.startForeground(
                        this, NOTIF_ID, buildNotification(),
                        if (Build.VERSION.SDK_INT >= 30) ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA else 0,
                    )
                } catch (e: Exception) {
                    // e.g. Android 14 refuses a camera FGS if the permission was revoked meanwhile
                    Log.e(TAG, "startForeground failed", e)
                    StreamController.stats.lastError = "foreground service: ${e.message}"
                    stopSelf()
                    return START_NOT_STICKY
                }
                acquireLocks()
                val err = StreamController.startStreaming()
                if (err != null) {
                    Toast.makeText(this, err, Toast.LENGTH_LONG).show()
                    shutdown()
                }
            }
            ACTION_STOP -> shutdown()
            else -> {
                // Restarted by the system without an intent: do not resume streaming silently.
                if (!StreamController.streaming) shutdown()
            }
        }
        return START_NOT_STICKY
    }

    private fun shutdown() {
        StreamController.stopStreaming()
        releaseLocks()
        ServiceCompat.stopForeground(this, ServiceCompat.STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    override fun onDestroy() {
        StreamController.stopStreaming()
        releaseLocks()
        super.onDestroy()
    }

    @Suppress("DEPRECATION")
    private fun acquireLocks() {
        if (wakeLock == null) {
            val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
            wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "HeadCap:stream").apply {
                setReferenceCounted(false)
                acquire(6 * 60 * 60 * 1000L) // safety timeout: 6 h
            }
        }
        if (wifiLocks.isEmpty()) {
            val wm = applicationContext.getSystemService(Context.WIFI_SERVICE) as WifiManager
            val modes = ArrayList<Int>()
            if (Build.VERSION.SDK_INT >= 29) modes.add(WifiManager.WIFI_MODE_FULL_LOW_LATENCY)
            modes.add(WifiManager.WIFI_MODE_FULL_HIGH_PERF) // deprecated on 34+, harmless where ignored
            for (m in modes) {
                try {
                    wm.createWifiLock(m, "HeadCap:wifi$m").apply {
                        setReferenceCounted(false)
                        acquire()
                        wifiLocks.add(this)
                    }
                } catch (e: Exception) {
                    Log.w(TAG, "wifi lock mode $m failed", e)
                }
            }
        }
    }

    private fun releaseLocks() {
        wakeLock?.let { if (it.isHeld) it.release() }
        wakeLock = null
        for (l in wifiLocks) if (l.isHeld) l.release()
        wifiLocks.clear()
    }

    private fun buildNotification(): Notification {
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        nm.createNotificationChannel(
            NotificationChannel(CHANNEL, "Streaming", NotificationManager.IMPORTANCE_LOW),
        )
        val open = PendingIntent.getActivity(
            this, 0, Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        val stop = PendingIntent.getService(
            this, 1, Intent(this, StreamService::class.java).setAction(ACTION_STOP),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        return NotificationCompat.Builder(this, CHANNEL)
            .setSmallIcon(android.R.drawable.ic_menu_camera)
            .setContentTitle("HeadCap streaming")
            .setContentText("ARCore pose → host UDP 39540")
            .setOngoing(true)
            .setContentIntent(open)
            .addAction(0, "Stop", stop)
            .setForegroundServiceBehavior(NotificationCompat.FOREGROUND_SERVICE_IMMEDIATE)
            .build()
    }
}
