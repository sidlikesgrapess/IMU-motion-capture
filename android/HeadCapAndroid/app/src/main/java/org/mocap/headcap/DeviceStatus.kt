package org.mocap.headcap

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.net.wifi.WifiManager
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import java.net.Inet4Address
import java.net.NetworkInterface
import java.util.Locale

/** UI-only helpers (polled ~2 Hz on the main thread). */
object DeviceStatus {
    fun thermal(ctx: Context): String {
        if (Build.VERSION.SDK_INT < 29) return "n/a (API < 29)"
        val pm = ctx.getSystemService(Context.POWER_SERVICE) as PowerManager
        val s = when (pm.currentThermalStatus) {
            PowerManager.THERMAL_STATUS_NONE -> "none"
            PowerManager.THERMAL_STATUS_LIGHT -> "LIGHT"
            PowerManager.THERMAL_STATUS_MODERATE -> "MODERATE (throttling likely)"
            PowerManager.THERMAL_STATUS_SEVERE -> "SEVERE (throttling!)"
            PowerManager.THERMAL_STATUS_CRITICAL -> "CRITICAL"
            PowerManager.THERMAL_STATUS_EMERGENCY -> "EMERGENCY"
            PowerManager.THERMAL_STATUS_SHUTDOWN -> "SHUTDOWN"
            else -> "?"
        }
        if (Build.VERSION.SDK_INT >= 30) {
            val headroom = pm.getThermalHeadroom(10) // forecast 10 s ahead; 1.0 = throttling threshold
            if (!headroom.isNaN()) return String.format(Locale.US, "%s, headroom %.2f", s, headroom)
        }
        return s
    }

    fun battery(ctx: Context): String {
        val bm = ctx.getSystemService(Context.BATTERY_SERVICE) as BatteryManager
        val pct = bm.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY)
        val sticky = ctx.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val tempC = (sticky?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE) ?: Int.MIN_VALUE)
        val plugged = (sticky?.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) ?: 0) != 0
        val t = if (tempC == Int.MIN_VALUE) "" else String.format(Locale.US, ", %.1f °C", tempC / 10.0)
        return "$pct %$t${if (plugged) ", charging" else ""}"
    }

    @Suppress("DEPRECATION")
    fun wifi(ctx: Context): String {
        val wm = ctx.applicationContext.getSystemService(Context.WIFI_SERVICE) as WifiManager
        val f = wm.connectionInfo?.frequency ?: -1
        return when {
            f <= 0 -> "not connected?"
            f < 3000 -> "$f MHz — 2.4 GHz! use 5 GHz (ESP-NOW is on 2.4 GHz)"
            else -> "$f MHz (5/6 GHz ok)"
        }
    }

    fun localIpv4(): String = try {
        NetworkInterface.getNetworkInterfaces().toList()
            .filter { it.isUp && !it.isLoopback }
            .flatMap { it.inetAddresses.toList() }
            .filterIsInstance<Inet4Address>()
            .joinToString(", ") { it.hostAddress ?: "" }
            .ifEmpty { "-" }
    } catch (_: Exception) {
        "-"
    }
}
