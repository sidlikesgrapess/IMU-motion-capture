package org.mocap.headcap.net

import android.os.SystemClock
import android.util.Log
import org.mocap.headcap.Stats
import org.mocap.headcap.proto.Hcap
import org.mocap.headcap.proto.TimeSync
import java.net.DatagramPacket
import java.net.DatagramSocket
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.SocketTimeoutException

/**
 * Listens on UDP 39541 for HPNG and immediately answers HPOG to the sender's address/port (SPEC §5.5).
 * t_phone_s = SystemClock.elapsedRealtimeNanos() sampled right after receive() returns — the same CLOCK_BOOTTIME base
 * that FrameClock maps HCAP t_phone_s onto. Preallocated buffers; no per-ping allocation on the reply path.
 *
 * [onPing] is invoked for every ping (on this thread) so the controller can auto-fill an empty host IP.
 */
class PingResponder(private val stats: Stats, private val onPing: (InetAddress) -> Unit) {
    companion object {
        private const val TAG = "PingResponder"
    }

    @Volatile private var running = false
    private var thread: Thread? = null
    @Volatile private var socket: DatagramSocket? = null

    @Synchronized
    fun start() {
        if (running) return
        running = true
        thread = Thread(::loop, "hpng-responder").apply {
            priority = Thread.MAX_PRIORITY
            isDaemon = true
            start()
        }
    }

    @Synchronized
    fun stop() {
        running = false
        socket?.close() // unblocks receive()
        thread?.join(1000)
        thread = null
    }

    private fun loop() {
        android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_URGENT_AUDIO)
        val rx = ByteArray(64)
        val rxp = DatagramPacket(rx, rx.size)
        val tx = ByteArray(TimeSync.PONG_SIZE)
        val txp = DatagramPacket(tx, tx.size)
        var lastFrom: InetAddress? = null
        try {
            val s = DatagramSocket(null)
            socket = s
            s.reuseAddress = true
            s.bind(InetSocketAddress(Hcap.PHONE_SYNC_PORT))
            s.soTimeout = 500
            try {
                s.trafficClass = 0xB8
            } catch (_: Exception) {
            }
            stats.pingError = null
            while (running) {
                rxp.length = rx.size
                try {
                    s.receive(rxp)
                } catch (_: SocketTimeoutException) {
                    continue
                }
                val tNs = SystemClock.elapsedRealtimeNanos()
                if (!TimeSync.isPing(rx, rxp.length)) continue
                val n = TimeSync.encodePong(tx, rx, tNs / 1e9)
                txp.setData(tx, 0, n)
                txp.address = rxp.address
                txp.port = rxp.port
                try {
                    s.send(txp)
                } catch (e: Exception) {
                    Log.w(TAG, "HPOG send failed", e)
                }
                stats.pings++
                stats.lastPingBootNs = tNs
                val from = rxp.address
                if (from != lastFrom) { // 1–5 Hz; string only built when the host changes
                    lastFrom = from
                    stats.lastPingFrom = "${from.hostAddress}:${rxp.port}"
                }
                onPing(from)
            }
        } catch (e: Exception) {
            if (running) {
                Log.e(TAG, "responder died", e)
                stats.pingError = "${e.javaClass.simpleName}: ${e.message}"
            }
        } finally {
            socket?.close()
            socket = null
        }
    }
}
