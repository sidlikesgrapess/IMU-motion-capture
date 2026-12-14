package org.mocap.headcap.net

import android.util.Log
import org.mocap.headcap.Stats
import org.mocap.headcap.proto.Hcap
import java.io.IOException
import java.net.DatagramPacket
import java.net.DatagramSocket
import java.net.InetAddress
import java.net.InetSocketAddress
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.locks.LockSupport

/**
 * HCAP sender on its own thread. Single producer (the AR thread) / single consumer (this thread) ring of
 * preallocated 296-byte slots and DatagramPackets, so the per-frame path allocates nothing:
 *
 *   val buf = sender.acquire() ?: return   // null = ring full → frame dropped (counted)
 *   Hcap.encodeInto(buf, …)
 *   sender.publish()
 */
class UdpSender(private val stats: Stats) {
    companion object {
        private const val TAG = "UdpSender"
        private const val SLOTS = 16 // ~270 ms at 60 Hz
        private const val DSCP_EF = 0xB8 // IP TOS for DSCP 46 (EF) → Wi-Fi WMM voice access category
    }

    private val slots = Array(SLOTS) { ByteArray(Hcap.SIZE) }
    private val packets = Array(SLOTS) { DatagramPacket(slots[it], Hcap.SIZE) }
    private val head = AtomicLong(0) // next slot the producer writes
    private val tail = AtomicLong(0) // next slot the consumer sends

    @Volatile private var hostString: String = ""
    @Volatile private var running = false
    @Volatile private var thread: Thread? = null

    /** Host name or IP literal; resolved on the sender thread (never on the UI thread). Port is fixed (39540). */
    fun setHost(host: String) {
        hostString = host.trim()
        thread?.let { LockSupport.unpark(it) }
    }

    @Synchronized
    fun start() {
        if (running) return
        head.set(0)
        tail.set(0)
        running = true
        thread = Thread(::loop, "hcap-sender").apply {
            priority = Thread.MAX_PRIORITY - 1
            isDaemon = true
            start()
        }
    }

    @Synchronized
    fun stop() {
        running = false
        val t = thread ?: return
        LockSupport.unpark(t)
        t.join(1000)
        thread = null
    }

    /** Producer: returns the next free slot, or null if the ring is full (the sender is stalled). */
    fun acquire(): ByteArray? {
        val h = head.get()
        if (h - tail.get() >= SLOTS) return null
        return slots[(h % SLOTS).toInt()]
    }

    /** Producer: makes the slot returned by the last [acquire] visible to the sender. */
    fun publish() {
        head.incrementAndGet()
        thread?.let { LockSupport.unpark(it) }
    }

    private fun loop() {
        android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_URGENT_AUDIO)
        var socket: DatagramSocket? = null
        var resolvedFor: String? = null
        var target: InetSocketAddress? = null
        try {
            socket = DatagramSocket()
            try {
                socket.trafficClass = DSCP_EF
            } catch (e: Exception) {
                Log.w(TAG, "could not set DSCP", e)
            }
            while (running) {
                val hs = hostString
                if (hs != resolvedFor) {
                    resolvedFor = hs
                    target = resolve(hs)
                }
                while (tail.get() < head.get()) {
                    val t = tail.get()
                    val p = packets[(t % SLOTS).toInt()]
                    val dst = target
                    if (dst != null) {
                        try {
                            p.socketAddress = dst
                            socket.send(p)
                            stats.packetsSent++
                        } catch (e: IOException) {
                            stats.sendErrors++
                        }
                    }
                    tail.incrementAndGet()
                }
                LockSupport.parkNanos(this, 20_000_000L)
            }
        } catch (e: Exception) {
            Log.e(TAG, "sender died", e)
            stats.lastError = "sender: ${e.javaClass.simpleName}: ${e.message}"
        } finally {
            socket?.close()
        }
    }

    private fun resolve(host: String): InetSocketAddress? {
        if (host.isEmpty()) {
            stats.hostResolved = "(no host — enter IP or wait for a ping)"
            return null
        }
        return try {
            val a = InetSocketAddress(InetAddress.getByName(host), Hcap.HOST_PORT)
            stats.hostResolved = "${a.address.hostAddress}:${Hcap.HOST_PORT}"
            a
        } catch (e: Exception) {
            stats.hostResolved = "cannot resolve '$host'"
            null
        }
    }
}
