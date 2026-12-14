package org.mocap.headcap.proto

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class TimeSyncTest {
    // Python: struct.pack('<4sId', b'HPNG', 7, 1700000000.123456)
    private val ping = HcapEncoderTest.hex("48504e4707000000b4e60740fc54d941")

    // Python: struct.pack('<4sIdd', b'HPOG', 7, 1700000000.123456, 4321.000123)
    private val pong = HcapEncoderTest.hex("48504f4707000000b4e60740fc54d941fa980f0800e1b040")

    @Test
    fun parsesPing() {
        assertTrue(TimeSync.isPing(ping, 16))
        assertEquals(7, TimeSync.pingSeq(ping))
        assertEquals(1700000000.123456, TimeSync.pingHostTimeS(ping), 0.0)
    }

    @Test
    fun rejectsShortOrWrongMagic() {
        assertFalse(TimeSync.isPing(ping, 15))
        val bad = ping.copyOf().also { it[3] = 'X'.code.toByte() }
        assertFalse(TimeSync.isPing(bad, 16))
        assertFalse(TimeSync.isPing(pong, 24)) // HPOG is not a ping
    }

    @Test
    fun goldenPong() {
        val out = ByteArray(32) { 0x55 }
        val n = TimeSync.encodePong(out, ping, 4321.000123)
        assertEquals(24, n)
        assertEquals(24, TimeSync.PONG_SIZE)
        assertArrayEquals(pong, out.copyOf(n))
    }

    @Test
    fun hostTimeEchoIsBitExact() {
        val p = ping.copyOf()
        LE.putF64(p, 8, Double.fromBits(0x7FF8_0000_0000_1234L)) // even a NaN payload is echoed unchanged
        val out = ByteArray(24)
        TimeSync.encodePong(out, p, 1.0)
        for (i in 4 until 16) assertEquals(p[i], out[i])
    }
}
