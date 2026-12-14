package org.mocap.headcap.proto

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Golden vectors were produced independently with Python:
 *   struct.pack('<4sBBBBB3xId16f52f', b'HCAP', 2, 1, state, reason, flags, seq, t, *mat16, *blend52)
 * (calcsize == 296), i.e. straight from the SPEC §5.4 table, not from this Kotlin code.
 */
class HcapEncoderTest {
    companion object {
        fun hex(s: String): ByteArray = ByteArray(s.length / 2) { s.substring(2 * it, 2 * it + 2).toInt(16).toByte() }

        // state=2 reason=0 flags=0 seq=0x01020304 t=1234.5 mat[i]=(i-8)*0.25 blend=0
        val GOLDEN_A = hex(
            "4843415002010200000000000403020100000000004a9340000000c00000e0bf" +
                "0000c0bf0000a0bf000080bf000040bf000000bf000080be000000000000803e" +
                "0000003f0000403f0000803f0000a03f0000c03f0000e03f0000000000000000" +
                "0000000000000000000000000000000000000000000000000000000000000000" +
                "0000000000000000000000000000000000000000000000000000000000000000" +
                "0000000000000000000000000000000000000000000000000000000000000000" +
                "0000000000000000000000000000000000000000000000000000000000000000" +
                "0000000000000000000000000000000000000000000000000000000000000000" +
                "0000000000000000000000000000000000000000000000000000000000000000" +
                "0000000000000000",
        )

        // state=1 reason=4 flags=3 seq=0xFFFFFFFE t=98765.4321 mat=I with t=(1.5,-2.25,0.125) blend[i]=i/64
        val GOLDEN_B = hex(
            "484341500201010403000000feffffff8ab0e1e9d61cf8400000803f00000000" +
                "0000000000000000000000000000803f00000000000000000000000000000000" +
                "0000803f000000000000c03f000010c00000003e0000803f000000000000803c" +
                "0000003d0000403d0000803d0000a03d0000c03d0000e03d0000003e0000103e" +
                "0000203e0000303e0000403e0000503e0000603e0000703e0000803e0000883e" +
                "0000903e0000983e0000a03e0000a83e0000b03e0000b83e0000c03e0000c83e" +
                "0000d03e0000d83e0000e03e0000e83e0000f03e0000f83e0000003f0000043f" +
                "0000083f00000c3f0000103f0000143f0000183f00001c3f0000203f0000243f" +
                "0000283f00002c3f0000303f0000343f0000383f00003c3f0000403f0000443f" +
                "0000483f00004c3f",
        )

        val MAT_A = FloatArray(16) { (it - 8) * 0.25f }
        val MAT_B = floatArrayOf(1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 0f, 1f, 0f, 1.5f, -2.25f, 0.125f, 1f)
        val BLEND_B = FloatArray(52) { it / 64f }
    }

    private fun encodeA(buf: ByteArray = ByteArray(Hcap.SIZE)) = buf.also {
        Hcap.encodeInto(it, 0x01020304, 1234.5, 2, 0, 0, MAT_A, null)
    }

    private fun encodeB(buf: ByteArray = ByteArray(Hcap.SIZE)) = buf.also {
        Hcap.encodeInto(it, 0xFFFFFFFE.toInt(), 98765.4321, 1, 4, 3, MAT_B, BLEND_B)
    }

    @Test
    fun sizesAndOffsets() {
        assertEquals(296, Hcap.SIZE)
        assertEquals(296, GOLDEN_A.size)
        assertEquals(4, Hcap.OFF_VERSION)
        assertEquals(5, Hcap.OFF_DEVICE)
        assertEquals(6, Hcap.OFF_TRACKING_STATE)
        assertEquals(7, Hcap.OFF_TRACKING_REASON)
        assertEquals(8, Hcap.OFF_FLAGS)
        assertEquals(12, Hcap.OFF_SEQ)
        assertEquals(16, Hcap.OFF_T_PHONE)
        assertEquals(24, Hcap.OFF_MATRIX)
        assertEquals(88, Hcap.OFF_BLEND)
        assertEquals(Hcap.OFF_MATRIX + 16 * 4, Hcap.OFF_BLEND)
        assertEquals(Hcap.OFF_BLEND + 52 * 4, Hcap.SIZE)
        assertEquals(39540, Hcap.HOST_PORT)
        assertEquals(39541, Hcap.PHONE_SYNC_PORT)
    }

    @Test
    fun goldenA() = assertArrayEquals(GOLDEN_A, encodeA())

    @Test
    fun goldenB() = assertArrayEquals(GOLDEN_B, encodeB())

    @Test
    fun bufferReuseFullyOverwrites() {
        val buf = encodeB()
        encodeA(buf)
        assertArrayEquals(GOLDEN_A, buf)
        buf.fill(0x55)
        encodeB(buf)
        assertArrayEquals(GOLDEN_B, buf)
    }

    @Test
    fun fieldsReadBackLittleEndianViaByteBuffer() {
        val bb = ByteBuffer.wrap(encodeB()).order(ByteOrder.LITTLE_ENDIAN)
        assertEquals('H'.code.toByte(), bb.get(0))
        assertEquals('P'.code.toByte(), bb.get(3))
        assertEquals(2, bb.get(4).toInt())
        assertEquals(1, bb.get(5).toInt()) // device = Android
        assertEquals(1, bb.get(6).toInt())
        assertEquals(4, bb.get(7).toInt())
        assertEquals(3, bb.get(8).toInt())
        assertEquals(0, bb.get(9).toInt())
        assertEquals(0, bb.get(10).toInt())
        assertEquals(0, bb.get(11).toInt())
        assertEquals(0xFFFFFFFEL, bb.getInt(12).toLong() and 0xFFFFFFFFL)
        assertEquals(98765.4321, bb.getDouble(16), 0.0)
        // column-major: translation in elements 12..14
        assertEquals(1.5f, bb.getFloat(24 + 12 * 4), 0f)
        assertEquals(-2.25f, bb.getFloat(24 + 13 * 4), 0f)
        assertEquals(0.125f, bb.getFloat(24 + 14 * 4), 0f)
        assertEquals(1f, bb.getFloat(24 + 15 * 4), 0f)
        for (i in 0 until 52) assertEquals(i / 64f, bb.getFloat(88 + 4 * i), 0f)
        // explicit byte order check of seq: least significant byte first
        val a = encodeA()
        assertEquals(0x04, a[12].toInt())
        assertEquals(0x01, a[15].toInt())
    }

    @Test
    fun blendshapeFlagClearedAndZerosWhenNoData() {
        val buf = ByteArray(Hcap.SIZE) { 0x7F }
        Hcap.encodeInto(buf, 1, 1.0, 2, 0, Hcap.FLAG_FACE_TRACKED or Hcap.FLAG_BLENDSHAPES_VALID, MAT_A, null)
        assertEquals(Hcap.FLAG_FACE_TRACKED, buf[8].toInt())
        for (i in Hcap.OFF_BLEND until Hcap.SIZE) assertEquals(0, buf[i].toInt())
    }

    @Test
    fun blendshapesIgnoredWithoutValidFlag() {
        val buf = ByteArray(Hcap.SIZE)
        Hcap.encodeInto(buf, 1, 1.0, 2, 0, 0, MAT_A, BLEND_B)
        for (i in Hcap.OFF_BLEND until Hcap.SIZE) assertEquals(0, buf[i].toInt())
    }

    @Test
    fun defaultFlagsAreZero() {
        val a = encodeA()
        assertEquals(0, a[Hcap.OFF_FLAGS].toInt())
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsShortBuffer() = Hcap.encodeInto(ByteArray(295), 0, 0.0, 0, 0, 0, MAT_A, null)

    @Test(expected = IllegalArgumentException::class)
    fun rejectsBadTrackingState() = Hcap.encodeInto(ByteArray(296), 0, 0.0, 3, 0, 0, MAT_A, null)
}
