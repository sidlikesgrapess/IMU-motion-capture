package org.mocap.headcap.face

import org.junit.Assert.assertEquals
import org.junit.Test
import java.nio.ByteBuffer

class YuvToArgbTest {
    private val w = 4
    private val h = 2

    /** Y = 10*x + 100*y (grey: U = V = 128), interleaved-style chroma (pixel stride 2). */
    private fun planes(): Triple<ByteBuffer, ByteBuffer, ByteBuffer> {
        val y = ByteBuffer.allocate(w * h)
        for (row in 0 until h) for (col in 0 until w) y.put(row * w + col, (10 * col + 100 * row).toByte())
        val uv = ByteBuffer.allocate(w) // (w/2)*(h/2) samples * pixelStride 2
        for (i in 0 until w) uv.put(i, 128.toByte())
        return Triple(y, uv, uv.duplicate())
    }

    private fun grey(v: Int) = (0xFF shl 24) or (v shl 16) or (v shl 8) or v

    private fun convert(rot: Int): IntArray {
        val (y, u, v) = planes()
        val out = IntArray(w * h)
        YuvToArgb.convert(y, u, v, w, h, w, w, 2, rot, out)
        return out
    }

    @Test
    fun greyPassThroughNoRotation() {
        val out = convert(0)
        for (row in 0 until h) for (col in 0 until w) assertEquals(grey(10 * col + 100 * row), out[row * w + col])
    }

    @Test
    fun rotate90Clockwise() {
        val out = convert(90)
        val ow = YuvToArgb.outWidth(w, h, 90)
        assertEquals(2, ow)
        assertEquals(4, YuvToArgb.outHeight(w, h, 90))
        // input top-left (0,0) goes to output top-right (ow-1, 0); input bottom-left (0,1) to output top-left
        assertEquals(grey(0), out[0 * ow + (ow - 1)])
        assertEquals(grey(100), out[0 * ow + 0])
        // input top-right (3,0) goes to output bottom-right
        assertEquals(grey(30), out[3 * ow + (ow - 1)])
    }

    @Test
    fun rotate270Clockwise() {
        val out = convert(270)
        val ow = YuvToArgb.outWidth(w, h, 270)
        // input top-left (0,0) goes to output bottom-left (0, W-1)
        assertEquals(grey(0), out[(w - 1) * ow + 0])
        // input top-right (3,0) goes to output top-left
        assertEquals(grey(30), out[0])
    }

    @Test
    fun rotate180() {
        val out = convert(180)
        assertEquals(grey(0), out[w * h - 1])
        assertEquals(grey(130), out[0])
    }

    @Test
    fun colourConversionJfif() {
        val y = ByteBuffer.allocate(4).apply { for (i in 0 until 4) put(i, 76.toByte()) }
        val u = ByteBuffer.allocate(1).apply { put(0, 85.toByte()) }
        val v = ByteBuffer.allocate(1).apply { put(0, 255.toByte()) }
        val out = IntArray(4)
        YuvToArgb.convert(y, u, v, 2, 2, 2, 1, 1, 0, out)
        val r = (out[0] shr 16) and 0xFF
        val g = (out[0] shr 8) and 0xFF
        val b = out[0] and 0xFF
        // JFIF (76, 85, 255) ≈ pure red (±2 for fixed-point rounding)
        assertEquals(255.0, r.toDouble(), 2.0)
        assertEquals(0.0, g.toDouble(), 2.0)
        assertEquals(0.0, b.toDouble(), 2.0)
        assertEquals(0xFF, (out[0] ushr 24) and 0xFF)
    }
}
