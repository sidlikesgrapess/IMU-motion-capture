package org.mocap.headcap.face

import java.nio.ByteBuffer

/**
 * YUV_420_888 → ARGB_8888 (JFIF full-range BT.601) with a clockwise rotation applied in the same pass, so the face
 * model receives an upright image without an extra bitmap copy. Pure Kotlin (unit-tested), allocation-free.
 * Y plane pixel stride must be 1 (guaranteed by YUV_420_888).
 */
object YuvToArgb {
    fun outWidth(w: Int, h: Int, rotationDeg: Int) = if (rotationDeg == 90 || rotationDeg == 270) h else w
    fun outHeight(w: Int, h: Int, rotationDeg: Int) = if (rotationDeg == 90 || rotationDeg == 270) w else h

    fun convert(
        y: ByteBuffer, u: ByteBuffer, v: ByteBuffer,
        width: Int, height: Int,
        yRowStride: Int, uvRowStride: Int, uvPixelStride: Int,
        rotationDeg: Int,
        out: IntArray,
    ) {
        require(rotationDeg == 0 || rotationDeg == 90 || rotationDeg == 180 || rotationDeg == 270) { "rotation" }
        require(out.size >= width * height) { "out too small" }
        val ow = outWidth(width, height, rotationDeg)
        for (row in 0 until height) {
            val yRow = row * yRowStride
            val uvRow = (row shr 1) * uvRowStride
            for (col in 0 until width) {
                val yy = (y.get(yRow + col).toInt() and 0xFF)
                val uvOff = uvRow + (col shr 1) * uvPixelStride
                val cb = (u.get(uvOff).toInt() and 0xFF) - 128
                val cr = (v.get(uvOff).toInt() and 0xFF) - 128
                // Fixed point (x1024): R = Y + 1.402 Cr, G = Y − 0.344 Cb − 0.714 Cr, B = Y + 1.772 Cb
                var r = yy + ((1436 * cr) shr 10)
                var g = yy - ((352 * cb + 731 * cr) shr 10)
                var b = yy + ((1815 * cb) shr 10)
                r = if (r < 0) 0 else if (r > 255) 255 else r
                g = if (g < 0) 0 else if (g > 255) 255 else g
                b = if (b < 0) 0 else if (b > 255) 255 else b
                val argb = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                val oi = when (rotationDeg) {
                    0 -> row * ow + col
                    90 -> col * ow + (height - 1 - row)       // (x, y) → (H−1−y, x)
                    180 -> (height - 1 - row) * ow + (width - 1 - col)
                    else -> (width - 1 - col) * ow + row      // 270: (x, y) → (y, W−1−x)
                }
                out[oi] = argb
            }
        }
    }
}
