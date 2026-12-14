package org.mocap.headcap.proto

// Pure Kotlin (no android.*): unit-tested on the JVM, see app/src/test.
// Wire formats: SPEC.md §5.4 (HCAP v2) and §5.5 (HPNG/HPOG). All multi-byte fields little-endian, packed.

/** Allocation-free little-endian primitive access on a ByteArray. */
object LE {
    fun putU8(b: ByteArray, off: Int, v: Int) {
        b[off] = v.toByte()
    }

    fun putI32(b: ByteArray, off: Int, v: Int) {
        b[off] = v.toByte()
        b[off + 1] = (v ushr 8).toByte()
        b[off + 2] = (v ushr 16).toByte()
        b[off + 3] = (v ushr 24).toByte()
    }

    fun putI64(b: ByteArray, off: Int, v: Long) {
        for (i in 0 until 8) b[off + i] = (v ushr (8 * i)).toByte()
    }

    fun putF32(b: ByteArray, off: Int, v: Float) = putI32(b, off, v.toRawBits())

    fun putF64(b: ByteArray, off: Int, v: Double) = putI64(b, off, v.toRawBits())

    fun getI32(b: ByteArray, off: Int): Int =
        (b[off].toInt() and 0xFF) or
            ((b[off + 1].toInt() and 0xFF) shl 8) or
            ((b[off + 2].toInt() and 0xFF) shl 16) or
            ((b[off + 3].toInt() and 0xFF) shl 24)

    fun getI64(b: ByteArray, off: Int): Long {
        var v = 0L
        for (i in 0 until 8) v = v or ((b[off + i].toLong() and 0xFFL) shl (8 * i))
        return v
    }

    fun getF32(b: ByteArray, off: Int): Float = Float.fromBits(getI32(b, off))

    fun getF64(b: ByteArray, off: Int): Double = Double.fromBits(getI64(b, off))
}

/** HCAP v2 phone→host packet (SPEC §5.4). 296 bytes, one per AR frame. */
object Hcap {
    const val SIZE = 296
    const val VERSION = 2
    const val DEVICE_IOS = 0
    const val DEVICE_ANDROID = 1

    const val TRACKING_NOT_AVAILABLE = 0
    const val TRACKING_LIMITED = 1
    const val TRACKING_NORMAL = 2

    const val FLAG_FACE_TRACKED = 0x01
    const val FLAG_BLENDSHAPES_VALID = 0x02

    const val N_MATRIX = 16
    const val N_BLEND = 52

    // Field offsets (bytes)
    const val OFF_MAGIC = 0
    const val OFF_VERSION = 4
    const val OFF_DEVICE = 5
    const val OFF_TRACKING_STATE = 6
    const val OFF_TRACKING_REASON = 7
    const val OFF_FLAGS = 8
    const val OFF_PAD = 9 // 3 bytes, zero
    const val OFF_SEQ = 12
    const val OFF_T_PHONE = 16
    const val OFF_MATRIX = 24
    const val OFF_BLEND = 88

    /** Host UDP port for HCAP. */
    const val HOST_PORT = 39540

    /** Phone UDP port for HPNG (time-sync pings). */
    const val PHONE_SYNC_PORT = 39541

    /**
     * Encodes one HCAP v2 packet into [dst] (bytes 0 until [SIZE]); no allocation.
     *
     * @param seq u32 on the wire; Kotlin Int bits are written as-is (wraps naturally).
     * @param tPhoneS AR frame timestamp, seconds, on the phone clock shared with HPOG (SystemClock.elapsedRealtimeNanos base).
     * @param worldFromDevice 4x4 column-major T_world_device (ARCore native Y-up world).
     * @param blendshapes 52 values in ARKit order, or null. Written only if [flags] has [FLAG_BLENDSHAPES_VALID]
     *        and the array is present; otherwise zeros are written and bit1 is cleared (SPEC: zeros if not valid).
     */
    fun encodeInto(
        dst: ByteArray,
        seq: Int,
        tPhoneS: Double,
        trackingState: Int,
        trackingReason: Int,
        flags: Int,
        worldFromDevice: FloatArray,
        blendshapes: FloatArray?,
        device: Int = DEVICE_ANDROID,
    ) {
        require(dst.size >= SIZE) { "dst too small" }
        require(worldFromDevice.size >= N_MATRIX) { "matrix needs 16 floats" }
        require(trackingState in 0..2) { "tracking_state must be 0..2" }
        require(trackingReason in 0..255) { "tracking_reason must fit u8" }

        val blendValid = (flags and FLAG_BLENDSHAPES_VALID) != 0 &&
            blendshapes != null && blendshapes.size >= N_BLEND
        val wireFlags = (if (blendValid) flags else flags and FLAG_BLENDSHAPES_VALID.inv()) and 0xFF

        dst[0] = 'H'.code.toByte()
        dst[1] = 'C'.code.toByte()
        dst[2] = 'A'.code.toByte()
        dst[3] = 'P'.code.toByte()
        LE.putU8(dst, OFF_VERSION, VERSION)
        LE.putU8(dst, OFF_DEVICE, device)
        LE.putU8(dst, OFF_TRACKING_STATE, trackingState)
        LE.putU8(dst, OFF_TRACKING_REASON, trackingReason)
        LE.putU8(dst, OFF_FLAGS, wireFlags)
        dst[OFF_PAD] = 0
        dst[OFF_PAD + 1] = 0
        dst[OFF_PAD + 2] = 0
        LE.putI32(dst, OFF_SEQ, seq)
        LE.putF64(dst, OFF_T_PHONE, tPhoneS)
        for (i in 0 until N_MATRIX) LE.putF32(dst, OFF_MATRIX + 4 * i, worldFromDevice[i])
        if (blendValid) {
            val bs = blendshapes!!
            for (i in 0 until N_BLEND) LE.putF32(dst, OFF_BLEND + 4 * i, bs[i])
        } else {
            for (i in 0 until N_BLEND) LE.putI32(dst, OFF_BLEND + 4 * i, 0)
        }
    }
}

/** HPNG (host→phone) / HPOG (phone→host) time sync (SPEC §5.5). */
object TimeSync {
    /** 'H','P','N','G', u32 ping_seq, f64 t_host_s */
    const val PING_SIZE = 16

    /** 'H','P','O','G', u32 ping_seq, f64 t_host_s (echo), f64 t_phone_s */
    const val PONG_SIZE = 24

    fun isPing(buf: ByteArray, len: Int): Boolean =
        len >= PING_SIZE &&
            buf[0] == 'H'.code.toByte() && buf[1] == 'P'.code.toByte() &&
            buf[2] == 'N'.code.toByte() && buf[3] == 'G'.code.toByte()

    fun pingSeq(ping: ByteArray): Int = LE.getI32(ping, 4)

    fun pingHostTimeS(ping: ByteArray): Double = LE.getF64(ping, 8)

    /**
     * Writes the HPOG reply for [ping] into [dst]; ping_seq and t_host_s are echoed bit-exactly.
     * @return number of bytes to send ([PONG_SIZE]).
     */
    fun encodePong(dst: ByteArray, ping: ByteArray, tPhoneS: Double): Int {
        require(dst.size >= PONG_SIZE) { "dst too small" }
        dst[0] = 'H'.code.toByte()
        dst[1] = 'P'.code.toByte()
        dst[2] = 'O'.code.toByte()
        dst[3] = 'G'.code.toByte()
        System.arraycopy(ping, 4, dst, 4, 12) // u32 ping_seq + f64 t_host_s
        LE.putF64(dst, 16, tPhoneS)
        return PONG_SIZE
    }
}
