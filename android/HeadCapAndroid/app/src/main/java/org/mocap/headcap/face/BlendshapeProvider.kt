package org.mocap.headcap.face

/**
 * Isolation boundary for the EXPERIMENTAL face feature: the core AR/streaming code only knows this interface and never
 * imports MediaPipe. With no provider (the default) HCAP flags stay 0 and blendshapes are zeros.
 */
interface BlendshapeProvider {
    /**
     * Copies the latest blendshapes (52, ARKit order) into [out] if they are fresh at [nowBootNs]
     * (SystemClock.elapsedRealtimeNanos base).
     * @return HCAP flags to send: FLAG_FACE_TRACKED | FLAG_BLENDSHAPES_VALID when valid, 0 otherwise.
     */
    fun copyLatest(out: FloatArray, nowBootNs: Long): Int

    /** Releases the front camera and the model. Idempotent, callable from any thread. */
    fun stop()
}
