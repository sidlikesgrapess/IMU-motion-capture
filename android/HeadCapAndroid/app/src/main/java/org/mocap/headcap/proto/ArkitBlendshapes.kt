package org.mocap.headcap.proto

/**
 * The 52 ARKit `ARFaceAnchor.BlendShapeLocation` names in the HCAP order (SPEC §5.4): ARKit's alphabetical listing,
 * browDownLeft … tongueOut. Must match `host/mocap/protocol.py::ARKIT_BLENDSHAPES` (that file did not exist yet when
 * this was written; see docs/notes/android.md).
 */
object ArkitBlendshapes {
    val NAMES: List<String> = listOf(
        "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
        "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
        "eyeBlinkLeft", "eyeBlinkRight",
        "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight",
        "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight",
        "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight",
        "jawForward", "jawLeft", "jawOpen", "jawRight",
        "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight",
        "mouthFunnel", "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight",
        "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight",
        "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
        "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight",
        "mouthUpperUpLeft", "mouthUpperUpRight",
        "noseSneerLeft", "noseSneerRight",
        "tongueOut",
    )

    private val INDEX: Map<String, Int> = NAMES.withIndex().associate { (i, n) -> n to i }

    /** ARKit index of [name] or −1 (MediaPipe's extra "_neutral" category, or anything unknown). */
    fun indexOf(name: String): Int = INDEX[name] ?: -1

    /**
     * Maps MediaPipe Face Landmarker blendshape categories (52 ARKit names + "_neutral", same camelCase spelling) into
     * [out] in ARKit order, by name (never by position). [out] is zeroed first; scores are clamped to 0..1.
     * @return number of ARKit entries filled.
     */
    inline fun mapByName(out: FloatArray, count: Int, nameAt: (Int) -> String, scoreAt: (Int) -> Float): Int {
        for (i in 0 until Hcap.N_BLEND) out[i] = 0f
        var n = 0
        for (i in 0 until count) {
            val k = indexOf(nameAt(i))
            if (k >= 0) {
                out[k] = scoreAt(i).coerceIn(0f, 1f)
                n++
            }
        }
        return n
    }
}
