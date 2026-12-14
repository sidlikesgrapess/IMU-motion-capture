package org.mocap.headcap.proto

import org.junit.Assert.assertEquals
import org.junit.Test

class ArkitBlendshapesTest {
    private val names = ArkitBlendshapes.NAMES

    @Test
    fun has52UniqueSortedNames() {
        assertEquals(52, names.size)
        assertEquals(Hcap.N_BLEND, names.size)
        assertEquals(52, names.toSet().size)
        assertEquals(names.sorted(), names) // "ARKit's alphabetical listing"
        assertEquals("browDownLeft", names.first())
        assertEquals("tongueOut", names.last())
        assertEquals(24, ArkitBlendshapes.indexOf("jawOpen"))
        assertEquals(-1, ArkitBlendshapes.indexOf("_neutral"))
    }

    /** MediaPipe Face Landmarker order: "_neutral" first, then the ARKit names (positions must NOT be relied on). */
    @Test
    fun mapsMediaPipeCategoriesByName() {
        val mp = listOf("_neutral") + names
        val scores = FloatArray(mp.size) { if (it == 0) 0.9f else it / 100f } // _neutral=0.9, then 0.01..0.52
        val out = FloatArray(52) { -1f }
        val n = ArkitBlendshapes.mapByName(out, mp.size, { mp[it] }, { scores[it] })
        assertEquals(52, n)
        for (k in 0 until 52) assertEquals(names[k], (k + 1) / 100f, out[k], 0f)
    }

    @Test
    fun orderIndependentAndClamped() {
        val shuffled = names.reversed() + "_neutral" + "someFutureCategory"
        val scores = FloatArray(shuffled.size) { 2f } // out-of-range scores are clamped
        val out = FloatArray(52)
        val n = ArkitBlendshapes.mapByName(out, shuffled.size, { shuffled[it] }, { scores[it] })
        assertEquals(52, n)
        for (v in out) assertEquals(1f, v, 0f)
    }

    @Test
    fun missingCategoriesStayZero() {
        val out = FloatArray(52) { 0.5f }
        val n = ArkitBlendshapes.mapByName(out, 1, { "eyeBlinkRight" }, { 0.7f })
        assertEquals(1, n)
        assertEquals(0.7f, out[ArkitBlendshapes.indexOf("eyeBlinkRight")], 0f)
        assertEquals(9, ArkitBlendshapes.indexOf("eyeBlinkRight"))
        assertEquals(0f, out[0], 0f)
    }
}
