package org.mocap.headcap.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class FrameClockTest {
    private val ms = 1_000_000L
    private val frameNs = 16_666_667L

    /** Deterministic capture→update() latency, 20..40 ms. */
    private fun latency(i: Int): Long = (20 + (i * 7919) % 21) * ms

    private class Result(val mapped: Long, val capture: Long)

    /**
     * Simulates [n] frames. Capture times are on CLOCK_BOOTTIME; [tsOf] gives ARCore's frame timestamp for a capture
     * time, [monoOf] the CLOCK_MONOTONIC reading for a boot-time instant.
     */
    private fun simulate(
        clock: FrameClock,
        n: Int,
        start: Int = 0,
        tsOf: (Long) -> Long,
        monoOf: (Long) -> Long,
    ): Result {
        var last = Result(0, 0)
        for (i in start until start + n) {
            val capture = 10_000_000_000L + i * frameNs
            val nowBoot = capture + latency(i)
            val mapped = clock.toBootTimeNs(tsOf(capture), nowBoot, monoOf(nowBoot))
            last = Result(mapped, capture)
        }
        return last
    }

    @Test
    fun bootTimeBaseIsUsedExactly() {
        val c = FrameClock()
        val r = simulate(c, 120, tsOf = { it }, monoOf = { it - 5_000 * ms })
        assertEquals(FrameClock.Mode.BOOTTIME, c.mode)
        assertEquals(r.capture, r.mapped)
        assertEquals(20 * ms, c.minAgeNs)
    }

    @Test
    fun monotonicBaseIsConvertedExactly() {
        val sleep = 5_000 * ms // device spent 5 s in deep sleep since boot
        val c = FrameClock()
        val r = simulate(c, 120, tsOf = { it - sleep }, monoOf = { it - sleep })
        assertEquals(FrameClock.Mode.MONOTONIC, c.mode)
        assertEquals(r.capture, r.mapped)
    }

    @Test
    fun ambiguousSmallOffsetPicksTheTighterBase() {
        val sleep = 300 * ms // both bases look plausible (ages 20..40 ms vs 320..340 ms)
        val c = FrameClock()
        val r = simulate(c, 120, tsOf = { it - sleep }, monoOf = { it - sleep })
        assertEquals(FrameClock.Mode.MONOTONIC, c.mode)
        assertEquals(r.capture, r.mapped)
    }

    @Test
    fun identicalClocksMapExactly() {
        val c = FrameClock()
        val r = simulate(c, 120, tsOf = { it }, monoOf = { it })
        assertTrue(c.mode == FrameClock.Mode.BOOTTIME || c.mode == FrameClock.Mode.MONOTONIC)
        assertEquals(r.capture, r.mapped)
    }

    @Test
    fun unknownBaseFallsBackToMinLatencyEstimate() {
        val c = FrameClock()
        val r = simulate(c, 300, tsOf = { it + 123_456_789 * 1_000_000_000L / 1000 }, monoOf = { it - 7_000 * ms })
        assertEquals(FrameClock.Mode.ESTIMATED, c.mode)
        val err = r.mapped - r.capture
        // biased late by the minimum latency in the window (20 ms here), never early
        assertEquals(20 * ms, err)
    }

    @Test
    fun relocksWhenTheBaseChanges() {
        val c = FrameClock()
        simulate(c, 100, tsOf = { it }, monoOf = { it - 5_000 * ms })
        assertEquals(FrameClock.Mode.BOOTTIME, c.mode)
        val r = simulate(c, 200, start = 100, tsOf = { it - 5_000 * ms }, monoOf = { it - 5_000 * ms })
        assertEquals(FrameClock.Mode.MONOTONIC, c.mode)
        assertEquals(r.capture, r.mapped)
    }

    @Test
    fun singleOutlierDoesNotUnlock() {
        val c = FrameClock()
        simulate(c, 100, tsOf = { it }, monoOf = { it - 5_000 * ms })
        // one frame delivered 2 s late (e.g. a stall) — still BOOTTIME and still exact
        val capture = 10_000_000_000L + 100 * frameNs
        val mapped = c.toBootTimeNs(capture, capture + 2_000 * ms, capture + 2_000 * ms - 5_000 * ms)
        assertEquals(FrameClock.Mode.BOOTTIME, c.mode)
        assertEquals(capture, mapped)
    }
}
