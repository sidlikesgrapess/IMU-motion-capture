package org.mocap.headcap.proto

/**
 * Maps ARCore `Frame.getTimestamp()` (ns, time base "not defined" by the ARCore docs) onto the phone clock used for
 * every timestamp this app sends: CLOCK_BOOTTIME = `SystemClock.elapsedRealtimeNanos()`. HPOG replies use the same
 * clock, so HCAP `t_phone_s` and HPOG `t_phone_s` are consistent (SPEC §5.5).
 *
 * Right after every `session.update()` the caller samples both candidate clocks back-to-back
 * (`nowBootNs = elapsedRealtimeNanos()`, `nowMonoNs = System.nanoTime()` = CLOCK_MONOTONIC) and passes them in with the
 * frame timestamp. For a candidate base the "age" `now - ts` must be a small non-negative latency
 * (capture → update() return, typically 5–60 ms). We therefore:
 *
 *  1. keep, per candidate, a count of consecutive frames whose age is plausible (−2 ms .. 500 ms) and the minimum age
 *     over a sliding window;
 *  2. after [MIN_CONSISTENT] consecutive plausible frames lock onto that base (if both are plausible — e.g. the
 *     phone has never deep-slept since boot — pick the one with the smaller minimum age, BOOTTIME on a tie);
 *  3. BOOTTIME: `t = ts` (exact capture time). MONOTONIC: `t = ts + (nowBoot − nowMono)` (exact capture time;
 *     the BOOTTIME−MONOTONIC difference only changes during suspend, which the wake lock prevents);
 *  4. otherwise (DETECTING, or ESTIMATED when neither base fits): `t = ts + min_window(nowBoot − ts)`, i.e. the
 *     capture time biased late by the minimum pipeline latency (a constant of a few tens of ms, reported via
 *     [minAgeNs]).
 *
 * A locked mode is abandoned after [MAX_IMPLAUSIBLE] consecutive implausible frames (e.g. a clock jump) and
 * detection restarts. Allocation-free after construction.
 */
class FrameClock(private val window: Int = 256) {
    enum class Mode { DETECTING, BOOTTIME, MONOTONIC, ESTIMATED }

    companion object {
        const val MIN_AGE_NS = -2_000_000L // tolerate 2 ms of sampling skew
        const val MAX_AGE_NS = 500_000_000L
        const val MIN_CONSISTENT = 30
        const val MAX_IMPLAUSIBLE = 30
        const val ESTIMATE_AFTER = 90 // frames without a plausible base → ESTIMATED
    }

    var mode: Mode = Mode.DETECTING
        private set

    /** Minimum (nowBoot − mapped capture time) in the window for the active mode, ns; diagnostics only. */
    var minAgeNs: Long = 0
        private set

    private val bootAges = LongArray(window)
    private val monoAges = LongArray(window)
    private var filled = 0
    private var idx = 0
    private var okBoot = 0
    private var okMono = 0
    private var badLocked = 0
    private var framesSinceReset = 0

    fun reset() {
        mode = Mode.DETECTING
        filled = 0; idx = 0; okBoot = 0; okMono = 0; badLocked = 0; framesSinceReset = 0; minAgeNs = 0
    }

    private fun plausible(age: Long) = age in MIN_AGE_NS..MAX_AGE_NS

    private fun windowMin(a: LongArray): Long {
        var m = Long.MAX_VALUE
        for (i in 0 until filled) if (a[i] < m) m = a[i]
        return m
    }

    /** @return capture time of the frame on the CLOCK_BOOTTIME (elapsedRealtimeNanos) base, ns. */
    fun toBootTimeNs(frameTsNs: Long, nowBootNs: Long, nowMonoNs: Long): Long {
        val ageBoot = nowBootNs - frameTsNs
        val ageMono = nowMonoNs - frameTsNs
        bootAges[idx] = ageBoot
        monoAges[idx] = ageMono
        idx = (idx + 1) % window
        if (filled < window) filled++
        framesSinceReset++

        okBoot = if (plausible(ageBoot)) okBoot + 1 else 0
        okMono = if (plausible(ageMono)) okMono + 1 else 0

        // Leave a locked mode if it stopped fitting.
        when (mode) {
            Mode.BOOTTIME -> badLocked = if (okBoot == 0) badLocked + 1 else 0
            Mode.MONOTONIC -> badLocked = if (okMono == 0) badLocked + 1 else 0
            else -> badLocked = 0
        }
        if (badLocked >= MAX_IMPLAUSIBLE) {
            mode = Mode.DETECTING
            badLocked = 0
            framesSinceReset = 0
        }

        if (mode == Mode.DETECTING || mode == Mode.ESTIMATED) {
            val bootOk = okBoot >= MIN_CONSISTENT
            val monoOk = okMono >= MIN_CONSISTENT
            mode = when {
                bootOk && monoOk -> if (windowMin(monoAges) < windowMin(bootAges)) Mode.MONOTONIC else Mode.BOOTTIME
                bootOk -> Mode.BOOTTIME
                monoOk -> Mode.MONOTONIC
                framesSinceReset >= ESTIMATE_AFTER -> Mode.ESTIMATED
                else -> mode
            }
        }

        return when (mode) {
            Mode.BOOTTIME -> {
                minAgeNs = windowMin(bootAges)
                frameTsNs
            }
            Mode.MONOTONIC -> {
                minAgeNs = windowMin(monoAges)
                frameTsNs + (nowBootNs - nowMonoNs)
            }
            Mode.DETECTING, Mode.ESTIMATED -> {
                val off = windowMin(bootAges) // = (boot − unknown base) + min latency
                minAgeNs = 0 // by construction the mapped time is the earliest plausible one
                frameTsNs + off
            }
        }
    }
}
