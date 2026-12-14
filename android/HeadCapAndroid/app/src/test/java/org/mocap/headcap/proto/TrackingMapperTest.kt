package org.mocap.headcap.proto

import org.junit.Assert.assertEquals
import org.junit.Test
import org.mocap.headcap.proto.TrackingMapper.ArState

class TrackingMapperTest {
    private val s = 1_000_000_000L

    // ARCore TrackingFailureReason ordinals
    private val NONE = 0
    private val INSUFFICIENT_LIGHT = 2
    private val EXCESSIVE_MOTION = 3
    private val INSUFFICIENT_FEATURES = 4
    private val CAMERA_UNAVAILABLE = 5

    @Test
    fun trackingIsLimitedWhileSettlingThenNormal() {
        val m = TrackingMapper(settleNs = s)
        m.map(ArState.TRACKING, NONE, 10 * s)
        assertEquals(1, m.state)
        assertEquals(0, m.reason)
        m.map(ArState.TRACKING, NONE, 10 * s + s / 2)
        assertEquals(1, m.state)
        m.map(ArState.TRACKING, NONE, 11 * s)
        assertEquals(2, m.state)
        assertEquals(0, m.reason)
    }

    @Test
    fun pausedIsNotAvailableWithFailureReason() {
        val m = TrackingMapper()
        for (r in listOf(NONE, INSUFFICIENT_LIGHT, EXCESSIVE_MOTION, INSUFFICIENT_FEATURES, CAMERA_UNAVAILABLE)) {
            m.map(ArState.PAUSED, r, 0)
            assertEquals(0, m.state)
            assertEquals(r, m.reason)
        }
    }

    @Test
    fun stoppedIsNotAvailable() {
        val m = TrackingMapper()
        m.map(ArState.STOPPED, NONE, 0)
        assertEquals(0, m.state)
        assertEquals(0, m.reason)
    }

    @Test
    fun regainingTrackingRestartsSettleWindow() {
        val m = TrackingMapper(settleNs = s)
        m.map(ArState.TRACKING, NONE, 0)
        m.map(ArState.TRACKING, NONE, 5 * s)
        assertEquals(2, m.state)
        m.map(ArState.PAUSED, EXCESSIVE_MOTION, 6 * s)
        assertEquals(0, m.state)
        assertEquals(EXCESSIVE_MOTION, m.reason)
        m.map(ArState.TRACKING, NONE, 7 * s)
        assertEquals(1, m.state)
        assertEquals(0, m.reason)
        m.map(ArState.TRACKING, NONE, 8 * s)
        assertEquals(2, m.state)
    }
}
