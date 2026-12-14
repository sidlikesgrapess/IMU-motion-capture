package org.mocap.headcap.proto

/**
 * ARCore camera tracking state → HCAP tracking_state / tracking_reason (SPEC §5.4). Pure Kotlin.
 *
 * ARCore's documentation says that if the camera's tracking state is anything other than TRACKING "the pose should
 * not be considered useful" (in PAUSED it is the frozen last pose). Sending such a pose as "limited" would make the
 * host's root KF (SPEC §9.7: limited = inflated noise, still used) pull towards a stale position, so:
 *
 * | ARCore                                   | tracking_state | tracking_reason                      |
 * |------------------------------------------|----------------|--------------------------------------|
 * | TRACKING, first [settleNs] after (re)gain | 1 limited      | 0                                    |
 * | TRACKING, otherwise                       | 2 normal       | 0                                    |
 * | PAUSED (any TrackingFailureReason)        | 0 not avail.   | TrackingFailureReason.ordinal        |
 * | STOPPED                                   | 0 not avail.   | TrackingFailureReason.ordinal (≈0)   |
 *
 * The "limited" window covers ARCore's well-known pose corrections right after initialisation and after
 * relocalisation (tracking regained), which is exactly the case where the host should inflate the noise.
 *
 * TrackingFailureReason ordinals (ARCore 1.47): NONE=0, BAD_STATE=1, INSUFFICIENT_LIGHT=2, EXCESSIVE_MOTION=3,
 * INSUFFICIENT_FEATURES=4, CAMERA_UNAVAILABLE=5.
 */
class TrackingMapper(private val settleNs: Long = 1_000_000_000L) {
    enum class ArState { TRACKING, PAUSED, STOPPED }

    /** Result of the last [map] call (avoids allocating a pair per frame). */
    var state: Int = Hcap.TRACKING_NOT_AVAILABLE
        private set
    var reason: Int = 0
        private set

    private var trackingSinceNs = Long.MIN_VALUE
    private var wasTracking = false

    fun reset() {
        wasTracking = false
        trackingSinceNs = Long.MIN_VALUE
        state = Hcap.TRACKING_NOT_AVAILABLE
        reason = 0
    }

    fun map(arState: ArState, failureReasonOrdinal: Int, nowNs: Long) {
        when (arState) {
            ArState.TRACKING -> {
                if (!wasTracking) {
                    wasTracking = true
                    trackingSinceNs = nowNs
                }
                state = if (nowNs - trackingSinceNs < settleNs) Hcap.TRACKING_LIMITED else Hcap.TRACKING_NORMAL
                reason = 0
            }
            ArState.PAUSED, ArState.STOPPED -> {
                wasTracking = false
                state = Hcap.TRACKING_NOT_AVAILABLE
                reason = failureReasonOrdinal.coerceIn(0, 255)
            }
        }
    }
}
