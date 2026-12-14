package org.mocap.headcap

/**
 * Live counters/status written by the worker threads (each field has a single writer) and polled by the UI.
 * Rates (Hz) are computed by the UI from counter deltas, so the hot paths only increment.
 */
class Stats {
    // Engine (AR thread)
    @Volatile var engineState: String = "idle"
    @Volatile var lastError: String? = null
    @Volatile var arFrames: Long = 0
    @Volatile var arTracking: String = "-"          // ARCore TrackingState name
    @Volatile var arFailureReason: String = "-"     // ARCore TrackingFailureReason name
    @Volatile var trackingCode: Int = 0             // HCAP tracking_state sent
    @Volatile var trackingReasonCode: Int = 0       // HCAP tracking_reason sent
    @Volatile var clockMode: String = "-"
    @Volatile var clockMinAgeMs: Double = Double.NaN
    @Volatile var cameraInfo: String = "-"
    @Volatile var sensorOrientation: Int = -1
    @Volatile var timestampSource: String = "-"
    @Volatile var frameCheckDeg: Double = Double.NaN // device-frame vs display-oriented pose (portrait) angle
    @Volatile var cameraLosses: Long = 0
    @Volatile var seq: Int = 0
    @Volatile var queueDrops: Long = 0
    @Volatile var lastPosition: String = "-"

    // Sender thread
    @Volatile var packetsSent: Long = 0
    @Volatile var sendErrors: Long = 0
    @Volatile var hostResolved: String = "(no host)"

    // Ping thread
    @Volatile var pings: Long = 0
    @Volatile var lastPingBootNs: Long = 0
    @Volatile var lastPingFrom: String = "-"
    @Volatile var pingError: String? = null

    // Experimental face
    @Volatile var faceStatus: String = "off"
    @Volatile var faceFrames: Long = 0
}
