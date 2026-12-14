import Foundation

/// HCAP `tracking_state` / `tracking_reason` code tables (SPEC §5.4; reason is platform specific).
///
///     ARCamera.TrackingState            tracking_state   tracking_reason
///     .notAvailable                           0                0
///     .limited(.initializing)                 1                1
///     .limited(.excessiveMotion)              1                2
///     .limited(.insufficientFeatures)         1                3
///     .limited(.relocalizing)                 1                4
///     .limited(<unknown future reason>)       1              255
///     .normal                                 2                0
///
/// The ARKit -> code mapping lives in ARKitBridge/TrackingMapping+ARKit.swift; this file is ARKit-free
/// so it can be unit-tested and mirrored in host/mocap/protocol.py.
enum TrackingStateCode: UInt8 {
    case notAvailable = 0
    case limited = 1
    case normal = 2
}

enum TrackingReasonCode: UInt8 {
    case noReason = 0
    case initializing = 1
    case excessiveMotion = 2
    case insufficientFeatures = 3
    case relocalizing = 4
    case unknown = 255
}

enum TrackingText {
    static func stateName(_ code: UInt8) -> String {
        switch TrackingStateCode(rawValue: code) {
        case .notAvailable: return "Not available"
        case .limited: return "Limited"
        case .normal: return "Normal"
        case nil: return "Unknown (\(code))"
        }
    }

    static func reasonName(_ code: UInt8) -> String {
        switch TrackingReasonCode(rawValue: code) {
        case .noReason: return ""
        case .initializing: return "initializing"
        case .excessiveMotion: return "excessive motion"
        case .insufficientFeatures: return "insufficient features"
        case .relocalizing: return "relocalizing"
        case .unknown: return "unknown reason"
        case nil: return "reason \(code)"
        }
    }
}
