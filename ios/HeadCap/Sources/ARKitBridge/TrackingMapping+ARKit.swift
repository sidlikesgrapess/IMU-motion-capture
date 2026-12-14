import ARKit

/// ARKit -> HCAP tracking codes. Table is documented in Protocol/TrackingMapping.swift.
extension ARCamera.TrackingState {
    var hcapCodes: (state: UInt8, reason: UInt8) {
        switch self {
        case .notAvailable:
            return (TrackingStateCode.notAvailable.rawValue, TrackingReasonCode.noReason.rawValue)
        case .limited(let reason):
            return (TrackingStateCode.limited.rawValue, reason.hcapCode)
        case .normal:
            return (TrackingStateCode.normal.rawValue, TrackingReasonCode.noReason.rawValue)
        @unknown default:
            return (TrackingStateCode.notAvailable.rawValue, TrackingReasonCode.unknown.rawValue)
        }
    }
}

extension ARCamera.TrackingState.Reason {
    var hcapCode: UInt8 {
        switch self {
        case .initializing: return TrackingReasonCode.initializing.rawValue
        case .excessiveMotion: return TrackingReasonCode.excessiveMotion.rawValue
        case .insufficientFeatures: return TrackingReasonCode.insufficientFeatures.rawValue
        case .relocalizing: return TrackingReasonCode.relocalizing.rawValue
        @unknown default: return TrackingReasonCode.unknown.rawValue
        }
    }
}
