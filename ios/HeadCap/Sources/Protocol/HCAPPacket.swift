import Foundation
import simd

/// HCAP v2 -- phone -> host UDP packet (SPEC §5.4). 296 bytes, little-endian, one per ARFrame.
///
///     off  size  field
///       0     4  magic 'H','C','A','P'
///       4     1  version = 2
///       5     1  device: 0 = iOS/ARKit
///       6     1  tracking_state: 0 not available, 1 limited, 2 normal
///       7     1  tracking_reason (platform specific, 0 = none) -- see TrackingMapping.swift
///       8     1  flags: bit0 face_tracked, bit1 blendshapes valid
///       9     3  pad (0)
///      12     4  u32 seq
///      16     8  f64 t_phone_s (ARFrame.timestamp, seconds; same clock as ProcessInfo.systemUptime)
///      24    64  f32[16] T_world_phone, COLUMN-major (ARKit camera.transform), native ARKit world (Y-up)
///      88   208  f32[52] blendshapes, ARKit alphabetical order (zeros if not valid)
enum HCAP {
    static let magic: [UInt8] = [0x48, 0x43, 0x41, 0x50]    // "HCAP"
    static let version: UInt8 = 2
    static let deviceIOS: UInt8 = 0
    static let packetSize = 296
    static let blendshapeCount = 52

    /// Destination UDP port on the host.
    static let hostPort: UInt16 = 39540
    /// UDP port this app listens on for HPNG pings.
    static let pingPort: UInt16 = 39541

    enum Offset {
        static let magic = 0
        static let version = 4
        static let device = 5
        static let trackingState = 6
        static let trackingReason = 7
        static let flags = 8
        static let pad = 9            // 3 bytes
        static let seq = 12
        static let tPhoneS = 16
        static let transform = 24     // 16 x f32, column-major
        static let blendshapes = 88   // 52 x f32
    }

    enum Flag {
        static let faceTracked: UInt8 = 1 << 0
        static let blendshapesValid: UInt8 = 1 << 1
    }
}

struct HCAPPacket {
    var device: UInt8 = HCAP.deviceIOS
    var trackingState: UInt8 = 0
    var trackingReason: UInt8 = 0
    /// flags bit0
    var faceTracked = false
    var seq: UInt32 = 0
    var tPhoneS: Double = 0
    /// Pose of the physical device (ARKit camera frame), device -> ARKit world. Encoded column-major.
    var transform: simd_float4x4 = matrix_identity_float4x4
    /// Exactly 52 values in ARKit order, or nil. flags bit1 is set iff exactly 52 values are supplied.
    var blendshapes: [Float]? = nil

    var blendshapesValid: Bool { blendshapes?.count == HCAP.blendshapeCount }

    var flags: UInt8 {
        var f: UInt8 = 0
        if faceTracked { f |= HCAP.Flag.faceTracked }
        if blendshapesValid { f |= HCAP.Flag.blendshapesValid }
        return f
    }

    func encode() -> Data {
        var b = [UInt8](repeating: 0, count: HCAP.packetSize)
        typealias O = HCAP.Offset
        b.replaceSubrange(O.magic..<(O.magic + 4), with: HCAP.magic)
        b[O.version] = HCAP.version
        b[O.device] = device
        b[O.trackingState] = trackingState
        b[O.trackingReason] = trackingReason
        b[O.flags] = flags
        // b[9..<12] stay 0 (pad)
        b.putU32(seq, at: O.seq)
        b.putF64(tPhoneS, at: O.tPhoneS)
        // simd matrices are stored column by column: transform[c] is column c, [r] is row r.
        for col in 0..<4 {
            let column = transform[col]
            for row in 0..<4 {
                b.putF32(column[row], at: O.transform + 4 * (col * 4 + row))
            }
        }
        if let bs = blendshapes, bs.count == HCAP.blendshapeCount {
            for i in 0..<HCAP.blendshapeCount {
                b.putF32(bs[i], at: O.blendshapes + 4 * i)
            }
        }
        return Data(b)
    }
}
