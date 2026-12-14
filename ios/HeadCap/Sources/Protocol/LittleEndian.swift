import Foundation

// Explicit little-endian byte helpers. Everything on the wire is little-endian (SPEC §3); these helpers
// never depend on the host CPU byte order and never do unaligned loads/stores.

extension Array where Element == UInt8 {
    mutating func putU16(_ v: UInt16, at o: Int) {
        for i in 0..<2 { self[o + i] = UInt8(truncatingIfNeeded: v >> (8 * i)) }
    }

    mutating func putU32(_ v: UInt32, at o: Int) {
        for i in 0..<4 { self[o + i] = UInt8(truncatingIfNeeded: v >> (8 * i)) }
    }

    mutating func putU64(_ v: UInt64, at o: Int) {
        for i in 0..<8 { self[o + i] = UInt8(truncatingIfNeeded: v >> (8 * i)) }
    }

    mutating func putF32(_ v: Float, at o: Int) { putU32(v.bitPattern, at: o) }

    mutating func putF64(_ v: Double, at o: Int) { putU64(v.bitPattern, at: o) }

    func getU32(at o: Int) -> UInt32 {
        var r: UInt32 = 0
        for i in 0..<4 { r |= UInt32(self[o + i]) << UInt32(8 * i) }
        return r
    }

    func getU64(at o: Int) -> UInt64 {
        var r: UInt64 = 0
        for i in 0..<8 { r |= UInt64(self[o + i]) << UInt64(8 * i) }
        return r
    }

    func getF32(at o: Int) -> Float { Float(bitPattern: getU32(at: o)) }

    func getF64(at o: Int) -> Double { Double(bitPattern: getU64(at: o)) }
}
