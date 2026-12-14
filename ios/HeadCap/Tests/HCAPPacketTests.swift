import XCTest
import simd

/// Byte-exact checks of the HCAP v2 encoder (SPEC §5.4). Expected values are written out as literal
/// bytes so the tests do not depend on the encoder's own helpers or the CPU byte order.
final class HCAPPacketTests: XCTestCase {

    private func bytes(_ p: HCAPPacket) -> [UInt8] { [UInt8](p.encode()) }

    func testPacketSizeIs296() {
        XCTAssertEqual(HCAP.packetSize, 296)
        XCTAssertEqual(HCAPPacket().encode().count, 296)
        // 88-byte header + 52 x f32
        XCTAssertEqual(HCAP.Offset.blendshapes + 4 * HCAP.blendshapeCount, 296)
        // 24-byte header + 16 x f32 transform
        XCTAssertEqual(HCAP.Offset.transform + 4 * 16, HCAP.Offset.blendshapes)
    }

    func testOffsetsMatchSpec() {
        XCTAssertEqual(HCAP.Offset.magic, 0)
        XCTAssertEqual(HCAP.Offset.version, 4)
        XCTAssertEqual(HCAP.Offset.device, 5)
        XCTAssertEqual(HCAP.Offset.trackingState, 6)
        XCTAssertEqual(HCAP.Offset.trackingReason, 7)
        XCTAssertEqual(HCAP.Offset.flags, 8)
        XCTAssertEqual(HCAP.Offset.pad, 9)
        XCTAssertEqual(HCAP.Offset.seq, 12)
        XCTAssertEqual(HCAP.Offset.tPhoneS, 16)
        XCTAssertEqual(HCAP.Offset.transform, 24)
        XCTAssertEqual(HCAP.Offset.blendshapes, 88)
    }

    func testMagicVersionDevice() {
        let b = bytes(HCAPPacket())
        XCTAssertEqual(Array(b[0..<4]), [0x48, 0x43, 0x41, 0x50])     // "HCAP"
        XCTAssertEqual(String(decoding: b[0..<4], as: UTF8.self), "HCAP")
        XCTAssertEqual(b[4], 2)
        XCTAssertEqual(b[5], 0)                                        // iOS
    }

    func testStateReasonFlagsAndPadding() {
        var p = HCAPPacket()
        p.trackingState = 2
        p.trackingReason = 3
        p.faceTracked = true
        p.blendshapes = [Float](repeating: 0.5, count: 52)
        let b = bytes(p)
        XCTAssertEqual(b[6], 2)
        XCTAssertEqual(b[7], 3)
        XCTAssertEqual(b[8], 0b11)
        XCTAssertEqual(Array(b[9..<12]), [0, 0, 0])
    }

    func testFlagCombinations() {
        var p = HCAPPacket()
        XCTAssertEqual(bytes(p)[8], 0)
        p.faceTracked = true
        XCTAssertEqual(bytes(p)[8], 0b01)
        p.blendshapes = [Float](repeating: 0, count: 52)
        XCTAssertEqual(bytes(p)[8], 0b11)
        p.faceTracked = false
        XCTAssertEqual(bytes(p)[8], 0b10)
    }

    func testSeqIsLittleEndian() {
        var p = HCAPPacket()
        p.seq = 0x0403_0201
        XCTAssertEqual(Array(bytes(p)[12..<16]), [0x01, 0x02, 0x03, 0x04])
        p.seq = UInt32.max
        XCTAssertEqual(Array(bytes(p)[12..<16]), [0xFF, 0xFF, 0xFF, 0xFF])
    }

    func testTimestampIsLittleEndianFloat64() {
        var p = HCAPPacket()
        p.tPhoneS = 1.0   // IEEE-754 0x3FF0_0000_0000_0000
        XCTAssertEqual(Array(bytes(p)[16..<24]), [0, 0, 0, 0, 0, 0, 0xF0, 0x3F])
        p.tPhoneS = 123_456.789_012
        let b = bytes(p)
        var bits: UInt64 = 0
        for i in 0..<8 { bits |= UInt64(b[16 + i]) << UInt64(8 * i) }
        XCTAssertEqual(Double(bitPattern: bits), 123_456.789_012)
    }

    func testFloat32EndiannessKnownPattern() {
        var p = HCAPPacket()
        p.transform = simd_float4x4(diagonal: SIMD4<Float>(repeating: 1))
        let b = bytes(p)
        // identity: element 0 (col0,row0) is 1.0f = 00 00 80 3F
        XCTAssertEqual(Array(b[24..<28]), [0x00, 0x00, 0x80, 0x3F])
        // element 1 (col0,row1) is 0.0f
        XCTAssertEqual(Array(b[28..<32]), [0, 0, 0, 0])
    }

    func testTransformIsColumnMajor() {
        // Column c holds the values 4c+1 ... 4c+4, so a column-major dump reads 1,2,...,16.
        let m = simd_float4x4(columns: (
            SIMD4<Float>(1, 2, 3, 4),
            SIMD4<Float>(5, 6, 7, 8),
            SIMD4<Float>(9, 10, 11, 12),
            SIMD4<Float>(13, 14, 15, 16)
        ))
        var p = HCAPPacket()
        p.transform = m
        let b = bytes(p)
        for i in 0..<16 {
            XCTAssertEqual(b.getF32(at: 24 + 4 * i), Float(i + 1), "transform element \(i)")
        }
    }

    func testTranslationIsInLastColumn() {
        var m = matrix_identity_float4x4
        m.columns.3 = SIMD4<Float>(1.5, -2.5, 3.5, 1)
        var p = HCAPPacket()
        p.transform = m
        let b = bytes(p)
        // translation = elements 12,13,14 -> offsets 24 + 48 ...
        XCTAssertEqual(b.getF32(at: 24 + 4 * 12), 1.5)
        XCTAssertEqual(b.getF32(at: 24 + 4 * 13), -2.5)
        XCTAssertEqual(b.getF32(at: 24 + 4 * 14), 3.5)
        XCTAssertEqual(b.getF32(at: 24 + 4 * 15), 1)
    }

    func testBlendshapesWrittenInOrder() {
        var p = HCAPPacket()
        p.faceTracked = true
        p.blendshapes = (0..<52).map { Float($0) * 0.01 }
        let b = bytes(p)
        for i in 0..<52 {
            XCTAssertEqual(b.getF32(at: 88 + 4 * i), Float(i) * 0.01, "blendshape \(i)")
        }
        XCTAssertEqual(b.count, 296)
    }

    func testBlendshapesAreZeroWhenNil() {
        var p = HCAPPacket()
        p.faceTracked = true
        p.blendshapes = nil
        let b = bytes(p)
        XCTAssertEqual(b[8], 0b01)
        XCTAssertTrue(b[88..<296].allSatisfy { $0 == 0 })
    }

    func testWrongBlendshapeCountIsRejected() {
        var p = HCAPPacket()
        p.blendshapes = [Float](repeating: 1, count: 51)
        let b = bytes(p)
        XCTAssertEqual(b[8] & 0b10, 0, "bit1 must stay clear when the blendshape array is not exactly 52 long")
        XCTAssertTrue(b[88..<296].allSatisfy { $0 == 0 })
        XCTAssertEqual(b.count, 296)
    }

    func testEncodingIsDeterministicAndIndependent() {
        var p = HCAPPacket()
        p.seq = 7
        let a = p.encode()
        p.seq = 8
        let c = p.encode()
        XCTAssertNotEqual(a, c)
        XCTAssertEqual(a.count, c.count)
        XCTAssertEqual(Array(a[12..<16]), [7, 0, 0, 0])
        XCTAssertEqual(Array(c[12..<16]), [8, 0, 0, 0])
    }
}
