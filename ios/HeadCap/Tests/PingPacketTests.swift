import XCTest

final class PingPacketTests: XCTestCase {

    private func makeRequest(seq: UInt32, tHost: Double, extra: Int = 0) -> Data {
        var b: [UInt8] = [0x48, 0x50, 0x4E, 0x47]                       // "HPNG"
        for i in 0..<4 { b.append(UInt8(truncatingIfNeeded: seq >> UInt32(8 * i))) }
        let bits = tHost.bitPattern
        for i in 0..<8 { b.append(UInt8(truncatingIfNeeded: bits >> UInt64(8 * i))) }
        b.append(contentsOf: [UInt8](repeating: 0xEE, count: extra))
        return Data(b)
    }

    func testParseValidRequest() throws {
        let req = try XCTUnwrap(PingPacket.parseRequest(makeRequest(seq: 0x0102_0304, tHost: 12345.6789)))
        XCTAssertEqual(req.seq, 0x0102_0304)
        XCTAssertEqual(req.tHostS, 12345.6789)
    }

    func testParseToleratesTrailingBytes() {
        XCTAssertNotNil(PingPacket.parseRequest(makeRequest(seq: 1, tHost: 1, extra: 5)))
    }

    func testParseHandlesDataSlices() throws {
        // A Data slice has startIndex != 0; parsing must not assume zero-based indices.
        let padded = Data([0xAA, 0xBB]) + makeRequest(seq: 9, tHost: 2.5)
        let slice = padded.dropFirst(2)
        XCTAssertEqual(slice.startIndex, 2)
        let req = try XCTUnwrap(PingPacket.parseRequest(slice))
        XCTAssertEqual(req.seq, 9)
        XCTAssertEqual(req.tHostS, 2.5)
    }

    func testParseRejectsBadMagicAndShortPackets() {
        var bad = makeRequest(seq: 1, tHost: 1)
        bad[0] = 0x58
        XCTAssertNil(PingPacket.parseRequest(bad))
        XCTAssertNil(PingPacket.parseRequest(Data(makeRequest(seq: 1, tHost: 1).prefix(15))))
        XCTAssertNil(PingPacket.parseRequest(Data()))
        // An HPOG must not be mistaken for an HPNG.
        let reply = PingPacket.makeReply(to: .init(seq: 1, tHostS: 1), tPhoneS: 2)
        XCTAssertNil(PingPacket.parseRequest(reply))
    }

    func testReplyLayout() {
        let reply = [UInt8](PingPacket.makeReply(to: .init(seq: 0x0A0B_0C0D, tHostS: 1.0), tPhoneS: 2.0))
        XCTAssertEqual(reply.count, 24)
        XCTAssertEqual(Array(reply[0..<4]), [0x48, 0x50, 0x4F, 0x47])            // "HPOG"
        XCTAssertEqual(Array(reply[4..<8]), [0x0D, 0x0C, 0x0B, 0x0A])            // seq, little-endian
        XCTAssertEqual(Array(reply[8..<16]), [0, 0, 0, 0, 0, 0, 0xF0, 0x3F])     // 1.0 as f64 LE (echo of t_host_s)
        XCTAssertEqual(Array(reply[16..<24]), [0, 0, 0, 0, 0, 0, 0x00, 0x40])    // 2.0 as f64 LE (t_phone_s)
    }

    func testEchoIsBitExact() throws {
        let tHost = 987_654.321_098_765
        let req = try XCTUnwrap(PingPacket.parseRequest(makeRequest(seq: 77, tHost: tHost)))
        let reply = [UInt8](PingPacket.makeReply(to: req, tPhoneS: 5.0))
        XCTAssertEqual(reply.getF64(at: 8).bitPattern, tHost.bitPattern)
        XCTAssertEqual(reply.getU32(at: 4), 77)
        XCTAssertEqual(reply.getF64(at: 16), 5.0)
    }
}
