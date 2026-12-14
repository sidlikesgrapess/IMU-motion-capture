import Foundation

/// Phone time sync (SPEC §5.5).
///
/// Host -> phone  HPNG (16 B): 'H','P','N','G', u32 ping_seq, f64 t_host_s
/// Phone -> host  HPOG (24 B): 'H','P','O','G', u32 ping_seq, f64 t_host_s (echo), f64 t_phone_s
///
/// `t_phone_s` MUST use the same clock as HCAP `t_phone_s` (ARFrame.timestamp), i.e. the system
/// uptime clock: `ProcessInfo.processInfo.systemUptime` (== CACurrentMediaTime() == mach_absolute_time based).
enum PingPacket {
    static let requestMagic: [UInt8] = [0x48, 0x50, 0x4E, 0x47]   // "HPNG"
    static let replyMagic: [UInt8] = [0x48, 0x50, 0x4F, 0x47]     // "HPOG"
    static let requestSize = 16
    static let replySize = 24

    struct Request: Equatable {
        var seq: UInt32
        var tHostS: Double
    }

    /// Returns nil unless `data` starts with a well-formed HPNG request (trailing bytes are tolerated).
    static func parseRequest(_ data: Data) -> Request? {
        let b = [UInt8](data)   // copy: avoids Data slice index (startIndex != 0) pitfalls
        guard b.count >= requestSize, Array(b[0..<4]) == requestMagic else { return nil }
        return Request(seq: b.getU32(at: 4), tHostS: b.getF64(at: 8))
    }

    static func makeReply(to request: Request, tPhoneS: Double) -> Data {
        var b = [UInt8](repeating: 0, count: replySize)
        b.replaceSubrange(0..<4, with: replyMagic)
        b.putU32(request.seq, at: 4)
        b.putF64(request.tHostS, at: 8)
        b.putF64(tPhoneS, at: 16)
        return Data(b)
    }
}
