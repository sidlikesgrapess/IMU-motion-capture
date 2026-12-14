import Foundation
import Network
import os

/// UDP listener on port 39541. Answers every well-formed HPNG with an HPOG sent back to the sender
/// (address and port of the datagram), stamping `t_phone_s = ProcessInfo.systemUptime` as early as possible
/// in the receive callback. Also reports the sender's IP so the UI can auto-fill an empty host field.
/// All work is on a private serial queue.
final class PingResponder: @unchecked Sendable {
    private let queue = DispatchQueue(label: "headcap.udp.ping", qos: .userInitiated)

    // Only touched on `queue`:
    private var listener: NWListener?
    private var flows: [NWConnection] = []       // oldest first; keeps accepted UDP "connections" alive
    private var wantRunning = false
    private var generation = 0
    private static let maxFlows = 8

    private let answered = OSAllocatedUnfairLock(initialState: 0)
    var answeredCount: Int { answered.withLock { $0 } }

    var onStatus: (@Sendable (String) -> Void)?
    /// IP string of a ping sender. Called for every ping; the receiver decides whether to use it.
    var onPingFrom: (@Sendable (String) -> Void)?

    func start() {
        queue.async { [self] in
            wantRunning = true
            guard listener == nil else { return }
            startListener()
        }
    }

    func stop() {
        queue.async { [self] in
            wantRunning = false
            generation += 1
            listener?.stateUpdateHandler = nil
            listener?.cancel()
            listener = nil
            flows.forEach { $0.cancel() }
            flows.removeAll()
            onStatus?("Not listening")
        }
    }

    // MARK: - private (queue-confined)

    private func startListener() {
        generation += 1
        let gen = generation
        let params = NWParameters.udp
        params.allowLocalEndpointReuse = true
        guard let port = NWEndpoint.Port(rawValue: HCAP.pingPort) else { return }
        do {
            let l = try NWListener(using: params, on: port)
            listener = l
            l.stateUpdateHandler = { [weak self] state in
                guard let self, gen == self.generation else { return }
                switch state {
                case .ready:
                    self.onStatus?("Listening on UDP \(HCAP.pingPort)")
                case .failed(let error):
                    self.onStatus?("Listener failed: \(error.localizedDescription) -- retrying")
                    self.listener?.cancel()
                    self.listener = nil
                    self.retryLater(gen)
                case .waiting(let error):
                    self.onStatus?("Listener waiting: \(error.localizedDescription)")
                default:
                    break
                }
            }
            l.newConnectionHandler = { [weak self] conn in
                self?.accept(conn)
            }
            l.start(queue: queue)
        } catch {
            onStatus?("Cannot listen on \(HCAP.pingPort): \(error.localizedDescription) -- retrying")
            listener = nil
            retryLater(gen)
        }
    }

    private func retryLater(_ gen: Int) {
        queue.asyncAfter(deadline: .now() + 2.0) { [weak self] in
            guard let self, self.wantRunning, gen == self.generation, self.listener == nil else { return }
            self.startListener()
        }
    }

    private func accept(_ conn: NWConnection) {
        flows.append(conn)
        if flows.count > Self.maxFlows {
            flows.removeFirst().cancel()
        }
        conn.stateUpdateHandler = { [weak self, weak conn] state in
            switch state {
            case .failed, .cancelled:
                guard let self, let conn else { return }
                self.flows.removeAll { $0 === conn }
            default:
                break
            }
        }
        conn.start(queue: queue)
        receiveLoop(on: conn)
    }

    private func receiveLoop(on conn: NWConnection) {
        conn.receiveMessage { [weak self, weak conn] data, _, _, error in
            // Timestamp first, before any other work, to keep the sync sample tight.
            let tPhone = ProcessInfo.processInfo.systemUptime
            guard let self, let conn else { return }
            if let data, let request = PingPacket.parseRequest(data) {
                let reply = PingPacket.makeReply(to: request, tPhoneS: tPhone)
                conn.send(content: reply, completion: .idempotent)
                self.answered.withLock { $0 += 1 }
                if let ip = Self.ipString(from: conn.endpoint) {
                    self.onPingFrom?(ip)
                }
            }
            if error == nil {
                self.receiveLoop(on: conn)
            } else {
                conn.cancel()
                self.flows.removeAll { $0 === conn }
            }
        }
    }

    /// Extracts a clean IPv4/IPv6/host string (no interface scope, IPv4-mapped IPv6 unwrapped).
    static func ipString(from endpoint: NWEndpoint) -> String? {
        guard case let .hostPort(host, _) = endpoint else { return nil }
        switch host {
        case .ipv4(let a):
            return dotted(a.rawValue)
        case .ipv6(let a):
            let raw = [UInt8](a.rawValue)
            if raw.count == 16, raw[0..<10].allSatisfy({ $0 == 0 }), raw[10] == 0xFF, raw[11] == 0xFF {
                return dotted(Data(raw[12..<16]))
            }
            return stripScope(a.debugDescription)
        case .name(let name, _):
            return stripScope(name)
        @unknown default:
            return nil
        }
    }

    private static func dotted(_ d: Data) -> String? {
        let b = [UInt8](d)
        guard b.count == 4 else { return nil }
        return "\(b[0]).\(b[1]).\(b[2]).\(b[3])"
    }

    private static func stripScope(_ s: String) -> String {
        if let i = s.firstIndex(of: "%") { return String(s[..<i]) }
        return s
    }
}
