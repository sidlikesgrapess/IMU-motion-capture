import Foundation
import Network
import os

/// Sends HCAP datagrams to `host:39540` over a connected UDP NWConnection.
/// All Network.framework work happens on a private serial queue (never the main thread).
/// Thread-safe: `setHost`, `send` and `stop` may be called from any thread.
final class UDPStreamer: @unchecked Sendable {
    private let queue = DispatchQueue(label: "headcap.udp.tx", qos: .userInitiated)

    // Only touched on `queue`:
    private var connection: NWConnection?
    private var host = ""
    private var ready = false
    private var inFlight = 0
    private var generation = 0
    private static let maxInFlight = 256

    // Counters readable from any thread.
    private let counters = OSAllocatedUnfairLock(initialState: Counters())
    private struct Counters {
        var sent = 0
        var dropped = 0
        var errors = 0
    }

    /// Human readable connection status; called on a background queue.
    var onStatus: (@Sendable (String) -> Void)?

    var sentCount: Int { counters.withLock { $0.sent } }
    var droppedCount: Int { counters.withLock { $0.dropped } }

    func setHost(_ newHost: String) {
        let trimmed = newHost.trimmingCharacters(in: .whitespacesAndNewlines)
        queue.async { [self] in
            guard trimmed != host || connection == nil else { return }
            host = trimmed
            reconnect()
        }
    }

    /// Fire-and-forget. Dropped (and counted) if no host is set, the socket is not ready, or the send queue is backed up.
    func send(_ data: Data) {
        queue.async { [self] in
            guard ready, let connection, inFlight < Self.maxInFlight else {
                counters.withLock { $0.dropped += 1 }
                return
            }
            inFlight += 1
            connection.send(content: data, completion: .contentProcessed { [weak self] error in
                // Runs on `queue` (the queue the connection was started on).
                guard let self else { return }
                self.inFlight -= 1
                self.counters.withLock {
                    if error == nil { $0.sent += 1 } else { $0.errors += 1 }
                }
            })
        }
    }

    func stop() {
        queue.async { [self] in
            generation += 1
            connection?.cancel()
            connection = nil
            ready = false
            host = ""
            inFlight = 0
            onStatus?("Stopped")
        }
    }

    // MARK: - private (queue-confined)

    private func reconnect() {
        generation += 1
        let gen = generation
        connection?.stateUpdateHandler = nil
        connection?.cancel()
        connection = nil
        ready = false
        inFlight = 0

        guard !host.isEmpty, let port = NWEndpoint.Port(rawValue: HCAP.hostPort) else {
            onStatus?("No host set -- enter the PC's IP or wait for its first ping")
            return
        }

        let conn = NWConnection(host: NWEndpoint.Host(host), port: port, using: .udp)
        connection = conn
        onStatus?("Connecting to \(host):\(HCAP.hostPort)...")
        conn.stateUpdateHandler = { [weak self] state in
            // Runs on `queue`.
            guard let self, gen == self.generation else { return }
            switch state {
            case .ready:
                self.ready = true
                self.onStatus?("Sending to \(self.host):\(HCAP.hostPort)")
            case .waiting(let error):
                // e.g. Local Network permission denied, or no route (Wi-Fi off).
                self.ready = false
                self.onStatus?("Waiting: \(error.localizedDescription) (check Wi-Fi and Local Network permission)")
            case .failed(let error):
                self.ready = false
                self.onStatus?("Failed: \(error.localizedDescription) -- retrying")
                self.queue.asyncAfter(deadline: .now() + 1.0) { [weak self] in
                    guard let self, gen == self.generation else { return }
                    self.reconnect()
                }
            case .cancelled:
                self.ready = false
            default:
                break
            }
        }
        conn.start(queue: queue)
    }
}
