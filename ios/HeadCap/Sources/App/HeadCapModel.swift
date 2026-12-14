import Combine
import Foundation
import UIKit

enum StatusLevel {
    case neutral, good, warning, bad
}

/// UI-facing state. Everything heavy (ARKit callbacks, packet encoding, sockets) lives on background queues;
/// this class only samples their counters a couple of times per second.
@MainActor
final class HeadCapModel: ObservableObject {
    @Published private(set) var isStreaming = false
    @Published private(set) var trackingText = "Idle"
    @Published private(set) var trackingLevel: StatusLevel = .neutral
    @Published private(set) var faceTracked = false
    @Published private(set) var blendshapesValid = false
    @Published private(set) var sendRateHz = 0.0
    @Published private(set) var droppedPackets = 0
    @Published private(set) var thermalState = ProcessInfo.processInfo.thermalState
    @Published private(set) var networkStatus = "Not started"
    @Published private(set) var listenerStatus = "Not listening"
    @Published private(set) var pingsAnswered = 0
    @Published private(set) var message: String?
    /// IP learned from the most recent HPNG sender; the view copies it into the host field if that is empty.
    @Published private(set) var learnedHost: String?
    @Published private(set) var previewImage: UIImage?
    @Published var previewEnabled = false {
        didSet {
            controller.previewEnabled = previewEnabled
            if !previewEnabled { previewImage = nil }
        }
    }

    private let streamer: UDPStreamer
    private let responder = PingResponder()
    private let controller: ARCaptureController

    private var refreshTask: Task<Void, Never>?
    private var cancellables = Set<AnyCancellable>()
    private var rateSamples: [(t: TimeInterval, n: Int)] = []

    init() {
        let streamer = UDPStreamer()
        self.streamer = streamer
        self.controller = ARCaptureController(streamer: streamer)

        streamer.onStatus = { [weak self] text in
            Task { @MainActor in self?.networkStatus = text }
        }
        responder.onStatus = { [weak self] text in
            Task { @MainActor in self?.listenerStatus = text }
        }
        responder.onPingFrom = { [weak self] ip in
            Task { @MainActor in
                guard let self, self.learnedHost != ip else { return }
                self.learnedHost = ip
            }
        }
        controller.onPreview = { [weak self] cgImage in
            Task { @MainActor in
                guard let self, self.previewEnabled else { return }
                self.previewImage = UIImage(cgImage: cgImage)
            }
        }
        controller.onEvent = { [weak self] text, fatal in
            Task { @MainActor in
                guard let self else { return }
                self.message = text
                if fatal { self.stop() }
            }
        }

        NotificationCenter.default
            .publisher(for: ProcessInfo.thermalStateDidChangeNotification)
            .receive(on: DispatchQueue.main)
            .sink { [weak self] _ in
                self?.thermalState = ProcessInfo.processInfo.thermalState
            }
            .store(in: &cancellables)
    }

    // MARK: - lifecycle

    /// App became active: listen for pings (so the host can sync and we can learn its IP) and refresh the UI.
    func activate(host: String) {
        streamer.setHost(host)
        responder.start()
        thermalState = ProcessInfo.processInfo.thermalState
        guard refreshTask == nil else { return }
        refreshTask = Task { @MainActor [weak self] in
            while !Task.isCancelled {
                self?.refresh()
                try? await Task.sleep(nanoseconds: 500_000_000)
            }
        }
    }

    /// App went to the background: iOS suspends sockets and the AR session anyway.
    func deactivate() {
        refreshTask?.cancel()
        refreshTask = nil
        if !isStreaming { responder.stop() }
    }

    func updateHost(_ host: String) {
        streamer.setHost(host)
    }

    func start(host: String) {
        guard !isStreaming else { return }
        message = nil
        streamer.setHost(host)
        responder.start()
        do {
            try controller.start()
        } catch {
            message = error.localizedDescription
            return
        }
        UIApplication.shared.isIdleTimerDisabled = true     // keep the screen awake while streaming
        rateSamples.removeAll()
        isStreaming = true
    }

    func stop() {
        controller.stop()
        UIApplication.shared.isIdleTimerDisabled = false
        isStreaming = false
        sendRateHz = 0
        trackingText = "Idle"
        trackingLevel = .neutral
        faceTracked = false
        blendshapesValid = false
        previewImage = nil
    }

    // MARK: - periodic UI refresh (2 Hz)

    private func refresh() {
        let now = ProcessInfo.processInfo.systemUptime
        pingsAnswered = responder.answeredCount
        droppedPackets = streamer.droppedCount
        guard isStreaming else { return }

        let live = controller.liveState()

        rateSamples.append((now, streamer.sentCount))
        if rateSamples.count > 4 { rateSamples.removeFirst() }
        if let first = rateSamples.first, let last = rateSamples.last, last.t - first.t > 0.2 {
            sendRateHz = Double(last.n - first.n) / (last.t - first.t)
        }

        if live.lastFrameUptime == 0 || now - live.lastFrameUptime > 1.0 {
            trackingText = live.lastFrameUptime == 0 ? "Starting..." : "No AR frames"
            trackingLevel = .bad
            faceTracked = false
            blendshapesValid = false
        } else {
            let reason = TrackingText.reasonName(live.trackingReason)
            trackingText = TrackingText.stateName(live.trackingState) + (reason.isEmpty ? "" : " (\(reason))")
            switch TrackingStateCode(rawValue: live.trackingState) {
            case .normal: trackingLevel = .good
            case .limited: trackingLevel = .warning
            default: trackingLevel = .bad
            }
            faceTracked = live.faceTracked
            blendshapesValid = live.blendshapesValid
        }
    }
}

extension ProcessInfo.ThermalState {
    var displayName: String {
        switch self {
        case .nominal: return "Nominal"
        case .fair: return "Fair"
        case .serious: return "Serious"
        case .critical: return "Critical"
        @unknown default: return "Unknown"
        }
    }

    var level: StatusLevel {
        switch self {
        case .nominal: return .good
        case .fair: return .warning
        case .serious, .critical: return .bad
        @unknown default: return .neutral
        }
    }
}
