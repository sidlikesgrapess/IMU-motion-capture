import ARKit
import CoreImage
import os

enum HeadCapError: LocalizedError {
    case worldTrackingUnsupported
    case userFaceTrackingUnsupported

    var errorDescription: String? {
        switch self {
        case .worldTrackingUnsupported:
            return "ARKit world tracking is not supported on this device."
        case .userFaceTrackingUnsupported:
            return "This device does not support simultaneous world + face tracking "
                + "(ARWorldTrackingConfiguration.supportsUserFaceTracking is false). "
                + "A TrueDepth-camera iPhone with an A12 chip or newer is required."
        }
    }
}

/// Lock-protected snapshot read by the UI at a few Hz (the AR callback never touches the main thread).
struct LiveState: Sendable {
    var trackingState: UInt8 = 0
    var trackingReason: UInt8 = 0
    var faceTracked = false
    var blendshapesValid = false
    /// systemUptime at which the most recent ARFrame was processed (0 = none yet).
    var lastFrameUptime: TimeInterval = 0
    var frames = 0
}

/// Owns the ARSession. For every ARFrame it builds one HCAP v2 packet and hands it to `UDPStreamer`.
///
/// Threading: `session.delegateQueue` is a private serial queue, so every ARSessionDelegate callback, the packet
/// encoding and the hand-off to the network queue happen off the main thread. `start()/stop()` are called from main.
///
/// ---------------------------------------------------------------------------------------------------------
/// DEVICE FRAME (what `T_world_phone` means) -- see also README.md
/// ---------------------------------------------------------------------------------------------------------
/// `frame.camera.transform` is the pose of the REAR camera in ARKit's world, expressed in ARKit's fixed camera
/// frame, which is the sensor's native "landscape-right" frame and does NOT change with UI/device orientation
/// (ARKit never rotates `camera.transform`; only `viewMatrix(for:)` / `projectionMatrix(for:...)` take an
/// interface orientation). The app UI is nevertheless locked to portrait.
///
/// Camera frame axes, right-handed, metres:
///     +X : to the right in the (native landscape-right) camera image
///          = toward the BOTTOM edge of an upright portrait iPhone (Lightning/USB-C end)
///     +Y : up in the camera image = toward the RIGHT edge of an upright portrait iPhone (volume-button side is the left)
///     +Z : out of the screen toward the user (so the rear camera looks along -Z; the TrueDepth camera looks along +Z)
/// World frame: right-handed, +Y = up (opposite gravity, `worldAlignment = .gravity`), X/Z horizontal and
/// fixed by the device heading at session start (origin = device position at start). Metres.
/// The matrix is device->world, i.e. column 3 is the camera position and columns 0..2 are the camera axes in world.
///
/// ---------------------------------------------------------------------------------------------------------
/// TRACKING STATE MAPPING (HCAP tracking_state / tracking_reason) -- see Protocol/TrackingMapping.swift
/// ---------------------------------------------------------------------------------------------------------
///     .notAvailable -> 0 / 0         .normal -> 2 / 0
///     .limited(.initializing) -> 1 / 1     .limited(.excessiveMotion) -> 1 / 2
///     .limited(.insufficientFeatures) -> 1 / 3     .limited(.relocalizing) -> 1 / 4     other -> x / 255
final class ARCaptureController: NSObject, ARSessionDelegate, @unchecked Sendable {
    let session = ARSession()

    private let streamer: UDPStreamer
    private let delegateQueue = DispatchQueue(label: "headcap.ar.delegate", qos: .userInteractive)

    // delegateQueue-confined:
    private var seq: UInt32 = 0
    private var latestFace: ARFaceAnchor?
    private var latestFaceUptime: TimeInterval = 0
    private static let faceStaleSeconds: TimeInterval = 0.5

    private let live = OSAllocatedUnfairLock(initialState: LiveState())

    // Optional camera preview (off by default: converting frames costs CPU/heat).
    private let previewEnabledLock = OSAllocatedUnfairLock(initialState: false)
    private let previewBusy = OSAllocatedUnfairLock(initialState: false)
    private let previewQueue = DispatchQueue(label: "headcap.ar.preview", qos: .utility)
    private let ciContext = CIContext(options: [.cacheIntermediates: false])
    private static let previewEveryNthFrame = 6          // ~10 fps at 60 fps AR
    private static let previewWidthPx: CGFloat = 320

    var previewEnabled: Bool {
        get { previewEnabledLock.withLock { $0 } }
        set { previewEnabledLock.withLock { $0 = newValue } }
    }

    /// Called on a background queue with a small upright (portrait) preview image.
    var onPreview: (@Sendable (CGImage) -> Void)?
    /// Interruptions / failures. Called on a background queue. `fatal` = the session stopped producing frames.
    var onEvent: (@Sendable (_ message: String, _ fatal: Bool) -> Void)?

    init(streamer: UDPStreamer) {
        self.streamer = streamer
        super.init()
        session.delegateQueue = delegateQueue
        session.delegate = self
    }

    func liveState() -> LiveState { live.withLock { $0 } }

    // MARK: - control (call from main)

    func start() throws {
        guard ARWorldTrackingConfiguration.isSupported else { throw HeadCapError.worldTrackingUnsupported }
        guard ARWorldTrackingConfiguration.supportsUserFaceTracking else { throw HeadCapError.userFaceTrackingUnsupported }

        let config = ARWorldTrackingConfiguration()
        config.worldAlignment = .gravity
        config.userFaceTrackingEnabled = true        // front TrueDepth camera -> ARFaceAnchor, concurrently with rear world tracking
        config.planeDetection = []
        config.environmentTexturing = .none
        config.isLightEstimationEnabled = false      // less work per frame -> less heat

        // Reset per-run state on the delegate queue *before* run(), so it is ordered before the first callback.
        delegateQueue.async { [self] in
            seq = 0
            latestFace = nil
            latestFaceUptime = 0
        }
        live.withLock { $0 = LiveState() }
        session.run(config, options: [.resetTracking, .removeExistingAnchors])
    }

    func stop() {
        session.pause()
    }

    // MARK: - ARSessionDelegate (runs on delegateQueue)

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        let camera = frame.camera
        let codes = camera.trackingState.hcapCodes

        // Latest face anchor: prefer the one carried by this frame; otherwise the last one delivered through
        // didAdd/didUpdate if it is not stale.
        var face: ARFaceAnchor?
        for anchor in frame.anchors {
            if let f = anchor as? ARFaceAnchor { face = f; break }
        }
        if face == nil, let f = latestFace, frame.timestamp - latestFaceUptime < Self.faceStaleSeconds {
            face = f
        }

        let tracked = face?.isTracked ?? false
        var blendshapes: [Float]?
        if tracked, let face {
            blendshapes = ARKitBlendshapes.values(from: face)
        }

        let packet = HCAPPacket(
            device: HCAP.deviceIOS,
            trackingState: codes.state,
            trackingReason: codes.reason,
            faceTracked: tracked,
            seq: seq,
            tPhoneS: frame.timestamp,            // same clock as ProcessInfo.systemUptime (used for HPOG)
            transform: camera.transform,
            blendshapes: blendshapes
        )
        seq &+= 1
        streamer.send(packet.encode())

        let nowUp = ProcessInfo.processInfo.systemUptime
        live.withLock {
            $0.trackingState = codes.state
            $0.trackingReason = codes.reason
            $0.faceTracked = tracked
            $0.blendshapesValid = packet.blendshapesValid
            $0.lastFrameUptime = nowUp
            $0.frames += 1
        }

        if previewEnabled, live.withLock({ $0.frames }) % Self.previewEveryNthFrame == 0 {
            emitPreview(frame.capturedImage)
        }
    }

    func session(_ session: ARSession, didAdd anchors: [ARAnchor]) { ingest(anchors) }
    func session(_ session: ARSession, didUpdate anchors: [ARAnchor]) { ingest(anchors) }

    func session(_ session: ARSession, didRemove anchors: [ARAnchor]) {
        if anchors.contains(where: { $0 is ARFaceAnchor }) { latestFace = nil }
    }

    private func ingest(_ anchors: [ARAnchor]) {
        for anchor in anchors {
            if let f = anchor as? ARFaceAnchor {
                latestFace = f
                latestFaceUptime = ProcessInfo.processInfo.systemUptime
            }
        }
    }

    func session(_ session: ARSession, didFailWithError error: Error) {
        let nsError = error as NSError
        var message = "AR session failed: \(error.localizedDescription) (code \(nsError.code))"
        if nsError.domain == ARError.errorDomain, nsError.code == ARError.Code.cameraUnauthorized.rawValue {
            message = "Camera access denied. Enable it in Settings > HeadCap > Camera."
        }
        onEvent?(message, true)
    }

    func sessionWasInterrupted(_ session: ARSession) {
        onEvent?("AR session interrupted (app backgrounded or camera taken by another app)", false)
    }

    func sessionInterruptionEnded(_ session: ARSession) {
        onEvent?("AR session resumed", false)
    }

    /// Keep the world origin across interruptions: tracking reports limited/relocalizing instead of silently resetting.
    func sessionShouldAttemptRelocalization(_ session: ARSession) -> Bool { true }

    // MARK: - preview

    private func emitPreview(_ pixelBuffer: CVPixelBuffer) {
        let claimed = previewBusy.withLock { busy -> Bool in
            if busy { return false }
            busy = true
            return true
        }
        guard claimed else { return }
        previewQueue.async { [self] in
            defer { previewBusy.withLock { $0 = false } }
            // capturedImage is in the sensor's native landscape-right orientation; .right makes it upright in portrait.
            let image = CIImage(cvPixelBuffer: pixelBuffer).oriented(.right)
            let scale = Self.previewWidthPx / max(image.extent.width, 1)
            let scaled = image.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
            if let cg = ciContext.createCGImage(scaled, from: scaled.extent) {
                onPreview?(cg)
            }
        }
    }
}
