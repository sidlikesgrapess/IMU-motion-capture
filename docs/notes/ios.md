# Notes: iOS app (ios/HeadCap)

Status: **written, never compiled, never run, never tested on a device.** Authored on Windows with no Mac. Everything below
is an unverified assumption or risk to check at first build.

## Build / toolchain risks

1. **Compile errors are likely** (typos, SDK signature drift). Highest-risk spots: `ARCaptureController` delegate signatures,
   `NWListener`/`NWConnection` closure `Sendable` annotations in newer SDKs, `OSAllocatedUnfairLock.withLock` use,
   SwiftUI `onChange(of:)` two-parameter form (needs iOS 17 SDK, present).
2. Project is forced to **Swift 5 language mode** (`SWIFT_VERSION: 5.0`, `SWIFT_STRICT_CONCURRENCY: minimal`) because the
   code shares mutable state across queues with `@unchecked Sendable` classes and would not pass Swift 6 strict checking.
   Xcode 26 may emit concurrency warnings; they should not be errors in this mode.
3. XcodeGen details not verified: generated `Info.plist` merge (`info.properties`), the unit-test target compiling source
   folders directly (`Sources/Protocol`, `Sources/ARKitBridge`) with no host app, `GENERATE_INFOPLIST_FILE` on the test
   bundle, and the scheme `build.targets` entry `HeadCapTests: [test]`.
4. iPhone 17 runs iOS 26 -> needs Xcode 26 device support. Deployment target is iOS 17 (APIs used all exist there).
5. `ci/ios-build.yml` is a template, never executed; runner image / Xcode / simulator selection may need edits.
6. The unit tests import ARKit (to check `ARFaceAnchor.BlendShapeLocation.rawValue == name` and the TrackingState mapping)
   inside a host-less logic-test bundle on the Simulator. ARKit headers are in the Simulator SDK, so it should compile; if it
   does not, drop `BlendshapeAndMappingTests.swift`'s ARKit tests and remove `Sources/ARKitBridge` from the test target.

## ARKit behaviour assumptions (unverified)

* `ARWorldTrackingConfiguration.userFaceTrackingEnabled = true` delivers `ARFaceAnchor` through `session(_:didAdd/didUpdate:)`
  and/or `frame.anchors`. The code accepts either (prefers `frame.anchors`, falls back to the last delegate anchor < 0.5 s old).
  If neither ever delivers an anchor, `face_tracked` stays 0 -- check first.
* Face-tracking frame rate with simultaneous world tracking may be lower than the 60 Hz world frames, so blendshapes repeat
  between updates (HCAP carries the latest values every frame; the host should not assume 60 Hz independent samples).
* `ARFaceAnchor.isTracked` becomes false when the face is lost; the anchor may persist with stale coefficients, so they are
  zeroed (bit1 = 0) in that case.
* **Left/right blendshape naming**: ARKit documents `eyeBlinkLeft` etc. from the *subject's* perspective (mirrored relative
  to a non-selfie view). Values are forwarded untouched; the VMC/Blender consumers must be checked on a real face.
* `ARFrame.timestamp` base == `ProcessInfo.systemUptime` == `CACurrentMediaTime()` (documented/commonly relied on, not measured
  here). If they differ by a constant the HPOG offset estimate absorbs it only if HCAP and HPOG really use the same base --
  verify with an offset-vs-time plot on the host: jitter < 5 ms and no step between HCAP-derived and HPOG-derived times.
* Camera frame axes: derived from Apple's statement that `camera.transform` follows the native landscape-right orientation.
  Axis table and nominal `R_seg_phone` in README are derived by hand; verify with the on-device check in the README.
* Rear-camera optical centre vs. phone centre lever arm is not modelled (host config `p_seg_phone`).
* `sessionShouldAttemptRelocalization = true`: after an interruption ARKit reports limited/relocalizing and tries to keep the
  old world origin. If relocalization never succeeds the app does not auto-reset; the user must Stop/Start (which resets the world).
* Default `ARWorldTrackingConfiguration.videoFormat` is used (no explicit lower-resolution/fps selection). If heat is a problem,
  pick a smaller `supportedVideoFormats` entry in `ARCaptureController.start()`; not tried (some formats may be unsupported
  together with user face tracking).
* Preview conversion assumes `capturedImage` is landscape-right (`CIImage.oriented(.right)` gives portrait-upright).

## Network assumptions (unverified)

* HPOG is sent via the `NWConnection` that `NWListener` creates for the sender's 4-tuple. Assumed: the datagram leaves from
  UDP port 39541 to the sender's address/port. If the host's socket filters on source port, this is where to look.
* Local Network permission: first UDP traffic (listener or send) triggers the prompt; if denied, `NWConnection` goes to
  `.waiting` and the UI shows it. Not exercised.
* Auto-fill of the host IP uses the ping's source address; behind NAT/VPN/multiple NICs this may be a different address than the
  one reachable from the phone's side (it is the address the ping came from, so normally correct).
* UDP packets are dropped (counted as "Dropped") when no host is set / socket not ready / more than 256 sends are in flight.
* The listener is stopped when the app is backgrounded and not streaming; iOS suspends sockets in the background in any case.

## Deviations / issues relative to SPEC.md (SPEC not edited)

1. SPEC §5.4 asks the app README to document the device frame; done (README), but the host-side nominal `R_seg_phone`
   derived there should be reviewed by the calibration author.
2. SPEC has no "session restarted / world reset" marker in HCAP. The app resets `seq` to 0 on Start (and the ARKit world origin
   resets), so the host can detect it from a seq decrease. Suggest the host treats that as an AR-world reset.
3. `tracking_reason` code table (SPEC leaves it platform specific): 0 none, 1 initializing, 2 excessive motion,
   3 insufficient features, 4 relocalizing, 255 unknown. The host's `protocol.py` should mirror it (Android uses its own table).
4. `flags` bit1 (blendshapes valid) is set exactly when the 52 values are present, i.e. whenever the face is tracked; bit0 and bit1
   therefore move together on iOS.
5. HPOG is answered whenever the app is in the foreground, not only while streaming (so time sync can converge before Start).
6. The 52-name list in `BlendshapeNames.swift` is checked only against itself (sorted, unique, 52) and against ARKit's rawValues;
   it has not been diffed against `host/mocap/protocol.py::ARKIT_BLENDSHAPES` (written by another author). Diff them.
