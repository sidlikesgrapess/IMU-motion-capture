# HeadCap (iOS) -- ARKit world + face streamer for the IMU mocap suit

iPhone 17 on a helmet boom. The **rear camera** runs ARKit world tracking (head pose, Y-up), the **front TrueDepth camera**
runs face tracking at the same time (`ARWorldTrackingConfiguration.userFaceTrackingEnabled = true`). For every `ARFrame`
the app sends one **HCAP v2** UDP packet (296 B, `device = 0`) to the host on port **39540**, and it answers **HPNG** time-sync
pings on port **39541** with **HPOG**. Wire formats: `SPEC.md` §5.4 / §5.5 (binding).

> **Shelved.** There is no Mac, so the iPhone now streams its face with Epic's Live Link Face app (`docs/workflow.md`,
> `docs/notes/livelinkface.md`). This app stays in the repository, unmaintained: the host still accepts its HCAP stream, but
> the helmet `iphone17` entry in `config/network.yaml` is idle.
>
> **Status: written but never compiled or run.** It was authored on Windows with no Mac available. Treat the first
> build as a bring-up: expect to fix a few compile errors. See `docs/notes/ios.md` for the list of unverified assumptions.

## Layout

```
project.yml                     XcodeGen project (iOS 17+, iPhone only, portrait only)
Sources/
  App/        HeadCapApp, ContentView (SwiftUI), HeadCapModel (UI state, 2 Hz refresh)
  AR/         ARCaptureController  -- ARSession, delegate, builds + sends packets, optional preview
  Net/        UDPStreamer (NWConnection -> host:39540), PingResponder (NWListener :39541)
  Protocol/   pure Swift, no ARKit: HCAPPacket (encoder), PingPacket, TrackingMapping, BlendshapeNames, LittleEndian
  ARKitBridge/ ARKit-typed blendshape order array and TrackingState -> code mapping
Tests/        XCTest: packet size/offsets/endianness/magic, column-major matrix, blendshapes, HPNG/HPOG, mappings
ci/ios-build.yml                GitHub Actions template (NOT installed)
```

## Build (once you have a Mac)

Requirements: macOS with **Xcode 26.x** (an iPhone 17 ships with iOS 26, which needs the iOS 26 device-support files in
Xcode 26; Xcode 16 can still compile the code for the Simulator and runs the unit tests), and `brew install xcodegen`.

```bash
cd ios/HeadCap
xcodegen generate            # creates HeadCap.xcodeproj from project.yml
open HeadCap.xcodeproj
```

1. In `project.yml` change the placeholders: `bundleIdPrefix`, both `PRODUCT_BUNDLE_IDENTIFIER`s (a free account needs a bundle id
   nobody else has registered, e.g. `com.<yourname>.headcap`). Re-run `xcodegen generate` after editing.
2. Xcode -> target **HeadCap** -> *Signing & Capabilities* -> tick *Automatically manage signing* -> Team: your personal team
   (sign in under Xcode -> Settings -> Accounts with a **free Apple ID**).
3. Plug in the iPhone (USB, trust the computer), enable **Developer Mode** (Settings -> Privacy & Security -> Developer Mode,
   reboot), select the phone as run destination, press Run. On the phone: Settings -> General -> VPN & Device Management ->
   trust your developer profile (first run only).
4. Accept the **Camera** and **Local Network** prompts on first launch. (Local Network denied = nothing reaches the PC; fix
   it in Settings -> HeadCap -> Local Network.)

Unit tests (no device needed): `xcodebuild test -project HeadCap.xcodeproj -scheme HeadCap -destination 'platform=iOS Simulator,name=<an iPhone simulator>'`
or Cmd-U in Xcode. ARKit world/face tracking itself does **not** work in the Simulator; only the logic tests run there.

### Free Apple ID caveats

* Apps signed with a free personal team expire after **7 days**; re-run from Xcode (same bundle id) to re-sign. After expiry the
  app icon stays but refuses to launch until re-signed. Re-signing keeps the app's data (`AppStorage` host IP).
* Max 3 apps per device signed with a free account; max 10 new bundle ids per week.
* No TestFlight / ad-hoc distribution with a free account. A paid Developer Program membership (99 USD/yr) lifts all of this
  (1-year profiles, TestFlight).
* The app needs **no entitlements** (camera and local network are plain Info.plist usage strings), so third-party re-signers work.

## No Mac? Options

| Option | Notes |
|---|---|
| **GitHub Actions macOS runner** | Template `ci/ios-build.yml` (copy to `.github/workflows/`). Compiles for the Simulator, runs the unit tests, and (manual `workflow_dispatch`) produces an **unsigned .ipa**. Free for public repos; minutes are metered (10x multiplier for macOS) on private repos. This validates the code; it does not run ARKit. |
| **Unsigned .ipa + Windows sideloader** | Take the CI .ipa and sign/install it with Sideloadly or AltStore from Windows using a free Apple ID (same 7-day expiry, needs iTunes/Apple Devices drivers). Not tried; the tools rewrite the bundle id and re-sign, which should work because the app uses no entitlements. |
| Cloud Mac rental (MacinCloud, AWS EC2 Mac, MacStadium) | Real Xcode over remote desktop. Installing on a physical phone from a remote Mac is awkward (USB); fine for compiling/fixing errors, then ship the .ipa to a sideloader. EC2 Mac has a 24 h minimum allocation. |
| Codemagic / Bitrise | Hosted macOS CI with free tiers; same role as GitHub Actions. |
| Borrow a Mac for an hour | Cheapest for the first device install. |

## What it does

* `ARWorldTrackingConfiguration`: `worldAlignment = .gravity`, `userFaceTrackingEnabled = true`, plane detection / environment
  texturing / light estimation off (less heat). Start checks `ARWorldTrackingConfiguration.isSupported` and
  `.supportsUserFaceTracking` and shows a red error if either is false. Each Start uses `.resetTracking` (new world origin).
* All ARKit callbacks run on a private serial queue (`session.delegateQueue`), packets are encoded there and handed to a
  private Network.framework queue. The main thread only reads counters at 2 Hz.
* The listener (port 39541) runs while the app is in the foreground, **even when not streaming**, so the host can start syncing
  and the PC's IP can be learned from its first ping (auto-fills the host field only if it is empty).
* Screen stays awake while streaming (`isIdleTimerDisabled`). Thermal state shown live (`ProcessInfo.thermalState` +
  `thermalStateDidChangeNotification`); serious/critical shows a warning. Camera preview is **off by default**.

## Packet field details

### Clock
`t_phone_s = ARFrame.timestamp`, which is the system-uptime clock: the same base as `ProcessInfo.processInfo.systemUptime`
(and `CACurrentMediaTime()`). HPOG `t_phone_s` is read from `ProcessInfo.processInfo.systemUptime` the moment the datagram is
received, so both use one clock. (It does not count time the phone was asleep.)

### Tracking state / reason (HCAP bytes 6 and 7)

| `ARCamera.TrackingState` | `tracking_state` | `tracking_reason` |
|---|---|---|
| `.notAvailable` | 0 | 0 |
| `.limited(.initializing)` | 1 | 1 |
| `.limited(.excessiveMotion)` | 1 | 2 |
| `.limited(.insufficientFeatures)` | 1 | 3 |
| `.limited(.relocalizing)` | 1 | 4 |
| `.limited(<future reason>)` | 1 | 255 |
| `.normal` | 2 | 0 |

### Flags (byte 8)
bit0 = `ARFaceAnchor.isTracked` of the newest face anchor (taken from `frame.anchors`, else the last anchor delivered through
`didAdd/didUpdate` if less than 0.5 s old). bit1 = blendshapes valid, set exactly when 52 values were written (i.e. the face is
tracked). When bit1 is 0 the 52 floats are all zero. Blendshape values are the raw ARKit coefficients 0..1 -- no mirroring or
smoothing -- in the order built explicitly in `Sources/ARKitBridge/BlendshapeOrder.swift`
(browDownLeft ... tongueOut, alphabetical, identical to `host/mocap/protocol.py::ARKIT_BLENDSHAPES`).

### `seq`
Starts at 0 on every Start and increments by 1 per ARFrame (u32, wraps). A restart also resets ARKit's world origin, so treat
`seq` going back to 0 as "AR world has changed -- AR-world->W alignment from calibration is no longer valid". Start the phone
stream before calibrating and do not stop/restart it during a take.

## Device frame (what `T_world_phone` is)

`T_world_phone` = `frame.camera.transform`: pose of the **rear camera** (device -> ARKit world), a 4x4 sent **column-major**
(element `4*col + row`; translation = elements 12,13,14, metres). The translation is the rear camera's optical position, **not**
the phone's centre: on an iPhone 17 it sits near the top-left corner of the back (seen from behind, portrait) -- include
that offset in the lever arm `p_seg_phone`.

**World frame (ARKit):** right-handed, +Y up (against gravity, `.gravity` alignment), X/Z horizontal. Origin = camera position at
Start; heading of X/Z = camera heading at Start. Metres.

**Camera/device frame (fixed to the phone body; independent of UI orientation):** ARKit always reports `camera.transform`
for the sensor's native *landscape-right* orientation and never rotates it with the interface. The UI is locked to portrait
anyway (Info.plist), so the frame, expressed on an **upright portrait phone** (screen toward you):

| axis | points toward |
|---|---|
| +X | the **bottom** edge of the phone (USB-C end) |
| +Y | the **right** edge of the phone |
| +Z | **out of the screen**, toward the person looking at it (rear camera looks along **-Z**, TrueDepth camera along **+Z**) |

(derived from ARKit's landscape-right definition -- verify on the device with the check below.)

**Quick on-device check:** hold the phone upright in portrait, rear camera pointing away from you at a wall, and read the
transform on the host (before the Z-up conversion). Column 0 (camera +X in world) should be about `(0, -1, 0)` (down); columns 1
and 2 should be horizontal (Y component about 0), with column 2 (camera +Z) pointing from the wall back toward you. Then lay the
phone flat, screen up: column 2 must become about `(0, +1, 0)`.

**Nominal mount on the helmet** (phone portrait, top edge up, screen facing the wearer's face, rear camera looking forward):

* cam +X = wearer **down**, cam +Y = wearer **right**, cam +Z = wearer **back** (so wearer forward = camera -Z).
* In the mocap segment frame (SPEC §3: N-pose, forward = -Y, left = +X, up = +Z) the head-segment-from-phone rotation is
  `R_seg_phone = [[0,-1,0],[0,0,1],[-1,0,0]]` (columns = camera X/Y/Z axes in segment coordinates: X_cam = (0,0,-1),
  Y_cam = (-1,0,0), Z_cam = (0,1,0)). Use this as the nominal value in `config/network.yaml` if the mount matches; refine
  with the host's calibration. Not verified against a real mount.

## Helmet mount notes

* The front camera must see the wearer's whole face from roughly **25-50 cm** (TrueDepth works about 20-100 cm; closer than ~20 cm
  fails). A rigid boom that holds the phone in front of the face, centred, tilted slightly up at the eyes/mouth.
* The rear camera faces **forward** and does the world tracking: it must not be blocked by the boom, case, or the helmet visor,
  and it needs a textured, well-lit scene (blank walls and dim rooms => `limited / insufficient features`).
* **Rigidity matters more than anything**: any boom flex or vibration looks like head motion in the AR pose. Short, stiff, braced
  boom; phone gripped, not hung. Mind the weight at the end of the boom (the phone is ~200 g) and the neck.
* Heat: ARKit with two cameras is a heavy load. Keep the preview off, lower screen brightness, shade the phone from the sun, allow airflow;
  expect thermal `Fair` after some minutes. At `Serious` ARKit may drop frame rate (the send-rate readout shows it).
* The wearer sees the screen only if they look at it: use the app on a table first, check tracking / face / rate, then mount.
* Portrait orientation is assumed. Face tracking in other orientations was not evaluated.
* Wi-Fi: use 5 GHz, same subnet as the PC, disable client isolation; the iOS "Private Wi-Fi Address" is fine.

## Using it with the host

1. Run the host's phone ingestion (UDP 39540 in, pings out to phone:39541).
2. Open HeadCap; the listener starts at launch. Either type the PC's IP, or leave the field empty and let the host ping it.
3. Press **Start streaming**. Expect `Normal` tracking and ~60 pkt/s (more is not possible: one packet per ARFrame).
