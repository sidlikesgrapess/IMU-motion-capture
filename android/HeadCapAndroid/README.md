# HeadCap Android (OnePlus 11, ARCore → HCAP v2)

Chest-mounted phone app for the IMU mocap suit. ARCore world tracking with the rear camera produces the phone's pose
for every camera frame. Each pose goes to the host as an **HCAP v2** UDP packet (`device = 1`, 296 bytes, host port
**39540**). The app also answers the host's **HPNG** time-sync pings with **HPOG** on port **39541**. The wire formats are
in `SPEC.md` §5.4 and §5.5.

> Status: **not compiled yet.** The machine it was written on had no JDK or Android SDK. The JVM unit tests were also
> not run. See `docs/notes/android.md` for what is unverified.

## 1. Build and install from Windows

### Android Studio (recommended)

1. Install **Android Studio Ladybug (2024.2) or newer**. Its bundled JBR (Java 17/21) is enough; you do not need a separate JDK.
   The project pins **AGP 8.7.3**, **Kotlin 2.0.21**, **Gradle 8.11.1**, **compileSdk/targetSdk 35** and **minSdk 26**.
2. *File › Open…* → `imu-mocap-suit\android\HeadCapAndroid`. Let Gradle sync. Studio downloads Gradle 8.11.1 (from
   `gradle/wrapper/gradle-wrapper.properties`), AGP, ARCore 1.47.0 and MediaPipe tasks-vision 0.10.14. If it asks to install
   SDK Platform 35 / Build-Tools, accept.
   *The repo has no `gradlew`/`gradle-wrapper.jar`.* Studio does not need them. For a command-line build, generate them once:
   in Studio's Gradle tool window run *Tasks › build setup › wrapper*, or run `gradle wrapper --gradle-version 8.11.1` with any local Gradle.
3. Phone setup: *Settings › About device › Version* → tap **Build number** 7 times. Then *Settings › System › Developer
   options* → **USB debugging** on. Connect by USB and accept the RSA prompt.
4. Select the phone and press **Run** ▶ (debug build). On first start the app runs the ARCore install/update flow
   (Google Play Services for AR) if needed, then asks for **Camera** (required) and **Notifications** (optional, for the
   "streaming" notification).

### Command line (after the wrapper exists)

```powershell
cd "C:\Users\Siddartha\Desktop\study(fr)\Claude\imu-mocap-suit\android\HeadCapAndroid"
$env:JAVA_HOME = "C:\Program Files\Android\Android Studio\jbr"   # Studio's bundled JBR
.\gradlew.bat assembleDebug           # -> app\build\outputs\apk\debug\app-debug.apk
.\gradlew.bat testDebugUnitTest       # pure-JVM tests (packet layout, clock mapping, frames, blendshape map)
adb install -r app\build\outputs\apk\debug\app-debug.apk
```

`local.properties` (`sdk.dir=C:\\Users\\<you>\\AppData\\Local\\Android\\Sdk`) is created by Studio. If you build only
from the command line, create it yourself or set `ANDROID_HOME`.

### OnePlus / OxygenOS: battery optimisation

OxygenOS kills background apps aggressively. For HeadCap:
*Settings › Apps › HeadCap › Battery* → **Unrestricted / Don't optimise**, and allow background activity. The app runs a
camera foreground service with a wake lock while streaming. Without this exemption the OS may still throttle it during a long session.

## 2. Using it

1. Start the host (`host/tools/run_live.py` or similar). Put the phone and the PC on the **same 5 GHz Wi-Fi**.
2. Open HeadCap. Type the host PC's IP, or leave the field empty: it **fills itself from the first HPNG ping** the host
   sends to the phone (the host needs the phone's IP for that; it is shown as "Phone IP" in the app).
3. Press **Start**. Check that `Tracking: TRACKING`, `HCAP state: 2 normal`, `AR fps ≈ send Hz ≈ 30 or 60`,
   `Pings` is counting, and `frame check ≈ 0°`.
4. Move the phone around a little until tracking is stable. Then mount it (§3).
5. Press **Lock touch + dim**. The screen will rest against your chest, so this blocks every touch, the back key and the
   volume keys, dims the display and stops the preview. **To unlock:** drag one finger from the bottom-left corner to the top-right corner.
6. **Stop** is in the app or in the notification.

Streaming survives the screen turning off (power button bumped) and the app going to the background. ARCore runs inside
the foreground service on its own GL context, not in the activity. If this does not work on your device (see
troubleshooting), turn off **"Keep tracking when screen is off"**. ARCore then pauses whenever the app is not visible.

## 3. Chest mount: orientation matters

Mount the phone **rigidly** on the sternum with a chest harness and phone clamp:

- **Portrait**, **top edge (USB-C at the bottom) pointing up** toward the head.
- **Screen against the chest**, **rear camera looking forward**, the same way the dancer faces.
- Phone roughly vertical when standing upright. Keep the camera unobstructed: no straps, clothing or hair in front of it.
- Do not let it wobble. Any looseness shows up directly as root-position noise.

This matches the default `config/network.yaml` entry for the chest phone. The nominal device→chest rotation is
`R_seg_phone = [[-1,0,0],[0,0,1],[0,1,0]]` (columns = device axes in segment coordinates), or quaternion
`(w,x,y,z) = (0, 0, 0.7071, 0.7071)`:

| device axis | points to (dancer standing in N-pose, facing −Y of W) | W / chest-segment axis |
|---|---|---|
| +X (right edge of screen) | dancer's **right** | −X |
| +Y (top edge) | **up** | +Z |
| +Z (out of the screen) | **backward**, into the chest | +Y |
| −Z (rear camera view direction) | **forward** | −Y |

If you mount it differently (landscape, upside down, on a helmet), change `R_seg_phone` on the host. The app does not
need to know: it always streams the device frame defined below.

## 4. Streamed frame: exact definition (`T_world_phone` in HCAP)

`T_world_phone` (HCAP offset 24, 16 × f32, **column-major**, element (row r, col c) at index `4c + r`) is the rigid
transform **device → ARCore world**:

- **World**: ARCore's native world frame. Right-handed, metres, **+Y up** (opposite gravity). Origin and heading are wherever
  the session started. The host converts it to Z-up at ingestion (SPEC §3).
- **Device frame** (the streamed body frame): the standard **Android device/sensor coordinate frame** in the phone's
  natural (portrait) orientation:
  - **+X** → toward the **right edge** of the screen (seen from the front),
  - **+Y** → toward the **top edge** of the screen,
  - **+Z** → **out of the screen** (toward the viewer). The rear camera looks along **−Z**.
- **Origin**: the origin of ARCore's physical camera pose, i.e. the rear camera ARCore uses (OnePlus 11: the main wide
  camera in the camera island at the top-left when seen from the back). Translation = `T[12], T[13], T[14]`.

How it is computed (deliberately):
`T_world_device = Camera.getPose() · Rz(SENSOR_ORIENTATION)`.

- `Camera.getPose()` is the **physical** camera pose and does not depend on the display rotation. Its axes are aligned with
  the sensor readout (+X right / +Y up in the raw image, −Z along the optical axis).
- `SENSOR_ORIENTATION` (Camera2 characteristics of ARCore's camera, normally 90°) is the clockwise rotation that turns the
  raw image upright in portrait. For a rear camera that makes the device frame the camera frame rotated by
  `+SENSOR_ORIENTATION` about Z. With 90°: camera +X = device −Y and camera +Y = device +X.
- The result therefore does **not** depend on the activity orientation, on whether a preview is visible, or on the screen being off.
  `getDisplayOrientedPose()` was not used as the primary source because it depends on the display geometry that is set.
- **Runtime cross-check:** the app always tells ARCore "display rotation 0 (natural portrait)". By ARCore's definition,
  `getDisplayOrientedPose()` is then also the device frame. Once per second the app compares the two and shows the angle
  as **"frame check"**, which should be ≈ 0°. If `SENSOR_ORIENTATION` cannot be read, it is estimated from this pair
  (snapped to 90°).
- The activity is still **locked to portrait** (manifest). That keeps the preview, the cross-check and these instructions
  unambiguous.

## 5. Timestamps and clock

All phone timestamps are on **one clock: `SystemClock.elapsedRealtimeNanos()`** (CLOCK_BOOTTIME), in seconds (f64):

- **HPOG `t_phone_s`** = `elapsedRealtimeNanos()` read immediately after the ping datagram is received.
- **HCAP `t_phone_s`** = the camera frame's **capture time** mapped onto that clock. ARCore's `Frame.getTimestamp()` has
  an undefined time base, so the app detects the base at runtime (`FrameClock`, unit-tested). After each `update()` it
  reads `elapsedRealtimeNanos()` and `System.nanoTime()` back to back. A base is accepted only if `now − ts` is a small
  non-negative latency (−2…500 ms) for 30 consecutive frames:
  - **BOOTTIME** (camera `TIMESTAMP_SOURCE_REALTIME`, the usual case): sent unchanged. This is the exact capture time.
  - **MONOTONIC**: shifted by `elapsedRealtime − nanoTime`. Also exact, because the wake lock prevents suspend while streaming.
  - **ESTIMATED** (neither fits): `ts + min(now − ts)` over the last 256 frames. This is the capture time **late by the
    minimum pipeline latency** (a near-constant few tens of ms) and is shown in the UI.
  The UI shows the mode as `Clock: BOOTTIME/MONOTONIC/ESTIMATED`, plus the camera's timestamp source.

## 6. Tracking state mapping

| ARCore | HCAP `tracking_state` | `tracking_reason` |
|---|---|---|
| TRACKING, first 1 s after tracking (re)starts | 1 limited | 0 |
| TRACKING | 2 normal | 0 |
| PAUSED (any reason) | 0 not available | `TrackingFailureReason.ordinal` |
| STOPPED | 0 | ordinal (normally 0) |

`TrackingFailureReason` ordinals: 0 NONE, 1 BAD_STATE, 2 INSUFFICIENT_LIGHT, 3 EXCESSIVE_MOTION, 4 INSUFFICIENT_FEATURES,
5 CAMERA_UNAVAILABLE. ARCore's documentation says the pose is not useful unless TRACKING (in PAUSED it is frozen). Sending
it as "limited" would let the host's KF pull toward a stale position. The reason for this choice is in `docs/notes/android.md`.

Packets are sent for every new camera frame, including non-tracking ones (state 0, last pose). No packets are sent while
the camera is unavailable. `seq` starts at 0 on every Start and also increments for frames dropped locally (the host sees the gap).
`flags = 0` and blendshapes are zeros unless the experimental face feature is on and has a fresh face.

## 7. Wi-Fi

- Use **5 GHz (or 6 GHz)** for the phone. The suit's ESP-NOW network is on **2.4 GHz** (channel 1 by default), so
  2.4 GHz phone traffic would compete with the IMU nodes. The app shows the current band and warns on 2.4 GHz.
- Prefer a dedicated access point or router near the capture area, with the host PC on Ethernet or 5 GHz. Turn off client
  isolation ("AP isolation") or the host cannot ping the phone.
- The app takes a low-latency Wi-Fi lock and a high-performance Wi-Fi lock, and marks its packets DSCP EF (WMM voice queue).
  About 60 × 296 B/s ≈ 18 kB/s.
- Windows: allow UDP 39540 inbound for the host's Python in the firewall (private network profile).

## 8. Experimental: face blendshapes (default OFF)

Toggle **"EXPERIMENTAL: face blendshapes"** while streaming. It uses the **front** camera (Camera2, low-res) and MediaPipe
**Face Landmarker** (`outputFaceBlendshapes = true`). MediaPipe's 52 categories are mapped **by name** to the ARKit order
(`ArkitBlendshapes.kt` = `host/mocap/protocol.py::ARKIT_BLENDSHAPES`, unit-tested), and `_neutral` is dropped. When a fresh face
result (< 200 ms old) exists, `flags = 0b11`; otherwise `flags = 0` with zeros.

- You must download the model yourself: put `face_landmarker.task` (from the MediaPipe Face Landmarker docs, "float16"
  bundle) into `app/src/main/assets/` and rebuild. Without it the toggle refuses and says so.
- ARCore plus a second camera at the same time may not be supported. The app checks
  `CameraManager.getConcurrentCameraIds()` (and reports it), tries anyway, and **falls back automatically**: if the front
  camera errors or ARCore loses the rear camera, the face source is stopped, the toggle turns off, and ARCore resumes.
- **On the chest mount the front camera faces the sternum, so this only makes sense on a helmet-boom mount.**

## 9. Troubleshooting

| Symptom | Check |
|---|---|
| "ARCore app: …declined / not compatible" | Install/update *Google Play Services for AR* from the Play Store. The OnePlus 11 is on the ARCore device list. |
| Engine `error: ARCore: SecurityException` | Camera permission denied. Grant it in *Settings › Apps › HeadCap › Permissions*. |
| `Tracking: PAUSED (INSUFFICIENT_FEATURES)` | The camera sees a blank wall, the floor, or is covered. Point it at a textured scene with good light; avoid mirrors and glass. |
| `PAUSED (EXCESSIVE_MOTION)` during spins | Expected for fast spins. 60 fps helps (see `Camera: fps=`). The host falls back to IMU/foot pinning. |
| `send: 0 Hz`, `Host: (no host …)` | Enter the host IP, or make sure the host pings the phone (Phone IP shown in the app). |
| `send` > 0 but the host sees nothing | Firewall on the PC, wrong IP, AP/client isolation, phone on a different SSID or VLAN. |
| `Pings: 0` | Host not pinging this phone's IP, or UDP 39541 blocked by the network. |
| `frame check` far from 0° | Unexpected sensor orientation or ARCore display-geometry behaviour. Report it with the shown `Sensor ori`. The streamed pose follows `getPose()·Rz(SENSOR_ORIENTATION)`. |
| `Clock: ESTIMATED` | The camera timestamps are on neither BOOTTIME nor MONOTONIC. HCAP times are then late by about `min latency`. Note it for the host's latency setting. |
| Tracking stops when the screen turns off | The device revoked background camera access. Check the camera FGS notification is present and battery optimisation is off. Otherwise disable "Keep tracking when screen is off" and keep the screen on (the default `FLAG_KEEP_SCREEN_ON` plus the touch lock). |
| `Cam losses` increasing | Another app or the face feature took the camera. Close camera apps and turn the face feature off. |
| Thermal `MODERATE`/`SEVERE` | Lock + dim the screen (stops the preview), avoid direct sun, remove the case. The 60 fps config costs more than 30. |
| `ring drops` > 0 | The sender thread is stalled (Wi-Fi). Check the Wi-Fi band and signal. |

## 10. Code map

```
app/src/main/java/org/mocap/headcap/
  MainActivity.kt          UI, ARCore install + permissions, touch lock, status
  StreamService.kt         camera foreground service, wake lock, Wi-Fi locks
  StreamController.kt      owns engine/sender/ping/face; prefs (host IP, background mode)
  ar/ArEngine.kt           ARCore session, own EGL context, per-frame HCAP encoding
  ar/EglCore.kt, ar/BackgroundRenderer.kt   pbuffer/window surfaces, camera preview
  net/UdpSender.kt         SPSC ring of preallocated packets → host:39540
  net/PingResponder.kt     HPNG → HPOG on :39541
  proto/                   pure Kotlin (unit-tested): Hcap/TimeSync encoders, FrameClock, TrackingMapper, Mat4, ArkitBlendshapes
  face/                    EXPERIMENTAL MediaPipe face source (+ pure YuvToArgb)
app/src/test/...           JUnit4 tests; HCAP/HPOG golden vectors generated with Python struct.pack
```
