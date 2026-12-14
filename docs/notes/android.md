# Android app (android/HeadCapAndroid): notes, deviations, unverified assumptions

## Build status

- **Not compiled, unit tests not run.** The authoring machine had no JDK, Android SDK or Gradle (`ANDROID_HOME`/`JAVA_HOME`
  unset, no `%LOCALAPPDATA%\Android\Sdk`, no Android Studio JBR, no `java.exe`). Following instructions, nothing was installed.
- No `gradlew`/`gradle-wrapper.jar` was generated (the wrapper jar can only come from a Gradle install or a download).
  `gradle/wrapper/gradle-wrapper.properties` pins Gradle 8.11.1. Android Studio syncs without the jar; README §1 explains how to create the wrapper.
- Versions are pinned from memory of releases known to exist: AGP 8.7.3, Kotlin 2.0.21, ARCore 1.47.0,
  MediaPipe tasks-vision 0.10.14, androidx.core 1.13.1, JUnit 4.13.2, compileSdk 35. Expect possible small API or
  compile fixes on the first build. The likeliest spots: ARCore `Config`/`CameraConfigFilter` setter names, MediaPipe
  `FaceLandmarkerResult.faceBlendshapes()` (Optional), `ServiceCompat.startForeground`.
- What was verified: the HCAP/HPNG/HPOG **golden vectors** in the JVM tests were generated with Python
  `struct.pack('<4sBBBBB3xId16f52f', …)`. `host/mocap/protocol.py::unpack_hcap/unpack_hpng/unpack_hpog` decodes them back to the
  intended field values (checked with `host/.venv`). The Kotlin blendshape list was checked to be 52 unique names in sorted order,
  and it is identical to `ARKIT_BLENDSHAPES` in `protocol.py`. `config/network.yaml` already describes the same Android device frame and
  `R_seg_phone` that the README documents.

## Design decisions / deviations

1. **Tracking-state mapping deviates from the task's suggestion** ("PAUSED with a failure reason → 1 or 0 as appropriate").
   ARCore documents that when the camera is not TRACKING "the pose should not be considered useful", and in PAUSED it is frozen.
   SPEC §9.7 *uses* limited poses (with inflated noise), so a frozen pose labelled limited would bias the root KF.
   Mapping used: PAUSED/STOPPED → 0 with `tracking_reason = TrackingFailureReason.ordinal`; TRACKING → 2, except **1 (limited)
   for the first 1.0 s after tracking (re)starts**, when ARCore typically applies initialisation/relocalisation corrections.
   The host still gets the failure reason and can treat recoverable reasons (2, 3, 4) differently if it wants.
2. **Streamed frame = Android device frame**, computed as `Camera.getPose() · Rz(SENSOR_ORIENTATION)` rather than
   `getDisplayOrientedPose()`. This is independent of display state, which matters because ARCore keeps running with the screen off.
   `getDisplayOrientedPose()` with display rotation forced to 0 is used as a once-per-second cross-check, shown in the UI,
   and as a fallback estimate of SENSOR_ORIENTATION. The activity is locked to portrait anyway.
3. **Clock**: all phone times are on `SystemClock.elapsedRealtimeNanos()` (BOOTTIME). The ARCore frame timestamp base is detected at
   runtime (BOOTTIME / MONOTONIC / ESTIMATED via sliding-min latency); see README §5 and `FrameClock.kt`. In ESTIMATED mode
   HCAP times are biased late by the minimum capture→update latency, which cannot be observed from the app. The host's
   `latency`/offset absorbs a constant, but phone-vs-IMU alignment would then be off by that amount.
4. **ARCore runs in a foreground service** (type `camera`) on a dedicated thread with its own EGL context. It uses a pbuffer when no
   preview is attached, so a power-button bump or the activity pausing does not stop tracking. The `Session` is created and
   configured on the main thread with the application context. `resume/update/pause/close` run on the AR thread.
   Fallback switch: "Keep tracking when screen is off" = off → ARCore pauses with the activity.
5. **Packets for non-tracking frames are still sent** (state 0, last pose, reason code), one per new camera frame. Nothing is sent
   while the camera is unavailable. `seq` restarts at 0 on each Start and counts locally dropped frames too.
6. Touch lock (diagonal-drag unlock) + dim + preview off was added because the screen rests on the chest.
7. HCAP/HPOG are sent with DSCP EF (IP TOS 0xB8) for the WMM voice queue. Packets are not affected if the network ignores it.

## Unverified assumptions (check on the real OnePlus 11)

- ARCore works from a **foreground service with an offscreen pbuffer and the screen off**, and Android/OxygenOS keeps camera
  access for a camera-type FGS started from the foreground. **The highest-risk item.** If it fails, the engine shows "camera lost —
  retrying" with the screen off and recovers when the screen comes back. Use the screen-on fallback.
- `Session(applicationContext)` (not an Activity) works for this ARCore version.
- A **60 fps** ARCore camera config exists on the OnePlus 11 (otherwise 30 fps is chosen). The UI shows `Camera: fps=…`.
- The rear camera ARCore uses reports `SENSOR_ORIENTATION = 90` and `TIMESTAMP_SOURCE_REALTIME`. The expected result is
  `frame check ≈ 0°` and `Clock: BOOTTIME`.
- The `getPose()` axis convention ("relative to the image readout") and the `Rz(+SENSOR_ORIENTATION)` derivation for a rear camera
  match the device. The frame check tests exactly this.
- Physical location of ARCore's camera origin on the OnePlus 11 (main camera in the top-left camera island seen from the back).
  `p_seg_phone` in `config/network.yaml` is a placeholder anyway.
- OxygenOS battery optimisation does not kill the FGS. README says to set the app to "Unrestricted".
- `WIFI_MODE_FULL_LOW_LATENCY` only applies while the app is in the foreground with the screen on. `WIFI_MODE_FULL_HIGH_PERF` is
  deprecated on API 34+ and may be ignored, so Wi-Fi power save may add latency spikes with the screen off.
- **Experimental face feature**:
  - Physically pointless on the SPEC's chest mount: the front camera faces the sternum. Only useful on a helmet-boom mount.
  - Concurrent front + ARCore-rear use is probably unsupported on many devices. Failure is detected (camera error/disconnect or
    ARCore `CameraNotAvailableException`) and the feature turns itself off.
  - Left/Right convention: ARKit's `…Left` is the subject's left. Whether MediaPipe's blendshape model (fed the un-mirrored front image,
    rotated upright by SENSOR_ORIENTATION) uses the same convention was not verified. If not, the L/R pairs must be swapped.
  - The `face_landmarker.task` model is not bundled; the user must download it (README §8).

## SPEC observations

- §5.4 says to document "the exact frame and device orientation in the app README". Done in README §3–§4, consistent with
  `config/network.yaml` (`R_seg_phone = [[-1,0,0],[0,0,1],[0,1,0]]` for the chest phone).
- §5.5 does not define which phone clock to use. This app uses CLOCK_BOOTTIME (`elapsedRealtimeNanos`) for both HCAP and HPOG.
  The host must only assume that the two are consistent, which they are.
- §8 asks for the Android face toggle "if the device supports concurrent cameras". With the chest mount from §1 it cannot see
  the face (see above). Consider dropping it or documenting a head mount for the Android phone.
