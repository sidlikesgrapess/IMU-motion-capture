# Host foundation: deviations, decisions, unverified items

Scope: `host/pyproject.toml`, `host/mocap/{types,math3d,protocol,logfmt,config}.py`, the four
`config/*.yaml` files, `host/tests/`, `docs/protocol.md`.  SPEC.md was not edited.

## Environment

* The development machine has **only Python 3.14.7**.  `pyproject.toml` declares `>=3.11`; wheels
  for 3.11-3.13 exist on PyPI for every dependency but were **not tested**.
* `vqf` (PyPI sdist 2.1.2) has no wheel for 3.14 and does not build with MSVC here.  It was built
  locally with mingw (g++, libc++) into a cp314 extension, and `libc++.dll` and `libunwind.dll`
  were copied next to it in `host\.venv\Lib\site-packages\vqf\`.  The venv is therefore not
  reproducible from `pip install -e .[dev]` alone on this machine; on a machine with a supported
  Python the normal wheel is used.  Only the simulator (`tools/sim_stream.py`, firmware-equivalent
  fusion) needs `vqf`; the host pipeline itself never imports it.  It was only smoke-tested
  (import + a few updates).
* Venv: `host\.venv\Scripts\python.exe`.  `mocap` is installed editable.
* Writing YAML/TOML from PowerShell with `Set-Content -Encoding utf8` adds a BOM (Windows
  PowerShell 5.1) and breaks `tomllib`.  Write files with the editor tools, or
  `[IO.File]::WriteAllText(path, text, (New-Object Text.UTF8Encoding $false))`.
* Ruff: `select = E,F,W,I,B,UP,N,SIM,RUF`, line length 100.  Ignored globally: `N806, N803, N802`
  (math notation such as `R_seg_phone`, `T_world_phone`, `Wi`), `RUF002, RUF003` (non-ASCII in
  docstrings/comments).  `tests/*` additionally ignore `N812` (`from ... import X as Y` aliasing
  of scipy's `Rotation as R`).

## math3d decisions

* Quaternion storage `(w, x, y, z)`, Hamilton product, local -> world.  All functions are
  vectorised over leading axes.  `quat_canonical` forces `w >= 0`.
* Euler convention follows scipy: **uppercase sequence = intrinsic, lowercase = extrinsic**.
  `quat_from_euler(angles, seq="ZYX")` is intrinsic Z-Y'-X'' (yaw, pitch, roll order), the
  default for BVH-style export.  Verified against `scipy.spatial.transform.Rotation` in tests.
  `quat_to_euler` near gimbal lock (`GIMBAL_EPS`) sets the third angle to zero.
* `quat_from_axis_angle` returns the identity for a zero axis (instead of raising or NaN).
* Y-up -> Z-up (AR worlds to W): the point map is `(x, y, z) -> (x, -z, y)`, matrix
  `YUP_TO_ZUP_MATRIX`, a +90 deg rotation about X.  For an orientation of a body whose frame is
  **not re-labelled** (a phone's device frame) the transform is a change of the *world* basis only:
  `q_world_zup = q_c (x) q_yup`, where `q_c = YUP_TO_ZUP_QUAT`; the device axes stay as they are.
  (`yup_to_zup_quat_world_only`.)  `yup_to_zup_quat` is the full similarity transform
  `q_c (x) q (x) q_c^-1` for objects whose local frame is also re-labelled.  Phone poses use
  the world-only rule for the rotation and the point map for the translation (as originally
  written, `protocol` used `yup_to_zup_transform` = `C T C^T`, which re-labels the device axes;
  corrected by the solver work, see `docs/notes/solver.md`).  Calibration (`R_seg_phone`) is
  expressed in the **original device axes**.

## Phone frames and nominal mounts (all UNVERIFIED on hardware)

HCAP `T_world_phone` is a 4x4 column-major matrix in the phone's AR world (Y-up).

* Android: ARCore pose of the **device frame** (display rotation 0): +X right edge, +Y top edge,
  +Z out of the screen.
* iOS: ARKit camera transform, i.e. the **rear-camera frame**: +X toward the bottom (USB-C) edge
  in portrait, +Y toward the right edge, +Z out of the screen (rear camera looks along -Z).  Taken
  from `ios/HeadCap/README.md` by the iOS agent; it was not measured.

Nominal `R_seg_phone` in `config/network.yaml` (phone axes in segment coordinates, rows as
written):

* OnePlus 11 on the chest, portrait, top up, screen toward the chest, rear camera forward (-Y).
  Device +X = wearer's right = -X_seg, +Y = up = +Z_seg, +Z = out of the screen = back = +Y_seg:
  matrix `[[-1,0,0],[0,0,1],[0,1,0]]` (columns are the phone axes in segment coordinates), which
  is the quaternion (0, 0, 1/sqrt2, 1/sqrt2), a 180 deg turn about the (0,1,1) direction.
* iPhone 17 on the helmet boom, portrait, top up, screen toward the face, camera forward:
  `[[0,-1,0],[0,0,1],[-1,0,0]]`, equal to the quaternion (0.5, -0.5, 0.5, 0.5).

The config loader accepts either a 4-list quaternion or a 3x3 rotation matrix and stores a
canonical unit quaternion.  The matrices are **nominal**; calibration (SPEC 9.3, phone alignment)
must refine them and the loader validates only that they are proper rotations.

Lever arms `p_seg_phone` (`[0,-0.12,0.25]` chest, `[0,-0.40,0.12]` head) are **placeholders** and
must be measured on the rig.  The head one assumes a boom with the rear camera 40 cm in front of
the head-segment origin.

## Protocol decisions

* `MPOS` is 488 B: 20 B header + 4 * (3 root + 15 * 4 segment quaternions + 2 contacts + 52
  blendshapes) float32/int32 words (see `docs/protocol.md`); the blendshape block
  (52 x float32) is **always** present, zero-filled when `MPOS_FLAG_BLENDSHAPES_VALID` is clear,
  so the packet size is constant.
* `PhoneFrame.blendshapes` is `None` unless HCAP flag bit1 (face tracked / blendshapes valid) is
  set; `phone_frame_to_phone_sample` only forwards blendshapes in that case.
* `CobsFrameSplitter.feed` returns frames **with** the CRC attached (so they can be logged
  verbatim as source 0 and decoded by `decode_rx_frame`, which re-verifies the CRC).  Garbage is
  counted per category and never raises; an over-long run without a delimiter is discarded up to
  the next 0x00.
* `Unwrapper(bits=32)`: the first value passes through; each later value is placed within half a
  range of the previous unwrapped one, so small out-of-order steps work and the wrap at 2^32 us
  (71.6 min) is transparent.
* `protocol_doc_markdown()` generates the field tables of `docs/protocol.md` from the same
  structure descriptions, so the doc and code cannot drift.

## Time

`logfmt.host_time_us()` = `time.monotonic_ns() // 1000`, the single host clock (SPEC 3).  Log
records and `ImuSample.t_host_us` / `PhoneSample.t_host_us` are in this clock.  Receiver and phone
times are mapped into it by the host's time-sync code (later work).

## Log event convention

`.mclg` source 3 and 4 payloads are canonical (sorted keys, compact separators, UTF-8) JSON
objects with a mandatory `"event"` string (e.g. `{"event": "calibration_start"}`,
`{"event": "phone_addr", "device": 1, "addr": "192.168.1.20:39540"}`).  `MclgRecord.event`
parses it.  Sources 0-2 are raw bytes.  Readers tolerate a truncated tail.

## Heading sign table (solver.yaml `calibration.heading.poses`)

For each segment and heading pose (B ski pose, C tiptoe) the expected sign of the **world-X
component of the rotation vector** of `Delta = q_pose (x) q_N^-1` (angle in [0, pi]).  W is Z-up,
the subject faces -Y, `R_x(t) (0,0,1) = (0, -sin t, cos t)`:

* top of a segment moving forward (torso bowing, head following) -> rotation about +X -> **+1**
  (pelvis, chest, head in B);
* a hanging segment swinging forward (thigh flexion, arms raised forward) -> about -X -> **-1**
  (thighs, upperarms, forearms, hands in B);
* a hanging segment swinging backward (shins when the knees bend) -> **+1**;
* a foot rotating toe-down / heel-up in C -> **+1**.

The table is derived by hand from the intended poses, not measured; the later calibration agent
should verify it with a recorded B/C sequence and change `solver.yaml` if a sign is wrong.

## Config loader

* Strict: unknown keys, missing required keys, wrong types (bool is not int/float) raise
  `ConfigError` with a dotted path.  Each section keeps its merged mapping in `.raw`.
* Defaults directory: `<repo>/config`, override by `MOCAP_CONFIG_DIR` or the `config_dir`
  argument.  Overrides deep-merge mappings; lists (e.g. `phones`, `nodes`) are replaced whole.
* Cross-field checks: node ids 0..14 in `types.SEGMENTS` order, `n_slots * slot_us == frame_us`,
  unique phone names and device bytes, heading table segments valid and signs +-1, hysteresis
  thresholds ordered (`enter <= exit`), override names present in `body.ratios`.
* Numeric thresholds in `solver.yaml` are **initial guesses** (SHOE thresholds, filter time
  constants, KF noises); they have never run against real data.

## Not verified

* Nothing was run on hardware: node/receiver firmware, Android and iOS apps, real phone frames.
* The mingw-built `vqf` was only smoke-tested; the 3.11-3.13 wheel installs were not tried.
* `R_seg_phone` nominals, lever arms and the heading sign table are derived, not measured.
* `protocol.py` layouts are checked by round-trip tests and by the SPEC sizes (114/14/34/296/16/
  24/488 B) but not against bytes produced by the real firmware or phone apps.
