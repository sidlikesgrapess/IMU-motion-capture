# IMU Motion Capture Suit — Master Spec (v2)

This file is the single source of truth. Every component (firmware, phone apps, host) is written
by a different author against this document, so the wire formats and interfaces here are binding.
**Do not edit SPEC.md.** If you find an error or need a change, implement the closest compliant
thing and write the issue to `docs/notes/<your-component>.md`.

## 1. System

```
[15x node: ESP32 DevKit V1 + MPU6050] --ESP-NOW (TDMA)--> [receiver: ESP32 DevKit V1] --UART/USB 921600--> [Host PC, Python]
[OnePlus 11, chest-mounted, ARCore world tracking] ----UDP/Wi-Fi (5 GHz)----> [Host]   (root position, absolute yaw)
[iPhone 17, helmet boom, ARKit world + face]       ----UDP/Wi-Fi (5 GHz)----> [Host]   (face blendshapes, head pose) — optional
Host: time sync -> calibration -> drift correction -> FK -> root KF -> outputs (VMC/OSC, BVH, Blender live, viewer)
```

Use case: dance capture. Either phone, both, or neither may be present; the host must run in all four cases.

## 2. Hardware (fixed)

| Item | Part | Consequences |
|---|---|---|
| Node MCU | ESP32 DevKit V1 (ESP32-WROOM-32, classic) | 2.4 GHz only, no native USB, LED on GPIO2 |
| IMU | MPU6050 (I2C only, addr 0x68) | I2C 400 kHz on GPIO21 (SDA) / GPIO22 (SCL), INT on GPIO19. Accept WHO_AM_I 0x68, 0x70, 0x72, 0x98 (clones). Gyro scale error up to ±3 % and strong bias-vs-temperature drift → per-axis gyro scale cal and temperature bias table are required features |
| IMU config | accel ±16 g (2048 LSB/g), gyro ±2000 dps (16.4 LSB/dps), DLPF_CFG=1, SMPLRT_DIV=1 → 500 Hz, FIFO (accel+gyro, 12 B/sample) | |
| Receiver | ESP32 DevKit V1 | UART0 through the on-board USB bridge at 921600 8N1 |
| Power | 1S LiPo, battery divider on GPIO34 (ADC1), divider ratio in config | |
| Phones | OnePlus 11 (ARCore), iPhone 17 (ARKit + TrueDepth) | |

Keep the `IImu` driver abstraction so the IMU can be swapped later.

### Node / segment map (index = node_id = segment index everywhere)

| id | segment | mount |
|---|---|---|
| 0 | pelvis | sacrum |
| 1 | chest | sternum / upper back |
| 2 | head | back of helmet / headband |
| 3 | L_thigh | lateral thigh |
| 4 | R_thigh | lateral thigh |
| 5 | L_shin | front of tibia |
| 6 | R_shin | front of tibia |
| 7 | L_upperarm | lateral upper arm |
| 8 | R_upperarm | lateral upper arm |
| 9 | L_forearm | dorsal wrist side of forearm |
| 10 | R_forearm | dorsal wrist side of forearm |
| 11 | L_foot | top of foot / shoe |
| 12 | R_foot | top of foot / shoe |
| 13 | L_hand | back of hand |
| 14 | R_hand | back of hand |

`N_SEG = 15`. TDMA has 16 slots (slot 15 spare). Any node may be missing at runtime; a missing
segment inherits its parent's orientation.

## 3. Conventions

- Quaternions: Hamilton, `(w, x, y, z)`, unit norm, local→world: `v_w = q ⊗ v_l ⊗ q*`. Arrays shape `(...,4)`.
- **Mocap world frame W**: right-handed, Z-up, metres. At calibration the subject stands at the origin
  (floor point under the pelvis is `(0,0,0)`) facing **−Y**; subject's left is **+X** (Blender convention).
- **Segment frames**: in the N-pose (standing, arms hanging at sides, palms to thighs, feet parallel)
  every segment frame is aligned with W, i.e. `q_seg = identity` for all 15 segments.
- **Node world frame Wi**: each node's fusion output is sensor→Wi where Wi is Z-up, gravity aligned,
  with an **arbitrary, per-node, slowly drifting yaw** (6-axis, no magnetometer).
- **AR frames**: ARKit and ARCore worlds are both right-handed, Y-up, gravity aligned. Convert once at
  ingestion: `(x, y, z)_Zup = (x, −z, y)` and the same basis change on rotations. Unit-tested.
- Time: every sample is in **host time, µs** (`time.monotonic_ns() // 1000`) after sync. Never use arrival time for fusion.
  Receiver/node time `t_us` is `uint32` and wraps every ~71.6 min; the host unwraps it.
- All rotation math lives in `host/mocap/math3d.py`. No ad-hoc quaternion code elsewhere.
- All multi-byte wire fields are little-endian, structs packed.
- CRC16 = CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF, no reflection, xorout 0; `"123456789"` → 0x29B1),
  computed over all preceding bytes of the frame, appended little-endian.

## 4. Repository layout

```
SPEC.md
config/            nodes.yaml  body.yaml  network.yaml  solver.yaml
docs/notes/        per-component notes, deviations, open issues
firmware/
  common/          mocap_proto.h (structs, constants), crc16
  node/            PlatformIO project
  receiver/        PlatformIO project
android/HeadCapAndroid/   Kotlin, ARCore
ios/HeadCap/              Swift, ARKit (XcodeGen project.yml + sources)
host/
  pyproject.toml
  mocap/
    math3d.py  protocol.py  types.py  config.py  logfmt.py
    buffers.py  timesync.py  io_serial.py  io_phone.py
    skeleton.py  calibration.py
    drift.py  contacts.py  root_kf.py  chain.py  pipeline.py
    sim/           synthetic motion + IMU + phone generator
    outputs/       vmc.py  bvh.py  posestream.py
  blender_addon/
  tools/           record.py  replay.py  viz.py  run_live.py  sim_stream.py
  tests/
logs/reference/    static.mclg  walk.mclg  jump.mclg   (simulator-generated until hardware exists)
```

## 5. Wire protocols

### 5.1 Node → receiver: NODE_FRAME (ESP-NOW broadcast, type 0x01)

Samples are produced on the **synced-time 10 ms grid** (sample instants are multiples of 10 000 µs in
receiver time), so all nodes sample at the same instants. Sample `seq` increments by 1 per 10 ms (uint16, wraps).
One frame is sent per 20 ms TDMA frame and carries the 2 new samples plus the 2 previous ones (redundancy).

| off | type | field | notes |
|---|---|---|---|
| 0 | u8 | type | 0x01 |
| 1 | u8 | node_id | 0..14 |
| 2 | u16 | seq | seq of the **newest** sample in this frame |
| 4 | u8 | n | number of samples, 1..4, ordered oldest→newest (seqs `seq-n+1 .. seq`) |
| 5 | u8 | batt | 20 mV/LSB |
| 6 | i8 | temp_c | IMU die temperature, °C |
| 7 | u8 | status | bit0 time-synced, bit1 gyro-bias valid, bit2 accel cal present, bit3 gyro scale cal present |
| 8 | 26·n | samples | see below |
| 8+26n | u16 | crc16 | |

Sample record (26 B): `u32 t_us` (receiver-synced time of the sample instant), `i16 q[4]` (w,x,y,z, Q14: `round(q·16384)`,
sensor→Wi), `i16 acc[3]` (calibrated specific force in the sensor frame, mg, mean over the 10 ms interval; at rest reads +1000 mg
on the up axis), `i16 gyr[3]` (calibrated, sensor frame, 0.1 dps/LSB, mean over the interval), `u8 flags`
(bit0 at_rest, bit1 accel_saturated, bit2 gyro_saturated — any raw axis > 98 % FS in the interval), `u8 rsv`.

Max frame = 8 + 104 + 2 = 114 B.

### 5.2 Receiver → nodes: BEACON (ESP-NOW broadcast, type 0x02, every 100 ms)

`u8 type=0x02, u8 rsv, u16 beacon_seq, u32 t_us (receiver esp_timer low 32 bits at TX), u16 frame_us (20000), u16 slot_us (1250), u16 crc16` = 14 B.

Nodes keep `offset = t_beacon − local_us`, low-pass filtered with outlier rejection, plus drift (skew) tracking.
Target inter-node skew < 1 ms (aim for < 200 µs). **TDMA**: node `i` transmits when
`t_sync mod frame_us == i·slot_us + guard` (guard 100 µs). ESP-NOW PHY rate must be raised (target 6 Mbps or higher) so a
114 B frame fits well inside a 1250 µs slot; channel is configurable (default 1). If a node is unsynced it must not transmit
sample frames (LED shows unsynced).

### 5.3 Receiver → host (UART 921600 8N1, COBS frames, 0x00 delimiter)

The receiver de-duplicates samples (per-node last seq) and forwards each sample once. Decoded frames:

**0x10 SAMPLE (34 B)**: `u8 type, u8 node_id, u16 seq, u32 t_us, i16 q[4], i16 acc[3], i16 gyr[3], u8 flags, u8 batt, i8 temp_c, i8 rssi, u16 crc16`.

**0x11 STATUS (1 Hz)**: `u8 type, u8 n, u16 rsv, u32 t_us`, then `n ×` `{u8 node_id, i8 rssi, u16 rx (unique samples in the last 1 s), u16 lost (seq gaps), u16 dup}`, `u16 crc16`.

**0x12 TIME (every 50 ms)**: `u8 type, u8 rsv, u16 seq, u32 t_us (receiver time when the frame was written to the UART), u16 crc16`.
The host maps receiver time → host time with a robust linear fit (offset + drift, minimum-delay samples in a sliding window) over TIME frames.

### 5.4 Phone → host: HCAP v2 (UDP, host port 39540, 296 B, one per AR frame)

| off | type | field |
|---|---|---|
| 0 | 4 B | magic `'H','C','A','P'` |
| 4 | u8 | version = 2 |
| 5 | u8 | device: 0 = iOS/ARKit, 1 = Android/ARCore |
| 6 | u8 | tracking_state: 0 not available, 1 limited, 2 normal |
| 7 | u8 | tracking_reason (platform specific, 0 = none) |
| 8 | u8 | flags: bit0 face_tracked, bit1 blendshapes valid |
| 9 | 3 B | pad (0) |
| 12 | u32 | seq |
| 16 | f64 | t_phone_s (AR frame timestamp, seconds, phone monotonic clock) |
| 24 | f32[16] | T_world_phone, column-major, native AR world (Y-up), pose of the **physical device/camera frame** (document the exact frame and device orientation in the app README) |
| 88 | f32[52] | blendshapes, **ARKit order** (ARKit `ARFaceAnchor.BlendShapeLocation` names sorted as in `host/mocap/protocol.py::ARKIT_BLENDSHAPES`; zeros if not valid) |

### 5.5 Phone time sync (UDP, phone listens on port 39541)

Host → phone at 1 Hz (5 Hz for the first 10 s): `'H','P','N','G', u32 ping_seq, f64 t_host_s`.
Phone → host (to the sender address/port): `'H','P','O','G', u32 ping_seq, f64 t_host_s (echo), f64 t_phone_s` using the **same clock** as HCAP `t_phone_s`.
Host estimates the offset NTP-style from the minimum-RTT sample in a sliding window.
The phone learns the host IP from the UI field; it may also auto-fill it from the first ping received.

### 5.6 Host → consumers: pose stream MPOS v1 (UDP, default 127.0.0.1:39560, 100 Hz)

`'M','P','O','S', u8 version=1, u8 n_seg=15, u8 flags (bit0 blendshapes valid), u8 rsv, u32 seq, u64 t_us, f32 root_pos[3] (pelvis joint, W),
f32 seg_quat[15][4] (segment→W, w,x,y,z), f32 contacts[2] (L,R foot), f32 blendshapes[52]`. Used by the Blender add-on and `viz.py`.

### 5.7 Log file `.mclg` (record/replay)

Header 16 B: `'M','C','L','G', u16 version=1, u16 rsv, u64 t_start_host_us`.
Records: `u8 source, u8 rsv, u16 len, u64 t_host_us (arrival), payload[len]`.
Sources: 0 = receiver frame (COBS-decoded bytes incl. CRC), 1 = HCAP datagram, 2 = HPOG datagram, 3 = event (UTF-8 JSON, e.g.
`{"event":"calib_pose","pose":"N","t0_us":…,"t1_us":…}`), 4 = phone source tag for 1/2 is carried by a JSON event `{"event":"phone_addr",…}` if needed.
Replay feeds records through the same pipeline code path as live; **same log in → bit-identical output**.

## 6. Node firmware (firmware/node)

PlatformIO, Arduino-ESP32 core 3.x (pioarduino platform) or ESP-IDF 5.x. No dynamic allocation in the sample loop.
- MPU6050 driver behind `IImu`: FIFO burst reads, overflow recovery, temperature read.
- Fusion: **VQF** reference C++ (github.com/dlaidig/vqf, MIT) at 500 Hz, 6-axis (magnetometer off), rest bias estimation on.
- Calibration in NVS: gyro bias (auto-updated while at rest > 2 s), gyro bias-vs-temperature table (learned at rest, 2 °C bins),
  accel 6-position bias+scale, per-axis gyro scale (serial-guided: N full turns about each axis), node_id.
- Serial console (115200): `id <n>`, `cal accel`, `cal gyroscale`, `cal clear`, `status`, `stream on|off` (prints quaternion, for M2 testing).
- LED states: booting, unsynced, streaming, low battery. Battery voltage via ADC.
- A `native` PlatformIO env (or plain host C++ tests) for proto/CRC/packing unit tests where practical.

## 7. Receiver firmware (firmware/receiver)

ESP-NOW RX (promiscuous-free, callback → lock-free queue), beacon TX every 100 ms from a hardware timer, de-dup, COBS/UART TX,
STATUS at 1 Hz, TIME every 50 ms. UART must never block the radio callback.

## 8. Phone apps

Both apps: host IP field, start/stop, tracking state, send rate, thermal state, screen kept awake, networking off the main thread,
HCAP v2 for every AR frame, HPNG/HPOG echo.
- **Android (android/HeadCapAndroid)**: Kotlin, ARCore world tracking with the rear camera (`device=1`). Face blendshapes are an
  *experimental toggle* using MediaPipe Face Landmarker on the front camera if the device supports concurrent cameras; default off (flags bit1 = 0).
- **iOS (ios/HeadCap)**: Swift, `ARWorldTrackingConfiguration` with `userFaceTrackingEnabled = true` (error if unsupported),
  blendshapes from the latest `ARFaceAnchor` (`device=0`). Source + XcodeGen `project.yml`; cannot be built on this machine.

## 9. Host pipeline

Python ≥ 3.11, `numpy`, `scipy`, `pyyaml`, `python-osc`, `pyserial`, `cobs`, `vqf` (simulator). Type hints, `ruff`, `pytest`.
Config in YAML (`config/*.yaml`) — no magic numbers in code. One shared venv at `host/.venv`.

### 9.1 Shared types (`host/mocap/types.py`) — binding

```python
SEGMENTS: tuple[str, ...]   # the 15 names of §2 in id order
N_SEG = 15

@dataclass(frozen=True)
class ImuSample:            # one decoded 0x10 frame, after time mapping
    node_id: int; seq: int
    t_us: int               # host time, µs
    q: np.ndarray           # (4,) sensor→Wi
    acc: np.ndarray         # (3,) m/s², sensor frame, specific force
    gyr: np.ndarray         # (3,) rad/s, sensor frame
    flags: int; batt_v: float; temp_c: int; rssi: int

@dataclass(frozen=True)
class PhoneSample:          # one decoded HCAP, converted to Z-up, host time
    device: int; seq: int; t_us: int
    pos: np.ndarray         # (3,) phone position in its AR world, Z-up
    quat: np.ndarray        # (4,) phone→AR world (Z-up)
    tracking_state: int; tracking_reason: int
    face_tracked: bool; blendshapes: np.ndarray | None   # (52,)

@dataclass
class PoseFrame:            # solver output, one per 100 Hz tick
    t_us: int
    root_pos: np.ndarray    # (3,) pelvis joint in W
    seg_quat: np.ndarray    # (15,4) segment→W
    valid: np.ndarray       # (15,) bool — node data fresh at this tick
    contacts: np.ndarray    # (2,) L,R foot contact probability
    blendshapes: np.ndarray | None
    stats: dict[str, float] # packet loss, latency, KF innovations …
```

### 9.2 Ingestion and sync
Per-source ring buffers in host time. The solver ticks at a fixed 100 Hz and evaluates every source at `t_tick − latency`
(`latency` from `solver.yaml`, default 40 ms) with SLERP/LERP between bracketing samples. In replay the tick clock is derived
only from log timestamps (determinism).

### 9.3 Calibration (`calibration.py`)
Unknowns per node `i`: sensor→segment `q_off,i` and heading `h_i` (yaw rotation Wi→W). Runtime:
`q_seg,i(t) = δ_i(t) ⊗ h_i ⊗ q_s,i(t) ⊗ q_off,i`, where `δ_i(t)` is the runtime yaw-drift correction from `drift.py` (identity at calibration).
1. **N-pose** (3 s still): `q_seg = identity` ⇒ `q_off,i = (h_i ⊗ q_s,i^N)⁻¹`.
2. **Heading poses** (mandatory): the yaw `h_i` is found from a second pose in which the segment rotates about the body's
   lateral (±X) axis. World-frame delta `Δ_i = q_s,i^B ⊗ (q_s,i^N)⁻¹`; the horizontal projection of its rotation axis must map to
   ±X (sign per segment and pose from config). Poses: **B "ski pose"** (knees bent, torso bowed ~30–45°, arms raised forward ~90°) covers
   pelvis, chest, head, thighs, shins, arms, hands; **C "tiptoe"** (heel raise) covers the feet. A node uses the pose in which its
   rotation exceeds a threshold (default 15°); report per-node quality (rotation magnitude, axis tilt out of horizontal).
3. **Phone mount**: each phone is rigidly attached to a segment (`network.yaml`: `mount_segment`, nominal `R_seg_phone`, lever arm
   `p_seg_phone`). At N-pose compute the transform AR-world→W for that phone (yaw + translation) so that the subject is at the origin
   facing −Y. Optional refinement of the lever arm by a pivot fit.
4. **Bone lengths**: from height via anthropometric ratios, overridable in `body.yaml`.
Calibration results are saved to/loaded from a YAML/JSON file and are also reproducible from `calib_pose` events in a log.

### 9.4 Skeleton (`skeleton.py`)
Joints: `pelvis(root) → spine → chest → neck → head`; `chest → {L,R}_shoulder → upperarm → forearm → hand`;
`pelvis → {L,R}_thigh → shin → foot → toe(end)`. Non-sensor bones: `spine = slerp(pelvis, chest, 0.5)`, `neck = slerp(chest, head, 0.5)`,
shoulders rigid with chest. FK takes `root_pos` + 15 segment quats → world joint positions. Rest offsets are given in N-pose (segment frames = W).
Also provides: per-foot contact points (heel, ball), lever arm from any segment/point to the pelvis joint, Unity-humanoid and BVH bone name maps.

### 9.5 Yaw drift correction (`drift.py`)
Estimates slow per-node yaw corrections `δ_i(t)`:
- phone-anchored segment: absolute yaw from the phone (complementary filter);
- hinge joints (knees, elbows): child-vs-parent relative yaw chosen to minimise the off-hinge-axis rotation component; gated when the
  hinge axis is near vertical or the joint is near straight;
- weak zero-mean priors on long-term relative twist (pelvis–chest, shin–foot, forearm–hand, pelvis–thigh), time constants in config;
- everything propagates down the kinematic tree from the best-anchored segment (phone segment if present, else pelvis).

### 9.6 Contacts (`contacts.py`)
Per-foot stance probability from the **foot** node (fallback: shin node if the foot node is missing): gyro magnitude, accel deviation
from g, height above the ground estimate. SHOE-style detector with hysteresis, minimum stance 80 ms. Hook for FSR insoles.

### 9.7 Root position (`root_kf.py`)
State `[p, v]` (6D, W). Predict at 100 Hz with pelvis acceleration `a_w = R(q_pelvis)·a_s − g`.
- Update A: phone pose → mount segment pose → FK lever arm → `p_root` measurement. Noise ≈ (2 cm)², inflated when `limited`, skipped when not tracking. Innovation gating.
- Update B (always on): stance-foot pinning; measurement noise grows with time since the last phone update. Also a zero-velocity pseudo-measurement for the stance foot.
- Flight: no contact and pelvis `‖a_s‖ < 0.3 g` → predict only.
- Ground height: follows the phone-derived root when available (stairs), else held at the last stance height.

### 9.8 Chain consistency (`chain.py`)
Small damped least-squares pass: when both a phone position and a pinned stance foot exist, distribute the residual of the
phone-segment→pelvis→foot chain into small yaw/lean corrections (bounded), feeding `drift.py`.

### 9.9 Pipeline API (`pipeline.py`) — binding

```python
class Pipeline:
    def __init__(self, cfg: Config, calib: Calibration | None = None): ...
    def feed(self, source: int, t_host_us: int, payload: bytes) -> None   # same sources as §5.7
    def tick(self, t_us: int) -> PoseFrame | None                          # call on the 100 Hz grid
def run_log(path, cfg) -> Iterator[PoseFrame]                              # deterministic replay
```

### 9.10 Simulator (`host/mocap/sim/`)
Procedural ground-truth motions (static, walk a 5 m square, jump, stairs, spin/dance, calibration poses N/B/C) → per-segment
true poses at 500 Hz → synthetic MPU6050-like gyro/accel (noise, bias, bias drift, scale error, random mounting rotations,
random per-node yaw frames) → VQF 6-axis fusion (`vqf` package) → exact wire-format frames (§5.3) + phone packets (§5.4/5.5, with tracking
dropouts, clock offset/drift, jitter, packet loss) → `.mclg` logs and live streams (`socket://` serial URL + UDP). Ground truth is saved alongside for metrics.

### 9.11 Outputs
- VMC/OSC: `/VMC/Ext/Root/Pos`, `/VMC/Ext/Bone/Pos` per Unity humanoid bone, `/VMC/Ext/Blend/Val` for the 52 ARKit blendshapes, `/VMC/Ext/Blend/Apply`.
- BVH: 100 Hz, rest pose from calibration (N-pose offsets); must re-import cleanly in Blender.
- Blender add-on: MPOS listener on `bpy.app.timers`, operator to create a matching armature from the skeleton, writes pose-bone
  rotations + root location, maps blendshapes to shape keys by name, optional keyframe insertion while recording.
- `viz.py`: 3D stick figure + packet loss, latency, KF innovation stats.

## 10. Milestones and acceptance (software-only stage uses the simulator)

| # | Milestone | Acceptance |
|---|---|---|
| M1 | math3d + tests | pytest green, ≥ 95 % coverage of the module |
| M2 | Node firmware | builds; (hardware) static yaw drift < 1°/min, 90° turns read 90 ± 2° |
| M3 | ESP-NOW chain | builds; (hardware) ≥ 99 % delivery at 100 Hz/node × 15, skew < 1 ms |
| M4 | record / replay | same log → bit-identical PoseFrames |
| M5 | calibration + FK + viz | sim: segment orientation error after calibration < 3° RMS with random mounts/yaw frames; elbow flexion within 5° |
| M6 | phone ingestion + sync | sim: ≥ 55 Hz, offset jitter < 5 ms; Android app builds |
| M7 | root KF + contacts + drift | sim: 5 m square return error < 10 cm; stair step height within 3 cm; jump airtime within 20 ms; no-phone fallback drift reported |
| M8 | outputs | VMC messages well-formed; BVH re-imports; Blender add-on drives an armature |

## 11. Engineering rules

- Every algorithm runs on logs before it runs live.
- Only create/modify files in the area assigned to you. Shared files (`types.py`, `protocol.py`, `math3d.py`, `config.py`, `config/*.yaml`)
  may be **extended** by later work but existing names/semantics must not change.
- Tests must pass (`pytest`) and `ruff check` must be clean for anything you touch. Report honestly what was and was not verified.
