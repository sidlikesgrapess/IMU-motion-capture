# Calibration (SPEC 9.3)

Implementation: `host/mocap/calibration.py`.  Parameters: `config/solver.yaml` → `calibration`.

## Model

For node `i` (= segment `i`):

```
q_seg,i(t) = δ_i(t) ⊗ h_i ⊗ q_s,i(t) ⊗ q_off,i          calibration.apply(calib, q_s, δ)
```

`q_s` is the node quaternion (sensor → Wi, Wi = Z-up with arbitrary yaw), `q_off` sensor → segment,
`h` a pure yaw Wi → W, `δ` the runtime yaw-drift correction from `drift.py` (identity at
calibration).  In the N-pose every segment frame equals W (Z up, subject facing −Y, left = +X).

1. **N-pose**: robust mean `q_N` per node over the still window, `q_off = (h ⊗ q_N)⁻¹`.
2. **Heading poses** B and C: `Δ = q_X ⊗ q_N⁻¹` (in Wi).  Its rotation vector must point to
   `sign · (+X)` in W (sign from `calibration.heading.poses.<pose>.axis_sign`), which fixes `h`.  For
   every node the heading capture with the largest horizontal rotation component is used if its
   rotation exceeds `min_rotation_deg` (15°); it is paired with the N capture nearest in time.
3. **Phones**: the most recent N capture's AR pose is matched to the nominal mount
   (`network.yaml`), giving a yaw + translation AR(Z-up) → W such that the subject stands at the
   origin facing −Y.  Optional: `phone_alignment.refine_rotation` re-estimates `R_seg_phone` from the
   N → B rotation of the mount segment; `pivot_fit.enabled` refines `p_seg_phone` from a `P` capture.
4. **Bone lengths** come from `config/body.yaml` (`mocap.skeleton.Skeleton.from_config`).

Phone quaternions: `protocol.phone_frame_to_phone_sample` converts only the world side (Y-up →
Z-up, `q_c ⊗ q_wire`, SPEC 9.1), so `PhoneSample.quat` is already device → AR world (Z-up) in the
original device axes, the axes `R_seg_phone` is written in.  `calibration.phone_device_quat` is
kept for compatibility and is now the identity.  (Until the solver work it was `q ⊗ q_c`,
compensating a `C T Cᵀ` conversion in `protocol`; see `docs/notes/solver.md`.)

## Quality report and bad captures

Per node (`Calibration.nodes[i]`, `Calibration.report()`):

| field | meaning | flagged when |
|---|---|---|
| `ok` | heading and offset solved | not still in every N capture; no data; rotation < `min_rotation_deg` in every heading pose |
| `heading_pose` | B or C | |
| `rotation_deg` | rotation magnitude in that pose | < `min_quality_rotation_deg` (25°): warning "weak heading" |
| `axis_tilt_deg` | tilt of the rotation axis out of the horizontal plane | > `max_axis_tilt_deg` (35°): warning |
| `still_std_deg` | RMS spread of the N window used | > `still_quat_std_deg` (1°): not still |
| `gyro_mean_rads` | mean \|gyro\| over the N window | > `still_gyro_max_rads`: not still |
| `n_repeat_deg` | largest angle between the node's N captures | informational (pose repeatability + yaw drift) |

Windows are trimmed by `window_margin_s` at both ends.  A capture needs `min_window_samples`
samples of a node.  The robust mean drops samples farther than `max(outlier_floor_deg, median +
outlier_k_mad · MAD)` from the first average.  A heading capture that is not still is used with a
warning, and rejected if its spread exceeds 3× the stillness threshold.  Failed nodes have identity
`q_off`/`h` and `ok = False`; the pipeline should treat them as missing (inherit the parent,
`skeleton.fill_missing`).

## `calib_pose` event (log source 3)

UTF-8 JSON, canonical (sorted keys, compact), written by the recorder or UI when the operator ends a
pose capture:

```json
{"event":"calib_pose","index":0,"pose":"N","t0_us":5123456789,"t1_us":5126456789,"version":1}
```

| key | type | meaning |
|---|---|---|
| `event` | string | `"calib_pose"` |
| `version` | int | `1` (optional on input, default 1) |
| `pose` | string | `"N"`, `"B"`, `"C"` or `"P"` (pivot, optional); other names are ignored unless configured in `heading.poses` |
| `t0_us`, `t1_us` | int | host time (µs, same clock as `ImuSample.t_us` after time mapping, i.e. `logfmt.host_time_us()`) of the first and last sample instant of the still window; `t1_us > t0_us` |
| `index` | int | capture number of this pose within the session (0, 1, 2 ...) |

The record's own `t_host_us` is when the event was written (after `t1_us`).  Samples are selected by
their **mapped sample time**, not their arrival time.  `calibration.make_calib_event()` builds and
`validate_calib_event()` checks the dict.  `calibration.calibrate_from_log(path, cfg)` reproduces the
calibration from a log; `captures_from_samples(events, imu_samples, phone_samples)` does the same in
memory.  The log reader uses simple built-in clock fits (TIME-frame lower envelope; min-RTT HPOG
per device, identified by `ping_seq >> 24`); pass `rx_time_map` / `phone_time_maps` from
`timesync` to use the pipeline's mapping instead.

A calibration is saved/loaded as JSON (`Calibration.save/load`, `"format": "mocap-calibration"`).

## Operator script

Total about 20 s.  The operator presses "capture" when the dancer is settled, and the UI writes the
event at the end of the hold.  Phones must show tracking state NORMAL.  Stand at the spot that should
become the origin, facing the direction that should become −Y.

| # | pose | dancer | hold |
|---|---|---|---|
| 1 | **N** | Stand upright, feet parallel and hip-width apart, toes forward, arms hanging at the sides, palms against the thighs, head level, looking straight ahead. Do not move. | 3 s still |
| 2 | **B** "ski pose" | Without moving the feet: bend the knees (about 10–15 cm lower), push the hips back, bow the upper body forward 30–45°, raise both arms straight forward to horizontal (palms facing each other), let the head follow the torso. Keep it symmetric, no twist or sideways lean. | 2–3 s still |
| 3 | **N** | Back to the N-pose. | 2–3 s still |
| 4 | **C** "tiptoe" | Rise onto the balls of both feet (heels up 25–35°), legs straight, everything else as in N. Hold on to something lightly if needed. | 2–3 s still |
| 5 | **N** | Back to the N-pose. | 2–3 s still |
| (6) | **P** (optional, phone lever-arm pivot fit) | Keep the hips still and slowly bow/twist the segment carrying the phone, rotating it more than 30°. Only used with `pivot_fit.enabled`. | 5–10 s, moving |

Repeat the whole sequence if the report shows failed nodes.  "Weak heading" on a node means that its
segment did not rotate enough in B or C (bow deeper, raise the arms higher, rise higher on the toes).
A large axis tilt means the pose was not symmetric (twist, sideways lean, arms not straight forward).

## Measured accuracy (simulator, `tests/test_calibration.py`)

Elbow-sweep session (calibration + 26 s elbow sweep), random mounts and Wi yaws, ideal poses:
segment orientation error **0.23° RMS** with clean sensors and **0.46° RMS** with the default noisy
MPU6050 model (worst segment 1.3° RMS); elbow flexion error at most 0.5° (clean) / 1.6° (noisy).
Imperfect poses dominate in practice: with a random 1°/2°/3° deviation per upper-body segment and
pose the error grows to about 1.3°/2.4°/3.6° RMS.
