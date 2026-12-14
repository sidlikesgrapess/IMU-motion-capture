# Skeleton, calibration, simulator: deviations, assumptions, numbers, limitations

Scope: `host/mocap/skeleton.py`, `host/mocap/calibration.py`, `host/mocap/sim/`,
`host/tools/{sim_stream,make_reference_logs}.py`, `config/sim.yaml`, additions to `config/body.yaml`,
`config/solver.yaml` and `host/mocap/config.py`, `logs/reference/`, tests `test_skeleton.py`,
`test_calibration.py`, `test_sim.py`, docs `calibration.md`, `simulator.md`.  SPEC.md not edited.

## Config additions (all with defaults, nothing renamed)

* `body.yaml` → `geometry:` (`BodyGeometryConfig`): spine/chest joint fractions of the torso,
  shoulder drop, clavicle inset, heel-back and ball fractions of the foot length.
* `solver.yaml` → `calibration.window_margin_s`, `min_window_samples`, `outlier_k_mad`,
  `outlier_floor_deg`; `phone_alignment.min_samples`, `max_tilt_residual_deg`, `refine_rotation`;
  `pivot_fit.pose`.
* New `config/sim.yaml` (simulator only, loaded by `mocap.sim.params`, not part of `Config`).

## Skeleton decisions

* 21 bones + 5 end sites (`skeleton.BONES`, `END_SITES`, `POINTS`).  Joint naming follows the bone
  that starts there: `neck` = chest top (C7), `head` = skull base (the "neck joint" of `body.yaml`),
  `*_shoulder` = clavicle start (rigid with chest), `*_upperarm` = glenohumeral joint, `*_toe` = ball.
* Pelvis joint = midpoint of the hip joints, at `ankle_height + shin + thigh` above the floor.  The
  ratios of `body.yaml` add up to the height exactly (head end at 1.75 m).
* Segment origin = head of the bone carrying the node; `p_seg_phone` and sensor lever arms are
  measured from it in the segment frame.  With the default geometry the chest origin is 25 % of the
  torso (0.25 m) above the pelvis joint, so the nominal chest phone lever `[0,-0.12,0.25]` puts the
  phone 1.43 m high (chest top level), slightly high for a sternum mount; it is a placeholder anyway.
* Missing pelvis takes the chest orientation (else identity); other segments inherit the parent.
* Unity and BVH name maps cover all 21 bones; `BONE_PARENTS` is topologically ordered.

## Calibration decisions / deviations

* Heading: of all heading captures listing the segment, the one with the largest **horizontal**
  rotation component is used (not merely the first above 15°); paired with the nearest N capture,
  whose robust mean also gives `q_off`.
* The sign table in `solver.yaml` was **verified** by the simulator (anatomically built B and C
  poses): all 15 nodes resolve with the expected signs, axis tilt < 1°.
* B-pose amplitude matters: in the default sim pose the pelvis rotates 30°, head 35°, feet 32°; at
  20–25° those nodes get the "weak heading" warning (`min_quality_rotation_deg` 25°).
* **Phone orientation convention (foundation inconsistency):** `network.yaml` and
  `host-foundation.md` say the Y-up → Z-up conversion leaves the device axes unchanged, but
  `protocol.phone_frame_to_phone_sample` uses `yup_to_zup_transform` = `C T Cᵀ`, which also
  re-labels the device axes (`PhoneSample.quat = q_true ⊗ q_c⁻¹`).  Calibration converts back with
  `phone_device_quat(q) = q ⊗ q_c` (unit-tested against the protocol conversion).  `drift.py` /
  `root_kf.py` must do the same (or `protocol` should be changed to the world-only rule, which would
  be a semantic change of a shared file, so I did not do it).  **Resolved by the solver work:**
  `protocol` now applies the world-only rule and `phone_device_quat` is the identity
  (`docs/notes/solver.md`).
* Phone alignment uses the most recent N capture.  `refine_rotation` (default off) recovers
  `R_seg_phone` from the N → B rotation: with a 6° true mount error the error drops from > 4° to
  < 1.5° (test).  The pivot fit is implemented and unit-tested on exact data but **not validated
  end-to-end**: it assumes the segment rotates about its own origin, which the simulator does not
  produce (no P capture is simulated).
* `calibrate_from_log` uses its own simple clock fits (TIME lower envelope per 1 s bin, linear;
  HPOG min-RTT per 5 s bin per device) instead of `timesync.py` to avoid coupling to a module written
  concurrently; the `rx_time_map` / `phone_time_maps` arguments accept the pipeline's mapping.
* `calib_pose` windows are in host time of the sample instants (not arrival time), schema in
  `docs/calibration.md`.

## Simulator: firmware facts applied (docs/notes/firmware.md)

`seq` = grid index `(t/10000) mod 65536` shared by all nodes; instants are multiples of 10 ms only in
unwrapped receiver time; timestamps are the physical instant (the firmware shifts by the DLPF delay;
the simulator models an ideal, delay-free DLPF, so no shift is needed); `gyr` is calibrated rate
minus VQF's bias estimate; `at_rest` from the variance detector on raw 10 ms block means; STATUS
`dup` = frames without a new sample, `lost` = unrecovered gaps, RSSI EWMA α = 0.1, nodes heard within
5 s; TIME stamped when handed to the UART.  Not modelled: the BEACON epoch byte (beacons never reach
the host), receiver reboot (seq/time jump; `sim_stream --loop` produces something similar).

## Measured numbers

* **M5** (`test_calibration.py`, elbow session seed 11, calibration from the `.mclg`): segment
  orientation error over the whole 44 s session **0.23° RMS clean / 0.46° RMS noisy** (worst
  segment 0.44° / 1.31° RMS, max 1.4° / 2.4°); elbow flexion error max **0.53° clean / 1.58°
  noisy**.  Seeds 1–3 (scratch run): 0.22° clean, 0.37–0.39° noisy.  With imperfect poses (random
  per-segment deviation of the upper-body segments, legs exact) 1°/2°/3° → 1.3°/2.4°/3.6° RMS, so
  real-world calibration accuracy will be limited by how well the dancer holds N/B/C.
* Phone alignment (noisy): yaw within 0.2° of truth in the scratch runs (test bound 1°),
  translation within 3 cm (tested).
* Ground truth: stance ball points move < 1e-6 m in every motion; walk returns to the origin within
  1e-6 m and 360° of yaw; jump pelvis acceleration in flight = −g within 1e-3 m/s².
* Generation speed: ~3 s for a 44 s session with both phones; reference logs 3–4 MB each.

## Known limitations of the sensor/motion model

* Gyro: no cross-axis misalignment, no g-sensitivity, no rate-dependent nonlinearity; bias drift is
  only temperature-driven (exponential warm-up) plus the calibration residual.  Accel: constant
  bias/scale (no temperature drift), no misalignment.  Noise is white (no flicker/random walk
  beyond the temperature term).
* VQF runs in double precision (firmware: single precision with double filter states).
* DLPF ideal (no 2 ms group delay, no 188 Hz band limit beyond the 500 Hz sampling).
* True gyro is the forward-difference rate over each 2 ms step (exact for integration, half a
  sample ahead of the instantaneous rate).
* Foot sensors see short acceleration spikes at takeoff (the ball is released instantly) and at
  touchdown; they may saturate at 16 g (flag set).  Impacts have no soft-tissue/shoe dynamics.
* No collision model (stair nosing clearance and the pirouette leg geometry are not checked); balance
  (centre of mass over the support) is not enforced.  Choreography shape constants (arm-swing mix,
  passé position, windmill bounce) are inline in `motions.py`; the main amplitudes are in `sim.yaml`.
* Pose imperfections only for the upper body (`calib.pose_noise_deg`, default 0); legs and pelvis are
  geometrically exact in the calibration poses.
* Radio: TDMA frame contents (`F−40 … F−10 ms`) are an assumption about the firmware; node clock
  skew vs the receiver (< 1 ms in the firmware) is not modelled; no UART backlog overflow.
* Phones: no camera exposure/processing delay inside `t_phone_s` (the timestamp is the true capture
  time), AR drift is a random walk (no loop-closure jumps), dropouts only after the calibration.

## Unverified

* Nothing here touched hardware.  The nominal mount points, phone mounts and anthropometric geometry
  are guesses.  The simulator agrees with the firmware notes as written, not with real firmware output.
* `tools/sim_stream.py`: the TCP server is tested with pyserial `socket://` (COBS frames
  round-trip); UDP sending and live HPNG/HPOG replies were not tested against the real `io_phone`.
