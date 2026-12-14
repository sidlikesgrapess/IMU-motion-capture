# Solver notes: deviations, measured numbers, limitations, unverified items

Scope:

- `host/mocap/{pipeline,drift,contacts,root_kf,chain,metrics}.py`
- `host/tools/replay.py`
- `host/tests/{conftest,solver_helpers,test_solver,test_solver_acceptance}.py`
- `docs/solver.md`

SPEC.md was not edited. How the pipeline works and how to tune it is in `docs/solver.md`.

## Changes to shared files

- **`protocol.phone_frame_to_phone_sample`**: only the world side is converted. `PhoneSample.quat`
  is device → AR(Z-up) = `q_c ⊗ q_wire`. It was previously `q_c ⊗ q_wire ⊗ q_c⁻¹`, which also
  rotated the device frame. `calibration.phone_device_quat` is now the identity (normalise
  only). The tests, the `network.yaml` comment, `docs/calibration.md`, the sim `phone.py`
  docstring and the two earlier notes were updated to match.
- **`math3d`**:
  - `cross()` is bit-identical to `np.cross`, without its overhead.
  - `quat_rotate` uses `cross`.
  - Scalar fast paths for single quaternions in `quat_multiply`, `quat_normalize` and
    `quat_slerp`. These are the per-sample buffer evaluation hot spots. They give the same results
    up to the last ulp (`math` vs numpy transcendental functions).
- **`buffers._Ring.insert`, a bug fix**:
  - The returned row index subtracted the pruned rows twice. With normal pruning, the
    sign-continuity fix-up therefore looked at the row before the new one.
  - A time jump beyond `capacity_s` (live receiver re-lock) gave a negative index, which raised
    `IndexError: index -131 is out of bounds` in `_align_quats`. That was the live
    `feed error` seen by run_live.
  - Regression test: `test_buffers.py::test_insert_that_prunes_the_whole_history`.
- **`config.py` / `solver.yaml`**: typed fields with defaults added (nothing renamed or removed):
  - `drift`: `enabled`, `phone_*` gates, `hinge_min_sensitivity`, `freeze_at_rest`,
    `chain_tau_s`, `max_lean_deg`, two priors;
  - `contacts`: kinematic speed gates, support, flight and landing, FSR;
  - `root_kf`: soft/hard gate, gate reset, ZUPT rate factor, ground model, stats window;
  - `chain`: `lean`, `max_residual_m`, `min_stance_ms`;
  - a new `pipeline:` section.

  Tuned values: `contacts.window_ms` 30, `acc_dev_exit_ms2` 4.0, `flight_min_ms` 20,
  `root_kf.ground_snap_m` 0.08, and all `drift.priors.*_tau_s` 60 (were 300-600; see the dance
  numbers).
- **`tests/conftest.py`** (new): the `slow` marker and the `--runslow` option.

## Deviations from SPEC / design decisions

- **`PoseFrame.t_us` is `t_eval = t_tick − latency`**: the instant the pose describes. The tick
  time is in `stats["t_tick_us"]`.
- **acc/gyr timing**: the firmware's 10 ms means are centred 4 ms before the stamp. Timing-critical
  nodes (pelvis, chest, shins, feet) read them at `t_eval + 4 ms`. This removed a ~5 cm low root in
  flight.
- **Missing segments**: inherit the parent per SPEC 2, but for contacts and the KF:
  - a leg with a missing thigh/shin node never pins (straight-knee FK puts the foot off by the knee
    bend). Its contacts come from inertial features only;
  - a missing foot node's contact points use a flat foot (yaw of the inherited shin orientation),
    not the toes-down shin orientation.

  Without these rules, a missing shin gave a 25 cm return error and a missing foot 9.8 cm root
  max. With them: 1.6 cm and 3.5 cm.
- **Short gaps** (< `node_hold_ms`, 200 ms) hold the node's last orientation (`valid=False`)
  instead of parent inheritance. A leg with any non-fresh node neither pins nor updates. This
  removed a 21 cm jump when a gap coincided with a touchdown.
- **Phone gate**: SPEC's hard χ² gate locked the phone out after one bad prediction. It is now
  two-level (soft inflation, then hard rejection at `gate × 25`, then re-init after 1 s), and pins
  follow soft-gated phone corrections.
- **Ground model**: a new stance within `ground_snap_m` (8 cm) of the ground is on the ground. A
  bigger change is a step only while a phone update is recent (≤ 0.5 s). Without a phone the
  ground is held (SPEC 9.7). `no_phone_steps` allows steps anyway.
- **Chain**: uses the residual *change since the stance became eligible*, never the absolute
  residual (that belongs to the KF). Its output is applied by drift.py with `chain_tau_s`.
- **Determinism**: `replay_records` ticks on multiples of the tick period derived only from record
  arrival stamps (every tick `T < t_record` runs before that record is fed). The pipeline has no
  wall-clock or random state.

## Measured numbers (simulator)

All with online calibration from the log's `calib_pose` events. Runs were made while other agents
loaded the machine.

| Scenario | Result |
|---|---|
| M4: `static`, `walk`, `jump` reference logs | bit-identical on replay (sha256 of all frame bytes, incl. stats): **pass** |
| M7: walk, 5 m square, both phones, 2 dropouts/min | return error **2.2 cm** over 18.7 m (target < 10 cm); root RMS 1.3 cm, max 2.4 cm; contact event F1 0.986; orientation RMS 1.66° (yaw 0.40°) |
| M7: same walk, no phone | return error **3.1 cm**, root RMS 3.7 cm, max 5.3 cm (sim is idealised: perfect lengths, no slip; it was 0.8 / 1.9 / 3.3 cm with the old 300-600 s priors) |
| M7: stairs (seed 7) | step-height errors **+0.0 / +0.1 / +0.2 / +0.1 cm** (target ≤ 3 cm); root RMS 0.7 cm; contact event F1 0.79 |
| M7: jump reference (3 jumps) | airtime errors **−2 / +8 / +8 ms** (target ≤ 20 ms); take-off/landing within 10 ms; root RMS 0.8 cm |
| Android only, dropouts 2.7 / 2.6 / 4.7 s (seed 35) | root error max during each dropout **1.6 / 5.1 / 1.8 cm** |
| AR world reset after each of 2 dropouts (seed 36) | 2 resets → 2 re-alignments; root RMS 3.3 cm, max 7.0 cm, return 1.6 cm |
| Missing R_shin node (seed 33) | root RMS 0.8 cm, max 1.7 cm, return 1.6 cm; R_shin orientation 39.9° RMS (inherits the thigh: expected); contact F1 0.81 |
| Missing R_foot node | root RMS 1.7 cm, max 3.1 cm, return 2.0 cm; R_foot 17.5° RMS (inherits the shin) |
| Receiver re-lock mid-session (rx clock −1000 s, static) | 1 re-lock; no valid nodes for ~1.3 s, then full recovery; orientation < 3° RMS, root max < 5 cm |
| Long dance, 218 s | see below |

The rows above are from the final `pytest --runslow -m slow -s` run (13 tests, 13 min, all pass).
M4 was also confirmed earlier with `replay.py --check-determinism` (sha256 equal on all three
logs).

Performance (walk reference, 39.7 s of data, one other process running): **5.0 ms per tick**
including ingest, 2.0× faster than real time. Before the math3d fast paths it was ~1.7×.
cProfile: the remaining time is about 1/3 ingest (CRC, timestamping, buffer inserts), 1/4
per-node buffer evaluation, and the rest the solver (drift ≈ 15 %).

### Long dance with injected gyro errors (drift.py benefit)

**Setup:** `simulate_long_dance`, 9 × (side steps, 2-turn pirouette at ~450°/s, jump, windmills),
218 s, both phones. The injected errors were `cal_gyro_bias_residual_dps` 0.3 and
`cal_gyro_scale_residual` 0.01. These are 7.5× and 5× the simulator defaults.

**Results:**

| | yaw RMS (all segments) | worst segment yaw at the end | root RMS | contact F1 |
|---|---|---|---|---|
| drift.py off | 35.1° | 102° (R_upperarm) | 13.4 cm | 0.67 |
| drift.py on, old priors (300-600 s) | 28.2° | 98° (R_hand) | 11.3 cm | 0.72 |
| drift.py on, priors 600 s | 30.6° | 120° | 11.3 cm | 0.72 |
| **drift.py on, priors 60 s (new default)** | **14.8°** | **34°** | **11.0 cm** | 0.72 |
| drift.py on, priors 20 s | 13.5° | 37° | 11.3 cm | 0.71 |

**Observations:**

- drift.py cuts the yaw error by more than half. The absolute numbers are still poor for this
  stress case.
- The error comes from the 1 % scale error during the spins: each pirouette adds a step of up to
  ~7° per segment.
- Bias 0.04 vs 0.3 °/s gave identical numbers to 3 digits. Either the scale error dominates, or
  the bias override does not reach the node model. The second possibility was not checked.
- The chest (phone-anchored) stays at 0.5°. The remaining error is in segments with no hinge:
  pelvis, thighs, upper arms, hands.
- Without phones (old priors): 26.9° with drift.py on, 35.1° with it off.

## Limitations

- **Yaw of segments without a phone or a hinge** (pelvis, thighs, upper arms, hands) is held only
  by weak twist priors and, for the legs, by the chain during stance. A large error (from scale
  error in spins, see the dance numbers) exceeds `chain.max_residual_m`. The chain then stops
  seeing it, and it decays only with the prior time constants.
- Without a phone the absolute heading is unobservable and is held.
- Contacts in the sim are best case: rigid mounts, no slip, perfect hinges. Expect more
  conservative thresholds on hardware (`docs/solver.md` §4).
- The FSR hook (`contacts.fsr_hook`) is plumbed but untested with real sensors.
- `chain.lean` corrections are bounded to 2° per segment and only touch the pelvis and the stance
  thigh and shin.

## Unverified

- Everything on hardware: thresholds, latency (`lat_ms_*` stats), the AR noise level, and phone
  time offsets (`pipeline.phone_time_offset_ms`).
- `realign_on_start` (a calibration from another session) is only exercised through code paths,
  not with a real second session.
- Live: `tools/run_live.py` (another agent) passed its live test after the buffer fix. The
  receiver re-locks seen in one live run (5 in 7 s under heavy CPU load) were not investigated
  (timesync/ingest scope).
