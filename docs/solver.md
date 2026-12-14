# Host solver

`host/mocap/pipeline.py` turns raw records (receiver frames, phone poses, events) into
`PoseFrame`s at 100 Hz (SPEC 9). This page covers how the modules fit together, how to tune every
`config/solver.yaml` key the solver uses, and what to expect on hardware compared with the
simulator. Measured numbers and open points are in `docs/notes/solver.md`.

```python
pipe = Pipeline(cfg)                          # or Pipeline(cfg, calib)
pipe.feed(source, t_host_us, payload)         # every record, live or from a log
frame = pipe.tick(t_host_us)                  # on the 100 Hz grid -> PoseFrame | None
frames = run_log("session.mclg", cfg)         # deterministic replay (M4)
```

Replay with metrics: `.venv\Scripts\python.exe tools\replay.py LOG [--truth T] [--dump f.npz]
[--bvh out.bvh] [--no-phone|--no-drift|--no-chain] [--check-determinism]`.

## 1. One tick

`tick(t)` evaluates every source at `t_eval = t - latency_ms` (40 ms). That is long enough for
TDMA to deliver samples 10-40 ms late, so nothing is extrapolated in normal operation.
`PoseFrame.t_us = t_eval`, the instant the pose describes.

1. **Sources.** Quaternions are interpolated at `t_eval`. acc/gyr are 10 ms means centred 4 ms
   before their stamp, so for the timing-critical nodes (pelvis, chest, shins, feet) they are read
   at `t_eval + imu_vector_delay_ms`. A node with a gap shorter than `node_hold_ms` keeps its
   last orientation (`valid=False`). After that it is missing and inherits its parent (SPEC 2).
   Phones are evaluated at `t_eval` plus their clock mapping.
2. **Calibration.** `q_seg = δ ⊗ h ⊗ q_s ⊗ q_off`. The calibration is supplied, loaded from
   `pipeline.calibration_file`, or solved online from `calib_pose` events (re-solved on every new
   capture). Before that, frames carry the raw orientations with `stats["calibrated"] = 0`.
3. **drift.py** updates `δ` (per-segment yaw, plus a small lean from the chain).
4. **FK** relative to the root (`fk_relative`, same arithmetic as `Skeleton.fk`).
5. **Flight**: pelvis (else chest) |a| < `flight_acc_g`·g for `flight_min_ms`, counted through
   `t_eval` with the look-ahead the latency gives.
6. **KF predict** with pelvis acceleration in W (chest as fallback, none → larger noise).
7. **contacts.py**: per-foot stance, pinned point (heel/ball).
8. **KF stance update** (pin position + ZUPT) for each stance foot whose leg is fresh.
9. **KF phone update** for each phone with a usable pose (both are fused; the non-preferred one
   gets a larger sigma).
10. **Phone re-alignment** after an AR world reset (`realign_window_s` of samples against FK).
11. **chain.py** computes the correction that drift.py applies on the next tick.

## 2. Modules and how they interact

**drift.py: who owns yaw.** Each segment has a yaw correction `ψ_i`. It is parametrised by
tree edges (`e_c = ψ_child − ψ_parent`) plus one anchor value. The anchor is the phone segment
(chest or head), or the pelvis when there is no phone. Measurements act on what they observe:

- phone yaw → the anchor;
- knee and elbow hinges → the edge to the shin or forearm (closed form: the child's long axis must
  be perpendicular to the parent's X);
- weak zero-mean twist priors → the other edges;
- chain corrections → edges and lean.

Everything is slew-limited. Edges whose nodes are at rest are frozen, so standing still cannot
creep. Without a phone, the absolute heading is unobservable and is held. Relative yaw is still
corrected by the hinges and priors.

**contacts.py: when a foot is on the ground.** It uses window features around `t_eval`: gyro
RMS and | |a| − g | RMS, from the foot node (shin as fallback with scaled thresholds). It also uses
the kinematic foot height above the ground estimate and the kinematic foot speed (KF velocity +
Σ ω×r). Entry is by inertial quiet or by low speed. The exit test ignores the pitch rate, so a
heel rise rolling about the pinned ball is not a lift-off. Hysteresis and `min_stance_ms` apply.
`require_support` keeps one foot down unless in flight. The pin moves heel ↔ ball by height
difference.

**root_kf.py: who owns position.** It has 6 states (position, velocity) and three update types:

- Phone (update A): χ²-gated in two levels. NIS above the gate inflates R (soft). Above
  `gate × innovation_gate_hard_factor` the update is rejected. After `phone_gate_reset_s` of
  rejections, the filter re-initialises on the phone so it cannot lock itself out.
- Stance pin (update B): its sigma grows with the time since the last phone update.
- ZUPT of the pinned point: its sigma grows with Σ|ω×r|, because the lever-arm terms nearly cancel
  but their errors do not.

A pin is placed at touchdown from the KF's own estimate. Its height snaps to the ground within
`ground_snap_m`. A larger height change is accepted as a stair only while a phone update is
recent; otherwise the ground is held. A soft-gated phone update moves the active pins
horizontally with it (`pin_follow_soft_gate`), so the feet do not drag the root back.

**chain.py: consistency between phone, body and pinned foot.** It predicts the pin from the phone
origin and FK. It takes the change of the residual since the stance became eligible (never the
absolute residual, which belongs to the KF) and solves for small edge-yaw and lean corrections by
damped least squares. drift.py applies these slowly (`chain_tau_s`). The KF owns positions every
tick and the chain owns orientations over seconds, so the two do not fight. The chain only runs
when the KF accepted the anchor phone in the same tick.

**Missing data.**

- A leg pins only if its thigh and shin nodes are fresh. A permanently missing thigh/shin node
  means a straight knee by inheritance, so its foot position is wrong by the knee bend. That leg
  still reports contacts from inertial features, but never pins.
- A missing foot node inherits the shin orientation (pointing the toes down). Its contact points
  use a flat foot instead.
- Phone dropouts: the KF runs on pins and acceleration, and drift holds the anchor.
- AR world reset: re-align, then resume.
- Receiver re-lock: handled by ingest; the pipeline only counts it.

## 3. Tuning guide (`config/solver.yaml`)

`calibration`, `buffers` and `timesync` are documented in `docs/calibration.md` and
`docs/notes/ingestion.md`. The solver keys are listed below.

### Top level

| key | effect |
|---|---|
| `tick_hz` | Solver rate. All filters use `dt = 1/tick_hz`. |
| `latency_ms` | Evaluation delay. Below the worst TDMA delivery (~40 ms), nodes start extrapolating. More delay adds output latency but costs no accuracy. |

### `drift`

| key | effect / when to change |
|---|---|
| `enabled` | `false` gives δ = identity (comparison runs). |
| `phone_yaw_tau_s` | Time constant of the anchor yaw toward the phone. Smaller tracks the phone faster but passes AR heading noise into every segment. 10-30 s is sensible. |
| `phone_min_tracking_state` | 2 means the phone must report NORMAL. 1 would also use LIMITED (poor) headings. |
| `phone_max_rate_rads` | No phone yaw update while the mount segment turns faster than this. Phone/IMU time misalignment shows up as yaw error during fast turns. |
| `phone_max_error_deg` | Larger disagreement is an outlier (counted in stats). Raise it only if the start-up heading can be far off. |
| `hinge_tau_s` | Knee/elbow relative-yaw estimator. Smaller converges faster but is noisier when the joint is not a true hinge. |
| `hinge_axis_vertical_max_deg`, `hinge_min_flexion_deg`, `hinge_min_angular_speed_rads`, `hinge_min_sensitivity` | Gates of the hinge update. They reject poses where the constraint says little about yaw (straight joint, vertical axis, no motion, low sensitivity). |
| `priors.*_tau_s` | Weak pull of relative twist toward zero for edges with no hinge (pelvis-chest, chest-head without a head phone, chest-upperarm, pelvis-thigh, shin-foot, forearm-hand). The steady-state yaw error of an edge is about the relative drift rate × tau. The default is 60 s, which halved the dance yaw error compared with 300-600 s. A real twist held much longer than tau is pulled toward zero, so raise tau for long static poses. |
| `max_correction_rate_deg_s` | Slew limit of δ. It bounds how fast any correction can move the pose. |
| `freeze_at_rest` | No relative updates while a node of the edge reports at-rest. |
| `chain_tau_s` | Time constant of the chain corrections. |
| `max_lean_deg` | Bound of the accumulated lean per segment. |

### `contacts`

| key | effect / when to change |
|---|---|
| `min_stance_ms` | Shortest stance. Raise it if stance flickers. |
| `window_ms` | Feature window (centred, using the latency look-ahead). Longer is smoother but delays events. |
| `gyro_enter_rads`, `gyro_exit_rads`, `acc_dev_enter_ms2`, `acc_dev_exit_ms2` | Hysteresis thresholds. A loose foot mount needs higher values. `acc_dev_exit` must stay above the heel-rise signature (~3.3 m/s² at a top-of-foot node). |
| `height_enter_m`, `height_exit_m`, `height_step_allowance_m` | Kinematic height gates. The allowance lets a stance start higher than the ground estimate (stairs). |
| `pivot_switch_m` | Heel/ball height difference that moves the pin. |
| `require_support` | Never both feet in swing outside flight. |
| `stance_ignore_pitch_rate` | Exit test without the pitch component (heel rise ≠ lift-off). |
| `foot_speed_enter_ms`, `foot_speed_max_ms`, `stationary_exit_factor` | Kinematic speed gates: early entry when the foot has stopped, no entry while it moves fast, and a harder exit while it is still. |
| `shin_threshold_scale` | Threshold multiplier when the shin replaces a missing foot node. |
| `landing_height_m` | At the end of a flight, feet lower than this land at once. |
| `flight_min_ms` | Free-fall duration that confirms a flight. Shorter detects take-off earlier but risks false flights in running. |
| `fallback_to_shin` | Use the shin node when the foot node is missing. |
| `fsr_hook`, `fsr_threshold`, `fsr_max_age_ms` | Reserved for insole sensors (`Pipeline.feed_fsr`); off by default. |

### `root_kf`

| key | effect / when to change |
|---|---|
| `gravity_ms2` | Local g. |
| `accel_noise_ms2` | Process noise. Larger trusts the measurements more. |
| `flight_accel_noise_ms2` | Process noise in flight (ballistic, so small). |
| `no_accel_noise_ms2` | Process noise when no pelvis/chest acceleration is available. |
| `phone_sigma_m`, `phone_limited_inflation`, `secondary_phone_sigma_factor` | Phone position noise. Use ~2 cm for ARCore/ARKit while walking. |
| `innovation_gate_chi2`, `innovation_gate_hard_factor`, `phone_gate_reset_s` | Soft gate, hard gate, and lock-out recovery (see §2). |
| `pin_follow_soft_gate` | A soft-gated phone update moves the pins too. |
| `stance_sigma_base_m`, `stance_sigma_growth_m_per_s`, `stance_sigma_max_m` | Pin noise: tight right after a phone update, looser with time since. |
| `zupt_sigma_ms`, `zupt_sigma_rate_factor` | ZUPT noise. The rate factor matters at push-off and in pivots. |
| `flight_acc_g` | Free-fall threshold for flight. |
| `ground_follow_phone`, `phone_ground_max_age_s`, `ground_snap_m`, `no_phone_steps` | Ground height model (see §2). Raise `ground_snap_m` if level walking reports false steps. Lower it for low steps. |
| `initial_pos_sigma_m`, `initial_vel_sigma_ms` | Covariance at (re)initialisation. |
| `stats_window_s` | Window of the innovation statistics in `PoseFrame.stats`. |

### `chain`

| key | effect |
|---|---|
| `enabled` | Off gives no chain corrections. |
| `damping` | LM λ (m²). Larger gives smaller, more evenly spread corrections. |
| `max_yaw_correction_deg`, `max_lean_correction_deg` | Per-solve clip. |
| `min_residual_m`, `max_residual_m` | Ignore noise. Skip residuals that are not orientation errors (slip, wrong contact). |
| `lean` | Also estimate tilt corrections of the pelvis, stance thigh and stance shin. |
| `min_stance_ms` | Age of a stance before its residual reference is taken. |

### `pipeline`

| key | effect |
|---|---|
| `pre_calibration_output` | Emit raw-orientation frames before calibration. |
| `online_calibration` | Solve from `calib_pose` events. Set it to false when a calibration is supplied and must not change. |
| `calibration_file` | Calibration JSON loaded at start (relative to the config directory). |
| `imu_vector_delay_ms` | Centre of the acc/gyr averaging window before the stamp (firmware fact: 5 samples at 2 ms). |
| `phone_time_offset_ms` | Extra capture → stamp delay of the phone poses. Tune it if phone yaw/position lags in fast turns. |
| `stats_period_ticks` | How often the per-node loss/latency stats are recomputed. |
| `realign_window_s`, `realign_on_start` | AR world re-alignment. `realign_on_start` is for a calibration from another session. |
| `node_hold_ms` | A gap this short holds the last orientation instead of parent inheritance. |

## 4. Hardware compared with the simulator

The simulator is kinder than hardware in these ways:

- Joints are perfect hinges.
- Feet do not slip and the ground is rigid.
- Mounts are rigid, with no soft-tissue motion.
- The phone error model is Gaussian noise plus a random-walk drift.

Expect on hardware:

- **Contacts.** Soft-tissue and shoe flex add acc/gyro noise in stance. If stance flickers, raise
  `acc_dev_enter_ms2` and `gyro_enter_rads` first. The sim's event timing (10-30 ms) is a best
  case.
- **Root.** The phone dominates horizontally. Expect the AR error (2-5 cm, worse with poor
  texture or light) rather than the sim's 1-2 cm RMS. Without a phone, the sim's sub-10 cm return
  error depends on perfect FK lengths. On a body, bone-length errors and foot slip produce a drift
  of roughly 1-3 % of the distance walked.
- **Yaw.** Real knees are not perfect hinges, so `hinge_tau_s` must stay slow. Magnetic
  disturbance does not matter (no magnetometer). The gyro bias residual after the firmware's
  temperature compensation decides how much the priors and hinges must do. The ≥ 3 min dance test
  in `tests/test_solver_acceptance.py` injects 0.3 °/s bias and 1 % scale residuals.
- **Timing.** The sim's TDMA delays are modelled from the firmware. On hardware, check
  `lat_ms_*` in the stats. If any node regularly exceeds `latency_ms`, raise it.
