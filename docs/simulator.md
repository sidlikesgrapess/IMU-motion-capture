# Simulator (SPEC 9.10)

Package `host/mocap/sim/`, parameters `config/sim.yaml` (strict loader `mocap.sim.params`; not part
of `Config`).  Live tool `host/tools/sim_stream.py`; reference logs `host/tools/make_reference_logs.py`.

```powershell
cd host
.venv\Scripts\python.exe -m mocap.sim --motion walk --phones android,ios --seed 1 --out ..\logs\walk
#   -> walk.mclg + walk_truth.npz ; options: --clean --near-wrap S --no-calib --dropouts PER_MIN
.venv\Scripts\python.exe tools\make_reference_logs.py     # logs/reference/{static,walk,jump}
.venv\Scripts\python.exe tools\sim_stream.py --motion dance --phones android,ios --loop
#   serial: socket://127.0.0.1:39570 (nodes.yaml serial.url), HCAP -> 127.0.0.1:39540, pings on :39541
```

Python API: `simulate(cfg, motion, phones, seed, params, clean, near_wrap_s, with_calibration) ->
SimResult` (`records`, `truth`, `meta`, `session`, `nodes`, `phones`, `rx_to_host`, `host_to_rx`),
`write_session(res, base)`, `write_log`, `write_truth`, `load_truth`, `iter_realtime(records, speed,
pace)`.  Everything is deterministic for a seed (one `numpy` generator tree).

## Pipeline of the simulator

1. **Motion** (`motions.py`, `kinematics.py`): clips that start and end standing in the N-pose at the
   origin facing −Y, concatenated into a session: `calibration` (N → B → N → C → N, 18 s) + the motion.
   A clip gives the pelvis trajectory, upper-body world orientations and per-foot phases; legs are
   solved analytically (two-link IK, knee toward the foot heading).  Stance feet are pinned at their
   ball point and only rotate about it (heel raise, pivots), so they never slide; when the hip moves
   away the heel rises automatically (smooth reach limit), which also produces push-off and relevé.
   Swing feet follow quintic Hermite curves matching position/velocity/acceleration at lift-off and
   touchdown plus a clearance bump; airborne feet are carried with the pelvis.  Jumps are ballistic
   (pelvis acceleration exactly −g in flight).

   | motion | content | duration (without calibration) |
   |---|---|---|
   | `static` | N-pose stand, ±0.3° upper-body sway | 10 s |
   | `walk` | 5 m square (left turns, 0.7 m corner radius), starts and stops at the origin (middle of a side) | 21 s |
   | `stairs` | 2 approach steps, 4 stairs (0.17 m rise, 0.30 m run) step-over-step | 7 s |
   | `jump` | 3 vertical jumps, 0.25 m, airtime 0.452 s, arm swing | 9 s |
   | `dance` | side steps with big arm swings / torso twist / head nods, a 2-turn pirouette on the right ball (peak ~850 °/s), one jump, windmill arms with knee bounces | 22 s |
   | `elbow` | elbow flexion 0/30/60/90/120/60/0° holds, upper arms hanging then raised 30° | 26 s |
   | `calibration` | the calibration sequence only | 18 s |

2. **Sensors** (`imu.py`): per node a uniform-random mounting rotation and a lever arm (nominal mount
   point from `sim.yaml`, scaled by height, + 1 cm jitter).  True gyro = rate between consecutive
   500 Hz samples (integrates exactly to the orientation); true specific force from the second
   difference of the sensor position (lever-arm centripetal/tangential terms included) + gravity.
   MPU6050 errors: per-axis scale (±3 %), turn-on bias, temperature-dependent bias (node warming
   exponentially), white noise, int16 quantisation, saturation at ±2000 dps / ±16 g.  Firmware-like
   processing: calibration with residuals, VQF 6D at 500 Hz (rest + motion bias estimation), an
   extra random yaw of Wi, 10 ms records (quaternion at the instant, mean acc/gyro over the 5 samples
   ending at the instant, gyro minus VQF's bias estimate), flags (`at_rest` from the firmware's
   variance detector: 0.5 s window of 10 ms block means, gyro range < 1 dps, accel range < 30 mg,
   |a| within 0.1 g of 1 g; saturation > 98 % FS).  A 3 s static pre-roll warms VQF up.
3. **Radio/receiver** (`radio.py`): the TDMA frame starting at `F` carries instants `F−40 … F−10 ms`
   (every sample in two frames); per-node frame loss 0–3 % with bursts; receiver de-dup per node,
   STATUS every 1 s (rx, lost = unrecovered gaps, dup = frames without new samples, EWMA RSSI, nodes
   heard in the last 5 s), TIME every 50 ms stamped when handed to the UART; UART 921600 8N1
   serialisation and USB latency (1 ms + exponential 0.8 ms + rare 15 ms spikes), in order.
   Receiver clock: offset + drift (±25 ppm std) vs host; `seq = (t/10000) mod 65536` of the unwrapped
   time, `t_us` = low 32 bits (`--near-wrap S` puts the 2³² wrap S seconds into the session).
4. **Phones** (`phone.py`): Android on the chest, iPhone on the head (mounts from `network.yaml`, an
   optional true mount error), device pose in a Y-up AR world with random origin/yaw, 60 Hz on the
   phone clock (offset + drift), pose noise, random-walk drift of the AR world, LIMITED /
   NOT_AVAILABLE dropouts (frozen pose) with optional world resets (`seq` restarts), latency/jitter/
   loss, HPOG replies to a simulated 5 Hz → 1 Hz ping schedule (`ping_seq = device << 24 | counter`),
   synthetic blendshapes (+ blinks) for the iPhone only.  A `phone_addr` tag (source 4) precedes
   each phone's first record.
5. **Log**: all records in arrival order; events: `sim_info` at the start and one `calib_pose` per
   capture window (`docs/calibration.md`), written 0.3 s after the window end.

## Ground truth sidecar (`<base>_truth.npz`, `load_truth`)

At every node sample instant (100 Hz, `timing.gt_decimation`): `t_host_us` (rounded) and
`t_host_us_exact`, `t_sim_s`, `rx_instant_us` (unwrapped receiver time), `root_pos (N,3)` (pelvis
joint, W), `seg_quat (N,15,4)`, `contacts (N,2)`, `ball_pos`/`heel_pos (N,2,3)`,
`elbow_flexion_deg`, `knee_flexion_deg (N,2)`; per node `node_q_off` (true sensor→segment),
`node_lever_m`, `node_wi_yaw_rad`, `node_h_true (N,15,4)` (true `q_WS ⊗ q_s⁻¹`, i.e. the h that a
perfect calibration would find at that instant, incl. VQF's drift); `calib_pose/t0_us/t1_us`;
`takeoff_us`, `landing_us`, `airtime_s`; `stair_heights_m`; `rx_clock` (rx0, drift ppm, host0);
per phone `phone<dev>_R_seg_phone`, `_p_seg_phone`, `_clock` (offset s, drift ppm), `_world_yaw_rad`,
`_world_origin_m` (per AR epoch: `p_W = Rz(yaw) p_AR + origin`), `_tracking` (t0, t1, state),
`_resets_us`; `meta` (JSON: motion, seed, clips with their facts, link statistics, sim params).

## Reference logs (`logs/reference/`, regenerate with `tools/make_reference_logs.py`)

| log | content | duration | size (log + truth) |
|---|---|---|---|
| `static` | calibration + 10 s stand, both phones, seed 101 | 28.0 s | 3.0 + 0.95 MB |
| `walk` | calibration + 5 m square, both phones, tracking dropouts 2/min during the walk, seed 102 | 39.4 s | 4.2 + 1.7 MB |
| `jump` | calibration + 3 jumps, both phones, receiver `t_us` wraps 25 s after the session start, seed 103 | 27.3 s | 2.9 + 0.75 MB |

All use the default (noisy) sensor model.

## Live streaming (`tools/sim_stream.py`)

Precomputes the session, then plays it in real time: receiver frames COBS-framed to every TCP client
(`socket://` URL for pyserial), HCAP datagrams to the host's HCAP port from one UDP socket per phone
(first phone bound to the ping port 39541, the second to 39542).  HPNG pings received on those
sockets are answered live from the simulated phone clock; the reply clock is chosen by the device
byte in `ping_seq`.  The precomputed HPOG records are not sent.  `--loop` restarts the session (the
receiver time jumps back, like a receiver reboot).
