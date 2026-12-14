# IMU Motion Capture Suit

A low-cost full-body motion capture system for dance. Fifteen small wireless sensor nodes (ESP32 plus MPU6050 IMU)
measure the orientation of 15 body segments. A Python host fuses them with the position tracking of an Android phone
on the chest (ARCore) and, optionally, the face blendshapes of an iPhone on a helmet boom (Epic's Live Link Face app) into a
skeleton pose at 100 Hz. The pose goes to a live viewer, Blender, VMC receivers (VSeeFace, VNyan), or into a BVH file.

**Status:** the host software, the simulator and the firmware and phone-app sources exist, and the host runs end to
end on simulated data. **One arm has been built and tested on real hardware, with inverse kinematics; measured yaw
drift is about 2 degrees per minute per node.** The other body segments, the full 15-node radio chain and the phones
have not been tested on hardware yet. See the status table below.

The binding design document is [`SPEC.md`](SPEC.md). Everything is checked against the simulator first, because the
full suit is not built yet.

## Architecture

```
 15 x node (ESP32 DevKit V1 + MPU6050, VQF 6-axis fusion, 500 Hz -> 100 Hz records)
      |  ESP-NOW broadcast, TDMA: 16 slots x 1.25 ms in a 20 ms frame, 2.4 GHz, 6 Mbps
      v
 receiver (ESP32 DevKit V1)  --- beacon every 100 ms (time sync) --->  nodes
      |  UART over USB, 921600 baud, COBS frames (SAMPLE / STATUS / TIME)
      v
 +-------------------------------- host PC (Python 3.11+) ---------------------------------+
 |  io_serial -> timesync -> buffers -> calibration -> drift -> FK skeleton -> root KF       |
 |                            ^                                  contacts, chain            |
 |  io_phone  (UDP 39540 HCAP, pings 39541) --------------------+                           |
 |            (UDP 11111 Live Link Face: face blendshapes) -----+                           |
 |                                                                                          |
 |  PoseFrame @ 100 Hz -> OutputHub -> MPOS (UDP 39560) -> Blender add-on, tools/viz.py     |
 |                                  -> VMC / OSC (UDP 39539) -> VSeeFace, VNyan, Unity      |
 |                                  -> BVH file                                             |
 |  every input also -> .mclg log -> tools/replay.py (bit-identical replay)                 |
 +------------------------------------------------------------------------------------------+
      ^                                         ^
      | UDP / 5 GHz Wi-Fi                       | UDP / 5 GHz Wi-Fi
 OnePlus 11, chest, ARCore                 iPhone 17, helmet boom, Live Link Face app
 (root position, absolute yaw)             (face blendshapes only), optional
```

The Android phone, the face stream, both, or neither may be present; the host runs in all four cases (it is less accurate in root position
and yaw without phones). Without hardware, `host/mocap/sim` produces the same byte streams from simulated dance motion.

Conventions (`SPEC.md` section 3): Hamilton quaternions (w, x, y, z), world frame W is Z-up in metres, the subject faces
-Y and the subject's left is +X. All time is host microseconds.

## Repository map

| Path | What |
| --- | --- |
| `SPEC.md` | Master spec: wire formats, conventions, milestones. Binding. |
| `config/` | `nodes.yaml` (nodes, TDMA, serial), `network.yaml` (phones, ports, outputs), `body.yaml` (height, bones), `solver.yaml` (all solver and calibration constants), `sim.yaml` (simulator only) |
| `firmware/common/` | Wire structs (`mocap_proto.h`), CRC16, COBS, shared by both firmwares |
| `firmware/node/` | Sensor node, PlatformIO. Vendored VQF fusion |
| `firmware/receiver/` | ESP-NOW receiver and UART bridge, PlatformIO |
| `android/HeadCapAndroid/` | OnePlus 11 app (Kotlin, ARCore), HCAP v2 over UDP |
| `ios/HeadCap/` | iPhone app (Swift, ARKit), XcodeGen project. **Shelved** (never built, no Mac); the iPhone runs Live Link Face instead |
| `host/mocap/` | Host library: `math3d`, `protocol`, `calibration`, `skeleton`, `drift`, `contacts`, `root_kf`, `chain`, `pipeline`, `sim/`, `outputs/` |
| `host/tools/` | `run_live.py`, `record.py`, `replay.py`, `viz.py`, `sim_stream.py`, `make_reference_logs.py`, `export_skeleton.py` |
| `host/blender_addon/mocap_live/` | Blender add-on (live retargeting from MPOS) |
| `host/tests/` | pytest suite (565 tests) |
| `logs/reference/` | Simulator-generated reference logs: `static`, `walk`, `jump` (with ground truth) |
| `docs/` | Documentation, see below |

## Quick start (no hardware, simulator only)

All commands from `host\` in PowerShell. Python 3.11+, packages installed into `host\.venv`
(`pip install -e ".[dev,viz]"`; `viz` adds matplotlib for the viewer).

**1. Generate a simulated session** (calibration poses plus a 5 m square walk, both phones, seed 1; about 40 s of compute):

```powershell
cd host
.venv\Scripts\python.exe -m mocap.sim --motion walk --phones android,ios --seed 1 --out ..\logs\walk
```

This writes `..\logs\walk.mclg` (the log) and `..\logs\walk_truth.npz` (ground truth). Other motions: `static`, `stairs`,
`jump`, `dance`, `elbow`, `calibration`. Ready-made logs are in `logs\reference\`.

**2. Replay it through the solver and print the accuracy against the ground truth:**

```powershell
.venv\Scripts\python.exe tools\replay.py ..\logs\walk.mclg
```

On the simulated walk this gave: orientation 1.78 degrees RMS, root position 1.5 cm RMS, loop-closure error 3.5 cm over
an 18.7 m path, foot-contact F1 0.97. (Simulated data with simulated errors; real sensors will do worse.) The solver took
about 160 s for 40 s of data on the development machine while other work was running, so replay is slower than real time.
Useful options: `--no-phone`, `--no-drift`, `--dump frames.npz`, `--check-determinism`.

**3. Look at it** (offline render to a PNG, no window needed; `.gif` also works):

```powershell
.venv\Scripts\python.exe tools\viz.py --log ..\logs\walk.mclg --render ..\logs\walk.png --skip-s 20 --max-s 6
```

`viz.py --log ..\logs\walk.mclg` (without `--render`) opens the interactive window. `viz.py --demo walk` shows simulated motion without the solver.

**4. Live: stream the simulator into the host** (three terminals):

```powershell
# terminal 1: virtual receiver (TCP 39570) and virtual phones (UDP)
.venv\Scripts\python.exe tools\sim_stream.py --motion walk --phones android,ios --loop
# terminal 2: the host, reading the simulator as if it were the receiver; records a log and a BVH
.venv\Scripts\python.exe tools\run_live.py --serial socket://127.0.0.1:39570 --record ..\logs\live.mclg --bvh
# terminal 3: live stick-figure viewer (MPOS on UDP 39560)
.venv\Scripts\python.exe tools\viz.py
```

`run_live.py` shows a status line with node and phone rates. Run this way, `sim_stream.py` does not mark the calibration
poses for the host, so the host runs with the identity calibration (`calib 0`); it checks the plumbing (ports, phones,
MPOS, recording, BVH), not the accuracy. Use step 2 for accuracy. While testing, the live run skipped ticks and logged
some feed errors; see the status notes below.

Run the tests:

```powershell
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe -m ruff check .
```

## Status per milestone

"Needs hardware" means the code exists and builds or runs in the simulator or on the PC, but the acceptance
number in `SPEC.md` section 10 can only be measured on real parts.

| # | Milestone | State |
| --- | --- | --- |
| M1 | `math3d` and tests | Built and tested (host). |
| M2 | Node firmware | Builds (reported in `docs/notes/firmware.md`) and has native unit tests. **Run on real hardware** in the arm: yaw drift about 2 degrees per minute per node (target under 1). The 90 degree turn check (within 2 degrees) is not measured yet. |
| M3 | ESP-NOW chain | Receiver and node firmware build; TDMA and airtime worked out on paper (`docs/firmware.md`). **Needs the full suit**: 99 % delivery for 15 nodes and skew under 1 ms are not measured yet. The 6 Mbps broadcast rate setting is unverified on a classic ESP32. |
| M4 | Record and replay | Built and tested in the simulator: `.mclg` format, `record.py`, `replay.py`, `--check-determinism`. |
| M5 | Calibration, skeleton, viewer | Built and tested in the simulator (N, B, C poses, random mounts and yaw frames; see `docs/calibration.md` for the measured error). |
| M6 | Phone ingestion and sync | Host side built and tested in the simulator. Android app: written, **not compiled**; iOS app: written, **never compiled** and shelved (no Mac; the iPhone sends its face with Live Link Face, built and tested on byte vectors only, never with a real iPhone). **Needs hardware** for the real phones. |
| M7 | Root KF, contacts, drift | Built and tested in the simulator; numbers above. A solver revision is in progress. The 5 m square, stairs, jump and no-phone fallback figures are simulator-only. |
| M8 | Outputs | VMC, BVH, MPOS and the Blender add-on built and tested (add-on integration test runs only if a Blender is available). Not checked against a real VSeeFace or VNyan receiver. |

Not built or not verified yet: the radio chain at 15 nodes, the full 15-node body mount, real ARCore and ARKit
tracking, FSR insole input, long-duration drift on a real body.

Known issue found while writing these docs: in one live run (`sim_stream.py` plus `run_live.py` with no calibration
marks) the status line reported `feed error: IndexError: index -131 is out of bounds for axis 0 with size 1` repeatedly
and `skipped N ticks`. This was seen while other solver work was being edited, so it may be transient. See
`docs/workflow.md` section 9.

## Documentation

| Doc | Contents |
| --- | --- |
| [`docs/hardware.md`](docs/hardware.md) | Bill of materials, wiring, mounting per segment, power budget, bring-up order |
| [`docs/workflow.md`](docs/workflow.md) | A capture session end to end, exports, troubleshooting |
| [`docs/firmware.md`](docs/firmware.md) | Node and receiver firmware: build, provisioning, console, LEDs, timing, hardware checklist |
| [`docs/calibration.md`](docs/calibration.md) | N, B, C calibration poses, quality report, `calib_pose` events |
| [`docs/simulator.md`](docs/simulator.md) | Simulator, reference logs, live streaming |
| [`docs/outputs.md`](docs/outputs.md) | MPOS, VMC, BVH, Blender add-on, viewer |
| [`docs/protocol.md`](docs/protocol.md) | Wire formats in detail |
| [`docs/solver.md`](docs/solver.md) | Solver (drift, contacts, root filter), being written |
| [`android/HeadCapAndroid/README.md`](android/HeadCapAndroid/README.md) | Build and use the Android app |
| [`docs/notes/livelinkface.md`](docs/notes/livelinkface.md) | iPhone face stream (Live Link Face): packet format, sources, design |
| [`ios/HeadCap/README.md`](ios/HeadCap/README.md) | The shelved own iOS app |
| [`docs/notes/`](docs/notes) | Per-component deviations, assumptions and open issues |

## Hardware at a glance

15 x ESP32 DevKit V1 with a GY-521 (MPU6050), a 1S LiPo, a low-dropout 3.3 V regulator (the board's AMS1117 cannot run
from a LiPo), a switch and a charger each, one more DevKit as the receiver, OnePlus 11 on the chest, optionally an
iPhone 17 on a helmet (face only, Live Link Face). Details in [`docs/hardware.md`](docs/hardware.md).
