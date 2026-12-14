# Workflow: a capture session, end to end

This is the order of work for one dance capture. All commands are run from `host\` in PowerShell with the
project venv (`.venv\Scripts\python.exe`). Every option shown here exists in the tool's `--help`.

> **Status.** Steps that need the suit (power on, sync check on real nodes, phone mounting) have never run on hardware,
> because the hardware is not built yet. The software path (record, calibrate, replay, export) has been run against
> simulator logs only. Rehearse it first with `tools\sim_stream.py` (section 9) before you put the suit on.

```
power on -> sync check -> start run_live (records a log) -> calibration poses -> capture -> stop
         -> replay / check -> export BVH, Blender, VMC
```

## 0. Before the day

* Charge all 15 nodes and the phones. Mark each node with its id.
* Nodes provisioned once (`id`, `cal accel`, `cal gyroscale`; `docs/firmware.md` section 3). That is not repeated per session.
* `config\body.yaml`: set the dancer's `height_m` (and any bone length overrides). `config\nodes.yaml`: the receiver COM port under `serial.port` (or pass `--serial COMx` every time).
* `config\network.yaml`: check `phones` (mount segment, nominal `R_seg_phone`, lever arm `p_seg_phone`). The lever arm values are placeholders until you measure them on your rig.
* A node that is broken or missing can be set to `enabled: false` in `nodes.yaml`; its segment then inherits the parent's orientation. A node that is merely missing at runtime is handled the same way automatically.

## 1. Power on and dress

1. Put on the nodes (`docs/hardware.md` section 4) with the switches **off**, then switch each on. A node shows a
   1 Hz blink until it hears the receiver.
2. Plug the receiver into the PC. Place it high with line of sight to the dancer.
3. Chest phone (OnePlus 11) on the chest harness, portrait, top edge up, screen against the chest, rear camera forward
   (`android/HeadCapAndroid/README.md`). Optional iPhone on the helmet boom for the face (step 3b). The phones and the PC on the same 5 GHz Wi-Fi.
4. Start the phone apps and press **Start**. The Android app shows `Tracking: TRACKING` and `HCAP state: 2 normal` when it is ready.
   Fill in the PC's IP address, or leave it empty so the app learns it from the first ping.
   The iPhone does not run our app (`ios/HeadCap` is shelved): see the next step.

   **iPhone face (Live Link Face).** Install Epic's free *Live Link Face* app. In its Live Link settings add a target with
   the PC's IP address and port **11111** (the default; `face.port` in `network.yaml`), stream in the **ARKit** mode (not
   MetaHuman Animator), and start streaming. Allow UDP 11111 inbound for Python in the Windows firewall. The face needs no
   calibration and no clock sync: the host timestamps each packet on arrival. The iPhone gives the face only, no head
   position or rotation; the head follows its IMU node. Details and the packet format: `docs/notes/livelinkface.md`.

## 2. Start the host and check synchronisation

```powershell
cd host
.venv\Scripts\python.exe tools\run_live.py --serial COM5 --record ..\logs\take1.mclg --calib-out ..\logs\take1_calib.json --bvh
```

* `--serial` is the receiver's COM port (Device Manager). `--record` writes every received frame to a `.mclg` log
  that `replay.py` can replay later. `--calib-out` saves the calibration. `--bvh` writes a BVH on exit
  (default directory `recordings\`, change with `--bvh-dir`).
* Phones appear as soon as their packets arrive; the host pings them for clock sync. Add `--phone-addr DEV=IP`
  (DEV = 0 iPhone, 1 Android) if a phone does not show up. Use `--no-phones` if you capture without phones.
* Live Link Face needs no flag: the host listens on UDP 11111 whenever `face.enabled` is true in `network.yaml`
  (`--no-phones` turns it off too). The status line shows `face N` (packets so far) once the iPhone streams.
* The status line shows per-source rates. Check before calibrating:
  * **All 15 nodes** are listed, each at about 100 samples/s, with little or no loss.
  * Phone(s) at the app's send rate, tracking normal.
  * Node LEDs: a short flash once a second (synced and streaming), not a 1 Hz blink.
* If a node is silent or lossy, fix it now (section 8). Calibration with a bad node marks that node as failed.

To watch the figure live, open a second terminal:

```powershell
cd host
.venv\Scripts\python.exe tools\viz.py          # MPOS on port 39560 (needs: pip install -e ".[viz]")
```

## 3. Calibration poses

Calibrate every session, after the suit is on and the nodes have warmed up for a few minutes. The dancer stands where the
origin should be and faces the direction that should become -Y. Phones must show tracking normal. Details and the pose
descriptions are in `docs/calibration.md`.

In the `run_live.py` window press the key for a pose; the tool counts down 3 s, then the dancer holds still for 3 s
(`HOLD STILL`), and a `calib_pose` event is written into the log and the pipeline.

| Step | Key | Pose | What to do |
| --- | --- | --- | --- |
| 1 | `n` | **N** (3 s still) | Upright, feet parallel, hip width, arms at the sides, palms on the thighs, head level. |
| 2 | `b` | **B** "ski pose" | Knees bent, hips back, torso bowed 30 to 45 degrees, arms straight forward and horizontal. Symmetric, no twist. Feet do not move. |
| 3 | `n` | **N** | Back to N. |
| 4 | `c` | **C** "tiptoe" | Up on the balls of both feet, heels 25 to 35 degrees up, legs straight. |
| 5 | `n` | **N** | Back to N. |
| (6) | `p` | **P** (optional) | Only if `pivot_fit.enabled` is on in `solver.yaml`: bow and twist the phone segment more than 30 degrees. |

Calibration is solved at the next tick after a mark; each further mark refines it. Look at the report on screen or
in the saved JSON. If a node says **weak heading**, its segment did not rotate enough: bow deeper, raise the arms
higher, rise higher on the toes. A large **axis tilt** means a poorly symmetric pose. A **not still** warning means
the dancer moved during the hold. Repeat the sequence if any node fails. Failed nodes are treated as missing.

Do not stop and restart a phone app after calibrating: the AR world is reset, and the stored alignment is then wrong.
If it happens, calibrate again.

## 4. Capture

1. Return to the N-pose for a moment (optional, but it gives a clean first frame).
2. Dance. The solver runs at 100 Hz and writes the same frames to every enabled output (MPOS for the viewer and Blender,
   optional VMC, BVH on exit). The log in `--record` gets everything.
3. End the take with `q` or Ctrl-C. The log is flushed; the BVH is written to `recordings\` and its path is printed.

Tips for dance: keep the chest phone's camera unobstructed, avoid sprays and long hair in front of it, and stay inside a
reasonably lit, textured area (ARCore tracks features).

## 5. Replay and check

The log you recorded is the master copy. Replay it through the same pipeline code as the live run:

```powershell
.venv\Scripts\python.exe tools\replay.py ..\logs\take1.mclg
.venv\Scripts\python.exe tools\replay.py ..\logs\take1.mclg --calib ..\logs\take1_calib.json --dump ..\logs\take1_frames.npz
.venv\Scripts\python.exe tools\replay.py ..\logs\take1.mclg --no-phone          # root position without the phones
.venv\Scripts\python.exe tools\replay.py ..\logs\take1.mclg --check-determinism # runs twice, compares bytes
```

`replay.py` prints the metrics. Ground-truth metrics (orientation RMS, root RMS, return error, contact F1) are only
available for **simulator** logs, which come with a `_truth.npz`. For a real take there is no ground truth, so check
visually and with the stats instead:

```powershell
.venv\Scripts\python.exe tools\viz.py --log ..\logs\take1.mclg                                   # interactive
.venv\Scripts\python.exe tools\viz.py --log ..\logs\take1.mclg --render ..\logs\take1.gif --skip-s 20 --max-s 10
```

Things to look at: feet staying on the ground between steps (no sliding, no sinking), the root path closing when you
return to the start, the standing pose after calibration looking like the N-pose, packet loss and latency in the
stats panel. Changing `config\solver.yaml` settings and replaying is the way to tune. `--set solver.chain.enabled=false`
overrides one setting for one run (`--set FILE.KEY=VALUE`).

## 6. Export

### BVH

* **Live:** `run_live.py ... --bvh` writes `recordings\capture_<date>_<time>.bvh` on exit (prefix, rate, units and rest pose
  are under `outputs.bvh` in `network.yaml`: 100 Hz, metres, N-pose rest, ZXY).
* **From a log (after the fact):** there is no BVH option in `replay.py`. Use the Python API:

  ```powershell
  .venv\Scripts\python.exe -c "from mocap.config import Config; from mocap.pipeline import run_log; from mocap.skeleton import Skeleton; from mocap.outputs.bvh import write_bvh; cfg = Config.load(); write_bvh('take1.bvh', Skeleton.from_config(cfg.body), run_log(r'..\logs\take1.mclg', cfg))"
  ```

* **Blender import:** File > Import > Motion Capture (.bvh). Forward `-Z Forward`, Up `Y Up`, Scale `1.0` (metres) or `0.01`
  (if `units: cm`), enable "Update Scene FPS" for 100 Hz. The armature stands upright, faces -Y and its left is +X (`docs/outputs.md`).

### Blender (live and keyframed)

Install the add-on from `host\blender_addon\mocap_live` (`docs/outputs.md`, "Blender add-on"), open the **Mocap** tab in the
3D view sidebar (`N`), **Create Mocap Armature** or pick your own armature and a mapping preset, press **Start** (port 39560),
and tick **Record** to insert keyframes while the host is running. To get a take into Blender from a recorded log, replay it
into the live view (`viz.py --log` shows it; for the add-on, use the BVH route above).

### VMC (VSeeFace, VNyan, Unity VMC receivers)

```powershell
.venv\Scripts\python.exe tools\run_live.py --serial COM5 --vmc 127.0.0.1:39539
```

Turn on the VMC receiver in the receiving program on port 39539. If the avatar's left and right are swapped, mirror in
the receiver. VMC options (root mode, blendshape names, rest arm angle) are under `outputs.vmc` in `network.yaml`.
Face blendshapes go out only when the iPhone (Live Link Face) or the experimental Android face feature supplies them;
they stop 0.5 s after the last face packet.

## 7. End of session

* Switch off all nodes, charge them, wipe the straps.
* Keep `take1.mclg` and the saved calibration. The log contains the `calib_pose` events: `calibrate_from_log` can reproduce
  the calibration from it later, so the log alone is enough to redo everything.

## 8. Troubleshooting

| Symptom | Likely cause and what to do |
| --- | --- |
| `run_live.py` cannot open the port | Wrong COM port, or another program (PlatformIO monitor, Arduino) holds it. Close it. The receiver port is binary COBS, a text terminal shows garbage; do not use it for debugging. |
| No node data at all | Receiver not flashed, or channel mismatch: receiver channel is the build flag `MOCAP_DEFAULT_CHANNEL`, node channel is NVS (`chan`). Make them equal and `reboot` the nodes. Check the node LED: a 1 Hz blink means no beacon heard. |
| One node never appears | Check its LED. Three short flashes every 2 s = no id set (`id <n>`). 10 Hz blink = IMU not found (wiring, GPIO21/22/19, power). Double flash every second = low battery. |
| Node shows 1 Hz blink only | Unsynced: it hears no beacons. Move the receiver closer or higher, check channel, check that the receiver LED is solid or blinking at 1 Hz (10 Hz = radio init failed). |
| Lots of lost samples on some nodes | Body shadowing or range. Raise the receiver, put it in line of sight, avoid metal. Check `lost` and RSSI in the status. A low battery also reduces TX power. |
| Calibration says a node failed or "weak heading" | The node's segment did not rotate enough in B or C. Repeat the poses with bigger movement. Make sure the straps are tight and the dancer is still during N. |
| After calibration the standing pose is not upright, a limb is rotated about vertical | Wrong heading for that node: repeat B/C. If it happens on a symmetric pair of nodes, check the sign table in `solver.yaml` (`calibration.heading.poses.<pose>.axis_sign`); it was derived by hand and verified in the simulator only. |
| Orientation drifts over minutes | Yaw drift of the 6-axis fusion (no magnetometer). The drift correction needs the phone and hinge joints; keep the chest phone tracking. Without a phone the drift is only limited by the joint constraints and priors. Recalibrate when it gets large. A node that is still warming up drifts more: let the suit warm up for a few minutes before calibrating. |
| Root position drifts or jumps | Phone not tracking (`limited` or `not available`), poor light, or the camera is covered. Without a phone, root position drifts; replay with `--no-phone` shows the fallback accuracy. |
| Feet slide or sink | Contact detection thresholds in `solver.yaml` (`contacts`). Tune by replaying the same log. |
| No face on the avatar, status line has no `face N` | The app's target is not this PC or not port 11111, a different network, or the firewall blocks UDP 11111 for Python. The app must stream in ARKit mode. |
| Phone does not appear on the host | Different network or Wi-Fi 2.4 GHz with client isolation. Firewall: allow UDP 39540 inbound for Python. iOS: "Local Network" permission must be allowed. Pass `--phone-addr DEV=IP`. Check the host IP typed in the app. |
| Phone clock offset jumps | Packets arriving in bursts (poor Wi-Fi). Use 5 GHz close to the router. |
| Phone app stops when the screen locks | Android: battery setting "Unrestricted" for HeadCap; see its README. |
| Viewer very slow | Matplotlib live view reaches about 15 to 20 fps; use `--fps`, or render offline. |
| BVH looks sideways in Blender | Import with `-Z Forward` and `Y Up`. |
| Avatar mirrored in VMC receiver | Use the receiver's mirror option. |
| Replay differs between runs | It must not: `replay.py --check-determinism` compares two runs byte for byte. If it fails, report it with the log. |

## 9. Rehearse with the simulator (no hardware)

The simulator plays a full session (calibration poses included) into the same ports as the real hardware:

```powershell
# terminal 1: virtual receiver + phones, repeating
.venv\Scripts\python.exe tools\sim_stream.py --motion dance --phones android,ios --loop
# terminal 2: the host, reading the simulator instead of a COM port
.venv\Scripts\python.exe tools\run_live.py --serial socket://127.0.0.1:39570 --record ..\logs\rehearsal.mclg
# terminal 3: the viewer
.venv\Scripts\python.exe tools\viz.py
```

The simulator session starts with 18 s of calibration poses. `sim_stream.py` only prints the `calib_pose` windows; it does
not send them, so in live mode no calibration is solved unless you mark the poses yourself at the right moments (keys
`n`, `b`, `n`, `c`, `n`, or `--auto-mark KEY@SECONDS`), which is fiddly. Without a calibration the frames come out with the
identity calibration (`calib 0` in the status line). For a calibrated result with the simulator, **replay a simulator
log** (`python -m mocap.sim ...` writes the `calib_pose` events into the log) instead of streaming it. Use the live
simulator to test the plumbing (ports, phones, MPOS, viewer, recording, BVH), not the accuracy.

Speed: on the development machine the solver replayed a 40 s log in about 160 s while other jobs were running, and
`run_live.py` against the simulator reported skipped ticks. Expect replay to be slower than real time until the solver
is optimised.
