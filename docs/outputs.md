# Outputs

The solver produces one `PoseFrame` per 10 ms (100 Hz). Everything in `host/mocap/outputs/` consumes
that stream. All outputs are configured under `network:` in `config/network.yaml`
(`mpos`, `outputs.vmc`, `outputs.bvh`, `outputs.viz`) and fanned out by `OutputHub`.

| Output | Module | Default | Consumer |
| --- | --- | --- | --- |
| MPOS pose stream (UDP, 488 B) | `outputs/posestream.py` | on, 127.0.0.1:39560, 100 Hz | Blender add-on, `viz.py` |
| VMC (OSC over UDP) | `outputs/vmc.py` | off, 127.0.0.1:39539 | VSeeFace, VNyan, VMC-capable engines |
| BVH file | `outputs/bvh.py` | off, `recordings/` | Blender, MotionBuilder, any BVH importer |
| Viewer | `tools/viz.py` | - | stick figure, live or offline |

Face blendshapes (52, ARKit order) in `PoseFrame.blendshapes` come from the iPhone running Live Link Face
(`network.face`, UDP 11111, `docs/notes/livelinkface.md`) and ride along in MPOS (flag bit 0) and VMC
(`/VMC/Ext/Blend/Val`, `send_blendshapes`). Target in the app: this PC's IP, port 11111, ARKit mode. They are stamped with the
host arrival time, not synchronised to the body (the face may lead or lag by a few tens of ms), and stop 0.5 s after the last
packet. BVH has no face channels.

World convention (SPEC section 3): W is Z-up in metres, the subject faces -Y, the subject's left is +X.

## Python API

```python
from mocap.config import Config
from mocap.outputs.hub import OutputHub

cfg = Config.load()               # or Config.load(config_dir)
with OutputHub(cfg) as hub:          # opens the enabled sinks
    for pose in poses:               # PoseFrame objects from the solver
        hub.send(pose)
```

`OutputHub.start_bvh()` / `stop_bvh()` start and stop BVH recording; `close()` returns the files written.
The hub is a library class: it is not wired into a `host` command line by this work (the solver
pipeline owner calls `hub.send` per frame).

## MPOS pose stream

`PoseStreamSender(host, port, rate_hz)` packs a `PoseFrame` into an MPOS v1 datagram (protocol in
`docs/protocol.md`, section MPOS) and sends it. `PoseStreamReceiver(host, port)` binds a socket and
`poll()` / `wait(timeout_s)` return `MposFrame` objects; it tracks sequence gaps (`stats.lost`), ignores
reordered packets, and treats a large backwards jump as a sender restart. The Blender add-on and
`tools/viz.py` use the same format (the add-on carries a vendored decoder and never imports the host).

## VMC

Enable with `network.outputs.vmc.enabled: true` (or construct `VmcSender(skeleton, host, port, rate_hz)` directly). Each tick sends an
OSC bundle: `/VMC/Ext/OK`, `/VMC/Ext/T`, `/VMC/Ext/Root/Pos`, one `/VMC/Ext/Bone/Pos` per humanoid bone,
and `/VMC/Ext/Blend/Val` plus `/VMC/Ext/Blend/Apply` when blendshapes are present.

Receiver setup (VSeeFace / VNyan style):

1. In the receiver, enable the VMC/OSC **receiver** and set its port to 39539 (the config default).
2. Set `host` in `config/network.yaml` to the receiver machine (127.0.0.1 if it runs on the same PC).
3. Start the host; the avatar should follow the suit. Tell the receiver to use the "face the camera"
   or no extra mirroring options first; mirror only if your avatar appears left-right swapped.

Options: `root_mode` (`floor`: Root/Pos is the floor point under the pelvis and Hips carries the height;
`hips`: Root/Pos is the pelvis), `blend_name_style` (`arkit` `eyeBlinkLeft` or `pascal` `EyeBlinkLeft`),
`rest_arm_abduction_deg` (receiver rest pose, 90 = T-pose as in Unity humanoid), `rate_hz`
(must divide the 100 Hz source by an integer ratio).

Coordinates are converted to Unity's frame (left-handed, Y-up, character facing +Z) in one place
(`w_to_unity_quat`); the conversion is covered by basis-vector tests. See `docs/notes/outputs.md` for
what has and has not been checked against a real receiver.

## BVH

`BvhWriter` / `write_bvh` write a 21-joint hierarchy (pelvis ROOT with position channels, five End
Sites). Enable recording with `outputs.bvh.enabled: true`; files go to
`<directory>/<file_prefix>_<YYYYmmdd_HHMMSS>.bvh`. Options: `rate_hz` (resampled to a fixed grid),
`units` (`m` or `cm`), `rest_pose` (`N` arms down, `T` arms out), `rotation_order` (default `ZXY`).

The file is Y-up with the character facing +Z. **Blender import settings**
(File > Import > Motion Capture (.bvh)):

* Forward: `-Z Forward`, Up: `Y Up` (Blender's defaults)
* Scale: `1.0` for `units: m`, `0.01` for `units: cm`
* Rotation: the importer default (Native Euler) is fine; Quaternion also works
* Frame Start 1; enable "Update Scene FPS" to keep the file's 100 Hz

The imported armature stands upright, faces -Y, and its left side is +X, i.e. it matches the mocap
world W. With `rest_pose: N` the bones are in the calibration pose at frame 0; use `T` if you plan to
retarget to a T-pose rig.

## Blender add-on (`host/blender_addon/mocap_live/`)

Live retargeting from the MPOS stream to any armature. Requires Blender 4.2 or newer (verified on
5.2 only, see the notes file).

### Install

*Extension (4.2+, recommended)*: build and install the extension zip:

```
blender --command extension build --source-dir host/blender_addon/mocap_live --output-dir out
```

then in Blender: Edit > Preferences > Get Extensions > the arrow menu > Install from Disk, choose
`out/mocap_live-1.0.0.zip`, and enable it.

*Legacy*: zip the `mocap_live` folder (the folder must be the zip root entry) and use Preferences >
Add-ons > Install from Disk. The add-on needs no packages beyond Blender's bundled numpy.

### Workflow

1. Start the host so MPOS is being sent (or use the simulator / `tools/viz.py --demo` style sender).
2. In the 3D viewport press `N`, open the **Mocap** tab.
3. **Create a target**: press **Create Mocap Armature** (uses the built-in skeleton, or set "Skeleton JSON"
   to a file produced by `host/tools/export_skeleton.py` for your measured body), or pick your own
   armature in **Armature**.
4. Choose the **Mapping** preset: Mocap Live, Unity Humanoid, BVH Names, Mixamo, Rigify Metarig, or
   Custom. **Auto-detect** guesses the preset from bone names. Edit the Bone Mapping list for custom rigs
   (an empty target means the source bone is not driven; unmapped target bones follow their parent).
5. Optional: **Root Location** (with scale Auto / Custom), **Blendshapes** (pick the face mesh; shape
   keys are matched to ARKit names case/separator-insensitively), **Record** (keyframes follow the
   packet time).
6. Set Address (`0.0.0.0` to accept other machines) and Port (39560), press **Start**. The status line
   shows packets per second and losses. **Stop** and **Reset Pose** are in the same panel.

Retargeting is general: it works from segment-to-W orientations and the target rig's rest matrices
(any bone roll or rest pose, including Rigify's), with no per-rig constants. The math lives in
`retarget.py` and is plain numpy, unit-tested outside Blender.

### Skeleton export

```
py host/tools/export_skeleton.py --out skeleton.json
py host/tools/export_skeleton.py --height 1.82 --out skeleton.json
py host/tools/export_skeleton.py --update-addon     # rewrite the add-on's built-in default
```

(`py` stands for the venv Python, `host/.venv/Scripts/python.exe` on Windows.)

## Viewer (`host/tools/viz.py`)

Optional dependency: `pip install -e "host[viz]"` (matplotlib).

```
py host/tools/viz.py                          # live, MPOS on 0.0.0.0:39560
py host/tools/viz.py --udp 39560              # explicit port, or HOST:PORT
py host/tools/viz.py --log run.mclg           # replay a log through the solver pipeline
py host/tools/viz.py --truth truth.npz        # simulator ground truth
py host/tools/viz.py --demo walk              # simulated motion
py host/tools/viz.py --demo walk --render out.png
py host/tools/viz.py --log run.mclg --render out.gif --skip-s 2 --max-s 6
```

It draws the stick figure in an orthographic view (camera on the -Y side, +X to the right), ground grid,
the root trail, foot-contact indicators (colour change), and a text panel with `PoseFrame.stats`.
`--render` is offline (Agg backend, no window) and writes PNG or GIF; `--udp` cannot be rendered. `--log`
needs `mocap.pipeline` (`pipeline.run_log`); if it is missing the tool prints a clear message.
`--fps`, `--trail-s`, `--radius` override `outputs.viz`; `--speed` scales replay speed.

The live window reaches about 15 to 20 frames per second with the TkAgg backend on the development
machine (not the 30 fps default target); see `docs/notes/outputs.md`.

## Tests

```
cd host
.venv/Scripts/python.exe -m pytest tests/test_posestream.py tests/test_vmc.py tests/test_bvh.py \
    tests/test_addon_retarget.py tests/test_viz.py tests/test_blender_integration.py
```

`test_blender_integration.py` runs the add-on inside a real headless Blender and is skipped when no
Blender is found; set `MOCAP_BLENDER` to a `blender.exe` path to select one.
