# Outputs: deviations, verification, open assumptions

Companion to `docs/outputs.md`. Covers SPEC sections 5.6, 9.1, 9.4, 9.9, 9.11, 10.

## Deviations and decisions

* **Config additions** (all with defaults, nothing renamed): `network.outputs.{vmc,bvh,viz}` keys in
  `config/network.yaml` and `host/mocap/config.py`.
* **OutputHub is not wired into a CLI.** `pipeline.py` and `tools/replay.py` belong to the solver
  work; they do not call `OutputHub`. `hub.send(pose)` is the integration point.
* **BVH axes.** Files are Y-up with the character facing +Z, `(x, y, z)_file = (x_W, z_W, -y_W)`, so
  Blender's default importer settings (-Z forward, Y up) give an upright subject facing -Y with left
  = +X, identical to W. The root OFFSET is 0 and the position channels carry the absolute pelvis
  position. Default rotation order is `ZXY`. Euler angles are unwrapped over time and may exceed
  +-180 deg.
* **BVH rest pose.** `rest_pose: N` writes rotations relative to the calibration pose (identity at
  calibration); `T` rotates the arms out by `T_POSE_ABDUCTION_DEG` and expresses rotations relative to
  that T-pose (`outputs/rest.py`, shared with VMC).
* **BVH time base.** Frames are resampled onto a fixed `rate_hz` grid from `t_us`; gaps hold the next
  frame, faster input is decimated.
* **Blender BVH import creates only the 21 joints** (End Sites are not bones in Blender 5.2). Tests
  compare joint positions only.
* **VMC.** Orientation conversion W to Unity is a basis change applied to the quaternion (handedness
  flip handled by negating the pseudovector axis), implemented once in `w_to_unity_quat`.
  `root_mode: floor` is the default so that the receiver keeps the avatar on the floor.
* **Add-on isolation.** The add-on must not import `mocap`: it has a vendored MPOS decoder
  (`mpos.py`) and its own skeleton JSON reader. The Blender check `addon_has_no_host_import` asserts the host package is not imported, and
  `test_addon_retarget.py` checks the vendored decoder against the host `protocol` module.
* **Blender specifics handled:** operator/panel class names follow `bl_idname`
  (`MOCAP_LIVE_OT_*`); `from __future__ import annotations` is not used in `settings.py` and
  `operators.py` (property annotations must be evaluated); 5.x layered actions are accessed through an
  `all_fcurves` helper that also works on 4.x; the extension manifest tagline is at most 64 characters.
  ruff ignores `N801`/`RUF012` for `blender_addon/*` for those reasons.
* **Viewer projection.** `viz.py` does not use mplot3d (about 7 fps in measurement). It uses a 2D axes
  with its own orthographic projection (camera on the -Y side, 20 deg elevation) and blitting. The
  axis gizmo is drawn with lines and text.
* **Viewer log mode** imports `mocap.pipeline` lazily and prints a clear message if `run_log` is not
  available.

## Verified

Real Blender **5.2.0 LTS** (Windows), headless (`--background`), run by
`host/tests/test_blender_integration.py` (13 tests, about 20 s) which drives
`host/tests/blender_scripts/addon_check.py` (11 named checks):

* add-on enables from an extension-style scripts directory, and imports no `mocap` module;
* Create Mocap Armature: joint head/tail positions match `Skeleton.fk` within 3 mm and bone directions
  within 0.5 deg;
* applying real frames (simulated walk) reproduces FK joint positions;
* root location with Auto / Custom scale;
* UDP listener: the timer is registered, and `tick`/`process` receive packets sent by
  `PoseStreamSender` (timers do not fire in `--background`, so the tick function is called directly);
* keyframes: frame numbers follow the packet time;
* ARKit blendshapes drive shape keys;
* Rigify metarig: T-pose retarget with rolled rest matrices;
* unregister is clean (timer removed, properties and classes removed, socket closed);
* BVH import of a file written by `BvhWriter` with default importer settings: joint count, upright, left
  = +X, facing -Y, positions within 1 mm of FK at sampled frames;
* extension validate and build (`blender --command extension validate/build`) succeeded.

An ad-hoc run in the Blender GUI also executed the add-on enable and operators.

Python-side (no Blender): MPOS send/receive over loopback including loss and restart handling; VMC
bundle well-formedness (parsed with python-osc and `parse_bundle`), handedness by basis vectors, N to T
rest conversion; BVH writer/reader round-trip within 1 mm and 0.1 deg; add-on retarget math (pure
numpy); viewer conversion, projection handedness, PNG and GIF offline renders, CLI, live loop with a
fake canvas. Full suite: 453 passed (baseline 347 plus the 106 tests of the files listed above).

Viewer, live TkAgg run with a threaded 100 Hz loopback sender: about 15 to 20 frames/s displayed, 0
packets lost. Per-frame compute is about 5 ms; the limit is the Tk blit (about 20 to 33 ms at
1000x700) plus paint on this machine. The panel text refreshes at 2 Hz to save time. **The 30 fps
target is therefore not reached on TkAgg here**; a faster backend (Qt) could approach it, untested.

## Not verified

* The sidebar panel was not looked at visually (panel code runs only in the GUI draw path).
* Blender 4.2 to 4.5 and 5.0/5.1: only 5.2 is installed. The manifest says `blender_version_min =
  4.2.0` and the code has 4.x compatibility paths (fcurve access), but these were not run.
* Multi-minute live sessions, real network (non-loopback) delivery, and UDP loss on Wi-Fi.
* Legacy (non-extension) install of the zip was not exercised.
* No VMC receiver was available (VSeeFace, VNyan, Warudo, VRM viewers): see below.
* GUI behaviour of the timer under heavy scene load (timer interval vs. frame rate).

## Unverified VMC receiver assumptions

The sender follows the public VMC protocol description (marionette: `/VMC/Ext/OK`, `/VMC/Ext/T`,
`/VMC/Ext/Root/Pos`, `/VMC/Ext/Bone/Pos`, `/VMC/Ext/Blend/Val`, `/VMC/Ext/Blend/Apply`). Not checked
against a real receiver:

* That receivers expect bone rotations relative to the T-pose in Unity's left-handed frame with the
  character facing +Z (assumed from the protocol and Unity humanoid conventions). A mirrored or
  rotated-by-180-degrees avatar would indicate the conversion (or the receiver's mirror option) is at
  fault.
* That `Root/Pos` with the floor point (`root_mode: floor`) plus a Hips local position is what
  receivers want; `root_mode: hips` is the alternative if the avatar floats or sinks.
* Blendshape names: ARKit camelCase by default; some receivers want PascalCase (`blend_name_style`).
  VRM avatars may need the receiver's own ARKit mapping.
* Arm rest angle: `rest_arm_abduction_deg: 90` assumes receivers expect a T-pose reference.
* The bundle layout (one bundle per tick with Root, bones, blends, Apply) and the `/VMC/Ext/T` time
  value semantic (seconds since start).
