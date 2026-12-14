"""Headless Blender checks of the Mocap Live add-on and of the BVH writer output.

Run by ``tests/test_blender_integration.py``::

    blender --background --factory-startup --python addon_check.py -- fixture.json result.json

Runs inside Blender's Python (``bpy`` available, the host package is NOT importable on purpose).
Every check is recorded as ``{name: {"ok": bool, "detail": str}}`` in the result file; a check that
raises is recorded as failed with the traceback.
"""

import json
import math
import socket
import sys
import time
import traceback
from pathlib import Path

import addon_utils
import bpy
import numpy as np

ARGV = sys.argv[sys.argv.index("--") + 1 :]
FIXTURE = json.loads(Path(ARGV[0]).read_text(encoding="utf-8"))
RESULT_PATH = ARGV[1]

POS_TOL_M = FIXTURE["pos_tol_m"]
DIR_TOL_DEG = FIXTURE["dir_tol_deg"]
ADDON = "mocap_live"
RESULTS: dict[str, dict] = {}


def check(fn):
    """Run ``fn`` and record its outcome; ``fn`` returns a detail string or raises."""
    try:
        detail = fn()
        RESULTS[fn.__name__] = {"ok": True, "detail": str(detail or "")}
    except Exception:
        RESULTS[fn.__name__] = {"ok": False, "detail": traceback.format_exc()}
    return fn


def all_fcurves(action):
    """F-curves of an action in Blender 4.x (``fcurves``) and 5.x (layered actions)."""
    if hasattr(action, "fcurves"):
        return list(action.fcurves)
    out = []
    for layer in action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                out.extend(bag.fcurves)
    return out


def world_head_tail(obj, name):
    pb = obj.pose.bones[name]
    mw = obj.matrix_world
    return np.array(mw @ pb.head), np.array(mw @ pb.tail)


def angle_deg(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    c = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def settings():
    return bpy.context.scene.mocap_live


def mpos():
    import mocap_live.mpos as m

    return m


def frames():
    m = mpos()
    return [(m.decode(bytes.fromhex(f["hex"])), f) for f in FIXTURE["frames"]]


def compare_pose(obj, fixture_frame, tail_of, label):
    """Max head / tail position error (m) of every bone against the host's ``Skeleton.fk``."""
    pts = fixture_frame["points"]
    worst = 0.0
    for name, tail_name in tail_of.items():
        head, tail = world_head_tail(obj, name)
        worst = max(
            worst,
            float(np.linalg.norm(head - pts[name])),
            float(np.linalg.norm(tail - pts[tail_name])),
        )
    return worst


# ------------------------------------------------------------------------- add-on enable
@check
def addon_enable():
    addon_utils.enable(ADDON, default_set=False, persistent=False)
    assert hasattr(bpy.types.Scene, "mocap_live"), "Scene.mocap_live not registered"
    assert hasattr(bpy.types, "MOCAP_LIVE_OT_create_armature")
    mod = sys.modules[ADDON]
    return f"enabled {ADDON} from {mod.__file__}; bl_info version {mod.bl_info['version']}"


@check
def addon_has_no_host_import():
    leaked = sorted(n for n in sys.modules if n == "mocap" or n.startswith("mocap."))
    assert not leaked, f"host package modules imported: {leaked}"
    return "no 'mocap' package in sys.modules"


# ------------------------------------------------------------------------------- create + live FK
SKEL = json.loads(Path(FIXTURE["skeleton_json"]).read_text(encoding="utf-8"))
TAIL_OF = {b["name"]: b["tail"] for b in SKEL["bones"]}


@check
def create_armature_matches_fk():
    st = settings()
    st.skeleton_json = FIXTURE["skeleton_json"]  # the host's fresh export, not the built-in one
    res = bpy.ops.mocap_live.create_armature()
    assert res == {"FINISHED"}, res
    obj = st.armature
    assert obj is not None and obj.type == "ARMATURE"
    n = len(obj.data.bones)
    assert n == len(SKEL["bones"]) == 21, n
    # N-pose rest = fk of the identity frame
    err = compare_pose(obj, FIXTURE["rest"], TAIL_OF, "rest")
    assert err < POS_TOL_M, f"rest error {err * 1000:.3f} mm"
    assert len(st.mapping) == 21 and all(m.target == m.source for m in st.mapping)
    return f"{n} bones, N-pose rest matches fk within {err * 1000:.4f} mm"


@check
def create_armature_cleans_up_on_failure():
    from mocap_live import armature as arm_mod
    from mocap_live.retarget import RetargetError, SourceSkeleton
    from mocap_live.skeleton_data import read_skeleton_text

    text = read_skeleton_text(FIXTURE["skeleton_json"])
    source = SourceSkeleton.from_dict(json.loads(text))  # fresh copy: load_skeleton is cached
    source.tail_offsets[3] = 0.0  # zero-length bone makes create_armature raise
    before = (len(bpy.data.objects), len(bpy.data.armatures))
    try:
        arm_mod.create_armature(bpy.context, source, text, "cleanup_probe")
    except RetargetError:
        pass
    else:
        raise AssertionError("zero-length bone was accepted")
    after = (len(bpy.data.objects), len(bpy.data.armatures))
    assert after == before, f"objects/armatures before {before}, after {after}"
    assert "cleanup_probe" not in bpy.data.objects and "cleanup_probe" not in bpy.data.armatures
    assert bpy.context.object is None or bpy.context.object.mode == "OBJECT", "stuck in edit mode"
    return "zero-length bone raised RetargetError; no object or armature left behind"


@check
def apply_frames_match_fk():
    import mocap_live.live as live

    st = settings()
    live.prepare(st)
    obj = st.armature
    prev = None
    worst = 0.0
    for frame, fx in frames():
        prev = live.apply_frame(
            frame,
            obj,
            live.STATE.plan,
            root_location=True,
            prev_quat=prev,
        )
        bpy.context.view_layer.update()
        worst = max(worst, compare_pose(obj, fx, TAIL_OF, fx["label"]))
    assert worst < POS_TOL_M, f"worst head/tail error {worst * 1000:.3f} mm"
    return f"{len(FIXTURE['frames'])} frames, worst bone head/tail error {worst * 1000:.4f} mm"


@check
def root_location_flag():
    import mocap_live.live as live

    st = settings()
    frame, fx = frames()[-1]
    live.apply_frame(frame, st.armature, live.STATE.plan, root_location=False)
    bpy.context.view_layer.update()
    head, _ = world_head_tail(st.armature, "pelvis")
    rest_root = np.array(FIXTURE["rest"]["points"]["pelvis"])
    assert np.linalg.norm(head - rest_root) < POS_TOL_M, "root moved although root_location=False"
    live.apply_frame(frame, st.armature, live.STATE.plan, root_location=True)
    bpy.context.view_layer.update()
    head, _ = world_head_tail(st.armature, "pelvis")
    assert np.linalg.norm(head - fx["points"]["pelvis"]) < POS_TOL_M
    return "root follows only when enabled"


@check
def udp_listener_timer_and_tick():
    import mocap_live.live as live

    st = settings()
    sock_probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock_probe.bind(("127.0.0.1", 0))
    port = sock_probe.getsockname()[1]
    sock_probe.close()
    st.port = port
    res = bpy.ops.mocap_live.start()
    assert res == {"FINISHED"}, res
    assert bpy.app.timers.is_registered(live.tick), "timer not registered after Start"
    assert st.status == live.STATUS_WAITING
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    for f in FIXTURE["frames"]:
        tx.sendto(bytes.fromhex(f["hex"]), ("127.0.0.1", port))
    tx.sendto(b"garbage", ("127.0.0.1", port))
    tx.close()
    deadline = time.monotonic() + 2.0
    while st.packets < len(FIXTURE["frames"]) and time.monotonic() < deadline:
        time.sleep(0.01)
        live.tick()  # timers do not fire in --background; call the callback directly
    assert st.packets == len(FIXTURE["frames"]), st.packets
    assert st.bad == 1, st.bad
    assert st.status == live.STATUS_LIVE
    last = FIXTURE["frames"][-1]
    bpy.context.view_layer.update()
    err = compare_pose(st.armature, last, TAIL_OF, "udp")
    assert err < POS_TOL_M, f"after UDP tick error {err * 1000:.3f} mm"
    bpy.ops.mocap_live.stop()
    assert not bpy.app.timers.is_registered(live.tick)
    assert not live.STATE.running and st.status == live.STATUS_STOPPED
    return (
        f"{st.packets} packets, {st.bad} bad, newest frame error {err * 1000:.4f} mm, timer cleaned"
    )


@check
def record_keyframes_from_packet_time():
    import mocap_live.live as live
    from mocap_live.retarget import frame_number

    st = settings()
    scene = bpy.context.scene
    scene.render.fps = 30
    scene.render.fps_base = 1.0
    scene.frame_set(10)
    obj = st.armature
    if obj.animation_data is not None:
        obj.animation_data_clear()
    live.prepare(st)
    st.record = True
    pkts = [f for f, _ in frames()]
    live.process(pkts, st)
    assert scene.frame_current == 10, "Record must not move the timeline"
    t0 = pkts[0].t_us
    expected = sorted({frame_number(p.t_us, t0, 10, 30, 1.0) for p in pkts})
    action = obj.animation_data.action
    curves = all_fcurves(action)
    assert curves, "no f-curves"
    rot = [c for c in curves if c.data_path == 'pose.bones["pelvis"].rotation_quaternion']
    loc = [c for c in curves if c.data_path == 'pose.bones["pelvis"].location']
    assert len(rot) == 4 and len(loc) == 3, (len(rot), len(loc))
    keyed = sorted({round(k.co[0]) for k in rot[0].keyframe_points})
    assert keyed == expected, (keyed, expected)
    st.record = False
    obj.animation_data_clear()
    reset = live.STATE.rec_t0_us
    return (
        f"{len(keyed)} keyframes at frames {keyed[0]}..{keyed[-1]} from packet time "
        f"(t0 state {reset})"
    )


@check
def blendshapes_to_shape_keys():
    import mocap_live.live as live

    st = settings()
    mesh_data = bpy.data.meshes.new("Face")
    mesh_data.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
    mesh = bpy.data.objects.new("Face", mesh_data)
    bpy.context.scene.collection.objects.link(mesh)
    mesh.shape_key_add(name="Basis")
    for name in ("jawOpen", "eye_blink_left", "MouthSmileRight", "unrelated"):
        mesh.shape_key_add(name=name, from_mix=False)
    untouched = mesh.data.shape_keys.key_blocks["unrelated"].value
    st.mesh = mesh
    st.blendshapes = True
    live.prepare(st)
    assert len(live.STATE.shape_map) == 3, live.STATE.shape_map
    m = mpos()
    values = FIXTURE["blend"]["values"]
    frame = m.decode(bytes.fromhex(FIXTURE["blend"]["hex"]))
    assert frame.blendshapes is not None
    live.process([frame], st)
    keys = mesh.data.shape_keys.key_blocks
    worst = 0.0
    for idx, key in (
        (m.ARKIT_BLENDSHAPES.index("jawOpen"), "jawOpen"),
        (m.ARKIT_BLENDSHAPES.index("eyeBlinkLeft"), "eye_blink_left"),
        (m.ARKIT_BLENDSHAPES.index("mouthSmileRight"), "MouthSmileRight"),
    ):
        worst = max(worst, abs(keys[key].value - np.float32(values[idx])))
    assert worst < 1e-6, worst
    assert keys["unrelated"].value == untouched, "unmatched shape key was modified"
    st.mesh = None
    st.blendshapes = False
    return f"3 ARKit names matched loosely, worst value error {worst:.2e}"


# --------------------------------------------------------------------------------- Rigify-like rig
def build_toy_rigify(src):
    """A T-pose, Rigify-named rig with rolls; proportions of the mocap skeleton."""
    from mathutils import Vector
    from mocap_live.presets import PRESET_RIGIFY, preset_mapping

    want = preset_mapping(PRESET_RIGIFY, src)
    heads = {}
    tails = {}
    root_h = np.array(src.rest_heads()[0])
    sign = {"L": 1.0, "R": -1.0}
    n = src.n_bones
    off = [np.array(o, float) for o in src.offsets]
    tail_off = [np.array(o, float) for o in src.tail_offsets]
    for i, name in enumerate(src.names):
        side = sign.get(name[:1]) if name[1:2] == "_" else None
        if side is not None and any(k in name for k in ("upperarm", "forearm", "hand")):
            length = float(np.linalg.norm(tail_off[i]))
            tail_off[i] = np.array([side * length, 0.0, 0.0])
            if "forearm" in name or name.endswith("_hand"):
                off[i] = np.array([side * float(np.linalg.norm(off[i])), 0.0, 0.0])
    pos = [None] * n
    for i in range(n):
        p = src.parents[i]
        pos[i] = root_h.copy() if p < 0 else pos[p] + off[i]
        heads[i] = pos[i]
        tails[i] = pos[i] + tail_off[i]
    arm = bpy.data.armatures.new("ToyRigify")
    obj = bpy.data.objects.new("ToyRigify", arm)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    ebs = []
    for i, name in enumerate(src.names):
        eb = arm.edit_bones.new(want[name])
        eb.head = Vector(heads[i])
        eb.tail = Vector(tails[i])
        eb.roll = math.radians(25.0 * (i % 3))
        if src.parents[i] >= 0:
            eb.parent = ebs[src.parents[i]]
        ebs.append(eb)
    bpy.ops.object.mode_set(mode="OBJECT")
    for pb in obj.pose.bones:
        pb.rotation_mode = "QUATERNION"
    return obj, want


@check
def rigify_preset_retargets_t_pose_rig():
    import mocap_live.live as live
    from mocap_live.presets import PRESET_RIGIFY
    from mocap_live.retarget import SourceSkeleton
    from mocap_live.settings import fill_mapping

    src = SourceSkeleton.from_dict(SKEL)
    obj, want = build_toy_rigify(src)
    st = settings()
    st.armature = obj  # update callback auto-detects the preset
    assert st.preset == PRESET_RIGIFY, st.preset
    fill_mapping(st)
    mapped = [m for m in st.mapping if m.target]
    assert len(mapped) == 21, len(mapped)
    live.prepare(st)
    worst_dir = 0.0
    worst_pos = 0.0
    prev = None
    for frame, fx in frames():
        prev = live.apply_frame(frame, obj, live.STATE.plan, prev_quat=prev)
        bpy.context.view_layer.update()
        for s_name, t_name in want.items():
            head, tail = world_head_tail(obj, t_name)
            ref_head = np.array(fx["points"][s_name])
            ref_tail = np.array(fx["points"][TAIL_OF[s_name]])
            worst_dir = max(worst_dir, angle_deg(tail - head, ref_tail - ref_head))
            worst_pos = max(worst_pos, float(np.linalg.norm(head - ref_head)))
    assert worst_dir < DIR_TOL_DEG, f"direction error {worst_dir:.4f} deg"
    assert worst_pos < POS_TOL_M, f"head error {worst_pos * 1000:.3f} mm"
    return (
        f"T-pose rolled Rigify-named rig: worst bone direction error {worst_dir:.5f} deg, "
        f"worst head error {worst_pos * 1000:.4f} mm over {len(FIXTURE['frames'])} frames"
    )


# ------------------------------------------------------------------------- stale status on load
@check
def status_reset_on_file_load():
    import tempfile

    import mocap_live.live as live

    st = settings()
    st.status = live.STATUS_LIVE
    st.fps = 100.0
    path = str(Path(tempfile.mkdtemp()) / "saved_live.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path)
    bpy.ops.wm.open_mainfile(filepath=path)
    st = settings()
    assert st.status == live.STATUS_STOPPED, st.status
    assert st.fps == 0.0, st.fps
    return "reopened .blend shows Stopped / 0 packets/s"


# ----------------------------------------------------------------------------- unregister cleanly
@check
def unregister_is_clean():
    import mocap_live.live as live

    mod = sys.modules[ADDON]
    st = settings()
    st.armature = bpy.data.objects.get("MocapArmature")
    live.start(st)
    assert live.STATE.running
    addon_utils.disable(ADDON, default_set=False)
    assert not hasattr(bpy.types.Scene, "mocap_live"), "Scene.mocap_live left behind"
    assert not bpy.app.timers.is_registered(live.tick), "timer left behind"
    assert not live.STATE.running, "socket left open"
    assert mod._on_load not in bpy.app.handlers.load_post, "load_post handler left behind"
    assert not hasattr(bpy.types, "MOCAP_LIVE_OT_create_armature"), "operator left behind"
    for cls_name in ("MOCAP_PT_live", "MOCAP_PT_mapping"):
        assert not hasattr(bpy.types, cls_name), f"{cls_name} still registered"
    # and it can be enabled again
    addon_utils.enable(ADDON, default_set=False, persistent=False)
    assert hasattr(bpy.types.Scene, "mocap_live")
    addon_utils.disable(ADDON, default_set=False)
    assert not hasattr(bpy.types.Scene, "mocap_live")
    return "disable removes property, operators, panels, timer, socket and handler; re-enable works"


# ------------------------------------------------------------------------------------- BVH import
@check
def bvh_import_orientation_and_counts():
    reset_scene()
    bv = FIXTURE["bvh"]
    bpy.ops.import_anim.bvh(
        filepath=bv["path"],
        global_scale=1.0,
        axis_forward=bv["axis_forward"],
        axis_up=bv["axis_up"],
        rotate_mode="NATIVE",
        use_fps_scale=False,
        update_scene_fps=False,
        update_scene_duration=True,
    )
    obj = bpy.context.active_object
    assert obj is not None and obj.type == "ARMATURE"
    names = [b.name for b in obj.data.bones]
    n_joint_bones = len(names)
    action = obj.animation_data.action
    rot_curves = [c for c in all_fcurves(action) if c.data_path.endswith("rotation_euler")]
    n_frames = len(rot_curves[0].keyframe_points)
    assert n_frames == bv["n_frames"], (n_frames, bv["n_frames"])
    assert n_joint_bones in (bv["n_joints"], bv["n_joints"] + bv["n_end_sites"]), (
        n_joint_bones,
        bv["n_joints"],
    )
    # sample frames: world positions vs Skeleton.fk of the same pose
    scene = bpy.context.scene
    start = round(rot_curves[0].keyframe_points[0].co[0])
    worst = 0.0
    facing_ok = upright_ok = left_ok = True
    for sample in bv["samples"]:
        scene.frame_set(start + sample["index"])
        bpy.context.view_layer.update()
        for joint, ref in sample["joints"].items():
            pb = obj.pose.bones.get(joint)
            if pb is None:
                continue
            head = np.array(obj.matrix_world @ pb.head)
            worst = max(worst, float(np.linalg.norm(head - ref)))
        mw = obj.matrix_world
        head_z = (mw @ obj.pose.bones[bv["head"]].head).z
        pelvis_z = (mw @ obj.pose.bones[bv["pelvis"]].head).z
        upright_ok &= head_z - pelvis_z > 0.4
        lx = (mw @ obj.pose.bones[bv["left_thigh"]].head).x
        rx = (mw @ obj.pose.bones[bv["right_thigh"]].head).x
        left_ok &= lx > rx
        foot = mw @ obj.pose.bones[bv["left_foot"]].head
        toe = mw @ obj.pose.bones[bv["left_toe"]].head
        facing_ok &= (toe.y - foot.y) < 0
    detail = (
        f"{n_joint_bones} bones in Blender (file: {bv['n_joints']} joints + "
        f"{bv['n_end_sites']} end sites), {n_frames} frames, worst joint position error "
        f"{worst * 1000:.4f} mm, upright(+Z)={upright_ok}, left=+X: {left_ok}, "
        f"faces -Y: {facing_ok}"
    )
    assert upright_ok and left_ok and facing_ok, detail
    assert worst < POS_TOL_M, detail
    return detail


def finish():
    with open(RESULT_PATH, "w", encoding="utf-8") as fh:
        json.dump({"blender": bpy.app.version_string, "checks": RESULTS}, fh, indent=1)


finish()
