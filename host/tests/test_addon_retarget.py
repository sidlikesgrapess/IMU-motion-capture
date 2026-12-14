"""Blender add-on, bpy-free parts: MPOS decoder, skeleton JSON, retargeting, presets, listener."""

from __future__ import annotations

import dataclasses
import json
import math
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from outputs_helpers import (
    arm_raised_forward_seg_quat,
    default_skeleton,
    make_pose,
    truth_frames,
)

ADDON_PARENT = Path(__file__).resolve().parents[1] / "blender_addon"
if str(ADDON_PARENT) not in sys.path:
    sys.path.insert(0, str(ADDON_PARENT))

from mocap_live import mpos as a_mpos  # noqa: E402
from mocap_live import presets as a_presets  # noqa: E402
from mocap_live import retarget as rt  # noqa: E402
from mocap_live.listener import MposListener, RateMeter  # noqa: E402
from mocap_live.skeleton_data import DEFAULT_SKELETON_PATH, load_skeleton  # noqa: E402

from mocap import math3d  # noqa: E402
from mocap import protocol as P  # noqa: E402
from mocap import skeleton as S  # noqa: E402
from mocap.outputs.posestream import PoseStreamSender  # noqa: E402
from mocap.outputs.skeleton_json import skeleton_description  # noqa: E402

POS_TOL_M = 1e-6
DIR_TOL = 1e-9


# --------------------------------------------------------------------------------------- helpers
def source() -> rt.SourceSkeleton:
    return rt.SourceSkeleton.from_dict(skeleton_description(default_skeleton()))


def rest_matrix(head: np.ndarray, direction: np.ndarray, roll_deg: float = 0.0) -> np.ndarray:
    """Bone rest matrix: +Y along ``direction``, twisted by ``roll_deg`` about it."""
    d = direction / np.linalg.norm(direction)
    swing = rt.swing_matrix(np.array([0.0, 1.0, 0.0]), d)
    a = math.radians(roll_deg)
    k = np.array([[0, -d[2], d[1]], [d[2], 0, -d[0]], [-d[1], d[0], 0.0]])
    roll = np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * (k @ k)
    m = np.eye(4)
    m[:3, :3] = roll @ swing
    m[:3, 3] = head
    return m


def make_rig(
    src: rt.SourceSkeleton,
    names: list[str] | None = None,
    arm_out_deg: float = 0.0,
    roll_deg: float = 0.0,
    shuffle: bool = False,
    scale: float = 1.0,
    obj_matrix: np.ndarray | None = None,
) -> rt.TargetRig:
    """A target rig built from the source's N-pose, optionally with arms rotated out (T-pose)."""
    n = src.n_bones
    offsets = src.offsets.copy()
    tails = src.tail_offsets.copy()
    arm = {"L": S.BONE["L_upperarm"], "R": S.BONE["R_upperarm"]}
    for side, up in arm.items():
        sign = -1.0 if side == "L" else 1.0
        th = math.radians(arm_out_deg) * sign
        r = np.array([[math.cos(th), 0, math.sin(th)], [0, 1, 0], [-math.sin(th), 0, math.cos(th)]])
        sub = [up] + [b for b in range(n) if _descends(src, b, up) and b != up]
        for b in sub:
            tails[b] = r @ tails[b]
            if b != up:
                offsets[b] = r @ offsets[b]
    heads = np.zeros((n, 3))
    heads[0] = (0.0, 0.0, src.root_height_m)
    for b in range(1, n):
        heads[b] = heads[src.parents[b]] + offsets[b]
    heads *= scale
    tails *= scale
    rest = np.array([rest_matrix(heads[b], tails[b], roll_deg * (1 + b % 3)) for b in range(n)])
    lengths = np.linalg.norm(tails, axis=1)
    out_names = names if names is not None else list(src.names)
    perm = list(range(n))
    if shuffle:
        perm = perm[::-1]
    inv = {old: new for new, old in enumerate(perm)}
    return rt.TargetRig(
        names=tuple(out_names[o] for o in perm),
        parents=tuple(-1 if src.parents[o] < 0 else inv[src.parents[o]] for o in perm),
        rest=rest[perm],
        lengths=lengths[perm],
        object_matrix=np.eye(4) if obj_matrix is None else obj_matrix,
    )


def _descends(src: rt.SourceSkeleton, b: int, anc: int) -> bool:
    while b >= 0:
        if b == anc:
            return True
        b = src.parents[b]
    return False


# ------------------------------------------------------------------------------------------ mpos
def test_vendored_mpos_matches_host_protocol() -> None:
    f = truth_frames("walk", 3)[2]
    host = dataclasses.replace(
        P.mpos_from_pose(77, f), blendshapes=np.linspace(0, 1, 52).astype(np.float32)
    )
    raw = P.pack_mpos(host)
    mine = a_mpos.decode(raw)
    assert (mine.seq, mine.t_us) == (host.seq, host.t_us)
    np.testing.assert_array_equal(mine.root_pos, host.root_pos.astype(np.float64))
    np.testing.assert_array_equal(mine.seg_quat, host.seg_quat.astype(np.float64))
    np.testing.assert_array_equal(mine.blendshapes, host.blendshapes.astype(np.float64))
    assert a_mpos.encode(mine) == raw
    assert a_mpos.SIZE == P.MPOS_SIZE
    assert a_mpos.ARKIT_BLENDSHAPES == P.ARKIT_BLENDSHAPES
    no_bs = a_mpos.decode(P.pack_mpos(P.mpos_from_pose(1, f)))
    assert no_bs.blendshapes is None


def test_vendored_mpos_rejects_bad_packets() -> None:
    good = P.pack_mpos(P.mpos_from_pose(1, make_pose()))
    for bad in (good[:-1], b"XXXX" + good[4:], good[:4] + bytes([2]) + good[5:], b""):
        with pytest.raises(a_mpos.MposError):
            a_mpos.decode(bad)


def test_listener_receives_from_host_sender_and_counts() -> None:
    frames = truth_frames("walk", 6)
    ls = MposListener("127.0.0.1", 0)
    try:
        assert ls.drain() == []
        with PoseStreamSender("127.0.0.1", ls.port) as tx:
            for f in frames:
                tx.send(f)
        time.sleep(0.1)
        got = ls.drain()
        assert [g.seq for g in got] == list(range(6))
        assert ls.received == 6 and ls.lost == 0 and ls.bad == 0
        assert ls.age_s() is not None
    finally:
        ls.close()


def test_listener_restart_from_low_seq_is_not_dropped() -> None:
    raw = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    ls = MposListener("127.0.0.1", 0)
    try:
        for seq, t in ((10, 1_000_000), (11, 1_010_000), (0, 1_020_000), (1, 1_030_000)):
            pkt = P.pack_mpos(P.mpos_from_pose(seq, make_pose(t_us=t)))
            raw.sendto(pkt, ("127.0.0.1", ls.port))
        time.sleep(0.1)
        assert [g.seq for g in ls.drain()] == [10, 11, 0, 1]
        assert ls.reordered == 0
    finally:
        raw.close()
        ls.close()


def test_listener_restart_with_t_us_going_backwards_is_not_dropped() -> None:
    raw = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    ls = MposListener("127.0.0.1", 0)
    try:
        steps = ((10, 60_000_000), (11, 60_010_000), (0, 1_000_000), (1, 1_010_000), (0, 1_000_000))
        for seq, t in steps:  # the last one is a late duplicate of the restarted stream
            pkt = P.pack_mpos(P.mpos_from_pose(seq, make_pose(t_us=t)))
            raw.sendto(pkt, ("127.0.0.1", ls.port))
        time.sleep(0.1)
        assert [g.seq for g in ls.drain()] == [10, 11, 0, 1]
        assert ls.reordered == 1
    finally:
        raw.close()
        ls.close()


def test_rate_meter() -> None:
    m = RateMeter()
    t = 100.0
    m.update(0, t)
    for _ in range(50):
        t += 0.01
        m.update(1, t)
    assert m.hz == pytest.approx(100.0, rel=0.05)


# ------------------------------------------------------------------------------- skeleton JSON
def test_export_skeleton_creates_missing_out_directory(tmp_path: Path) -> None:
    out = tmp_path / "missing" / "nested" / "skeleton.json"
    tool = Path(__file__).resolve().parents[1] / "tools" / "export_skeleton.py"
    subprocess.run([sys.executable, str(tool), "--out", str(out)], check=True, capture_output=True)
    assert json.loads(out.read_text(encoding="utf-8"))["bones"]


def test_default_json_matches_host_skeleton() -> None:
    on_disk = json.loads(DEFAULT_SKELETON_PATH.read_text(encoding="utf-8"))
    assert on_disk == json.loads(json.dumps(skeleton_description(default_skeleton())))
    sk, _text = load_skeleton()
    assert sk.n_bones == 21 and sk.names[0] == "pelvis"


def test_source_fk_matches_host_fk() -> None:
    src = source()
    sk = default_skeleton()
    for f in truth_frames("dance", 20, 150):
        ref = sk.fk(f.root_pos, f.seg_quat, f.valid)
        heads, tails = src.joint_positions(f.root_pos, f.seg_quat)
        np.testing.assert_allclose(heads, ref[: S.N_BONES], atol=POS_TOL_M)
        for b, name in enumerate(S.BONES):
            tail_name = json.loads(json.dumps(skeleton_description(sk)))["bones"][b]["tail"]
            idx = S.POINTS.index(tail_name)
            np.testing.assert_allclose(tails[b], ref[idx], atol=POS_TOL_M, err_msg=name)


def test_bad_skeleton_json_raises() -> None:
    d = skeleton_description(default_skeleton())
    with pytest.raises(rt.RetargetError):
        rt.SourceSkeleton.from_dict({**d, "version": 99})
    bad = json.loads(json.dumps(d))
    bad["bones"][3]["parent"] = 5
    with pytest.raises(rt.RetargetError):
        rt.SourceSkeleton.from_dict(bad)


# ------------------------------------------------------------------------------------- retarget
def test_quaternion_helpers_match_host_math3d() -> None:
    rng = np.random.default_rng(3)
    q = rt.q_normalize(rng.normal(size=(20, 4)))
    r = rt.q_normalize(rng.normal(size=(20, 4)))
    np.testing.assert_allclose(rt.q_mul(q, r), math3d.quat_multiply(q, r), atol=1e-12)
    np.testing.assert_allclose(rt.q_to_mat(q), math3d.quat_to_matrix(q), atol=1e-12)
    for qi in q:
        back = rt.mat_to_q(rt.q_to_mat(qi))
        assert abs(abs(float(back @ qi)) - 1.0) < 1e-12
    mine = rt.q_slerp(q, r, 0.3)
    ref = math3d.quat_slerp(q, r, 0.3)
    np.testing.assert_allclose(np.abs(np.sum(mine * ref, axis=-1)), 1.0, atol=1e-9)


def test_swing_matrix() -> None:
    rng = np.random.default_rng(5)
    for _ in range(20):
        u, v = rng.normal(size=3), rng.normal(size=3)
        r = rt.swing_matrix(u, v)
        np.testing.assert_allclose(r @ (u / np.linalg.norm(u)), v / np.linalg.norm(v), atol=1e-12)
        np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-12)
    flip = rt.swing_matrix(np.array([0.0, 1.0, 0.0]), np.array([0.0, -1.0, 0.0]))
    np.testing.assert_allclose(flip @ [0, 1, 0], [0, -1, 0], atol=1e-12)
    np.testing.assert_allclose(rt.swing_matrix([1, 0, 0], [1, 0, 0]), np.eye(3))


@pytest.mark.parametrize("shuffle", [False, True])
def test_own_armature_reproduces_fk(shuffle: bool) -> None:
    """Armature built from the N-pose: posed bone heads / tails equal ``Skeleton.fk`` (1 um)."""
    src = source()
    sk = default_skeleton()
    rig = make_rig(src, shuffle=shuffle)
    plan = rt.RetargetPlan.build(src, rig, dict(zip(rig.names, rig.names, strict=True)))
    assert plan.unmapped_source == [] and plan.unmapped_target == []
    assert plan.root_scale == pytest.approx(1.0)
    desc = skeleton_description(sk)
    worst = 0.0
    for f in truth_frames("dance", 40, 100):
        res = plan.solve(f.seg_quat, f.root_pos)
        heads, tails = plan.bone_head_tail_world(res)
        ref = sk.fk(f.root_pos, f.seg_quat, f.valid)
        for b, name in enumerate(rig.names):
            sb = S.BONE[name]
            tail_pt = S.POINTS.index(desc["bones"][sb]["tail"])
            worst = max(
                worst,
                float(np.linalg.norm(heads[b] - ref[sb])),
                float(np.linalg.norm(tails[b] - ref[tail_pt])),
            )
    assert worst < POS_TOL_M


def test_n_pose_gives_identity_basis_for_own_armature() -> None:
    src = source()
    rig = make_rig(src)
    plan = rt.RetargetPlan.build(src, rig, dict(zip(rig.names, rig.names, strict=True)))
    pose = make_pose()
    res = plan.solve(pose.seg_quat, pose.root_pos)
    np.testing.assert_allclose(np.abs(res.basis_quat[:, 0]), 1.0, atol=1e-9)
    np.testing.assert_allclose(res.root_location, 0.0, atol=1e-9)


@pytest.mark.parametrize("roll", [0.0, 37.0])
@pytest.mark.parametrize("arm_out", [0.0, 45.0, 90.0])
def test_other_rest_poses_follow_source_directions(arm_out: float, roll: float) -> None:
    """A- / T-pose targets with rolled bones: posed bone directions equal ``Q_s . d_s``."""
    src = source()
    rig = make_rig(src, arm_out_deg=arm_out, roll_deg=roll, shuffle=True)
    plan = rt.RetargetPlan.build(src, rig, dict(zip(rig.names, rig.names, strict=True)))
    d_src = src.rest_directions()
    for pose in (
        make_pose(),
        make_pose(arm_raised_forward_seg_quat("L", 90.0)),
        *truth_frames("dance", 5, 120),
    ):
        res = plan.solve(pose.seg_quat, pose.root_pos)
        heads, tails = plan.bone_head_tail_world(res)
        qb = rt.q_to_mat(src.bone_quats(pose.seg_quat))
        for b, name in enumerate(rig.names):
            s = src.index(name)
            direction = (tails[b] - heads[b]) / np.linalg.norm(tails[b] - heads[b])
            np.testing.assert_allclose(direction, qb[s] @ d_src[s], atol=1e-9, err_msg=name)


def test_roll_is_preserved_by_swing_alignment() -> None:
    """Twist about the bone axis comes from the target's own roll, not from the source."""
    src = source()
    rig0 = make_rig(src, roll_deg=0.0)
    rig1 = make_rig(src, roll_deg=50.0)
    p0 = rt.RetargetPlan.build(src, rig0, dict(zip(rig0.names, rig0.names, strict=True)))
    p1 = rt.RetargetPlan.build(src, rig1, dict(zip(rig1.names, rig1.names, strict=True)))
    pose = make_pose()
    h0, t0 = p0.bone_head_tail_world(p0.solve(pose.seg_quat, pose.root_pos))
    h1, t1 = p1.bone_head_tail_world(p1.solve(pose.seg_quat, pose.root_pos))
    np.testing.assert_allclose(h0, h1, atol=1e-9)
    np.testing.assert_allclose(t0, t1, atol=1e-9)
    # ... while the basis quaternions are not identity-free: they differ by the roll
    assert not np.allclose(p0.t_prime, p1.t_prime)


def test_partial_mapping_unmapped_bones_follow_parent() -> None:
    src = source()
    rig = make_rig(src)
    keep = {"pelvis", "chest", "L_upperarm"}
    plan = rt.RetargetPlan.build(src, rig, {n: n for n in keep})
    assert set(plan.unmapped_source) == set(src.names) - keep
    pose = make_pose(arm_raised_forward_seg_quat("L", 60.0))
    res = plan.solve(pose.seg_quat, pose.root_pos)
    unmapped = [b for b, s in enumerate(plan.src_of) if s < 0]
    np.testing.assert_allclose(res.basis_quat[unmapped], [[1.0, 0, 0, 0]] * len(unmapped))
    # unmapped child keeps its rest offset relative to the (moved) parent: rigid
    heads, _ = plan.bone_head_tail_world(res)
    i_fore, i_up = rig.names.index("L_forearm"), rig.names.index("L_upperarm")
    qb = rt.q_to_mat(src.bone_quats(pose.seg_quat))
    expect = heads[i_up] + qb[src.index("L_upperarm")] @ src.offsets[src.index("L_forearm")]
    np.testing.assert_allclose(heads[i_fore], expect, atol=1e-9)


def test_root_location_scaling_modes() -> None:
    src = source()
    big = make_rig(src, scale=2.0)
    mapping = dict(zip(big.names, big.names, strict=True))
    pose_a = make_pose(root=(0.0, 0.0, src.root_height_m))
    pose_b = make_pose(root=(0.5, -1.0, src.root_height_m + 0.1))
    for mode, factor in (("AUTO", 2.0), ("NONE", 1.0), ("CUSTOM", 3.5)):
        plan = rt.RetargetPlan.build(src, big, mapping, mode, 3.5)
        assert plan.root_scale == pytest.approx(factor)
        ha, _ = plan.bone_head_tail_world(plan.solve(pose_a.seg_quat, pose_a.root_pos))
        hb, _ = plan.bone_head_tail_world(plan.solve(pose_b.seg_quat, pose_b.root_pos))
        root = big.names.index("pelvis")
        np.testing.assert_allclose(ha[root], plan.rest_head[root], atol=1e-9)
        np.testing.assert_allclose(
            hb[root] - ha[root], factor * (pose_b.root_pos - pose_a.root_pos), atol=1e-9
        )


def test_object_transform_scale_and_rotation_cancel() -> None:
    """A rotated + scaled + moved armature object still reproduces the world pose."""
    src = source()
    sk = default_skeleton()
    obj = np.eye(4)
    obj[:3, :3] = 1.0 * rt.q_to_mat(rt.q_normalize(np.array([0.9, 0.0, 0.0, 0.4])))
    obj[:3, 3] = (3.0, -2.0, 0.5)
    rig = make_rig(src, obj_matrix=obj)
    plan = rt.RetargetPlan.build(src, rig, dict(zip(rig.names, rig.names, strict=True)), "NONE")
    # rest pose of the rotated object is *not* the N-pose in world; check the basis is still
    # well defined and the root offset logic reproduces the requested displacement
    pose = make_pose(root=(0.3, 0.2, src.root_height_m))
    res = plan.solve(pose.seg_quat, pose.root_pos)
    heads, _ = plan.bone_head_tail_world(res)
    root = rig.names.index("pelvis")
    expect = plan.rest_head[root] + (np.array([0.3, 0.2, 0.0]))
    np.testing.assert_allclose(heads[root], expect, atol=1e-9)
    assert sk is not None
    scaled = obj.copy()
    scaled[:3, :3] *= 2.0
    rig2 = make_rig(src, obj_matrix=scaled)
    plan2 = rt.RetargetPlan.build(src, rig2, dict(zip(rig2.names, rig2.names, strict=True)), "NONE")
    h2, _ = plan2.bone_head_tail_world(plan2.solve(pose.seg_quat, pose.root_pos))
    np.testing.assert_allclose(h2[root], plan2.rest_head[root] + [0.3, 0.2, 0.0], atol=1e-9)


def test_plan_errors() -> None:
    src = source()
    rig = make_rig(src)
    with pytest.raises(rt.RetargetError):
        rt.RetargetPlan.build(src, rig, {})
    with pytest.raises(rt.RetargetError):
        rt.RetargetPlan.build(src, rig, {"nope": "pelvis"})
    with pytest.raises(rt.RetargetError):
        rt.RetargetPlan.build(src, rig, {"pelvis": "nope"})
    with pytest.raises(rt.RetargetError):
        rt.RetargetPlan.build(src, rig, {"pelvis": "pelvis", "spine": "pelvis"})
    with pytest.raises(rt.RetargetError):
        rt.RetargetPlan.build(src, rig, {"pelvis": "pelvis"}, "BOGUS")


def test_sign_alignment_and_frame_number() -> None:
    q = np.array([0.5, 0.5, 0.5, 0.5])
    assert np.array_equal(rt.q_align_sign(-q, q), q)
    assert np.array_equal(rt.q_align_sign(q, q), q)
    assert rt.frame_number(2_000_000, 0, 1, 24.0) == 49
    assert rt.frame_number(1_000_000, 1_000_000, 10, 30.0) == 10
    assert rt.frame_number(500_000, 0, 1, 24.0, 1.001) == pytest.approx(13, abs=1)


# ---------------------------------------------------------------------------------------- presets
def test_presets_cover_expected_bones() -> None:
    src = source()
    unity = a_presets.preset_mapping(a_presets.PRESET_UNITY, src)
    assert unity["pelvis"] == "Hips" and unity["L_upperarm"] == "LeftUpperArm"
    assert a_presets.preset_mapping(a_presets.PRESET_BVH, src)["L_thigh"] == "LeftUpLeg"
    rigify = a_presets.preset_mapping(a_presets.PRESET_RIGIFY, src)
    assert rigify["pelvis"] == "spine" and rigify["L_upperarm"] == "upper_arm.L"
    assert rigify["R_toe"] == "toe.R" and rigify["head"] == "spine.006"
    assert len(rigify) == 21  # 5 centre bones + 2 x 8 limb bones
    mixamo = a_presets.preset_mapping(a_presets.PRESET_MIXAMO, src)
    assert mixamo["L_thigh"] == "mixamorig:LeftUpLeg" and mixamo["head"] == "mixamorig:Head"
    assert a_presets.preset_mapping(a_presets.PRESET_CUSTOM, src) == {}
    with pytest.raises(ValueError):
        a_presets.preset_mapping("NOPE", src)


def test_resolve_and_guess_preset() -> None:
    src = source()
    rigify_names = [
        "spine",
        "spine.001",
        "spine.002",
        "spine.003",
        "spine.004",
        "spine.006",
        "shoulder.L",
        "upper_arm.L",
        "forearm.L",
        "hand.L",
        "thigh.L",
        "shin.L",
        "foot.L",
        "toe.L",
    ]
    resolved, missing = a_presets.resolve_mapping(
        a_presets.preset_mapping(a_presets.PRESET_RIGIFY, src), rigify_names
    )
    assert resolved["upper_arm.L"] == "L_upperarm" and resolved["spine.002"] == "chest"
    assert "R_upperarm" in missing
    assert a_presets.guess_preset(rigify_names, src)[0] == a_presets.PRESET_RIGIFY
    assert a_presets.guess_preset(list(src.names), src)[0] == a_presets.PRESET_MOCAP
    mx = [f"mixamorig:{n}" for n in ("Hips", "Spine1", "Spine2", "Head", "LeftArm", "LeftUpLeg")]
    assert a_presets.guess_preset(mx, src)[0] == a_presets.PRESET_MIXAMO
    unity = list(src.unity_names)
    assert a_presets.guess_preset(unity, src)[0] in {
        a_presets.PRESET_UNITY,
        a_presets.PRESET_BVH,
    }
    assert a_presets.resolve_name("Hips", ["Armature_Hips", "Spine"]) == "Armature_Hips"
    assert a_presets.resolve_name("hips", ["Hips"]) == "Hips"
    assert a_presets.resolve_name("Hips", ["A_Hips", "B_Hips"]) is None


def test_rigify_like_rig_end_to_end() -> None:
    """Rename the source bones to Rigify metarig names, T-pose arms, and drive them."""
    src = source()
    preset = a_presets.preset_mapping(a_presets.PRESET_RIGIFY, src)
    names = [preset[n] for n in src.names]
    rig = make_rig(src, names=names, arm_out_deg=90.0, roll_deg=20.0)
    resolved, _missing = a_presets.resolve_mapping(
        a_presets.preset_mapping(a_presets.PRESET_RIGIFY, src), list(rig.names)
    )
    assert len(resolved) == 21
    plan = rt.RetargetPlan.build(src, rig, resolved)
    raised = make_pose(arm_raised_forward_seg_quat("L", 90.0))
    heads, tails = plan.bone_head_tail_world(plan.solve(raised.seg_quat, raised.root_pos))
    i = rig.names.index("upper_arm.L")
    d = (tails[i] - heads[i]) / np.linalg.norm(tails[i] - heads[i])
    np.testing.assert_allclose(d, [0.0, -1.0, 0.0], atol=1e-9)  # forward = -Y
    # N-pose: the T-pose arm hangs down
    n_pose = make_pose()
    heads, tails = plan.bone_head_tail_world(plan.solve(n_pose.seg_quat, n_pose.root_pos))
    d = (tails[i] - heads[i]) / np.linalg.norm(tails[i] - heads[i])
    np.testing.assert_allclose(d, [0.0, 0.0, -1.0], atol=1e-9)


def test_match_blendshapes() -> None:
    names = ["Basis", "eyeBlinkLeft", "jaw_open", "MOUTHSMILELEFT", "unrelated"]
    m = rt.match_blendshapes(names, a_mpos.ARKIT_BLENDSHAPES)
    by_name = {a_mpos.ARKIT_BLENDSHAPES[i]: n for i, n in m.items()}
    assert by_name == {
        "eyeBlinkLeft": "eyeBlinkLeft",
        "jawOpen": "jaw_open",
        "mouthSmileLeft": "MOUTHSMILELEFT",
    }
