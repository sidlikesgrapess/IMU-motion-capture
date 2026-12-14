"""BVH writer: structure, round trip against ``Skeleton.fk`` (SPEC 9.11 / M8 numeric part)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from bvh_reader import Bvh, parse_bvh, read_bvh
from outputs_helpers import (
    arm_raised_forward_seg_quat,
    default_config,
    default_skeleton,
    make_pose,
    truth_frames,
)

from mocap import math3d
from mocap import skeleton as S
from mocap.outputs.bvh import BvhWriter, write_bvh
from mocap.outputs.hub import OutputHub
from mocap.outputs.rest import RestPose
from mocap.types import N_SEG

POS_TOL_M = 1e-3
ANGLE_TOL_DEG = 0.1
#: file (Y-up) -> W (Z-up) point map, written out independently of ``math3d``
FILE_TO_W = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
W_TO_FILE = FILE_TO_W.T


def file_name(point: str) -> str:
    """BVH joint name of a skeleton point (end sites are named after their parent by the reader)."""
    if point in S.END_SITES:
        parent = S.BONES[S.END_SITE_PARENT[S.END_SITES.index(point)]]
        return f"{S.BVH_BONE_NAMES[parent]}_End"
    return S.BVH_BONE_NAMES[point]


def check_against_fk(
    bvh: Bvh, poses, rest_pose: str, scale: float, skeleton=None, abduction: float | None = None
) -> tuple[float, float]:
    """Max position error (m) and max rotation error (deg) over all frames and joints."""
    sk = skeleton or default_skeleton()
    rest = RestPose(sk, abduction if abduction is not None else (90.0 if rest_pose == "T" else 0.0))
    worst_pos = 0.0
    worst_ang = 0.0
    for i, pose in enumerate(poses):
        pts_w = (bvh.positions(i) / scale) @ FILE_TO_W.T  # (n_joints, 3) in W
        ref = sk.fk(pose.root_pos, pose.seg_quat, pose.valid)
        for p, name in enumerate(S.POINTS):
            j = bvh.index(file_name(name))
            worst_pos = max(worst_pos, float(np.linalg.norm(pts_w[j] - ref[p])))
        q_rel = rest.world_quats(pose.seg_quat, pose.valid)  # (N_BONES, 4)
        rots = bvh.rotations(i)
        for b, bone in enumerate(S.BONES):
            r_file = rots[bvh.index(S.BVH_BONE_NAMES[bone])]
            r_w = FILE_TO_W @ r_file @ FILE_TO_W.T
            dq = math3d.quat_from_matrix(r_w)
            ang = math.degrees(float(math3d.quat_angle(dq, q_rel[b])))
            worst_ang = max(worst_ang, ang)
    return worst_pos, worst_ang


@pytest.fixture(scope="module")
def walk() -> list:
    return truth_frames("walk", 300, 100)


@pytest.fixture(scope="module")
def dance() -> list:
    return truth_frames("dance", 300, 200)


# -------------------------------------------------------------------------------------- structure
def test_hierarchy_structure(tmp_path: Path) -> None:
    w = BvhWriter(default_skeleton())
    w.add(make_pose())
    bvh = read_bvh(w.write(tmp_path / "x.bvh"))
    joints = [j for j in bvh.joints if not j.is_end]
    ends = [j for j in bvh.joints if j.is_end]
    assert len(joints) == 21 and len(ends) == 5
    assert [j.name for j in joints[:1]] == ["Hips"]
    assert joints[0].parent == -1 and len(joints[0].channels) == 6
    assert joints[0].channels[:3] == ["Xposition", "Yposition", "Zposition"]
    assert joints[0].channels[3:] == ["Zrotation", "Xrotation", "Yrotation"]
    assert all(j.channels == ["Zrotation", "Xrotation", "Yrotation"] for j in joints[1:])
    assert {j.name for j in joints} == set(S.BVH_BONE_NAMES.values())
    assert bvh.data.shape == (1, 3 + 3 * 21)
    assert bvh.frame_time == pytest.approx(0.01)
    assert np.allclose(joints[0].offset, 0.0)
    assert w.n_end_sites == 5 and w.joint_names[0] == "Hips"


def test_offsets_are_the_n_pose_rest_in_yup_facing_plus_z() -> None:
    sk = default_skeleton()
    bvh = parse_bvh(_text(BvhWriter(sk), [make_pose()]))
    by = {j.name: j for j in bvh.joints}
    # the subject's left (+X_W) is +X in the file, up is +Y, toes point to +Z (forward = -Y_W)
    assert by["LeftUpLeg"].offset[0] > 0 > by["RightUpLeg"].offset[0]
    assert by["Spine"].offset[1] > 0
    assert by["LeftToeBase"].offset[2] > 0
    assert by["LeftToeBase_End"].offset[2] > 0
    off = sk.offsets[S.BONE["L_thigh"]]
    np.testing.assert_allclose(by["LeftUpLeg"].offset, [off[0], off[2], -off[1]], atol=1e-6)
    # N-pose: arms hang straight down
    assert by["LeftForeArm"].offset[1] < 0 and abs(by["LeftForeArm"].offset[0]) < 1e-9


def test_units_cm_scales_offsets_and_positions() -> None:
    sk = default_skeleton()
    pose = make_pose(root=(0.1, 0.2, 0.9))
    m = parse_bvh(_text(BvhWriter(sk, units="m"), [pose]))
    cm = parse_bvh(_text(BvhWriter(sk, units="cm"), [pose]))
    for a, b in zip(m.joints, cm.joints, strict=True):
        np.testing.assert_allclose(b.offset, 100.0 * a.offset, atol=1e-4)
    np.testing.assert_allclose(cm.data[0, :3], 100.0 * m.data[0, :3], atol=1e-4)
    np.testing.assert_allclose(m.data[0, :3], [0.1, 0.9, -0.2], atol=1e-6)  # (x, z, -y)


def test_invalid_arguments() -> None:
    sk = default_skeleton()
    for kw in ({"units": "mm"}, {"rest_pose": "A"}, {"rotation_order": "XXY"}, {"rate_hz": 0}):
        with pytest.raises(ValueError):
            BvhWriter(sk, **kw)


# ----------------------------------------------------------------------------------- round trip
@pytest.mark.parametrize("rest_pose", ["N", "T"])
@pytest.mark.parametrize("units", ["m", "cm"])
def test_roundtrip_walk(walk: list, rest_pose: str, units: str) -> None:
    sk = default_skeleton()
    bvh = parse_bvh(_text(BvhWriter(sk, rest_pose=rest_pose, units=units), walk))
    assert bvh.n_frames == len(walk)
    scale = 100.0 if units == "cm" else 1.0
    pos_err, ang_err = check_against_fk(bvh, walk, rest_pose, scale)
    assert pos_err < POS_TOL_M
    assert ang_err < ANGLE_TOL_DEG


@pytest.mark.parametrize("order", ["ZXY", "XYZ", "YXZ", "ZYX"])
def test_roundtrip_rotation_orders(dance: list, order: str) -> None:
    bvh = parse_bvh(_text(BvhWriter(default_skeleton(), rotation_order=order), dance))
    assert bvh.joints[1].channels == [f"{a}rotation" for a in order]
    pos_err, ang_err = check_against_fk(bvh, dance, "N", 1.0)
    assert pos_err < POS_TOL_M
    assert ang_err < ANGLE_TOL_DEG


def test_roundtrip_arm_raised_pose() -> None:
    pose = make_pose(arm_raised_forward_seg_quat("L", 90.0), root=(0.2, -0.5, 0.95))
    for rest in ("N", "T"):
        bvh = parse_bvh(_text(BvhWriter(default_skeleton(), rest_pose=rest), [pose]))
        pos_err, ang_err = check_against_fk(bvh, [pose], rest, 1.0)
        assert pos_err < POS_TOL_M and ang_err < ANGLE_TOL_DEG
        j = bvh.index("LeftHand")
        sk = default_skeleton()
        hand_w = (bvh.positions(0)[j]) @ FILE_TO_W.T
        shoulder_w = (bvh.positions(0)[bvh.index("LeftArm")]) @ FILE_TO_W.T
        d = hand_w - shoulder_w
        assert d[1] < -0.9 * np.linalg.norm(d)  # forward is -Y in W
        assert sk is not None


def test_n_pose_frame_is_all_zero_rotations_in_n_rest() -> None:
    bvh = parse_bvh(_text(BvhWriter(default_skeleton(), rest_pose="N"), [make_pose()]))
    np.testing.assert_allclose(bvh.data[0, 3:], 0.0, atol=1e-5)


def test_euler_angles_are_unwrapped_over_time() -> None:
    sk = default_skeleton()
    n = 400
    poses = []
    for k in range(n):
        q = math3d.quat_identity((N_SEG,))
        yaw = math3d.quat_from_yaw(math.radians(720.0) * k / (n - 1))  # two full turns
        q[:] = yaw
        poses.append(make_pose(q, t_us=k * 10_000))
    bvh = parse_bvh(_text(BvhWriter(sk), poses))
    y_col = 3 + 5  # root Yrotation (channels: 3 pos, Z, X, Y)
    assert abs(bvh.data[-1, y_col]) == pytest.approx(720.0, abs=0.5) or abs(
        bvh.data[-1, y_col]
    ) == pytest.approx(0.0, abs=0.5)
    steps = np.abs(np.diff(bvh.data[:, 3:], axis=0))
    assert steps.max() < 20.0  # no 360-degree jumps
    pos_err, ang_err = check_against_fk(bvh, poses, "N", 1.0)
    assert pos_err < POS_TOL_M and ang_err < ANGLE_TOL_DEG


# ------------------------------------------------------------------------------------ timing
def test_frame_grid_resampling() -> None:
    sk = default_skeleton()
    period = 10_000
    base = truth_frames("walk", 60)
    # exact 100 Hz -> one frame per input
    w = BvhWriter(sk)
    assert [w.add(f) for f in base] == [1] * len(base)
    # 200 Hz input is decimated to 100 Hz
    w = BvhWriter(sk)
    n = 0
    for i in range(100):
        p = make_pose(t_us=i * period // 2)
        n += w.add(p)
    assert n == 50
    # a gap of 5 periods holds the next frame
    w = BvhWriter(sk)
    ts = [0, 10_000, 20_000, 70_000, 80_000]
    counts = [w.add(make_pose(t_us=t)) for t in ts]
    assert counts == [1, 1, 1, 5, 1]
    assert w.n_frames == 9
    assert w.rate_hz == 100.0
    # 50 Hz output
    w = BvhWriter(sk, rate_hz=50.0)
    for i in range(100):
        w.add(make_pose(t_us=i * period))
    assert w.n_frames == 50
    assert parse_bvh(w.to_string()).frame_time == pytest.approx(0.02)


def test_write_bvh_and_hub(tmp_path: Path, walk: list) -> None:
    path = write_bvh(tmp_path / "sub" / "w.bvh", default_skeleton(), walk[:50], units="cm")
    assert read_bvh(path).n_frames == 50
    cfg = default_config()
    hub = OutputHub(cfg, record_bvh=True, base_dir=tmp_path)
    try:
        assert hub.mpos is None or hub.mpos.addr[1] > 0
        for f in walk[:30]:
            hub.send(f)
    finally:
        paths = hub.close()
    assert len(paths) == 1 and paths[0].exists() and paths[0].suffix == ".bvh"
    assert read_bvh(paths[0]).n_frames == 30


def _text(writer: BvhWriter, poses: list) -> str:
    writer.add_frames(poses)
    return writer.to_string()


def test_hub_close_releases_sockets_and_keeps_recording_when_bvh_write_fails(
    tmp_path: Path, walk: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub = OutputHub(default_config(), record_bvh=True, base_dir=tmp_path)
    for f in walk[:10]:
        hub.send(f)
    mpos = hub.mpos
    assert mpos is not None
    with monkeypatch.context() as m:
        m.setattr(BvhWriter, "write", lambda *_a, **_k: (_ for _ in ()).throw(OSError("disk full")))
        with pytest.raises(OSError, match="disk full"):
            hub.close()
    assert mpos._sock.fileno() == -1 and hub.mpos is None  # sockets closed despite the error
    path = hub.stop_bvh()  # the take was not discarded: a retry writes it
    assert path is not None and read_bvh(path).n_frames == 10
