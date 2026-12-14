"""VMC (OSC) output: well-formedness, Unity handedness conversion, N -> T correction."""

from __future__ import annotations

import math
import socket
import time

import numpy as np
import pytest
from outputs_helpers import (
    arm_raised_forward_seg_quat,
    default_skeleton,
    make_pose,
    t_pose_seg_quat,
    truth_frames,
)

from mocap import math3d
from mocap import skeleton as S
from mocap.outputs import vmc
from mocap.outputs.rest import RestPose
from mocap.outputs.vmc import VmcEncoder, VmcSender, parse_bundle
from mocap.protocol import ARKIT_BLENDSHAPES

# ------------------------------------------------------------------ independent Unity-side helpers
M = np.array([[-1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])  # W -> Unity, written out independently
EX, EY, EZ = np.eye(3)
F32_ANGLE_TOL_DEG = 1e-4  # OSC floats are 32 bit


def unity_matrix(q_xyzw: np.ndarray) -> np.ndarray:
    """Rotation matrix of a Unity quaternion (x, y, z, w) with the textbook formula."""
    x, y, z, w = q_xyzw
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def world_matrix_w(q_wxyz: np.ndarray) -> np.ndarray:
    return math3d.quat_to_matrix(q_wxyz)


def bone_world_unity(msgs: dict[str, tuple], name: str) -> np.ndarray:
    """World rotation matrix (relative to the T-rest) of a Unity bone from the local rotations."""
    bone = next(b for b in S.BONES if S.UNITY_BONE_NAMES[b] == name)
    chain = []
    b = S.BONE[bone]
    while b >= 0:
        chain.append(b)
        b = S.BONE_PARENTS[b]
    r = np.eye(3)
    for b in reversed(chain):
        a = msgs[S.UNITY_BONE_NAMES[S.BONES[b]]]
        r = r @ unity_matrix(np.array(a[4:8]))
    return r


def bones_by_name(data: bytes) -> dict[str, tuple]:
    return {a[0]: a for addr, a in parse_bundle(data) if addr == vmc.ADDR_BONE}


def encode(pose, **kw) -> bytes:
    return VmcEncoder(default_skeleton(), **kw).encode(pose).dgram


# ------------------------------------------------------------------------------ well-formedness
def test_bundle_is_well_formed() -> None:
    rng = np.random.default_rng(0)
    blend = rng.random(52)
    q = math3d.quat_normalize(rng.normal(size=(15, 4)))
    msgs = parse_bundle(encode(make_pose(q, root=(0.3, -0.2, 0.95), blend=blend)))
    addrs = [a for a, _ in msgs]
    assert addrs[0] == vmc.ADDR_OK and msgs[0][1] == (1,)
    assert addrs[1] == vmc.ADDR_TIME
    assert addrs[2] == vmc.ADDR_ROOT
    assert addrs.count(vmc.ADDR_BONE) == S.N_BONES == 21
    assert addrs.count(vmc.ADDR_BLEND_VAL) == 52
    assert addrs[-1] == vmc.ADDR_BLEND_APPLY and msgs[-1][1] == ()
    assert len(msgs) == 3 + 21 + 52 + 1
    # argument types and counts
    assert isinstance(msgs[1][1][0], float) and len(msgs[1][1]) == 1
    for addr, args in msgs:
        if addr in (vmc.ADDR_ROOT, vmc.ADDR_BONE):
            assert len(args) == 8
            assert isinstance(args[0], str)
            assert all(isinstance(v, float) for v in args[1:])
            assert abs(np.linalg.norm(args[4:8]) - 1.0) < 1e-6
        elif addr == vmc.ADDR_BLEND_VAL:
            assert len(args) == 2 and isinstance(args[0], str) and isinstance(args[1], float)
    names = [a[1][0] for a in msgs if a[0] == vmc.ADDR_BONE]
    assert names == [S.UNITY_BONE_NAMES[b] for b in S.BONES]
    assert len(set(names)) == 21
    blend_names = [a[1][0] for a in msgs if a[0] == vmc.ADDR_BLEND_VAL]
    assert blend_names == list(ARKIT_BLENDSHAPES)
    vals = [a[1][1] for a in msgs if a[0] == vmc.ADDR_BLEND_VAL]
    np.testing.assert_allclose(vals, blend, atol=1e-6)


def test_no_blendshapes_when_absent_or_disabled() -> None:
    pose = make_pose()
    assert len(parse_bundle(encode(pose))) == 3 + 21
    pose_b = make_pose(blend=np.zeros(52))
    assert len(parse_bundle(encode(pose_b, send_blendshapes=False))) == 3 + 21


def test_pascal_blend_names() -> None:
    msgs = parse_bundle(encode(make_pose(blend=np.zeros(52)), blend_name_style="pascal"))
    names = [a[1][0] for a in msgs if a[0] == vmc.ADDR_BLEND_VAL]
    assert names[0] == ARKIT_BLENDSHAPES[0][0].upper() + ARKIT_BLENDSHAPES[0][1:]


def test_time_is_relative_to_first_frame() -> None:
    enc = VmcEncoder(default_skeleton())
    t = [
        dict((a, p) for a, p in parse_bundle(enc.encode(make_pose(t_us=us)).dgram))[vmc.ADDR_TIME]
        for us in (5_000_000, 5_010_000, 6_000_000)
    ]
    assert t[0] == (0.0,)
    assert t[1][0] == pytest.approx(0.01, abs=1e-6)
    assert t[2][0] == pytest.approx(1.0, abs=1e-6)


def test_dgram_is_one_bundle_and_fits_udp() -> None:
    data = encode(make_pose(blend=np.zeros(52)))
    assert data.startswith(b"#bundle\x00")
    assert len(data) < 65_000
    assert data.count(b"#bundle") == 1


def test_sender_localhost_decimation() -> None:
    sk = default_skeleton()
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(2.0)
    try:
        with VmcSender(sk, "127.0.0.1", rx.getsockname()[1], rate_hz=50.0) as tx:
            sent = sum(tx.send(f) for f in truth_frames("walk", 10))
        assert sent == 5
        time.sleep(0.05)
        data, _ = rx.recvfrom(65_535)
        assert parse_bundle(data)[0][0] == vmc.ADDR_OK
    finally:
        rx.close()


def test_default_port() -> None:
    assert vmc.VMC_DEFAULT_PORT == 39539


# --------------------------------------------------------------------------------- handedness
def test_handedness_matrix_is_a_reflection() -> None:
    np.testing.assert_array_equal(vmc.W_TO_UNITY_MATRIX, M)
    assert np.linalg.det(M) == pytest.approx(-1.0)
    # basis vectors: left (+X_W) -> -X_U, forward (-Y_W) -> +Z_U, up (+Z_W) -> +Y_U
    np.testing.assert_allclose(vmc.w_to_unity_point(EX), -EX)
    np.testing.assert_allclose(vmc.w_to_unity_point(-EY), EZ)
    np.testing.assert_allclose(vmc.w_to_unity_point(EZ), EY)


def test_quaternion_conversion_is_conjugation_by_the_reflection() -> None:
    rng = np.random.default_rng(1)
    for _ in range(50):
        q = math3d.quat_normalize(rng.normal(size=4))
        r_w = world_matrix_w(q)
        r_u = unity_matrix(vmc.w_to_unity_quat(q))
        np.testing.assert_allclose(r_u, M @ r_w @ M.T, atol=1e-12)
        for e in np.eye(3):  # basis vectors: R_U (M e) == M (R_W e)
            np.testing.assert_allclose(r_u @ (M @ e), M @ (r_w @ e), atol=1e-12)


def test_yaw_sign() -> None:
    # subject turns left by 90 deg (counter-clockwise seen from above in W): forward -Y_W -> +X_W
    q_w = math3d.quat_from_yaw(math.radians(90.0))
    np.testing.assert_allclose(world_matrix_w(q_w) @ -EY, EX, atol=1e-12)
    r_u = unity_matrix(vmc.w_to_unity_quat(q_w))
    # forward +Z_U -> the character's left, -X_U (Unity yaw is clockwise-positive: -90 deg)
    np.testing.assert_allclose(r_u @ EZ, -EX, atol=1e-12)
    q_u = vmc.w_to_unity_quat(q_w)
    assert q_u[1] == pytest.approx(-math.sin(math.radians(45.0)))
    assert q_u[3] == pytest.approx(math.cos(math.radians(45.0)))


def test_quaternion_component_order_is_xyzw() -> None:
    q = vmc.w_to_unity_quat(np.array([0.5, 0.1, 0.2, 0.3]))
    assert q[3] == pytest.approx(0.5)
    assert vmc.w_to_unity_quat(np.array([1.0, 0, 0, 0])).tolist() == [0, 0, 0, 1]


def test_left_arm_raised_forward_90() -> None:
    """Known pose: the subject's left arm raised forward by 90 degrees (down -> forward).

    Expected in Unity (+Y up, +Z forward, left = -X): the arm direction relative to the T-rest
    (pointing -X_U, to the character's left) ends up pointing +Z_U (forward); the palm normal
    (-Y_U, down in the T-rest) ends up pointing +X_U (towards the body's midline).
    """
    msgs = bones_by_name(encode(make_pose(arm_raised_forward_seg_quat("L", 90.0))))
    r = bone_world_unity(msgs, "LeftUpperArm")
    np.testing.assert_allclose(r @ -EX, EZ, atol=1e-6)
    np.testing.assert_allclose(r @ -EY, EX, atol=1e-6)
    # the basis mapping of the whole rotation
    np.testing.assert_allclose(r @ EX, -EZ, atol=1e-6)
    np.testing.assert_allclose(r @ EY, -EX, atol=1e-6)
    np.testing.assert_allclose(r @ EZ, EY, atol=1e-6)
    # forearm and hand follow, the other arm and the body are untouched (T-rest relative: arm down)
    for name in ("LeftLowerArm", "LeftHand"):
        np.testing.assert_allclose(bone_world_unity(msgs, name) @ -EX, EZ, atol=1e-6)
    right = bone_world_unity(msgs, "RightUpperArm")
    np.testing.assert_allclose(right @ EX, -EY, atol=1e-6)  # +X_U (right arm axis) -> down
    for name in ("Hips", "Spine", "Chest", "Head", "LeftUpperLeg", "RightFoot"):
        np.testing.assert_allclose(bone_world_unity(msgs, name), np.eye(3), atol=1e-6)


# -------------------------------------------------------------------------------- N -> T correction
def test_n_pose_gives_arms_down_relative_to_t_rest() -> None:
    msgs = bones_by_name(encode(make_pose()))  # identity seg_quat = N-pose
    for name, axis in (("LeftUpperArm", -EX), ("RightUpperArm", EX)):
        r = bone_world_unity(msgs, name)
        np.testing.assert_allclose(r @ axis, -EY, atol=1e-6)  # T-rest arm axis -> straight down
        q = np.array(msgs[name][4:8])
        angle = 2.0 * math.degrees(math.acos(min(1.0, abs(q[3]))))
        assert angle == pytest.approx(90.0, abs=F32_ANGLE_TOL_DEG)
    for name in ("LeftLowerArm", "LeftHand", "RightLowerArm", "RightHand"):
        # forearm/hand follow their parent: identity relative rotation to it
        np.testing.assert_allclose(np.abs(msgs[name][7]), 1.0, atol=1e-9)
    for name in ("Hips", "Spine", "Chest", "Neck", "Head", "LeftUpperLeg", "LeftFoot"):
        np.testing.assert_allclose(np.abs(msgs[name][7]), 1.0, atol=1e-9)


def test_t_pose_gives_identity_rotations() -> None:
    msgs = bones_by_name(encode(make_pose(t_pose_seg_quat())))
    for name, a in msgs.items():
        np.testing.assert_allclose(np.abs(a[7]), 1.0, atol=1e-9, err_msg=name)
        np.testing.assert_allclose(a[4:7], 0.0, atol=1e-9, err_msg=name)


def test_abduction_parameter_is_respected() -> None:
    # a rest pose with the arms 45 deg out: the N-pose arm is rotated down by 45 deg relative to it
    msgs = bones_by_name(encode(make_pose(), arm_abduction_deg=45.0))
    q = np.array(msgs["LeftUpperArm"][4:8])
    assert 2.0 * math.degrees(math.acos(abs(q[3]))) == pytest.approx(45.0, abs=F32_ANGLE_TOL_DEG)
    # abduction 0: identity everywhere for the N-pose
    msgs0 = bones_by_name(encode(make_pose(), arm_abduction_deg=0.0))
    assert all(abs(a[7]) == pytest.approx(1.0) for a in msgs0.values())


def test_arm_correction_comes_from_the_skeleton() -> None:
    sk = default_skeleton()
    rest = RestPose(sk, 90.0)
    for side, sx in (("L", 1.0), ("R", -1.0)):
        r = rest.rest_quat[S.BONE[f"{side}_upperarm"]]
        d_n = sk.offsets[S.BONE[f"{side}_forearm"]]
        d_n = d_n / np.linalg.norm(d_n)
        np.testing.assert_allclose(math3d.quat_rotate(r, d_n), [sx, 0, 0], atol=1e-12)
    # a skeleton with a different arm geometry still maps its N arm onto the horizontal
    off = sk.offsets.copy()
    off[S.BONE["L_forearm"]] = (0.05, 0.02, -0.3)  # slightly tilted arm
    sk2 = S.Skeleton(
        sk.height_m, sk.lengths, off, sk.end_offsets, sk.foot_points, sk.root_height, sk.geometry
    )
    r2 = RestPose(sk2, 90.0).rest_quat[S.BONE["L_upperarm"]]
    d = off[S.BONE["L_forearm"]] / np.linalg.norm(off[S.BONE["L_forearm"]])
    np.testing.assert_allclose(math3d.quat_rotate(r2, d), [1, 0, 0], atol=1e-12)


# ---------------------------------------------------------------------------------- positions
def test_bone_positions_and_root_modes() -> None:
    sk = default_skeleton()
    pose = make_pose(root=(0.4, -1.2, 0.93))
    enc = VmcEncoder(sk, root_mode="floor")
    root_u, bone_pos, _ = enc.bone_messages_data(pose)
    np.testing.assert_allclose(root_u, vmc.w_to_unity_point([0.4, -1.2, 0.0]))
    np.testing.assert_allclose(bone_pos[0], [0.0, 0.93, 0.0])  # hips height above the root
    np.testing.assert_allclose(
        bone_pos[S.BONE["L_thigh"]], vmc.w_to_unity_point(sk.offsets[S.BONE["L_thigh"]])
    )
    assert bone_pos[S.BONE["L_thigh"]][0] < 0  # the left leg is at -X in Unity
    root_h, bone_h, _ = VmcEncoder(sk, root_mode="hips").bone_messages_data(pose)
    np.testing.assert_allclose(root_h, vmc.w_to_unity_point([0.4, -1.2, 0.93]))
    np.testing.assert_allclose(bone_h[0], 0.0)


def test_t_rest_positions_have_horizontal_arms() -> None:
    sk = default_skeleton()
    rest = RestPose(sk, 90.0)
    pos = rest.positions(sk.nominal_root_pos)
    for side in ("L", "R"):
        up = pos[S.POINT[f"{side}_upperarm"]]
        hand = pos[S.POINT[f"{side}_hand"]]
        assert hand[2] == pytest.approx(up[2], abs=1e-9)
        assert abs(hand[0]) > abs(up[0])


def test_rotations_unit_over_a_walk() -> None:
    enc = VmcEncoder(default_skeleton())
    for f in truth_frames("walk", 50, 200):
        _, _, q = enc.bone_messages_data(f)
        np.testing.assert_allclose(np.linalg.norm(q, axis=-1), 1.0, atol=1e-9)
        assert np.all(np.isfinite(q))


def test_invalid_root_mode() -> None:
    with pytest.raises(ValueError):
        VmcEncoder(default_skeleton(), root_mode="nope")
