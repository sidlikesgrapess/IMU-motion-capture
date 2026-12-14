"""Tests for mocap.math3d (SPEC section 3)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from mocap import math3d as m

RNG = np.random.default_rng(1234)
ATOL = 1e-9


def rand_quats(n: int = 200, rng: np.random.Generator = RNG) -> np.ndarray:
    return m.quat_normalize(rng.normal(size=(n, 4)))


def to_scipy(q: np.ndarray) -> Rotation:
    q = np.asarray(q)
    return Rotation.from_quat(q[..., [1, 2, 3, 0]])


def from_scipy(r: Rotation) -> np.ndarray:
    return r.as_quat()[..., [3, 0, 1, 2]]


def same_rotation(a: np.ndarray, b: np.ndarray, atol: float = 1e-9) -> bool:
    return bool(np.all(m.quat_angle(a, b) < atol))


# ----------------------------------------------------------------------------- basic ops
def test_identity_shapes() -> None:
    assert np.array_equal(m.quat_identity(), [1, 0, 0, 0])
    assert m.quat_identity((2, 3)).shape == (2, 3, 4)


def test_multiply_matches_scipy_and_matrix_product() -> None:
    a, b = rand_quats(), rand_quats()
    ab = m.quat_multiply(a, b)
    assert same_rotation(ab, from_scipy(to_scipy(a) * to_scipy(b)))
    np.testing.assert_allclose(
        m.quat_to_matrix(ab), m.quat_to_matrix(a) @ m.quat_to_matrix(b), atol=ATOL
    )


def test_multiply_broadcast_and_identity() -> None:
    a = rand_quats(5)
    out = m.quat_multiply(a[:, None, :], a[None, :, :])
    assert out.shape == (5, 5, 4)
    np.testing.assert_allclose(m.quat_multiply(a, m.quat_identity()), a, atol=ATOL)
    np.testing.assert_allclose(m.quat_multiply(m.quat_identity(), a), a, atol=ATOL)


def test_conjugate_inverse() -> None:
    q = rand_quats()
    np.testing.assert_allclose(
        m.quat_multiply(q, m.quat_inverse(q)), m.quat_identity((len(q),)), atol=ATOL
    )
    np.testing.assert_allclose(m.quat_inverse(q), m.quat_conjugate(q), atol=ATOL)
    scaled = 3.0 * q
    np.testing.assert_allclose(
        m.quat_multiply(scaled, m.quat_inverse(scaled)), m.quat_identity((len(q),)), atol=ATOL
    )
    np.testing.assert_allclose(m.quat_norm(scaled), 3.0)


def test_normalize_zero_gives_identity() -> None:
    out = m.quat_normalize(np.zeros((2, 4)))
    np.testing.assert_array_equal(out, m.quat_identity((2,)))
    np.testing.assert_allclose(m.quat_norm(m.quat_normalize(5 * rand_quats())), 1.0)


def test_canonical() -> None:
    q = np.array([-0.5, 0.5, 0.5, 0.5])
    np.testing.assert_array_equal(m.quat_canonical(q), -q)
    np.testing.assert_array_equal(m.quat_canonical(-q), -q)


def test_rotate_basis_vectors_and_scipy() -> None:
    q90z = m.quat_from_axis_angle([0, 0, 1], np.pi / 2)
    np.testing.assert_allclose(m.quat_rotate(q90z, [1, 0, 0]), [0, 1, 0], atol=ATOL)
    np.testing.assert_allclose(m.quat_rotate(q90z, [0, 1, 0]), [-1, 0, 0], atol=ATOL)
    np.testing.assert_allclose(m.quat_rotate(q90z, [0, 0, 1]), [0, 0, 1], atol=ATOL)
    q = rand_quats()
    v = RNG.normal(size=(len(q), 3))
    np.testing.assert_allclose(m.quat_rotate(q, v), to_scipy(q).apply(v), atol=ATOL)
    np.testing.assert_allclose(m.quat_rotate_inverse(q, m.quat_rotate(q, v)), v, atol=ATOL)
    # explicit q (x) v (x) q* definition
    vq = np.concatenate([np.zeros((len(q), 1)), v], axis=-1)
    full = m.quat_multiply(m.quat_multiply(q, vq), m.quat_conjugate(q))
    np.testing.assert_allclose(full[..., 1:], m.quat_rotate(q, v), atol=ATOL)


def test_from_two_vectors() -> None:
    a = RNG.normal(size=(100, 3))
    b = RNG.normal(size=(100, 3))
    q = m.quat_from_two_vectors(a, b)
    got = m.quat_rotate(q, a / np.linalg.norm(a, axis=-1, keepdims=True))
    np.testing.assert_allclose(got, b / np.linalg.norm(b, axis=-1, keepdims=True), atol=1e-9)
    # identical and anti-parallel
    q0 = m.quat_from_two_vectors([0, 0, 1], [0, 0, 1])
    np.testing.assert_allclose(q0, [1, 0, 0, 0], atol=ATOL)
    for axis in np.eye(3):
        qa = m.quat_from_two_vectors(axis, -axis)
        np.testing.assert_allclose(m.quat_rotate(qa, axis), -axis, atol=1e-9)
        assert abs(m.quat_norm(qa) - 1) < 1e-12
    batch = m.quat_from_two_vectors(
        np.array([[0, 0, 1], [1, 0, 0]]), np.array([[0, 0, -1], [1, 0, 0]])
    )
    np.testing.assert_allclose(batch[1], [1, 0, 0, 0], atol=ATOL)
    np.testing.assert_allclose(m.quat_rotate(batch[0], [0, 0, 1]), [0, 0, -1], atol=1e-9)


# ----------------------------------------------------------------------------- matrices
def test_matrix_roundtrip_and_scipy() -> None:
    q = rand_quats(500)
    R = m.quat_to_matrix(q)
    np.testing.assert_allclose(R, to_scipy(q).as_matrix(), atol=ATOL)
    q2 = m.quat_from_matrix(R)
    assert np.all(q2[..., 0] >= 0)
    assert same_rotation(q, q2)


def test_from_matrix_all_branches() -> None:
    # 180 degree rotations about each axis exercise the x/y/z branches; trace = -1
    for axis in np.eye(3):
        q = m.quat_from_axis_angle(axis, np.pi)
        R = m.quat_to_matrix(q)
        assert same_rotation(m.quat_from_matrix(R), q)
    # near-180 about a diagonal axis
    q = m.quat_from_axis_angle([1, 1, 1], np.pi - 1e-3)
    assert same_rotation(m.quat_from_matrix(m.quat_to_matrix(q)), q)
    np.testing.assert_allclose(m.quat_from_matrix(np.eye(3)), [1, 0, 0, 0])
    # a batch containing all four dominant cases
    batch = np.stack(
        [
            m.quat_to_matrix(m.quat_from_axis_angle(ax, ang))
            for ax, ang in [
                ([1, 0, 0], np.pi),
                ([0, 1, 0], np.pi),
                ([0, 0, 1], np.pi),
                ([1, 2, 3], 0.4),
            ]
        ]
    )
    out = m.quat_from_matrix(batch)
    assert out.shape == (4, 4)


def test_matrix_is_rotation() -> None:
    R = m.quat_to_matrix(rand_quats(50))
    np.testing.assert_allclose(
        R @ np.swapaxes(R, -1, -2), np.broadcast_to(np.eye(3), R.shape), atol=ATOL
    )
    np.testing.assert_allclose(np.linalg.det(R), 1.0, atol=ATOL)


# ----------------------------------------------------------------------------- axis angle / rotvec
def test_axis_angle_roundtrip() -> None:
    axis = RNG.normal(size=(200, 3))
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    angle = RNG.uniform(0.0, np.pi, size=200)
    q = m.quat_from_axis_angle(axis, angle)
    ax2, an2 = m.quat_to_axis_angle(q)
    np.testing.assert_allclose(an2, angle, atol=1e-9)
    np.testing.assert_allclose(ax2, axis, atol=1e-8)


def test_axis_angle_edge_cases() -> None:
    q = m.quat_from_axis_angle([0, 0, 0], 1.0)
    np.testing.assert_array_equal(q, [1, 0, 0, 0])
    ax, an = m.quat_to_axis_angle(m.quat_identity())
    assert an == 0.0
    np.testing.assert_array_equal(ax, [1, 0, 0])
    # non-normalised axis, array angle against fixed axis
    q = m.quat_from_axis_angle([0, 0, 5], np.array([0.1, 0.2, 0.3]))
    assert q.shape == (3, 4)
    np.testing.assert_allclose(m.quat_to_axis_angle(q)[1], [0.1, 0.2, 0.3], atol=1e-12)
    # negative w input is handled (angle stays in [0, pi])
    _, an = m.quat_to_axis_angle(-m.quat_from_axis_angle([0, 1, 0], 0.7))
    assert abs(an - 0.7) < 1e-12


def test_rotvec_matches_scipy_and_roundtrip() -> None:
    q = rand_quats(300)
    rv = m.quat_to_rotvec(q)
    np.testing.assert_allclose(rv, to_scipy(q).as_rotvec(), atol=1e-8)
    assert same_rotation(m.quat_from_rotvec(rv), q)
    assert same_rotation(m.quat_from_rotvec(rv), from_scipy(Rotation.from_rotvec(rv)))


def test_rotvec_small_angles() -> None:
    for mag in (0.0, 1e-12, 1e-9, 1e-7):
        rv = np.array([mag, -2 * mag, 0.5 * mag])
        q = m.quat_from_rotvec(rv)
        assert abs(m.quat_norm(q) - 1) < 1e-12
        np.testing.assert_allclose(m.quat_to_rotvec(q), rv, atol=1e-15 + 1e-6 * mag)


# ----------------------------------------------------------------------------- Euler
ALL_SEQS = ["".join(p) for p in itertools.product("xyz", repeat=3) if p[0] != p[1] and p[1] != p[2]]


@pytest.mark.parametrize("seq", ALL_SEQS + [s.upper() for s in ALL_SEQS])
def test_euler_matches_scipy(seq: str) -> None:
    ang = RNG.uniform(-1, 1, size=(100, 3)) * np.array([np.pi, 1.4, np.pi])
    if seq.lower()[0] == seq.lower()[2]:
        ang[:, 1] = RNG.uniform(0.1, 3.0, size=100)  # proper Euler: middle angle in (0, pi)
    q = m.quat_from_euler(ang, seq)
    assert same_rotation(q, from_scipy(Rotation.from_euler(seq, ang)))
    got = m.quat_to_euler(q, seq)
    np.testing.assert_allclose(got, Rotation.from_euler(seq, ang).as_euler(seq), atol=1e-8)
    # round trip through quaternions
    assert same_rotation(m.quat_from_euler(got, seq), q)


@pytest.mark.parametrize("seq", ["ZYX", "zyx", "XYZ", "ZXZ", "zxz", "yxy"])
def test_euler_gimbal_lock_reconstructs(seq: str) -> None:
    sym = seq.lower()[0] == seq.lower()[2]
    mids = [0.0, np.pi] if sym else [np.pi / 2, -np.pi / 2]
    for mid in mids:
        ang = np.array([0.7, mid, -0.3])
        q = m.quat_from_euler(ang, seq)
        rec = m.quat_from_euler(m.quat_to_euler(q, seq), seq)
        assert same_rotation(rec, q, atol=1e-6)


def test_euler_default_is_yaw_pitch_roll() -> None:
    q = m.quat_from_euler([0.3, 0.0, 0.0])
    np.testing.assert_allclose(q, m.quat_from_yaw(0.3), atol=ATOL)
    q = m.quat_from_euler([0.3, 0.2, 0.1])
    qz = m.quat_from_axis_angle([0, 0, 1], 0.3)
    qy = m.quat_from_axis_angle([0, 1, 0], 0.2)
    qx = m.quat_from_axis_angle([1, 0, 0], 0.1)
    np.testing.assert_allclose(q, m.quat_multiply(qz, m.quat_multiply(qy, qx)), atol=ATOL)


@pytest.mark.parametrize("seq", ["", "ZY", "ZZX", "XYX1", "ZyX", "ABC", "XXY"])
def test_euler_bad_sequence(seq: str) -> None:
    with pytest.raises(ValueError):
        m.quat_from_euler([0, 0, 0], seq)


def test_wrap_angle() -> None:
    np.testing.assert_allclose(
        m.wrap_angle([0.0, 3 * np.pi, 0.1 - 3 * np.pi, 2 * np.pi]),
        [0.0, -np.pi, 0.1 - np.pi, 0.0],
        atol=1e-12,
    )
    assert -np.pi <= float(m.wrap_angle(10.0)) < np.pi


# ----------------------------------------------------------------------------- interpolation
def test_slerp_endpoints_and_scipy() -> None:
    from scipy.spatial.transform import Slerp

    a, b = rand_quats(), rand_quats()
    np.testing.assert_allclose(m.quat_angle(m.quat_slerp(a, b, 0.0), a), 0.0, atol=1e-7)
    np.testing.assert_allclose(m.quat_angle(m.quat_slerp(a, b, 1.0), b), 0.0, atol=1e-7)
    for t in (0.25, 0.5, 0.9):
        s = m.quat_slerp(a, b, t)
        # constant angular speed along the geodesic
        np.testing.assert_allclose(m.quat_angle(a, s), t * m.quat_angle(a, b), atol=1e-7)
    # against scipy for a single pair
    for i in range(5):
        sl = Slerp([0, 1], Rotation.from_quat(np.stack([a[i][[1, 2, 3, 0]], b[i][[1, 2, 3, 0]]])))
        assert same_rotation(m.quat_slerp(a[i], b[i], 0.37), from_scipy(sl([0.37]))[0], atol=1e-7)


def test_slerp_shortest_path_and_degenerate() -> None:
    a = m.quat_from_axis_angle([0, 0, 1], 0.1)
    b = -m.quat_from_axis_angle([0, 0, 1], 0.3)  # same rotation family, opposite sign
    mid = m.quat_slerp(a, b, 0.5)
    assert abs(m.quat_angle(mid, m.quat_from_axis_angle([0, 0, 1], 0.2))) < 1e-9
    # identical / near-parallel falls back to nlerp
    c = m.quat_slerp(a, a, 0.5)
    np.testing.assert_allclose(c, a, atol=1e-12)
    d = m.quat_from_axis_angle([0, 0, 1], 0.1 + 1e-9)
    e = m.quat_slerp(a, d, np.array([0.0, 0.5, 1.0]))
    assert e.shape == (3, 4)
    assert np.all(np.isfinite(e))
    # t array broadcast against q arrays
    out = m.quat_slerp(rand_quats(4), rand_quats(4), np.linspace(0, 1, 4))
    assert out.shape == (4, 4)


def test_nlerp() -> None:
    a = m.quat_from_axis_angle([0, 0, 1], 0.1)
    b = -m.quat_from_axis_angle([0, 0, 1], 0.3)
    mid = m.quat_nlerp(a, b, 0.5)
    assert m.quat_angle(mid, m.quat_from_axis_angle([0, 0, 1], 0.2)) < 1e-9
    assert abs(m.quat_norm(mid) - 1) < 1e-12


def test_angle_properties() -> None:
    a, b = rand_quats(), rand_quats()
    d = m.quat_angle(a, b)
    assert np.all(d >= 0) and np.all(d <= np.pi + 1e-12)
    np.testing.assert_allclose(d, m.quat_angle(b, a), atol=1e-9)
    np.testing.assert_allclose(m.quat_angle(a, -a), 0.0, atol=1e-7)
    np.testing.assert_allclose(d, (to_scipy(a).inv() * to_scipy(b)).magnitude(), atol=1e-7)
    # known angle, including very small ones (stable)
    for ang in (1e-9, 0.5, 3.0):
        q = m.quat_from_axis_angle([1, 2, 3], ang)
        assert abs(m.quat_angle(m.quat_identity(), q) - ang) < 1e-9


# ----------------------------------------------------------------------------- yaw / swing-twist
def test_yaw_of_pure_yaw_and_tilted() -> None:
    for yaw in (-3.0, -1.0, 0.0, 0.5, 2.5):
        qy = m.quat_from_yaw(yaw)
        assert abs(m.quat_yaw(qy) - yaw) < 1e-12
        tilt = m.quat_from_euler([0, 0.3, -0.4], "ZYX")  # pitch/roll only
        q = m.quat_multiply(qy, tilt)
        assert abs(m.quat_yaw(q) - yaw) < 1e-12
        np.testing.assert_allclose(m.quat_yaw_only(q), qy, atol=1e-12)


def test_yaw_matches_scipy_euler() -> None:
    q = rand_quats(300)
    np.testing.assert_allclose(m.quat_yaw(q), to_scipy(q).as_euler("ZYX")[:, 0], atol=1e-8)


def test_yaw_only_removes_heading() -> None:
    q = rand_quats(50)
    yo = m.quat_yaw_only(q)
    tilt = m.quat_multiply(m.quat_conjugate(yo), q)
    np.testing.assert_allclose(m.quat_yaw(tilt), 0.0, atol=1e-9)
    # heading of the rotated x axis
    x = m.quat_rotate(q, [1, 0, 0])
    np.testing.assert_allclose(m.quat_yaw(q), np.arctan2(x[:, 1], x[:, 0]), atol=1e-9)


def test_swing_twist() -> None:
    q = rand_quats(200)
    axes = RNG.normal(size=(200, 3))
    swing, twist = m.quat_swing_twist(q, axes)
    np.testing.assert_allclose(m.quat_multiply(swing, twist), q, atol=1e-9)
    u = axes / np.linalg.norm(axes, axis=-1, keepdims=True)
    # twist rotates purely about the axis, swing has no component about it
    np.testing.assert_allclose(np.cross(twist[:, 1:], u), 0.0, atol=1e-9)
    np.testing.assert_allclose(np.sum(swing[:, 1:] * u, axis=-1), 0.0, atol=1e-9)
    # pure twist / pure swing
    qt = m.quat_from_axis_angle([0, 1, 0], 0.8)
    s, t = m.quat_swing_twist(qt, [0, 2, 0])
    np.testing.assert_allclose(s, [1, 0, 0, 0], atol=1e-12)
    np.testing.assert_allclose(t, qt, atol=1e-12)
    qs = m.quat_from_axis_angle([1, 0, 0], 0.8)
    s, t = m.quat_swing_twist(qs, [0, 1, 0])
    np.testing.assert_allclose(t, [1, 0, 0, 0], atol=1e-12)
    np.testing.assert_allclose(s, qs, atol=1e-12)
    # singular case: 180 degree swing, twist undefined -> identity
    q180 = m.quat_from_axis_angle([1, 0, 0], np.pi)
    s, t = m.quat_swing_twist(q180, [0, 0, 1])
    np.testing.assert_allclose(t, [1, 0, 0, 0], atol=1e-12)
    np.testing.assert_allclose(m.quat_multiply(s, t), q180, atol=1e-12)


def test_twist_angle() -> None:
    for ang in (-2.0, -0.3, 0.0, 0.6, 3.0):
        q = m.quat_multiply(
            m.quat_from_axis_angle([1, 0, 0], 0.4), m.quat_from_axis_angle([0, 0, 1], ang)
        )
        np.testing.assert_allclose(m.quat_twist_angle(q, [0, 0, 3]), ang, atol=1e-9)
        # q and -q are the same rotation: same angle, inside (-pi, pi]
        np.testing.assert_allclose(m.quat_twist_angle(-q, [0, 0, 3]), ang, atol=1e-9)


# ----------------------------------------------------------------------------- continuity, average
def test_ensure_continuity() -> None:
    angles = np.linspace(0, 2.5, 50)
    q = m.quat_from_axis_angle([0, 0, 1], angles)
    flips = RNG.random(50) < 0.5
    noisy = np.where(flips[:, None], -q, q)
    fixed = m.quat_ensure_continuity(noisy)
    assert np.all(np.sum(fixed[1:] * fixed[:-1], axis=-1) >= 0)
    assert same_rotation(fixed, q)
    np.testing.assert_array_equal(fixed[0], noisy[0])
    # other axis and multiple channels
    stack = np.stack([noisy, noisy], axis=0)  # (2, T, 4)
    fixed2 = m.quat_ensure_continuity(stack, axis=1)
    assert np.all(np.sum(fixed2[:, 1:] * fixed2[:, :-1], axis=-1) >= 0)
    # input untouched, single element passes through
    one = m.quat_ensure_continuity(q[:1])
    np.testing.assert_array_equal(one, q[:1])
    assert one is not q


def test_average() -> None:
    base = m.quat_from_euler([0.4, -0.2, 0.9])
    # symmetric perturbations about base average back to base
    deltas = m.quat_from_rotvec(RNG.normal(scale=0.05, size=(2000, 3)))
    deltas = np.concatenate([deltas, m.quat_conjugate(deltas)])
    qs = m.quat_multiply(base, deltas)
    qs[::3] *= -1  # sign ambiguity must not matter
    avg = m.quat_average(qs)
    assert m.quat_angle(avg, base) < 1e-6
    # weighted: all weight on one sample
    w = np.zeros(len(qs))
    w[7] = 1.0
    assert m.quat_angle(m.quat_average(qs, w), qs[7]) < 1e-9
    # batch dims
    batch = np.stack([qs[:10], qs[10:20]])
    assert m.quat_average(batch).shape == (2, 4)
    # identical quaternions average to themselves, sign follows the first
    q = rand_quats(1)[0]
    avg = m.quat_average(np.stack([q, q, q]))
    np.testing.assert_allclose(avg, q, atol=1e-9)


# ----------------------------------------------------------------------------- Y-up -> Z-up
def test_yup_zup_points_basis() -> None:
    np.testing.assert_array_equal(m.yup_to_zup_points([1, 0, 0]), [1, 0, 0])
    np.testing.assert_array_equal(m.yup_to_zup_points([0, 1, 0]), [0, 0, 1])  # up -> up
    np.testing.assert_array_equal(m.yup_to_zup_points([0, 0, 1]), [0, -1, 0])  # toward viewer -> -Y
    p = RNG.normal(size=(20, 3))
    np.testing.assert_allclose(m.zup_to_yup_points(m.yup_to_zup_points(p)), p, atol=1e-15)
    np.testing.assert_allclose(m.yup_to_zup_points(p), p @ m.YUP_TO_ZUP_MATRIX.T, atol=1e-15)


def test_yup_zup_handedness_preserved() -> None:
    C = m.YUP_TO_ZUP_MATRIX
    assert abs(np.linalg.det(C) - 1.0) < 1e-12
    a, b = RNG.normal(size=3), RNG.normal(size=3)
    cross_then_convert = m.yup_to_zup_points(np.cross(a, b))
    convert_then_cross = np.cross(m.yup_to_zup_points(a), m.yup_to_zup_points(b))
    np.testing.assert_allclose(cross_then_convert, convert_then_cross, atol=1e-12)
    # converted basis stays right-handed
    ex, ey, ez = (m.yup_to_zup_points(e) for e in np.eye(3))
    np.testing.assert_allclose(np.cross(ex, ey), ez, atol=1e-12)
    np.testing.assert_allclose(m.quat_to_matrix(m.YUP_TO_ZUP_QUAT), C, atol=1e-12)


def test_yup_zup_rotations() -> None:
    q = rand_quats(100)
    qz = m.yup_to_zup_quat(q)
    assert same_rotation(m.zup_to_yup_quat(qz), q)
    p = RNG.normal(size=(100, 3))
    # rotating in Y-up then converting == converting then rotating by the converted quaternion
    np.testing.assert_allclose(
        m.yup_to_zup_points(m.quat_rotate(q, p)),
        m.quat_rotate(qz, m.yup_to_zup_points(p)),
        atol=1e-9,
    )
    # the rotation matrix change of basis agrees with the quaternion one
    R = m.quat_to_matrix(q)
    np.testing.assert_allclose(m.yup_to_zup_rotmat(R), m.quat_to_matrix(qz), atol=1e-9)
    np.testing.assert_allclose(m.zup_to_yup_rotmat(m.yup_to_zup_rotmat(R)), R, atol=1e-12)
    # a yaw about the Y-up axis is a yaw about Z in Z-up
    qy = m.quat_from_axis_angle([0, 1, 0], 0.6)
    np.testing.assert_allclose(m.yup_to_zup_quat(qy), m.quat_from_yaw(0.6), atol=1e-12)
    # identity maps to identity
    np.testing.assert_allclose(m.yup_to_zup_quat(m.quat_identity()), [1, 0, 0, 0], atol=1e-12)
    # world-only variant composes with the conversion
    qw = m.yup_to_zup_quat_world_only(q)
    np.testing.assert_allclose(
        m.quat_rotate(qw, p), m.yup_to_zup_points(m.quat_rotate(q, p)), atol=1e-9
    )


def test_yup_zup_transforms() -> None:
    q = rand_quats(10)
    pos = RNG.normal(size=(10, 3))
    T = m.transform_compose(pos, q)
    Tz = m.yup_to_zup_transform(T)
    pz, qz = m.transform_decompose(Tz)
    np.testing.assert_allclose(pz, m.yup_to_zup_points(pos), atol=1e-12)
    assert same_rotation(qz, m.yup_to_zup_quat(q))
    np.testing.assert_allclose(m.zup_to_yup_transform(Tz), T, atol=1e-12)
    np.testing.assert_allclose(Tz[..., 3, :], np.broadcast_to([0, 0, 0, 1], (10, 4)), atol=1e-12)


def test_mat4_column_major() -> None:
    T = m.transform_compose([1.0, 2.0, 3.0], m.quat_from_euler([0.1, 0.2, 0.3]))
    flat = m.mat4_to_column_major(T)
    assert flat.shape == (16,)
    # translation lives in elements 12..14 of a column-major matrix
    np.testing.assert_allclose(flat[12:15], [1, 2, 3])
    np.testing.assert_allclose(flat[3], 0.0)
    np.testing.assert_allclose(m.mat4_from_column_major(flat), T)
    batch = np.stack([flat, flat])
    assert m.mat4_from_column_major(batch).shape == (2, 4, 4)
    np.testing.assert_allclose(m.mat4_to_column_major(m.mat4_from_column_major(batch)), batch)
    with pytest.raises(ValueError):
        m.mat4_from_column_major(np.zeros(15))


def test_transform_compose_decompose_inverse() -> None:
    q = rand_quats(20)
    pos = RNG.normal(size=(20, 3))
    T = m.transform_compose(pos, q)
    p2, q2 = m.transform_decompose(T)
    np.testing.assert_allclose(p2, pos, atol=1e-12)
    assert same_rotation(q2, q)
    inv = m.transform_inverse(T)
    np.testing.assert_allclose(T @ inv, np.broadcast_to(np.eye(4), T.shape), atol=1e-12)
    np.testing.assert_allclose(inv @ T, np.broadcast_to(np.eye(4), T.shape), atol=1e-12)
    # broadcasting: single position, many quaternions
    assert m.transform_compose([0, 0, 0], q).shape == (20, 4, 4)
