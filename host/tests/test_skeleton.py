"""Skeleton geometry and FK (SPEC 9.4)."""

from __future__ import annotations

import numpy as np
import pytest

from mocap import math3d
from mocap import skeleton as S
from mocap.config import BodyGeometryConfig, Config
from mocap.types import N_SEG, SEGMENTS


@pytest.fixture(scope="module")
def cfg() -> Config:
    return Config.load()


@pytest.fixture(scope="module")
def skel(cfg: Config) -> S.Skeleton:
    return S.Skeleton.from_config(cfg.body)


def random_quats(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    return math3d.quat_normalize(rng.normal(size=(*shape, 4)))


def test_hierarchy_tables_are_consistent() -> None:
    assert len(S.BONES) == len(S.BONE_PARENTS) == len(S.BONE_SOURCES) == S.N_BONES
    for b, p in enumerate(S.BONE_PARENTS):
        assert p < b  # topological order
    assert S.BONE_PARENTS[0] == -1
    for s, p in enumerate(S.SEGMENT_PARENT):
        assert p < s
    assert set(S.UNITY_BONE_NAMES) == set(S.BONES)
    assert set(S.BVH_BONE_NAMES) == set(S.BONES)
    assert len(set(S.UNITY_BONE_NAMES.values())) == S.N_BONES
    assert len(set(S.BVH_BONE_NAMES.values())) == S.N_BONES
    assert all(S.BONES[S.SEGMENT_ORIGIN_BONE[i]] == SEGMENTS[i] for i in range(N_SEG))
    kinds = {b: src.kind for b, src in zip(S.BONES, S.BONE_SOURCES, strict=True)}
    assert kinds["spine"] == kinds["neck"] == "slerp"
    assert kinds["L_shoulder"] == kinds["R_toe"] == "rigid"
    assert kinds["L_forearm"] == "segment"


def test_n_pose_heights(skel: S.Skeleton, cfg: Config) -> None:
    p = skel.rest_positions()
    H = cfg.body.height_m
    r = cfg.body.ratios
    assert p[S.POINT["pelvis"], 2] == pytest.approx(skel.root_height)
    assert skel.root_height == pytest.approx(H * (r["ankle_height"] + r["shin"] + r["thigh"]))
    assert p[S.POINT["head_end"], 2] == pytest.approx(
        H * (r["ankle_height"] + r["shin"] + r["thigh"] + r["torso"] + r["neck"] + r["head"])
    )
    assert p[S.POINT["L_foot"], 2] == pytest.approx(H * r["ankle_height"])
    assert p[S.POINT["L_toe"], 2] == pytest.approx(0.0, abs=1e-12)
    assert p[S.POINT["L_toe_end"], 2] == pytest.approx(0.0, abs=1e-12)
    # facing -Y: toes in front of the ankles; left is +X
    assert p[S.POINT["L_toe_end"], 1] < p[S.POINT["L_foot"], 1]
    assert p[S.POINT["L_thigh"], 0] > 0 > p[S.POINT["R_thigh"], 0]
    assert p[S.POINT["L_thigh"], 0] - p[S.POINT["R_thigh"], 0] == pytest.approx(H * r["hip_width"])
    assert p[S.POINT["L_upperarm"], 0] - p[S.POINT["R_upperarm"], 0] == pytest.approx(
        H * r["shoulder_width"]
    )


def test_n_pose_left_right_symmetry(skel: S.Skeleton) -> None:
    p = skel.rest_positions()
    for name in S.POINTS:
        if name.startswith("L_"):
            q = p[S.POINT["R_" + name[2:]]]
            np.testing.assert_allclose(p[S.POINT[name]], q * np.array([-1, 1, 1]), atol=1e-12)
        elif not name.startswith("R_"):
            assert p[S.POINT[name], 0] == pytest.approx(0.0, abs=1e-12)


def test_bone_lengths_preserved_under_random_rotations(skel: S.Skeleton) -> None:
    rng = np.random.default_rng(3)
    q = random_quats(rng, (50, N_SEG))
    root = rng.normal(size=(50, 3))
    p = skel.fk(root, q)
    for b in range(1, S.N_BONES):
        d = np.linalg.norm(p[:, b] - p[:, S.BONE_PARENTS[b]], axis=1)
        np.testing.assert_allclose(d, np.linalg.norm(skel.offsets[b]), atol=1e-12)
    for e, par in enumerate(S.END_SITE_PARENT):
        d = np.linalg.norm(p[:, S.N_BONES + e] - p[:, par], axis=1)
        np.testing.assert_allclose(d, np.linalg.norm(skel.end_offsets[e]), atol=1e-12)
    np.testing.assert_allclose(p[:, 0], root)


def test_fk_rigid_body_motion(skel: S.Skeleton) -> None:
    """Rotating every segment by the same R about the root rotates the whole rest pose."""
    rng = np.random.default_rng(4)
    R = math3d.quat_normalize(rng.normal(size=4))
    rest = skel.rest_positions()
    root = skel.nominal_root_pos
    p = skel.fk(root, np.tile(R, (N_SEG, 1)))
    np.testing.assert_allclose(p, root + math3d.quat_rotate(R, rest - root), atol=1e-12)


def test_spine_and_neck_are_slerped(skel: S.Skeleton) -> None:
    q = math3d.quat_identity((N_SEG,))
    q[S.SEG["chest"]] = math3d.quat_from_axis_angle([1, 0, 0], 0.8)
    qb = skel.bone_quats(q)
    assert np.degrees(math3d.quat_angle(qb[S.BONE["spine"]], math3d.quat_identity())) == (
        pytest.approx(np.degrees(0.4))
    )
    assert np.degrees(math3d.quat_angle(qb[S.BONE["neck"]], math3d.quat_identity())) == (
        pytest.approx(np.degrees(0.4))
    )
    np.testing.assert_allclose(qb[S.BONE["L_shoulder"]], q[S.SEG["chest"]])


def test_fill_missing_inherits_parent() -> None:
    rng = np.random.default_rng(5)
    q = random_quats(rng, (N_SEG,))
    valid = np.ones(N_SEG, dtype=bool)
    valid[[S.SEG["L_forearm"], S.SEG["L_hand"], S.SEG["pelvis"]]] = False
    f = S.fill_missing(q, valid)
    np.testing.assert_allclose(f[S.SEG["L_forearm"]], q[S.SEG["L_upperarm"]])
    np.testing.assert_allclose(f[S.SEG["L_hand"]], q[S.SEG["L_upperarm"]])
    np.testing.assert_allclose(f[S.SEG["pelvis"]], q[S.SEG["chest"]])
    np.testing.assert_allclose(f[S.SEG["R_hand"]], q[S.SEG["R_hand"]])
    none = S.fill_missing(q, np.zeros(N_SEG, dtype=bool))
    np.testing.assert_allclose(none, math3d.quat_identity((N_SEG,)))
    # vectorised over time with a time-varying mask
    qt = random_quats(rng, (7, N_SEG))
    vt = rng.random((7, N_SEG)) > 0.3
    ft = S.fill_missing(qt, vt)
    for k in range(7):
        np.testing.assert_allclose(ft[k], S.fill_missing(qt[k], vt[k]))


def test_local_world_round_trip(skel: S.Skeleton) -> None:
    rng = np.random.default_rng(6)
    q = random_quats(rng, (11, N_SEG))
    world = skel.bone_quats(q)
    local = S.local_rotations(world, S.BONE_PARENTS)
    for i, p in enumerate(S.BONE_PARENTS):
        back = world[:, i] if p < 0 else math3d.quat_multiply(world[:, p], local[:, i])
        assert np.all(np.degrees(math3d.quat_angle(back, world[:, i])) < 1e-9)
    rest_local = S.local_rotations(skel.bone_quats(math3d.quat_identity((N_SEG,))), S.BONE_PARENTS)
    np.testing.assert_allclose(rest_local, math3d.quat_identity((S.N_BONES,)), atol=1e-12)
    seg_local = S.local_rotations(q, S.SEGMENT_PARENT)
    np.testing.assert_allclose(seg_local[:, 0], q[:, 0])


def test_lever_arm_and_point_world(skel: S.Skeleton) -> None:
    rng = np.random.default_rng(7)
    q = random_quats(rng, (20, N_SEG))
    root = rng.normal(size=(20, 3))
    local = np.array([0.0, -0.12, 0.25])
    p = skel.point_world(root, q, "chest", local)
    lever = skel.lever_arm_to_pelvis(q, "chest", local)
    np.testing.assert_allclose(p + lever, root, atol=1e-12)
    # at rest the chest origin is the chest joint
    p0 = skel.point_world(
        skel.nominal_root_pos, math3d.quat_identity((N_SEG,)), "chest", np.zeros(3)
    )
    np.testing.assert_allclose(p0, skel.rest_positions()[S.POINT["chest"]])


def test_foot_contact_points(skel: S.Skeleton) -> None:
    fp = skel.foot_contact_points(skel.nominal_root_pos, math3d.quat_identity((N_SEG,)))
    assert fp.shape == (2, 3, 3)
    np.testing.assert_allclose(fp[..., 2], 0.0, atol=1e-12)
    heel, ball, toe = fp[0]
    assert heel[1] > ball[1] > toe[1]  # heel behind (+Y), toe in front
    np.testing.assert_allclose(fp[1, :, 0], -fp[0, :, 0])
    np.testing.assert_allclose(ball, skel.rest_positions()[S.POINT["L_toe"]], atol=1e-12)


def test_overrides_and_geometry() -> None:
    cfg = Config.load(overrides={"body": {"bone_length_overrides": {"thigh": 0.50}}})
    sk = S.Skeleton.from_config(cfg.body)
    assert sk.lengths["thigh"] == 0.50
    p = sk.rest_positions()
    assert np.linalg.norm(p[S.POINT["L_shin"]] - p[S.POINT["L_thigh"]]) == pytest.approx(0.50)
    sk2 = S.Skeleton.from_height(2.0, cfg.body.ratios, geometry=BodyGeometryConfig())
    assert sk2.rest_positions()[S.POINT["head_end"], 2] == pytest.approx(2.0)


def test_flexion_angle() -> None:
    q = math3d.quat_identity((5, N_SEG))
    ang = np.radians([0, 30, 60, 90, 120])
    ua = math3d.quat_from_axis_angle([1, 0, 0], -0.3)
    q[:, S.SEG["L_upperarm"]] = ua
    q[:, S.SEG["L_forearm"]] = math3d.quat_multiply(
        ua, math3d.quat_from_axis_angle([1, 0, 0], -ang)
    )
    np.testing.assert_allclose(S.flexion_angle(q, "L_upperarm", "L_forearm"), ang, atol=1e-7)
