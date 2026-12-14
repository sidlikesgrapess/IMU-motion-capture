"""Unit tests of the solver modules (drift, contacts, root KF, chain) and a short pipeline run."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from solver_helpers import evaluate_sim, run_frames, truth_calibration

from mocap import math3d
from mocap.chain import ChainSolver
from mocap.config import Config
from mocap.contacts import PIN_BALL, ContactDetector, FootFeatures, window_features
from mocap.drift import DriftEstimator, PhoneYaw, far_side, path_edges
from mocap.pipeline import fk_relative
from mocap.root_kf import RootKF
from mocap.sim import load_sim_params, simulate
from mocap.skeleton import BONE, SEG, Skeleton
from mocap.types import N_SEG

DT = 0.01
CFG = Config.load()
ID15 = math3d.quat_identity((N_SEG,))
ALL = np.ones(N_SEG, dtype=bool)
NONE = np.zeros(N_SEG, dtype=bool)


def fast_drift(**kw: float) -> DriftEstimator:
    c = dataclasses.replace(CFG.solver.drift, max_correction_rate_deg_s=1000.0, **kw)
    return DriftEstimator(c, DT)


# ------------------------------------------------------------------------------------- drift
def test_path_edges_and_far_side_are_consistent() -> None:
    root, foot = SEG["chest"], SEG["L_foot"]
    edges = [e for e, _ in path_edges(root, foot)]
    assert edges == [SEG["chest"], SEG["L_thigh"], SEG["L_shin"], SEG["L_foot"]]
    # walking up from the chest crosses the chest edge against its direction
    assert path_edges(root, foot)[0][1] == -1.0
    assert far_side(root, SEG["L_shin"]) == {SEG["L_shin"], SEG["L_foot"]}


def test_disabled_drift_is_identity() -> None:
    d = DriftEstimator(dataclasses.replace(CFG.solver.drift, enabled=False), DT)
    out = d.update(ID15, np.zeros((N_SEG, 3)), ALL, NONE)
    np.testing.assert_array_equal(out, ID15)


def test_phone_yaw_anchors_its_segment_and_rejects_outliers() -> None:
    d = fast_drift(phone_yaw_tau_s=0.2)
    chest = SEG["chest"]
    phone = PhoneYaw(1, chest, math3d.quat_from_yaw(0.2), True)
    for _ in range(300):
        d.update(ID15, np.zeros((N_SEG, 3)), ALL, NONE, [phone])
    assert d.root == chest
    assert d.psi[chest] == pytest.approx(0.2, abs=1e-3)
    far = PhoneYaw(1, chest, math3d.quat_from_yaw(0.2 + math.radians(60)), True)
    d.update(ID15, np.zeros((N_SEG, 3)), ALL, NONE, [far])
    assert d.stats.n_phone_outliers == 1
    assert d.psi[chest] == pytest.approx(0.2, abs=1e-3)


def test_hinge_removes_knee_yaw_error() -> None:
    d = fast_drift(hinge_tau_s=0.2)
    shin, foot = SEG["L_shin"], SEG["L_foot"]
    q0 = ID15.copy()
    bent = math3d.quat_multiply(
        math3d.quat_from_yaw(math.radians(10)), math3d.quat_from_rotvec([1.0, 0, 0])
    )
    q0[shin] = q0[foot] = bent  # knee flexed ~57 deg about a hinge axis yawed by 10 deg
    omega = np.zeros((N_SEG, 3))
    omega[shin] = omega[foot] = [1.0, 0.0, 0.0]
    for _ in range(500):
        d.update(q0, omega, ALL, NONE)
    assert math.degrees(d.edge[shin]) == pytest.approx(-10.0, abs=0.3)
    # nothing changes while the leg is at rest
    d2 = fast_drift(hinge_tau_s=0.2)
    rest = NONE.copy()
    rest[shin] = True
    d2.update(q0, omega, ALL, rest)
    assert d2.edge[shin] == 0.0


# ----------------------------------------------------------------------------------- contacts
QUIET = FootFeatures(0.1, 0.2, 0.0, 0.0)
MOVING = FootFeatures(3.0, 8.0, 0.02, 0.0)


def test_contact_hysteresis_support_and_flight() -> None:
    c = ContactDetector(CFG.solver.contacts, DT)
    s = c.update(0, (QUIET, QUIET), False)
    assert s.stance.all() and s.onset.all()
    for _ in range(20):
        s = c.update(0, (MOVING, QUIET), False)
    assert list(s.stance) == [False, True]
    # both feet look like swing: the foot that was in stance keeps supporting
    s = c.update(0, (MOVING, MOVING), False)
    assert list(s.stance) == [False, True]
    s = c.update(0, (MOVING, MOVING), True)
    assert not s.stance.any() and s.flight
    s = c.update(0, (MOVING, MOVING), False)  # landing: low feet land at once
    assert s.stance.all() and c.n_flights == 1
    assert (s.pin == PIN_BALL).all()


def test_window_features() -> None:
    g = CFG.solver.root_kf.gravity_ms2
    gyr = np.tile([0.0, 0.0, 2.0], (5, 1))
    acc = np.tile([0.0, 0.0, g + 1.0], (5, 1))
    assert window_features(gyr, acc, g) == pytest.approx((2.0, 1.0))


# ------------------------------------------------------------------------------------ root KF
def new_kf() -> RootKF:
    kf = RootKF(CFG.solver.root_kf, DT, CFG.solver.tick_hz)
    kf.reset(np.array([0.0, 0.0, 1.0]))
    return kf


def test_stance_pin_holds_root_against_accel_bias() -> None:
    kf = new_kf()
    rel = np.array([0.0, 0.0, -1.0])
    kf.place_pin(0, rel, PIN_BALL, True, False)
    for _ in range(100):
        kf.predict(np.array([1.0, 0.0, 0.0]))  # 0.5 m after 1 s without the pin
        kf.update_stance(0, rel, np.zeros(3))
    assert np.linalg.norm(kf.pos - [0.0, 0.0, 1.0]) < 0.01


def test_ground_snap_and_steps() -> None:
    kf = new_kf()
    kf.place_pin(0, [0.0, 0.0, -0.95], PIN_BALL, True, False)  # 5 cm above ground: snapped
    assert kf.pins[0].pos[2] == 0.0
    kf.place_pin(1, [0.0, 0.0, -0.8], PIN_BALL, True, False)  # step without phone: held
    assert kf.ground_z == 0.0
    kf.place_pin(1, [0.0, 0.0, -0.8], PIN_BALL, True, True)  # with a recent phone: a stair
    assert kf.ground_z == pytest.approx(0.2)


def test_phone_soft_gate_moves_pins_and_hard_gate_resets() -> None:
    kf = new_kf()
    rel = np.array([0.0, 0.0, -1.0])
    kf.place_pin(0, rel, PIN_BALL, True, False)
    for _ in range(10):
        kf.predict(None)
        kf.update_stance(0, rel, np.zeros(3))
    before, pin_before = kf.pos, kf.pins[0].pos.copy()
    assert kf.update_phone(np.array([0.2, 0.0, 1.0]), 0.02, "p")
    assert kf.innov["p"].n_soft_gated == 1
    shift = kf.pos - before
    np.testing.assert_allclose(kf.pins[0].pos - pin_before, [shift[0], shift[1], 0.0])
    far = np.array([5.0, 0.0, 1.0])
    used = [
        kf.update_phone(far, 0.02, "p")
        for _ in range(round(CFG.solver.root_kf.phone_gate_reset_s / DT))
    ]
    assert not any(used[:-1]) and used[-1]
    np.testing.assert_allclose(kf.pos, far)


# -------------------------------------------------------------------------------------- chain
def test_chain_uses_residual_change_since_stance() -> None:
    ch = ChainSolver(CFG.solver.chain)
    skel = Skeleton.from_config(CFG.body)
    pos_rel = fk_relative(skel, ID15)
    chest = SEG["chest"]
    origin = np.array([0.0, 0.0, 1.3])
    pin_rel = pos_rel[BONE["L_foot"]]
    pin_w = origin + pin_rel  # any fixed pin
    assert ch.solve(chest, origin, pos_rel, 0, pin_w, pin_rel, 0.0) is None  # too young
    assert ch.solve(chest, origin, pos_rel, 0, pin_w, pin_rel, 1.0) is None  # reference
    x = np.array([1.0, 0.0, 0.0])
    assert ch.solve(chest, origin, pos_rel, 0, pin_w + 0.002 * x, pin_rel, 1.0) is None  # noise
    corr = ch.solve(chest, origin, pos_rel, 0, pin_w + 0.05 * x, pin_rel, 1.0)
    assert corr is not None and corr.residual_m == pytest.approx(0.05)
    lim = math.radians(CFG.solver.chain.max_yaw_correction_deg)
    assert corr.edge_yaw and all(abs(v) <= lim for v in corr.edge_yaw.values())


# ----------------------------------------------------------------------------------- pipeline
def test_fk_relative_matches_skeleton_fk() -> None:
    skel = Skeleton.from_config(CFG.body)
    q = math3d.quat_normalize(np.random.default_rng(3).normal(size=(N_SEG, 4)))
    np.testing.assert_array_equal(fk_relative(skel, q), skel.fk(np.zeros(3), q))


@pytest.fixture(scope="module")
def short_jump():
    sp = load_sim_params(overrides={"jump": {"count": 1}})
    return simulate(CFG, "jump", "android,ios", seed=5, params=sp, with_calibration=False)


def test_short_jump_with_truth_calibration(short_jump) -> None:
    fa, _ = run_frames(short_jump.records, CFG, truth_calibration(short_jump, CFG))
    m = evaluate_sim(fa, short_jump, CFG)
    assert m["orientation_rms_deg"] < 2.0
    assert m["root_rms_m"] < 0.02
    assert m["airtime_err_max_s"] < 0.02
    assert m["contact_events"]["fp"] == 0 and m["contact_events"]["fn"] == 0


def test_replay_is_bit_identical(short_jump) -> None:
    recs = short_jump.records[: len(short_jump.records) // 3]
    cal = truth_calibration(short_jump, CFG)
    a, _ = run_frames(recs, CFG, cal)
    b, _ = run_frames(recs, CFG, cal)
    assert len(a) > 0
    np.testing.assert_array_equal(a.root, b.root)
    np.testing.assert_array_equal(a.quat, b.quat)
    for k, v in a.stats.items():
        np.testing.assert_array_equal(v, b.stats[k], err_msg=k)
