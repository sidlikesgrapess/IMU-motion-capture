"""Calibration (SPEC 9.3) incl. the M5 acceptance on simulated data."""

from __future__ import annotations

import math

import numpy as np
import pytest

from mocap import calibration as C
from mocap import math3d
from mocap import protocol as P
from mocap.config import Config
from mocap.sim import load_sim_params, simulate
from mocap.sim.session import SimResult, write_log
from mocap.skeleton import Skeleton, flexion_angle
from mocap.types import N_SEG, SEGMENTS, ImuSample

M5_RMS_LIMIT_DEG = 3.0
M5_ELBOW_LIMIT_DEG = 5.0
B_ANGLE = math.radians(35.0)
C_ANGLE = math.radians(30.0)
N_SAMPLES = 60


@pytest.fixture(scope="module")
def cfg() -> Config:
    return Config.load()


# =========================================================================== synthetic
def _pose_seg(cfg: Config, pose: str, seg: str) -> np.ndarray:
    poses = cfg.solver.calibration.heading.poses
    sign = poses[pose].axis_sign.get(seg) if pose in poses else None
    if sign is None:
        return math3d.quat_identity()
    ang = B_ANGLE if pose == "B" else C_ANGLE
    return math3d.quat_from_axis_angle([sign * 1.0, 0, 0], ang)


def _synthetic(
    cfg: Config, rng: np.random.Generator, noise_deg: float = 0.05, seq: str = "NBNCN"
) -> tuple[list[C.PoseCapture], np.ndarray, np.ndarray]:
    q_off = math3d.quat_normalize(rng.normal(size=(N_SEG, 4)))
    h = math3d.quat_from_yaw(rng.uniform(-np.pi, np.pi, N_SEG))
    caps = []
    t = 0
    counts: dict[str, int] = {}
    for pose in seq:
        quats, gyros, times = {}, {}, {}
        for i, seg in enumerate(SEGMENTS):
            q_seg = _pose_seg(cfg, pose, seg)
            q_s = math3d.quat_multiply(
                math3d.quat_multiply(math3d.quat_conjugate(h[i]), q_seg),
                math3d.quat_conjugate(q_off[i]),
            )
            rv = rng.normal(0, math.radians(noise_deg), (N_SAMPLES, 3))
            quats[i] = math3d.quat_multiply(math3d.quat_from_rotvec(rv), q_s)
            gyros[i] = rng.normal(0, 0.005, (N_SAMPLES, 3))
            times[i] = t + 10_000 * np.arange(N_SAMPLES)
        idx = counts.get(pose, 0)
        counts[pose] = idx + 1
        caps.append(C.PoseCapture(pose, t, t + 10_000 * N_SAMPLES, quats, times, gyros, index=idx))
        t += 10_000_000
    return caps, q_off, h


def test_heading_from_delta_recovers_yaw() -> None:
    rng = np.random.default_rng(1)
    for sign in (1, -1):
        h_true = math3d.quat_from_yaw(rng.uniform(-np.pi, np.pi))
        q_n = math3d.quat_normalize(rng.normal(size=4))  # sensor -> Wi with q_seg = I, q_off random
        q_off = math3d.quat_conjugate(math3d.quat_multiply(h_true, q_n))
        q_seg_b = math3d.quat_from_axis_angle([sign, 0, 0], 0.5)
        q_b = math3d.quat_multiply(
            math3d.quat_multiply(math3d.quat_conjugate(h_true), q_seg_b),
            math3d.quat_conjugate(q_off),
        )
        h, rot, tilt, rh = C.heading_from_delta(q_n, q_b, sign)
        assert math3d.quat_angle(h, h_true) < 1e-9
        assert rot == pytest.approx(math.degrees(0.5))
        assert tilt == pytest.approx(0.0, abs=1e-6)
        assert rh == pytest.approx(rot)


def test_solve_synthetic_exact(cfg: Config) -> None:
    rng = np.random.default_rng(2)
    caps, q_off, h = _synthetic(cfg, rng)
    cal = C.solve_calibration(caps, cfg)
    assert cal.valid.all(), cal.report()
    for i in range(N_SEG):
        assert np.degrees(math3d.quat_angle(cal.nodes[i].q_off, q_off[i])) < 0.1
        assert np.degrees(math3d.quat_angle(cal.nodes[i].h, h[i])) < 0.1
        expected = "C" if SEGMENTS[i].endswith("foot") else "B"
        assert cal.nodes[i].heading_pose == expected
        assert cal.nodes[i].axis_tilt_deg < 1.0
        assert cal.nodes[i].still_std_deg < 0.2
    # apply: the calibration poses come out as designed
    for cap in caps:
        qn = np.array([math3d.quat_average(cap.quats[i]) for i in range(N_SEG)])
        q_seg = C.apply(cal, qn)
        for i, seg in enumerate(SEGMENTS):
            assert np.degrees(math3d.quat_angle(q_seg[i], _pose_seg(cfg, cap.pose, seg))) < 0.2


def test_apply_formula_with_drift(cfg: Config) -> None:
    rng = np.random.default_rng(3)
    caps, _, _ = _synthetic(cfg, rng)
    cal = C.solve_calibration(caps, cfg)
    q = math3d.quat_normalize(rng.normal(size=(4, N_SEG, 4)))
    d = math3d.quat_from_yaw(rng.normal(size=(4, N_SEG)))
    out = C.apply(cal, q, d)
    i = 5
    ref = math3d.quat_multiply(
        d[2, i], math3d.quat_multiply(math3d.quat_multiply(cal.h[i], q[2, i]), cal.q_off[i])
    )
    assert math3d.quat_angle(out[2, i], ref) < 1e-9


def test_bad_captures_are_detected(cfg: Config) -> None:
    rng = np.random.default_rng(4)
    caps, _, _ = _synthetic(cfg, rng)
    # node 7 moves during every N capture
    for cap in caps:
        if cap.pose == "N":
            rv = rng.normal(0, math.radians(8.0), (N_SAMPLES, 3))
            cap.quats[7] = math3d.quat_multiply(math3d.quat_from_rotvec(rv), cap.quats[7])
    # node 3 barely rotates in B (5 deg): copy N orientation with a small rotation
    for cap in caps:
        if cap.pose == "B":
            n_cap = caps[0]
            cap.quats[3] = math3d.quat_multiply(
                n_cap.quats[3], math3d.quat_from_axis_angle([1, 0, 0], math.radians(5.0))
            )
    # node 12 missing everywhere
    for cap in caps:
        cap.quats.pop(12, None)
    cal = C.solve_calibration(caps, cfg)
    assert not cal.nodes[7].ok and "not still" in cal.nodes[7].warnings[0]
    assert not cal.nodes[3].ok and any("too little rotation" in w for w in cal.nodes[3].warnings)
    assert not cal.nodes[12].ok and "no data" in cal.nodes[12].warnings[0]
    assert cal.valid.sum() == N_SEG - 3
    assert "uncalibrated nodes" in cal.warnings[0]
    assert "NO" in cal.report()
    with pytest.raises(C.CalibrationError):
        C.solve_calibration([c for c in caps if c.pose != "N"], cfg)


def test_gyro_motion_marks_not_still(cfg: Config) -> None:
    rng = np.random.default_rng(5)
    caps, _, _ = _synthetic(cfg, rng)
    for cap in caps:
        if cap.pose == "N":
            cap.gyros[2] = np.full((N_SAMPLES, 3), 1.0)
    cal = C.solve_calibration(caps, cfg)
    assert not cal.nodes[2].ok


def test_robust_mean_rejects_outliers() -> None:
    rng = np.random.default_rng(6)
    q0 = math3d.quat_normalize(rng.normal(size=4))
    q = np.tile(q0, (100, 1))
    q[:5] = math3d.quat_multiply(math3d.quat_from_axis_angle([0, 0, 1], 0.5), q0)
    mean, rms, n = C.robust_quat_mean(q, 4.0, 0.5)
    assert n == 95
    assert math3d.quat_angle(mean, q0) < 1e-9
    assert rms < 1e-6


def test_save_load_round_trip(cfg: Config, tmp_path) -> None:  # type: ignore[no-untyped-def]
    rng = np.random.default_rng(7)
    caps, _, _ = _synthetic(cfg, rng)
    cal = C.solve_calibration(caps, cfg)
    cal.phones[1] = C.PhoneCalibration(
        "oneplus11",
        1,
        "chest",
        True,
        math3d.quat_from_yaw(0.3),
        np.array([1.0, 2.0, 0.1]),
        math3d.quat_identity(),
        np.zeros(3),
    )
    path = tmp_path / "calib.json"
    cal.save(path)
    back = C.Calibration.load(path)
    np.testing.assert_allclose(back.q_off, cal.q_off)
    np.testing.assert_allclose(back.h, cal.h)
    assert back.valid.tolist() == cal.valid.tolist()
    assert back.bone_lengths == cal.bone_lengths
    assert back.phones[1].yaw_deg == pytest.approx(math.degrees(0.3))
    assert back.nodes[4].heading_pose == cal.nodes[4].heading_pose
    with pytest.raises(C.CalibrationError):
        C.Calibration.from_dict({"format": "x"})
    d = cal.to_dict()
    del d["nodes"][0]["q_off"]
    with pytest.raises(C.CalibrationError, match="q_off"):
        C.Calibration.from_dict(d)


def test_calib_event_schema() -> None:
    ev = C.make_calib_event("N", 100, 3_000_100, 0)
    assert ev == {
        "event": "calib_pose",
        "version": 1,
        "pose": "N",
        "t0_us": 100,
        "t1_us": 3_000_100,
        "index": 0,
    }
    assert C.validate_calib_event(ev) == C.CalibPoseEvent("N", 100, 3_000_100, 0)
    for bad in (
        {"event": "calib_pose", "pose": "N", "t0_us": 5, "t1_us": 5},
        {"event": "calib_pose", "pose": "", "t0_us": 1, "t1_us": 5},
        {"event": "calib_pose", "pose": "N", "t0_us": "x", "t1_us": 5},
        {"event": "calib_pose", "pose": "N", "t0_us": 1, "t1_us": 5, "version": 9},
        {"event": "other"},
    ):
        with pytest.raises(C.CalibrationError):
            C.validate_calib_event(bad)


def test_pivot_fit_exact() -> None:
    rng = np.random.default_rng(8)
    q = math3d.quat_normalize(rng.normal(size=(40, 4)))
    c = np.array([0.3, -1.0, 1.2])
    pl = np.array([0.0, -0.4, 0.12])
    p = c + math3d.quat_rotate(q, pl)
    c2, pl2, rms = C.pivot_fit(p, q)
    np.testing.assert_allclose(c2, c, atol=1e-9)
    np.testing.assert_allclose(pl2, pl, atol=1e-9)
    assert rms < 1e-9


def test_phone_device_quat_inverts_protocol_conversion() -> None:
    """A device pose sent in the Y-up wire world comes back in the original device axes, both
    directly from the protocol conversion (world-only rule, SPEC 9.1) and through the (now
    identity) ``phone_device_quat``."""
    rng = np.random.default_rng(9)
    q_dev = math3d.quat_normalize(rng.normal(size=4))  # device -> AR world (Z-up)
    p = np.array([0.4, -1.2, 1.3])
    R_yup = math3d.YUP_TO_ZUP_MATRIX.T @ math3d.quat_to_matrix(q_dev)
    T = np.eye(4)
    T[:3, :3] = R_yup
    T[:3, 3] = math3d.zup_to_yup_points(p)
    frame = P.PhoneFrame(
        P.DEVICE_ANDROID, 0, 1.0, math3d.mat4_to_column_major(T).astype(np.float32)
    )
    s = P.phone_frame_to_phone_sample(frame, 0)
    np.testing.assert_allclose(s.pos, p, atol=1e-6)
    assert np.degrees(math3d.quat_angle(s.quat, q_dev)) < 1e-4
    assert np.degrees(math3d.quat_angle(C.phone_device_quat(s.quat), q_dev)) < 1e-4


# =========================================================================== M5 on simulated data
def _node_errors(res: SimResult, cal: C.Calibration) -> tuple[np.ndarray, np.ndarray]:
    """Per-sample angle errors (deg) of all calibrated segments and left/right elbow flexion
    errors, using the node records (all instants) and the ground truth at the same instants."""
    q_nodes = res.nodes.q.transpose(1, 0, 2)  # (n, 15, 4)
    q_seg = C.apply(cal, q_nodes)
    gt = res.truth["seg_quat"]
    assert gt.shape == q_seg.shape
    err = np.degrees(math3d.quat_angle(q_seg, gt))
    flex = np.degrees(
        np.stack(
            [
                flexion_angle(q_seg, "L_upperarm", "L_forearm"),
                flexion_angle(q_seg, "R_upperarm", "R_forearm"),
            ],
            axis=1,
        )
    )
    return err, np.abs(flex - res.truth["elbow_flexion_deg"])


def _imu_samples(res: SimResult) -> list[ImuSample]:
    t_host = np.rint(res.rx_to_host(res.nodes.instants_rx.astype(np.float64))).astype(np.int64)
    out = []
    for i in range(N_SEG):
        for k in range(len(t_host)):
            out.append(
                ImuSample(
                    i,
                    int(res.nodes.seq[k]),
                    int(t_host[k]),
                    res.nodes.q[i, k],
                    res.nodes.acc[i, k],
                    res.nodes.gyr[i, k],
                    int(res.nodes.flags[i, k]),
                    4.0,
                    25,
                    -50,
                )
            )
    return out


@pytest.fixture(scope="module", params=["clean", "noisy"])
def m5_session(
    request: pytest.FixtureRequest, cfg: Config, tmp_path_factory: pytest.TempPathFactory
) -> tuple[str, SimResult, C.Calibration]:
    clean = request.param == "clean"
    res = simulate(
        cfg, "elbow", "android", seed=11, params=load_sim_params(clean=clean), clean=clean
    )
    log = write_log(res, tmp_path_factory.mktemp("m5") / f"elbow_{request.param}.mclg")
    cal = C.calibrate_from_log(log, cfg)
    return request.param, res, cal


def test_m5_segment_orientation_error(m5_session: tuple[str, SimResult, C.Calibration]) -> None:
    name, res, cal = m5_session
    assert cal.valid.all(), cal.report()
    err, _ = _node_errors(res, cal)
    rms = float(np.sqrt(np.mean(err**2)))
    worst = float(np.sqrt(np.mean(err**2, axis=0)).max())
    print(
        f"\nM5 {name}: segment orientation RMS {rms:.2f} deg, "
        f"worst segment RMS {worst:.2f} deg, max {err.max():.2f} deg"
    )
    assert rms < M5_RMS_LIMIT_DEG
    assert worst < M5_RMS_LIMIT_DEG


def test_m5_elbow_flexion(m5_session: tuple[str, SimResult, C.Calibration]) -> None:
    name, res, cal = m5_session
    _, ferr = _node_errors(res, cal)
    print(
        f"\nM5 {name}: elbow flexion |error| max {ferr.max():.2f} deg, mean {ferr.mean():.2f} deg"
    )
    assert ferr.max() < M5_ELBOW_LIMIT_DEG
    # the sweep really covers the commanded angles
    assert res.truth["elbow_flexion_deg"].max() == pytest.approx(120.0, abs=0.5)


def test_m5_in_memory_path_matches_log_path(
    m5_session: tuple[str, SimResult, C.Calibration], cfg: Config
) -> None:
    """Calibration from ImuSample windows (exact host times) agrees with the log path."""
    _name, res, cal_log = m5_session
    events = [
        C.validate_calib_event(r.event)
        for r in res.records
        if r.source == P.SRC_EVENT and r.event and r.event["event"] == "calib_pose"
    ]
    assert [e.pose for e in events] == ["N", "B", "N", "C", "N"]
    caps = C.captures_from_samples(
        events, _imu_samples(res), margin_s=cfg.solver.calibration.window_margin_s
    )
    cal = C.solve_calibration(caps, cfg)
    assert cal.valid.all()
    for i in range(N_SEG):
        assert np.degrees(math3d.quat_angle(cal.nodes[i].q_off, cal_log.nodes[i].q_off)) < 0.5
    err, _ = _node_errors(res, cal)
    assert np.sqrt(np.mean(err**2)) < M5_RMS_LIMIT_DEG


def test_m5_phone_alignment(m5_session: tuple[str, SimResult, C.Calibration]) -> None:
    _name, res, cal = m5_session
    pc = cal.phones[P.DEVICE_ANDROID]
    assert pc.ok
    yaw_true = float(res.truth["phone1_world_yaw_rad"][0])
    assert abs(math3d.wrap_angle(math.radians(pc.yaw_deg) - yaw_true)) < math.radians(1.0)
    np.testing.assert_allclose(pc.t_W_AR, res.truth["phone1_world_origin_m"][0], atol=0.03)
    # the phone then reports the chest origin where the skeleton puts it at the N-pose
    assert pc.tilt_residual_deg < 1.0


def test_phone_mount_rotation_refinement(cfg: Config) -> None:
    sp = load_sim_params(overrides={"phone": {"mount_rot_error_deg": 6.0}})
    res = simulate(cfg, "calibration", "android", seed=21, params=sp)
    caps = C.captures_from_arrays(
        [
            C.validate_calib_event(r.event)
            for r in res.records
            if r.source == P.SRC_EVENT and r.event and r.event["event"] == "calib_pose"
        ],
        _node_arrays(res),
        _phone_arrays(res),
        cfg.solver.calibration.window_margin_s,
    )
    truth_R = res.truth["phone1_R_seg_phone"]
    plain = C.solve_calibration(caps, cfg).phones[1]
    cfg_ref = cfg.with_overrides(
        {"solver": {"calibration": {"phone_alignment": {"refine_rotation": True}}}}
    )
    refined = C.solve_calibration(caps, cfg_ref).phones[1]
    e_plain = np.degrees(math3d.quat_angle(plain.R_seg_phone, truth_R))
    e_ref = np.degrees(math3d.quat_angle(refined.R_seg_phone, truth_R))
    assert refined.rotation_refined
    assert e_plain > 4.0
    assert e_ref < 1.5
    yaw_true = float(res.truth["phone1_world_yaw_rad"][0])
    assert abs(math3d.wrap_angle(math.radians(refined.yaw_deg) - yaw_true)) < math.radians(1.5)


def _node_arrays(res: SimResult) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    t = np.rint(res.rx_to_host(res.nodes.instants_rx.astype(np.float64))).astype(np.int64)
    return {i: (t, res.nodes.q[i], res.nodes.gyr[i]) for i in range(N_SEG)}


def _phone_arrays(res: SimResult) -> dict[int, tuple[np.ndarray, ...]]:
    out: dict[int, tuple[np.ndarray, ...]] = {}
    for ph in res.phones:
        frames = [P.unpack_hcap(p) for t, s, p in ph.records if s == P.SRC_HCAP]
        samples = [P.phone_frame_to_phone_sample(f, 0) for f in frames]
        t = np.rint(ph.truth.host_from_phone(np.array([f.t_phone_s for f in frames]))).astype(
            np.int64
        )
        out[ph.truth.device] = (
            t,
            np.array([s.pos for s in samples]),
            C.phone_device_quat(np.array([s.quat for s in samples])),
            np.array([s.tracking_state for s in samples]),
            np.array([s.seq for s in samples]),
        )
    return out


def test_skeleton_bone_lengths_in_calibration(cfg: Config) -> None:
    rng = np.random.default_rng(10)
    caps, _, _ = _synthetic(cfg, rng)
    cal = C.solve_calibration(caps, cfg)
    sk = Skeleton.from_config(cfg.body)
    assert cal.bone_lengths == sk.bone_lengths()
    assert cal.height_m == cfg.body.height_m
