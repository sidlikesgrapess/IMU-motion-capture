"""Simulator self-consistency (SPEC 9.10)."""

from __future__ import annotations

import importlib.util
import itertools
import math
import socket
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
import serial

from mocap import math3d
from mocap import protocol as P
from mocap.config import Config
from mocap.logfmt import read_log
from mocap.sim import load_sim_params, load_truth, simulate, write_session
from mocap.sim.__main__ import main as sim_main
from mocap.sim.imu import draw_node_errors, sensor_kinematics
from mocap.sim.kinematics import UPPER
from mocap.sim.motions import build_session
from mocap.sim.session import iter_realtime, parse_phones
from mocap.skeleton import Skeleton
from mocap.types import N_SEG

DT = 0.002
G = P.STANDARD_GRAVITY


@pytest.fixture(scope="module")
def cfg() -> Config:
    return Config.load()


@pytest.fixture(scope="module")
def skel(cfg: Config) -> Skeleton:
    return Skeleton.from_config(cfg.body)


@pytest.fixture(scope="module")
def jump_res(cfg: Config):  # type: ignore[no-untyped-def]
    return simulate(cfg, "jump", "android,ios", seed=5, near_wrap_s=12.0)


# =========================================================================== ground truth
@pytest.mark.parametrize(
    "motion", ["walk", "stairs", "jump", "dance", "calibration", "elbow", "static"]
)
def test_stance_feet_do_not_slide(cfg: Config, skel: Skeleton, motion: str) -> None:
    sess = build_session(
        skel, motion, load_sim_params(), np.random.default_rng(0), with_calibration=False
    )
    t = np.arange(0.0, sess.duration, DT)
    tr = sess.truth(t)
    assert np.isfinite(tr.seg_quat).all()
    for k in range(2):
        c = tr.contacts[:, k]
        edges = np.flatnonzero(np.diff(c.astype(int)) != 0) + 1
        for seg in np.split(np.arange(len(t)), edges):
            if not c[seg[0]] or len(seg) < 2:
                continue
            ball = tr.ball[seg, k]
            assert np.ptp(ball, axis=0).max() < 1e-6, f"{motion}: foot {k} slides"
            # the planted ball is on a floor (z = 0 or a stair height)
            assert ball[0, 2] > -1e-9


def test_walk_square_returns_to_origin(skel: Skeleton) -> None:
    sess = build_session(
        skel, "walk", load_sim_params(), np.random.default_rng(0), with_calibration=False
    )
    t = np.arange(0.0, sess.duration, 0.01)
    tr = sess.truth(t)
    np.testing.assert_allclose(tr.root_pos[-1, :2], 0.0, atol=1e-6)
    assert np.ptp(tr.root_pos[:, 0]) > 4.0 and np.ptp(tr.root_pos[:, 1]) > 4.0
    yaw = np.unwrap(math3d.quat_yaw(tr.seg_quat[:, 0]))
    assert yaw[-1] - yaw[0] == pytest.approx(2 * math.pi, abs=0.05)


def test_jump_is_ballistic_and_airtime(cfg: Config, skel: Skeleton) -> None:
    sp = load_sim_params()
    sess = build_session(skel, "jump", sp, np.random.default_rng(0), with_calibration=False)
    info = sess.info()["clips"][0]
    v0 = math.sqrt(2 * G * sp.jump.height_m)
    assert info["airtime_s"] == pytest.approx(2 * v0 / G)
    for to, ld in zip(info["takeoff_s"], info["landing_s"], strict=True):
        t = np.arange(to + 0.01, ld - 0.01, DT)
        tr = sess.truth(t)
        assert not tr.contacts.any()
        acc = np.diff(tr.root_pos[:, 2], 2) / DT**2
        np.testing.assert_allclose(acc, -G, atol=1e-3)
        before = sess.truth(np.array([to - 0.01, ld + 0.01]))
        assert before.contacts.all()


def test_stairs_heights(skel: Skeleton) -> None:
    sp = load_sim_params()
    sess = build_session(skel, "stairs", sp, np.random.default_rng(0), with_calibration=False)
    t = np.arange(0.0, sess.duration, 0.01)
    tr = sess.truth(t)
    z = tr.ball[tr.contacts][:, 2]
    levels = np.unique(np.round(z, 6))
    np.testing.assert_allclose(
        levels, sp.walk.stair_rise_m * np.arange(sp.walk.stair_count + 1), atol=1e-6
    )


def test_dance_has_fast_spin(skel: Skeleton) -> None:
    sess = build_session(
        skel, "dance", load_sim_params(), np.random.default_rng(0), with_calibration=False
    )
    t = np.arange(0.0, sess.duration, DT)
    tr = sess.truth(t)
    yaw = np.unwrap(math3d.quat_yaw(tr.seg_quat[:, UPPER["pelvis"]]))
    rate = np.degrees(np.abs(np.diff(yaw)) / DT)
    assert rate.max() > 500.0
    assert np.ptp(yaw) >= 2 * 2 * math.pi - 0.01


# =========================================================================== sensor model
def test_true_gyro_integrates_to_orientation_and_rest_accel(cfg: Config, skel: Skeleton) -> None:
    sess = build_session(
        skel, "dance", load_sim_params(), np.random.default_rng(0), with_calibration=False
    )
    t = np.arange(0.0, 8.0, DT)
    tr = sess.truth(t)
    rng = np.random.default_rng(1)
    for seg in (0, 9, 12):
        err = draw_node_errors(
            rng, load_sim_params().imu, load_sim_params().node, np.array([0.03, -0.05, -0.1])
        )
        kin = sensor_kinematics(skel, tr.root_pos, tr.seg_quat, seg, err, DT)
        q = kin.q_ws[0]
        for k in range(len(t) - 1):
            q = math3d.quat_multiply(q, math3d.quat_from_rotvec(kin.gyr[k] * DT))
        assert np.degrees(math3d.quat_angle(q, kin.q_ws[-1])) < 1e-6
    # at rest (first N hold of the calibration sequence) the specific force is +1 g up
    cal = build_session(skel, "calibration", load_sim_params(), np.random.default_rng(0))
    t = np.arange(0.0, 3.0, DT)
    tr = cal.truth(t)
    for seg in range(N_SEG):
        err = draw_node_errors(
            rng, load_sim_params().imu, load_sim_params().node, np.array([0.03, -0.05, -0.1])
        )
        kin = sensor_kinematics(skel, tr.root_pos, tr.seg_quat, seg, err, DT)
        f_w = math3d.quat_rotate(kin.q_ws, kin.acc)
        np.testing.assert_allclose(f_w, np.tile([0, 0, G], (len(t), 1)), atol=1e-6)
        assert np.abs(kin.gyr).max() < 1e-9


def test_node_records_at_rest(jump_res) -> None:  # type: ignore[no-untyped-def]
    rec = jump_res.nodes
    n_hold = int(2.5 / 0.01)  # inside the first N hold (3.6 s)
    sl = slice(80, n_hold)
    acc_up = math3d.quat_rotate(rec.q[:, sl], rec.acc[:, sl])  # in Wi
    np.testing.assert_allclose(acc_up[..., 2].mean(axis=1), G, atol=0.05 * G)
    assert np.abs(acc_up[..., :2]).max() < 0.05 * G
    assert np.linalg.norm(rec.gyr[:, sl], axis=-1).max() < math.radians(1.5)
    assert np.mean(rec.flags[:, sl] & P.SAMPLE_FLAG_AT_REST > 0) > 0.95
    # moving segments are not at rest during the jumps
    takeoff = (jump_res.truth["takeoff_us"][0] - jump_res.truth["t_host_us_exact"][0]) / 1e4
    k = int(takeoff)
    assert not (rec.flags[0, k - 5 : k + 5] & P.SAMPLE_FLAG_AT_REST).any()


# =========================================================================== wire frames and log
def test_frames_decode_crc_seq_grid_and_wrap(jump_res) -> None:  # type: ignore[no-untyped-def]
    unwrap = P.Unwrapper(32)
    raw_t, seen_types = [], set()
    per_node: dict[int, list[int]] = {}
    wrapped = False
    for r in jump_res.records:
        if r.source != P.SRC_RX_FRAME:
            continue
        assert P.check_crc(r.payload)
        fr = P.decode_rx_frame(r.payload)
        seen_types.add(type(fr).__name__)
        t = unwrap.unwrap(fr.t_us)
        if isinstance(fr, P.SampleFrame):
            assert t % 10_000 == 0
            assert fr.seq == (t // 10_000) % 65536
            per_node.setdefault(fr.node_id, []).append(t)
            if fr.t_us % 10_000 != 0:
                wrapped = True
            raw_t.append(fr.t_us)
    assert seen_types == {"SampleFrame", "StatusFrame", "TimeFrame"}
    assert wrapped  # near_wrap_s=12: uint32 time wrapped during the session
    assert set(per_node) == set(range(N_SEG))
    for ts in per_node.values():
        assert np.all(np.diff(ts) > 0)  # forwarded once, in order
        assert np.all(np.diff(ts) % 10_000 == 0)


def test_time_status_and_arrival_order(jump_res) -> None:  # type: ignore[no-untyped-def]
    times = [r.t_host_us for r in jump_res.records]
    assert all(b >= a for a, b in itertools.pairwise(times))
    tf = [r for r in jump_res.records if r.source == P.SRC_RX_FRAME and r.payload[0] == P.TYPE_TIME]
    st = [
        r for r in jump_res.records if r.source == P.SRC_RX_FRAME and r.payload[0] == P.TYPE_STATUS
    ]
    dur = jump_res.meta["duration_s"]
    assert len(tf) == pytest.approx(dur / 0.05, rel=0.05)
    assert len(st) == pytest.approx(dur, abs=2)
    s = P.unpack_status_frame(st[len(st) // 2].payload)
    assert len(s.nodes) == N_SEG
    assert all(80 <= e.rx <= 101 for e in s.nodes)
    # TIME frames map to host time with ~1 ms delay and the configured drift
    unwrap = P.Unwrapper(32)
    x = np.array([unwrap.unwrap(P.unpack_time_frame(r.payload).t_us) for r in tf], dtype=float)
    h = np.array([r.t_host_us for r in tf], dtype=float)
    d = h - jump_res.rx_to_host(x)
    assert d.min() > 0 and np.median(d) < 5_000


def test_phone_packets(jump_res) -> None:  # type: ignore[no-untyped-def]
    hcap = {0: [], 1: []}  # type: ignore[var-annotated]
    pog = []
    tags = []
    for r in jump_res.records:
        if r.source == P.SRC_HCAP:
            f = P.unpack_hcap(r.payload)
            hcap[f.device].append((r.t_host_us, f))
        elif r.source == P.SRC_HPOG:
            pog.append(P.unpack_hpog(r.payload))
        elif r.source == P.SRC_PHONE_TAG:
            tags.append(r.event)
    assert {t["device"] for t in tags} == {0, 1}
    dur = jump_res.meta["duration_s"]
    for dev, lst in hcap.items():
        rate = len(lst) / dur
        assert 55 <= rate <= 62
        tp = np.array([f.t_phone_s for _, f in lst])
        assert np.median(np.diff(np.sort(tp))) == pytest.approx(1 / 60, rel=0.05)
        f = lst[len(lst) // 2][1]
        assert f.blendshapes_valid == (dev == P.DEVICE_IOS)
        if dev == P.DEVICE_IOS:
            assert f.blendshapes.min() >= 0.0 and f.blendshapes.max() <= 1.0
    assert {p.ping_seq >> 24 for p in pog} == {0, 1}
    # phone pose = true device pose mapped into the (known) AR world
    ph = next(p for p in jump_res.phones if p.truth.device == 1)
    yaw = float(jump_res.truth["phone1_world_yaw_rad"][0])
    org = jump_res.truth["phone1_world_origin_m"][0]
    _, f = hcap[1][100]
    s = P.phone_frame_to_phone_sample(f, 0)
    p_w = math3d.quat_rotate(math3d.quat_from_yaw(yaw), s.pos) + org
    t_sim = (
        ph.truth.host_from_phone(np.array([f.t_phone_s])) - jump_res.meta["session_t0_us"]
    ) / 1e6
    tr = jump_res.session.truth(t_sim)
    skel = jump_res.session.skel
    p_true = skel.point_world(tr.root_pos, tr.seg_quat, "chest", ph.truth.p_seg_phone_true)[0]
    np.testing.assert_allclose(p_w, p_true, atol=0.03)


def test_calib_events_in_log(jump_res) -> None:  # type: ignore[no-untyped-def]
    evs = [r for r in jump_res.records if r.source == P.SRC_EVENT]
    kinds = [r.event["event"] for r in evs]
    assert kinds[0] == "sim_info"
    cal = [r.event for r in evs if r.event["event"] == "calib_pose"]
    assert [e["pose"] for e in cal] == ["N", "B", "N", "C", "N"]
    np.testing.assert_array_equal([e["t0_us"] for e in cal], jump_res.truth["calib_t0_us"])
    for r in evs:
        if r.event["event"] == "calib_pose":
            assert r.t_host_us > r.event["t1_us"]


def test_determinism_and_writers(cfg: Config, tmp_path: Path) -> None:
    a = simulate(cfg, "static", "ios", seed=3, with_calibration=False)
    b = simulate(cfg, "static", "ios", seed=3, with_calibration=False)
    c = simulate(cfg, "static", "ios", seed=4, with_calibration=False)
    assert [(r.source, r.t_host_us, r.payload) for r in a.records] == [
        (r.source, r.t_host_us, r.payload) for r in b.records
    ]
    assert (
        a.records[100].payload != c.records[100].payload or a.t_start_host_us != c.t_start_host_us
    )
    log, truth = write_session(a, tmp_path / "s")
    log2, _ = write_session(b, tmp_path / "s2")
    assert log.read_bytes() == log2.read_bytes()
    t0, recs = read_log(log)
    assert t0 == a.t_start_host_us and len(recs) == len(a.records)
    gt = load_truth(truth)
    assert gt["seg_quat"].shape == (len(gt["t_host_us"]), N_SEG, 4)
    assert gt["meta"]["motion"] == "static"
    assert gt["node_h_true"].shape == (len(gt["t_host_us"]), N_SEG, 4)


def test_clean_mode_has_no_loss(cfg: Config) -> None:
    res = simulate(
        cfg,
        "static",
        (),
        seed=1,
        params=load_sim_params(clean=True),
        clean=True,
        with_calibration=False,
    )
    n_samples = sum(
        1 for r in res.records if r.source == P.SRC_RX_FRAME and r.payload[0] == P.TYPE_SAMPLE
    )
    assert n_samples == N_SEG * len(res.nodes.instants_rx)


def test_parse_phones() -> None:
    assert parse_phones("android, ios") == ("android", "ios")
    assert parse_phones("none") == ()
    assert parse_phones(None) == ()
    with pytest.raises(ValueError):
        parse_phones("nokia")


def test_iter_realtime_order_without_pacing(jump_res) -> None:  # type: ignore[no-untyped-def]
    out = list(iter_realtime(jump_res.records[:500], pace=False))
    assert [r for _, r in out] == jump_res.records[:500]
    assert out[0][0] == 0.0 and all(b[0] >= a[0] for a, b in itertools.pairwise(out))


def test_cli_writes_files(tmp_path: Path) -> None:
    rc = sim_main(
        [
            "--motion",
            "static",
            "--phones",
            "none",
            "--seed",
            "2",
            "--no-calib",
            "--out",
            str(tmp_path / "x"),
        ]
    )
    assert rc == 0
    assert (tmp_path / "x.mclg").stat().st_size > 0
    assert (tmp_path / "x_truth.npz").stat().st_size > 0


def test_sim_stream_serial_server_with_pyserial(jump_res) -> None:  # type: ignore[no-untyped-def]
    """The live tool's TCP server works as a pyserial ``socket://`` port with COBS framing."""
    path = Path(__file__).resolve().parents[1] / "tools" / "sim_stream.py"
    spec = importlib.util.spec_from_file_location("sim_stream", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["sim_stream"] = mod
    spec.loader.exec_module(mod)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = mod.SerialServer("127.0.0.1", port)
    try:
        ser = serial.serial_for_url(f"socket://127.0.0.1:{port}", timeout=1.0)
        for _ in range(50):
            if server.clients:
                break
            threading.Event().wait(0.02)
        frames = [r.payload for r in jump_res.records if r.source == P.SRC_RX_FRAME][:200]
        server.send(b"".join(P.cobs_frame(f) for f in frames))
        splitter = P.CobsFrameSplitter()
        got: list[bytes] = []
        for _ in range(100):
            got += splitter.feed(ser.read(4096))
            if len(got) >= len(frames):
                break
        ser.close()
        assert got == frames
    finally:
        server.close()
