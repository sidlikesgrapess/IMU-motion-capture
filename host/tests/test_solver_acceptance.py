"""M4 / M7 acceptance on the simulator (SPEC 10).  Slow: run with ``pytest --runslow -m slow -s``
(``-s`` prints the measured numbers; they are recorded in docs/notes/solver.md)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
from solver_helpers import evaluate_sim, no_phone_config, run_frames, simulate_long_dance

from mocap import protocol as P
from mocap.config import Config
from mocap.metrics import frames_to_arrays, summary_lines, truth_at
from mocap.pipeline import run_log
from mocap.sim import load_sim_params, simulate
from mocap.sim.session import TRUTH_SUFFIX, load_truth

pytestmark = pytest.mark.slow

CFG = Config.load()
REF = Path(__file__).resolve().parents[2] / "logs" / "reference"
DROPOUTS = {
    "dropout_rate_per_min": 6.0,
    "dropout_min_s": 2.0,
    "dropout_max_s": 5.0,
    "dropout_not_available_fraction": 0.5,
}


def ref_metrics(name: str, cfg: Config = CFG) -> dict:
    fa = frames_to_arrays(run_log(REF / f"{name}.mclg", cfg))
    m = evaluate_sim(fa, load_truth(REF / f"{name}{TRUTH_SUFFIX}"), cfg)
    print(f"\n[{name}]", *summary_lines(m), sep="\n  ")
    return m


@pytest.mark.parametrize("name", ["static", "walk", "jump"])
def test_m4_reference_replay_is_bit_identical(name: str) -> None:
    a = frames_to_arrays(run_log(REF / f"{name}.mclg", CFG))
    b = frames_to_arrays(run_log(REF / f"{name}.mclg", CFG))
    assert len(a) > 0
    for f in dataclasses.fields(a):
        x, y = getattr(a, f.name), getattr(b, f.name)
        if isinstance(x, dict):
            assert x.keys() == y.keys()
            for k in x:
                np.testing.assert_array_equal(x[k], y[k], err_msg=k)
        else:
            np.testing.assert_array_equal(x, y, err_msg=f.name)


def test_m7_square_walk_return_error() -> None:
    assert ref_metrics("walk")["loop_closure_m"] < 0.10


def test_m7_no_phone_drift_reported() -> None:
    m = ref_metrics("walk", no_phone_config(CFG))
    # SPEC asks for a report only; the bound is a regression guard (sim walk is idealised)
    assert m["loop_closure_m"] < 0.10


def test_m7_jump_airtime() -> None:
    jumps = ref_metrics("jump")["jumps"]
    assert jumps and all(abs(j.get("airtime_err_s", np.inf)) <= 0.020 for j in jumps)


def test_m7_stair_step_height() -> None:
    res = simulate(CFG, "stairs", "android,ios", seed=7)
    fa, _ = run_frames(res.records, CFG)
    m = evaluate_sim(fa, res, CFG)
    print("\n[stairs]", *summary_lines(m), sep="\n  ")
    assert m["steps"] and m["step_err_max_m"] < 0.03


def dropout_errors(res, fa) -> list[float]:
    err = np.linalg.norm(fa.root - truth_at(res.truth, fa.t_us).root, axis=1)
    out = []
    for t0, t1, _ in res.truth["phone1_tracking"]:
        m = (fa.t_us >= t0) & (fa.t_us <= t1) & fa.calibrated
        if m.any():
            out.append(float(err[m].max()))
    return out


def test_android_only_dropouts_2_to_5_s() -> None:
    res = simulate(
        CFG, "walk", "android", seed=35, params=load_sim_params(overrides={"phone": DROPOUTS})
    )
    fa, _ = run_frames(res.records, CFG)
    errs = dropout_errors(res, fa)
    print("\n[dropouts] root error max per dropout (cm):", [round(e * 100, 1) for e in errs])
    assert errs and max(errs) < 0.10


def test_ar_world_resets_are_realigned() -> None:
    over = {
        **DROPOUTS,
        "dropout_rate_per_min": 4.0,
        "dropout_min_s": 0.5,
        "dropout_max_s": 1.5,
        "dropout_not_available_fraction": 1.0,
        "world_reset_after_dropout_fraction": 1.0,
    }
    res = simulate(
        CFG, "walk", "android", seed=36, params=load_sim_params(overrides={"phone": over})
    )
    fa, _ = run_frames(res.records, CFG)
    m = evaluate_sim(fa, res, CFG)
    print("\n[world resets]", *summary_lines(m), sep="\n  ")
    resets = np.nanmax(fa.stats["phone_world_resets"])
    assert resets >= 1 and np.nanmax(fa.stats["phone1_realigns"]) == resets
    assert m["root_max_m"] < 0.10 and m["loop_closure_m"] < 0.10


@pytest.mark.parametrize("node", ["R_shin", "R_foot"])
def test_missing_node(node: str) -> None:
    raw = CFG.raw()["nodes"]["nodes"]
    nodes = [dict(n, enabled=n["segment"] != node) for n in raw]
    res = simulate(CFG.with_overrides({"nodes": {"nodes": nodes}}), "walk", "android,ios", seed=33)
    fa, _ = run_frames(res.records, CFG)  # the pipeline expects the node: it never arrives
    m = evaluate_sim(fa, res, CFG)
    print(f"\n[missing {node}]", *summary_lines(m), sep="\n  ")
    assert m["loop_closure_m"] < 0.10 and m["root_rms_m"] < 0.05


def test_receiver_relock_mid_session() -> None:
    """Receiver clock steps back 1000 s mid-session (reboot-like re-lock, seq continuous)."""
    res = simulate(CFG, "static", "android,ios", seed=3)
    t_step = res.records[len(res.records) * 2 // 3].t_host_us
    recs = []
    for r in res.records:
        if r.source == P.SRC_RX_FRAME and r.t_host_us >= t_step:
            f = P.decode_rx_frame(r.payload)
            r = dataclasses.replace(
                r, payload=P.encode_rx_frame(dataclasses.replace(f, t_us=(f.t_us - 10**9) % 2**32))
            )
        recs.append(r)
    fa, _ = run_frames(recs, CFG)
    assert np.nanmax(fa.stats["rx_relocks"]) == 1
    # recovered 2 s after the step (measured: ~1.3 s); the last frames run past the IMU data
    t_end = max(r.t_host_us for r in recs if r.source == P.SRC_RX_FRAME) - 500_000
    after = (fa.t_us > t_step + 2_000_000) & (fa.t_us < t_end)
    assert fa.valid[after].any(axis=1).all() and fa.valid[after].mean() > 0.95
    m = evaluate_sim(fa, res, CFG)
    assert m["orientation_rms_deg"] < 3.0 and m["root_max_m"] < 0.05


def test_long_dance_drift_correction_benefit() -> None:
    """>= 3 min of dance (spins, windmills, jumps), 0.3 deg/s gyro bias and 1 % scale residuals."""
    sp = load_sim_params(
        overrides={"imu": {"cal_gyro_bias_residual_dps": 0.3, "cal_gyro_scale_residual": 0.01}}
    )
    res = simulate_long_dance(CFG, 9, seed=41, params=sp)
    assert res.meta["duration_s"] >= 180.0
    yaw = {}
    for on in (True, False):
        cfg = CFG.with_overrides({"solver": {"drift": {"enabled": on}}})
        fa, _ = run_frames(res.records, cfg)
        m = evaluate_sim(fa, res, cfg)
        yaw[on] = m["yaw_rms_deg"]
        worst = max(m["seg_yaw_final_deg"].values())
        print(
            f"\n[dance drift={on}] yaw RMS {m['yaw_rms_deg']:.2f} deg, worst final segment yaw "
            f"{worst:.2f} deg, root RMS {m['root_rms_m'] * 100:.1f} cm"
        )
    assert yaw[True] < yaw[False]
