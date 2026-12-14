"""Helpers for the solver tests: simulated sessions, a ground-truth calibration, replay."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any
from unittest import mock

import numpy as np

from mocap import math3d
from mocap.calibration import Calibration, NodeCalibration, PhoneCalibration
from mocap.config import Config
from mocap.logfmt import MclgRecord
from mocap.metrics import FrameArrays, evaluate, frames_to_arrays
from mocap.pipeline import Pipeline, replay_records
from mocap.sim import load_sim_params, simulate
from mocap.sim import motions as sim_motions
from mocap.sim import session as sim_session
from mocap.sim.params import JumpParams, SimParams
from mocap.sim.session import SimResult
from mocap.skeleton import Skeleton
from mocap.types import N_SEG

PHONE_NAMES_BY_DEVICE: dict[int, str] = {1: "oneplus11", 0: "iphone17"}


def truth_calibration(res: SimResult, cfg: Config, k: int = 0) -> Calibration:
    """The calibration a perfect solver would find at truth sample ``k`` (nodes + phones)."""
    tr = res.truth
    skel = Skeleton.from_config(cfg.body)
    h_true = np.asarray(tr["node_h_true"][k], dtype=np.float64)
    nodes = []
    for i in range(N_SEG):
        ok = bool(tr["node_enabled"][i])
        h = math3d.quat_normalize(h_true[i]) if ok else math3d.quat_identity()
        q_off = np.asarray(tr["node_q_off"][i], dtype=np.float64)
        nodes.append(NodeCalibration(i, ok, q_off, h))
    cal = Calibration(nodes, bone_lengths=skel.bone_lengths(), height_m=skel.height_m)
    for p in cfg.network.phones:
        pre = f"phone{p.device}_"
        if pre + "world_yaw_rad" not in tr:
            continue
        cal.phones[p.device] = PhoneCalibration(
            p.name,
            p.device,
            p.mount_segment,
            True,
            math3d.quat_from_yaw(float(tr[pre + "world_yaw_rad"][0])),
            np.asarray(tr[pre + "world_origin_m"][0], dtype=np.float64),
            np.asarray(tr[pre + "R_seg_phone"], dtype=np.float64),
            np.asarray(tr[pre + "p_seg_phone"], dtype=np.float64),
        )
    return cal


def run_frames(
    records: Iterable[MclgRecord], cfg: Config, calib: Calibration | None = None
) -> tuple[FrameArrays, Pipeline]:
    """Replay records through a fresh pipeline; frames as arrays."""
    pipe = Pipeline(cfg, calib)
    return frames_to_arrays(replay_records(pipe, records)), pipe


def evaluate_sim(
    fa: FrameArrays, res: SimResult | Mapping[str, Any], cfg: Config, **kw: Any
) -> dict[str, Any]:
    """Metrics of frames against a simulated session's truth."""
    truth = res.truth if isinstance(res, SimResult) else res
    return evaluate(fa, truth, Skeleton.from_config(cfg.body), **kw)


def no_phone_config(cfg: Config) -> Config:
    """``cfg`` with every phone disabled (the pipeline ignores their packets)."""
    phones = [dict(p, enabled=False) for p in cfg.raw()["network"]["phones"]]
    return cfg.with_overrides({"network": {"phones": phones}})


def simulate_long_dance(
    cfg: Config,
    repeats: int,
    seed: int,
    params: SimParams | None = None,
    phones: str = "android,ios",
) -> SimResult:
    """Calibration + ``repeats`` x the ``dance`` clip sequence (side steps, pirouette,
    jump, windmills; ~22 s each) as one session.  The simulator has no such motion name,
    so the session builder is substituted for this call only."""
    sp = params or load_sim_params()

    def build(
        skel: Skeleton,
        motion: str,
        p: SimParams,
        rng: np.random.Generator,
        with_calibration: bool = True,
    ) -> Any:
        w = p.walk
        one_jump = JumpParams(**{**p.jump.__dict__, "count": 1})
        clips: list[Any] = [sim_motions.calibration_clip(skel, p.calib, rng)]
        for _ in range(repeats):
            clips += [
                sim_motions.side_steps_clip(skel, p.dance, w),
                sim_motions.pirouette_clip(skel, p.dance, w),
                sim_motions.jump_clip(skel, one_jump, w),
                sim_motions.windmill_clip(skel, p.dance, w),
            ]
        return sim_motions.Session(skel, clips, "dance_long")

    with mock.patch.object(sim_session, "build_session", build):
        return simulate(cfg, "dance", phones, seed=seed, params=sp)
