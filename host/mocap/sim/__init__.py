"""Simulator (SPEC 9.10): ground-truth motions, MPU6050 + VQF node model, radio/receiver model,
phone model, ``.mclg`` + ground-truth writers.  See ``docs/simulator.md``.

Main entry points::

    from mocap.sim import simulate, write_session, iter_realtime, load_truth
    res = simulate(Config.load(), "walk", phones="android,ios", seed=1)
    write_session(res, "logs/walk")
"""

from .motions import MOTIONS, Session, build_session
from .params import SimParams, load_sim_params
from .session import (
    SimResult,
    iter_realtime,
    load_truth,
    parse_phones,
    simulate,
    write_log,
    write_session,
    write_truth,
)

__all__ = [
    "MOTIONS",
    "Session",
    "SimParams",
    "SimResult",
    "build_session",
    "iter_realtime",
    "load_sim_params",
    "load_truth",
    "parse_phones",
    "simulate",
    "write_log",
    "write_session",
    "write_truth",
]
