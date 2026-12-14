"""CLI: ``python -m mocap.sim --motion walk --phones android,ios --seed 1 --out logs/walk``.

Writes ``<out>.mclg`` and ``<out>_truth.npz`` and prints a short summary.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence

from ..config import Config
from .motions import MOTIONS
from .params import load_sim_params
from .session import parse_phones, simulate, write_session


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m mocap.sim", description=__doc__)
    ap.add_argument("--motion", choices=MOTIONS, default="walk")
    ap.add_argument("--phones", default="none", help="comma list of android, ios (or none)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, help="output base path (.mclg and _truth.npz)")
    ap.add_argument("--clean", action="store_true", help="no sensor errors, loss or phone noise")
    ap.add_argument(
        "--near-wrap",
        type=float,
        default=None,
        metavar="S",
        help="receiver uint32 time wraps S seconds after the session start",
    )
    ap.add_argument("--no-calib", action="store_true", help="omit the calibration sequence")
    ap.add_argument(
        "--dropouts",
        type=float,
        default=None,
        metavar="PER_MIN",
        help="phone tracking dropouts per minute during the motion",
    )
    ap.add_argument("--sim-config", default=None, help="alternative sim.yaml")
    ap.add_argument("--config-dir", default=None, help="alternative config directory")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = Config.load(args.config_dir)
    overrides = {} if args.dropouts is None else {"phone": {"dropout_rate_per_min": args.dropouts}}
    sp = load_sim_params(args.sim_config, overrides, clean=args.clean)
    t0 = time.perf_counter()
    res = simulate(
        cfg,
        args.motion,
        parse_phones(args.phones),
        args.seed,
        sp,
        clean=args.clean,
        near_wrap_s=args.near_wrap,
        with_calibration=not args.no_calib,
    )
    log, truth = write_session(res, args.out)
    m = res.meta
    print(
        f"{args.motion}: {m['duration_s']:.1f} s session, {m['n_records']} records -> {log} "
        f"({log.stat().st_size / 1e6:.2f} MB), truth -> {truth} "
        f"({truth.stat().st_size / 1e6:.2f} MB), "
        f"{time.perf_counter() - t0:.1f} s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
