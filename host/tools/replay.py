"""Replay a ``.mclg`` log through the solver pipeline (SPEC 9.9, M4, M7).

Run from ``host/``::

    .venv\\Scripts\\python.exe tools\\replay.py ..\\logs\\reference\\walk.mclg
    .venv\\Scripts\\python.exe tools\\replay.py LOG --truth LOG_truth.npz --dump frames.npz
    .venv\\Scripts\\python.exe tools\\replay.py LOG --no-phone            # root without phones
    .venv\\Scripts\\python.exe tools\\replay.py LOG --no-drift --json m.json
    .venv\\Scripts\\python.exe tools\\replay.py LOG --check-determinism   # run twice, compare bytes
    .venv\\Scripts\\python.exe tools\\replay.py LOG --set solver.chain.enabled=false

``--truth`` defaults to ``<log>_truth.npz`` next to the log when that exists (simulator logs).
Metrics: per-segment orientation RMS, root position RMS / max, loop-closure (return) error,
contact timing F1, jump airtime error, step-height error (``mocap.metrics``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from mocap.calibration import Calibration
from mocap.config import Config
from mocap.metrics import evaluate, frames_to_arrays, summary_lines
from mocap.outputs.bvh import write_bvh
from mocap.pipeline import run_log
from mocap.sim.session import TRUTH_SUFFIX, load_truth
from mocap.skeleton import Skeleton
from mocap.types import PoseFrame

_F64 = struct.Struct("<d")


def frame_bytes(f: PoseFrame) -> bytes:
    """Canonical byte image of a frame (used for the determinism check)."""
    parts = [
        struct.pack("<q", int(f.t_us)),
        np.ascontiguousarray(f.root_pos, dtype="<f8").tobytes(),
        np.ascontiguousarray(f.seg_quat, dtype="<f8").tobytes(),
        np.ascontiguousarray(f.valid, dtype=np.uint8).tobytes(),
        np.ascontiguousarray(f.contacts, dtype="<f8").tobytes(),
        b""
        if f.blendshapes is None
        else np.ascontiguousarray(f.blendshapes, dtype="<f8").tobytes(),
    ]
    for k in sorted(f.stats):
        parts.append(k.encode() + _F64.pack(float(f.stats[k])))
    return b"".join(parts)


def frames_digest(frames: Iterable[PoseFrame]) -> tuple[str, int]:
    """``(sha256 hex, n_frames)`` over :func:`frame_bytes` of every frame."""
    h = hashlib.sha256()
    n = 0
    for f in frames:
        h.update(frame_bytes(f))
        n += 1
    return h.hexdigest(), n


def parse_set(items: list[str]) -> dict[str, dict[str, Any]]:
    """``file.a.b=value`` (value parsed as YAML) -> nested overrides."""
    out: dict[str, dict[str, Any]] = {}
    for item in items:
        key, _, val = item.partition("=")
        parts = key.split(".")
        if len(parts) < 2 or not _:
            raise SystemExit(f"--set expects file.key[.key]=value, got {item!r}")
        node = out.setdefault(parts[0], {})
        for p in parts[1:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(val)
    return out


def build_config(args: argparse.Namespace) -> Config:
    """Config with the CLI overrides applied."""
    cfg = Config.load(args.config_dir) if args.config_dir else Config.load()
    over = parse_set(args.set or [])
    if args.no_phone:
        phones = [dict(p, enabled=False) for p in cfg.raw()["network"]["phones"]]
        over.setdefault("network", {})["phones"] = phones
    if args.no_drift:
        over.setdefault("solver", {}).setdefault("drift", {})["enabled"] = False
    if args.no_chain:
        over.setdefault("solver", {}).setdefault("chain", {})["enabled"] = False
    return cfg.with_overrides(over) if over else cfg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("log", type=Path)
    ap.add_argument("--truth", type=Path, help="ground-truth sidecar (default: <log>_truth.npz)")
    ap.add_argument("--calib", type=Path, help="calibration JSON (disables online calibration)")
    ap.add_argument("--dump", type=Path, help="write the PoseFrames as .npz")
    ap.add_argument("--json", type=Path, help="write the metrics as JSON")
    ap.add_argument("--bvh", type=Path, help="write the calibrated frames as BVH")
    ap.add_argument("--config-dir", type=Path)
    ap.add_argument("--set", action="append", metavar="FILE.KEY=VALUE", help="config override")
    ap.add_argument("--no-phone", action="store_true", help="ignore all phones (root w/o phone)")
    ap.add_argument("--no-drift", action="store_true", help="disable drift.py (delta = identity)")
    ap.add_argument("--no-chain", action="store_true", help="disable chain.py")
    ap.add_argument("--check-determinism", action="store_true", help="run twice, compare bytes")
    args = ap.parse_args(argv)
    cfg = build_config(args)
    calib = None
    if args.calib:
        calib = Calibration.load(args.calib)
        cfg = cfg.with_overrides({"solver": {"pipeline": {"online_calibration": False}}})
    if args.check_determinism:
        t = time.perf_counter()
        d1, n1 = frames_digest(run_log(args.log, cfg, calib=calib))
        d2, n2 = frames_digest(run_log(args.log, cfg, calib=calib))
        same = d1 == d2 and n1 == n2
        print(f"run 1: {n1} frames sha256 {d1}")
        print(f"run 2: {n2} frames sha256 {d2}")
        print(f"bit-identical: {'YES' if same else 'NO'} ({time.perf_counter() - t:.1f} s)")
        return 0 if same else 1
    t = time.perf_counter()
    frames = list(run_log(args.log, cfg, calib=calib))
    dt = time.perf_counter() - t
    fa = frames_to_arrays(frames)
    n_cal = int(fa.calibrated.sum())
    span = (fa.t_us[-1] - fa.t_us[0]) / 1e6 if len(fa) else 0.0
    print(
        f"{args.log.name}: {len(fa)} frames ({span:.1f} s), {n_cal} calibrated, solver {dt:.1f} s"
    )
    if args.dump:
        fa.save(str(args.dump))
        print(f"frames written to {args.dump}")
    if args.bvh:
        cal = [f for f in frames if f.stats.get("calibrated", 1.0)]
        write_bvh(args.bvh, Skeleton.from_config(cfg.body), cal)
        print(f"{len(cal)} calibrated frames written to {args.bvh}")
    truth_path = args.truth
    if truth_path is None:
        cand = args.log.with_name(args.log.stem + TRUTH_SUFFIX)
        truth_path = cand if cand.is_file() else None
    if truth_path is None:
        return 0
    truth = load_truth(truth_path)
    res = evaluate(fa, truth, Skeleton.from_config(cfg.body))
    for line in summary_lines(res):
        print(line)
    if args.json:
        args.json.write_text(
            json.dumps(res, indent=2, default=_json_default) + "\n", encoding="utf-8"
        )
    return 0


def _json_default(x: Any) -> Any:
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, float) and math.isnan(x):
        return None
    raise TypeError(type(x))


if __name__ == "__main__":
    sys.exit(main())
