"""Regenerate the reference logs ``logs/reference/{static,walk,jump}.mclg`` (+ ``*_truth.npz``).

Deterministic: same code + config + seed -> identical files.  Run from ``host/``::

    .venv\\Scripts\\python.exe tools\\make_reference_logs.py

Settings (also recorded in each log's ``sim_info`` event and in the truth ``meta``):

* all three: full calibration sequence (N -> B -> N -> C -> N), both phones (Android chest,
  iPhone head), default (noisy) sensor model from ``config/sim.yaml``;
* ``walk``: phone tracking dropouts at 2/min during the walk;
* ``jump``: the receiver's uint32 ``t_us`` wraps 25 s after the session start (wrap test).
"""

from __future__ import annotations

import sys
from pathlib import Path

from mocap.config import Config
from mocap.sim import load_sim_params, simulate, write_session

REFERENCE_DIR: Path = Path(__file__).resolve().parents[2] / "logs" / "reference"
PHONES: str = "android,ios"
#: (name, motion, seed, sim.yaml overrides, near_wrap_s)
REFERENCE_SESSIONS: tuple[tuple[str, str, int, dict[str, dict[str, float]], float | None], ...] = (
    ("static", "static", 101, {}, None),
    ("walk", "walk", 102, {"phone": {"dropout_rate_per_min": 2.0}}, None),
    ("jump", "jump", 103, {}, 25.0),
)


def main() -> int:
    cfg = Config.load()
    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    for name, motion, seed, overrides, wrap in REFERENCE_SESSIONS:
        res = simulate(
            cfg, motion, PHONES, seed, load_sim_params(overrides=overrides), near_wrap_s=wrap
        )
        log, truth = write_session(res, REFERENCE_DIR / name)
        print(
            f"{name}: {res.meta['duration_s']:.1f} s, {len(res.records)} records, "
            f"{log.stat().st_size / 1e6:.2f} MB + {truth.stat().st_size / 1e6:.2f} MB"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
