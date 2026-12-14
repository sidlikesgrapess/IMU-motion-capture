"""``PoseFrame`` s from simulator ground truth (for tests, demos and the viewer's ``--truth``)."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np

from ..types import N_SEG, PoseFrame


def frames_from_truth(
    truth: Mapping[str, Any],
    start: int = 0,
    stop: int | None = None,
    step: int = 1,
) -> Iterator[PoseFrame]:
    """Yield one ``PoseFrame`` per ground-truth sample ``start:stop:step`` (all segments valid,
    no blendshapes, empty stats)."""
    t = np.asarray(truth["t_host_us"])
    root = np.asarray(truth["root_pos"], dtype=np.float64)
    seg = np.asarray(truth["seg_quat"], dtype=np.float64)
    contacts = np.asarray(truth["contacts"], dtype=np.float64)
    for i in range(*slice(start, stop, step).indices(len(t))):
        yield PoseFrame(
            t_us=int(t[i]),
            root_pos=root[i].copy(),
            seg_quat=seg[i].copy(),
            valid=np.ones(N_SEG, dtype=bool),
            contacts=contacts[i].copy(),
            blendshapes=None,
            stats={},
        )
