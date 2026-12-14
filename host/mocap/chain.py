"""Chain consistency: phone segment -> pelvis -> stance foot (SPEC 9.8).

When the anchor phone (the one :mod:`mocap.drift` anchors yaw to) gives the position of its mount
segment and a stance foot is pinned by the root KF, forward kinematics predicts the pinned point
from the phone::

    pin_pred = origin_W(phone) + FK(pin) - FK(mount origin)          (FK relative to the root)

The residual ``r = pin - pin_pred`` is explained by small orientation errors of the segments in
between.  A damped least-squares step (Levenberg-Marquardt, ``damping`` = lambda in m^2)

    theta = J^T (J J^T + lambda I)^-1 r

distributes it over yaw corrections of the tree edges on the path anchor -> foot (each rotates the
whole far side of the edge about the vertical, exactly how :mod:`mocap.drift` applies an edge
correction) and, with ``lean``, small tilt corrections (world X/Y) of the pelvis, stance thigh and
stance shin (lean columns are scaled by ``max_lean/max_yaw`` so yaw is preferred).  Every component
is clipped to ``max_yaw_correction_deg`` / ``max_lean_correction_deg`` and handed to drift.py,
which applies it as a slow target (``drift.chain_tau_s``), slew-limited like everything else.

Interplay with the root KF (why the two never fight)
----------------------------------------------------
* The KF owns **positions**: it fuses phone root and pinned feet every tick and places each pin
  at touchdown from its own estimate.  The chain owns only **orientation** corrections and acts
  through drift.py with a time constant of seconds, two orders slower than the KF.
* The chain uses the residual **change since the stance became eligible** (``min_stance_ms``),
  ``r - r_ref``, never the absolute residual.  The offset at that moment is the KF's compromise
  between phone and pin (and the pin placement error); it is the KF's business and the chain
  never tries to undo it.  What grows *during* a stance, while the body moves over the fixed foot,
  is the signature of segment orientation errors (a leg yaw error rotates the predicted foot path).
* It only runs when the KF accepted the anchor phone in the same tick (not LIMITED, not gated),
  and ignores residuals below ``min_residual_m`` (noise) or above ``max_residual_m`` (not an
  orientation error: slip, wrong contact, bad phone sample).
* Pins that moved (heel <-> ball switch, KF gate reset) restart the reference.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from . import math3d
from .config import ChainConfig
from .drift import ChainCorrection, far_side, path_edges
from .skeleton import BONE, BONE_PARENTS, BONE_SOURCES, SEG, SEGMENT_ORIGIN_BONE

FloatArray = NDArray[np.float64]

N_FEET: int = 2
SIDES: tuple[str, str] = ("L", "R")
FOOT_SEG: tuple[int, int] = (SEG["L_foot"], SEG["R_foot"])
AXES: FloatArray = np.eye(3)
Z: int = 2


def _owner_weight(bone: int, segs: frozenset[int]) -> float:
    """How much of a rotation applied to the segments ``segs`` the bone ``bone`` follows."""
    src = BONE_SOURCES[bone]
    if src.kind == "slerp":
        return (1.0 - src.t) * (src.seg_a in segs) + src.t * (src.seg_b in segs)
    return 1.0 if src.seg_a in segs else 0.0


def _path(point: int) -> list[int]:
    """Points from ``point`` up to (excluding) the root; vector ``pos[k] - pos[parent(k)]`` is
    owned by bone ``parent(k)``."""
    out = []
    k = point
    while BONE_PARENTS[k] >= 0:
        out.append(k)
        k = BONE_PARENTS[k]
    return out


class ChainSolver:
    """Damped least-squares chain residual distribution (see module docstring)."""

    def __init__(self, cfg: ChainConfig) -> None:
        self.cfg = cfg
        self._max_yaw = math.radians(cfg.max_yaw_correction_deg)
        self._max_lean = math.radians(cfg.max_lean_correction_deg)
        self._lean_scale = self._max_lean / self._max_yaw if self._max_yaw > 0 else 0.0
        self._min_age_s = cfg.min_stance_ms / 1000.0
        self.reset()

    def reset(self) -> None:
        self._refs: list[FloatArray | None] = [None] * N_FEET  #: residual at stance eligibility
        self.last_residual_m = math.nan
        self.n_active = 0

    def restart(self, side: int) -> None:
        """Forget the residual reference of foot ``side`` (new stance / pin moved)."""
        self._refs[side] = None

    def solve(
        self,
        anchor: int,
        origin_w: FloatArray,
        pos_rel: FloatArray,
        side: int,
        pin_w: FloatArray,
        pin_rel: FloatArray,
        stance_age_s: float,
    ) -> ChainCorrection | None:
        """Correction for foot ``side`` (or None).  ``anchor``: the drift anchor = phone mount
        segment; ``origin_w``: its origin from the phone; ``pos_rel``: FK points relative to the
        root (corrected orientations); ``pin_w``/``pin_rel``: the KF pin in W / by FK."""
        cfg = self.cfg
        if not cfg.enabled or stance_age_s < self._min_age_s:
            return None
        origin_rel = pos_rel[SEGMENT_ORIGIN_BONE[anchor]]
        pin_pred = origin_w + (pin_rel - origin_rel)
        r = np.asarray(pin_w, dtype=np.float64) - pin_pred
        ref = self._refs[side]
        if ref is None:
            self._refs[side] = r.copy()
            return None
        dr = r - ref
        n = float(np.linalg.norm(dr))
        self.last_residual_m = n
        if n < cfg.min_residual_m or n > cfg.max_residual_m:
            return None
        foot = FOOT_SEG[side]
        # vectors of the chain: + along root -> pin, - along root -> mount origin
        foot_bone = BONE[f"{SIDES[side]}_foot"]
        vecs: list[tuple[int, FloatArray, float]] = [(foot_bone, pin_rel - pos_rel[foot_bone], 1.0)]
        for k in _path(foot_bone):
            vecs.append((BONE_PARENTS[k], pos_rel[k] - pos_rel[BONE_PARENTS[k]], 1.0))
        for k in _path(SEGMENT_ORIGIN_BONE[anchor]):
            vecs.append((BONE_PARENTS[k], pos_rel[k] - pos_rel[BONE_PARENTS[k]], -1.0))
        cols: list[FloatArray] = []
        kinds: list[tuple[str, int, float]] = []
        bones = np.array([b for b, _, _ in vecs])
        V = np.stack([w * v for _, v, w in vecs])  # signed chain vectors

        def moved(segs: frozenset[int]) -> FloatArray:
            """Sum of the chain vectors that rotate with the segments ``segs``."""
            wts = np.array([_owner_weight(int(b), segs) for b in bones])
            return wts @ V

        for e, sign in path_edges(anchor, foot):
            cols.append(math3d.cross(AXES[Z], moved(far_side(anchor, e))))
            kinds.append(("yaw", e, sign))
        if cfg.lean and self._lean_scale > 0:
            for name in ("pelvis", f"{SIDES[side]}_thigh", f"{SIDES[side]}_shin"):
                s = SEG[name]
                m = moved(frozenset({s}))
                for ax in (0, 1):
                    cols.append(self._lean_scale * math3d.cross(AXES[ax], m))
                    kinds.append(("lean", s, float(ax)))
        if not cols:
            return None
        J = np.stack(cols, axis=1)
        A = J @ J.T + cfg.damping * np.eye(3)
        theta = J.T @ np.linalg.solve(A, dr)
        out = ChainCorrection(residual_m=n)
        for (kind, idx, extra), th in zip(kinds, theta, strict=True):
            if kind == "yaw":
                val = float(np.clip(th, -self._max_yaw, self._max_yaw))
                out.edge_yaw[idx] = out.edge_yaw.get(idx, 0.0) + extra * val
            else:
                val = float(np.clip(th * self._lean_scale, -self._max_lean, self._max_lean))
                lv = out.lean.setdefault(idx, np.zeros(2))
                lv[int(extra)] += val
        self.n_active += 1
        return out


def merge_corrections(items: list[ChainCorrection]) -> ChainCorrection | None:
    """Average of the per-foot corrections (double stance)."""
    if not items:
        return None
    k = 1.0 / len(items)
    out = ChainCorrection(residual_m=max(c.residual_m for c in items))
    for c in items:
        for e, v in c.edge_yaw.items():
            out.edge_yaw[e] = out.edge_yaw.get(e, 0.0) + k * v
        for s, lv in c.lean.items():
            out.lean[s] = out.lean.get(s, np.zeros(2)) + k * np.asarray(lv)
    return out
