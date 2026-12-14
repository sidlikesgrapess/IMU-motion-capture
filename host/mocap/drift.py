"""Runtime yaw-drift correction ``delta_i(t)`` (SPEC 9.5).

Every node's fusion output has its own, slowly drifting yaw (6-axis VQF, no magnetometer).  The
calibration removes the yaw at calibration time (``h_i``); this module estimates the slow change
since then, per node, as a correction applied on the left (SPEC 9.3)::

    q_seg,i(t) = delta_i(t) (x) h_i (x) q_s,i(t) (x) q_off,i,     delta_i = L_i (x) Rz(psi_i)

``psi_i`` is the yaw correction; ``L_i`` a small, bounded lean (tilt) correction that only
:mod:`mocap.chain` drives (zero otherwise).

Parametrisation (propagation down the kinematic tree)
-----------------------------------------------------
The 14 edges of the segment tree (``skeleton.SEGMENT_PARENT``) carry a *relative* correction
``e_c = psi_c - psi_parent(c)`` (indexed by the child ``c``).  One segment, the **anchor**, carries
an absolute correction ``a``.  All ``psi`` follow by walking the (undirected) tree outward from the
anchor: ``psi_c = psi_p + e_c`` going down an edge, ``psi_p = psi_c - e_c`` going up.  The anchor is
the mount segment of the best phone that currently anchors yaw (``network.yaml`` role order
``root_yaw`` > ``face_head`` > ``aux``), else the pelvis.  When the anchor changes, ``a`` is
re-based so that no segment jumps.

Measurements (all complementary filters ``x += clip(err * dt / tau, +-rate * dt)``)
------------------------------------------------------------------------------------
* **Phone yaw** (``phone_yaw_tau_s``): the yaw difference between the phone-derived and the
  IMU-derived orientation of the mount segment (left twist about world Z).  For the anchor phone it
  updates ``a``; for any other phone it updates the edge next to its segment on the path to the
  anchor (e.g. chest anchor + head phone -> the chest-head edge).  Gated by tracking state,
  re-alignment state, the mount segment's angular rate (timing errors scale with it) and an outlier
  bound.
* **Hinges** (knees, elbows; ``hinge_tau_s``): the child's long axis must be perpendicular to the
  parent's hinge axis (segment +X).  A child yaw error rotates the child's long axis about the
  vertical, which violates that; the correction ``d`` solving ``x_p . Rz(d) a_c = 0`` (closest
  root) is the measurement.  Unlike "relative rotation about X only" this tolerates forearm
  pronation / tibial rotation (twist of the child about its own long axis).  Gates: hinge axis
  within ``hinge_axis_vertical_max_deg`` of vertical, flexion below ``hinge_min_flexion_deg``,
  relative angular speed below ``hinge_min_angular_speed_rads``, conditioning
  ``|d constraint / d yaw| < hinge_min_sensitivity`` (e.g. a shin hanging straight down).
* **Twist priors** (all other edges, ``priors.*_tau_s``): the long-term mean of the relative
  heading (left twist about world Z of ``q_c (x) q_p^-1``, exactly shifted by ``e_c``) is zero, i.e.
  equal to its N-pose value.  Very weak (minutes).
* **Chain** (``chain_tau_s``): bounded per-edge yaw and per-segment lean corrections from
  :mod:`mocap.chain` (phone <-> stance foot consistency).

Edges with a node flagged ``at_rest`` are frozen (``freeze_at_rest``): VQF does not drift at rest
and holding a twisted pose must not be "corrected" by a prior.  Every edge/anchor change is slew
limited to ``max_correction_rate_deg_s``.  Missing (invalid) nodes freeze their edges.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cache

import numpy as np
from numpy.typing import NDArray

from . import math3d
from .config import DriftConfig
from .skeleton import LIMB_AXIS, SEG, SEGMENT_PARENT
from .types import N_SEG

FloatArray = NDArray[np.float64]

X_AXIS: FloatArray = np.array([1.0, 0.0, 0.0])  #: segment hinge axis (knees, elbows) in N-pose
Z_AXIS: FloatArray = np.array([0.0, 0.0, 1.0])
LEAN_DIM: int = 2  #: lean corrections are rotation vectors about world X and Y
#: Below this denominator the hinge equation is degenerate (no horizontal component).
HINGE_EPS: float = 1e-9

#: Hinge edges: child segment -> True (parent is the thigh / upper arm).
HINGE_CHILDREN: tuple[int, ...] = (SEG["L_shin"], SEG["R_shin"], SEG["L_forearm"], SEG["R_forearm"])


def _prior_taus(cfg: DriftConfig) -> dict[int, float]:
    p = cfg.priors
    return {
        SEG["chest"]: p.pelvis_chest_tau_s,
        SEG["head"]: p.chest_head_tau_s,
        SEG["L_thigh"]: p.pelvis_thigh_tau_s,
        SEG["R_thigh"]: p.pelvis_thigh_tau_s,
        SEG["L_upperarm"]: p.chest_upperarm_tau_s,
        SEG["R_upperarm"]: p.chest_upperarm_tau_s,
        SEG["L_foot"]: p.shin_foot_tau_s,
        SEG["R_foot"]: p.shin_foot_tau_s,
        SEG["L_hand"]: p.forearm_hand_tau_s,
        SEG["R_hand"]: p.forearm_hand_tau_s,
    }


@dataclass(frozen=True)
class PhoneYaw:
    """Phone-derived orientation of its mount segment for this tick."""

    device: int
    segment: int
    q_seg: FloatArray  #: (4,) segment -> W from the phone (calibrated AR alignment)
    usable: bool  #: tracking good enough and the AR world aligned to W


@dataclass(frozen=True)
class ChainCorrection:
    """Bounded corrections from :mod:`mocap.chain` (targets, applied with ``chain_tau_s``)."""

    edge_yaw: dict[int, float] = field(default_factory=dict)  #: edge (child seg) -> rad
    lean: dict[int, FloatArray] = field(default_factory=dict)  #: segment -> (2,) rad (world X, Y)
    residual_m: float = 0.0


@dataclass
class DriftStats:
    """Diagnostics of one :meth:`DriftEstimator.update`."""

    anchor: int = SEG["pelvis"]
    n_phone_updates: int = 0
    n_hinge_updates: int = 0
    n_prior_updates: int = 0
    n_phone_outliers: int = 0
    phone_err_deg: dict[int, float] = field(default_factory=dict)  #: device -> yaw error (deg)


@dataclass(frozen=True)
class _Step:
    """One traversal step: ``psi[node] = psi[via] + sign * e[edge]``."""

    node: int
    via: int
    edge: int
    sign: float


def _traversal(root: int) -> tuple[_Step, ...]:
    """Breadth-first traversal of the segment tree from ``root`` (parents/children alike)."""
    adj: dict[int, list[tuple[int, int, float]]] = {i: [] for i in range(N_SEG)}
    for c in range(N_SEG):
        p = SEGMENT_PARENT[c]
        if p < 0:
            continue
        adj[p].append((c, c, 1.0))  # down: psi_c = psi_p + e_c
        adj[c].append((p, c, -1.0))  # up:   psi_p = psi_c - e_c
    seen = {root}
    order: list[_Step] = []
    queue = [root]
    while queue:
        cur = queue.pop(0)
        for nxt, edge, sign in adj[cur]:
            if nxt in seen:
                continue
            seen.add(nxt)
            order.append(_Step(nxt, cur, edge, sign))
            queue.append(nxt)
    return tuple(order)


_TRAVERSALS: tuple[tuple[_Step, ...], ...] = tuple(_traversal(r) for r in range(N_SEG))
#: ``_INCOMING[root][s]``: the step that reaches ``s`` when propagating from ``root``.
_INCOMING: tuple[dict[int, _Step], ...] = tuple({st.node: st for st in t} for t in _TRAVERSALS)


@cache
def path_edges(root: int, target: int) -> tuple[tuple[int, float], ...]:
    """Edges ``(child index, sign)`` from ``root`` to ``target``; ``sign`` is how ``psi`` of the
    far (target) side changes when the edge value increases."""
    out: list[tuple[int, float]] = []
    s = target
    inc = _INCOMING[root]
    while s != root:
        st = inc[s]
        out.append((st.edge, st.sign))
        s = st.via
    out.reverse()
    return tuple(out)


@cache
def far_side(root: int, edge_child: int) -> frozenset[int]:
    """Segments whose ``psi`` moves with edge ``edge_child`` when propagating from ``root``."""
    return frozenset(
        s for s in range(N_SEG) if any(e == edge_child for e, _ in path_edges(root, s))
    )


def left_yaw(q: FloatArray) -> FloatArray:
    """Rotation about world Z contained in ``q`` as ``Rz(yaw) (x) swing`` (exact, any tilt).
    ``quat_twist_angle(q, Z)`` reduces to ``2 atan2(z, w)`` (inlined: hot path)."""
    q = np.asarray(q, dtype=np.float64)
    return math3d.wrap_angle(2.0 * np.arctan2(q[..., 3], q[..., 0]))


class DriftEstimator:
    """Per-node yaw corrections ``delta_i`` (see module docstring)."""

    def __init__(self, cfg: DriftConfig, dt_s: float) -> None:
        self.cfg = cfg
        self.dt = float(dt_s)
        self._rate = math.radians(cfg.max_correction_rate_deg_s)
        self._hinge_vert = math.sin(math.radians(cfg.hinge_axis_vertical_max_deg))
        self._hinge_flex = math.radians(cfg.hinge_min_flexion_deg)
        self._phone_max_err = math.radians(cfg.phone_max_error_deg)
        self._max_lean = math.radians(cfg.max_lean_deg)
        taus = _prior_taus(cfg)
        self._prior_children = np.array(sorted(taus), dtype=np.int64)
        self._prior_parents = np.array([SEGMENT_PARENT[c] for c in self._prior_children])
        self._prior_tau = np.array([taus[c] for c in self._prior_children])
        self._hinge_children = np.array(HINGE_CHILDREN, dtype=np.int64)
        self._hinge_parents = np.array([SEGMENT_PARENT[c] for c in HINGE_CHILDREN])
        self.reset()

    # ---------------------------------------------------------------------------------- state
    def reset(self) -> None:
        """Back to identity (call when a new calibration is adopted)."""
        self.anchor_value = 0.0
        self.edge = np.zeros(N_SEG)
        self.lean = np.zeros((N_SEG, LEAN_DIM))
        self.root = SEG["pelvis"]
        self.psi = np.zeros(N_SEG)
        self.stats = DriftStats()

    def _propagate(self, root: int, anchor_value: float) -> FloatArray:
        psi = np.zeros(N_SEG)
        psi[root] = anchor_value
        for st in _TRAVERSALS[root]:
            psi[st.node] = psi[st.via] + st.sign * self.edge[st.edge]
        return psi

    @property
    def delta(self) -> FloatArray:
        """``(15, 4)`` corrections ``L_i (x) Rz(psi_i)``."""
        yaw = math3d.quat_from_yaw(self.psi)
        if not np.any(self.lean):
            return yaw
        lean3 = np.concatenate([self.lean, np.zeros((N_SEG, 1))], axis=1)
        return math3d.quat_multiply(math3d.quat_from_rotvec(lean3), yaw)

    def _set_root(self, root: int) -> None:
        if root != self.root:
            self.anchor_value = float(self.psi[root])
            self.root = root

    def _clip(self, x: float | FloatArray) -> float | FloatArray:
        lim = self._rate * self.dt
        return np.clip(x, -lim, lim)

    def _bump_segment(self, seg: int, dpsi: float) -> None:
        """Change ``psi[seg]`` by ``dpsi`` through the anchor or the edge toward the anchor."""
        if seg == self.root:
            self.anchor_value += dpsi
            return
        st = _INCOMING[self.root][seg]
        self.edge[st.edge] += st.sign * dpsi

    # --------------------------------------------------------------------------------- update
    def update(
        self,
        q0: FloatArray,
        omega_w: FloatArray,
        valid: NDArray[np.bool_],
        at_rest: NDArray[np.bool_],
        phones: Sequence[PhoneYaw] = (),
        chain: ChainCorrection | None = None,
    ) -> FloatArray:
        """One tick.  ``q0 (15,4)`` uncorrected segment orientations ``h (x) q_s (x) q_off``,
        ``omega_w (15,3)`` world angular rates, ``valid``/``at_rest`` per node, phone yaw
        measurements in preference order.  Returns ``delta (15,4)``."""
        st = DriftStats()
        self.stats = st
        if not self.cfg.enabled:
            self.psi = np.zeros(N_SEG)
            st.anchor = self.root
            return math3d.quat_identity((N_SEG,))
        cfg = self.cfg
        dt = self.dt
        # ---- anchor selection (continuity on change)
        # (without a usable phone the current anchor is kept: its value simply holds)
        anchor_phones = [p for p in phones if p.usable and valid[p.segment]]
        if anchor_phones:
            self._set_root(anchor_phones[0].segment)
        st.anchor = self.root
        self.psi = self._propagate(self.root, self.anchor_value)
        q = math3d.quat_multiply(self.delta, q0)
        rate = np.linalg.norm(omega_w, axis=-1)
        frozen = at_rest if cfg.freeze_at_rest else np.zeros(N_SEG, dtype=bool)
        phone_edges: set[int] = set()
        # ---- phone yaw (absolute)
        for p in anchor_phones:
            s = p.segment
            q_err = math3d.quat_multiply(p.q_seg, math3d.quat_conjugate(q[s]))
            err = float(math3d.wrap_angle(left_yaw(q_err)))
            st.phone_err_deg[p.device] = math.degrees(err)
            if rate[s] > cfg.phone_max_rate_rads:
                continue
            if abs(err) > self._phone_max_err:
                st.n_phone_outliers += 1
                continue
            self._bump_segment(s, float(self._clip(err * dt / cfg.phone_yaw_tau_s)))
            if s != self.root:
                phone_edges.add(_INCOMING[self.root][s].edge)
            st.n_phone_updates += 1
        # ---- hinges
        self._update_hinges(q, omega_w, valid, frozen, st)
        # ---- twist priors
        self._update_priors(q, valid, frozen, phone_edges, st)
        # ---- chain
        if chain is not None:
            for e, val in chain.edge_yaw.items():
                p_ = SEGMENT_PARENT[e]
                if frozen[e] or frozen[p_]:
                    continue
                self.edge[e] += float(self._clip(val * dt / cfg.chain_tau_s))
            for s, lv in chain.lean.items():
                if frozen[s]:
                    continue
                new = self.lean[s] + np.asarray(lv) * dt / cfg.chain_tau_s
                n = float(np.linalg.norm(new))
                if n > self._max_lean:
                    new *= self._max_lean / n
                self.lean[s] = new
        self.psi = self._propagate(self.root, self.anchor_value)
        return self.delta

    def _update_hinges(
        self,
        q: FloatArray,
        omega_w: FloatArray,
        valid: NDArray[np.bool_],
        frozen: NDArray[np.bool_],
        st: DriftStats,
    ) -> None:
        cfg = self.cfg
        c = self._hinge_children
        p = self._hinge_parents
        x_p = math3d.quat_rotate(q[p], X_AXIS)
        a_p = math3d.quat_rotate(q[p], LIMB_AXIS)
        a_c = math3d.quat_rotate(q[c], LIMB_AXIS)
        x_h = np.hypot(x_p[:, 0], x_p[:, 1])
        a_h = np.hypot(a_c[:, 0], a_c[:, 1])
        flex = np.arccos(np.clip(np.sum(a_p * a_c, axis=1), -1.0, 1.0))
        rel_rate = np.linalg.norm(omega_w[c] - omega_w[p], axis=1)
        den = x_h * a_h
        cos_t = -x_p[:, 2] * a_c[:, 2] / np.maximum(den, HINGE_EPS)
        ok = (
            valid[c]
            & valid[p]
            & ~frozen[c]
            & ~frozen[p]
            & (x_h >= self._hinge_vert)
            & (flex >= self._hinge_flex)
            & (rel_rate >= cfg.hinge_min_angular_speed_rads)
            & (den > HINGE_EPS)
            & (np.abs(cos_t) <= 1.0)
        )
        if not np.any(ok):
            return
        phi0 = math3d.wrap_angle(
            np.arctan2(a_c[:, 1], a_c[:, 0]) - np.arctan2(x_p[:, 1], x_p[:, 0])
        )
        root = np.arccos(np.clip(cos_t, -1.0, 1.0))
        d1 = math3d.wrap_angle(root - phi0)
        d2 = math3d.wrap_angle(-root - phi0)
        use1 = np.abs(d1) <= np.abs(d2)
        d = np.where(use1, d1, d2)
        phi = phi0 + d
        sens = den * np.abs(np.sin(phi))
        ok &= sens >= cfg.hinge_min_sensitivity
        steps = self._clip(d * self.dt / cfg.hinge_tau_s)
        for k in np.flatnonzero(ok):
            self.edge[c[k]] += float(steps[k])
            st.n_hinge_updates += 1

    def _update_priors(
        self,
        q: FloatArray,
        valid: NDArray[np.bool_],
        frozen: NDArray[np.bool_],
        skip: set[int],
        st: DriftStats,
    ) -> None:
        c = self._prior_children
        p = self._prior_parents
        theta = math3d.wrap_angle(left_yaw(math3d.quat_multiply(q[c], math3d.quat_conjugate(q[p]))))
        ok = valid[c] & valid[p] & ~frozen[c] & ~frozen[p]
        steps = self._clip(-theta * self.dt / self._prior_tau)
        for k in np.flatnonzero(ok):
            e = int(c[k])
            if e in skip:
                continue
            self.edge[e] += float(steps[k])
            st.n_prior_updates += 1
