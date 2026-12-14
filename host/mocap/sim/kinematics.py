"""Kinematic building blocks of the motion library: smooth interpolation, leg IK, foot model.

Every motion is described by :class:`Channels` (pelvis position, world orientations of the
upper-body segments, ankle positions and foot orientations, knee directions, contacts) and turned
into the 15 segment quaternions by :func:`assemble`, which solves both legs analytically so that
the ankle lands exactly where the motion put it.  Stance feet are described by a fixed ball point,
so pinned feet never slide (rotation about the ball for heel raise and pivots).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .. import math3d
from ..skeleton import SEG, Skeleton
from ..types import N_SEG

FloatArray = NDArray[np.float64]
TimeFn = Callable[[FloatArray], FloatArray]

#: Bisection iterations of the heel-raise solver (pitch resolution ~ range / 2^n).
HEEL_SOLVER_ITERATIONS: int = 40
#: Upper bound of the heel-raise pitch (rad).
HEEL_MAX_PITCH: float = np.radians(80.0)
#: Legs are never extended beyond this fraction of thigh+shin in dynamic phases.
REACH_MAX_FRACTION: float = 0.99
#: Soft reach limit starts at this fraction (ankle targets are pulled in smoothly above it).
REACH_SOFT_FRACTION: float = 0.97
#: Tolerance for straight legs in static poses (relative).
REACH_EPS: float = 1e-9
#: Normalisation coefficient of the C2 bump 64 s^3 (1-s)^3 (peak 1 at s = 0.5).
BUMP_SCALE: float = 64.0

#: Upper-body segments carried in ``Channels.upper`` (order of the second axis).
UPPER_SEGMENTS: tuple[str, ...] = (
    "pelvis",
    "chest",
    "head",
    "L_upperarm",
    "R_upperarm",
    "L_forearm",
    "R_forearm",
    "L_hand",
    "R_hand",
)
UPPER: dict[str, int] = {n: i for i, n in enumerate(UPPER_SEGMENTS)}
SIDES: tuple[str, str] = ("L", "R")


# =========================================================================== interpolation
def smoothstep5(s: ArrayLike) -> FloatArray:
    """C2 ease ``10 s^3 - 15 s^4 + 6 s^5`` on ``[0, 1]`` (clamped outside)."""
    x = np.clip(np.asarray(s, dtype=np.float64), 0.0, 1.0)
    return x * x * x * (10.0 + x * (-15.0 + 6.0 * x))


def bump(s: ArrayLike) -> FloatArray:
    """C2 bump ``64 s^3 (1-s)^3`` (0 with zero 1st/2nd derivative at both ends, 1 at s=0.5)."""
    x = np.clip(np.asarray(s, dtype=np.float64), 0.0, 1.0)
    return BUMP_SCALE * (x * (1.0 - x)) ** 3


def quintic_hermite(
    p0: ArrayLike,
    v0: ArrayLike,
    a0: ArrayLike,
    p1: ArrayLike,
    v1: ArrayLike,
    a1: ArrayLike,
    duration: float,
    tau: ArrayLike,
) -> FloatArray:
    """Quintic with position/velocity/acceleration ``(p0, v0, a0)`` at ``tau = 0`` and
    ``(p1, v1, a1)`` at ``tau = duration``.  ``tau (N,)``; values broadcast as ``(..., D)`` ->
    result ``(N, D)`` (or ``(N,)`` for scalars)."""
    s = np.clip(np.asarray(tau, dtype=np.float64) / duration, 0.0, 1.0)
    s2, s3 = s * s, s * s * s
    s4, s5 = s3 * s, s3 * s2
    h0 = 1 - 10 * s3 + 15 * s4 - 6 * s5
    h1 = s - 6 * s3 + 8 * s4 - 3 * s5
    h2 = 0.5 * s2 - 1.5 * s3 + 1.5 * s4 - 0.5 * s5
    h3 = 0.5 * s3 - s4 + 0.5 * s5
    h4 = -4 * s3 + 7 * s4 - 3 * s5
    h5 = 10 * s3 - 15 * s4 + 6 * s5
    T = duration
    terms = [
        (h0, p0),
        (h1 * T, v0),
        (h2 * T * T, a0),
        (h3 * T * T, a1),
        (h4 * T, v1),
        (h5, p1),
    ]
    out = 0.0
    for h, c in terms:
        cc = np.asarray(c, dtype=np.float64)
        out = out + (h[:, None] * cc if cc.ndim else h * cc)
    return np.asarray(out, dtype=np.float64)


@dataclass(frozen=True)
class KeyTrack:
    """Piecewise signal: hold ``values[k]`` on ``[t_hold0[k], t_hold1[k]]`` and blend to the next
    key with :func:`smoothstep5` in between.  Values are vectors (lerp) or quaternions (slerp)."""

    t_hold0: FloatArray
    t_hold1: FloatArray
    values: FloatArray  # (K, D)
    quaternion: bool = False

    def __call__(self, t: ArrayLike) -> FloatArray:
        tt = np.asarray(t, dtype=np.float64)
        k = np.searchsorted(self.t_hold0, tt, side="right") - 1
        k = np.clip(k, 0, len(self.t_hold0) - 1)
        k1 = np.minimum(k + 1, len(self.t_hold0) - 1)
        span = np.maximum(self.t_hold0[k1] - self.t_hold1[k], 1e-12)
        w = np.where(k1 > k, smoothstep5((tt - self.t_hold1[k]) / span), 0.0)
        a = self.values[k]
        b = self.values[k1]
        if self.quaternion:
            return math3d.quat_slerp(a, b, w)
        return a + w[:, None] * (b - a)


def numeric_derivatives(f: TimeFn, t: float, h: float) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Value, first and second derivative of ``f`` at ``t`` by central differences (step ``h``)."""
    v = f(np.array([t - h, t, t + h]))
    return v[1], (v[2] - v[0]) / (2 * h), (v[2] - 2 * v[1] + v[0]) / (h * h)


# =========================================================================== rotations
def frame_quat(x_axis: ArrayLike, z_axis: ArrayLike) -> FloatArray:
    """Quaternion of the right-handed frame with the given X and Z axes (columns of R are
    ``x, z cross x, z``); ``x`` is orthogonalised against ``z``."""
    z = np.asarray(z_axis, dtype=np.float64)
    z = z / np.linalg.norm(z, axis=-1, keepdims=True)
    x = np.asarray(x_axis, dtype=np.float64)
    x = x - np.sum(x * z, axis=-1, keepdims=True) * z
    x = x / np.linalg.norm(x, axis=-1, keepdims=True)
    y = np.cross(z, x)
    R = np.stack([x, y, z], axis=-1)
    return math3d.quat_from_matrix(R)


def rot_x(angle: ArrayLike) -> FloatArray:
    """Rotation(s) about +X."""
    return math3d.quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), angle)


def rot_y(angle: ArrayLike) -> FloatArray:
    """Rotation(s) about +Y."""
    return math3d.quat_from_axis_angle(np.array([0.0, 1.0, 0.0]), angle)


def rot_z(angle: ArrayLike) -> FloatArray:
    """Rotation(s) about +Z."""
    return math3d.quat_from_yaw(angle)


def qmul(*qs: ArrayLike) -> FloatArray:
    """Product ``q1 (x) q2 (x) ...`` (rightmost applied first)."""
    out = np.asarray(qs[0], dtype=np.float64)
    for q in qs[1:]:
        out = math3d.quat_multiply(out, q)
    return out


# =========================================================================== legs and feet
def soft_reach(d: ArrayLike, l_soft: float, l_max: float) -> FloatArray:
    """Smoothly limit a hip-ankle distance: identity below ``l_soft``, ``tanh`` saturation to
    ``l_max`` above (C2)."""
    dd = np.asarray(d, dtype=np.float64)
    w = l_max - l_soft
    return np.where(dd <= l_soft, dd, l_soft + w * np.tanh((dd - l_soft) / w))


def leg_ik(
    hip: ArrayLike,
    ankle: ArrayLike,
    knee_fwd: ArrayLike,
    l_thigh: float,
    l_shin: float,
) -> tuple[FloatArray, FloatArray]:
    """Two-link leg IK: thigh and shin segment orientations ``(N, 4)`` that put the ankle at
    ``ankle`` with the knee bending toward ``knee_fwd`` (hinge axis = segment X).  The hip-ankle
    distance must not exceed ``l_thigh + l_shin`` (raises otherwise)."""
    hp = np.asarray(hip, dtype=np.float64)
    an = np.asarray(ankle, dtype=np.float64)
    d = an - hp
    dn = np.linalg.norm(d, axis=-1)
    reach = l_thigh + l_shin
    if np.any(dn > reach * (1.0 + REACH_EPS)):
        raise ValueError(f"leg IK: target out of reach by {np.max(dn - reach) * 1e3:.2f} mm")
    u = d / dn[..., None]
    n = np.cross(np.asarray(knee_fwd, dtype=np.float64), u)
    n = n / np.linalg.norm(n, axis=-1, keepdims=True)
    cos_a = np.clip((l_thigh**2 + dn**2 - l_shin**2) / (2.0 * l_thigh * dn), -1.0, 1.0)
    alpha = np.arccos(cos_a)
    thigh_dir = u * np.cos(alpha)[..., None] - np.cross(n, u) * np.sin(alpha)[..., None]
    knee = hp + l_thigh * thigh_dir
    shin_dir = an - knee
    shin_dir = shin_dir / np.linalg.norm(shin_dir, axis=-1, keepdims=True)
    return frame_quat(n, -thigh_dir), frame_quat(n, -shin_dir)


def hip_offsets(skel: Skeleton) -> FloatArray:
    """``(2, 3)`` rest offsets of the L/R hip joints from the pelvis joint."""
    from ..skeleton import BONE

    return np.stack([skel.offsets[BONE["L_thigh"]], skel.offsets[BONE["R_thigh"]]])


def ball_local(skel: Skeleton, side: int) -> FloatArray:
    """Ball point of foot ``side`` (0 = L, 1 = R) in its segment frame (origin = ankle)."""
    return skel.foot_points_local(SIDES[side])[1]


def foot_from_ball(
    skel: Skeleton, side: int, ball: ArrayLike, yaw: ArrayLike, pitch: ArrayLike
) -> tuple[FloatArray, FloatArray]:
    """Ankle position and foot orientation for a foot whose ball point is at ``ball`` (sole
    level) with heading ``yaw`` and heel-raise ``pitch`` (rotation about the foot's X axis, + =
    heel up / toes down).  Returns ``(ankle (N,3), q_foot (N,4))``."""
    q = math3d.quat_multiply(rot_z(yaw), rot_x(pitch))
    ankle = np.asarray(ball, dtype=np.float64) - math3d.quat_rotate(q, ball_local(skel, side))
    return ankle, q


def solve_heel_pitch(
    skel: Skeleton,
    side: int,
    ball: ArrayLike,
    yaw: ArrayLike,
    hip: ArrayLike,
    l_soft: float,
    l_max: float,
) -> FloatArray:
    """Smallest heel-raise pitch (``>= 0``) that keeps the hip-ankle distance at
    ``soft_reach(d_flat)``, so a planted foot rises onto its ball when the hip moves away."""
    hp = np.asarray(hip, dtype=np.float64)
    yw = np.broadcast_to(np.asarray(yaw, dtype=np.float64), hp.shape[:-1])
    bl = np.broadcast_to(np.asarray(ball, dtype=np.float64), hp.shape)
    ankle0, _ = foot_from_ball(skel, side, bl, yw, np.zeros(yw.shape))
    d0 = np.linalg.norm(hp - ankle0, axis=-1)
    target = soft_reach(d0, l_soft, l_max)
    lo = np.zeros(yw.shape)
    hi = np.full(yw.shape, HEEL_MAX_PITCH)
    need = d0 > target
    for _ in range(HEEL_SOLVER_ITERATIONS):
        mid = 0.5 * (lo + hi)
        a, _ = foot_from_ball(skel, side, bl, yw, mid)
        too_far = np.linalg.norm(hp - a, axis=-1) > target
        lo = np.where(too_far, mid, lo)
        hi = np.where(too_far, hi, mid)
    return np.where(need, 0.5 * (lo + hi), 0.0)


# =========================================================================== channels
@dataclass
class Channels:
    """Kinematic description of a motion on a time grid ``t (N,)`` (seconds).

    ``root (N,3)`` pelvis joint in W; ``upper (N,9,4)`` world orientations of
    :data:`UPPER_SEGMENTS`; ``ankle (N,2,3)`` and ``foot_q (N,2,4)`` per foot (L, R);
    ``knee_fwd (N,2,3)`` direction the knees bend toward; ``contact (N,2)`` bool.
    """

    t: FloatArray
    root: FloatArray
    upper: FloatArray
    ankle: FloatArray
    foot_q: FloatArray
    knee_fwd: FloatArray
    contact: NDArray[np.bool_]

    @classmethod
    def empty(cls, t: FloatArray) -> Channels:
        n = len(t)
        return cls(
            t,
            np.zeros((n, 3)),
            math3d.quat_identity((n, len(UPPER_SEGMENTS))),
            np.zeros((n, 2, 3)),
            math3d.quat_identity((n, 2)),
            np.tile(np.array([0.0, -1.0, 0.0]), (n, 2, 1)),
            np.zeros((n, 2), dtype=bool),
        )

    def assign(self, mask: NDArray[np.bool_], other: Channels) -> None:
        """Copy ``other`` (evaluated on ``t[mask]``) into the masked rows."""
        self.root[mask] = other.root
        self.upper[mask] = other.upper
        self.ankle[mask] = other.ankle
        self.foot_q[mask] = other.foot_q
        self.knee_fwd[mask] = other.knee_fwd
        self.contact[mask] = other.contact


def assemble(skel: Skeleton, ch: Channels) -> FloatArray:
    """15 segment quaternions ``(N, 15, 4)`` from channels (legs by :func:`leg_ik`)."""
    n = len(ch.t)
    q = math3d.quat_identity((n, N_SEG))
    for name, i in UPPER.items():
        q[:, SEG[name]] = ch.upper[:, i]
    hips = ch.root[:, None, :] + math3d.quat_rotate(
        ch.upper[:, None, UPPER["pelvis"]], hip_offsets(skel)
    )
    lt, ls = skel.lengths["thigh"], skel.lengths["shin"]
    for k, side in enumerate(SIDES):
        qt, qs = leg_ik(hips[:, k], ch.ankle[:, k], ch.knee_fwd[:, k], lt, ls)
        q[:, SEG[f"{side}_thigh"]] = qt
        q[:, SEG[f"{side}_shin"]] = qs
        q[:, SEG[f"{side}_foot"]] = ch.foot_q[:, k]
    return math3d.quat_ensure_continuity(math3d.quat_normalize(q), axis=0)


def heading_dir(yaw: ArrayLike) -> FloatArray:
    """Forward direction (``-Y`` rotated by ``yaw`` about Z)."""
    y = np.asarray(yaw, dtype=np.float64)
    return np.stack([np.sin(y), -np.cos(y), np.zeros_like(y)], axis=-1)
