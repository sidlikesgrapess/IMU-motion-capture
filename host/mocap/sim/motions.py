"""Procedural ground-truth motion library (SPEC 9.10).

A motion is a sequence of *clips*; each clip maps local time to :class:`~.kinematics.Channels`
and every clip starts and ends standing still in the N-pose at the origin facing -Y, so clips can
be concatenated freely (``Session``).  Stance feet are pinned at their ball point (they only rotate
about it: heel raise, pivots), so they never slide; legs are solved analytically from the pelvis and
ankle positions (``kinematics.assemble``).

Library (``build_motion(name, ...)``): ``calibration`` (N -> B -> N -> C -> N with ``calib_pose``
windows), ``static``, ``walk`` (5 m square with rounded corners), ``stairs``, ``jump``,
``dance`` (side steps with arm swings, a pirouette, a jump, windmill arms), ``elbow`` (elbow-flexion
sweep with holds at known angles).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline

from .. import math3d
from ..protocol import STANDARD_GRAVITY
from ..skeleton import Skeleton
from .kinematics import (
    REACH_MAX_FRACTION,
    REACH_SOFT_FRACTION,
    SIDES,
    UPPER,
    UPPER_SEGMENTS,
    Channels,
    KeyTrack,
    assemble,
    bump,
    foot_from_ball,
    heading_dir,
    hip_offsets,
    numeric_derivatives,
    qmul,
    quintic_hermite,
    rot_x,
    rot_y,
    rot_z,
    smoothstep5,
    soft_reach,
    solve_heel_pitch,
)
from .params import (
    CalibSeqParams,
    DanceParams,
    ElbowParams,
    JumpParams,
    SimParams,
    StaticParams,
    WalkParams,
)

FloatArray = NDArray[np.float64]
TimeFn = Callable[[FloatArray], FloatArray]

MOTIONS: tuple[str, ...] = ("static", "walk", "stairs", "jump", "dance", "elbow", "calibration")
#: Numerical differentiation step for boundary states (s).
DERIV_STEP_S: float = 1e-3
#: Swing/flight ankle targets are softly limited to this fraction of the full leg length.
REACH_SWING_FRACTION: float = 0.998
#: Push-off / landing duration = factor * height change / takeoff speed (quintic with these
#: boundary conditions stays monotonic for factors around 1.6-2).
JUMP_PHASE_TIME_FACTOR: float = 1.8
#: Takeoff when the flat-foot hip-ankle distance exceeds the soft reach by this many soft widths.
TAKEOFF_SOFT_WIDTHS: float = 3.0
#: Standing-leg length during the pirouette as a fraction of the full leg.
PIROUETTE_LEG_FRACTION: float = 0.95
#: Pelvis centre position between the pivot ball (0) and "standing hip above the ankle" (1).
PIROUETTE_AXIS_BLEND: float = 0.5
#: Pelvis height key on uneven footing: lower floor + this share of the floor difference.
STEP_FLOOR_WEIGHT: float = 0.25
#: Extra pelvis lowering while climbing stairs (m).
STAIR_EXTRA_DROP_M: float = 0.03
#: Approach steps before the stairs are this fraction of the walking step length.
STAIR_APPROACH_STEP_FRACTION: float = 0.6
#: Gap between the last approach footfall (ankle) and the first riser (m).
STAIR_RISER_GAP_M: float = 0.15
#: Ankle placed this far behind the tread centre (m).
STAIR_ANKLE_BACK_M: float = 0.05
#: Stair steps take this many walking step times (slower than level walking).
STAIR_STEP_TIME_FACTOR: float = 1.2


# =========================================================================== clip interface
@dataclass(frozen=True)
class CalibWindow:
    """A still window of a calibration pose (clip-local or session time, seconds)."""

    pose: str
    t0: float
    t1: float
    index: int


class Clip:
    """Base class: ``duration`` seconds, ``channels(t)`` for ``t`` in ``[0, duration]``."""

    name: str = "clip"
    duration: float = 0.0
    windows: tuple[CalibWindow, ...] = ()

    def channels(self, t: FloatArray) -> Channels:  # pragma: no cover - interface
        raise NotImplementedError

    def info(self) -> dict[str, Any]:
        """Motion-specific ground-truth facts (local times)."""
        return {}


def _n_pose_feet(skel: Skeleton) -> tuple[FloatArray, FloatArray]:
    """Ball points (2,3) and ankle positions (2,3) of the N-pose at the origin."""
    fp = skel.foot_contact_points(skel.nominal_root_pos, math3d.quat_identity((15,)))
    balls = fp[:, 1, :]
    ankles = np.stack([balls[k] - skel.foot_points_local(s)[1] for k, s in enumerate(SIDES)])
    return balls, ankles


def _arm_quats(
    chest: FloatArray, ua_rel: FloatArray, elbow: FloatArray | float
) -> tuple[FloatArray, FloatArray]:
    """World upperarm and forearm quats from chest-relative upper arm and elbow flexion (rad,
    forearm swings forward)."""
    ua = math3d.quat_multiply(chest, ua_rel)
    fa = math3d.quat_multiply(ua, rot_x(-np.asarray(elbow, dtype=np.float64)))
    return ua, fa


# =========================================================================== keyframe clips
@dataclass
class KeyPose:
    """A held pose of a keyframe clip.  Upper-body quats are world orientations (9 segments, order
    :data:`UPPER_SEGMENTS`); ``pitch`` heel raise per foot (rad); ``drop`` pelvis lowering (m);
    ``hip_back`` pelvis shift backwards (+Y, m).  ``label`` marks a calibration capture."""

    upper: FloatArray
    hold_s: float
    pitch: tuple[float, float] = (0.0, 0.0)
    drop: float = 0.0
    hip_back: float = 0.0
    label: str | None = None


class KeyframeClip(Clip):
    """Holds of :class:`KeyPose` joined by C2 smooth transitions; both feet stay pinned."""

    def __init__(
        self,
        skel: Skeleton,
        keys: Sequence[KeyPose],
        transitions: Sequence[float],
        name: str,
        window_margin_s: float = 0.0,
    ) -> None:
        if len(transitions) != len(keys) - 1:
            raise ValueError("need len(keys) - 1 transitions")
        self.skel = skel
        self.name = name
        t0 = np.zeros(len(keys))
        t1 = np.zeros(len(keys))
        t = 0.0
        for i, k in enumerate(keys):
            t0[i] = t
            t += k.hold_s
            t1[i] = t
            if i < len(transitions):
                t += transitions[i]
        self.duration = t
        self._upper = [
            KeyTrack(t0, t1, np.array([k.upper[j] for k in keys]), quaternion=True)
            for j in range(len(UPPER_SEGMENTS))
        ]
        self._scalars = KeyTrack(
            t0, t1, np.array([[*k.pitch, k.drop, k.hip_back] for k in keys], dtype=np.float64)
        )
        self._balls, _ = _n_pose_feet(skel)
        counts: dict[str, int] = {}
        wins = []
        for i, k in enumerate(keys):
            if k.label is None:
                continue
            idx = counts.get(k.label, 0)
            counts[k.label] = idx + 1
            wins.append(CalibWindow(k.label, t0[i] + window_margin_s, t1[i] - window_margin_s, idx))
        self.windows = tuple(wins)
        self.key_times = (t0, t1)

    def upper_at(self, t: FloatArray) -> FloatArray:
        return np.stack([trk(t) for trk in self._upper], axis=1)

    def channels(self, t: FloatArray) -> Channels:
        ch = Channels.empty(t)
        ch.upper = self.upper_at(t)
        sc = self._scalars(t)
        L = self.skel.leg_length()
        for k in range(2):
            ankle, q = foot_from_ball(
                self.skel,
                k,
                np.broadcast_to(self._balls[k], (len(t), 3)),
                np.zeros(len(t)),
                sc[:, k],
            )
            ch.ankle[:, k] = ankle
            ch.foot_q[:, k] = q
        mean_ankle = ch.ankle.mean(axis=1)
        ch.root = np.stack(
            [mean_ankle[:, 0], mean_ankle[:, 1] + sc[:, 3], mean_ankle[:, 2] + L - sc[:, 2]], axis=1
        )
        ch.contact[:] = True
        return ch


def _upper_pose(**world: FloatArray) -> FloatArray:
    q = math3d.quat_identity((len(UPPER_SEGMENTS),))
    for name, val in world.items():
        q[UPPER[name]] = val
    return q


def _perturb(upper: FloatArray, rng: np.random.Generator, deg: float) -> FloatArray:
    if deg <= 0:
        return upper
    # the pelvis is not perturbed: with straight legs a tilted pelvis would move the hips out of
    # reach (legs and feet follow from the pelvis and are therefore unperturbed too)
    rv = rng.normal(0.0, math.radians(deg), size=(len(upper), 3))
    rv[UPPER["pelvis"]] = 0.0
    return math3d.quat_multiply(math3d.quat_from_rotvec(rv), upper)


def calibration_clip(skel: Skeleton, p: CalibSeqParams, rng: np.random.Generator) -> KeyframeClip:
    """N -> B (ski pose) -> N -> C (tiptoe) -> N with ``calib_pose`` windows."""
    pel = rot_x(math.radians(p.b_pelvis_tilt_deg))
    chest = rot_x(math.radians(p.b_chest_tilt_deg))
    head = rot_x(math.radians(p.b_head_tilt_deg))
    arm = rot_x(-math.radians(p.b_arm_raise_deg))
    b_upper = _upper_pose(
        pelvis=pel,
        chest=chest,
        head=head,
        L_upperarm=arm,
        R_upperarm=arm,
        L_forearm=arm,
        R_forearm=arm,
        L_hand=arm,
        R_hand=arm,
    )
    n_upper = math3d.quat_identity((len(UPPER_SEGMENTS),))
    heel = math.radians(p.c_heel_raise_deg)
    noise = p.pose_noise_deg
    keys = [
        KeyPose(_perturb(n_upper, rng, noise), p.n_first_hold_s, label="N"),
        KeyPose(
            _perturb(b_upper, rng, noise),
            p.hold_s,
            drop=p.b_crouch_m,
            hip_back=p.b_hip_back_m,
            label="B",
        ),
        KeyPose(_perturb(n_upper, rng, noise), p.hold_s, label="N"),
        KeyPose(_perturb(n_upper, rng, noise), p.hold_s, pitch=(heel, heel), label="C"),
        KeyPose(_perturb(n_upper, rng, noise), p.hold_s, label="N"),
    ]
    trans = [p.transition_s, p.transition_s, p.tiptoe_transition_s, p.tiptoe_transition_s]
    return KeyframeClip(skel, keys, trans, "calibration", p.window_margin_s)


class StaticClip(KeyframeClip):
    """N-pose stand with a small upper-body sway (legs and pelvis do not move)."""

    def __init__(self, skel: Skeleton, p: StaticParams) -> None:
        n_upper = math3d.quat_identity((len(UPPER_SEGMENTS),))
        super().__init__(skel, [KeyPose(n_upper, p.duration_s)], [], "static")
        self.p = p

    def channels(self, t: FloatArray) -> Channels:
        ch = super().channels(t)
        p = self.p
        amp = math.radians(p.sway_deg)
        env = smoothstep5(t / 1.0) * smoothstep5((self.duration - t) / 1.0)
        w = 2.0 * math.pi * p.sway_hz
        for j, name in enumerate(UPPER_SEGMENTS[1:], start=1):
            rv = np.stack(
                [
                    amp * env * np.sin(w * t + 0.7 * j),
                    amp * env * np.sin(1.3 * w * t + 1.1 * j),
                    amp * env * np.sin(0.8 * w * t + 0.3 * j),
                ],
                axis=1,
            )
            ch.upper[:, UPPER[name]] = math3d.quat_multiply(
                math3d.quat_from_rotvec(rv), ch.upper[:, UPPER[name]]
            )
        return ch


def elbow_clip(skel: Skeleton, p: ElbowParams) -> KeyframeClip:
    """Elbow flexion sweep through ``p.angles_deg`` (holds), first with the upper arms hanging,
    then raised forward by ``p.upperarm_raise_deg``."""
    keys = []
    for raise_deg in (0.0, p.upperarm_raise_deg):
        ua = rot_x(-math.radians(raise_deg))
        for a in p.angles_deg:
            fa = math3d.quat_multiply(ua, rot_x(-math.radians(a)))
            keys.append(
                KeyPose(
                    _upper_pose(
                        L_upperarm=ua,
                        R_upperarm=ua,
                        L_forearm=fa,
                        R_forearm=fa,
                        L_hand=fa,
                        R_hand=fa,
                    ),
                    p.hold_s,
                )
            )
    keys.append(KeyPose(math3d.quat_identity((len(UPPER_SEGMENTS),)), p.hold_s))
    return KeyframeClip(skel, keys, [p.transition_s] * (len(keys) - 1), "elbow")


# =========================================================================== gait engine
@dataclass
class Stance:
    """Foot pinned at ``ball`` (sole level) with heading ``yaw`` and heel pitch mode."""

    t0: float
    t1: float
    ball: FloatArray
    yaw: float | TimeFn = 0.0
    pitch: Literal["flat", "auto"] | TimeFn = "auto"
    auto_window: tuple[float, float] = (-math.inf, math.inf)


@dataclass
class Swing:
    """Foot in the air between two stances (world-space quintic + clearance bump)."""

    t0: float
    t1: float
    clearance: float = 0.06


@dataclass
class Flight:
    """Foot carried with the pelvis between two stances (optionally via a pelvis-relative
    ``mid_rel`` ankle position / ``mid_q`` foot orientation)."""

    t0: float
    t1: float
    mid_rel: FloatArray | None = None
    mid_q: FloatArray | None = None


Phase = Stance | Swing | Flight


class GaitClip(Clip):
    """Generic locomotion clip: pelvis functions + per-foot phase lists + upper-body function."""

    def __init__(
        self,
        skel: Skeleton,
        name: str,
        duration: float,
        root_fn: TimeFn,
        yaw_fn: TimeFn,
        upper_fn: Callable[[FloatArray, FloatArray, FloatArray], FloatArray],
        feet: tuple[list[Phase], list[Phase]],
        pelvis_fn: TimeFn | None = None,
        info: dict[str, Any] | None = None,
    ) -> None:
        self.skel = skel
        self.name = name
        self.duration = duration
        self.root_fn = root_fn
        self.yaw_fn = yaw_fn
        self.pelvis_fn = pelvis_fn or (lambda t: rot_z(yaw_fn(t)))
        self.upper_fn = upper_fn
        self.feet = feet
        self._info = info or {}
        L = skel.leg_length()
        self.l_soft = REACH_SOFT_FRACTION * L
        self.l_max = REACH_MAX_FRACTION * L
        self.l_swing = REACH_SWING_FRACTION * L
        self._hipoff = hip_offsets(skel)
        for k in range(2):
            ph = feet[k]
            if not isinstance(ph[0], Stance) or not isinstance(ph[-1], Stance):
                raise ValueError("foot phases must start and end with a stance")
            for a, b in itertools.pairwise(ph):
                if abs(a.t1 - b.t0) > 1e-9:
                    raise ValueError(f"foot {k}: phases not contiguous at {a.t1} / {b.t0}")

    def info(self) -> dict[str, Any]:
        return dict(self._info)

    # -- helpers ---------------------------------------------------------------------------------
    def hip(self, t: FloatArray, side: int) -> FloatArray:
        return self.root_fn(t) + math3d.quat_rotate(self.pelvis_fn(t), self._hipoff[side])

    def _stance_state(
        self, st: Stance, side: int, t: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """(ankle (N,3), pitch (N,), yaw (N,)) of a stance at times ``t`` (any times)."""
        yaw = st.yaw(t) if callable(st.yaw) else np.full(len(t), float(st.yaw))
        ball = np.broadcast_to(st.ball, (len(t), 3))
        if callable(st.pitch):
            pitch = st.pitch(t)
        elif st.pitch == "flat":
            pitch = np.zeros(len(t))
        else:
            pitch = solve_heel_pitch(
                self.skel, side, ball, yaw, self.hip(t, side), self.l_soft, self.l_max
            )
            inside = (t >= st.auto_window[0]) & (t <= st.auto_window[1])
            pitch = np.where(inside, pitch, 0.0)
        ankle, _ = foot_from_ball(self.skel, side, ball, yaw, pitch)
        return ankle, pitch, yaw

    def _state_vec(self, st: Stance, side: int) -> TimeFn:
        def f(t: FloatArray) -> FloatArray:
            a, p, y = self._stance_state(st, side, t)
            return np.concatenate([a, p[:, None], y[:, None]], axis=1)

        return f

    # -- evaluation ------------------------------------------------------------------------------
    def channels(self, t: FloatArray) -> Channels:
        t = np.asarray(t, dtype=np.float64)
        ch = Channels.empty(t)
        ch.root = self.root_fn(t)
        pel = self.pelvis_fn(t)
        ch.upper = self.upper_fn(t, ch.root, pel)
        ch.upper[:, UPPER["pelvis"]] = pel
        for side in range(2):
            phases = self.feet[side]
            hip = self.hip(t, side)
            free = np.zeros(len(t), dtype=bool)
            for i, ph in enumerate(phases):
                last = i == len(phases) - 1
                m = (t >= ph.t0) & ((t <= ph.t1) if last else (t < ph.t1))
                if i == 0:
                    m |= t < ph.t0
                if last:
                    m |= t > ph.t1
                if not np.any(m):
                    continue
                tm = t[m]
                if isinstance(ph, Stance):
                    ankle, pitch, yaw = self._stance_state(ph, side, tm)
                    ch.contact[m, side] = True
                    ch.knee_fwd[m, side] = heading_dir(yaw)
                    ch.ankle[m, side] = ankle
                    ch.foot_q[m, side] = qmul(rot_z(yaw), rot_x(pitch))
                    continue
                prev = phases[i - 1]
                nxt = phases[i + 1]
                assert isinstance(prev, Stance) and isinstance(nxt, Stance)
                free[m] = True
                if isinstance(ph, Swing):
                    ankle, q, yaw = self._swing(ph, prev, nxt, side, tm)
                    ch.knee_fwd[m, side] = heading_dir(yaw)
                else:
                    ankle, q = self._flight(ph, prev, nxt, side, tm)
                    ch.knee_fwd[m, side] = heading_dir(self.yaw_fn(tm))
                ch.ankle[m, side] = ankle
                ch.foot_q[m, side] = q
            if np.any(free):
                d = ch.ankle[free, side] - hip[free]
                n = np.linalg.norm(d, axis=1)
                n2 = soft_reach(n, self.l_max, self.l_swing)
                ch.ankle[free, side] = hip[free] + d * (n2 / n)[:, None]
        return ch

    def _swing(
        self, sw: Swing, a: Stance, b: Stance, side: int, t: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        fa, fb = self._state_vec(a, side), self._state_vec(b, side)
        p0, v0, a0 = numeric_derivatives(fa, sw.t0, DERIV_STEP_S)
        p1, v1, a1 = numeric_derivatives(fb, sw.t1, DERIV_STEP_S)
        # unwrap the yaw so the foot turns the short way
        p1 = p1.copy()
        p1[4] = p0[4] + math3d.wrap_angle(p1[4] - p0[4])
        T = sw.t1 - sw.t0
        x = quintic_hermite(p0, v0, a0, p1, v1, a1, T, t - sw.t0)
        x[:, 2] += sw.clearance * bump((t - sw.t0) / T)
        q = qmul(rot_z(x[:, 4]), rot_x(x[:, 3]))
        return x[:, :3], q, x[:, 4]

    def _flight(
        self, fl: Flight, a: Stance, b: Stance, side: int, t: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        def rel_state(st: Stance, tt: float) -> tuple[FloatArray, FloatArray]:
            ta = np.array([tt])
            ankle, pitch, yaw = self._stance_state(st, side, ta)
            pel = self.pelvis_fn(ta)
            rel = math3d.quat_rotate_inverse(pel, ankle - self.hip(ta, side))[0]
            q = qmul(math3d.quat_conjugate(pel), rot_z(yaw), rot_x(pitch))[0]
            return rel, q

        r0, q0 = rel_state(a, fl.t0)
        r1, q1 = rel_state(b, fl.t1)
        s = (t - fl.t0) / (fl.t1 - fl.t0)
        if fl.mid_rel is None:
            w = smoothstep5(s)
            rel = r0 + w[:, None] * (r1 - r0)
        else:
            w1, w2 = smoothstep5(2 * s), smoothstep5(2 * s - 1)
            rel = np.where(
                (s < 0.5)[:, None],
                r0 + w1[:, None] * (fl.mid_rel - r0),
                fl.mid_rel + w2[:, None] * (r1 - fl.mid_rel),
            )
        if fl.mid_q is None:
            qrel = math3d.quat_slerp(q0, q1, smoothstep5(s))
        else:
            qrel = np.where(
                (s < 0.5)[:, None],
                math3d.quat_slerp(q0, fl.mid_q, smoothstep5(2 * s)),
                math3d.quat_slerp(fl.mid_q, q1, smoothstep5(2 * s - 1)),
            )
        pel = self.pelvis_fn(t)
        ankle = self.hip(t, side) + math3d.quat_rotate(pel, rel)
        return ankle, math3d.quat_multiply(pel, qrel)


# =========================================================================== gait planning
@dataclass
class Footfall:
    """One step: ``side`` (0 L, 1 R) lands with its ball at ``ball`` and heading ``yaw``."""

    side: int
    ball: FloatArray
    yaw: float


def _ball_for(
    skel: Skeleton, side: int, center: FloatArray, yaw: float, floor: float
) -> FloatArray:
    """Ball position of a foot placed like in the N-pose relative to a body centre."""
    balls, _ = _n_pose_feet(skel)
    local = balls[side] - np.array([0.0, 0.0, balls[side][2]])
    off = math3d.quat_rotate(rot_z(yaw), local)
    return np.array([center[0] + off[0], center[1] + off[1], floor])


def _clamped_spline(t: FloatArray, y: FloatArray) -> TimeFn:
    """C2 spline with zero end velocities, constant outside the knots."""
    if len(t) == 1:
        return lambda tt: np.broadcast_to(y[0], (len(tt), *y.shape[1:])).copy()
    cs = CubicSpline(t, y, bc_type="clamped", axis=0)

    def f(tt: FloatArray) -> FloatArray:
        return np.asarray(cs(np.clip(tt, t[0], t[-1])), dtype=np.float64)

    return f


@dataclass
class GaitPlan:
    """Timed footsteps -> per-foot phases and pelvis key trajectories."""

    feet: tuple[list[Phase], list[Phase]]
    t_steps: FloatArray  # touchdown times t_1..t_n (t_0 = start of walking)
    t_start: float
    t_end: float  # last touchdown
    centers: FloatArray  # (n+1, 2) pelvis xy keys at t_0..t_n
    yaws: FloatArray  # (n+1,)
    floors: FloatArray  # (n+1,) mean floor height under the pelvis at the keys
    step_time: float
    stance_intervals: list[list[tuple[float, float]]] = field(default_factory=list)


def plan_gait(
    skel: Skeleton,
    footfalls: Sequence[Footfall],
    t_start: float,
    step_time: float,
    double_support: float,
    clearance: float,
    floor_of: Callable[[FloatArray], float] | None = None,
) -> GaitPlan:
    """Plan a gait from N-pose standing at the origin: step ``k`` (1-based) touches down at
    ``t_start + k * step_time``; its swing starts ``double_support * step_time`` after the previous
    touchdown."""
    balls0, _ = _n_pose_feet(skel)
    cur_ball = [balls0[0].copy(), balls0[1].copy()]
    cur_yaw = [0.0, 0.0]
    cur_t = [0.0, 0.0]
    phases: tuple[list[Phase], list[Phase]] = ([], [])
    D = double_support * step_time
    t_steps = []
    for k, ff in enumerate(footfalls, start=1):
        tk = t_start + k * step_time
        t_lift = tk - step_time + D
        s = ff.side
        phases[s].append(Stance(cur_t[s], t_lift, cur_ball[s].copy(), cur_yaw[s]))
        phases[s].append(Swing(t_lift, tk, clearance))
        cur_t[s] = tk
        cur_ball[s] = np.asarray(ff.ball, dtype=np.float64)
        cur_yaw[s] = ff.yaw
        t_steps.append(tk)
    t_end = t_steps[-1] if t_steps else t_start
    for s in range(2):
        phases[s].append(Stance(cur_t[s], math.inf, cur_ball[s].copy(), cur_yaw[s]))
    # pelvis keys: centre between the two feet at every touchdown
    centers = [np.zeros(2)]
    yaws = [0.0]
    floors = [0.0]
    last = [balls0[0].copy(), balls0[1].copy()]
    last_yaw = [0.0, 0.0]
    for ff in footfalls:
        last[ff.side] = np.asarray(ff.ball, dtype=np.float64)
        last_yaw[ff.side] = ff.yaw
        mid = 0.5 * (last[0] + last[1])
        back = math3d.quat_rotate(
            rot_z(0.5 * (last_yaw[0] + last_yaw[1])), np.array([0.0, -balls0[0][1], 0.0])
        )
        centers.append(mid[:2] + back[:2])
        y0 = last_yaw[0]
        yaws.append(y0 + 0.5 * math3d.wrap_angle(last_yaw[1] - y0))
        lo, hi = sorted((float(last[0][2]), float(last[1][2])))
        floors.append(lo + STEP_FLOOR_WEIGHT * (hi - lo))
    yw = np.unwrap(np.asarray(yaws))
    plan = GaitPlan(
        phases,
        np.asarray(t_steps),
        t_start,
        t_end,
        np.asarray(centers),
        yw,
        np.asarray(floors),
        step_time,
    )
    for s in range(2):
        plan.stance_intervals.append([(p.t0, p.t1) for p in phases[s] if isinstance(p, Stance)])
    return plan


def _finish_phases(plan: GaitPlan, duration: float, auto_window: tuple[float, float]) -> None:
    for s in range(2):
        ph = plan.feet[s]
        ph[0].t0 = 0.0  # type: ignore[union-attr]
        last = ph[-1]
        assert isinstance(last, Stance)
        last.t1 = duration
        for p in ph:
            if isinstance(p, Stance):
                p.auto_window = auto_window
        plan.stance_intervals[s] = [(p.t0, p.t1) for p in ph if isinstance(p, Stance)]


def _gait_root(
    skel: Skeleton,
    plan: GaitPlan,
    drop: float,
    settle_s: float,
    duration: float,
    bob: float,
    sway: float,
) -> tuple[TimeFn, TimeFn]:
    """Pelvis position and yaw functions for a planned gait."""
    tk = np.concatenate([[plan.t_start], plan.t_steps])
    xy = _clamped_spline(tk, plan.centers)
    fl = _clamped_spline(tk, plan.floors)
    yw = _clamped_spline(tk, plan.yaws)
    T = plan.step_time
    t_rise = duration - settle_s

    def env(t: FloatArray) -> FloatArray:
        return smoothstep5(t / settle_s) * (1.0 - smoothstep5((t - t_rise) / settle_s))

    def fade(t: FloatArray) -> FloatArray:
        return smoothstep5((t - plan.t_start) / T) * (1.0 - smoothstep5((t - plan.t_end + T) / T))

    def root(t: FloatArray) -> FloatArray:
        p = np.zeros((len(t), 3))
        p[:, :2] = xy(t)
        ph = math.pi * (t - plan.t_start) / T
        lat = math3d.quat_rotate(rot_z(yw(t)), np.array([1.0, 0.0, 0.0]))
        p[:, :2] += (sway * fade(t) * np.sin(ph))[:, None] * lat[:, :2]
        p[:, 2] = skel.root_height + fl(t) - drop * env(t) - bob * fade(t) * np.cos(2.0 * ph)
        return p

    return root, yw


def _walk_upper(
    p: WalkParams, plan: GaitPlan, first_side: int
) -> Callable[[FloatArray, FloatArray, FloatArray], FloatArray]:
    T = plan.step_time

    def fade(t: FloatArray) -> FloatArray:
        return smoothstep5((t - plan.t_start) / T) * (1.0 - smoothstep5((t - plan.t_end + T) / T))

    sgn = 1.0 if first_side == 1 else -1.0

    def upper(t: FloatArray, root: FloatArray, pel: FloatArray) -> FloatArray:
        n = len(t)
        out = math3d.quat_identity((n, len(UPPER_SEGMENTS)))
        f = fade(t)
        ph = math.pi * (t - plan.t_start) / T
        chest = qmul(pel, rot_z(sgn * math.radians(p.torso_twist_deg) * f * np.sin(ph)))
        out[:, UPPER["chest"]] = chest
        out[:, UPPER["head"]] = qmul(
            pel, rot_z(0.3 * sgn * math.radians(p.torso_twist_deg) * f * np.sin(ph))
        )
        amp = math.radians(p.arm_swing_deg)
        elbow = math.radians(p.elbow_bend_deg) * f
        for k, side in enumerate(SIDES):
            s = -sgn if k == 0 else sgn
            ang = s * amp * f * np.sin(ph)
            ua, fa = _arm_quats(chest, rot_x(ang), elbow)
            out[:, UPPER[f"{side}_upperarm"]] = ua
            out[:, UPPER[f"{side}_forearm"]] = fa
            out[:, UPPER[f"{side}_hand"]] = fa
        return out

    return upper


def _path_rounded_square(
    side: float, radius: float
) -> tuple[Callable[[float], tuple[FloatArray, float]], float]:
    """Arc-length parametrised square (left turns, rounded corners) starting at the origin in the
    middle of one side facing -Y and ending there with heading 2*pi."""
    half = 0.5 * side - radius
    segs: list[tuple[str, float]] = [("line", half)]
    for i in range(4):
        segs.append(("arc", 0.5 * math.pi * radius))
        segs.append(("line", side - 2 * radius if i < 3 else half))
    total = sum(length for _, length in segs)

    def at(s: float) -> tuple[FloatArray, float]:
        pos = np.zeros(2)
        yaw = 0.0
        rem = min(max(s, 0.0), total)
        for kind, length in segs:
            step = min(rem, length)
            d = heading_dir(yaw)[:2]
            if kind == "line":
                pos = pos + step * d
            else:
                left = heading_dir(yaw + 0.5 * math.pi)[:2]
                centre = pos + radius * left
                a = step / radius
                rel = pos - centre
                c, s_ = math.cos(a), math.sin(a)
                pos = centre + np.array([c * rel[0] - s_ * rel[1], s_ * rel[0] + c * rel[1]])
                yaw += a
            rem -= step
            if rem <= 0:
                break
        return pos, yaw

    return at, total


def walk_clip(skel: Skeleton, p: WalkParams) -> GaitClip:
    """Walk a ``square_side_m`` square (left turns, rounded corners) and stop at the origin."""
    radius = p.step_length_m * p.corner_steps / (0.5 * math.pi)
    path, total = _path_rounded_square(p.square_side_m, radius)
    n = max(2, round(total / p.step_length_m))
    step = total / n
    first = 1  # right foot first
    footfalls = []
    for k in range(1, n + 1):
        c, yaw = path(k * step)
        side = first if k % 2 == 1 else 1 - first
        footfalls.append(Footfall(side, _ball_for(skel, side, c, yaw, 0.0), yaw))
    c, yaw = path(total)
    last_side = footfalls[-1].side
    footfalls.append(Footfall(1 - last_side, _ball_for(skel, 1 - last_side, c, yaw, 0.0), yaw))
    plan = plan_gait(
        skel, footfalls, p.settle_s, p.step_time_s, p.double_support_fraction, p.swing_clearance_m
    )
    duration = plan.t_end + p.step_time_s + p.settle_s
    _finish_phases(plan, duration, (p.settle_s, plan.t_end))
    root, yaw_fn = _gait_root(skel, plan, p.pelvis_drop_m, p.settle_s, duration, p.bob_m, p.sway_m)
    info = {
        "path_length_m": total,
        "square_side_m": p.square_side_m,
        "corner_radius_m": radius,
        "n_steps": len(footfalls),
        "end_position": [float(x) for x in path(total)[0]],
    }
    return GaitClip(
        skel, "walk", duration, root, yaw_fn, _walk_upper(p, plan, first), plan.feet, info=info
    )


def stairs_clip(skel: Skeleton, p: WalkParams) -> GaitClip:
    """Approach steps, ``stair_count`` stairs step-over-step, a closing step on the landing."""
    footfalls = []
    first = 1
    y = 0.0
    side = first
    for _ in range(p.stair_approach_steps):
        y -= p.step_length_m * STAIR_APPROACH_STEP_FRACTION
        footfalls.append(Footfall(side, _ball_for(skel, side, np.array([0.0, y]), 0.0, 0.0), 0.0))
        side = 1 - side
    y_first_riser = y - STAIR_RISER_GAP_M
    heights = []
    for i in range(1, p.stair_count + 1):
        z = i * p.stair_rise_m
        heights.append(z)
        y_tread = y_first_riser - (i - 1) * p.stair_run_m - 0.5 * p.stair_run_m
        # ankle a little behind the middle of the tread
        c = np.array([0.0, y_tread + STAIR_ANKLE_BACK_M])
        footfalls.append(Footfall(side, _ball_for(skel, side, c, 0.0, z), 0.0))
        side = 1 - side
    footfalls.append(Footfall(side, _ball_for(skel, side, c, 0.0, heights[-1]), 0.0))
    plan = plan_gait(
        skel,
        footfalls,
        p.settle_s,
        p.step_time_s * STAIR_STEP_TIME_FACTOR,
        p.double_support_fraction,
        p.stair_clearance_m,
    )
    duration = plan.t_end + p.step_time_s + p.settle_s
    _finish_phases(plan, duration, (p.settle_s, plan.t_end))
    root, yaw_fn = _gait_root(
        skel,
        plan,
        p.pelvis_drop_m + STAIR_EXTRA_DROP_M,
        p.settle_s,
        duration,
        p.bob_m * 0.5,
        p.sway_m,
    )
    info = {
        "stair_heights_m": heights,
        "stair_rise_m": p.stair_rise_m,
        "stair_run_m": p.stair_run_m,
        "first_riser_y_m": y_first_riser,
    }
    return GaitClip(
        skel, "stairs", duration, root, yaw_fn, _walk_upper(p, plan, first), plan.feet, info=info
    )


def side_steps_clip(skel: Skeleton, p: DanceParams, w: WalkParams) -> GaitClip:
    """Dance part: side steps out and back with big arm swings, torso twist and head nods."""
    s = p.side_step_m
    seq = [(0, s), (1, s), (1, 0.0), (0, 0.0), (1, -s), (0, -s), (0, 0.0), (1, 0.0)]
    footfalls = [
        Footfall(side, _ball_for(skel, side, np.array([c, 0.0]), 0.0, 0.0), 0.0) for side, c in seq
    ]
    plan = plan_gait(
        skel, footfalls, w.settle_s, p.step_time_s, w.double_support_fraction, w.swing_clearance_m
    )
    duration = plan.t_end + p.step_time_s + w.settle_s
    _finish_phases(plan, duration, (w.settle_s, plan.t_end))
    root, yaw_fn = _gait_root(skel, plan, w.pelvis_drop_m, w.settle_s, duration, w.bob_m, 0.0)
    T = p.step_time_s

    def fade(t: FloatArray) -> FloatArray:
        return smoothstep5((t - plan.t_start) / T) * (1.0 - smoothstep5((t - plan.t_end) / T))

    def upper(t: FloatArray, r: FloatArray, pel: FloatArray) -> FloatArray:
        out = math3d.quat_identity((len(t), len(UPPER_SEGMENTS)))
        f = fade(t)
        ph = 2.0 * math.pi * p.arm_rate_hz * (t - plan.t_start)
        chest = qmul(pel, rot_z(math.radians(p.torso_twist_deg) * f * np.sin(0.5 * ph)))
        out[:, UPPER["chest"]] = chest
        out[:, UPPER["head"]] = qmul(chest, rot_x(math.radians(p.head_nod_deg) * f * np.sin(ph)))
        amp = math.radians(p.arm_swing_deg)
        for k, side in enumerate(SIDES):
            sg = 1.0 if k == 0 else -1.0
            ang = -amp * f * (0.6 + 0.4 * np.sin(ph + sg * 0.5 * math.pi))
            abd = sg * -0.4 * amp * f * (1.0 - np.cos(ph))
            ua_rel = qmul(rot_y(abd), rot_x(ang * np.sin(ph * 0.5 + k * math.pi)))
            ua, fa = _arm_quats(chest, ua_rel, 0.6 * amp * f * (1.0 + np.sin(ph)) * 0.5)
            out[:, UPPER[f"{side}_upperarm"]] = ua
            out[:, UPPER[f"{side}_forearm"]] = fa
            out[:, UPPER[f"{side}_hand"]] = fa
        return out

    return GaitClip(skel, "side_steps", duration, root, yaw_fn, upper, plan.feet)


def pirouette_clip(skel: Skeleton, p: DanceParams, w: WalkParams) -> GaitClip:
    """Dance part: pirouette on the right ball (relevé) with the left foot in passé."""
    balls, _ = _n_pose_feet(skel)
    hipoff = hip_offsets(skel)
    L = skel.leg_length()
    ball_r = balls[1]
    a_rel_r = -skel.foot_points_local("R")[1]  # ankle relative to the ball, foot frame
    settle = w.settle_s
    t_shift0, t_shift1 = settle, settle + 0.9
    t_spin0 = t_shift1 + 0.2
    t_spin1 = t_spin0 + p.spin_time_s
    t_back0, t_back1 = t_spin1 + 0.3, t_spin1 + 1.2
    duration = t_back1 + 0.3 + settle
    t_rise = duration - settle
    releve = math.radians(p.releve_deg)
    turns = 2.0 * math.pi * p.spin_turns

    def shift(t: FloatArray) -> FloatArray:
        return smoothstep5((t - t_shift0) / (t_shift1 - t_shift0)) * (
            1.0 - smoothstep5((t - t_back0) / (t_back1 - t_back0))
        )

    def yaw_fn(t: FloatArray) -> FloatArray:
        return turns * smoothstep5((t - t_spin0) / (t_spin1 - t_spin0))

    def pitch_r(t: FloatArray) -> FloatArray:
        return releve * shift(t)

    def leg_len(t: FloatArray) -> FloatArray:
        env = smoothstep5(t / settle) * (1.0 - smoothstep5((t - t_rise) / settle))
        base = L - w.pelvis_drop_m * env
        return base + (PIROUETTE_LEG_FRACTION * L - base) * shift(t)

    def root_fn(t: FloatArray) -> FloatArray:
        yaw = yaw_fn(t)
        q = rot_z(yaw)
        ankle, _ = foot_from_ball(skel, 1, np.broadcast_to(ball_r, (len(t), 3)), yaw, pitch_r(t))
        rel_spin = math3d.quat_rotate(q, (a_rel_r - hipoff[1]) * np.array([1.0, 1.0, 0.0]))
        target_xy = ball_r[:2] + PIROUETTE_AXIS_BLEND * rel_spin[:, :2]
        xy = shift(t)[:, None] * target_xy  # from the origin to the spin axis
        hip_xy = xy + math3d.quat_rotate(q, hipoff[1])[:, :2]
        horiz = np.linalg.norm(hip_xy - ankle[:, :2], axis=1)
        z = ankle[:, 2] + np.sqrt(np.maximum(leg_len(t) ** 2 - horiz**2, 0.0))
        return np.concatenate([xy, z[:, None]], axis=1)

    t_lift, t_land = t_shift1 - 0.4, t_back0 + 0.3
    passe_rel = np.array([-0.06, -0.12, -0.42])
    passe_q = rot_x(0.6)
    feet: tuple[list[Phase], list[Phase]] = (
        [
            Stance(0.0, t_lift, balls[0], 0.0, "auto", (settle, t_lift)),
            Flight(t_lift, t_land, passe_rel, passe_q),
            Stance(t_land, duration, balls[0], 0.0, "auto", (t_land, t_rise)),
        ],
        [Stance(0.0, duration, ball_r, yaw_fn, pitch_r)],
    )

    def upper(t: FloatArray, r: FloatArray, pel: FloatArray) -> FloatArray:
        out = math3d.quat_identity((len(t), len(UPPER_SEGMENTS)))
        out[:, UPPER["chest"]] = pel
        out[:, UPPER["head"]] = pel
        sh = shift(t)
        for k, side in enumerate(SIDES):
            sg = 1.0 if k == 0 else -1.0
            ua_rel = qmul(rot_y(-sg * 0.35 * sh), rot_x(-1.0 * sh))
            ua, fa = _arm_quats(pel, ua_rel, 1.2 * sh)
            out[:, UPPER[f"{side}_upperarm"]] = ua
            out[:, UPPER[f"{side}_forearm"]] = fa
            out[:, UPPER[f"{side}_hand"]] = fa
        return out

    info = {"spin_turns": p.spin_turns, "spin_t0_s": t_spin0, "spin_t1_s": t_spin1}
    return GaitClip(skel, "pirouette", duration, root_fn, yaw_fn, upper, feet, info=info)


def windmill_clip(skel: Skeleton, p: DanceParams, w: WalkParams) -> GaitClip:
    """Dance part: windmill arm circles with knee bounces and head nods."""
    balls, _ = _n_pose_feet(skel)
    settle = w.settle_s
    ta, tb = settle, settle + p.windmill_s
    half = 0.5 / p.windmill_hz
    n_turns = max(1, round(p.windmill_hz * (tb - ta - half)))
    duration = tb + settle + 0.2
    t_rise = duration - settle

    def env(t: FloatArray) -> FloatArray:
        return smoothstep5(t / settle) * (1.0 - smoothstep5((t - t_rise) / settle))

    def fade(t: FloatArray) -> FloatArray:
        return smoothstep5((t - ta) / 0.5) * (1.0 - smoothstep5((t - tb + 0.5) / 0.5))

    def root_fn(t: FloatArray) -> FloatArray:
        z = (
            skel.root_height
            - w.pelvis_drop_m * env(t)
            - 0.03 * fade(t) * 0.5 * (1.0 - np.cos(4.0 * math.pi * p.windmill_hz * (t - ta)))
        )
        return np.stack([np.zeros(len(t)), np.zeros(len(t)), z], axis=1)

    def yaw_fn(t: FloatArray) -> FloatArray:
        return np.zeros(len(t))

    def upper(t: FloatArray, r: FloatArray, pel: FloatArray) -> FloatArray:
        out = math3d.quat_identity((len(t), len(UPPER_SEGMENTS)))
        f = fade(t)
        chest = qmul(
            pel, rot_x(0.15 * f), rot_z(0.3 * f * np.sin(2 * math.pi * p.windmill_hz * (t - ta)))
        )
        out[:, UPPER["chest"]] = chest
        out[:, UPPER["head"]] = qmul(
            chest,
            rot_x(
                math.radians(p.head_nod_deg) * f * np.sin(4 * math.pi * p.windmill_hz * (t - ta))
            ),
        )
        for k, side in enumerate(SIDES):
            t0 = ta + k * half
            t1 = tb - (1 - k) * half
            ang = -2.0 * math.pi * n_turns * smoothstep5((t - t0) / (t1 - t0))
            sg = 1.0 if k == 0 else -1.0
            ua_rel = qmul(rot_y(-sg * 0.25 * f), rot_x(ang))
            ua, fa = _arm_quats(chest, ua_rel, 0.2 * f)
            out[:, UPPER[f"{side}_upperarm"]] = ua
            out[:, UPPER[f"{side}_forearm"]] = fa
            out[:, UPPER[f"{side}_hand"]] = fa
        return out

    feet: tuple[list[Phase], list[Phase]] = (
        [Stance(0.0, duration, balls[0], 0.0, "flat")],
        [Stance(0.0, duration, balls[1], 0.0, "flat")],
    )
    return GaitClip(skel, "windmill", duration, root_fn, yaw_fn, upper, feet)


def jump_clip(skel: Skeleton, p: JumpParams, w: WalkParams) -> GaitClip:
    """``p.count`` vertical jumps with arm swing.  Pelvis is ballistic in flight."""
    g = STANDARD_GRAVITY
    balls, ankles = _n_pose_feet(skel)
    L = skel.leg_length()
    l_soft = REACH_SOFT_FRACTION * L
    l_max = REACH_MAX_FRACTION * L
    ah = float(ankles[0][2])
    z_stand = skel.root_height
    z_crouch = z_stand - p.crouch_m
    z_to = ah + l_soft + TAKEOFF_SOFT_WIDTHS * (l_max - l_soft)
    v0 = math.sqrt(2.0 * g * p.height_m)
    t_air = 2.0 * v0 / g
    t_push = JUMP_PHASE_TIME_FACTOR * (z_to - z_crouch) / v0
    t_land = t_push
    # segments of the pelvis height: (t0, duration, kind, data)
    pieces: list[tuple[float, float, str, tuple[float, ...]]] = []
    t = 0.0
    takeoffs, landings = [], []
    arm_keys_t: list[float] = [0.0]
    arm_keys_v: list[float] = [0.0]
    for _ in range(p.count):
        pieces.append((t, p.rest_s, "hold", (z_stand,)))
        t += p.rest_s
        pieces.append((t, p.crouch_s, "quintic", (z_stand, 0.0, 0.0, z_crouch, 0.0, 0.0)))
        arm_keys_t += [t, t + p.crouch_s]
        arm_keys_v += [0.0, 0.6]
        t += p.crouch_s
        pieces.append((t, t_push, "quintic", (z_crouch, 0.0, 0.0, z_to, v0, -g)))
        t += t_push
        takeoffs.append(t)
        arm_keys_t += [t + 0.5 * t_air]
        arm_keys_v += [-1.0]
        pieces.append((t, t_air, "ballistic", (z_to, v0)))
        t += t_air
        landings.append(t)
        pieces.append((t, t_land, "quintic", (z_to, -v0, -g, z_crouch, 0.0, 0.0)))
        t += t_land
        arm_keys_t += [t]
        arm_keys_v += [-0.2]
        pieces.append((t, p.recover_s, "quintic", (z_crouch, 0.0, 0.0, z_stand, 0.0, 0.0)))
        t += p.recover_s
        arm_keys_t += [t]
        arm_keys_v += [0.0]
    pieces.append((t, p.rest_s, "hold", (z_stand,)))
    duration = t + p.rest_s
    starts = np.array([pc[0] for pc in pieces])

    def z_fn(tt: FloatArray) -> FloatArray:
        out = np.full(len(tt), z_stand)
        idx = np.clip(np.searchsorted(starts, tt, side="right") - 1, 0, len(pieces) - 1)
        for i, (t0, dur, kind, d) in enumerate(pieces):
            m = idx == i
            if not np.any(m):
                continue
            tau = np.clip(tt[m] - t0, 0.0, dur)
            if kind == "hold":
                out[m] = d[0]
            elif kind == "ballistic":
                out[m] = d[0] + d[1] * tau - 0.5 * g * tau * tau
            else:
                out[m] = quintic_hermite(d[0], d[1], d[2], d[3], d[4], d[5], dur, tau)
        return out

    def root_fn(tt: FloatArray) -> FloatArray:
        return np.stack([np.zeros(len(tt)), np.zeros(len(tt)), z_fn(tt)], axis=1)

    def yaw_fn(tt: FloatArray) -> FloatArray:
        return np.zeros(len(tt))

    kt = np.asarray([*arm_keys_t, duration])
    kv = np.asarray([*arm_keys_v, 0.0])[:, None]
    arm_track = KeyTrack(kt, kt, kv)

    def upper(tt: FloatArray, r: FloatArray, pel: FloatArray) -> FloatArray:
        out = math3d.quat_identity((len(tt), len(UPPER_SEGMENTS)))
        out[:, UPPER["chest"]] = pel
        out[:, UPPER["head"]] = pel
        a = arm_track(tt)[:, 0] * math.radians(p.arm_swing_deg)
        for side in SIDES:
            ua, fa = _arm_quats(pel, rot_x(a), 0.3 * np.abs(a))
            out[:, UPPER[f"{side}_upperarm"]] = ua
            out[:, UPPER[f"{side}_forearm"]] = fa
            out[:, UPPER[f"{side}_hand"]] = fa
        return out

    feet: tuple[list[Phase], list[Phase]] = ([], [])
    # auto heel pitch only during push-off (crouch end -> takeoff) and the landing absorption
    bounds = [0.0, *[x for pair in zip(takeoffs, landings, strict=True) for x in pair], duration]
    for s in range(2):
        for j in range(len(takeoffs) + 1):
            t0, t1 = bounds[2 * j], bounds[2 * j + 1]
            windows = []
            if j > 0:
                windows.append((t0, t0 + t_land))
            if j < len(takeoffs):
                windows.append((t1 - t_push, t1))
            feet[s].append(Stance(t0, t1, balls[s], 0.0, _AutoWindows(windows)))  # type: ignore[arg-type]
            if j < len(takeoffs):
                feet[s].append(Flight(t1, bounds[2 * j + 2]))
    info = {
        "takeoff_s": takeoffs,
        "landing_s": landings,
        "airtime_s": t_air,
        "jump_height_m": p.height_m,
    }
    clip = GaitClip(skel, "jump", duration, root_fn, yaw_fn, upper, feet, info=info)
    # resolve the "two windows" pitch functions now that the clip (hip function) exists
    for s in range(2):
        for ph in feet[s]:
            if isinstance(ph, Stance) and isinstance(ph.pitch, _AutoWindows):
                ph.pitch = ph.pitch.bind(clip, s, ph)
    return clip


class _AutoWindows:
    """Auto heel pitch active only inside the given time windows (bound to a clip later)."""

    def __init__(self, windows: Sequence[tuple[float, float]]) -> None:
        self.w = tuple(windows)

    def bind(self, clip: GaitClip, side: int, st: Stance) -> TimeFn:
        windows = self.w

        def f(t: FloatArray) -> FloatArray:
            ball = np.broadcast_to(st.ball, (len(t), 3))
            yaw = np.zeros(len(t))
            pitch = solve_heel_pitch(
                clip.skel, side, ball, yaw, clip.hip(t, side), clip.l_soft, clip.l_max
            )
            inside = np.zeros(len(t), dtype=bool)
            for a, b in windows:
                inside |= (t >= a) & (t <= b)
            return np.where(inside, pitch, 0.0)

        return f


# =========================================================================== session
@dataclass
class MotionTruth:
    """Ground truth sampled on a time grid (seconds, session time)."""

    t: FloatArray
    root_pos: FloatArray
    seg_quat: FloatArray
    contacts: NDArray[np.bool_]
    ball: FloatArray  # (N, 2, 3) ball points
    heel: FloatArray  # (N, 2, 3)


class Session:
    """Clips played back to back; ``t = 0`` is the start of the first clip."""

    def __init__(self, skel: Skeleton, clips: Sequence[Clip], name: str) -> None:
        self.skel = skel
        self.clips = list(clips)
        self.name = name
        self.starts = np.cumsum([0.0] + [c.duration for c in self.clips[:-1]])
        self.duration = float(sum(c.duration for c in self.clips))

    @property
    def windows(self) -> list[CalibWindow]:
        out = []
        for c, t0 in zip(self.clips, self.starts, strict=True):
            out += [CalibWindow(w.pose, w.t0 + t0, w.t1 + t0, w.index) for w in c.windows]
        return out

    def info(self) -> dict[str, Any]:
        out: dict[str, Any] = {"clips": []}
        for c, t0 in zip(self.clips, self.starts, strict=True):
            out["clips"].append(
                {
                    "name": c.name,
                    "t0_s": float(t0),
                    "duration_s": c.duration,
                    **_shift_info(c.info(), float(t0)),
                }
            )
        return out

    def channels(self, t: FloatArray) -> Channels:
        t = np.asarray(t, dtype=np.float64)
        ch = Channels.empty(t)
        tc = np.clip(t, 0.0, self.duration)
        idx = np.clip(np.searchsorted(self.starts, tc, side="right") - 1, 0, len(self.clips) - 1)
        for i, (c, t0) in enumerate(zip(self.clips, self.starts, strict=True)):
            m = idx == i
            if np.any(m):
                ch.assign(m, c.channels(np.clip(tc[m] - t0, 0.0, c.duration)))
        return ch

    def truth(self, t: FloatArray) -> MotionTruth:
        ch = self.channels(t)
        q = assemble(self.skel, ch)
        fp = self.skel.foot_contact_points(ch.root, q)
        return MotionTruth(
            np.asarray(t, dtype=np.float64), ch.root, q, ch.contact, fp[:, :, 1], fp[:, :, 0]
        )


def _shift_info(info: dict[str, Any], t0: float) -> dict[str, Any]:
    out = {}
    for k, v in info.items():
        if k.endswith("_s") and k not in ("airtime_s",):
            if isinstance(v, list):
                out[k] = [float(x) + t0 for x in v]
            else:
                out[k] = float(v) + t0
        else:
            out[k] = v
    return out


def build_session(
    skel: Skeleton,
    motion: str,
    params: SimParams,
    rng: np.random.Generator,
    with_calibration: bool = True,
) -> Session:
    """Calibration sequence (optional) followed by the named motion."""
    if motion not in MOTIONS:
        raise ValueError(f"unknown motion {motion!r}; choose from {MOTIONS}")
    clips: list[Clip] = []
    if with_calibration or motion == "calibration":
        clips.append(calibration_clip(skel, params.calib, rng))
    w = params.walk
    if motion == "static":
        clips.append(StaticClip(skel, params.static))
    elif motion == "walk":
        clips.append(walk_clip(skel, w))
    elif motion == "stairs":
        clips.append(stairs_clip(skel, w))
    elif motion == "jump":
        clips.append(jump_clip(skel, params.jump, w))
    elif motion == "elbow":
        clips.append(elbow_clip(skel, params.elbow))
    elif motion == "dance":
        one_jump = JumpParams(**{**params.jump.__dict__, "count": 1})
        clips += [
            side_steps_clip(skel, params.dance, w),
            pirouette_clip(skel, params.dance, w),
            jump_clip(skel, one_jump, w),
            windmill_clip(skel, params.dance, w),
        ]
    return Session(skel, clips, motion)
