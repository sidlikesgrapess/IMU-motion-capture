"""Foot contact detection (SPEC 9.6) and pinned-point selection.

Per foot a SHOE-style detector (Skog et al. 2010: windowed energy of the angular rate and of the
specific-force deviation from gravity) on the **foot** node, falling back to the **shin** node
(thresholds x ``shin_threshold_scale``) when the foot node is missing:

* features over ``window_ms`` (centred on the evaluation instant, using the samples the solver
  latency already holds): ``G = rms |gyro|`` and ``A = rms (|acc| - g)``;
* height term: lowest foot point (heel / ball) above the ground estimate of the root KF,
  allowing a step of ``height_step_allowance_m`` (a stair is higher than the current ground);
* kinematic foot speed (root KF velocity + segment angular rates, slower of heel / ball): a foot
  faster than ``foot_speed_max_ms`` cannot enter stance; one slower than ``foot_speed_enter_ms``
  enters as soon as the inertial features are inside their exit band (earlier touchdown), and a
  stance foot that slow needs ``stationary_exit_factor`` x the acceleration exit threshold to
  leave (short spikes at heel-rise onset);
* hysteresis: swing -> stance when all features are below their ``*_enter`` thresholds, stance ->
  swing when any exceeds its ``*_exit`` threshold, but never before ``min_stance_ms``;
* rolling: a stance foot may pitch about its pinned point (heel strike roll-down, heel rise
  before toe-off, relevé) at several rad/s while its specific force stays ~g, so with
  ``stance_ignore_pitch_rate`` the exit test uses the gyro without its component about the foot's
  lateral axis; swing then starts at toe-off, when the foot accelerates away (``acc_dev_exit``);
* flight (pelvis free fall, ``root_kf.flight_acc_g`` for ``flight_min_ms``, detected by the
  caller): both feet swing; when it ends, feet below ``landing_height_m`` land immediately (the
  impact spike would otherwise delay the landing);
* support (``require_support``): unless in flight, at least one foot is in stance; a stance foot
  cannot leave when the other one is in swing, and if neither is in stance the more stance-like
  foot is put down.  This keeps a spinning support foot (pirouette, pivot turn) and a push-off
  with a rolling foot pinned;
* FSR hook (``fsr_hook``): :meth:`ContactDetector.feed_fsr` readings, when recent, replace the
  inertial decision (flight still wins).

Pinned point: the heel when the toes are up (heel strike), the ball when the heel is up (push-off,
tiptoe, relevé), decided by the heel-ball height difference from the foot orientation with
``pivot_switch_m`` hysteresis; a flat foot keeps the current point (``ball`` at a flat landing).
A switch is reported so the root KF re-pins at the new point without a jump.

The probability output is soft (``stance_prob``): ``0.5 + 0.5 p`` in stance, ``0.49 p`` in swing,
where ``p`` is how far the features are below their exit thresholds; ``>= 0.5`` <=> stance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .config import US_PER_MS, ContactsConfig

N_FEET: int = 2
PIN_HEEL: int = 0
PIN_BALL: int = 1
#: Contact probability bands (see module docstring).
STANCE_PROB_FLOOR: float = 0.5
SWING_PROB_CEIL: float = 0.49
#: Guards the height score against a degenerate enter/exit band.
HEIGHT_BAND_EPS_M: float = 1e-9


@dataclass(frozen=True)
class FootFeatures:
    """Detector inputs of one foot for one tick."""

    gyro_rms: float  #: rad/s over the window (nan if no node)
    acc_dev_rms: float  #: m/s^2
    height_m: float  #: lowest foot point above the ground estimate
    heel_minus_ball_m: float  #: heel height - ball height (foot orientation only)
    from_shin: bool = False  #: features come from the shin node (foot node missing)
    gyro_roll_free_rms: float = math.nan  #: gyro without the pitch (lateral-axis) component
    speed_ms: float = math.nan  #: slower of heel / ball, root KF velocity + kinematics

    def exit_gyro(self, ignore_pitch: bool) -> float:
        """Gyro feature of the stance -> swing test (rolling about the pinned point allowed)."""
        if ignore_pitch and math.isfinite(self.gyro_roll_free_rms):
            return self.gyro_roll_free_rms
        return self.gyro_rms

    @property
    def available(self) -> bool:
        return math.isfinite(self.gyro_rms) and math.isfinite(self.acc_dev_rms)


@dataclass
class ContactState:
    """Detector output of one tick (arrays are per foot [L, R])."""

    stance: NDArray[np.bool_]
    prob: NDArray[np.float64]
    pin: NDArray[np.int64]  #: PIN_HEEL / PIN_BALL
    onset: NDArray[np.bool_]  #: stance started this tick
    switched: NDArray[np.bool_]  #: pinned point changed this tick (stance continues)
    age_s: NDArray[np.float64]  #: time in the current stance (0 in swing)
    flight: bool


class ContactDetector:
    """Per-foot stance detection with hysteresis (see module docstring)."""

    def __init__(self, cfg: ContactsConfig, dt_s: float) -> None:
        self.cfg = cfg
        self.dt = float(dt_s)
        self._min_stance_s = cfg.min_stance_ms / US_PER_MS
        self._fsr_max_age_us = cfg.fsr_max_age_ms * US_PER_MS
        self._fsr: list[tuple[int, float] | None] = [None] * N_FEET
        self.reset()

    def reset(self, stance: bool = True) -> None:
        """Both feet in stance (or swing), ball pinned, no flight."""
        self.stance = np.full(N_FEET, stance)
        self.pin = np.full(N_FEET, PIN_BALL, dtype=np.int64)
        self.age = np.zeros(N_FEET)
        self.flight = False
        self.n_flights = 0
        self._fresh = True  #: first update after a reset reports stance onsets

    # ------------------------------------------------------------------------------------- FSR
    def feed_fsr(self, side: int, t_us: int, stance_prob: float) -> None:
        """Insole pressure reading of foot ``side`` (0 L, 1 R) as a stance probability 0..1."""
        self._fsr[side] = (int(t_us), float(stance_prob))

    def _fsr_value(self, side: int, t_us: int) -> float | None:
        if not self.cfg.fsr_hook:
            return None
        v = self._fsr[side]
        if v is None or abs(t_us - v[0]) > self._fsr_max_age_us:
            return None
        return v[1]

    # --------------------------------------------------------------------------------- scoring
    def _soft(self, f: FootFeatures) -> float:
        """0 (clearly swing) .. 1 (clearly stance) from the feature margins."""
        c = self.cfg
        k = c.shin_threshold_scale if f.from_shin else 1.0
        u = max(
            (f.gyro_rms - k * c.gyro_enter_rads) / (k * (c.gyro_exit_rads - c.gyro_enter_rads)),
            (f.acc_dev_rms - k * c.acc_dev_enter_ms2)
            / (k * (c.acc_dev_exit_ms2 - c.acc_dev_enter_ms2)),
            (f.height_m - c.height_enter_m - c.height_step_allowance_m)
            / max(c.height_exit_m - c.height_enter_m, HEIGHT_BAND_EPS_M),
        )
        return float(np.clip(1.0 - u, 0.0, 1.0))

    def _enter_ok(self, f: FootFeatures) -> bool:
        c = self.cfg
        k = c.shin_threshold_scale if f.from_shin else 1.0
        if not f.available or f.height_m >= c.height_enter_m + c.height_step_allowance_m:
            return False
        slow = math.isfinite(f.speed_ms) and f.speed_ms < c.foot_speed_enter_ms
        if math.isfinite(f.speed_ms) and f.speed_ms > c.foot_speed_max_ms:
            return False  # clearly moving (e.g. a foot rising at gait initiation)
        if f.gyro_rms < k * c.gyro_enter_rads and f.acc_dev_rms < k * c.acc_dev_enter_ms2:
            return True
        # kinematic entry: the foot has (almost) stopped; inertial features within the exit band
        return (
            slow
            and f.exit_gyro(c.stance_ignore_pitch_rate) < k * c.gyro_exit_rads
            and f.acc_dev_rms < k * c.acc_dev_exit_ms2
        )

    def _exit_now(self, f: FootFeatures) -> bool:
        c = self.cfg
        k = c.shin_threshold_scale if f.from_shin else 1.0
        if not f.available:
            return False  # no information: keep the state
        if self._lifted(f):
            return True
        acc_exit = k * c.acc_dev_exit_ms2
        if math.isfinite(f.speed_ms) and f.speed_ms < c.foot_speed_enter_ms:
            acc_exit *= c.stationary_exit_factor  # the pinned point is not moving
        return (
            f.exit_gyro(c.stance_ignore_pitch_rate) > k * c.gyro_exit_rads
            or f.acc_dev_rms > acc_exit
        )

    def _lifted(self, f: FootFeatures) -> bool:
        c = self.cfg
        return f.height_m > c.height_exit_m + c.height_step_allowance_m

    # ---------------------------------------------------------------------------------- update
    def update(
        self, t_us: int, feet: tuple[FootFeatures, FootFeatures], flight: bool
    ) -> ContactState:
        """One tick.  ``flight``: the pelvis is in confirmed free fall."""
        c = self.cfg
        was = self.stance.copy()
        prev_pin = self.pin.copy()
        landed = self.flight and not flight
        if flight and not self.flight:
            self.n_flights += 1
        self.flight = flight
        soft = np.array([self._soft(f) if f.available else 0.5 for f in feet])
        new = was.copy()
        if flight:
            new[:] = False
        else:
            for s in range(N_FEET):
                f = feet[s]
                fsr = self._fsr_value(s, t_us)
                if fsr is not None:
                    new[s] = fsr >= c.fsr_threshold
                    soft[s] = fsr
                    continue
                if landed and f.height_m < c.landing_height_m:
                    new[s] = True
                elif was[s]:
                    if self._lifted(f) or (self.age[s] >= self._min_stance_s and self._exit_now(f)):
                        new[s] = False
                elif self._enter_ok(f):
                    new[s] = True
            if c.require_support and not new.any():
                cand = [s for s in range(N_FEET) if not self._lifted(feet[s])]
                if cand:
                    # prefer a foot that was already in stance, then the more stance-like one
                    best = max(cand, key=lambda s: (bool(was[s]), soft[s], -s))
                    new[best] = True
        onset = new & (~was | self._fresh)
        self._fresh = False
        switched = np.zeros(N_FEET, dtype=bool)
        for s in range(N_FEET):
            if not new[s]:
                self.age[s] = 0.0
                continue
            dz = feet[s].heel_minus_ball_m
            if onset[s]:
                self.pin[s] = PIN_HEEL if dz < -c.pivot_switch_m else PIN_BALL
                self.age[s] = 0.0
            else:
                self.age[s] += self.dt
                if dz > c.pivot_switch_m:
                    self.pin[s] = PIN_BALL
                elif dz < -c.pivot_switch_m:
                    self.pin[s] = PIN_HEEL
                switched[s] = self.pin[s] != prev_pin[s]
        self.stance = new
        prob = np.where(
            new, STANCE_PROB_FLOOR + (1.0 - STANCE_PROB_FLOOR) * soft, SWING_PROB_CEIL * soft
        )
        if flight:
            prob[:] = 0.0
        return ContactState(
            stance=new.copy(),
            prob=prob,
            pin=self.pin.copy(),
            onset=onset,
            switched=switched,
            age_s=self.age.copy(),
            flight=flight,
        )


def window_features(
    gyr: NDArray[np.float64], acc: NDArray[np.float64], g: float
) -> tuple[float, float]:
    """``(rms |gyro|, rms (|acc| - g))`` of window samples ``(n, 3)``; nan when empty."""
    if gyr.shape[0] == 0:
        return math.nan, math.nan
    gyro_rms = float(np.sqrt(np.mean(np.sum(gyr * gyr, axis=1))))
    dev = np.linalg.norm(acc, axis=1) - g
    return gyro_rms, float(np.sqrt(np.mean(dev * dev)))
