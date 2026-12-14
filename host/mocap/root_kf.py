"""Root (pelvis joint) position Kalman filter (SPEC 9.7).

State ``x = [p, v]`` (W, metres, m/s), covariance ``P`` (6x6).  One :meth:`RootKF.predict` per
100 Hz tick with the pelvis acceleration ``a_w = R(q_pelvis_sensor) a_s - g e_z`` (chest node as
fallback, zero acceleration with ``no_accel_noise_ms2`` if neither exists).  Measurements:

* **A, phone** (:meth:`RootKF.update_phone`): phone pose -> mount segment pose -> FK lever arm ->
  ``p_root``; ``sigma = phone_sigma_m`` (x ``phone_limited_inflation`` while LIMITED, x
  ``secondary_phone_sigma_factor`` for the non-preferred phone when both are fused; skipped while
  not tracking).  Chi-square innovation gate (``innovation_gate_chi2``, 3 DOF), two-level: above
  it the measurement noise is inflated by ``NIS / gate`` (it still pulls, but cannot make the
  state jump), above ``gate * innovation_gate_hard_factor`` it is rejected as an outlier.  A
  phone that has been rejected continuously for ``phone_gate_reset_s`` is accepted with a
  re-initialisation of the position (and the stance pins move with it), so the filter cannot
  lock itself out.
* **B, stance pinning** (:meth:`RootKF.update_stance`): the pinned point of every stance foot is
  fixed in W, so ``p_root = pin - (pin relative to the root by FK)``, ``sigma = base + growth *
  (time since the last phone update)`` capped at ``stance_sigma_max_m``; plus a zero-velocity
  pseudo-measurement of the pinned point: ``v_root = -(velocity of the pin relative to the root)``
  from the segment angular rates (``zupt_sigma_ms``).
* **Flight**: no stance -> predict only (with ``flight_accel_noise_ms2``).
* **Ground height**: a new pin is placed at its predicted position.  Its height is the current
  ground height when within ``ground_snap_m`` of it; otherwise (a step / stair) it is the predicted
  height when a phone update is recent (``ground_follow_phone``, ``phone_ground_max_age_s``) or
  ``no_phone_steps`` is set, else the ground height is held (SPEC: "held at the last stance
  height").  The ground height is the height of the most recent pin.
* When the pinned point of a stance foot moves (heel <-> ball, see :mod:`mocap.contacts`), the new
  pin is placed at the new point's predicted position at the same height: no jump.

Innovation statistics per measurement source are exposed in :attr:`RootKF.innov`.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from .config import RootKfConfig

FloatArray = NDArray[np.float64]

STATE_DIM: int = 6
POS: slice = slice(0, 3)
VEL: slice = slice(3, 6)
N_FEET: int = 2
#: Variance floor added to the innovation covariance diagonal (numerical safety).
S_FLOOR: float = 1e-12


@dataclass
class InnovationStats:
    """Rolling innovation statistics of one measurement source."""

    window: int
    n_updates: int = 0
    n_rejected: int = 0
    n_soft_gated: int = 0  #: accepted with inflated noise (NIS above the gate)
    last_norm_m: float = math.nan
    last_nis: float = math.nan
    _norms: deque[float] = field(default_factory=deque)
    _nis: deque[float] = field(default_factory=deque)

    def add(self, norm: float, nis: float, accepted: bool) -> None:
        self.last_norm_m = norm
        self.last_nis = nis
        if accepted:
            self.n_updates += 1
        else:
            self.n_rejected += 1
        self._norms.append(norm)
        self._nis.append(nis)
        while len(self._norms) > self.window:
            self._norms.popleft()
            self._nis.popleft()

    @property
    def rms_m(self) -> float:
        """RMS innovation norm over the window."""
        if not self._norms:
            return math.nan
        a = np.asarray(self._norms)
        return float(np.sqrt(np.mean(a * a)))

    @property
    def mean_nis(self) -> float:
        """Mean normalised innovation squared over the window (3 for a consistent filter)."""
        return float(np.mean(self._nis)) if self._nis else math.nan


@dataclass
class Pin:
    """A pinned foot point in W."""

    pos: FloatArray
    point: int  #: contacts.PIN_HEEL / PIN_BALL


class RootKF:
    """6-state root position filter (see module docstring)."""

    def __init__(self, cfg: RootKfConfig, dt_s: float, tick_hz: float) -> None:
        self.cfg = cfg
        self.dt = float(dt_s)
        self.g = np.array([0.0, 0.0, cfg.gravity_ms2])
        self._window = max(1, round(cfg.stats_window_s * tick_hz))
        self.innov: dict[str, InnovationStats] = {}
        self.reset(np.zeros(3))

    # ---------------------------------------------------------------------------------- state
    def reset(self, p0: FloatArray, ground_z: float = 0.0) -> None:
        """Position ``p0``, zero velocity, initial covariance, no pins, ground at ``ground_z``."""
        c = self.cfg
        self.x = np.zeros(STATE_DIM)
        self.x[POS] = np.asarray(p0, dtype=np.float64)
        self.P = np.diag([c.initial_pos_sigma_m**2] * 3 + [c.initial_vel_sigma_ms**2] * 3)
        self.pins: list[Pin | None] = [None] * N_FEET
        self.ground_z = float(ground_z)
        self.t_since_phone_s = math.inf
        self._phone_reject_s: dict[str, float] = {}

    @property
    def pos(self) -> FloatArray:
        return self.x[POS].copy()

    @property
    def vel(self) -> FloatArray:
        return self.x[VEL].copy()

    @property
    def pos_sigma_m(self) -> float:
        """sqrt of the mean position variance."""
        return float(math.sqrt(max(np.trace(self.P[POS, POS]) / 3.0, 0.0)))

    def _stats(self, name: str) -> InnovationStats:
        st = self.innov.get(name)
        if st is None:
            st = InnovationStats(self._window)
            self.innov[name] = st
        return st

    # -------------------------------------------------------------------------------- predict
    def predict(self, a_w: FloatArray | None, flight: bool = False) -> None:
        """Propagate one tick with world acceleration ``a_w`` (gravity removed) or ``None``."""
        c = self.cfg
        dt = self.dt
        if a_w is None:
            a = np.zeros(3)
            q = c.no_accel_noise_ms2
        else:
            a = np.asarray(a_w, dtype=np.float64)
            q = c.flight_accel_noise_ms2 if flight else c.accel_noise_ms2
        self.x[POS] += self.x[VEL] * dt + 0.5 * a * dt * dt
        self.x[VEL] += a * dt
        F = np.eye(STATE_DIM)
        F[POS, VEL] = np.eye(3) * dt
        G = np.zeros((STATE_DIM, 3))
        G[POS] = np.eye(3) * (0.5 * dt * dt)
        G[VEL] = np.eye(3) * dt
        self.P = F @ self.P @ F.T + (q * q) * (G @ G.T)
        self.t_since_phone_s += dt

    # --------------------------------------------------------------------------------- updates
    def _update(
        self, z: FloatArray, H: FloatArray, sigma: float, gate: float | None
    ) -> tuple[bool, FloatArray, float]:
        """Kalman update.  With ``gate``: NIS above it inflates R by ``NIS / gate`` (soft gate,
        the measurement still pulls but cannot jump the state); NIS above
        ``gate * innovation_gate_hard_factor`` rejects it as an outlier."""
        y = np.asarray(z, dtype=np.float64) - H @ self.x
        HPH = H @ self.P @ H.T
        r2 = sigma * sigma
        S = HPH + np.eye(len(y)) * (r2 + S_FLOOR)
        Sinv = np.linalg.inv(S)
        nis = float(y @ Sinv @ y)
        if gate is not None and nis > gate:
            if nis > gate * self.cfg.innovation_gate_hard_factor:
                return False, y, nis
            r2 *= nis / gate
            S = HPH + np.eye(len(y)) * (r2 + S_FLOOR)
            Sinv = np.linalg.inv(S)
        K = self.P @ H.T @ Sinv
        self.x = self.x + K @ y
        IKH = np.eye(STATE_DIM) - K @ H
        R = np.eye(len(y)) * r2
        self.P = IKH @ self.P @ IKH.T + K @ R @ K.T  # Joseph form
        return True, y, nis

    def update_position(self, z: FloatArray, sigma: float, source: str, gate: bool = True) -> bool:
        """Generic gated root-position measurement (used for phones)."""
        H = np.zeros((3, STATE_DIM))
        H[:, POS] = np.eye(3)
        ok, y, nis = self._update(z, H, sigma, self.cfg.innovation_gate_chi2 if gate else None)
        st = self._stats(source)
        st.add(float(np.linalg.norm(y)), nis, ok)
        if ok and nis > self.cfg.innovation_gate_chi2:
            st.n_soft_gated += 1
        return ok

    def update_phone(self, z_root: FloatArray, sigma: float, source: str) -> bool:
        """Update A with gate and gate-reset (see module docstring).  Returns True if used.

        A soft-gated update (NIS above the gate) means the phone and the pinned feet disagree
        beyond chance; the phone is the absolute reference, so the active pins are shifted
        horizontally by the position correction of that update (``pin_follow_soft_gate``).
        """
        before = self.x[POS].copy()
        ok = self.update_position(z_root, sigma, source, gate=True)
        if ok:
            self._phone_reject_s[source] = 0.0
            self.t_since_phone_s = 0.0
            if (
                self.cfg.pin_follow_soft_gate
                and self._stats(source).last_nis > self.cfg.innovation_gate_chi2
            ):
                shift = self.x[POS] - before
                shift[2] = 0.0
                for pin in self.pins:
                    if pin is not None:
                        pin.pos = pin.pos + shift
            return True
        rej = self._phone_reject_s.get(source, 0.0) + self.dt
        self._phone_reject_s[source] = rej
        if rej < self.cfg.phone_gate_reset_s:
            return False
        # re-initialise on the phone: the filter must not lock itself out
        shift = np.asarray(z_root, dtype=np.float64) - self.x[POS]
        self.x[POS] = np.asarray(z_root, dtype=np.float64)
        self.P[POS, :] = 0.0
        self.P[:, POS] = 0.0
        self.P[POS, POS] = np.eye(3) * (sigma * sigma)
        for pin in self.pins:
            if pin is not None:
                pin.pos = pin.pos + shift
        self._phone_reject_s[source] = 0.0
        self.t_since_phone_s = 0.0
        self._stats(source + "_reset").add(float(np.linalg.norm(shift)), math.nan, True)
        return True

    def place_pin(
        self, side: int, pin_rel: FloatArray, point: int, onset: bool, phone_recent: bool
    ) -> Pin:
        """Create (``onset``) or move (pinned point switched) the pin of foot ``side``."""
        c = self.cfg
        pred = self.x[POS] + np.asarray(pin_rel, dtype=np.float64)
        old = self.pins[side]
        if onset or old is None:
            z = float(pred[2])
            step_ok = (c.ground_follow_phone and phone_recent) or c.no_phone_steps
            if abs(z - self.ground_z) <= c.ground_snap_m or not step_ok:
                z = self.ground_z
            self.ground_z = z
        else:
            z = float(old.pos[2])
        pin = Pin(np.array([pred[0], pred[1], z]), point)
        self.pins[side] = pin
        return pin

    def release_pin(self, side: int) -> None:
        """Foot ``side`` left the ground."""
        self.pins[side] = None

    def stance_sigma(self) -> float:
        """Update-B noise: grows with the time since the last phone update, capped."""
        c = self.cfg
        t = min(self.t_since_phone_s, 1e9)
        return min(c.stance_sigma_base_m + c.stance_sigma_growth_m_per_s * t, c.stance_sigma_max_m)

    def update_stance(
        self, side: int, pin_rel: FloatArray, v_pin_rel: FloatArray, speed_budget_ms: float = 0.0
    ) -> None:
        """Update B for a pinned foot: position and zero-velocity of the pin.

        ``v_pin_rel`` is the pin's velocity relative to the root (sum of ``omega_b x r_b`` over
        pelvis, thigh, shin, foot) and ``speed_budget_ms`` the sum of the magnitudes of those terms:
        the ZUPT noise grows by ``zupt_sigma_rate_factor`` of it, because the terms nearly cancel
        and their relative errors (gyro averaging, timing, scale) do not (fast push-off, pivots).
        """
        pin = self.pins[side]
        if pin is None:
            return
        H = np.zeros((3, STATE_DIM))
        H[:, POS] = np.eye(3)
        z = pin.pos - np.asarray(pin_rel, dtype=np.float64)
        ok, y, nis = self._update(z, H, self.stance_sigma(), None)
        self._stats("stance").add(float(np.linalg.norm(y)), nis, ok)
        Hv = np.zeros((3, STATE_DIM))
        Hv[:, VEL] = np.eye(3)
        sigma_v = self.cfg.zupt_sigma_ms + self.cfg.zupt_sigma_rate_factor * speed_budget_ms
        ok, y, nis = self._update(-np.asarray(v_pin_rel, dtype=np.float64), Hv, sigma_v, None)
        self._stats("zupt").add(float(np.linalg.norm(y)), nis, ok)
