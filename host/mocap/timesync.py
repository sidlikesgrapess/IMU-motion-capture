"""Receiver and phone clock mapping onto the host clock (SPEC sections 3, 5.3, 5.5, 9.2).

Everything here is **pure and clock-injected**: no function reads a wall clock.  Times are passed
in (host arrival times are the ``t_host_us`` stamps of the log records), so replaying a log through
the same calls gives bit-identical results.

Receiver clock (:class:`ReceiverClock`)
    The receiver sends a TIME frame every 50 ms whose ``t_us`` (uint32, wraps every 71.6 min) is
    its own clock at the moment the frame was written to the UART.  The host stamps the frame on
    arrival: ``arrival = true_host_time + delay`` with ``delay >= 0`` (USB/OS latency, always
    positive).  So with ``x`` the *unwrapped* receiver time and ``d = arrival - x`` the points
    ``(x, d)`` lie on ``d(x) = d0 + drift * (x - x0) + delay`` and the quantity we want is the
    **lower envelope**.  Estimator (per update, sliding window ``rx_fit_window_s``):

    1. initial line from the minima of 8 time buckets (robust against spikes);
    2. 3 iterations of "least squares through the ``rx_fit_min_delay_fraction`` lowest-residual
       points, recompute residuals";
    3. the drift is estimated only once the window spans ``rx_fit_min_span_s`` (before that the
       last known drift, initially 0, is kept and only the offset is fitted); a drift outside
       ``+-rx_fit_max_drift_ppm`` is clamped (and counted) instead of trusted.

    Outliers: after warm-up a sample later than the fit by ``rx_reject_delay_ms`` (delay spike) is
    ignored; a sample *earlier* by ``rx_reject_early_ms`` (impossible for a healthy fit) or any
    step is a *candidate*.  ``rx_relock_samples`` consecutive candidates whose offsets agree within
    ``rx_relock_consistency_ms`` mean the mapping changed for good (receiver reboot: ``t_us`` jumps,
    or a lasting delay level shift): the window is reset and ``epoch`` is incremented.  Candidates
    that do not agree (the staircase of a stalled-then-flushed USB burst) never trigger a re-lock.

    Monotonic safety: samples are *stamped once* with the fit valid at that moment and never
    revised.  The fit moves slowly, but it moves, so two consecutive samples stamped with different
    fits could go backwards in time.  :class:`MonotonicStamper` clamps: a newly stamped time is
    never earlier than ``previous_stamp + (x - x_previous) - max_backstep``
    (``rx_map_max_backstep_us``, default 2 ms, well below the 10 ms sample period).  Equal
    receiver times get identical stamps
    (all nodes of one grid instant agree); older receiver times (out-of-order across nodes) are
    kept within ``+-max_backstep`` of the frontier-extrapolated time.  Result: host time of the
    emitted stream never goes backwards by more than ``max_backstep``, and per source never at all
    for sources sampled at least ``max_backstep`` apart.

Phone clock (:class:`PhoneClock`)
    NTP-style exchange per HPNG/HPOG: ``t_ping`` (host send, echoed in the HPOG), ``t_phone`` (phone
    clock when it answered) and ``t_pong`` (host arrival).  ``rtt = t_pong - t_ping`` and the
    symmetric-path estimate is ``offset = (t_ping + t_pong) / 2 - t_phone`` with an error of at most
    ``rtt / 2`` (path asymmetry).  Min-RTT selection: within the sliding window
    (``phone_offset_window_s``) the ``phone_fit_fraction`` lowest-RTT exchanges are used (a plain
    min-RTT sample while there are only a few), and once they span ``phone_drift_min_span_s`` a
    line (offset + drift) is fitted through them.  A clock step of more than ``phone_relock_ms``
    that repeats ``phone_relock_samples`` times (phone rebooted: its uptime clock restarted)
    re-locks.  HCAP ``seq`` decreasing while ``t_phone_s`` keeps increasing is the signature of an
    app restart (``seq`` back to 0, AR world origin reset):
    :meth:`PhoneClock.observe_hcap` reports it and increments ``world_epoch``; the clock itself
    keeps running (uptime is monotonic).

Both clocks expose the same stats: offset, drift (ppm), residual jitter, sample counts.
"""

from __future__ import annotations

import bisect
import enum
import itertools
import math
from collections import deque
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .config import US_PER_MS, US_PER_S, PhoneSyncConfig, TimesyncConfig
from .protocol import Hpog

# -- named constants ------------------------------------------------------------------------------
UINT32_BITS: int = 32
UINT32_MASK: int = (1 << UINT32_BITS) - 1
PPM: float = 1e6
INIT_BUCKETS: int = 8  #: time buckets of the lower-envelope initialisation
MIN_PER_BUCKET: int = 3  #: fewer points than this per bucket: use fewer buckets
FIT_ITERATIONS: int = 3  #: "fit lowest fraction, re-rank residuals" iterations
SELECTION_SPAN_FRACTION: float = 0.5  #: selected points must span this share of the window
MIN_POINTS_FOR_DRIFT: int = 4  #: fewest points a drift fit is attempted with
PHONE_SEQ_MEMORY: int = 128  #: ping sequence numbers remembered for de-duplication
PING_SEQ_DEVICE_SHIFT: int = 24  #: ``ping_seq = device << 24 | counter`` (see io_phone)
PING_SEQ_COUNTER_MASK: int = (1 << PING_SEQ_DEVICE_SHIFT) - 1


def unwrap_near(raw: int, ref: int, bits: int = UINT32_BITS) -> int:
    """Place the ``bits``-wide counter value ``raw`` within half a range of the unwrapped ``ref``.

    Stateless (unlike :class:`mocap.protocol.Unwrapper`): handles out-of-order values and a
    reference taken from a different stream (TIME frames as reference for SAMPLE times).
    """
    mod = 1 << bits
    delta = (raw - ref) % mod
    if delta >= mod >> 1:
        delta -= mod
    return ref + delta


def ping_seq_device(ping_seq: int) -> int:
    """Phone ``device`` byte encoded in the top byte of a ping sequence number."""
    return (ping_seq >> PING_SEQ_DEVICE_SHIFT) & 0xFF


def make_ping_seq(device: int, counter: int) -> int:
    """Ping sequence number carrying the ``device`` byte, so an HPOG identifies its phone."""
    return ((device & 0xFF) << PING_SEQ_DEVICE_SHIFT) | (counter & PING_SEQ_COUNTER_MASK)


class ClockUpdate(enum.IntEnum):
    """Outcome of feeding one sample to a clock."""

    ACCEPTED = 0
    IGNORED = 1  #: duplicate, out of order, or a delay spike / too long a round trip
    CANDIDATE = 2  #: suspicious; waiting for confirmation (possible re-lock)
    RELOCKED = 3  #: the mapping was reset (receiver/phone clock discontinuity)


@dataclass(frozen=True)
class ClockStats:
    """Snapshot of a clock estimator."""

    ready: bool
    epoch: int  #: incremented at every re-lock
    n_samples: int  #: points in the current window
    n_total: int  #: points ever accepted
    offset_us: float  #: host - clock offset (``d`` at the newest point), us
    drift_ppm: float  #: ``d(host)/d(clock) - 1`` in ppm
    jitter_us: float  #: RMS residual of the points used by the fit, us
    delay_median_us: float  #: median residual (rx: delay above the envelope; phone: RTT/2), us
    n_ignored: int
    n_relocks: int
    n_drift_clamped: int
    window_span_s: float


@dataclass(frozen=True)
class PhoneClockStats(ClockStats):
    """:class:`ClockStats` plus the phone-specific numbers."""

    rtt_min_us: float = math.nan
    rtt_median_us: float = math.nan
    n_rtt_rejected: int = 0
    n_duplicates: int = 0
    world_epoch: int = 0
    n_world_resets: int = 0


class MonotonicStamper:
    """Clamp stamped times so they never go backwards by more than ``max_backstep_us``.

    ``stamp(x, y_fit)``: ``x`` is the source-clock time (us), ``y_fit`` the host time the current
    fit assigns to it.  See the module docstring for the rules.  Stateful; :meth:`reset` on a
    re-lock (``x`` then restarts in a new coordinate system).
    """

    def __init__(self, max_backstep_us: float) -> None:
        self.max_backstep_us = float(max_backstep_us)
        self._x: float | None = None
        self._y: float = 0.0
        self.n_clamped: int = 0
        self.max_clamp_us: float = 0.0

    def reset(self) -> None:
        """Forget the frontier."""
        self._x = None

    def stamp(self, x: float, y_fit: float) -> float:
        """Host time for source time ``x`` (see class docstring)."""
        if self._x is None:
            self._x, self._y = x, y_fit
            return y_fit
        if x == self._x:
            return self._y
        if x > self._x:
            floor = self._y + (x - self._x) - self.max_backstep_us
            y = y_fit
            if y < floor:
                self.n_clamped += 1
                self.max_clamp_us = max(self.max_clamp_us, floor - y)
                y = floor
            self._x, self._y = x, y
            return y
        ref = self._y - (self._x - x)
        lo, hi = ref - self.max_backstep_us, ref + self.max_backstep_us
        if y_fit < lo or y_fit > hi:
            self.n_clamped += 1
        return min(max(y_fit, lo), hi)


# =============================================================================== line fitting
def _ls_line(x: NDArray[np.float64], y: NDArray[np.float64]) -> tuple[float, float]:
    """Least-squares ``y = a + b x`` -> ``(a, b)`` (centred, deterministic)."""
    xm = float(np.mean(x))
    ym = float(np.mean(y))
    dx = x - xm
    sxx = float(np.dot(dx, dx))
    if sxx <= 0.0:
        return ym, 0.0
    b = float(np.dot(dx, y - ym)) / sxx
    return ym - b * xm, b


def _fit_selected(
    x: NDArray[np.float64],
    d: NDArray[np.float64],
    b_prev: float,
    allow_drift: bool,
    max_slope: float,
) -> tuple[float, float, bool]:
    """Line through the points ``(x, d)``: ``(a, b, clamped)``.

    With ``allow_drift`` the slope is fitted (clamped to ``+-max_slope``); otherwise the offset is
    fitted with the slope kept at ``b_prev``.
    """
    if allow_drift and x.size >= MIN_POINTS_FOR_DRIFT:
        a, b = _ls_line(x, d)
        if abs(b) > max_slope:
            b = math.copysign(max_slope, b)
            return float(np.mean(d - b * x)), b, True
        return a, b, False
    return float(np.mean(d - b_prev * x)), b_prev, False


# =============================================================================== receiver clock
class ReceiverClock:
    """Receiver ``t_us`` (uint32) -> host microseconds, from TIME frames.  See module docstring.

    Typical use::

        clock = ReceiverClock(cfg.solver.timesync)
        clock.update(frame.t_us, t_host_us)          # every TIME frame
        t_host = clock.stamp(sample.t_us)            # monotone-safe, None until ready
    """

    def __init__(self, cfg: TimesyncConfig) -> None:
        self._cfg = cfg
        self._window_us = int(cfg.rx_fit_window_s * US_PER_S)
        self._min_span_us = cfg.rx_fit_min_span_s * US_PER_S
        self._max_slope = cfg.rx_fit_max_drift_ppm / PPM
        self._reject_delay_us = cfg.rx_reject_delay_ms * US_PER_MS
        self._reject_early_us = cfg.rx_reject_early_ms * US_PER_MS
        self._consistency_us = cfg.rx_relock_consistency_ms * US_PER_MS
        self.stamper = MonotonicStamper(cfg.rx_map_max_backstep_us)
        self._xs: deque[int] = deque()
        self._ds: deque[int] = deque()
        self._cand: list[tuple[int, int]] = []
        self._x_last: int | None = None
        # fit: d(x) = d_ref + slope * (x - x_ref)
        self._x_ref: int = 0
        self._d_ref: float = 0.0
        self._slope: float = 0.0
        self._jitter_us: float = 0.0
        self._delay_median_us: float = 0.0
        self._has_fit = False
        self.epoch: int = 0
        self.n_total: int = 0
        self.n_ignored: int = 0
        self.n_relocks: int = 0
        self.n_drift_clamped: int = 0
        self.last_relock_step_us: float = 0.0

    # -- properties -----------------------------------------------------------------------------
    @property
    def ready(self) -> bool:
        """Enough TIME frames (``rx_fit_min_samples``) for a trustworthy mapping."""
        return self._has_fit and len(self._xs) >= self._cfg.rx_fit_min_samples

    @property
    def drift_ppm(self) -> float:
        """Receiver clock drift against the host clock, ppm (positive: host runs faster)."""
        return self._slope * PPM

    @property
    def offset_us(self) -> float:
        """``host - receiver`` offset at the newest TIME frame, us."""
        if not self._has_fit or self._x_last is None:
            return math.nan
        return self._d_at(self._x_last)

    @property
    def jitter_us(self) -> float:
        """RMS residual of the points the fit used, us."""
        return self._jitter_us

    def stats(self) -> ClockStats:
        """Snapshot of the estimator state."""
        span = (self._xs[-1] - self._xs[0]) / US_PER_S if len(self._xs) > 1 else 0.0
        return ClockStats(
            ready=self.ready,
            epoch=self.epoch,
            n_samples=len(self._xs),
            n_total=self.n_total,
            offset_us=self.offset_us,
            drift_ppm=self.drift_ppm,
            jitter_us=self._jitter_us,
            delay_median_us=self._delay_median_us,
            n_ignored=self.n_ignored,
            n_relocks=self.n_relocks,
            n_drift_clamped=self.n_drift_clamped,
            window_span_s=span,
        )

    # -- mapping --------------------------------------------------------------------------------
    def _d_at(self, x: int | float) -> float:
        return self._d_ref + self._slope * (x - self._x_ref)

    def unwrap(self, t_rx_us: int) -> int | None:
        """Unwrap a raw uint32 receiver time next to the newest TIME frame (None before any)."""
        if self._x_last is None:
            return None
        return unwrap_near(int(t_rx_us) & UINT32_MASK, self._x_last)

    def to_host_us(self, t_rx_us: int) -> float | None:
        """Pure mapping of a raw uint32 receiver time to host us; ``None`` until :attr:`ready`."""
        if not self.ready:
            return None
        x = self.unwrap(t_rx_us)
        if x is None:
            return None
        return x + self._d_at(x)

    def stamp(self, t_rx_us: int) -> float | None:
        """Monotone-safe mapping used for emitted samples (stateful, see :class:`MonotonicStamper`).

        Returns host us as float (callers round), ``None`` until :attr:`ready`.
        """
        if not self.ready:
            return None
        x = self.unwrap(t_rx_us)
        if x is None:
            return None
        return self.stamper.stamp(x, x + self._d_at(x))

    # -- update ---------------------------------------------------------------------------------
    def update(self, t_rx_us: int, t_host_us: int) -> ClockUpdate:
        """Feed one TIME frame: raw uint32 receiver time ``t_rx_us``, host arrival ``t_host_us``."""
        raw = int(t_rx_us) & UINT32_MASK
        t_host = int(t_host_us)
        if self._x_last is None:
            x = raw
            self._accept(x, t_host - x)
            return ClockUpdate.ACCEPTED
        x = unwrap_near(raw, self._x_last)
        d = t_host - x
        resid = d - self._d_at(x)
        if resid > self._reject_delay_us or resid < -self._reject_early_us:
            return self._candidate(x, d)
        if self._xs and x <= self._xs[-1]:  # duplicate or reordered TIME frame
            self.n_ignored += 1
            return ClockUpdate.IGNORED
        self._cand.clear()
        self._accept(x, d)
        return ClockUpdate.ACCEPTED

    def _candidate(self, x: int, d: int) -> ClockUpdate:
        self._cand.append((x, d))
        n_need = self._cfg.rx_relock_samples
        if len(self._cand) > n_need:
            del self._cand[0]
        if len(self._cand) == n_need:
            ds = [c[1] for c in self._cand]
            if max(ds) - min(ds) <= self._consistency_us:
                return self._relock()
        self.n_ignored += 1
        return ClockUpdate.CANDIDATE

    def _relock(self) -> ClockUpdate:
        """Restart the estimator from the candidates.  While still warming up this is silent."""
        was_ready = self.ready
        if was_ready:
            step = self._cand[-1][1] - self._d_at(self._cand[-1][0])
            self.last_relock_step_us = float(step)
            self.epoch += 1
            self.n_relocks += 1
        self._xs.clear()
        self._ds.clear()
        self._has_fit = False
        self._slope = 0.0
        self.stamper.reset()
        cand, self._cand = self._cand, []
        for x, d in cand:
            self._accept(x, d)
        return ClockUpdate.RELOCKED if was_ready else ClockUpdate.ACCEPTED

    def _accept(self, x: int, d: int) -> None:
        self._xs.append(x)
        self._ds.append(d)
        self._x_last = x
        self.n_total += 1
        while self._xs and x - self._xs[0] > self._window_us:
            self._xs.popleft()
            self._ds.popleft()
        self._refit()

    def _refit(self) -> None:
        n = len(self._xs)
        xs = np.fromiter(self._xs, dtype=np.int64, count=n)
        ds = np.fromiter(self._ds, dtype=np.int64, count=n)
        x0 = int(xs[0])
        d0 = int(ds[0])
        X = (xs - x0).astype(np.float64)
        D = (ds - d0).astype(np.float64)
        span = float(X[-1])
        if n == 1:
            self._x_ref, self._d_ref, self._slope = x0, float(d0), 0.0
            self._jitter_us = 0.0
            self._delay_median_us = 0.0
            self._has_fit = True
            return
        cfg = self._cfg
        k = min(n, max(cfg.rx_fit_min_select, math.ceil(cfg.rx_fit_min_delay_fraction * n)))
        allow_drift = span >= self._min_span_us and k >= MIN_POINTS_FOR_DRIFT
        b = self._slope
        if allow_drift:
            b = self._initial_slope(X, D)
        a = float(np.min(D - b * X))
        clamped = False
        sel = np.arange(n)
        for _ in range(FIT_ITERATIONS):
            r = D - (a + b * X)
            sel = np.argsort(r, kind="stable")[:k]
            xs_sel = X[sel]
            drift_ok = allow_drift and float(np.ptp(xs_sel)) >= SELECTION_SPAN_FRACTION * span
            a, b, clamped = _fit_selected(xs_sel, D[sel], b, drift_ok, self._max_slope)
        if clamped:
            self.n_drift_clamped += 1
        self._x_ref = x0
        self._d_ref = d0 + a
        self._slope = b
        r = D - (a + b * X)
        self._jitter_us = float(math.sqrt(float(np.mean(r[sel] ** 2))))
        self._delay_median_us = float(np.median(r))
        self._has_fit = True

    def _initial_slope(self, X: NDArray[np.float64], D: NDArray[np.float64]) -> float:
        """Slope of the lower envelope: LS line through the minima of equal-count buckets."""
        n = X.size
        nb = min(INIT_BUCKETS, n // MIN_PER_BUCKET)
        if nb < 2:
            return self._slope
        edges = np.linspace(0, n, nb + 1).astype(np.int64)
        idx = [int(lo) + int(np.argmin(D[lo:hi])) for lo, hi in itertools.pairwise(edges)]
        _, b = _ls_line(X[idx], D[idx])
        return max(-self._max_slope, min(self._max_slope, b))


# =============================================================================== phone clock
@dataclass(frozen=True)
class _Exchange:
    x: float  #: phone clock at the answer, us
    d: float  #: host midpoint - phone clock, us
    rtt: float  #: host round trip, us


class PhoneClock:
    """Phone clock (float seconds, e.g. ARKit/Android monotonic uptime) -> host us.

    ``device`` is only used for labelling.  All inputs are explicit (no wall clock).
    """

    def __init__(self, cfg: TimesyncConfig, sync: PhoneSyncConfig, device: int = 0) -> None:
        self.device = device
        self._cfg = cfg
        self._min_samples = sync.min_samples
        self._window_us = int(cfg.phone_offset_window_s * US_PER_S)
        self._max_rtt_us = cfg.phone_max_rtt_ms * US_PER_MS
        self._min_span_us = cfg.phone_drift_min_span_s * US_PER_S
        self._max_slope = cfg.phone_max_drift_ppm / PPM
        self._relock_us = cfg.phone_relock_ms * US_PER_MS
        self.stamper = MonotonicStamper(cfg.phone_map_max_backstep_us)
        self._ex: list[_Exchange] = []
        self._cand: list[_Exchange] = []
        self._seen: deque[int] = deque(maxlen=PHONE_SEQ_MEMORY)
        self._x_ref: float = 0.0
        self._d_ref: float = 0.0
        self._slope: float = 0.0
        self._jitter_us: float = 0.0
        self._has_fit = False
        self._x_last: float | None = None
        self.epoch: int = 0
        self.n_total: int = 0
        self.n_ignored: int = 0
        self.n_rtt_rejected: int = 0
        self.n_duplicates: int = 0
        self.n_relocks: int = 0
        self.n_drift_clamped: int = 0
        # HCAP world/session tracking
        self.world_epoch: int = 0
        self.n_world_resets: int = 0
        self._hcap_seq_max: int | None = None
        self._hcap_t_max: float = -math.inf

    # -- properties -----------------------------------------------------------------------------
    @property
    def ready(self) -> bool:
        """At least ``phone_sync.min_samples`` accepted exchanges in the window."""
        return self._has_fit and len(self._ex) >= self._min_samples

    @property
    def drift_ppm(self) -> float:
        """Phone clock drift against the host clock, ppm."""
        return self._slope * PPM

    @property
    def offset_us(self) -> float:
        """``host - phone`` offset at the newest exchange, us."""
        if not self._has_fit or self._x_last is None:
            return math.nan
        return self._d_ref + self._slope * (self._x_last - self._x_ref)

    @property
    def jitter_us(self) -> float:
        """RMS residual of the exchanges the fit used (offset jitter), us."""
        return self._jitter_us

    @property
    def rtt_min_us(self) -> float:
        """Smallest round trip in the window, us (nan if empty)."""
        return min((e.rtt for e in self._ex), default=math.nan)

    def stats(self) -> PhoneClockStats:
        """Snapshot of the estimator state."""
        rtts = [e.rtt for e in self._ex]
        span = (self._ex[-1].x - self._ex[0].x) / US_PER_S if len(self._ex) > 1 else 0.0
        return PhoneClockStats(
            ready=self.ready,
            epoch=self.epoch,
            n_samples=len(self._ex),
            n_total=self.n_total,
            offset_us=self.offset_us,
            drift_ppm=self.drift_ppm,
            jitter_us=self._jitter_us,
            delay_median_us=float(np.median(rtts) / 2.0) if rtts else math.nan,
            n_ignored=self.n_ignored,
            n_relocks=self.n_relocks,
            n_drift_clamped=self.n_drift_clamped,
            window_span_s=span,
            rtt_min_us=min(rtts) if rtts else math.nan,
            rtt_median_us=float(np.median(rtts)) if rtts else math.nan,
            n_rtt_rejected=self.n_rtt_rejected,
            n_duplicates=self.n_duplicates,
            world_epoch=self.world_epoch,
            n_world_resets=self.n_world_resets,
        )

    # -- mapping --------------------------------------------------------------------------------
    def to_host_us(self, t_phone_s: float) -> float | None:
        """Pure mapping of phone seconds to host us; ``None`` until :attr:`ready`."""
        if not self.ready:
            return None
        x = t_phone_s * US_PER_S
        return x + self._d_ref + self._slope * (x - self._x_ref)

    def stamp(self, t_phone_s: float) -> float | None:
        """Monotone-safe mapping used for emitted phone samples; ``None`` until ready."""
        y = self.to_host_us(t_phone_s)
        if y is None:
            return None
        return self.stamper.stamp(t_phone_s * US_PER_S, y)

    # -- exchanges ------------------------------------------------------------------------------
    def add_hpog(self, hpog: Hpog, t_pong_us: int) -> ClockUpdate:
        """Feed a decoded HPOG that arrived at host time ``t_pong_us``."""
        t_ping_us = hpog.t_host_s * US_PER_S
        if not math.isfinite(t_ping_us):  # corrupt echo off the wire: round() would raise
            self.n_rtt_rejected += 1
            return ClockUpdate.IGNORED
        return self.add_exchange(round(t_ping_us), hpog.t_phone_s, t_pong_us, hpog.ping_seq)

    def add_exchange(
        self, t_ping_us: int, t_phone_s: float, t_pong_us: int, ping_seq: int | None = None
    ) -> ClockUpdate:
        """Feed one exchange: ping sent at ``t_ping_us`` (host), answered at ``t_phone_s`` (phone
        clock), pong received at ``t_pong_us`` (host)."""
        if ping_seq is not None:
            if ping_seq in self._seen:
                self.n_duplicates += 1
                return ClockUpdate.IGNORED
            self._seen.append(ping_seq)
        rtt = float(t_pong_us - t_ping_us)
        if not math.isfinite(t_phone_s) or rtt < 0.0 or rtt > self._max_rtt_us:
            self.n_rtt_rejected += 1
            return ClockUpdate.IGNORED
        x = t_phone_s * US_PER_S
        ex = _Exchange(x=x, d=(t_ping_us + t_pong_us) / 2.0 - x, rtt=rtt)
        if self.ready:
            pred = self._d_ref + self._slope * (ex.x - self._x_ref)
            if abs(ex.d - pred) > self._relock_us:
                return self._candidate(ex)
        self._cand.clear()
        self._accept(ex)
        return ClockUpdate.ACCEPTED

    def _candidate(self, ex: _Exchange) -> ClockUpdate:
        self._cand.append(ex)
        n_need = self._cfg.phone_relock_samples
        if len(self._cand) > n_need:
            del self._cand[0]
        if len(self._cand) == n_need:
            ds = [c.d for c in self._cand]
            if max(ds) - min(ds) <= self._max_rtt_us:
                self.epoch += 1
                self.n_relocks += 1
                self._ex.clear()
                self._has_fit = False
                self._slope = 0.0
                self.stamper.reset()
                cand, self._cand = self._cand, []
                for c in cand:
                    self._accept(c)
                return ClockUpdate.RELOCKED
        self.n_ignored += 1
        return ClockUpdate.CANDIDATE

    def _accept(self, ex: _Exchange) -> None:
        keys = [e.x for e in self._ex]
        self._ex.insert(bisect.bisect_right(keys, ex.x), ex)
        self._x_last = self._ex[-1].x
        self.n_total += 1
        cutoff = self._ex[-1].x - self._window_us
        drop = bisect.bisect_left([e.x for e in self._ex], cutoff)
        if drop:
            del self._ex[:drop]
        self._refit()

    def _refit(self) -> None:
        n = len(self._ex)
        x = np.array([e.x for e in self._ex], dtype=np.float64)
        d = np.array([e.d for e in self._ex], dtype=np.float64)
        rtt = np.array([e.rtt for e in self._ex], dtype=np.float64)
        x0 = float(x[0])
        d0 = float(d[0])
        X = x - x0
        D = d - d0
        k = min(n, max(1, math.ceil(self._cfg.phone_fit_fraction * n)))
        sel = np.argsort(rtt, kind="stable")[:k]
        xs = X[sel]
        span = float(np.ptp(xs)) if k > 1 else 0.0
        allow_drift = span >= self._min_span_us and k >= MIN_POINTS_FOR_DRIFT
        a, b, clamped = _fit_selected(xs, D[sel], self._slope, allow_drift, self._max_slope)
        if clamped:
            self.n_drift_clamped += 1
        self._x_ref = x0
        self._d_ref = d0 + a
        self._slope = b
        r = D[sel] - (a + b * xs)
        self._jitter_us = float(math.sqrt(float(np.mean(r * r))))
        self._has_fit = True

    # -- HCAP session / AR world reset ----------------------------------------------------------
    def observe_hcap(self, seq: int, t_phone_s: float) -> bool:
        """Track the HCAP stream; returns True when it signals a session/AR-world reset.

        The phone app resets ``seq`` to 0 on Start while its AR world origin resets
        (docs/notes/ios.md).  A *lower* ``seq`` with a *later* ``t_phone_s`` than the highest seen
        cannot be UDP reordering (a reordered older datagram has an older ``t_phone_s`` too) and is
        therefore a restart: ``world_epoch`` increments and ``True`` is returned for that call.
        """
        if self._hcap_seq_max is None:
            self._hcap_seq_max = seq
            self._hcap_t_max = t_phone_s
            return False
        if seq < self._hcap_seq_max and t_phone_s > self._hcap_t_max:
            self.world_epoch += 1
            self.n_world_resets += 1
            self._hcap_seq_max = seq
            self._hcap_t_max = t_phone_s
            return True
        if seq > self._hcap_seq_max:
            self._hcap_seq_max = seq
        if t_phone_s > self._hcap_t_max:
            self._hcap_t_max = t_phone_s
        return False
