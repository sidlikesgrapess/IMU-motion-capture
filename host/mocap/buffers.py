"""Per-source time-ordered ring buffers with interpolation, staleness and loss statistics.

One :class:`ImuBuffer` per node and one :class:`PhoneBuffer` per phone (SPEC section 9.2).  Samples
carry **host-time** stamps (``ImuSample.t_us`` / ``PhoneSample.t_us`` after time sync) and are kept
sorted by that time in numpy arrays.  Nothing here reads a clock; the "now" used for statistics is
always an argument or derived from the data, so a replayed log reproduces the contents bit-exactly.

Storage
    ``capacity_s`` of history (time based) and a hard row cap (``capacity_s * rate * 1.25``).  The
    arrays hold twice the cap; data lives in ``[lo, hi)`` and is compacted when ``hi`` reaches the
    end, so appending is amortised O(1).  Out-of-order samples are inserted at their sorted
    position; exact duplicates (same ``seq`` within half a sample period) are rejected; samples
    older than the retained history are rejected.

Evaluation ``sample_at(t)``
    * ``t`` equals a sample time: that sample.  Between two samples: SLERP of the orientation
      (shortest path; the stored quaternions are kept sign-continuous at insertion so the result is
      continuous across brackets too), LERP of vectors, **nearest** for flags / tracking state /
      blendshapes.
    * ``t`` after the newest sample: the newest sample is **held** (zero-order, no extrapolation of
      motion) for at most ``max_extrapolation_ms``; later the result is *invalid*:
      ``EXTRAPOLATION_LIMIT`` while the newest sample is younger than ``stale_ms``, ``STALE`` after.
    * Bracketing samples further apart than ``max_gap_ms`` (a dropout) are not interpolated: the
      earlier one is held for ``max_extrapolation_ms``, then ``GAP``.  Phone samples on both sides
      of an AR-world reset (different ``epoch``) are treated the same way (``WORLD_RESET``).
    * ``t`` before the oldest sample: ``BEFORE_OLDEST`` (invalid).
    Invalid results still carry the nearest sample's values (so callers can log them) but
    ``valid`` is False.  Every result reports ``age_lo_us`` (``t`` minus the earlier bracketing
    sample) and ``age_hi_us`` (later sample minus ``t``, ``None`` if there is none).

Statistics
    ``stats()``: received / duplicate / lost / reordered / restart counts from sequence numbers
    (uint16 wrap for nodes, uint32 for phones), received rate and latency (arrival minus sample
    time) over the last ``stats_window_s`` of sample time.
"""

from __future__ import annotations

import enum
import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from . import math3d
from .config import US_PER_MS, US_PER_S, BuffersConfig
from .protocol import N_BLENDSHAPES, SAMPLE_PERIOD_US
from .types import ImuSample, PhoneSample

FloatArray = NDArray[np.float64]

RING_MARGIN: float = 1.25  #: hard row cap = this * capacity_s * nominal rate
MIN_RING_ROWS: int = 16
SEQ16_MOD: int = 1 << 16
SEQ16_HALF: int = SEQ16_MOD >> 1
DUPLICATE_TOLERANCE_US: int = SAMPLE_PERIOD_US // 2  #: same seq this close in time = duplicate
SEQ_TIME_TOLERANCE_US: int = 2 * SAMPLE_PERIOD_US  #: seq step vs. elapsed time must agree this well
PHONE_DUPLICATE_TOLERANCE_US: int = 2_000  #: HCAP duplicates are bit-identical datagrams
QUAT_DIM: int = 4
VEC_DIM: int = 3


class InsertResult(enum.IntEnum):
    """Outcome of ``insert``."""

    INSERTED = 0
    OUT_OF_ORDER = 1  #: inserted before the newest sample
    DUPLICATE = 2  #: rejected
    TOO_OLD = 3  #: rejected: older than the retained history


class EvalStatus(enum.IntEnum):
    """Why an evaluation is (in)valid."""

    OK = 0  #: exact or interpolated
    HELD = 1  #: newest (or pre-gap) sample held within ``max_extrapolation_ms``
    EMPTY = 2
    BEFORE_OLDEST = 3
    EXTRAPOLATION_LIMIT = 4  #: beyond ``max_extrapolation_ms`` but newest sample not yet stale
    STALE = 5  #: newest sample older than ``stale_ms``
    GAP = 6  #: dropout longer than ``max_gap_ms`` around ``t``
    WORLD_RESET = 7  #: phone AR world reset between the bracketing samples


VALID_STATUSES: frozenset[EvalStatus] = frozenset({EvalStatus.OK, EvalStatus.HELD})


@dataclass(frozen=True)
class SourceStats:
    """Receive statistics of one source."""

    received: int  #: unique samples accepted
    duplicates: int
    lost: int  #: sequence-number gaps (net of late arrivals that filled one)
    reordered: int  #: samples that arrived after a newer one
    restarts: int  #: sequence discontinuities too large to be loss (node reboot)
    too_old: int
    n_buffered: int
    last_seq: int
    t_newest_us: int  #: sample time of the newest buffered sample (0 if empty)
    rate_hz: float  #: samples per second of sample time over the stats window
    loss_fraction: float  #: ``lost / (received + lost)`` over the whole run
    latency_ms_mean: float  #: arrival minus sample time over the stats window
    latency_ms_min: float
    latency_ms_max: float


@dataclass(frozen=True)
class ImuEval:
    """Result of :meth:`ImuBuffer.sample_at`."""

    status: EvalStatus
    q: FloatArray  #: (4,) unit quaternion (w,x,y,z), sensor -> Wi
    acc: FloatArray  #: (3,) m/s^2, sensor frame
    gyr: FloatArray  #: (3,) rad/s, sensor frame
    flags: int
    batt_v: float
    temp_c: int
    rssi: int
    t_lo_us: int | None  #: sample time of the earlier bracketing / held sample
    t_hi_us: int | None
    age_lo_us: int | None
    age_hi_us: int | None

    @property
    def valid(self) -> bool:
        """True for ``OK`` and ``HELD``."""
        return self.status in VALID_STATUSES


@dataclass(frozen=True)
class PhoneEval:
    """Result of :meth:`PhoneBuffer.sample_at`."""

    status: EvalStatus
    pos: FloatArray  #: (3,) m, W (Z-up) world of the phone's AR session
    quat: FloatArray  #: (4,) phone device frame -> AR world
    tracking_state: int
    tracking_reason: int
    face_tracked: bool
    blendshapes: FloatArray | None
    epoch: int  #: AR world epoch of the (earlier) sample; changes at every world reset
    t_lo_us: int | None
    t_hi_us: int | None
    age_lo_us: int | None
    age_hi_us: int | None

    @property
    def valid(self) -> bool:
        """True for ``OK`` and ``HELD``."""
        return self.status in VALID_STATUSES


@dataclass(frozen=True)
class ImuWindow:
    """Raw samples with ``t0 <= t_us <= t1`` (copies, ascending time)."""

    t_us: NDArray[np.int64]
    t_arrival_us: NDArray[np.int64]
    seq: NDArray[np.int64]
    q: FloatArray  #: (N, 4), sign-continuous
    acc: FloatArray  #: (N, 3)
    gyr: FloatArray  #: (N, 3)
    flags: NDArray[np.uint8]

    def __len__(self) -> int:
        return int(self.t_us.shape[0])


@dataclass(frozen=True)
class PhoneWindow:
    """Raw phone samples with ``t0 <= t_us <= t1`` (copies, ascending time)."""

    t_us: NDArray[np.int64]
    t_arrival_us: NDArray[np.int64]
    seq: NDArray[np.int64]
    epoch: NDArray[np.int64]
    pos: FloatArray
    quat: FloatArray
    tracking_state: NDArray[np.uint8]
    tracking_reason: NDArray[np.uint8]
    face_tracked: NDArray[np.bool_]

    def __len__(self) -> int:
        return int(self.t_us.shape[0])


# =============================================================================== ring storage
class _Ring:
    """Sorted-by-time column store: ``t`` plus named columns, bounded, tolerant of disorder."""

    def __init__(
        self,
        capacity_rows: int,
        capacity_us: int,
        columns: Mapping[str, tuple[type, tuple[int, ...]]],
    ) -> None:
        self.cap = max(MIN_RING_ROWS, int(capacity_rows))
        self.capacity_us = int(capacity_us)
        size = 2 * self.cap
        self._t = np.zeros(size, dtype=np.int64)
        self._c: dict[str, np.ndarray] = {
            name: np.zeros((size, *shape), dtype=dtype) for name, (dtype, shape) in columns.items()
        }
        self.lo = 0
        self.hi = 0

    def __len__(self) -> int:
        return self.hi - self.lo

    @property
    def t(self) -> NDArray[np.int64]:
        """View of the sample times (ascending)."""
        return self._t[self.lo : self.hi]

    def col(self, name: str) -> np.ndarray:
        """View of one column over the stored rows."""
        return self._c[name][self.lo : self.hi]

    def _compact(self) -> None:
        n = self.hi - self.lo
        self._t[:n] = self._t[self.lo : self.hi]
        for arr in self._c.values():
            arr[:n] = arr[self.lo : self.hi]
        self.lo, self.hi = 0, n

    def find_duplicate(self, t: int, key: str, value: int, tol_us: int) -> bool:
        """Is there a row with ``col[key] == value`` and ``|t_row - t| <= tol_us``?"""
        ts = self.t
        a = int(np.searchsorted(ts, t - tol_us, side="left"))
        b = int(np.searchsorted(ts, t + tol_us, side="right"))
        if a >= b:
            return False
        return bool(np.any(self.col(key)[a:b] == value))

    def insert(self, t: int, values: Mapping[str, object]) -> tuple[InsertResult, int]:
        """Insert a row; returns ``(result, row index)`` (index valid for INSERTED/OUT_OF_ORDER)."""
        n = len(self)
        if n:
            ts = self.t
            newest = int(ts[-1])
            if t < newest - self.capacity_us or (n >= self.cap and t < int(ts[0])):
                return InsertResult.TOO_OLD, -1
        else:
            newest = t
        if n >= self.cap:
            self.lo += 1
            n -= 1
        if self.hi >= self._t.shape[0]:
            self._compact()
        pos = int(np.searchsorted(self.t, t, side="right")) if n else 0
        idx = self.lo + pos
        if pos < n:
            self._t[idx + 1 : self.hi + 1] = self._t[idx : self.hi]
            for arr in self._c.values():
                arr[idx + 1 : self.hi + 1] = arr[idx : self.hi]
        self._t[idx] = t
        for name, v in values.items():
            self._c[name][idx] = v
        self.hi += 1
        # time-based pruning relative to the newest sample
        newest = max(newest, t)
        drop = int(np.searchsorted(self.t, newest - self.capacity_us, side="left"))
        self.lo += drop  # idx is absolute in the backing arrays: unchanged by pruning
        res = InsertResult.INSERTED if pos == n else InsertResult.OUT_OF_ORDER
        return res, idx - self.lo

    def bracket(self, t: int) -> int:
        """Index ``i`` of the last row with ``t_i <= t`` (``-1`` if ``t`` precedes all rows)."""
        return int(np.searchsorted(self.t, t, side="right")) - 1

    def range(self, t0: int, t1: int) -> tuple[int, int]:
        """Row slice ``[a, b)`` covering ``t0 <= t <= t1``."""
        ts = self.t
        return int(np.searchsorted(ts, t0, side="left")), int(np.searchsorted(ts, t1, side="right"))


def _align_quats(q: FloatArray, i: int) -> None:
    """Make row ``i`` sign-continuous with its predecessor and fix the followers (in place)."""
    n = q.shape[0]
    if i > 0 and float(np.dot(q[i - 1], q[i])) < 0.0:
        q[i] = -q[i]
    elif i == 0 and n > 1 and float(np.dot(q[0], q[1])) < 0.0:
        q[0] = -q[0]
    j = i + 1
    while j < n and float(np.dot(q[j - 1], q[j])) < 0.0:
        q[j] = -q[j]
        j += 1


def _seq_stats_window(
    t: NDArray[np.int64], t_arr: NDArray[np.int64], window_us: int
) -> tuple[float, float, float, float]:
    """``(rate_hz, latency_ms_mean, min, max)`` over rows within ``window_us`` of the newest."""
    if t.size == 0:
        return 0.0, math.nan, math.nan, math.nan
    a = int(np.searchsorted(t, int(t[-1]) - window_us, side="right"))
    ts = t[a:]
    lat = (t_arr[a:] - ts).astype(np.float64) / US_PER_MS
    span = float(ts[-1] - ts[0])
    rate = (ts.size - 1) * US_PER_S / span if ts.size > 1 and span > 0.0 else 0.0
    return rate, float(np.mean(lat)), float(np.min(lat)), float(np.max(lat))


class _EvalGeometry:
    """Where ``t`` falls relative to the stored rows (shared by IMU and phone evaluation)."""

    __slots__ = ("hi", "kind", "lo", "status", "u")

    def __init__(self, kind: str, lo: int, hi: int, u: float, status: EvalStatus) -> None:
        self.kind = kind  # "exact" | "interp" | "hold" | "invalid"
        self.lo = lo
        self.hi = hi
        self.u = u
        self.status = status


def _locate(
    ring: _Ring,
    t_us: int,
    cfg: BuffersConfig,
    epoch: NDArray[np.int32] | None = None,
) -> _EvalGeometry:
    """Decide how to evaluate at ``t_us`` (see the module docstring)."""
    n = len(ring)
    max_ext = int(cfg.max_extrapolation_ms * US_PER_MS)
    stale = int(cfg.stale_ms * US_PER_MS)
    max_gap = int(cfg.max_gap_ms * US_PER_MS)
    if n == 0:
        return _EvalGeometry("invalid", -1, -1, 0.0, EvalStatus.EMPTY)
    ts = ring.t
    if t_us < int(ts[0]):
        return _EvalGeometry("invalid", 0, 0, 0.0, EvalStatus.BEFORE_OLDEST)
    i = ring.bracket(t_us)
    t_lo = int(ts[i])
    if i == n - 1:
        age = t_us - t_lo
        if age == 0:
            return _EvalGeometry("exact", i, i, 0.0, EvalStatus.OK)
        if age <= max_ext:
            return _EvalGeometry("hold", i, i, 0.0, EvalStatus.HELD)
        status = EvalStatus.EXTRAPOLATION_LIMIT if age <= stale else EvalStatus.STALE
        return _EvalGeometry("invalid", i, i, 0.0, status)
    if t_us == t_lo:
        return _EvalGeometry("exact", i, i, 0.0, EvalStatus.OK)
    t_hi = int(ts[i + 1])
    world_reset = epoch is not None and int(epoch[i]) != int(epoch[i + 1])
    if world_reset or t_hi - t_lo > max_gap:
        if t_us - t_lo <= max_ext:
            return _EvalGeometry("hold", i, i, 0.0, EvalStatus.HELD)
        bad = EvalStatus.WORLD_RESET if world_reset else EvalStatus.GAP
        return _EvalGeometry("invalid", i, i + 1, 0.0, bad)
    return _EvalGeometry("interp", i, i + 1, (t_us - t_lo) / (t_hi - t_lo), EvalStatus.OK)


def _nearest(g: _EvalGeometry) -> int:
    """Row used for non-interpolable fields: the closer bracketing row (ties: the earlier)."""
    if g.kind == "interp" and g.u > 0.5:
        return g.hi
    return g.lo


def _ages(
    ring: _Ring, t_us: int, g: _EvalGeometry
) -> tuple[int | None, int | None, int | None, int | None]:
    if g.lo < 0:
        return None, None, None, None
    ts = ring.t
    t_lo = int(ts[g.lo])
    if g.status is EvalStatus.BEFORE_OLDEST:
        return None, t_lo, None, t_lo - t_us
    t_hi: int | None = None
    if g.hi > g.lo and g.hi < len(ring):
        t_hi = int(ts[g.hi])
    return t_lo, t_hi, t_us - t_lo, (t_hi - t_us if t_hi is not None else None)


# =============================================================================== IMU node buffer
_EMPTY_Q = np.array([1.0, 0.0, 0.0, 0.0])


class ImuBuffer:
    """Ring buffer of one node's :class:`ImuSample` stream (host-stamped)."""

    def __init__(self, node_id: int, cfg: BuffersConfig, max_seq_gap: int) -> None:
        self.node_id = node_id
        self.cfg = cfg
        self.max_seq_gap = int(max_seq_gap)
        rate = US_PER_S / SAMPLE_PERIOD_US
        rows = math.ceil(RING_MARGIN * cfg.capacity_s * rate)
        self._ring = _Ring(
            rows,
            int(cfg.capacity_s * US_PER_S),
            {
                "seq": (np.int64, ()),
                "t_arr": (np.int64, ()),
                "q": (np.float64, (QUAT_DIM,)),
                "acc": (np.float64, (VEC_DIM,)),
                "gyr": (np.float64, (VEC_DIM,)),
                "flags": (np.uint8, ()),
                "batt_v": (np.float64, ()),
                "temp_c": (np.int16, ()),
                "rssi": (np.int16, ()),
            },
        )
        self._window_us = int(cfg.stats_window_s * US_PER_S)
        self._last_seq: int | None = None
        self._last_seq_t: int = 0
        self.received = 0
        self.duplicates = 0
        self.lost = 0
        self.reordered = 0
        self.restarts = 0
        self.rebases = 0
        self.too_old = 0

    def __len__(self) -> int:
        return len(self._ring)

    def rebase_seq(self) -> None:
        """Forget the sequence baseline: the next sample is accepted without loss accounting.

        ``seq`` is the receiver's grid index (``t / 10 ms``), so every node's seq jumps when the
        receiver reboots.  The ingest layer calls this when the receiver clock re-locks.
        """
        self._last_seq = None
        self.rebases += 1

    # -- insertion ------------------------------------------------------------------------------
    def insert(self, s: ImuSample, t_arrival_us: int) -> InsertResult:
        """Insert a host-stamped sample that arrived at ``t_arrival_us``."""
        t = int(s.t_us)
        if self._ring.find_duplicate(t, "seq", int(s.seq), DUPLICATE_TOLERANCE_US):
            self.duplicates += 1
            return InsertResult.DUPLICATE
        res, idx = self._ring.insert(
            t,
            {
                "seq": int(s.seq),
                "t_arr": int(t_arrival_us),
                "q": s.q,
                "acc": s.acc,
                "gyr": s.gyr,
                "flags": s.flags,
                "batt_v": s.batt_v,
                "temp_c": s.temp_c,
                "rssi": s.rssi,
            },
        )
        if res is InsertResult.TOO_OLD:
            self.too_old += 1
            return res
        _align_quats(self._ring.col("q"), idx)
        self._account_seq(int(s.seq), t)
        return res

    def _account_seq(self, seq: int, t: int) -> None:
        """Loss / reorder / restart accounting.

        ``seq`` is the grid index, so a real step of ``k`` slots is also ``k`` periods of elapsed
        sample time.  A step that disagrees with the elapsed time (receiver reboot) is a restart,
        never loss, however small it is.
        """
        self.received += 1
        last = self._last_seq
        if last is None:
            self._last_seq = seq
            self._last_seq_t = t
            return
        gap = (seq - last) % SEQ16_MOD
        if gap == 0:
            return
        elapsed = t - self._last_seq_t
        if gap < SEQ16_HALF:
            if gap > 1:
                consistent = abs(elapsed - gap * SAMPLE_PERIOD_US) <= SEQ_TIME_TOLERANCE_US
                if gap - 1 <= self.max_seq_gap and consistent:
                    self.lost += gap - 1
                else:
                    self.restarts += 1
            self._last_seq = seq
            self._last_seq_t = t
            return
        back = SEQ16_MOD - gap
        consistent = abs(-elapsed - back * SAMPLE_PERIOD_US) <= SEQ_TIME_TOLERANCE_US
        if back <= self.max_seq_gap and consistent:
            self.reordered += 1
            self.lost = max(0, self.lost - 1)
        else:
            self.restarts += 1
            self._last_seq = seq
            self._last_seq_t = t

    # -- queries --------------------------------------------------------------------------------
    @property
    def t_newest_us(self) -> int | None:
        """Sample time of the newest sample (None if empty)."""
        return int(self._ring.t[-1]) if len(self._ring) else None

    @property
    def t_oldest_us(self) -> int | None:
        """Sample time of the oldest buffered sample (None if empty)."""
        return int(self._ring.t[0]) if len(self._ring) else None

    def age_us(self, now_us: int) -> int | None:
        """``now`` minus the newest sample time (None if empty)."""
        newest = self.t_newest_us
        return None if newest is None else now_us - newest

    def _row(self, i: int) -> tuple[FloatArray, FloatArray, FloatArray, int, float, int, int]:
        r = self._ring
        return (
            r.col("q")[i].copy(),
            r.col("acc")[i].copy(),
            r.col("gyr")[i].copy(),
            int(r.col("flags")[i]),
            float(r.col("batt_v")[i]),
            int(r.col("temp_c")[i]),
            int(r.col("rssi")[i]),
        )

    def sample_at(self, t_us: int) -> ImuEval:
        """Evaluate the node at host time ``t_us`` (see module docstring for the semantics)."""
        g = _locate(self._ring, int(t_us), self.cfg)
        t_lo, t_hi, age_lo, age_hi = _ages(self._ring, int(t_us), g)
        if g.lo < 0:
            z3 = np.zeros(VEC_DIM)
            return ImuEval(
                g.status, _EMPTY_Q.copy(), z3, z3.copy(), 0, math.nan, 0, 0, None, None, None, None
            )
        near = _nearest(g)
        q, acc, gyr, flags, batt, temp, rssi = self._row(near)
        if g.kind == "interp":
            r = self._ring
            q = math3d.quat_slerp(r.col("q")[g.lo], r.col("q")[g.hi], g.u)
            acc = (1.0 - g.u) * r.col("acc")[g.lo] + g.u * r.col("acc")[g.hi]
            gyr = (1.0 - g.u) * r.col("gyr")[g.lo] + g.u * r.col("gyr")[g.hi]
        return ImuEval(g.status, q, acc, gyr, flags, batt, temp, rssi, t_lo, t_hi, age_lo, age_hi)

    def window(self, t0_us: int, t1_us: int) -> ImuWindow:
        """Samples with ``t0_us <= t_us <= t1_us`` (copies)."""
        r = self._ring
        a, b = r.range(int(t0_us), int(t1_us))
        return ImuWindow(
            t_us=r.t[a:b].copy(),
            t_arrival_us=r.col("t_arr")[a:b].copy(),
            seq=r.col("seq")[a:b].copy(),
            q=r.col("q")[a:b].copy(),
            acc=r.col("acc")[a:b].copy(),
            gyr=r.col("gyr")[a:b].copy(),
            flags=r.col("flags")[a:b].copy(),
        )

    def stats(self) -> SourceStats:
        """Counters plus rate/latency over the last ``stats_window_s`` of sample time."""
        r = self._ring
        rate, lat_mean, lat_min, lat_max = _seq_stats_window(r.t, r.col("t_arr"), self._window_us)
        total = self.received + self.lost
        return SourceStats(
            received=self.received,
            duplicates=self.duplicates,
            lost=self.lost,
            reordered=self.reordered,
            restarts=self.restarts,
            too_old=self.too_old,
            n_buffered=len(r),
            last_seq=-1 if self._last_seq is None else self._last_seq,
            t_newest_us=int(r.t[-1]) if len(r) else 0,
            rate_hz=rate,
            loss_fraction=self.lost / total if total else 0.0,
            latency_ms_mean=lat_mean,
            latency_ms_min=lat_min,
            latency_ms_max=lat_max,
        )


# =============================================================================== phone buffer
class PhoneBuffer:
    """Ring buffer of one phone's :class:`PhoneSample` stream (host-stamped).

    ``epoch`` (the :class:`~mocap.timesync.PhoneClock` ``world_epoch`` at arrival) separates AR
    worlds: samples are never interpolated across an epoch change.
    """

    def __init__(self, device: int, cfg: BuffersConfig) -> None:
        self.device = device
        self.cfg = cfg
        rows = math.ceil(RING_MARGIN * cfg.capacity_s * cfg.phone_max_rate_hz)
        self._ring = _Ring(
            rows,
            int(cfg.capacity_s * US_PER_S),
            {
                "seq": (np.int64, ()),
                "t_arr": (np.int64, ()),
                "epoch": (np.int32, ()),
                "pos": (np.float64, (VEC_DIM,)),
                "quat": (np.float64, (QUAT_DIM,)),
                "tracking_state": (np.uint8, ()),
                "tracking_reason": (np.uint8, ()),
                "face": (np.bool_, ()),
                "has_blend": (np.bool_, ()),
                "blend": (np.float32, (N_BLENDSHAPES,)),
            },
        )
        self._window_us = int(cfg.stats_window_s * US_PER_S)
        self._last_seq: int | None = None
        self._last_epoch: int | None = None
        self.received = 0
        self.duplicates = 0
        self.lost = 0
        self.reordered = 0
        self.restarts = 0  #: world resets seen by the buffer
        self.too_old = 0

    def __len__(self) -> int:
        return len(self._ring)

    def insert(self, s: PhoneSample, t_arrival_us: int, epoch: int = 0) -> InsertResult:
        """Insert a host-stamped phone sample arrived at ``t_arrival_us`` in AR world ``epoch``."""
        t = int(s.t_us)
        if self._ring.find_duplicate(t, "seq", int(s.seq), PHONE_DUPLICATE_TOLERANCE_US):
            self.duplicates += 1
            return InsertResult.DUPLICATE
        blend = s.blendshapes
        res, idx = self._ring.insert(
            t,
            {
                "seq": int(s.seq),
                "t_arr": int(t_arrival_us),
                "epoch": int(epoch),
                "pos": s.pos,
                "quat": s.quat,
                "tracking_state": s.tracking_state,
                "tracking_reason": s.tracking_reason,
                "face": s.face_tracked,
                "has_blend": blend is not None,
                "blend": blend if blend is not None else 0.0,
            },
        )
        if res is InsertResult.TOO_OLD:
            self.too_old += 1
            return res
        # sign continuity only within an epoch (worlds are unrelated)
        self._align_epoch_quats(idx)
        self._account_seq(int(s.seq), int(epoch))
        return res

    def _align_epoch_quats(self, i: int) -> None:
        q = self._ring.col("quat")
        ep = self._ring.col("epoch")
        n = q.shape[0]
        if i > 0 and ep[i - 1] == ep[i] and float(np.dot(q[i - 1], q[i])) < 0.0:
            q[i] = -q[i]
        j = i + 1
        while j < n and ep[j] == ep[j - 1] and float(np.dot(q[j - 1], q[j])) < 0.0:
            q[j] = -q[j]
            j += 1

    def _account_seq(self, seq: int, epoch: int) -> None:
        self.received += 1
        if self._last_epoch is None or epoch != self._last_epoch:
            if self._last_epoch is not None:
                self.restarts += 1
            self._last_epoch = epoch
            self._last_seq = seq
            return
        last = self._last_seq
        assert last is not None
        if seq > last:
            self.lost += seq - last - 1
            self._last_seq = seq
        elif seq < last:
            self.reordered += 1
            self.lost = max(0, self.lost - 1)

    @property
    def t_newest_us(self) -> int | None:
        """Sample time of the newest sample (None if empty)."""
        return int(self._ring.t[-1]) if len(self._ring) else None

    def age_us(self, now_us: int) -> int | None:
        """``now`` minus the newest sample time (None if empty)."""
        newest = self.t_newest_us
        return None if newest is None else now_us - newest

    def sample_at(self, t_us: int) -> PhoneEval:
        """Evaluate the phone at host time ``t_us`` (see module docstring)."""
        r = self._ring
        g = _locate(r, int(t_us), self.cfg, r.col("epoch") if len(r) else None)
        t_lo, t_hi, age_lo, age_hi = _ages(r, int(t_us), g)
        if g.lo < 0:
            return PhoneEval(
                g.status, np.zeros(VEC_DIM), _EMPTY_Q.copy(), 0, 0, False, None, 0,
                None, None, None, None,
            )  # fmt: skip
        near = _nearest(g)
        pos = r.col("pos")[near].copy()
        quat = r.col("quat")[near].copy()
        if g.kind == "interp":
            pos = (1.0 - g.u) * r.col("pos")[g.lo] + g.u * r.col("pos")[g.hi]
            quat = math3d.quat_slerp(r.col("quat")[g.lo], r.col("quat")[g.hi], g.u)
        blend = r.col("blend")[near].astype(np.float64) if r.col("has_blend")[near] else None
        return PhoneEval(
            g.status,
            pos,
            quat,
            int(r.col("tracking_state")[near]),
            int(r.col("tracking_reason")[near]),
            bool(r.col("face")[near]),
            blend,
            int(r.col("epoch")[g.lo]),
            t_lo,
            t_hi,
            age_lo,
            age_hi,
        )

    def window(self, t0_us: int, t1_us: int) -> PhoneWindow:
        """Samples with ``t0_us <= t_us <= t1_us`` (copies)."""
        r = self._ring
        a, b = r.range(int(t0_us), int(t1_us))
        return PhoneWindow(
            t_us=r.t[a:b].copy(),
            t_arrival_us=r.col("t_arr")[a:b].copy(),
            seq=r.col("seq")[a:b].copy(),
            epoch=r.col("epoch")[a:b].astype(np.int64),
            pos=r.col("pos")[a:b].copy(),
            quat=r.col("quat")[a:b].copy(),
            tracking_state=r.col("tracking_state")[a:b].copy(),
            tracking_reason=r.col("tracking_reason")[a:b].copy(),
            face_tracked=r.col("face")[a:b].copy(),
        )

    def stats(self) -> SourceStats:
        """Counters plus rate/latency over the last ``stats_window_s`` of sample time."""
        r = self._ring
        rate, lat_mean, lat_min, lat_max = _seq_stats_window(r.t, r.col("t_arr"), self._window_us)
        total = self.received + self.lost
        return SourceStats(
            received=self.received,
            duplicates=self.duplicates,
            lost=self.lost,
            reordered=self.reordered,
            restarts=self.restarts,
            too_old=self.too_old,
            n_buffered=len(r),
            last_seq=-1 if self._last_seq is None else self._last_seq,
            t_newest_us=int(r.t[-1]) if len(r) else 0,
            rate_hz=rate,
            loss_fraction=self.lost / total if total else 0.0,
            latency_ms_mean=lat_mean,
            latency_ms_min=lat_min,
            latency_ms_max=lat_max,
        )
