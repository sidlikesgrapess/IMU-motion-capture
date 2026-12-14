"""Ingestion: logged records -> time-synced, buffered samples (SPEC sections 5.3, 5.5, 9.2).

:class:`Ingest` is the single entry point of the host data path::

    ing = Ingest(cfg)
    ing.feed(SRC_RX_FRAME, t_host_us, frame_with_crc)      # live, or replayed from a .mclg
    buf = ing.imu_buffer(node_id)                          # time-ordered, host-stamped samples
    ev = buf.sample_at(t_tick_us - latency_us)

It is pure and deterministic: no wall clock, no threads, no randomness.  Every time it needs "now"
it uses the largest ``t_host_us`` fed so far, so feeding the same records twice into two fresh
instances produces bit-identical buffers.  The live readers (:mod:`mocap.io_serial`,
:mod:`mocap.io_phone`) and the log player call exactly the same :meth:`Ingest.feed`.

Timestamp policy (see ``docs/notes/ingestion.md``)
    * A receiver SAMPLE is stamped **once**, at arrival, with the receiver clock fit (TIME frames)
      and then never revised.  A node sample's ``t_us`` is the receiver time at the sample grid
      instant, so ``stamp = fit(t_us)`` carries no arrival jitter.
    * **HOLD until ready**: while the clock has no usable fit (start-up, after a re-lock), samples
      are parked in a bounded queue and stamped as soon as the clock is ready (typically 0.5 s).
      Parked samples are never stamped with a guess.
    * A sample whose mapped time is implausible against its arrival (older than
      ``*_sample_max_latency_ms`` or later than ``*_sample_max_future_ms`` ahead of arrival) is
      parked too: that is what a receiver / phone clock jump looks like before the re-lock.  After
      the re-lock it is re-evaluated; if it is still implausible it is dropped (counted).
    * Parked entries expire after ``*_pending_max_ms`` of log time and the queue is capped at
      ``*_pending_max_samples`` (oldest dropped, counted).
    * Phone HCAP samples follow the same rules with the :class:`~mocap.timesync.PhoneClock`
      (HPNG/HPOG ping-pong).  The AR-world epoch at arrival is stored with every phone sample.

Events (``IngestEvent``): ``rx_ready``, ``rx_relock``, ``phone_ready``, ``phone_relock``,
``phone_world_reset``, ``phone_addr``, ``node_restart``, plus every logged ``source 3`` event under
its own name (e.g. ``calib_pose``).  They are kept in a bounded deque and delivered to handlers.
"""

from __future__ import annotations

import json
import queue
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .buffers import FloatArray, ImuBuffer, InsertResult, PhoneBuffer
from .config import US_PER_MS, Config
from .livelink import decode_livelink_face
from .logfmt import MclgRecord
from .protocol import (
    SRC_EVENT,
    SRC_FACE,
    SRC_HCAP,
    SRC_HPOG,
    SRC_PHONE_TAG,
    SRC_RX_FRAME,
    ProtocolError,
    SampleFrame,
    StatusFrame,
    TimeFrame,
    decode_rx_frame,
    phone_frame_to_phone_sample,
    sample_frame_to_imu_sample,
    unpack_hcap,
    unpack_hpog,
)
from .timesync import ClockUpdate, PhoneClock, ReceiverClock, ping_seq_device
from .types import N_SEG

#: Callable that receives one raw record ``(source, t_host_us, payload)``.
RecordSink = Callable[[int, int, bytes], None]

EVENT_HISTORY: int = 1000  #: bounded event deque length
KIND_RX_READY = "rx_ready"
KIND_RX_RELOCK = "rx_relock"
KIND_PHONE_READY = "phone_ready"
KIND_PHONE_RELOCK = "phone_relock"
KIND_PHONE_WORLD_RESET = "phone_world_reset"
KIND_PHONE_ADDR = "phone_addr"
KIND_NODE_RESTART = "node_restart"
FACE_MAX_AGE_US: int = 500_000  #: a face frame older than this is no longer reported
RX_FLUSH_BATCH: int = 32  #: parked samples stamped per fed record once the clock is ready


class QueueSink:
    """Thread-safe :data:`RecordSink` that hands records to a consumer thread.

    Non-blocking for the producer: when the queue is full the record is dropped and counted.
    """

    def __init__(self, maxsize: int = 0) -> None:
        self._q: queue.Queue[tuple[int, int, bytes]] = queue.Queue(maxsize)
        self.n_dropped: int = 0

    def __call__(self, source: int, t_host_us: int, payload: bytes) -> None:
        try:
            self._q.put_nowait((source, t_host_us, payload))
        except queue.Full:
            self.n_dropped += 1

    def get(self, timeout: float | None = None) -> tuple[int, int, bytes] | None:
        """Next record, or ``None`` on timeout."""
        try:
            return self._q.get(timeout=timeout)
        except queue.Empty:
            return None

    def drain(self) -> list[tuple[int, int, bytes]]:
        """All queued records (non-blocking)."""
        out: list[tuple[int, int, bytes]] = []
        while True:
            try:
                out.append(self._q.get_nowait())
            except queue.Empty:
                return out


@dataclass(frozen=True)
class IngestEvent:
    """Something noteworthy that happened while ingesting (``data`` is JSON-like)."""

    t_host_us: int
    kind: str
    data: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class IngestCounters:
    """Monotonic counters of everything :class:`Ingest` saw or dropped."""

    n_records: int = 0
    n_rx_frames: int = 0
    n_time_frames: int = 0
    n_sample_frames: int = 0
    n_status_frames: int = 0
    n_hcap: int = 0
    n_hpog: int = 0
    n_events: int = 0
    n_phone_tags: int = 0
    n_face: int = 0  #: Live Link Face frames
    n_decode_errors: int = 0  #: malformed rx frame / HCAP / HPOG / event payloads
    n_unknown_source: int = 0
    n_bad_node: int = 0  #: SAMPLE with node_id outside 0..14
    n_imu_stamped: int = 0
    n_phone_stamped: int = 0
    n_rx_parked: int = 0  #: samples that had to wait (clock not ready / implausible)
    n_phone_parked: int = 0
    n_rx_dropped_expired: int = 0
    n_rx_dropped_overflow: int = 0
    n_rx_dropped_implausible: int = 0
    n_phone_dropped_expired: int = 0
    n_phone_dropped_overflow: int = 0
    n_phone_dropped_implausible: int = 0


@dataclass(frozen=True)
class _PendingRx:
    t_arrival_us: int
    frame: SampleFrame


@dataclass(frozen=True)
class _PendingPhone:
    t_arrival_us: int
    frame: Any  # PhoneFrame
    epoch: int


class Ingest:
    """Decode, time-sync and buffer everything the host receives.  See the module docstring."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self._ts = cfg.solver.timesync
        self._buf_cfg = cfg.solver.buffers
        self._sync_cfg = cfg.network.phone_sync
        self._max_seq_gap = cfg.nodes.liveness.max_seq_gap
        self.rx_clock = ReceiverClock(self._ts)
        self.counters = IngestCounters()
        self.now_us: int = 0  #: largest ``t_host_us`` fed so far (the only notion of "now")
        self.last_status: StatusFrame | None = None
        self.last_status_t_host_us: int | None = None
        self._imu: dict[int, ImuBuffer] = {}
        self._phone_buf: dict[int, PhoneBuffer] = {}
        self._phone_clk: dict[int, PhoneClock] = {}
        self._phone_addr: dict[int, str] = {}
        self._face: tuple[int, FloatArray] | None = None  # (arrival us, (52,) blendshapes)
        self._rx_pending: deque[_PendingRx] = deque()
        self._rx_flush: deque[_PendingRx] = deque()  # released by a ready clock, stamped in batches
        self._phone_pending: dict[int, deque[_PendingPhone]] = {}
        self._rx_was_ready = False
        self._phone_was_ready: dict[int, bool] = {}
        self._events: deque[IngestEvent] = deque(maxlen=EVENT_HISTORY)
        self._handlers: list[Callable[[IngestEvent], None]] = []
        self._rx_max_latency_us = self._ts.rx_sample_max_latency_ms * US_PER_MS
        self._rx_max_future_us = self._ts.rx_sample_max_future_ms * US_PER_MS
        self._rx_pending_ttl_us = int(self._ts.rx_pending_max_ms * US_PER_MS)
        self._ph_max_latency_us = self._ts.phone_sample_max_latency_ms * US_PER_MS
        self._ph_max_future_us = self._ts.phone_sample_max_future_ms * US_PER_MS
        self._ph_pending_ttl_us = int(self._ts.phone_pending_max_ms * US_PER_MS)

    # ============================================================================== entry points
    def feed(self, source: int, t_host_us: int, payload: bytes) -> None:
        """Process one record.  ``t_host_us`` is the host arrival time (monotonic microseconds)."""
        t = int(t_host_us)
        self.now_us = max(self.now_us, t)
        self.counters.n_records += 1
        if source == SRC_RX_FRAME:
            self._on_rx_frame(t, payload)
        elif source == SRC_HCAP:
            self._on_hcap(t, payload)
        elif source == SRC_HPOG:
            self._on_hpog(t, payload)
        elif source == SRC_EVENT:
            self._on_event(t, payload)
        elif source == SRC_PHONE_TAG:
            self._on_phone_tag(t, payload)
        elif source == SRC_FACE:
            self._on_face(t, payload)
        else:
            self.counters.n_unknown_source += 1
        self._drain_rx_flush()
        self._expire_pending()

    def feed_record(self, rec: MclgRecord) -> None:
        """:meth:`feed` with an :class:`~mocap.logfmt.MclgRecord`."""
        self.feed(rec.source, rec.t_host_us, rec.payload)

    def feed_records(self, records: Iterable[MclgRecord]) -> None:
        """Feed many records in order."""
        for rec in records:
            self.feed_record(rec)

    # ============================================================================ events / state
    def add_handler(self, handler: Callable[[IngestEvent], None]) -> None:
        """Call ``handler(event)`` synchronously for every future event."""
        self._handlers.append(handler)

    def drain_events(self) -> list[IngestEvent]:
        """Return and clear the buffered events (oldest first)."""
        out = list(self._events)
        self._events.clear()
        return out

    def _emit(self, t_host_us: int, kind: str, data: Mapping[str, Any] | None = None) -> None:
        ev = IngestEvent(t_host_us, kind, dict(data) if data else {})
        self._events.append(ev)
        for h in self._handlers:
            h(ev)

    # --- accessors -------------------------------------------------------------------------
    def imu_buffer(self, node_id: int) -> ImuBuffer | None:
        """Buffer of node ``node_id`` (None until its first sample was stamped)."""
        return self._imu.get(node_id)

    @property
    def imu_buffers(self) -> Mapping[int, ImuBuffer]:
        """All node buffers by node id."""
        return self._imu

    def phone_buffer(self, device: int) -> PhoneBuffer | None:
        """Buffer of the phone with HCAP ``device`` byte (None until its first stamped sample)."""
        return self._phone_buf.get(device)

    @property
    def phone_buffers(self) -> Mapping[int, PhoneBuffer]:
        """All phone buffers by device byte."""
        return self._phone_buf

    def phone_clock(self, device: int) -> PhoneClock | None:
        """Clock of the phone ``device`` (None until the first HCAP / HPOG of it)."""
        return self._phone_clk.get(device)

    @property
    def phone_clocks(self) -> Mapping[int, PhoneClock]:
        """All phone clocks by device byte."""
        return self._phone_clk

    @property
    def phone_addrs(self) -> Mapping[int, str]:
        """Last known ``ip:port`` of every phone (from the logged ``phone_addr`` tags)."""
        return self._phone_addr

    def face_blendshapes(self) -> FloatArray | None:
        """Latest Live Link Face blendshapes (52, ARKit order), ``None`` if none arrived in the last
        ``FACE_MAX_AGE_US`` of log time.  Stamped with the host arrival time (no clock sync)."""
        if self._face is None or self.now_us - self._face[0] > FACE_MAX_AGE_US:
            return None
        return self._face[1]

    def n_pending(self) -> tuple[int, int]:
        """``(receiver samples, phone samples)`` currently parked."""
        return len(self._rx_pending) + len(self._rx_flush), sum(
            len(q) for q in self._phone_pending.values()
        )

    # ================================================================================ rx frames
    def _on_rx_frame(self, t: int, payload: bytes) -> None:
        c = self.counters
        try:
            frame = decode_rx_frame(payload)
        except ProtocolError:
            c.n_decode_errors += 1
            return
        c.n_rx_frames += 1
        if isinstance(frame, TimeFrame):
            c.n_time_frames += 1
            self._on_time(t, frame)
        elif isinstance(frame, SampleFrame):
            c.n_sample_frames += 1
            self._on_sample(t, frame)
        elif isinstance(frame, StatusFrame):
            c.n_status_frames += 1
            self.last_status = frame
            self.last_status_t_host_us = t

    def _on_time(self, t: int, frame: TimeFrame) -> None:
        clock = self.rx_clock
        update = clock.update(frame.t_us, t)
        relocked = update is ClockUpdate.RELOCKED
        if relocked:
            self._emit(
                t,
                KIND_RX_RELOCK,
                {"epoch": clock.epoch, "step_us": clock.last_relock_step_us},
            )
            # node seq is the receiver's grid index: it jumps for every node when the receiver
            # reboots.  That is a re-lock, not loss, so restart the seq baselines before any
            # parked sample of the new time base is inserted.
            for buf in self._imu.values():
                buf.rebase_seq()
        ready = clock.ready
        became_ready = ready and not self._rx_was_ready
        self._rx_was_ready = ready
        if became_ready:
            self._emit(
                t,
                KIND_RX_READY,
                {"epoch": clock.epoch, "offset_us": clock.offset_us, "drift_ppm": clock.drift_ppm},
            )
        if ready and self._rx_pending and (became_ready or relocked):
            self._flush_rx_pending()

    def _plausible_rx(self, y: float, t_arrival: int) -> bool:
        age = t_arrival - y
        return -self._rx_max_future_us <= age <= self._rx_max_latency_us

    def _try_stamp_rx(self, t_arrival: int, f: SampleFrame) -> bool:
        """Stamp and insert ``f`` if the clock is ready and the mapped time is plausible."""
        y = self.rx_clock.to_host_us(f.t_us)
        if y is None or not self._plausible_rx(y, t_arrival):
            return False
        stamped = self.rx_clock.stamp(f.t_us)
        assert stamped is not None
        sample = sample_frame_to_imu_sample(f, round(stamped))
        buf = self._imu.get(sample.node_id)
        if buf is None:
            buf = ImuBuffer(sample.node_id, self._buf_cfg, self._max_seq_gap)
            self._imu[sample.node_id] = buf
        restarts = buf.restarts
        res = buf.insert(sample, t_arrival)
        if res is not InsertResult.DUPLICATE and res is not InsertResult.TOO_OLD:
            self.counters.n_imu_stamped += 1
        if buf.restarts != restarts:
            self._emit(t_arrival, KIND_NODE_RESTART, {"node_id": sample.node_id, "seq": f.seq})
        return True

    def _on_sample(self, t: int, f: SampleFrame) -> None:
        if not 0 <= f.node_id < N_SEG:
            self.counters.n_bad_node += 1
            return
        if self._rx_flush or not self._try_stamp_rx(t, f):  # keep order behind the flush queue
            self._park_rx(t, f)

    def _park_rx(self, t: int, f: SampleFrame) -> None:
        self.counters.n_rx_parked += 1
        q = self._rx_flush if self._rx_flush else self._rx_pending
        q.append(_PendingRx(t, f))
        while len(q) > self._ts.rx_pending_max_samples:
            q.popleft()
            self.counters.n_rx_dropped_overflow += 1

    def _flush_rx_pending(self) -> None:
        """Release the parked samples; :meth:`_drain_rx_flush` stamps them a batch per record, so
        the TIME frame that makes the clock ready does not stall the reader for the backlog."""
        self._rx_flush.extend(self._rx_pending)
        self._rx_pending.clear()

    def _drain_rx_flush(self) -> None:
        if not self.rx_clock.ready:
            return
        for _ in range(min(RX_FLUSH_BATCH, len(self._rx_flush))):
            p = self._rx_flush.popleft()
            if not self._try_stamp_rx(p.t_arrival_us, p.frame):
                self.counters.n_rx_dropped_implausible += 1

    # ============================================================================== phone: HCAP
    def _ensure_phone(self, device: int) -> PhoneClock:
        clk = self._phone_clk.get(device)
        if clk is None:
            clk = PhoneClock(self._ts, self._sync_cfg, device)
            self._phone_clk[device] = clk
            self._phone_pending[device] = deque()
            self._phone_was_ready[device] = False
        return clk

    def _on_hcap(self, t: int, payload: bytes) -> None:
        try:
            f = unpack_hcap(payload)
        except ProtocolError:
            self.counters.n_decode_errors += 1
            return
        self.counters.n_hcap += 1
        clk = self._ensure_phone(f.device)
        if clk.observe_hcap(f.seq, f.t_phone_s):
            self._emit(
                t,
                KIND_PHONE_WORLD_RESET,
                {"device": f.device, "world_epoch": clk.world_epoch, "seq": f.seq},
            )
        if not self._try_stamp_phone(t, f, clk.world_epoch):
            self._park_phone(f.device, t, f, clk.world_epoch)

    def _try_stamp_phone(self, t_arrival: int, f: Any, epoch: int) -> bool:
        clk = self._phone_clk[f.device]
        y = clk.to_host_us(f.t_phone_s)
        if y is None:
            return False
        age = t_arrival - y
        if not -self._ph_max_future_us <= age <= self._ph_max_latency_us:
            return False
        stamped = clk.stamp(f.t_phone_s)
        assert stamped is not None
        sample = phone_frame_to_phone_sample(f, round(stamped))
        buf = self._phone_buf.get(f.device)
        if buf is None:
            buf = PhoneBuffer(f.device, self._buf_cfg)
            self._phone_buf[f.device] = buf
        res = buf.insert(sample, t_arrival, epoch)
        if res is not InsertResult.DUPLICATE and res is not InsertResult.TOO_OLD:
            self.counters.n_phone_stamped += 1
        return True

    def _park_phone(self, device: int, t: int, f: Any, epoch: int) -> None:
        self.counters.n_phone_parked += 1
        q = self._phone_pending[device]
        q.append(_PendingPhone(t, f, epoch))
        while len(q) > self._ts.phone_pending_max_samples:
            q.popleft()
            self.counters.n_phone_dropped_overflow += 1

    def _flush_phone_pending(self, device: int) -> None:
        q = self._phone_pending[device]
        self._phone_pending[device] = deque()
        for p in q:
            if not self._try_stamp_phone(p.t_arrival_us, p.frame, p.epoch):
                self.counters.n_phone_dropped_implausible += 1

    # ============================================================================== phone: HPOG
    def _on_hpog(self, t: int, payload: bytes) -> None:
        try:
            pong = unpack_hpog(payload)
        except ProtocolError:
            self.counters.n_decode_errors += 1
            return
        self.counters.n_hpog += 1
        device = ping_seq_device(pong.ping_seq)
        clk = self._ensure_phone(device)
        update = clk.add_hpog(pong, t)
        relocked = update is ClockUpdate.RELOCKED
        if relocked:
            self._emit(t, KIND_PHONE_RELOCK, {"device": device, "epoch": clk.epoch})
        ready = clk.ready
        became_ready = ready and not self._phone_was_ready[device]
        self._phone_was_ready[device] = ready
        if became_ready:
            self._emit(
                t,
                KIND_PHONE_READY,
                {
                    "device": device,
                    "offset_us": clk.offset_us,
                    "drift_ppm": clk.drift_ppm,
                    "rtt_min_us": clk.rtt_min_us,
                },
            )
        if ready and self._phone_pending[device] and (became_ready or relocked):
            self._flush_phone_pending(device)

    # ================================================================================ face
    def _on_face(self, t: int, payload: bytes) -> None:
        try:
            pkt = decode_livelink_face(payload)
        except ProtocolError:
            self.counters.n_decode_errors += 1
            return
        self.counters.n_face += 1
        self._face = (t, pkt.blendshapes.astype(np.float64))

    # ====================================================================== events and phone tags
    def _on_event(self, t: int, payload: bytes) -> None:
        obj = self._parse_json(payload)
        if obj is None or not isinstance(obj.get("event"), str):
            self.counters.n_decode_errors += 1
            return
        self.counters.n_events += 1
        data = {k: v for k, v in obj.items() if k != "event"}
        self._emit(t, obj["event"], data)

    def _on_phone_tag(self, t: int, payload: bytes) -> None:
        obj = self._parse_json(payload)
        if obj is None or not isinstance(obj.get("device"), int) or "addr" not in obj:
            self.counters.n_decode_errors += 1
            return
        self.counters.n_phone_tags += 1
        device = int(obj["device"])
        addr = str(obj["addr"])
        changed = self._phone_addr.get(device) != addr
        self._phone_addr[device] = addr
        if changed:
            self._emit(t, KIND_PHONE_ADDR, {"device": device, "addr": addr})

    @staticmethod
    def _parse_json(payload: bytes) -> dict[str, Any] | None:
        try:
            obj = json.loads(bytes(payload).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        return obj if isinstance(obj, dict) else None

    # ================================================================================== expiry
    def _expire_pending(self) -> None:
        cutoff = self.now_us - self._rx_pending_ttl_us
        for q in (self._rx_flush, self._rx_pending):
            while q and q[0].t_arrival_us < cutoff:
                q.popleft()
                self.counters.n_rx_dropped_expired += 1
        cutoff = self.now_us - self._ph_pending_ttl_us
        for pq in self._phone_pending.values():
            while pq and pq[0].t_arrival_us < cutoff:
                pq.popleft()
                self.counters.n_phone_dropped_expired += 1
