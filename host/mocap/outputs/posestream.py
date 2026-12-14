"""MPOS v1 pose stream (SPEC 5.6): UDP sender and a non-blocking, latest-frame receiver.

The wire format lives in :mod:`mocap.protocol` (``pack_mpos`` / ``unpack_mpos``); this module only
moves datagrams.  Consumers (``tools/viz.py``, tests; the Blender add-on carries its own copy of the
decoder because it cannot import this package) use :class:`PoseStreamReceiver`.
"""

from __future__ import annotations

import contextlib
import socket
import time
from dataclasses import dataclass
from types import TracebackType

from ..protocol import (
    MPOS_DEFAULT_HOST,
    MPOS_DEFAULT_PORT,
    MPOS_RATE_HZ,
    MPOS_SIZE,
    MposFrame,
    ProtocolError,
    mpos_from_pose,
    pack_mpos,
    unpack_mpos,
)
from ..types import PoseFrame

#: Largest datagram the receiver will accept (anything bigger is not MPOS v1 and is counted bad).
RECV_BUFFER_BYTES: int = 2048
#: Datagrams drained per :meth:`PoseStreamReceiver.poll` call at most (bounds latency of one call).
MAX_DRAIN_PER_POLL: int = 4096
#: SO_RCVBUF requested for the receiver socket.
SOCKET_RCVBUF_BYTES: int = 1 << 20
SEQ_MODULUS: int = 1 << 32
#: A seq this many packets (or more) *behind* the last one means the sender restarted
#: (not reordering).
RESTART_BACKWARD_PACKETS: int = 1000
#: A packet is reordering only if its seq is <= RESTART_BACKWARD_PACKETS behind AND its t_us is
#: within this window at or before the last accepted one; anything else going back is a restart.
REORDER_WINDOW_US: int = 1_000_000
_MONOTONIC = time.monotonic


class PoseStreamSender:
    """Sends solver ``PoseFrame`` s as MPOS v1 datagrams.

    ``rate_hz`` decimates the (100 Hz) tick stream: every ``round(source_rate_hz / rate_hz)``-th
    frame is sent.  ``seq`` counts *sent* packets.
    """

    def __init__(
        self,
        host: str = MPOS_DEFAULT_HOST,
        port: int = MPOS_DEFAULT_PORT,
        rate_hz: float = float(MPOS_RATE_HZ),
        source_rate_hz: float = float(MPOS_RATE_HZ),
    ) -> None:
        if rate_hz <= 0 or source_rate_hz <= 0:
            raise ValueError("rates must be > 0")
        self.addr = (host, int(port))
        self.stride = max(1, round(source_rate_hz / rate_hz))
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setblocking(False)
        self._count = 0
        self.seq = 0
        self.sent = 0
        self.errors = 0

    def send(self, pose: PoseFrame) -> bool:
        """Send ``pose`` (subject to decimation).  Returns True if a datagram was sent."""
        take = self._count % self.stride == 0
        self._count += 1
        if not take:
            return False
        return self.send_frame(mpos_from_pose(self.seq, pose))

    def send_frame(self, frame: MposFrame) -> bool:
        """Send an already built MPOS frame (its own ``seq`` is kept)."""
        try:
            self._sock.sendto(pack_mpos(frame), self.addr)
        except (BlockingIOError, OSError):
            self.errors += 1
            return False
        self.seq = (frame.seq + 1) % SEQ_MODULUS
        self.sent += 1
        return True

    def close(self) -> None:
        """Close the socket (idempotent)."""
        self._sock.close()

    def __enter__(self) -> PoseStreamSender:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


@dataclass(frozen=True)
class ReceiverStats:
    """Counters of a :class:`PoseStreamReceiver`."""

    received: int  #: valid MPOS datagrams
    bad: int  #: datagrams that failed to parse
    lost: int  #: sequence gaps (packets missing between consecutive received ones)
    reordered: int  #: packets whose seq was not newer than the last one (discarded)


class PoseStreamReceiver:
    """Non-blocking MPOS receiver with latest-frame semantics.

    ``poll()`` drains the socket and returns the newest frame received since the last call (or
    ``None``); older frames in the same drain are dropped (counted in ``skipped``).  ``latest`` is
    the newest frame ever received.  Pass ``port=0`` to bind an ephemeral port (see ``port``).
    """

    def __init__(self, host: str = MPOS_DEFAULT_HOST, port: int = MPOS_DEFAULT_PORT) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        with contextlib.suppress(OSError):  # platform dependent
            self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, SOCKET_RCVBUF_BYTES)
        self._sock.bind((host, int(port)))
        self._sock.setblocking(False)
        self.port: int = self._sock.getsockname()[1]
        self.latest: MposFrame | None = None
        self.latest_time: float | None = None  #: ``time.monotonic()`` of the newest frame
        self.received = 0
        self.bad = 0
        self.lost = 0
        self.reordered = 0
        self.skipped = 0
        self._last_seq: int | None = None
        self._last_t_us: int = 0

    def poll(self) -> MposFrame | None:
        """Drain pending datagrams; return the newest new frame, or None."""
        newest: MposFrame | None = None
        for _ in range(MAX_DRAIN_PER_POLL):
            try:
                data = self._sock.recv(RECV_BUFFER_BYTES)
            except (BlockingIOError, InterruptedError):
                break
            except ConnectionResetError:  # Windows: ICMP port-unreachable from a former send
                continue
            if len(data) != MPOS_SIZE:
                self.bad += 1
                continue
            try:
                frame = unpack_mpos(data)
            except ProtocolError:
                self.bad += 1
                continue
            if not self._accept(frame.seq, frame.t_us):
                continue
            if newest is not None:
                self.skipped += 1
            newest = frame
        if newest is not None:
            self.latest = newest
            self.latest_time = _MONOTONIC()
        return newest

    def _accept(self, seq: int, t_us: int) -> bool:
        last = self._last_seq
        if last is not None:
            delta = (seq - last) % SEQ_MODULUS
            backward = SEQ_MODULUS - delta
            # short step back with a timestamp just before the last one = reordering; anything
            # else going back (far seq, newer t_us, or t_us >1 s older) = sender restart
            if delta == 0 or (
                delta > SEQ_MODULUS // 2
                and backward <= RESTART_BACKWARD_PACKETS
                and 0 <= self._last_t_us - t_us <= REORDER_WINDOW_US
            ):
                self.reordered += 1
                return False
            if delta > SEQ_MODULUS // 2:  # sender restarted: resynchronise without counting loss
                self._last_seq = seq
                self._last_t_us = t_us
                self.received += 1
                return True
            self.lost += delta - 1
        self._last_seq = seq
        self._last_t_us = t_us
        self.received += 1
        return True

    def wait(self, timeout_s: float) -> MposFrame | None:
        """Block up to ``timeout_s`` for a new frame (uses ``select``)."""
        import select

        deadline = _MONOTONIC() + timeout_s
        while True:
            frame = self.poll()
            if frame is not None:
                return frame
            remaining = deadline - _MONOTONIC()
            if remaining <= 0:
                return None
            select.select([self._sock], [], [], remaining)

    def age_s(self) -> float | None:
        """Seconds since the newest frame arrived (None if none yet)."""
        return None if self.latest_time is None else _MONOTONIC() - self.latest_time

    @property
    def stats(self) -> ReceiverStats:
        """Snapshot of the counters."""
        return ReceiverStats(self.received, self.bad, self.lost, self.reordered)

    def close(self) -> None:
        """Close the socket (idempotent)."""
        self._sock.close()

    def __enter__(self) -> PoseStreamReceiver:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
