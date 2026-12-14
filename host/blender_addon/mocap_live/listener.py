"""Non-blocking MPOS UDP listener (no ``bpy``, no threads).

The Blender timer calls :meth:`MposListener.drain` every few milliseconds; the socket is
non-blocking so nothing here can stall the UI.  Counters follow the host receiver: ``received``,
``bad`` (wrong size / magic / version), ``lost`` (sequence gaps) and ``reordered``.
"""

from __future__ import annotations

import socket
import time

from . import mpos

#: largest datagram read in one call (valid packets are 488 B; anything bigger is counted as bad)
RECV_BUFFER = 2048
#: upper bound on packets drained per call so a flood cannot freeze the UI
MAX_DRAIN = 512
#: a sequence step backwards larger than this is a sender restart, not reordering
RESTART_BACKWARD_PACKETS = 1000
#: reordering = seq <= RESTART_BACKWARD_PACKETS behind AND t_us within this window at or before
#: the last accepted packet; anything else going backwards is a restart
REORDER_WINDOW_US = 1_000_000
SEQ_MODULUS = 1 << 32
#: kernel receive buffer requested for the socket (bytes)
SOCKET_RCVBUF = 1 << 20


class MposListener:
    """Binds ``host:port`` (UDP) and decodes whatever arrives."""

    def __init__(self, host: str = mpos.DEFAULT_HOST, port: int = mpos.DEFAULT_PORT) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, SOCKET_RCVBUF)
            self._sock.bind((host, port))
            self._sock.setblocking(False)
        except OSError:
            self._sock.close()
            raise
        self.addr: tuple[str, int] = self._sock.getsockname()
        self.received = 0
        self.bad = 0
        self.lost = 0
        self.reordered = 0
        self.last_rx_s: float | None = None
        self._expect: int | None = None
        self._last_t_us: int = 0

    @property
    def port(self) -> int:
        return self.addr[1]

    def close(self) -> None:
        self._sock.close()

    def drain(self, max_packets: int = MAX_DRAIN) -> list[mpos.MposFrame]:
        """All packets waiting in the socket, oldest first (never blocks)."""
        out: list[mpos.MposFrame] = []
        for _ in range(max_packets):
            try:
                data = self._sock.recv(RECV_BUFFER)
            except (BlockingIOError, InterruptedError):
                break
            except OSError:
                # e.g. WSAECONNRESET after an ICMP port-unreachable on Windows: ignore
                continue
            try:
                frame = mpos.decode(data)
            except mpos.MposError:
                self.bad += 1
                continue
            if not self._accept(frame.seq, frame.t_us):
                continue
            self.received += 1
            self.last_rx_s = time.monotonic()
            out.append(frame)
        return out

    def age_s(self) -> float | None:
        """Seconds since the last valid packet (``None`` if none yet)."""
        return None if self.last_rx_s is None else time.monotonic() - self.last_rx_s

    def _accept(self, seq: int, t_us: int) -> bool:
        if self._expect is None:
            self._expect = (seq + 1) % SEQ_MODULUS
            self._last_t_us = t_us
            return True
        step = (seq - self._expect) % SEQ_MODULUS
        if step == 0:
            self._expect = (seq + 1) % SEQ_MODULUS
        elif step < SEQ_MODULUS // 2:
            self.lost += step
            self._expect = (seq + 1) % SEQ_MODULUS
        else:
            back = SEQ_MODULUS - step
            # same rule as the host receiver: short step back with a timestamp just before the
            # last one = reordering; anything else = sender restart
            if (
                back <= RESTART_BACKWARD_PACKETS
                and 0 <= self._last_t_us - t_us <= REORDER_WINDOW_US
            ):
                self.reordered += 1
                return False
            self._expect = (seq + 1) % SEQ_MODULUS  # sender restarted
        self._last_t_us = t_us
        return True


class RateMeter:
    """Exponentially weighted packet-rate estimate (Hz)."""

    def __init__(self, smoothing: float = 0.2) -> None:
        self.smoothing = smoothing
        self.hz = 0.0
        self._last: float | None = None

    def update(self, n_packets: int, now: float | None = None) -> float:
        t = time.monotonic() if now is None else now
        if self._last is not None and n_packets > 0 and t > self._last:
            inst = n_packets / (t - self._last)
            self.hz = (
                inst if self.hz == 0.0 else (1 - self.smoothing) * self.hz + self.smoothing * inst
            )
        if n_packets > 0 or self._last is None:
            self._last = t
        return self.hz
