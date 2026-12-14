"""Receiver serial link: bytes from the UART (or a ``socket://`` simulator) -> logged frames.

Two layers:

* :class:`FrameDispatcher` is pure and synchronous: ``feed_bytes(data, t_host_us)`` runs the COBS
  splitter and hands every complete, CRC-checked frame to a sink as
  ``sink(SRC_RX_FRAME, t_host_us, frame)``.  All frames completed by one read share its arrival
  stamp; this is fine because node samples carry their own receiver time and TIME frames are
  fitted with a lower envelope (see :mod:`mocap.timesync`).
* :class:`SerialReader` is a daemon thread around ``serial.serial_for_url``: it opens the target of
  ``SerialConfig`` (a COM port, or a ``socket://host:port`` URL for the simulator), reads, stamps
  each read right after it returns with the injected ``clock`` (default
  :func:`mocap.logfmt.host_time_us`), dispatches, and reconnects forever after errors or EOF
  (``reconnect_delay_s``).  A reconnect resets the splitter so a half frame is never glued to the
  next connection.

Read strategy: a blocking ``read(1)`` with ``read_timeout_s`` returns as soon as the first byte
is there; the rest of the burst is read without blocking (``in_waiting``; for ``socket://``, whose
``in_waiting`` is always 0 in pyserial, with a zero timeout).  That keeps the stamp close to the
arrival of the first byte and the loop idle-free.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable
from typing import Any

import serial

from .config import SerialConfig
from .ingest import RecordSink
from .logfmt import host_time_us
from .protocol import SRC_RX_FRAME, CobsFrameSplitter

Clock = Callable[[], int]
EventCallback = Callable[[str, dict[str, Any]], None]

JOIN_TIMEOUT_S: float = 2.0  #: how long ``stop`` waits for the thread


class FrameDispatcher:
    """COBS-deframe a byte stream and forward frames to ``sink`` (pure, no clock, no threads)."""

    def __init__(self, sink: RecordSink, validate_crc: bool = True) -> None:
        self._sink = sink
        self.splitter = CobsFrameSplitter(validate_crc=validate_crc)
        self.n_bytes = 0
        self.n_frames = 0

    def feed_bytes(self, data: bytes, t_host_us: int) -> int:
        """Consume ``data`` that arrived at ``t_host_us``; returns the number of frames emitted."""
        self.n_bytes += len(data)
        frames = self.splitter.feed(data)
        for frame in frames:
            self._sink(SRC_RX_FRAME, t_host_us, frame)
        self.n_frames += len(frames)
        return len(frames)

    def reset(self) -> None:
        """Forget a partial frame (counters are kept)."""
        self.splitter.reset()

    @property
    def frames_bad(self) -> int:
        """COBS / CRC / overflow rejects of the splitter."""
        s = self.splitter
        return s.bad_cobs + s.bad_crc + s.overflow


class SerialReader:
    """Threaded reader of the receiver link; see the module docstring.

    ``on_event(kind, data)`` (optional) is called from the reader thread for ``serial_open``,
    ``serial_error`` and ``serial_closed``; keep it fast.
    """

    def __init__(
        self,
        cfg: SerialConfig,
        sink: RecordSink,
        clock: Clock = host_time_us,
        on_event: EventCallback | None = None,
        target: str | None = None,
    ) -> None:
        self.cfg = cfg
        self.target = target if target is not None else cfg.target
        self._clock = clock
        self._on_event = on_event
        self.dispatcher = FrameDispatcher(sink)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.n_connects = 0
        self.n_errors = 0
        self.connected = threading.Event()
        self.last_error: str | None = None

    # -- lifecycle ------------------------------------------------------------------------------
    def start(self) -> None:
        """Start the reader thread (idempotent)."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="serial-reader", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Ask the thread to stop and wait for it."""
        self._stop.set()
        t = self._thread
        if t is not None:
            t.join(JOIN_TIMEOUT_S)
        self._thread = None

    def wait_connected(self, timeout: float) -> bool:
        """Block until the link is open (True) or ``timeout`` seconds passed (False)."""
        return self.connected.wait(timeout)

    # -- thread ---------------------------------------------------------------------------------
    def _emit(self, kind: str, **data: Any) -> None:
        if self._on_event is not None:
            self._on_event(kind, data)

    def _run(self) -> None:
        while not self._stop.is_set():
            port: serial.SerialBase | None = None
            try:
                port = serial.serial_for_url(
                    self.target, baudrate=self.cfg.baud, timeout=self.cfg.read_timeout_s
                )
                self.n_connects += 1
                self.dispatcher.reset()
                self.last_error = None
                self.connected.set()
                self._emit("serial_open", target=self.target)
                self._read_loop(port)
            except (serial.SerialException, OSError, ValueError) as exc:
                self.n_errors += 1
                self.last_error = f"{type(exc).__name__}: {exc}"
                self._emit("serial_error", error=self.last_error)
            finally:
                self.connected.clear()
                if port is not None:
                    with contextlib.suppress(serial.SerialException, OSError):
                        port.close()
            if self._stop.is_set():
                break
            self._emit("serial_closed", target=self.target)
            self._stop.wait(self.cfg.reconnect_delay_s)

    def _read_loop(self, port: serial.SerialBase) -> None:
        chunk = self.cfg.read_chunk_bytes
        timeout = self.cfg.read_timeout_s
        while not self._stop.is_set():
            data = port.read(1)  # raises SerialException when a socket:// peer disconnects
            if not data:
                continue
            t = self._clock()
            waiting = int(port.in_waiting)
            if waiting > 0:
                data += port.read(min(waiting, chunk))
            elif timeout:
                # socket:// reports in_waiting == 0: drain what is already there without blocking
                port.timeout = 0
                try:
                    data += port.read(chunk)
                finally:
                    port.timeout = timeout
            self.dispatcher.feed_bytes(data, t)
