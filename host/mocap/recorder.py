"""Recording session: live readers -> ``.mclg`` log (+ live statistics) and calibration marks.

:class:`Recorder` owns the receiver reader (:class:`~mocap.io_serial.SerialReader`), the phone
socket (:class:`~mocap.io_phone.PhoneIO`) and one :class:`~mocap.logfmt.MclgWriter`.  Every record
the readers produce goes through a single locked sink that

1. appends it to the log (the log is the product: it is replayed bit-identically later), and
2. queues it for a consumer thread that runs a live :class:`~mocap.ingest.Ingest` over the same
   records, only to show rates / loss / clock quality while recording.  A slow consumer never
   blocks the readers (bounded queue; overflow is counted, the log stays complete).

Marks
    A *mark* is "stand still for ``hold_s`` seconds, I will note when": :meth:`Recorder.capture`
    runs a countdown, takes ``t0 = host_time_us()``, holds, takes ``t1``, and writes
    ``{"event": "calib_pose", "pose": NAME, "t0_us": t0, "t1_us": t1, ...}`` (built by
    :func:`mocap.calibration.make_calib_event`) into the log as a source-3 event.  Times are host
    microseconds, the same clock as every sample stamp, so the calibration code can cut its window
    straight out of the buffers.

Everything that touches the clock or sleeps takes an injectable ``clock`` / ``sleep`` so tests can
run it deterministically.
"""

from __future__ import annotations

import math
import sys
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any

from .calibration import CALIB_POSES, make_calib_event
from .config import US_PER_S, Config
from .ingest import Ingest, QueueSink, RecordSink
from .io_phone import PhoneIO
from .io_serial import SerialReader
from .logfmt import MclgWriter, encode_event, host_time_us
from .protocol import SRC_EVENT

Clock = Callable[[], int]
Sleep = Callable[[float], None]

DEFAULT_COUNTDOWN_S = 3.0  #: seconds of countdown before a mark's hold starts
COUNTDOWN_TICK_S = 1.0  #: countdown display / sleep granularity
HOLD_POLL_S = 0.05  #: stop-flag polling granularity while holding
FLUSH_INTERVAL_S = 0.5  #: log flush period (bounds data loss on a crash)
CONSUMER_TIMEOUT_S = 0.1  #: consumer thread wake-up when idle
LIVE_QUEUE_MAX = 200_000  #: live-stats queue bound (about 15 minutes of 15 nodes at 100 Hz / 10)
JOIN_TIMEOUT_S = 2.0
QUIT_KEY = "q"
KEY_POLL_S = 0.05


# ============================================================================== marks
@dataclass(frozen=True)
class MarkSpec:
    """One keyboard mark: press ``key`` -> countdown -> hold ``hold_s`` -> ``calib_pose`` event."""

    key: str
    pose: str
    hold_s: float

    def __post_init__(self) -> None:
        if len(self.key) != 1 or self.key.lower() == QUIT_KEY:
            raise ValueError(
                f"mark key must be one character other than {QUIT_KEY!r}: {self.key!r}"
            )
        if not self.pose:
            raise ValueError("mark pose name is empty")
        if not self.hold_s > 0:
            raise ValueError(f"mark hold must be > 0 s: {self.hold_s}")


def parse_mark(text: str, default_hold_s: float) -> MarkSpec:
    """Parse ``KEY=NAME`` or ``KEY=NAME:HOLD_S`` (e.g. ``n=N`` or ``x=squat:5``)."""
    key, sep, rest = text.partition("=")
    if not sep:
        raise ValueError(f"mark must look like KEY=NAME[:HOLD_S], got {text!r}")
    name, sep, hold = rest.partition(":")
    hold_s = float(hold) if sep else default_hold_s
    return MarkSpec(key.strip().lower(), name.strip(), hold_s)


def default_marks(cfg: Config) -> tuple[MarkSpec, ...]:
    """One mark per calibration pose (key = lower-case pose letter), hold from the config."""
    hold = cfg.solver.calibration.still_duration_s
    return tuple(MarkSpec(p.lower(), p, hold) for p in CALIB_POSES)


@dataclass(frozen=True)
class MarkState:
    """What the mark machinery is doing right now (for the UI)."""

    phase: str  #: "idle" | "countdown" | "hold"
    pose: str = ""
    remaining_s: float = 0.0


IDLE = MarkState("idle")


# ============================================================================== statistics
@dataclass(frozen=True)
class SourceLine:
    """Live numbers of one node / phone."""

    name: str
    rate_hz: float
    loss_fraction: float
    latency_ms: float
    restarts: int


@dataclass(frozen=True)
class RecorderStats:
    """Snapshot for the status line."""

    elapsed_s: float
    n_records: int
    n_live_dropped: int
    serial_connected: bool
    rx_ready: bool
    rx_drift_ppm: float
    rx_jitter_us: float
    nodes: tuple[SourceLine, ...]
    phones: tuple[SourceLine, ...]
    phone_clock_ready: tuple[bool, ...] = field(default=())
    n_marks: int = 0


# ============================================================================== recorder
class Recorder:
    """Live recording session; see the module docstring.

    ``serial_target`` overrides the configured port / URL (``None`` = use the config);
    ``use_serial`` / ``use_phones`` switch a source off.  ``bind_port`` / ``ping_port`` override
    the UDP ports (tests).  Use as a context manager, or call :meth:`start` / :meth:`stop`.
    """

    def __init__(
        self,
        cfg: Config,
        out_path: str | Path,
        *,
        use_serial: bool = True,
        use_phones: bool = True,
        serial_target: str | None = None,
        known_addrs: Mapping[int, str] | None = None,
        bind_port: int | None = None,
        ping_port: int | None = None,
        send_pings: bool = True,
        live: bool = True,
        clock: Clock = host_time_us,
        sleep: Sleep = time.sleep,
    ) -> None:
        self.cfg = cfg
        self.out_path = Path(out_path)
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._writer: MclgWriter | None = None
        self._last_flush_s = time.monotonic()
        self._stop = threading.Event()
        self._started = False
        self._t_start_us = 0
        self.n_marks = 0
        self._mark_state = IDLE
        self._mark_thread: threading.Thread | None = None
        self._mark_lock = threading.Lock()
        self.marks: list[dict[str, Any]] = []

        self._live: QueueSink | None = QueueSink(LIVE_QUEUE_MAX) if live else None
        self._ing = Ingest(cfg) if live else None
        self._ing_lock = threading.Lock()
        self._consumer: threading.Thread | None = None

        self.reader: SerialReader | None = None
        self.phones: PhoneIO | None = None
        self._use_serial = use_serial
        self._use_phones = use_phones
        self._serial_target = serial_target
        self._known_addrs = known_addrs
        self._bind_port = bind_port
        self._ping_port = ping_port
        self._send_pings = send_pings

    # --- lifecycle ---------------------------------------------------------------------------
    def __enter__(self) -> Recorder:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()

    def start(self) -> None:
        """Open the log and start the readers and the live consumer."""
        if self._started:
            raise RuntimeError("recorder already started")
        self._started = True
        self._t_start_us = self._clock()
        self._writer = MclgWriter(self.out_path, t_start_host_us=self._t_start_us)
        try:
            if self._live is not None:
                self._consumer = threading.Thread(
                    target=self._consume, name="rec-live", daemon=True
                )
                self._consumer.start()
            if self._use_serial:
                self.reader = SerialReader(
                    self.cfg.nodes.serial,
                    self.sink,
                    clock=self._clock,
                    on_event=self._on_serial_event,
                    target=self._serial_target,
                )
                self.reader.start()
            if self._use_phones:
                self.phones = PhoneIO(
                    self.cfg.network,
                    self.sink,
                    clock=self._clock,
                    known_addrs=self._known_addrs,
                    bind_port=self._bind_port,
                    ping_port=self._ping_port,
                    send_pings=self._send_pings,
                )
                self.phones.start()
        except BaseException:  # e.g. UDP port in use: do not leak the reader thread and the log
            self.stop()
            raise

    def stop(self) -> None:
        """Stop everything, flush and close the log (idempotent)."""
        if not self._started or self._stop.is_set():
            return
        self._stop.set()
        if self._mark_thread is not None:
            self._mark_thread.join(JOIN_TIMEOUT_S)
        if self.phones is not None:
            self.phones.stop()
        if self.reader is not None:
            self.reader.stop()
        if self._consumer is not None:
            self._consumer.join(JOIN_TIMEOUT_S)
        with self._lock:
            if self._writer is not None:
                self._writer.close()

    @property
    def stopping(self) -> bool:
        """True once :meth:`stop` was called."""
        return self._stop.is_set()

    @property
    def running(self) -> bool:
        """True between :meth:`start` and :meth:`stop`."""
        return self._started and not self._stop.is_set()

    # --- the sink ----------------------------------------------------------------------------
    @property
    def sink(self) -> RecordSink:
        """The record sink handed to the readers (thread-safe)."""
        return self._on_record

    @property
    def n_records(self) -> int:
        """Records written so far."""
        with self._lock:
            return 0 if self._writer is None else self._writer.n_records

    def _on_record(self, source: int, t_host_us: int, payload: bytes) -> None:
        with self._lock:
            if self._writer is None or self._stop.is_set():
                return
            self._writer.write(source, t_host_us, payload)
        if self._live is not None:
            self._live(source, t_host_us, payload)

    def write_event(self, event: Mapping[str, Any], t_host_us: int | None = None) -> int:
        """Log a source-3 JSON event (needs an ``"event"`` key); returns its host time."""
        t = self._clock() if t_host_us is None else int(t_host_us)
        self._on_record(SRC_EVENT, t, encode_event(event))
        return t

    def _on_serial_event(self, kind: str, data: Mapping[str, Any]) -> None:
        self.write_event({**data, "event": kind})

    def _flush_if_due(self) -> None:
        now = time.monotonic()
        if now - self._last_flush_s < FLUSH_INTERVAL_S:
            return
        self._last_flush_s = now
        with self._lock:
            if self._writer is not None and not self._stop.is_set():
                self._writer.flush()

    def _consume(self) -> None:
        assert self._live is not None
        assert self._ing is not None
        while True:
            rec = self._live.get(timeout=CONSUMER_TIMEOUT_S)
            if rec is not None:
                with self._ing_lock:
                    self._ing.feed(*rec)
            elif self._stop.is_set():
                return
            self._flush_if_due()

    # --- marks -------------------------------------------------------------------------------
    @property
    def mark_state(self) -> MarkState:
        """Current mark phase."""
        return self._mark_state

    def capture(
        self,
        spec: MarkSpec,
        countdown_s: float = DEFAULT_COUNTDOWN_S,
        on_state: Callable[[MarkState], None] | None = None,
    ) -> dict[str, Any] | None:
        """Countdown, hold, write the ``calib_pose`` event; returns it (None if stopped early).

        ``t0_us`` is the host time at the start of the hold, ``t1_us`` at its end; the event is
        logged at ``t1_us``.  Blocking; :meth:`start_capture` runs it in a thread.
        """
        self._set_state(MarkState("countdown", spec.pose, countdown_s), on_state)
        remaining = countdown_s
        while remaining > 0:
            if self._stop.is_set():
                return self._abort(on_state)
            step = min(COUNTDOWN_TICK_S, remaining)
            self._sleep(step)
            remaining -= step
            self._set_state(MarkState("countdown", spec.pose, max(remaining, 0.0)), on_state)
        t0 = self._clock()
        held = 0.0
        self._set_state(MarkState("hold", spec.pose, spec.hold_s), on_state)
        while held < spec.hold_s:
            if self._stop.is_set():
                return self._abort(on_state)
            step = min(HOLD_POLL_S, spec.hold_s - held)
            self._sleep(step)
            held += step
            self._set_state(MarkState("hold", spec.pose, max(spec.hold_s - held, 0.0)), on_state)
        t1 = self._clock()
        event = make_calib_event(spec.pose, t0, t1, self.n_marks)
        self.write_event(event, t1)
        self.n_marks += 1
        self.marks.append(event)
        self._set_state(IDLE, on_state)
        return event

    def start_capture(
        self,
        spec: MarkSpec,
        countdown_s: float = DEFAULT_COUNTDOWN_S,
        on_state: Callable[[MarkState], None] | None = None,
    ) -> bool:
        """Run :meth:`capture` in a background thread; False if one is already running."""
        with self._mark_lock:
            if self._mark_thread is not None and self._mark_thread.is_alive():
                return False
            self._mark_thread = threading.Thread(
                target=lambda: self.capture(spec, countdown_s, on_state),
                name="rec-mark",
                daemon=True,
            )
            self._mark_thread.start()
            return True

    def _set_state(self, state: MarkState, cb: Callable[[MarkState], None] | None) -> None:
        self._mark_state = state
        if cb is not None:
            cb(state)

    def _abort(self, cb: Callable[[MarkState], None] | None) -> None:
        self._set_state(IDLE, cb)

    # --- statistics --------------------------------------------------------------------------
    @property
    def ingest(self) -> Ingest | None:
        """The live Ingest (None if ``live=False``); read it only under :meth:`snapshot`."""
        return self._ing

    def snapshot(self) -> RecorderStats:
        """Thread-safe statistics for the status line."""
        elapsed = max(0.0, (self._clock() - self._t_start_us) / US_PER_S)
        connected = self.reader is not None and self.reader.connected.is_set()
        n_dropped = self._live.n_dropped if self._live is not None else 0
        if self._ing is None:
            return RecorderStats(
                elapsed,
                self.n_records,
                n_dropped,
                connected,
                False,
                0.0,
                0.0,
                (),
                (),
                (),
                self.n_marks,
            )
        with self._ing_lock:
            ing = self._ing
            clk = ing.rx_clock.stats()
            nodes = tuple(_line(f"n{i}", b.stats()) for i, b in sorted(ing.imu_buffers.items()))
            phones = tuple(
                _line(f"phone{d}", b.stats()) for d, b in sorted(ing.phone_buffers.items())
            )
            pready = tuple(c.ready for _d, c in sorted(ing.phone_clocks.items()))
        return RecorderStats(
            elapsed,
            self.n_records,
            n_dropped,
            connected,
            clk.ready,
            clk.drift_ppm,
            clk.jitter_us,
            nodes,
            phones,
            pready,
            self.n_marks,
        )


def _line(name: str, s: Any) -> SourceLine:
    return SourceLine(name, s.rate_hz, s.loss_fraction, s.latency_ms_mean, s.restarts)


def format_stats(st: RecorderStats) -> str:
    """One compact status line, e.g. for ``\\r`` refreshing in a terminal."""
    link = "rx" if st.serial_connected else "rx--"
    clock = (
        f"clk {st.rx_drift_ppm:+.1f}ppm/{st.rx_jitter_us:.0f}us" if st.rx_ready else "clk sync.."
    )
    parts = [f"{st.elapsed_s:6.1f}s", f"{st.n_records} rec", link, clock]
    if st.nodes:
        worst = max(n.loss_fraction for n in st.nodes)
        rate = sum(n.rate_hz for n in st.nodes) / len(st.nodes)
        parts.append(f"{len(st.nodes)} nodes {rate:.0f}Hz loss<={100 * worst:.1f}%")
    else:
        parts.append("0 nodes")
    if st.phones:
        parts.append("phones " + ",".join(f"{p.name[5:]}:{p.rate_hz:.0f}Hz" for p in st.phones))
    if st.n_live_dropped:
        parts.append(f"live-dropped {st.n_live_dropped}")
    if st.n_marks:
        parts.append(f"{st.n_marks} marks")
    return " | ".join(parts)


def format_mark_state(state: MarkState) -> str:
    """Human text for a mark phase."""
    if state.phase == "countdown":
        return f"get ready for pose {state.pose}: {math.ceil(state.remaining_s)}"
    if state.phase == "hold":
        return f"HOLD STILL ({state.pose}) {state.remaining_s:.1f}s"
    return ""


# ============================================================================== keyboard
class KeyReader:
    """Non-blocking single-key reader (msvcrt on Windows, cbreak + select elsewhere)."""

    def __init__(self) -> None:
        self._old: Any = None
        self._fd: int | None = None

    def __enter__(self) -> KeyReader:
        if sys.platform != "win32" and sys.stdin.isatty():
            import termios
            import tty

            self._fd = sys.stdin.fileno()
            self._old = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._fd is not None and self._old is not None:
            import termios

            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old)

    def poll(self) -> str | None:
        """The next pressed key (lower-case) or None."""
        if sys.platform == "win32":
            import msvcrt

            if msvcrt.kbhit():
                ch = msvcrt.getwch()
                if ch in ("\x00", "\xe0"):  # function / arrow key prefix: swallow the code
                    msvcrt.getwch()
                    return None
                return ch.lower()
            return None
        if not sys.stdin.isatty():
            return None
        import select

        ready, _w, _x = select.select([sys.stdin], [], [], 0)
        return sys.stdin.read(1).lower() if ready else None
