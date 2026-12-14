"""Live capture: receiver + phones -> solver pipeline -> MPOS / VMC / BVH (SPEC 9.9, 9.11).

    python tools/run_live.py --serial COM5                       # calibrate with the n/b/c/p marks
    python tools/run_live.py --serial COM5 --calib calib.json    # use a saved calibration
    python tools/run_live.py --serial socket://127.0.0.1:39570 --record out.mclg --bvh
    python tools/sim_stream.py --motion dance & python tools/run_live.py --serial socket://127.0.0.1:39570

Records from the receiver link and the phone socket are stamped by their reader threads, queued, and
fed to :class:`mocap.pipeline.Pipeline` from this (the main) thread, which then ticks it on a 100 Hz
host-clock grid and hands every :class:`~mocap.types.PoseFrame` to the
:class:`~mocap.outputs.hub.OutputHub`.  ``--record`` writes the very same records to a ``.mclg``
(readable by ``tools/replay.py``); a calibration mark becomes a ``calib_pose`` event both in the
pipeline and in the log, so the recording replays to the same calibration.

Calibration: ``--calib FILE`` (online calibration is then off), or ``calibration_file`` of
``solver.yaml``, or live: press a mark key (default ``n`` ``b`` ``c`` ``p``, the keys of
``tools/record.py``; ``--mark`` / ``--auto-mark`` work the same), hold still, and the pose is solved
at the next tick (every further mark refines it).  ``--calib-out FILE`` saves the result.  Until a
calibration exists, frames are produced with the identity calibration (``calibrated 0``).
"""

from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from mocap.calibration import Calibration, make_calib_event
from mocap.config import Config
from mocap.ingest import QueueSink
from mocap.io_phone import PhoneIO
from mocap.io_serial import SerialReader
from mocap.logfmt import MclgWriter, encode_event, host_time_us
from mocap.outputs.hub import OutputHub
from mocap.pipeline import Pipeline
from mocap.protocol import SRC_EVENT
from mocap.recorder import (
    DEFAULT_COUNTDOWN_S,
    KEY_POLL_S,
    QUIT_KEY,
    KeyReader,
    MarkSpec,
    MarkState,
    default_marks,
    format_mark_state,
    parse_mark,
)
from mocap.types import PoseFrame

US_PER_S = 1_000_000
QUEUE_MAX = 200_000  #: records buffered between the readers and the solver thread
MAX_LAG_TICKS = 50  #: a stall up to this long (0.5 s) is caught up with rapid ticks, else skipped
SPIN_S = 0.002  #: the last bit before a tick is waited for with sleep(0) (coarse OS timers)
PUMP_BUDGET_S = 0.004  #: feed time per tick; the rest of a burst waits for the next tick
MAX_BACKLOG = (
    4000  #: records queued beyond this are fed regardless of the budget (never fall behind)
)
EVENT_SETTLE_S = 0.25  #: delay between the end of a mark's hold and its event (late packets arrive)
FLUSH_INTERVAL_S = 0.5
STATUS_INTERVAL_S = 1.0
MAX_ERRORS_PRINTED = 5
JOIN_TIMEOUT_S = 2.0

Clock = Callable[[], int]
Sleep = Callable[[float], None]


class LiveSession:
    """Readers + pipeline + outputs (+ optional ``.mclg`` log); see the module docstring.

    ``bind_port`` / ``ping_port`` override the phone UDP ports (tests); ``serial_target`` overrides
    the configured port.  Use as a context manager, then call :meth:`run`.
    """

    def __init__(
        self,
        cfg: Config,
        calib: Calibration | None = None,
        *,
        serial_target: str | None = None,
        use_serial: bool = True,
        use_phones: bool = True,
        known_addrs: Mapping[int, str] | None = None,
        bind_port: int | None = None,
        ping_port: int | None = None,
        send_pings: bool = True,
        record_path: str | Path | None = None,
        record_bvh: bool | None = None,
        bvh_dir: Path | None = None,
        calib_out: str | Path | None = None,
        clock: Clock = host_time_us,
        sleep: Sleep = time.sleep,
    ) -> None:
        self.cfg = cfg
        self._clock = clock
        self._sleep = sleep
        self.period_us = cfg.solver.tick_period_us
        self.pipe = Pipeline(cfg, calib)
        self.hub = OutputHub(cfg, self.pipe.skeleton, record_bvh=record_bvh, base_dir=bvh_dir)
        self._sink = QueueSink(QUEUE_MAX)
        self._backlog: deque[tuple[int, int, bytes]] = deque()
        self._ev_q: queue.SimpleQueue[tuple[int, int, bytes]] = queue.SimpleQueue()
        self._use_serial = use_serial
        self._use_phones = use_phones
        self._serial_target = serial_target
        self._known = known_addrs
        self._bind_port = bind_port
        self._ping_port = ping_port
        self._send_pings = send_pings
        self._record_path = Path(record_path) if record_path is not None else None
        self._calib_out = Path(calib_out) if calib_out is not None else None
        self._saved_calibrations = 0
        self._writer: MclgWriter | None = None
        self._last_flush = time.monotonic()
        self.reader: SerialReader | None = None
        self.phones: PhoneIO | None = None
        self._stop = threading.Event()
        self._started = False
        self._mark_thread: threading.Thread | None = None
        self._mark_lock = threading.Lock()
        self.n_marks = 0
        self.mark_state = MarkState("idle")
        self.n_ticks = 0
        self.n_frames = 0
        self.n_skipped_ticks = 0
        self.n_records = 0
        self.n_errors = 0
        self.last_frame: PoseFrame | None = None
        self.tick_ms_max = 0.0
        self.tick_ms_sum = 0.0
        self._t_run0 = clock() / US_PER_S

    # --- lifecycle ---------------------------------------------------------------------------
    def __enter__(self) -> LiveSession:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    @property
    def phone_port(self) -> int | None:
        """UDP port the phone socket is bound to (None without phones)."""
        return self.phones.port if self.phones is not None else None

    def start(self) -> None:
        """Open the log, start the readers (receiver first)."""
        if self._started:
            raise RuntimeError("session already started")
        self._started = True
        if self._record_path is not None:
            self._writer = MclgWriter(self._record_path, t_start_host_us=self._clock())
        if self._use_serial:
            self.reader = SerialReader(
                self.cfg.nodes.serial,
                self._sink,
                clock=self._clock,
                on_event=self._on_serial_event,
                target=self._serial_target,
            )
            self.reader.start()
        if self._use_phones:
            self.phones = PhoneIO(
                self.cfg.network,
                self._sink,
                clock=self._clock,
                known_addrs=self._known,
                bind_port=self._bind_port,
                ping_port=self._ping_port,
                send_pings=self._send_pings,
            )
            self.phones.start()

    def stop(self) -> list[Path]:
        """Stop readers, flush the log, write the BVH; returns the BVH paths (idempotent)."""
        self._stop.set()
        if not self._started:
            return list(self.hub.bvh_paths)
        t = self._mark_thread
        if t is not None:
            t.join(JOIN_TIMEOUT_S)
        if self.phones is not None:
            self.phones.stop()
            self.phones = None
        if self.reader is not None:
            self.reader.stop()
            self.reader = None
        if self._writer is not None:
            self._pump()  # everything that is still queued
            self._writer.close()
            self._writer = None
        self._save_calibration()
        self._started = False
        return self.hub.close()

    def request_stop(self) -> None:
        """Make :meth:`run` return (thread-safe)."""
        self._stop.set()

    def _on_serial_event(self, kind: str, data: Mapping[str, Any]) -> None:
        self._ev_q.put((SRC_EVENT, self._clock(), encode_event({**data, "event": kind})))

    # --- calibration marks -------------------------------------------------------------------
    def capture(
        self,
        spec: MarkSpec,
        countdown_s: float = DEFAULT_COUNTDOWN_S,
        on_state: Callable[[MarkState], None] | None = None,
    ) -> dict[str, Any] | None:
        """Countdown, hold, then queue the ``calib_pose`` event (None if stopped early).

        Blocking; :meth:`start_capture` runs it in a thread.  The event is released
        ``EVENT_SETTLE_S`` after the hold so the packets of its last milliseconds are in the
        buffers when the pipeline cuts the window.
        """

        def state(s: MarkState) -> None:
            self.mark_state = s
            if on_state is not None:
                on_state(s)

        idle = MarkState("idle")
        remaining = countdown_s
        state(MarkState("countdown", spec.pose, remaining))
        while remaining > 0:
            if self._stop.is_set():
                state(idle)
                return None
            step = min(1.0, remaining)
            self._sleep(step)
            remaining -= step
            state(MarkState("countdown", spec.pose, max(remaining, 0.0)))
        t0 = self._clock()
        held = 0.0
        state(MarkState("hold", spec.pose, spec.hold_s))
        while held < spec.hold_s:
            if self._stop.is_set():
                state(idle)
                return None
            step = min(0.05, spec.hold_s - held)
            self._sleep(step)
            held += step
            state(MarkState("hold", spec.pose, max(spec.hold_s - held, 0.0)))
        t1 = self._clock()
        event = make_calib_event(spec.pose, t0, t1, self.n_marks)
        self._sleep(EVENT_SETTLE_S)
        self._ev_q.put((SRC_EVENT, t1, encode_event(event)))
        self.n_marks += 1
        state(idle)
        return event

    def start_capture(
        self,
        spec: MarkSpec,
        countdown_s: float = DEFAULT_COUNTDOWN_S,
        on_state: Callable[[MarkState], None] | None = None,
    ) -> bool:
        """Run :meth:`capture` in a thread; False if a mark is already running."""
        with self._mark_lock:
            if self._mark_thread is not None and self._mark_thread.is_alive():
                return False
            self._mark_thread = threading.Thread(
                target=lambda: self.capture(spec, countdown_s, on_state),
                name="live-mark",
                daemon=True,
            )
            self._mark_thread.start()
            return True

    # --- main loop ---------------------------------------------------------------------------
    def _pump(self, budget_s: float | None = None) -> int:
        """Log and feed queued records to the pipeline, for about ``budget_s`` seconds (all of them
        if ``None`` or if the backlog is large).  Events queue behind the samples before them."""
        self._backlog.extend(self._sink.drain())
        while True:
            try:
                self._backlog.append(self._ev_q.get_nowait())
            except queue.Empty:
                break
        n = 0
        t_end = None if budget_s is None else time.perf_counter() + budget_s
        while self._backlog:
            if (
                t_end is not None
                and len(self._backlog) < MAX_BACKLOG
                and time.perf_counter() >= t_end
            ):
                break
            source, t_host, payload = self._backlog.popleft()
            if self._writer is not None:
                self._writer.write(source, t_host, payload)
            try:
                self.pipe.feed(source, t_host, payload)
            except Exception as exc:  # a malformed packet must not end a capture
                self._error("feed", exc)
            n += 1
        self.n_records += n
        if self._writer is not None and time.monotonic() - self._last_flush >= FLUSH_INTERVAL_S:
            self._last_flush = time.monotonic()
            self._writer.flush()
        return n

    def _error(self, where: str, exc: Exception) -> None:
        self.n_errors += 1
        if self.n_errors <= MAX_ERRORS_PRINTED:
            print(f"\n{where} error: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)

    def _save_calibration(self) -> None:
        cal = self.pipe.calibration
        if (
            self._calib_out is None
            or cal is None
            or self.pipe.n_calibrations == self._saved_calibrations
        ):
            return
        self._saved_calibrations = self.pipe.n_calibrations
        cal.save(self._calib_out)

    def _wait_until(self, t_us: int) -> None:
        while True:
            left = (t_us - self._clock()) / US_PER_S
            if left <= 0:
                return
            if left > SPIN_S + 0.001:
                self._sleep(left - SPIN_S)
            else:
                self._sleep(0)

    def run(
        self,
        duration_s: float | None = None,
        *,
        on_status: Callable[[str], None] | None = None,
        poll: Callable[[], None] | None = None,
        on_frame: Callable[[PoseFrame], None] | None = None,
    ) -> None:
        """Tick the pipeline on the host-clock grid until ``duration_s`` elapsed or :meth:`stop`.

        ``poll`` runs every tick (keyboard), ``on_status`` once per second with the status line.
        """
        period = self.period_us
        t_begin = self._clock()
        self._t_run0 = t_begin / US_PER_S
        next_tick = (t_begin // period + 1) * period
        next_status = t_begin + round(STATUS_INTERVAL_S * US_PER_S)
        while not self._stop.is_set():
            if duration_s is not None and self._clock() - t_begin >= duration_s * US_PER_S:
                break
            self._wait_until(next_tick)
            now = self._clock()
            if now - next_tick > MAX_LAG_TICKS * period:
                skipped = (now - next_tick) // period
                self.n_skipped_ticks += skipped
                next_tick += skipped * period
            self._pump(PUMP_BUDGET_S)
            t0 = time.perf_counter()
            try:
                frame = self.pipe.tick(next_tick)
            except Exception as exc:
                self._error("tick", exc)
                frame = None
            dt_ms = (time.perf_counter() - t0) * 1e3
            self.tick_ms_max = max(self.tick_ms_max, dt_ms)
            self.tick_ms_sum += dt_ms
            self.n_ticks += 1
            next_tick += period
            if frame is not None:
                self.n_frames += 1
                self.last_frame = frame
                self.hub.send(frame)
                if on_frame is not None:
                    on_frame(frame)
            if poll is not None:
                poll()
            if now >= next_status:
                next_status = now + round(STATUS_INTERVAL_S * US_PER_S)
                self._save_calibration()
                if on_status is not None:
                    on_status(self.status_line(now / US_PER_S))

    # --- status ------------------------------------------------------------------------------
    def status_line(self, t_s: float) -> str:
        """One compact line (called from the solver thread, which owns the pipeline)."""
        p = self.pipe
        link = "rx" if (self.reader is not None and self.reader.connected.is_set()) else "rx--"
        parts = [f"{t_s - self._t_run0:6.1f}s", link, f"{self.n_frames} frames"]
        bufs = sorted(p.ingest.imu_buffers.items())
        if bufs:
            stats = [b.stats() for _i, b in bufs]
            worst = max(s.loss_fraction for s in stats)
            rate = sum(s.rate_hz for s in stats) / len(stats)
            parts.append(f"{len(bufs)} nodes {rate:.0f}Hz loss<={100 * worst:.1f}%")
        else:
            parts.append("0 nodes")
        pb = sorted(p.ingest.phone_buffers.items())
        if pb:
            parts.append("phones " + ",".join(f"{d}:{b.stats().rate_hz:.0f}Hz" for d, b in pb))
        if p.ingest.counters.n_face:
            parts.append(f"face {p.ingest.counters.n_face}")
        f = self.last_frame
        if f is None:
            parts.append("no pose yet")
        else:
            parts.append(
                f"calib {int(f.stats.get('calibrated', 0))} "
                f"valid {int(f.valid.sum())}/{len(f.valid)}"
            )
            x, y, z = (float(v) for v in f.root_pos)
            parts.append(f"root {x:+.2f} {y:+.2f} {z:+.2f}")
            parts.append(f"foot L{float(f.contacts[0]):.1f} R{float(f.contacts[1]):.1f}")
        if self.hub.mpos is not None:
            parts.append(f"mpos {self.hub.mpos.sent}")
        if self._writer is not None:
            parts.append(f"log {self._writer.n_records}")
        if self.n_marks:
            parts.append(f"{self.n_marks} marks")
        if self.n_ticks:
            parts.append(f"tick {self.tick_ms_sum / self.n_ticks:.1f}/{self.tick_ms_max:.0f}ms")
        if self.n_skipped_ticks:
            parts.append(f"skipped {self.n_skipped_ticks} ticks")
        if self.n_errors:
            parts.append(f"{self.n_errors} errors")
        return " | ".join(parts)


# ================================================================================== command line
def parse_phone_addrs(items: Sequence[str]) -> dict[int, str]:
    """``DEV=IP`` items -> ``{device: ip}`` (same syntax as ``tools/record.py``)."""
    out: dict[int, str] = {}
    for item in items:
        dev, sep, ip = item.partition("=")
        if not sep or not ip:
            raise ValueError(f"--phone-addr must be DEV=IP, got {item!r}")
        out[int(dev)] = ip
    return out


def parse_auto_marks(items: Sequence[str]) -> list[tuple[float, str]]:
    """``KEY@SECONDS`` items -> sorted ``[(seconds, key)]``."""
    out: list[tuple[float, str]] = []
    for item in items:
        key, sep, at = item.partition("@")
        if not sep:
            raise ValueError(f"--auto-mark must be KEY@SECONDS, got {item!r}")
        out.append((float(at), key.strip().lower()))
    return sorted(out)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--config-dir", type=Path, default=None, help="config directory (default: repo)"
    )
    ap.add_argument("--serial", default=None, help="receiver port (COM5, /dev/ttyUSB0) or URL")
    ap.add_argument("--no-serial", action="store_true", help="do not read the receiver")
    ap.add_argument("--no-phones", action="store_true", help="do not listen for phones")
    ap.add_argument("--no-pings", action="store_true", help="listen to phones but never ping them")
    ap.add_argument(
        "--phone-addr", action="append", default=[], metavar="DEV=IP", help="ping this phone"
    )
    ap.add_argument(
        "--calib", type=Path, default=None, help="calibration JSON (no online calibration)"
    )
    ap.add_argument(
        "--calib-out", type=Path, default=None, help="save the calibration here when solved"
    )
    ap.add_argument(
        "--record", type=Path, default=None, metavar="OUT.mclg", help="also record a log"
    )
    ap.add_argument(
        "--mpos", default=None, metavar="HOST:PORT", help="MPOS destination (default: config)"
    )
    ap.add_argument("--no-mpos", action="store_true", help="disable the MPOS output")
    ap.add_argument(
        "--vmc", default=None, metavar="HOST:PORT", help="enable VMC to this destination"
    )
    ap.add_argument("--bvh", action="store_true", help="record a BVH file (written on exit)")
    ap.add_argument("--bvh-dir", type=Path, default=None, help="BVH directory (default: config)")
    ap.add_argument("--duration", type=float, default=None, help="stop after this many seconds")
    ap.add_argument("--mark", action="append", default=[], metavar="KEY=NAME[:HOLD_S]")
    ap.add_argument(
        "--countdown", type=float, default=DEFAULT_COUNTDOWN_S, help="mark countdown, s"
    )
    ap.add_argument("--auto-mark", action="append", default=[], metavar="KEY@SECONDS")
    ap.add_argument("--quiet", action="store_true", help="no status line")
    return ap


def _host_port(text: str) -> tuple[str, int]:
    host, sep, port = text.rpartition(":")
    if not sep or not host:
        raise ValueError(f"expected HOST:PORT, got {text!r}")
    return host, int(port)


def build_config(args: argparse.Namespace) -> Config:
    """Config with the command-line overrides applied."""
    cfg = Config.load(args.config_dir)
    net: dict[str, Any] = {}
    if args.no_mpos:
        net["mpos"] = {"enabled": False}
    elif args.mpos:
        host, port = _host_port(args.mpos)
        net["mpos"] = {"enabled": True, "host": host, "port": port}
    if args.vmc:
        host, port = _host_port(args.vmc)
        net["outputs"] = {"vmc": {"enabled": True, "host": host, "port": port}}
    over: dict[str, Any] = {}
    if net:
        over["network"] = net
    if args.calib is not None:
        over["solver"] = {"pipeline": {"online_calibration": False}}
    return cfg.with_overrides(over) if over else cfg


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = build_config(args)
        known = parse_phone_addrs(args.phone_addr)
        marks = {
            m.key: m
            for m in (
                [parse_mark(t, cfg.solver.calibration.still_duration_s) for t in args.mark]
                if args.mark
                else default_marks(cfg)
            )
        }
        auto = parse_auto_marks(args.auto_mark)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    unknown = [k for _t, k in auto if k not in marks]
    if unknown:
        print(f"--auto-mark: unknown mark key(s) {unknown}; have {sorted(marks)}", file=sys.stderr)
        return 2
    calib = Calibration.load(args.calib) if args.calib is not None else None

    sess = LiveSession(
        cfg,
        calib,
        serial_target=args.serial,
        use_serial=not args.no_serial,
        use_phones=not args.no_phones,
        known_addrs=known,
        send_pings=not args.no_pings,
        record_path=args.record,
        record_bvh=True if args.bvh else None,
        bvh_dir=args.bvh_dir,
        calib_out=args.calib_out,
    )
    interactive = sys.stdin.isatty()
    keys_help = " ".join(f"[{k}]={m.pose}" for k, m in marks.items())
    mpos = cfg.network.mpos
    print(
        f"live: MPOS {'-> ' + mpos.host + ':' + str(mpos.port) if mpos.enabled else 'off'}"
        f"{', log ' + str(args.record) if args.record else ''}"
        f"  (calibration: {'file' if calib is not None else 'marks ' + keys_help}"
        f"  [{QUIT_KEY}]=stop)",
        flush=True,
    )
    last_msg = ""

    def show(state: MarkState) -> None:
        nonlocal last_msg
        text = format_mark_state(state)
        if text and text != last_msg:
            print(f"\n{text}", flush=True)
        last_msg = text

    t_begin = time.monotonic()
    pending = list(auto)
    keys = KeyReader()
    last_key_poll = 0.0

    def poll() -> None:
        nonlocal last_key_poll
        now = time.monotonic()
        if now - last_key_poll < KEY_POLL_S:
            return
        last_key_poll = now
        key = keys.poll() if interactive else None
        if key == QUIT_KEY:
            sess.request_stop()
            return
        spec = marks.get(key) if key else None
        if spec is None and pending and now - t_begin >= pending[0][0]:
            spec = marks[pending.pop(0)[1]]
        if spec is not None:
            sess.start_capture(spec, args.countdown, show)

    def status(line: str) -> None:
        if not args.quiet:
            print("\r" + line.ljust(110), end="", flush=True)

    try:
        with sess, keys:
            sess.run(args.duration, on_status=status, poll=poll)
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        sess.stop()
    n_bvh = len(sess.hub.bvh_paths)
    print(
        f"\ndone: {sess.n_frames} frames, {sess.n_records} records"
        + (f", log {args.record}" if args.record else "")
        + (f", {n_bvh} BVH: {', '.join(str(p) for p in sess.hub.bvh_paths)}" if n_bvh else "")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
