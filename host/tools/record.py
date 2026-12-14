"""Record a motion-capture session to a ``.mclg`` log.

    python tools/record.py --out sessions/test1.mclg --serial COM5
    python tools/record.py --out sessions/sim.mclg --serial socket://127.0.0.1:7777 --no-phones
    python tools/record.py --out s.mclg --phone-addr 1=192.168.1.40 --duration 120

While recording, press a mark key (default ``n`` ``b`` ``c`` ``p`` = the four calibration poses)
to start a countdown, then hold still for the pose duration; the tool writes a ``calib_pose``
event with host-time ``t0_us`` / ``t1_us`` into the log.  ``q`` or Ctrl-C ends the session.
Extra / different marks: ``--mark KEY=NAME[:HOLD_S]`` (repeatable; replaces the defaults).
For unattended runs: ``--auto-mark KEY@SECONDS`` fires a mark at that session time.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from mocap.config import Config
from mocap.recorder import (
    DEFAULT_COUNTDOWN_S,
    KEY_POLL_S,
    QUIT_KEY,
    KeyReader,
    MarkSpec,
    MarkState,
    Recorder,
    default_marks,
    format_mark_state,
    format_stats,
    parse_mark,
)

DEFAULT_STATS_INTERVAL_S = 1.0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", required=True, type=Path, help="output .mclg path")
    ap.add_argument(
        "--config-dir", type=Path, default=None, help="config directory (default: repo)"
    )
    ap.add_argument("--serial", default=None, help="receiver port (COM5, /dev/ttyUSB0) or URL")
    ap.add_argument("--no-serial", action="store_true", help="do not read the receiver")
    ap.add_argument("--no-phones", action="store_true", help="do not listen for phones")
    ap.add_argument("--no-pings", action="store_true", help="listen to phones but never ping them")
    ap.add_argument(
        "--phone-addr",
        action="append",
        default=[],
        metavar="DEV=IP",
        help="ping this phone (device byte = IP); repeatable. Phones are also learned from HCAP",
    )
    ap.add_argument("--duration", type=float, default=None, help="stop after this many seconds")
    ap.add_argument(
        "--mark",
        action="append",
        default=[],
        metavar="KEY=NAME[:HOLD_S]",
        help="mark key (repeatable; replaces the default n/b/c/p calibration marks)",
    )
    ap.add_argument("--countdown", type=float, default=DEFAULT_COUNTDOWN_S, help="countdown, s")
    ap.add_argument(
        "--auto-mark",
        action="append",
        default=[],
        metavar="KEY@SECONDS",
        help="fire mark KEY at this session time (repeatable, for unattended runs)",
    )
    ap.add_argument("--stats-interval", type=float, default=DEFAULT_STATS_INTERVAL_S)
    ap.add_argument("--quiet", action="store_true", help="no status line")
    return ap


def parse_phone_addrs(items: Sequence[str]) -> dict[int, str]:
    out: dict[int, str] = {}
    for item in items:
        dev, sep, ip = item.partition("=")
        if not sep or not ip:
            raise ValueError(f"--phone-addr must be DEV=IP, got {item!r}")
        out[int(dev)] = ip
    return out


def parse_auto_marks(items: Sequence[str]) -> list[tuple[float, str]]:
    out: list[tuple[float, str]] = []
    for item in items:
        key, sep, at = item.partition("@")
        if not sep:
            raise ValueError(f"--auto-mark must be KEY@SECONDS, got {item!r}")
        out.append((float(at), key.strip().lower()))
    return sorted(out)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = Config.load(args.config_dir)
    marks = {
        m.key: m
        for m in (
            [parse_mark(t, cfg.solver.calibration.still_duration_s) for t in args.mark]
            if args.mark
            else default_marks(cfg)
        )
    }
    auto = parse_auto_marks(args.auto_mark)
    unknown = [k for _t, k in auto if k not in marks]
    if unknown:
        print(f"--auto-mark: unknown mark key(s) {unknown}; have {sorted(marks)}", file=sys.stderr)
        return 2
    known = parse_phone_addrs(args.phone_addr)

    rec = Recorder(
        cfg,
        args.out,
        use_serial=not args.no_serial,
        use_phones=not args.no_phones,
        serial_target=args.serial,
        known_addrs=known,
        send_pings=not args.no_pings,
    )
    interactive = sys.stdin.isatty()
    keys_help = " ".join(f"[{k}]={m.pose}" for k, m in marks.items())
    print(f"recording to {args.out}  (marks: {keys_help}  [{QUIT_KEY}]=stop)", flush=True)

    last_msg = ""

    def show(state: MarkState) -> None:
        nonlocal last_msg
        text = format_mark_state(state)
        if text and text != last_msg:
            print(f"\n{text}", flush=True)
        last_msg = text

    t_begin = time.monotonic()
    next_stats = t_begin
    pending = list(auto)
    try:
        with rec, KeyReader() as keys:
            while True:
                elapsed = time.monotonic() - t_begin
                if args.duration is not None and elapsed >= args.duration:
                    break
                key = keys.poll() if interactive else None
                if key == QUIT_KEY:
                    break
                spec: MarkSpec | None = marks.get(key) if key else None
                if spec is not None:
                    rec.start_capture(spec, args.countdown, show)
                elif (  # a due auto-mark stays queued while a capture is still running
                    pending
                    and elapsed >= pending[0][0]
                    and rec.start_capture(marks[pending[0][1]], args.countdown, show)
                ):
                    pending.pop(0)
                now = time.monotonic()
                if not args.quiet and now >= next_stats:
                    next_stats = now + args.stats_interval
                    print("\r" + format_stats(rec.snapshot()).ljust(100), end="", flush=True)
                time.sleep(KEY_POLL_S)
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
    st = rec.snapshot()
    print(f"\ndone: {st.n_records} records, {st.n_marks} marks -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
