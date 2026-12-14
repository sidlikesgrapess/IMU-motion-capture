"""Smoke tests for mocap.recorder and tools/record.py (fake receiver + phone, log, replay)."""

from __future__ import annotations

import importlib.util
import socket
import threading
import time
from pathlib import Path

import pytest
from ingest_helpers import (
    GRID_US,
    TIME_PERIOD_US,
    default_config,
    hcap_bytes,
    hpog_bytes,
    sample_frame_bytes,
    time_frame_bytes,
)

from mocap import protocol as P
from mocap.calibration import CALIB_EVENT, calib_events_from_records
from mocap.ingest import Ingest
from mocap.logfmt import host_time_us, iter_records
from mocap.recorder import (
    MarkSpec,
    MarkState,
    Recorder,
    default_marks,
    format_stats,
    parse_mark,
)

CFG = default_config()
WAIT_S = 5.0
LOOPBACK = "127.0.0.1"
NODES = (0, 1, 2)
HOLD_S = 0.3
PHONE_DEVICE = 1
RUN_S = 2.4  # long enough for the clock fit (0.5 s) plus a mark


class FakeReceiver:
    """TCP server that streams grid samples of three nodes and TIME frames in real time."""

    def __init__(self) -> None:
        self.srv = socket.socket()
        self.srv.bind((LOOPBACK, 0))
        self.srv.listen(1)
        self.srv.settimeout(WAIT_S)
        self.port: int = self.srv.getsockname()[1]
        self.url = f"socket://{LOOPBACK}:{self.port}"
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        try:
            conn, _ = self.srv.accept()
        except OSError:
            return
        base = host_time_us()
        k = 0
        try:
            while not self.stop.is_set():
                t_rx = (host_time_us() - base) + 1_000_000
                grid = (t_rx // GRID_US) * GRID_US
                out = b""
                if k % (TIME_PERIOD_US // GRID_US) == 0:
                    out += P.cobs_frame(time_frame_bytes(k // 5, t_rx))
                for n in NODES:
                    out += P.cobs_frame(sample_frame_bytes(n, (grid // GRID_US) & 0xFFFF, grid))
                conn.sendall(out)
                k += 1
                time.sleep(GRID_US / 1e6)
        except OSError:
            pass
        finally:
            conn.close()

    def close(self) -> None:
        self.stop.set()
        self.srv.close()
        self.thread.join(2.0)


@pytest.fixture
def receiver():
    r = FakeReceiver()
    yield r
    r.close()


def test_parse_mark_and_defaults() -> None:
    assert parse_mark("n=N", 3.0) == MarkSpec("n", "N", 3.0)
    assert parse_mark("X=squat:5", 3.0) == MarkSpec("x", "squat", 5.0)
    for bad in ("nope", "q=N", "ab=N", "n=:2", "n=N:0"):
        with pytest.raises(ValueError):
            parse_mark(bad, 3.0)
    marks = default_marks(CFG)
    assert [m.pose for m in marks] == ["N", "B", "C", "P"]
    assert all(m.hold_s == CFG.solver.calibration.still_duration_s for m in marks)


def test_capture_countdown_and_event_in_a_log_without_sources(tmp_path: Path) -> None:
    out = tmp_path / "marks.mclg"
    states: list[MarkState] = []
    ticks: list[float] = []
    with Recorder(
        CFG, out, use_serial=False, use_phones=False, sleep=lambda s: ticks.append(s)
    ) as rec:
        # injected sleep does not advance the clock; use a counter clock so t1 > t0
        counter = iter(range(1_000, 10**9, 1_000))
        rec._clock = lambda: next(counter)
        ev = rec.capture(MarkSpec("n", "N", 0.2), countdown_s=2.0, on_state=states.append)
    assert ev is not None
    assert [s.phase for s in states[:3]] == ["countdown", "countdown", "countdown"]
    assert states[-1].phase == "idle"
    assert any(s.phase == "hold" for s in states)
    assert sum(ticks) == pytest.approx(2.0 + 0.2)
    recs = list(iter_records(out))
    events = [r.event for r in recs if r.event and r.event["event"] == CALIB_EVENT]
    assert len(events) == 1
    assert events[0]["pose"] == "N"
    assert events[0]["t1_us"] > events[0]["t0_us"]
    assert events[0]["index"] == 0


def test_capture_aborts_when_stopped(tmp_path: Path) -> None:
    out = tmp_path / "abort.mclg"
    rec = Recorder(CFG, out, use_serial=False, use_phones=False, sleep=lambda _s: None)
    rec.start()
    rec._stop.set()
    assert rec.capture(MarkSpec("n", "N", 1.0), countdown_s=1.0) is None
    assert rec.mark_state.phase == "idle"
    assert rec.n_marks == 0


def test_record_receiver_and_phone_then_replay(tmp_path: Path, receiver: FakeReceiver) -> None:
    out = tmp_path / "session.mclg"
    phone = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    phone.bind((LOOPBACK, 0))
    phone.settimeout(0.02)
    stop = threading.Event()
    rec = Recorder(
        CFG,
        out,
        serial_target=receiver.url,
        bind_port=0,
        ping_port=phone.getsockname()[1],
        known_addrs={PHONE_DEVICE: LOOPBACK},
    )

    def phone_loop() -> None:
        """A phone: streams HCAP at 30 Hz and answers every HPNG with an HPOG."""
        k = 0
        base = time.monotonic()
        next_send = base
        while not stop.is_set():
            assert rec.phones is not None
            if time.monotonic() >= next_send:
                phone.sendto(
                    hcap_bytes(PHONE_DEVICE, k, time.monotonic() - base),
                    (LOOPBACK, rec.phones.port),
                )
                k += 1
                next_send += 1 / 30
            try:
                data, addr = phone.recvfrom(2048)
            except TimeoutError:
                continue
            ping = P.unpack_hpng(data)
            phone.sendto(hpog_bytes(ping.ping_seq, ping.t_host_s, time.monotonic() - base), addr)

    with rec:
        assert rec.reader is not None and rec.phones is not None
        t = threading.Thread(target=phone_loop, daemon=True)
        t.start()
        assert rec.reader.wait_connected(WAIT_S)
        time.sleep(1.0)  # let the receiver and phone clocks lock
        assert rec.start_capture(MarkSpec("b", "B", HOLD_S), countdown_s=0.0)
        assert not rec.start_capture(MarkSpec("c", "C", HOLD_S), countdown_s=0.0)  # busy
        time.sleep(RUN_S - 1.0)
        st = rec.snapshot()
        line = format_stats(st)
        stop.set()
        t.join(2.0)
    phone.close()

    assert st.serial_connected and st.rx_ready
    assert len(st.nodes) == len(NODES)
    assert all(n.rate_hz > 50 for n in st.nodes)
    assert st.phones and st.phones[0].name == f"phone{PHONE_DEVICE}"
    assert "nodes" in line and "phones" in line
    assert rec.n_marks == 1

    # the log is complete and replayable
    recs = list(iter_records(out))
    sources = {r.source for r in recs}
    assert {P.SRC_RX_FRAME, P.SRC_HCAP, P.SRC_EVENT, P.SRC_PHONE_TAG} <= sources
    cal = calib_events_from_records(recs)
    assert [(c.pose, c.index) for c in cal] == [("B", 0)]
    assert cal[0].t1_us - cal[0].t0_us == pytest.approx(HOLD_S * 1e6, abs=0.1e6)
    ing = Ingest(CFG)
    ing.feed_records(recs)
    assert set(ing.imu_buffers) == set(NODES)
    assert PHONE_DEVICE in ing.phone_buffers
    assert ing.rx_clock.ready
    # the calibration window lies inside the buffered samples of every node
    buf = ing.imu_buffer(0)
    assert buf is not None
    w = buf.window(cal[0].t0_us, cal[0].t1_us)
    # (the fake receiver skips grid instants when Windows sleeps too long: only require half)
    assert len(w.t_us) >= int(HOLD_S * 1e6 / GRID_US) // 2


def load_cli():
    path = Path(__file__).resolve().parents[1] / "tools" / "record.py"
    spec = importlib.util.spec_from_file_location("record_cli", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cli_unattended_run_writes_marks(tmp_path: Path, receiver: FakeReceiver) -> None:
    cli = load_cli()
    out = tmp_path / "cli.mclg"
    rc = cli.main(
        [
            "--out", str(out),
            "--serial", receiver.url,
            "--no-phones",
            "--mark", f"n=N:{HOLD_S}",
            "--auto-mark", "n@0.9",
            "--countdown", "0",
            "--duration", str(RUN_S + 0.5),
            "--quiet",
        ]
    )  # fmt: skip
    assert rc == 0
    cal = calib_events_from_records(iter_records(out))
    assert [c.pose for c in cal] == ["N"]
    assert cal[0].t1_us > cal[0].t0_us


def test_cli_rejects_unknown_auto_mark(tmp_path: Path) -> None:
    cli = load_cli()
    rc = cli.main(
        ["--out", str(tmp_path / "x.mclg"), "--no-serial", "--no-phones", "--auto-mark", "z@1"]
    )
    assert rc == 2


def test_failed_start_does_not_leak_threads_or_the_log(
    tmp_path: Path, receiver: FakeReceiver
) -> None:
    """UDP port already taken: the serial reader / consumer already started must be torn down."""
    taken = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    taken.bind((CFG.network.udp.bind_address, 0))
    rec = Recorder(
        CFG,
        tmp_path / "fail.mclg",
        serial_target=receiver.url,
        bind_port=taken.getsockname()[1],
    )
    try:
        with pytest.raises(OSError):
            rec.start()
    finally:
        taken.close()
    assert rec.stopping
    assert rec._writer is not None and rec._writer._fh.closed
    names = {t.name for t in threading.enumerate() if t.is_alive()}
    assert not names & {"serial-reader", "rec-live"}


def test_cli_auto_mark_waits_for_a_running_capture(tmp_path: Path) -> None:
    """An auto-mark that comes due during another capture must fire afterwards, not be lost."""
    cli = load_cli()
    out = tmp_path / "two.mclg"
    rc = cli.main(
        [
            "--out", str(out),
            "--no-serial", "--no-phones",
            "--mark", f"n=N:{HOLD_S}",
            "--auto-mark", "n@0.2", "--auto-mark", "n@0.3",
            "--countdown", "0",
            "--duration", "1.5",
            "--quiet",
        ]
    )  # fmt: skip
    assert rc == 0
    assert [c.pose for c in calib_events_from_records(iter_records(out))] == ["N", "N"]
