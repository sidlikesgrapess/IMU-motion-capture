"""Tests for mocap.io_serial: COBS dispatch (pure) and the reader over a socket:// loopback."""

from __future__ import annotations

import dataclasses
import socket
import threading
import time

import pytest
from ingest_helpers import default_config, sample_frame_bytes, time_frame_bytes

from mocap import protocol as P
from mocap.ingest import Ingest, QueueSink
from mocap.io_serial import FrameDispatcher, SerialReader

CFG = default_config()
WAIT_S = 5.0


def wire(frame: bytes) -> bytes:
    return P.cobs_frame(frame)


def frames(n: int, node: int = 2, seq0: int = 0) -> list[bytes]:
    return [sample_frame_bytes(node, seq0 + i, (seq0 + i) * 10_000) for i in range(n)]


# ------------------------------------------------------------------------------ dispatcher
def test_dispatcher_emits_every_frame_with_the_read_stamp() -> None:
    out: list[tuple[int, int, bytes]] = []
    d = FrameDispatcher(lambda s, t, p: out.append((s, t, p)))
    fs = frames(5)
    blob = b"".join(wire(f) for f in fs)
    assert d.feed_bytes(blob, 1234) == 5
    assert out == [(P.SRC_RX_FRAME, 1234, f) for f in fs]
    assert (d.n_frames, d.n_bytes, d.frames_bad) == (5, len(blob), 0)


def test_dispatcher_reassembles_arbitrary_splits() -> None:
    out: list[bytes] = []
    d = FrameDispatcher(lambda _s, _t, p: out.append(p))
    fs = [time_frame_bytes(1, 5), *frames(3), time_frame_bytes(2, 6)]
    blob = b"".join(wire(f) for f in fs)
    for i in range(0, len(blob), 3):  # three bytes at a time
        d.feed_bytes(blob[i : i + 3], i)
    assert out == fs


def test_dispatcher_counts_and_survives_garbage_and_bad_crc() -> None:
    out: list[bytes] = []
    d = FrameDispatcher(lambda _s, _t, p: out.append(p))
    good = frames(2)
    corrupt = bytearray(good[0])
    corrupt[3] ^= 0xFF
    blob = wire(good[0]) + wire(bytes(corrupt)) + b"\x01\x01\x01\x00" + wire(good[1])
    d.feed_bytes(blob, 0)
    assert out == good
    assert d.frames_bad == 2
    d.feed_bytes(wire(good[0])[:10], 1)  # half a frame ...
    d.reset()  # ... is forgotten on reconnect, never glued to the next frame
    d.feed_bytes(wire(good[1]), 2)
    assert out == [*good, good[1]]


# ------------------------------------------------------------------------------ socket:// loopback
class FakeReceiver:
    """A TCP server standing in for the receiver (what tools/sim_stream.py offers)."""

    def __init__(self) -> None:
        self.srv = socket.socket()
        self.srv.bind(("127.0.0.1", 0))
        self.srv.listen(1)
        self.srv.settimeout(WAIT_S)
        self.port: int = self.srv.getsockname()[1]
        self.conn: socket.socket | None = None

    @property
    def url(self) -> str:
        return f"socket://127.0.0.1:{self.port}"

    def accept(self) -> socket.socket:
        self.conn, _ = self.srv.accept()
        return self.conn

    def drop(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    def close(self) -> None:
        self.drop()
        self.srv.close()


def reader_cfg() -> object:
    return dataclasses.replace(
        CFG.nodes.serial, url=None, read_timeout_s=0.02, reconnect_delay_s=0.05
    )


def wait_for(pred: object, timeout: float = WAIT_S) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():  # type: ignore[operator]
            return True
        time.sleep(0.005)
    return False


def collect(sink: QueueSink, n: int, timeout: float = WAIT_S) -> list[tuple[int, int, bytes]]:
    got: list[tuple[int, int, bytes]] = []
    end = time.monotonic() + timeout
    while len(got) < n and time.monotonic() < end:
        item = sink.get(timeout=0.05)
        if item is not None:
            got.append(item)
    return got


@pytest.fixture
def receiver():
    r = FakeReceiver()
    yield r
    r.close()


def test_reader_dispatches_frames_over_socket_url(receiver: FakeReceiver) -> None:
    sink = QueueSink()
    ticks = iter(range(1_000_000, 10**9, 7))
    events: list[tuple[str, dict]] = []
    reader = SerialReader(
        reader_cfg(),  # type: ignore[arg-type]
        sink,
        clock=lambda: next(ticks),
        on_event=lambda k, d: events.append((k, d)),
        target=receiver.url,
    )
    reader.start()
    try:
        conn = receiver.accept()
        assert reader.wait_connected(WAIT_S)
        fs = frames(40)
        blob = b"".join(wire(f) for f in fs)
        conn.sendall(blob[:50])  # a split mid-frame
        time.sleep(0.05)
        conn.sendall(blob[50:])
        got = collect(sink, 40)
        assert [p for _s, _t, p in got] == fs
        assert all(s == P.SRC_RX_FRAME for s, _t, _p in got)
        stamps = [t for _s, t, _p in got]
        assert stamps == sorted(stamps)  # the clock is injected and read once per burst
        assert reader.dispatcher.n_frames == 40
        assert events[0][0] == "serial_open"
    finally:
        reader.stop()
    assert not reader.connected.is_set()


def test_reader_reconnects_after_the_peer_closes(receiver: FakeReceiver) -> None:
    sink = QueueSink()
    reader = SerialReader(reader_cfg(), sink, target=receiver.url)  # type: ignore[arg-type]
    reader.start()
    try:
        conn = receiver.accept()
        assert reader.wait_connected(WAIT_S)
        first = frames(3, seq0=0)
        conn.sendall(wire(first[0]) + wire(first[1]) + wire(first[2])[:5])  # dies mid-frame
        assert len(collect(sink, 2)) == 2
        receiver.drop()
        assert wait_for(lambda: reader.n_connects >= 1 and not reader.connected.is_set())
        conn = receiver.accept()  # the reader dials again by itself
        assert wait_for(lambda: reader.n_connects == 2)
        second = frames(2, seq0=100)
        conn.sendall(b"".join(wire(f) for f in second))
        got = collect(sink, 2)
        # the cut-off frame of the first connection must not be glued to the new stream
        assert [p for _s, _t, p in got] == second
        assert reader.dispatcher.frames_bad == 0
    finally:
        reader.stop()


def test_reader_keeps_retrying_until_the_receiver_appears() -> None:
    """Nobody listens at first (connection refused); the reader must dial again by itself."""
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()  # nothing listens on this port
    reader = SerialReader(
        reader_cfg(),  # type: ignore[arg-type]
        QueueSink(),
        target=f"socket://127.0.0.1:{port}",
    )
    reader.start()
    srv = socket.socket()
    try:
        assert wait_for(lambda: reader.n_errors >= 1, 10.0)  # Windows refuses slowly (~2 s)
        assert reader.last_error is not None
        assert not reader.connected.is_set()
        srv.bind(("127.0.0.1", port))
        srv.listen(1)
        assert wait_for(reader.connected.is_set, 10.0)
        assert reader.last_error is None
    finally:
        reader.stop()
        srv.close()


def test_reader_feeds_ingest_through_a_queue(receiver: FakeReceiver) -> None:
    """The recorder wiring: reader thread -> sink -> (consumer) -> Ingest."""
    sink = QueueSink()
    reader = SerialReader(reader_cfg(), sink, target=receiver.url)  # type: ignore[arg-type]
    reader.start()
    try:
        conn = receiver.accept()
        assert reader.wait_connected(WAIT_S)
        sender = threading.Thread(
            target=lambda: [
                (conn.sendall(wire(time_frame_bytes(i, 1_000_000 + i * 50_000))), time.sleep(0.002))
                for i in range(30)
            ]
        )
        sender.start()
        got = collect(sink, 30)
        sender.join()
    finally:
        reader.stop()
    ing = Ingest(CFG)
    for rec in got:
        ing.feed(*rec)
    assert ing.counters.n_time_frames == 30
    assert ing.counters.n_decode_errors == 0
