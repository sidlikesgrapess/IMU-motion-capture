"""Tests for mocap.io_phone: datagram routing, ping schedule, and a localhost UDP loopback."""

from __future__ import annotations

import json
import socket
import threading
import time

import pytest
from ingest_helpers import default_config, hcap_bytes, hpog_bytes

from mocap import protocol as P
from mocap.ingest import Ingest, QueueSink, RecordSink
from mocap.io_phone import (
    PhoneIO,
    PhoneRouter,
    PingSchedule,
    addr_ip,
    classify_datagram,
    datagram_device,
    format_addr,
)
from mocap.logfmt import host_time_us
from mocap.timesync import make_ping_seq, ping_seq_device

CFG = default_config()
NET = CFG.network
SYNC = NET.phone_sync
WAIT_S = 5.0
LOOPBACK = "127.0.0.1"


# ------------------------------------------------------------------------------ pure pieces
def test_classify_and_device() -> None:
    hcap = hcap_bytes(3, 7, 1.5)
    hpog = hpog_bytes(make_ping_seq(5, 42), 1.0, 2.0)
    assert classify_datagram(hcap) == P.SRC_HCAP
    assert classify_datagram(hpog) == P.SRC_HPOG
    assert classify_datagram(b"") is None
    assert classify_datagram(hcap[:-1]) is None
    assert classify_datagram(b"XXXX" + hcap[4:]) is None
    assert classify_datagram(P.pack_hpng(P.Hpng(1, 1.0))) is None  # our own ping echoed back
    assert datagram_device(hcap, P.SRC_HCAP) == 3
    assert datagram_device(hpog, P.SRC_HPOG) == 5


def test_addr_helpers() -> None:
    assert format_addr(("10.0.0.7", 39540)) == "10.0.0.7:39540"
    assert addr_ip("10.0.0.7:39540") == "10.0.0.7"
    assert addr_ip("10.0.0.7") == "10.0.0.7"


def test_router_logs_tag_before_first_datagram_and_on_change_only() -> None:
    out: list[tuple[int, int, bytes]] = []
    r = PhoneRouter(lambda s, t, p: out.append((s, t, p)))
    d1 = hcap_bytes(1, 0, 1.0)
    assert r.on_datagram(d1, ("10.0.0.2", 5000), 100) == P.SRC_HCAP
    assert r.on_datagram(d1, ("10.0.0.2", 5000), 200) == P.SRC_HCAP  # same address: no new tag
    assert r.on_datagram(d1, ("10.0.0.3", 5001), 300) == P.SRC_HCAP  # phone moved
    assert [s for s, _t, _p in out] == [
        P.SRC_PHONE_TAG,
        P.SRC_HCAP,
        P.SRC_HCAP,
        P.SRC_PHONE_TAG,
        P.SRC_HCAP,
    ]
    tag = json.loads(out[0][2])
    assert tag == {"event": "phone_addr", "device": 1, "addr": "10.0.0.2:5000"}
    assert out[0][1] == out[1][1] == 100  # tag carries the datagram's arrival time
    assert json.loads(out[3][2])["addr"] == "10.0.0.3:5001"
    assert r.addr_of(1) == "10.0.0.3:5001"
    assert r.addr_of(2) is None
    assert out[1][2] == d1  # the datagram is logged bit-exact


def test_router_ignores_foreign_datagrams_and_tracks_hpog_devices() -> None:
    out: list[tuple[int, int, bytes]] = []
    r = PhoneRouter(lambda s, t, p: out.append((s, t, p)))
    assert r.on_datagram(b"garbage", ("10.0.0.9", 1), 5) is None
    assert out == []
    assert r.n_ignored == 1
    hpog = hpog_bytes(make_ping_seq(2, 9), 1.0, 2.0)
    assert r.on_datagram(hpog, ("10.0.0.5", 39541), 6) == P.SRC_HPOG
    assert r.addr_of(2) == "10.0.0.5:39541"
    assert (r.n_hcap, r.n_hpog) == (0, 1)


def test_router_targets_merge_configured_and_learned() -> None:
    r = PhoneRouter(lambda *_a: None, known_addrs={1: "192.168.1.10", 2: "192.168.1.11:39540"})
    assert r.targets() == {1: "192.168.1.10", 2: "192.168.1.11"}
    r.on_datagram(hcap_bytes(2, 0, 1.0), ("192.168.1.99", 4444), 1)
    assert r.targets() == {1: "192.168.1.10", 2: "192.168.1.99"}  # learned address wins


def test_ping_schedule_fast_then_slow() -> None:
    t0 = 7_000_000
    s = PingSchedule(SYNC, t0)
    fast = round(1e6 / SYNC.ping_hz_initial)
    slow = round(1e6 / SYNC.ping_hz)
    assert s.period_us(t0) == fast
    assert s.period_us(t0 + int(SYNC.initial_duration_s * 1e6) - 1) == fast
    assert s.period_us(t0 + int(SYNC.initial_duration_s * 1e6)) == slow
    # walking the schedule: the number of pings in the first window is initial_hz * duration
    t, n = t0, 0
    while t < t0 + int(SYNC.initial_duration_s * 1e6):
        t = s.next_after(t)
        n += 1
    assert n == round(SYNC.ping_hz_initial * SYNC.initial_duration_s)
    assert s.next_after(t) - t == slow


# ------------------------------------------------------------------------------ UDP loopback
def fake_phone() -> socket.socket:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind((LOOPBACK, 0))
    s.settimeout(0.2)
    return s


def new_io(sink: RecordSink, **kw: object) -> PhoneIO:
    return PhoneIO(NET, sink, bind_port=0, **kw)  # type: ignore[arg-type]


def collect(sink: QueueSink, n: int, timeout: float = WAIT_S) -> list[tuple[int, int, bytes]]:
    got: list[tuple[int, int, bytes]] = []
    end = time.monotonic() + timeout
    while len(got) < n and time.monotonic() < end:
        item = sink.get(timeout=0.05)
        if item is not None:
            got.append(item)
    return got


def test_udp_listener_stamps_with_injected_clock_and_logs_records() -> None:
    sink = QueueSink()
    ticks = iter(range(5_000_000, 10**9, 11))
    io = new_io(sink, clock=lambda: next(ticks), send_pings=False)
    phone = fake_phone()
    phone_port = phone.getsockname()[1]
    io.start()
    try:
        d = [hcap_bytes(1, k, 10.0 + k / 30) for k in range(5)]
        for x in d:
            phone.sendto(x, (LOOPBACK, io.port))
        phone.sendto(b"not ours", (LOOPBACK, io.port))
        got = collect(sink, 6)
    finally:
        io.stop()
        phone.close()
    assert [s for s, _t, _p in got] == [P.SRC_PHONE_TAG, *[P.SRC_HCAP] * 5]
    assert [p for s, _t, p in got if s == P.SRC_HCAP] == d
    tag = json.loads(got[0][2])
    assert tag["device"] == 1
    assert tag["addr"] == format_addr((LOOPBACK, phone_port))
    stamps = [t for _s, t, _p in got]
    assert stamps == sorted(stamps)
    assert io.listener.n_datagrams == 6
    assert io.router.n_ignored == 1


def test_pinger_round_trip_through_a_fake_phone() -> None:
    """HPNG goes out of the bound socket, the phone answers HPOG to the sender address."""
    sink = QueueSink()
    phone = fake_phone()
    phone_port = phone.getsockname()[1]
    io = new_io(sink, ping_port=phone_port, known_addrs={4: LOOPBACK})
    stop = threading.Event()
    pings: list[tuple[P.Hpng, tuple[str, int]]] = []

    def phone_loop() -> None:
        while not stop.is_set():
            try:
                data, addr = phone.recvfrom(2048)
            except TimeoutError:
                continue
            except OSError:
                return
            hpng = P.unpack_hpng(data)
            pings.append((hpng, addr))
            reply = hpog_bytes(hpng.ping_seq, hpng.t_host_s, 123.456)
            phone.sendto(reply, addr)

    t = threading.Thread(target=phone_loop, daemon=True)
    t.start()
    t_before = host_time_us()
    io.start()
    try:
        got = collect(sink, 3 + 1)
    finally:
        io.stop()
        t_after = host_time_us()
        stop.set()
        t.join(2.0)
        phone.close()
    assert io.pinger is not None
    assert io.pinger.n_sent >= 3
    hpogs = [p for s, _t, p in got if s == P.SRC_HPOG]
    assert len(hpogs) >= 3
    assert any(s == P.SRC_PHONE_TAG for s, _t, _p in got)
    # pings came from the bound socket (iOS answers to the sender's address)
    assert all(addr[1] == io.port for _h, addr in pings)
    seqs = [h.ping_seq for h, _a in pings]
    assert all(ping_seq_device(s) == 4 for s in seqs)
    assert seqs == sorted(set(seqs))  # a fresh counter each time
    # t_host_s is the host clock at send, in seconds, and the HPOG echoes it
    echoed = [P.unpack_hpog(p) for p in hpogs]
    assert [e.ping_seq for e in echoed] == seqs[: len(echoed)]
    assert all(t_before - 1 <= e.t_host_s * 1e6 <= t_after + 1 for e in echoed)
    # ... and feeding the log to the ingest layer creates the clock of device 4
    ing = Ingest(CFG)
    for rec in got:
        ing.feed(*rec)
    assert 4 in ing.phone_clocks
    assert ing.phone_addrs[4].startswith(LOOPBACK)


def test_pinger_learns_the_phone_from_its_hcap() -> None:
    sink = QueueSink()
    phone = fake_phone()
    io = new_io(sink, ping_port=phone.getsockname()[1])  # no configured address
    io.start()
    try:
        time.sleep(0.4)
        assert io.pinger is not None
        assert io.pinger.n_sent == 0  # nobody to ping yet
        phone.sendto(hcap_bytes(2, 0, 1.0), (LOOPBACK, io.port))
        data = None
        end = time.monotonic() + WAIT_S
        while data is None and time.monotonic() < end:
            try:
                data, addr = phone.recvfrom(2048)
            except TimeoutError:
                continue
        assert data is not None
        hpng = P.unpack_hpng(data)
        assert ping_seq_device(hpng.ping_seq) == 2
        assert addr[1] == io.port
    finally:
        io.stop()
        phone.close()


def test_listener_survives_icmp_unreachable() -> None:
    """Windows reports ICMP port-unreachable of an earlier send as a recv error: ignore it."""
    sink = QueueSink()
    gone = fake_phone()
    gone_port = gone.getsockname()[1]
    gone.close()  # nobody listens there any more
    io = new_io(sink, ping_port=gone_port, known_addrs={1: LOOPBACK})
    phone = fake_phone()
    io.start()
    try:
        time.sleep(0.7)  # a few pings go to the dead port
        phone.sendto(hcap_bytes(1, 0, 1.0), (LOOPBACK, io.port))
        got = collect(sink, 2)
    finally:
        io.stop()
        phone.close()
    assert [s for s, _t, _p in got] == [P.SRC_PHONE_TAG, P.SRC_HCAP]


def test_stop_closes_the_socket() -> None:
    io = new_io(QueueSink(), send_pings=False)
    io.start()
    io.stop()
    io.stop()  # idempotent
    with pytest.raises(OSError):
        io.sock.sendto(b"x", (LOOPBACK, 9))


def test_listener_survives_a_failing_sink() -> None:
    got: list[int] = []

    def sink(source: int, _t: int, _payload: bytes) -> None:
        if not got:
            got.append(source)
            raise OSError("disk full")
        got.append(source)

    io = new_io(sink)
    phone = fake_phone()
    io.start()
    try:
        phone.sendto(hcap_bytes(1, 0, 1.0), (LOOPBACK, io.port))  # tag record: sink raises
        end = time.monotonic() + WAIT_S
        while io.listener.n_errors == 0 and time.monotonic() < end:
            time.sleep(0.01)
        phone.sendto(hcap_bytes(1, 1, 1.01), (LOOPBACK, io.port))  # thread must still serve this
        while len(got) < 2 and time.monotonic() < end:
            time.sleep(0.01)
    finally:
        io.stop()
        phone.close()
    assert io.listener.n_errors == 1
    assert len(got) >= 2
