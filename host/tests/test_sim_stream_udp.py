"""sim_stream (simulated phones over UDP) <-> io_phone.PhoneIO + Ingest on localhost (SPEC M6).

Real sockets, real time (~15 s): the simulated phones send HCAP at ~60 Hz and answer HPNG pings with
HPOG from the simulated phone clock; the host side stamps every datagram on arrival and feeds
:class:`mocap.ingest.Ingest`.  Asserts the M6 criteria: >= 55 Hz per phone and PhoneClock offset
jitter < 5 ms.
"""

from __future__ import annotations

import dataclasses
import json
import sys
import threading
import time
from pathlib import Path

import pytest
from ingest_helpers import default_config

from mocap import protocol as P

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import sim_stream

from mocap.ingest import Ingest
from mocap.io_phone import PhoneIO
from mocap.sim import load_sim_params, simulate

CFG = default_config()
STREAM_S = 15.0
MIN_RATE_HZ = 55.0
MAX_JITTER_US = 5000.0
LOOPBACK = "127.0.0.1"
PHONES = ("android", "ios")


@pytest.fixture(scope="module")
def run() -> dict[str, object]:
    res = simulate(CFG, "static", PHONES, 1, load_sim_params(clean=False), with_calibration=False)
    t0 = res.records[0].t_host_us
    recs = [r for r in res.records if r.t_host_us - t0 <= STREAM_S * 1e6]
    res = dataclasses.replace(res, records=recs)

    ingest = Ingest(CFG)
    lock = threading.Lock()
    counts: dict[int, int] = {}
    first_last: dict[int, list[int]] = {}
    tags: list[bytes] = []

    def sink(source: int, t: int, payload: bytes) -> None:
        with lock:
            ingest.feed(source, t, payload)
            if source == P.SRC_PHONE_TAG:
                tags.append(payload)
            if source == P.SRC_HCAP:
                dev = payload[5]
                counts[dev] = counts.get(dev, 0) + 1
                fl = first_last.setdefault(dev, [t, t])
                fl[1] = t

    # phones bind ephemeral ports; the host pings the first one (it answers for both devices)
    server = sim_stream.SerialServer(LOOPBACK, 0)
    clocks = {}
    for out in res.phones:
        clk = res.phone_clock(out.truth.device)
        assert clk is not None
        clocks[out.truth.device] = clk
    phone_socks: dict[int, sim_stream.PhoneSocket] = {}
    for out in res.phones:
        phone_socks[out.truth.device] = sim_stream.PhoneSocket(
            out.truth.device, (LOOPBACK, 0), clocks, peers=phone_socks
        )
    first_phone = next(iter(phone_socks.values()))
    ping_port = first_phone.sock.getsockname()[1]
    io = PhoneIO(CFG.network, sink, bind_port=0, ping_port=ping_port)
    io.start()
    hcap_addr = (LOOPBACK, io.port)
    try:
        t_wall0 = time.monotonic()
        sim_stream.stream_once(res, server, phone_socks, hcap_addr, 1.0)
        elapsed = time.monotonic() - t_wall0
        time.sleep(0.5)
    finally:
        io.stop()
        for ph in phone_socks.values():
            ph.close()
        server.close()
    with lock:
        return {
            "ingest": ingest,
            "counts": dict(counts),
            "first_last": {d: tuple(v) for d, v in first_last.items()},
            "tags": list(tags),
            "elapsed": elapsed,
            "io": io,
        }


def test_phone_rate_at_least_55hz(run: dict[str, object]) -> None:
    counts: dict[int, int] = run["counts"]  # type: ignore[assignment]
    spans: dict[int, tuple[int, int]] = run["first_last"]  # type: ignore[assignment]
    assert set(counts) == {P.DEVICE_ANDROID, P.DEVICE_IOS}
    for dev, n in counts.items():
        t_first, t_last = spans[dev]
        rate = (n - 1) / ((t_last - t_first) / 1e6)
        print(f"dev {dev}: {rate:.1f} Hz")
        assert rate >= MIN_RATE_HZ, f"device {dev}: {rate:.1f} Hz ({n} datagrams)"


def test_samples_reach_buffers_at_55hz(run: dict[str, object]) -> None:
    ingest: Ingest = run["ingest"]  # type: ignore[assignment]
    for dev in (P.DEVICE_ANDROID, P.DEVICE_IOS):
        buf = ingest.phone_buffer(dev)
        assert buf is not None, f"no phone buffer for device {dev}"
        st = buf.stats()
        assert st.rate_hz >= MIN_RATE_HZ, f"device {dev}: buffer rate {st.rate_hz:.1f} Hz"
        assert ingest.counters.n_phone_dropped_implausible == 0


def test_phone_clock_jitter_below_5ms(run: dict[str, object]) -> None:
    ingest: Ingest = run["ingest"]  # type: ignore[assignment]
    io: PhoneIO = run["io"]  # type: ignore[assignment]
    assert io.pinger is not None and io.pinger.n_sent > 0
    assert ingest.counters.n_hpog > 0
    for dev in (P.DEVICE_ANDROID, P.DEVICE_IOS):
        clk = ingest.phone_clock(dev)
        assert clk is not None, f"no PhoneClock for device {dev}"
        assert clk.ready, f"device {dev}: clock not ready ({clk.stats()})"
        assert clk.jitter_us < MAX_JITTER_US, f"device {dev}: jitter {clk.jitter_us:.0f} us"
        assert clk.n_total >= 20
        print(f"dev {dev}: jitter {clk.jitter_us:.0f} us n={clk.n_total} drift={clk.drift_ppm:.1f}")


def test_phone_addresses_learned(run: dict[str, object]) -> None:
    ingest: Ingest = run["ingest"]  # type: ignore[assignment]
    addrs = ingest.phone_addrs
    assert set(addrs) == {P.DEVICE_ANDROID, P.DEVICE_IOS}
    assert all(a.startswith(LOOPBACK) for a in addrs.values())


def test_no_phone_addr_flips(run: dict[str, object]) -> None:
    """HPOG replies leave from their phone's own socket, so each phone_addr is logged once."""
    tags: list[bytes] = run["tags"]  # type: ignore[assignment]
    events = [json.loads(t) for t in tags]
    devices = [e["device"] for e in events if e["event"] == "phone_addr"]
    assert sorted(devices) == sorted([P.DEVICE_ANDROID, P.DEVICE_IOS]), events


def test_phone_socket_silent_until_session_starts() -> None:
    import socket

    ph = sim_stream.PhoneSocket(P.DEVICE_ANDROID, (LOOPBACK, 0), {P.DEVICE_ANDROID: lambda t: t})
    cli = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    cli.settimeout(0.5)
    try:
        ping = P.pack_hpng(P.Hpng(1, 1.0))
        cli.sendto(ping, ph.sock.getsockname())
        with pytest.raises(TimeoutError):
            cli.recvfrom(64)
        ph.sim_offset_us = 0.0
        cli.sendto(ping, ph.sock.getsockname())
        assert P.unpack_hpog(cli.recvfrom(64)[0]).ping_seq == 1
    finally:
        cli.close()
        ph.close()


def test_phone_reply_clock_follows_playback_speed() -> None:
    """At ``--speed 2`` HCAP timestamps advance 2x wall time, so HPOG replies must too."""
    import socket

    ph = sim_stream.PhoneSocket(P.DEVICE_ANDROID, (LOOPBACK, 0), {P.DEVICE_ANDROID: lambda t: t})
    cli = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    cli.settimeout(2.0)
    try:
        t_first = 5e9
        ph.start_playback(t_first, speed=2.0)
        time.sleep(0.2)
        cli.sendto(P.pack_hpng(P.Hpng(1, 1.0)), ph.sock.getsockname())
        elapsed_sim_us = P.unpack_hpog(cli.recvfrom(64)[0]).t_phone_s - t_first  # identity clock
        assert 0.35e6 <= elapsed_sim_us <= 0.7e6, elapsed_sim_us
    finally:
        cli.close()
        ph.close()
