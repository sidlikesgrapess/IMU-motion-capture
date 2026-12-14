"""Tests for mocap.ingest: decode -> time-sync -> buffers, parking, events, determinism, replay."""

from __future__ import annotations

import io

import numpy as np
import pytest
from ingest_helpers import (
    GRID_US,
    UINT32,
    US,
    PhoneLink,
    Record,
    RxLink,
    RxStream,
    default_config,
    event_bytes,
    hcap_bytes,
    hpog_bytes,
    merge_records,
    rx_stream,
    sample_frame_bytes,
    time_frame_bytes,
)

from mocap import protocol as P
from mocap.ingest import (
    KIND_NODE_RESTART,
    KIND_PHONE_ADDR,
    KIND_PHONE_READY,
    KIND_PHONE_WORLD_RESET,
    KIND_RX_READY,
    KIND_RX_RELOCK,
    RX_FLUSH_BATCH,
    Ingest,
    IngestEvent,
)
from mocap.logfmt import MclgReader, MclgWriter, encode_event
from mocap.timesync import make_ping_seq

CFG = default_config()
TS = CFG.solver.timesync
BASE_DELAY_US = 200.0
NODES = (0, 1, 2)
STAMP_TOL_US = 300.0  #: stamp error vs truth, beyond the unobservable base delay


def run(records: list[Record]) -> Ingest:
    ing = Ingest(CFG)
    for src, t, payload in records:
        ing.feed(src, t, payload)
    return ing


def stamp_errors(ing: Ingest, stream: RxStream, node: int, after_s: float = 5.0) -> np.ndarray:
    """Stamped time minus true host time for every buffered sample of ``node``."""
    buf = ing.imu_buffer(node)
    assert buf is not None
    w = buf.window(-(1 << 62), 1 << 62)
    t_min = min(stream.truth.values()) + after_s * US
    errs = [t - stream.truth[int(s)] for t, s in zip(w.t_us, w.seq, strict=True)]
    return np.array([e for e, s in zip(errs, w.seq, strict=True) if stream.truth[int(s)] > t_min])


def kinds(ing: Ingest) -> list[str]:
    return [e.kind for e in ing.drain_events()]


# ------------------------------------------------------------------------------ receiver path
def test_samples_wait_for_the_clock_then_are_stamped_accurately() -> None:
    link = RxLink(drift_ppm=30.0, seed=5)
    stream = rx_stream(link, 20.0)
    ing = Ingest(CFG)
    for src, t, payload in stream.records:
        ing.feed(src, t, payload)
    c = ing.counters
    assert c.n_rx_parked > 0  # samples that arrived before the clock was ready were held ...
    assert c.n_rx_dropped_implausible == 0
    assert c.n_rx_dropped_expired == 0
    assert ing.n_pending() == (0, 0)  # ... and flushed once it was
    assert c.n_imu_stamped == len(NODES) * 2000
    assert KIND_RX_READY in kinds(ing)
    for node in NODES:
        err = stamp_errors(ing, stream, node) - BASE_DELAY_US
        assert np.abs(err).max() < STAMP_TOL_US
        st = ing.imu_buffer(node).stats()  # type: ignore[union-attr]
        assert (st.lost, st.duplicates, st.restarts, st.reordered) == (0, 0, 0, 0)
        assert st.received == 2000


def test_all_nodes_share_stamp_for_the_same_grid_slot() -> None:
    """One receiver clock maps every node: equal seq (= grid slot) means exactly equal time."""
    stream = rx_stream(RxLink(drift_ppm=-20.0, seed=6), 10.0)
    ing = run(stream.records)
    w = [ing.imu_buffer(n).window(-(1 << 62), 1 << 62) for n in NODES]  # type: ignore[union-attr]
    common = set(w[0].seq) & set(w[1].seq) & set(w[2].seq)
    assert len(common) > 400  # the ring keeps capacity_s of history
    ref = dict(zip(w[0].seq.tolist(), w[0].t_us.tolist(), strict=True))
    for ww in w[1:]:
        for s, t in zip(ww.seq.tolist(), ww.t_us.tolist(), strict=True):
            assert ref.get(s, t) == t


def test_seq_loss_counted_per_node() -> None:
    drop = {(1, k) for k in range(500, 505)} | {(1, 900)} | {(2, 100)}
    stream = rx_stream(RxLink(seed=7), 12.0, drop=drop)
    ing = run(stream.records)
    assert stream.dropped == 7
    assert ing.imu_buffer(0).stats().lost == 0  # type: ignore[union-attr]
    assert ing.imu_buffer(1).stats().lost == 6  # type: ignore[union-attr]
    assert ing.imu_buffer(2).stats().lost == 1  # type: ignore[union-attr]
    assert ing.imu_buffer(1).stats().restarts == 0  # type: ignore[union-attr]


def test_uint32_wrap_of_the_receiver_clock() -> None:
    link = RxLink(drift_ppm=10.0, rx0=4_290_000_000, seed=8)  # wraps 2^32 about 5 s in
    stream = rx_stream(link, 20.0)
    assert any(raw < 100_000_000 for raw in _raw_times(stream)) and any(
        raw > UINT32 - 100_000_000 for raw in _raw_times(stream)
    )
    ing = run(stream.records)
    for node in NODES:
        buf = ing.imu_buffer(node)
        assert buf is not None
        st = buf.stats()
        assert (st.received, st.lost, st.restarts) == (2000, 0, 0)
        err = stamp_errors(ing, stream, node) - BASE_DELAY_US
        assert np.abs(err).max() < STAMP_TOL_US
        w = buf.window(-(1 << 62), 1 << 62)
        assert np.all(np.diff(w.t_us) == GRID_US) or np.abs(np.diff(w.t_us) - GRID_US).max() < 50


def _raw_times(stream: RxStream) -> list[int]:
    out = []
    for _src, _t, payload in stream.records:
        f = P.decode_rx_frame(payload)
        if isinstance(f, P.TimeFrame):
            out.append(f.t_us)
    return out


def test_receiver_reboot_relocks_without_counting_loss() -> None:
    """Reboot: rx time restarts (and every node's seq jumps).  A re-lock, not loss or restart."""
    a_link = RxLink(drift_ppm=20.0, rx0=1_000_000, seed=9)
    a = rx_stream(a_link, 15.0)
    h_boot = a_link.host0 + 15 * US + 3 * GRID_US
    b_link = RxLink(drift_ppm=-15.0, rx0=0, host0=h_boot, seed=10)
    b = rx_stream(b_link, 15.0, x_first=0)
    # the reboot is mid-stream: nothing of A arrives after B starts
    a_records = [r for r in a.records if r[1] < h_boot]
    ing = Ingest(CFG)
    seen: list[IngestEvent] = []
    ing.add_handler(seen.append)
    for src, t, payload in merge_records(a_records, b.records):
        ing.feed(src, t, payload)
    relocks = [e for e in seen if e.kind == KIND_RX_RELOCK]
    assert len(relocks) == 1
    assert ing.rx_clock.n_relocks == 1
    assert relocks[0].t_host_us - h_boot < 1_000_000  # noticed within a second
    assert KIND_NODE_RESTART not in {e.kind for e in seen}
    for node in NODES:
        buf = ing.imu_buffer(node)
        assert buf is not None
        st = buf.stats()
        assert (st.lost, st.restarts, st.reordered, st.duplicates) == (0, 0, 0, 0)
        assert buf.rebases == 1
        w = buf.window(-(1 << 62), 1 << 62)
        assert np.all(np.diff(w.t_us) > 0)  # host timeline stays monotone across the reboot
        after = w.t_us > h_boot + 2 * US
        truth = {**a.truth, **b.truth}  # seq 0.. of B overlap nothing in A's range
        err = np.array(
            [t - truth[int(s)] for t, s in zip(w.t_us[after], w.seq[after], strict=True)]
        )
        assert np.abs(err - BASE_DELAY_US).max() < 400.0
    assert ing.counters.n_rx_dropped_implausible == 0


def test_seq_jump_without_clock_relock_is_a_node_restart_event() -> None:
    link = RxLink(seed=11)
    stream = rx_stream(link, 6.0, nodes=(4,))
    ing = run(stream.records)
    ing.drain_events()
    buf = ing.imu_buffer(4)
    assert buf is not None
    t_last = ing.now_us
    x = link.rx0 + 6 * US
    # same receiver time base, but the node's seq jumps by 20 slots only
    bad = sample_frame_bytes(4, ((x // GRID_US) + 20) % 65536, x % UINT32)
    ing.feed(P.SRC_RX_FRAME, t_last + 10_000, bad)
    ev = ing.drain_events()
    assert [e.kind for e in ev] == [KIND_NODE_RESTART]
    assert ev[0].data["node_id"] == 4
    assert buf.stats().lost == 0


def test_ready_clock_releases_the_backlog_in_bounded_batches() -> None:
    stream = rx_stream(RxLink(seed=5), 5.0)
    ing = Ingest(CFG)
    max_step = 0
    for src, t, payload in stream.records:
        before = ing.counters.n_imu_stamped
        ing.feed(src, t, payload)
        max_step = max(max_step, ing.counters.n_imu_stamped - before)
    assert ing.counters.n_rx_parked > 2 * RX_FLUSH_BATCH  # a backlog bigger than one batch ...
    assert max_step <= RX_FLUSH_BATCH + 1  # ... never stamped inside a single feed
    assert ing.n_pending() == (0, 0)
    assert ing.counters.n_imu_stamped == len(NODES) * 500


def test_parked_samples_expire_when_the_clock_never_comes() -> None:
    ing = Ingest(CFG)
    t0 = 10_000_000
    n = 50
    for k in range(n):
        ing.feed(P.SRC_RX_FRAME, t0 + k * GRID_US, sample_frame_bytes(0, k, k * GRID_US))
    assert ing.n_pending() == (n, 0)
    assert ing.counters.n_rx_parked == n
    ttl_us = int(TS.rx_pending_max_ms * 1000)
    ing.feed(P.SRC_EVENT, t0 + 50 * GRID_US + ttl_us + 1, event_bytes(event="tick"))
    assert ing.n_pending() == (0, 0)
    assert ing.counters.n_rx_dropped_expired == n
    assert ing.imu_buffer(0) is None


def test_parking_is_capped() -> None:
    ing = Ingest(CFG)
    cap = TS.rx_pending_max_samples
    for k in range(cap + 10):
        ing.feed(P.SRC_RX_FRAME, 1_000_000 + k, sample_frame_bytes(0, k, k * GRID_US))
    assert ing.n_pending() == (cap, 0)
    assert ing.counters.n_rx_dropped_overflow == 10


def test_bad_inputs_are_counted_not_raised() -> None:
    ing = Ingest(CFG)
    ing.feed(P.SRC_RX_FRAME, 1000, b"\x10\x00\x01")  # truncated frame
    ing.feed(P.SRC_RX_FRAME, 1001, b"")
    ing.feed(P.SRC_HCAP, 1002, b"HCAP" + bytes(10))
    ing.feed(P.SRC_HPOG, 1003, b"nope")
    ing.feed(P.SRC_EVENT, 1004, b"not json")
    ing.feed(P.SRC_EVENT, 1005, b'{"no_event_key": 1}')
    ing.feed(P.SRC_PHONE_TAG, 1006, b"[1, 2]")
    ing.feed(99, 1007, b"x")
    ing.feed(P.SRC_RX_FRAME, 1008, sample_frame_bytes(15, 0, 0))  # node id out of range
    c = ing.counters
    assert c.n_decode_errors == 7
    assert c.n_unknown_source == 1
    assert c.n_bad_node == 1
    assert c.n_records == 9
    assert ing.imu_buffers == {}


def test_status_frame_is_remembered() -> None:
    ing = Ingest(CFG)
    assert ing.last_status is None
    status = P.pack_status_frame(P.StatusFrame(t_us=123, nodes=(P.NodeStatus(3, -60, 100, 2, 1),)))
    ing.feed(P.SRC_RX_FRAME, 777, status)
    assert ing.last_status is not None
    assert ing.last_status_t_host_us == 777
    assert ing.counters.n_status_frames == 1


def test_time_frame_duplicates_do_not_break_the_clock() -> None:
    link = RxLink(seed=12)
    recs = []
    for i, (_h, raw, arrival) in enumerate(link.time_frames(100)):
        recs.append((P.SRC_RX_FRAME, arrival, time_frame_bytes(i, raw)))
        if i % 7 == 0:
            recs.append((P.SRC_RX_FRAME, arrival + 50, time_frame_bytes(i, raw)))
    ing = run(recs)
    assert ing.rx_clock.ready
    assert ing.rx_clock.n_relocks == 0


# ------------------------------------------------------------------------------ events / tags
def test_events_and_phone_tags_pass_through() -> None:
    ing = Ingest(CFG)
    ing.feed(P.SRC_EVENT, 100, event_bytes(event="calib_pose", pose="n", t0_us=1, t1_us=2))
    ing.feed(
        P.SRC_PHONE_TAG, 200, encode_event({"event": "phone_addr", "device": 1, "addr": "a:1"})
    )
    ing.feed(
        P.SRC_PHONE_TAG, 300, encode_event({"event": "phone_addr", "device": 1, "addr": "a:1"})
    )
    ing.feed(
        P.SRC_PHONE_TAG, 400, encode_event({"event": "phone_addr", "device": 1, "addr": "b:2"})
    )
    ev = ing.drain_events()
    assert [e.kind for e in ev] == ["calib_pose", KIND_PHONE_ADDR, KIND_PHONE_ADDR]
    assert ev[0].data == {"pose": "n", "t0_us": 1, "t1_us": 2}
    assert ev[0].t_host_us == 100
    assert ev[2].data == {"device": 1, "addr": "b:2"}
    assert dict(ing.phone_addrs) == {1: "b:2"}
    assert ing.drain_events() == []


# ------------------------------------------------------------------------------ phone path
def phone_session(
    link: PhoneLink,
    device: int,
    duration_s: float,
    hcap_hz: float = 30.0,
    ping_hz: float = 5.0,
    start_hcap_first: bool = False,
) -> tuple[list[Record], dict[int, float]]:
    """HPOG exchanges (5 Hz) and HCAP frames; truth: HCAP seq -> true host time."""
    recs: list[tuple[int, int, int, bytes]] = []
    truth: dict[int, float] = {}
    h0 = link.host0
    for c in range(1, int(duration_s * ping_hz) + 1):
        t_ping = h0 + round(c * US / ping_hz) + (US if start_hcap_first else 0)
        _t, t_phone_s, t_pong = link.exchange(t_ping)
        payload = hpog_bytes(make_ping_seq(device, c), t_ping / US, t_phone_s)
        recs.append((t_pong, c, P.SRC_HPOG, payload))
    period = round(US / hcap_hz)
    for k in range(int(duration_s * hcap_hz)):
        h = h0 + k * period
        truth[k] = float(h)
        arrival = h + 3_000 + 4 * (k % 5) * 100
        recs.append((arrival, 10_000 + k, P.SRC_HCAP, hcap_bytes(device, k, link.phone_s(h))))
    recs.sort(key=lambda r: (r[0], r[1]))
    return [(s, t, p) for t, _o, s, p in recs], truth


def test_phone_path_hpog_then_hcap_accuracy() -> None:
    link = PhoneLink(drift_ppm=40.0, fwd_base_us=2_500.0, bwd_base_us=2_500.0, seed=21)
    recs, truth = phone_session(link, device=2, duration_s=20.0)
    ing = run(recs)
    clk = ing.phone_clock(2)
    assert clk is not None
    assert clk.ready
    assert set(ing.phone_clocks) == {2}  # device recovered from the ping_seq top byte
    ev = ing.drain_events()
    assert KIND_PHONE_READY in {e.kind for e in ev}
    buf = ing.phone_buffer(2)
    assert buf is not None
    w = buf.window(-(1 << 62), 1 << 62)
    assert len(w) > 100  # the ring keeps capacity_s of history
    # transport latency of the HCAP is not part of the stamp: stamp = phone clock mapped to host
    err = np.array(
        [
            t - truth[int(s)]
            for t, s in zip(w.t_us, w.seq, strict=True)
            if truth[int(s)] > 6e6 + link.host0
        ]
    )
    assert np.abs(err).max() < 1500.0
    assert ing.counters.n_phone_dropped_implausible == 0
    assert buf.stats().lost == 0


def test_hcap_before_clock_ready_is_parked_and_flushed() -> None:
    link = PhoneLink(seed=22)
    recs, _truth = phone_session(link, device=1, duration_s=10.0)
    hcaps = [r for r in recs if r[2][:4] == P.HCAP_MAGIC]
    hpogs = [r for r in recs if r[2][:4] == P.HPOG_MAGIC]
    early = hcaps[:20]
    ing = Ingest(CFG)
    for src, t, p in early:
        ing.feed(src, t, p)
    assert ing.n_pending() == (0, 20)
    assert ing.phone_buffer(1) is None
    for src, t, p in merge_records(hpogs, hcaps[20:]):
        ing.feed(src, t, p)
    assert ing.n_pending()[1] == 0
    assert ing.phone_buffer(1) is not None
    assert ing.counters.n_phone_stamped + ing.counters.n_phone_dropped_implausible == len(hcaps)


def test_two_phones_keep_separate_clocks_and_buffers() -> None:
    la = PhoneLink(drift_ppm=10.0, phone0_us=3.0e9, seed=23)
    lb = PhoneLink(drift_ppm=-60.0, phone0_us=7.0e9, seed=24)
    ra, _ = phone_session(la, 1, 12.0)
    rb, _ = phone_session(lb, 2, 12.0)
    ing = run(merge_records(ra, rb))
    assert set(ing.phone_clocks) == {1, 2}
    assert set(ing.phone_buffers) == {1, 2}
    # drift_ppm = d(host)/d(phone) - 1: a fast phone reads negative
    assert abs(ing.phone_clock(1).drift_ppm + 10.0) < 25.0  # type: ignore[union-attr]
    assert abs(ing.phone_clock(2).drift_ppm - 60.0) < 25.0  # type: ignore[union-attr]


def test_phone_session_restart_signals_world_reset() -> None:
    link = PhoneLink(seed=25)
    recs, _ = phone_session(link, device=1, duration_s=12.0)
    cut = 300
    hcaps = [i for i, r in enumerate(recs) if r[2][:4] == P.HCAP_MAGIC]
    ing = Ingest(CFG)
    for i, (src, t, p) in enumerate(recs):
        if src == P.SRC_HCAP and i in hcaps[cut:]:
            # the app restarted: seq counts from 0 again while the phone clock keeps running
            f = P.unpack_hcap(p)
            p = hcap_bytes(1, f.seq - cut, f.t_phone_s)
        ing.feed(src, t, p)
    ev = [e for e in ing.drain_events() if e.kind == KIND_PHONE_WORLD_RESET]
    assert len(ev) == 1
    buf = ing.phone_buffer(1)
    assert buf is not None
    w = buf.window(-(1 << 62), 1 << 62)
    assert w.epoch[0] == 0
    assert w.epoch[-1] == 1
    assert buf.stats().lost == 0


# ---------------------------------------------------------------------- determinism / replay
def _mixed_session() -> list[Record]:
    rx = rx_stream(RxLink(drift_ppm=25.0, spike_p=0.02, seed=31), 12.0).records
    link = PhoneLink(seed=32, host0=5_000_000_000)
    ph, _ = phone_session(link, 1, 12.0)
    tags = [
        (
            P.SRC_PHONE_TAG,
            5_000_100_000,
            encode_event({"event": "phone_addr", "device": 1, "addr": "1.2.3.4:5"}),
        )
    ]
    evs = [
        (P.SRC_EVENT, 5_004_000_000, event_bytes(event="calib_pose", pose="n", t0_us=1, t1_us=2))
    ]
    return merge_records(rx, ph, tags, evs)


def _snapshot(ing: Ingest) -> dict[str, object]:
    snap: dict[str, object] = {"counters": vars(ing.counters).copy(), "now": ing.now_us}
    for node, b in sorted(ing.imu_buffers.items()):
        w = b.window(-(1 << 62), 1 << 62)
        snap[f"imu{node}"] = (w.t_us.tobytes(), w.q.tobytes(), w.seq.tobytes(), vars(b.stats()))
    for dev, pb in sorted(ing.phone_buffers.items()):
        pw = pb.window(-(1 << 62), 1 << 62)
        snap[f"ph{dev}"] = (
            pw.t_us.tobytes(),
            pw.pos.tobytes(),
            pw.quat.tobytes(),
            pw.epoch.tobytes(),
        )
    snap["events"] = [(e.t_host_us, e.kind, dict(e.data)) for e in ing.drain_events()]
    snap["rx_clock"] = (ing.rx_clock.offset_us, ing.rx_clock.drift_ppm)
    return snap


def test_same_records_give_bit_identical_buffers() -> None:
    records = _mixed_session()
    a = _snapshot(run(records))
    b = _snapshot(run(records))
    assert a == b
    assert a["imu0"][0]  # type: ignore[index]


def test_mclg_roundtrip_replay_is_identical() -> None:
    records = _mixed_session()
    direct = _snapshot(run(records))
    buf = io.BytesIO()
    w = MclgWriter(buf, t_start_host_us=records[0][1])
    for src, t, payload in records:
        w.write(src, t, payload)
    w.flush()
    replayed = Ingest(CFG)
    with MclgReader(buf.getvalue()) as r:
        replayed.feed_records(r)
    assert _snapshot(replayed) == direct


def test_ingest_never_reads_the_wall_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clock injection: ingest only knows the t_host of the records it is fed."""
    import time

    def boom() -> float:
        raise AssertionError("wall clock read")

    monkeypatch.setattr(time, "time", boom)
    monkeypatch.setattr(time, "monotonic", boom)
    monkeypatch.setattr(time, "perf_counter", boom)
    run(rx_stream(RxLink(seed=33), 3.0).records)


@pytest.mark.parametrize("t_host_s", [float("nan"), float("inf"), float("-inf")])
def test_hpog_with_non_finite_echo_is_rejected_not_raised(t_host_s: float) -> None:
    """A corrupt HPOG (UDP, unauthenticated) must not kill the ingest path."""
    ing = Ingest(CFG)
    ing.feed(P.SRC_HPOG, 1_000_000, hpog_bytes(make_ping_seq(0, 1), t_host_s, 5.0))
    clk = ing.phone_clock(0)
    assert clk is not None and clk.n_total == 0 and clk.n_rtt_rejected == 1
