"""Tests for mocap.timesync: receiver clock (TIME frames), phone clock (HPNG/HPOG), stamper."""

from __future__ import annotations

import math

import numpy as np
import pytest
from ingest_helpers import UINT32, US, PhoneLink, RxLink, default_config

from mocap.protocol import Hpog
from mocap.timesync import (
    ClockUpdate,
    MonotonicStamper,
    PhoneClock,
    ReceiverClock,
    make_ping_seq,
    ping_seq_device,
    unwrap_near,
)

CFG = default_config()
TS = CFG.solver.timesync
SYNC = CFG.network.phone_sync

# (drift ppm, jitter mean us, spike prob) -> max accepted error std / max |error - base delay| (us)
RX_ACCURACY_CASES = [
    pytest.param(0.0, 100.0, 0.00, 20.0, 150.0, id="clean"),
    pytest.param(50.0, 300.0, 0.02, 40.0, 250.0, id="+50ppm-300us-2pct"),
    pytest.param(-50.0, 300.0, 0.02, 40.0, 250.0, id="-50ppm-300us-2pct"),
    pytest.param(50.0, 1000.0, 0.05, 90.0, 500.0, id="+50ppm-1ms-5pct"),
    pytest.param(50.0, 3000.0, 0.10, 300.0, 1600.0, id="+50ppm-3ms-10pct"),
]


def _run_rx(
    link: RxLink, duration_s: float, skip_s: float = 10.0
) -> tuple[ReceiverClock, np.ndarray]:
    """Feed TIME frames; return the clock and the mapping errors of probes 20 ms in the past."""
    clock = ReceiverClock(TS)
    errs: list[float] = []
    n = int(duration_s / 0.05)
    for h, raw, arrival in link.time_frames(n):
        clock.update(raw, arrival)
        if clock.ready and h - link.host0 > skip_s * US:
            tq = h - 20_000
            mapped = clock.to_host_us(link.rx_raw(tq))
            assert mapped is not None
            errs.append(mapped - tq)
    return clock, np.array(errs)


# ------------------------------------------------------------------------------ helpers
def test_unwrap_near() -> None:
    assert unwrap_near(5, 10) == 5
    assert unwrap_near(UINT32 - 5, UINT32 + 3) == UINT32 - 5
    assert unwrap_near(3, UINT32 - 10) == UINT32 + 3
    assert unwrap_near(UINT32 - 1, 2) == -1  # slightly older than a just-wrapped reference
    assert unwrap_near(100, 100) == 100


def test_ping_seq_roundtrip() -> None:
    for dev in (0, 1, 7, 255):
        for counter in (0, 1, 123456, (1 << 24) - 1):
            ps = make_ping_seq(dev, counter)
            assert 0 <= ps < UINT32
            assert ping_seq_device(ps) == dev
    assert make_ping_seq(1, 1 << 24) == make_ping_seq(1, 0)  # the counter wraps inside its bits


# ------------------------------------------------------------------------------ receiver clock
def test_rx_not_ready_before_min_samples() -> None:
    link = RxLink(jitter_mean_us=0.0)
    clock = ReceiverClock(TS)
    assert clock.to_host_us(123) is None
    assert clock.stamp(123) is None
    for i, (_, raw, arrival) in enumerate(link.time_frames(TS.rx_fit_min_samples)):
        assert not clock.ready
        clock.update(raw, arrival)
        assert clock.ready == (i + 1 >= TS.rx_fit_min_samples)
    assert clock.to_host_us(link.rx_raw(link.host0)) is not None


def test_rx_noiseless_is_exact() -> None:
    link = RxLink(jitter_mean_us=0.0, base_delay_us=0.0)
    clock, errs = _run_rx(link, 20.0)
    assert np.max(np.abs(errs)) < 1.0
    assert abs(clock.stats().drift_ppm) < 0.1


@pytest.mark.parametrize(("drift", "jitter", "spikes", "max_std", "max_err"), RX_ACCURACY_CASES)
def test_rx_accuracy_with_drift_jitter_spikes(
    drift: float, jitter: float, spikes: float, max_std: float, max_err: float
) -> None:
    """Receiver clock vs a synthetic one: 120 s of TIME frames with offset, drift, jitter, spikes.

    The constant part of the error equals the minimum link delay (unobservable); the asserted
    quantities are the std and the worst deviation from that constant.
    """
    link = RxLink(drift_ppm=drift, jitter_mean_us=jitter, spike_p=spikes, base_delay_us=200.0)
    clock, errs = _run_rx(link, 120.0)
    st = clock.stats()
    centred = errs - link.base_delay_us
    print(  # reported with -s
        f"rx drift={drift:+.0f}ppm jitter={jitter:.0f}us spikes={spikes:.0%}: "
        f"mean err {errs.mean():.0f}us std {errs.std():.1f}us max|e-base| "
        f"{np.max(np.abs(centred)):.0f}us est drift {st.drift_ppm:+.1f}ppm"
    )
    assert errs.std() < max_std
    assert np.max(np.abs(centred)) < max_err
    # sign convention: drift_ppm = d(host)/d(rx) - 1, so a fast receiver reads negative
    assert abs(st.drift_ppm + drift) < 15.0
    assert st.n_relocks == 0
    assert st.epoch == 0


def test_rx_wrap_at_uint32_boundary() -> None:
    """The 71.6 min wrap of the receiver counter is invisible to the mapping."""
    link = RxLink(drift_ppm=20.0, jitter_mean_us=100.0, rx0=UINT32 - 6 * US, seed=3)
    clock = ReceiverClock(TS)
    errs: list[float] = []
    wrapped = False
    prev_raw = -1
    for h, raw, arrival in link.time_frames(int(30.0 / 0.05)):
        wrapped |= raw < prev_raw
        prev_raw = raw
        clock.update(raw, arrival)
        if clock.ready:
            tq = h - 20_000
            mapped = clock.to_host_us(link.rx_raw(tq))
            assert mapped is not None
            errs.append(mapped - tq - link.base_delay_us)
    assert wrapped
    assert clock.n_relocks == 0
    assert np.max(np.abs(errs)) < 400.0
    # a probe time just before and just after the wrap map ~ 10 ms apart
    a = clock.to_host_us(UINT32 - 5_000)
    b = clock.to_host_us(5_000)
    assert a is not None
    assert b is not None
    assert b - a == pytest.approx(10_000.0, abs=10.0 + 1e-3 * 10_000)


def test_rx_reboot_relocks() -> None:
    """Receiver reboot: its counter restarts near zero; the clock re-locks within a few frames."""
    link = RxLink(jitter_mean_us=100.0, seed=5)
    clock = ReceiverClock(TS)
    updates: list[ClockUpdate] = []
    frames = list(link.time_frames(int(40.0 / 0.05)))
    reboot_at = int(20.0 / 0.05)
    reboot_h = frames[reboot_at][0]
    for i, (_, raw, arrival) in enumerate(frames):
        if i >= reboot_at:
            raw = (raw - link.rx_raw(reboot_h) + 100_000) % UINT32  # restarted counter
        updates.append(clock.update(raw, arrival))
    relocks = [i for i, u in enumerate(updates) if u is ClockUpdate.RELOCKED]
    assert len(relocks) == 1
    assert reboot_at <= relocks[0] <= reboot_at + TS.rx_relock_samples
    assert clock.epoch == 1
    assert clock.n_relocks == 1
    assert clock.ready
    h_last = frames[-1][0]
    raw_probe = (link.rx_raw(h_last - 20_000) - link.rx_raw(reboot_h) + 100_000) % UINT32
    mapped = clock.to_host_us(raw_probe)
    assert mapped is not None
    assert abs(mapped - (h_last - 20_000) - link.base_delay_us) < 400.0
    assert abs(clock.last_relock_step_us) > 1e6


def test_rx_single_delay_spike_is_ignored() -> None:
    link = RxLink(jitter_mean_us=50.0, seed=2)
    clock = ReceiverClock(TS)
    frames = list(link.time_frames(300))
    for _, raw, arrival in frames[:200]:
        clock.update(raw, arrival)
    before = clock.to_host_us(frames[199][1])
    _, raw, arrival = frames[200]
    assert clock.update(raw, arrival + 80_000) is ClockUpdate.CANDIDATE
    assert clock.to_host_us(frames[199][1]) == before
    _, raw, arrival = frames[201]
    assert clock.update(raw, arrival) is ClockUpdate.ACCEPTED
    assert clock.n_relocks == 0


def test_rx_stalled_burst_staircase_does_not_relock() -> None:
    """A USB/driver stall delivers 1 s of TIME frames at once; that must not look like a reboot."""
    link = RxLink(jitter_mean_us=50.0, seed=4)
    clock = ReceiverClock(TS)
    frames = list(link.time_frames(400))
    for _, raw, arrival in frames[:200]:
        clock.update(raw, arrival)
    ref = clock.to_host_us(frames[199][1])
    flush = frames[219][0] + 300
    results = [clock.update(raw, flush) for _, raw, _ in frames[200:220]]
    assert ClockUpdate.RELOCKED not in results
    for _, raw, arrival in frames[220:]:
        clock.update(raw, arrival)
    assert clock.n_relocks == 0
    assert clock.to_host_us(frames[199][1]) == pytest.approx(ref, abs=300.0)


def test_rx_duplicate_time_frame_ignored() -> None:
    link = RxLink(jitter_mean_us=0.0)
    clock = ReceiverClock(TS)
    frames = list(link.time_frames(30))
    for _, raw, arrival in frames:
        clock.update(raw, arrival)
    n = clock.stats().n_samples
    _, raw, arrival = frames[-1]
    assert clock.update(raw, arrival) is ClockUpdate.IGNORED
    assert clock.stats().n_samples == n


# ------------------------------------------------------------------------------ stamper
def test_stamper_identity_and_equal_x() -> None:
    st = MonotonicStamper(2000.0)
    assert st.stamp(1000.0, 5000.0) == 5000.0
    assert st.stamp(1000.0, 7777.0) == 5000.0  # equal x: identical stamp, whatever the fit says
    assert st.stamp(11_000.0, 15_000.0) == 15_000.0


def test_stamper_never_goes_backwards_beyond_backstep() -> None:
    st = MonotonicStamper(2000.0)
    y_prev = st.stamp(0.0, 0.0)
    rng = np.random.default_rng(0)
    for i in range(1, 500):
        x = i * 10_000.0
        y = st.stamp(x, x + float(rng.normal(0.0, 3000.0)))  # a fit that jitters by milliseconds
        assert y - y_prev >= 10_000.0 - 2000.0 - 1e-9
        y_prev = y


def test_stamper_out_of_order_stays_near_frontier() -> None:
    st = MonotonicStamper(2000.0)
    st.stamp(0.0, 0.0)
    st.stamp(10_000.0, 10_000.0)
    y = st.stamp(5_000.0, 50_000.0)  # an older receiver time with a wild fit value
    assert y == pytest.approx(5_000.0 + 2000.0)
    y = st.stamp(5_000.0, -50_000.0)
    assert y == pytest.approx(5_000.0 - 2000.0)


def test_stamper_reset() -> None:
    st = MonotonicStamper(2000.0)
    st.stamp(0.0, 0.0)
    st.stamp(10_000.0, 10_000.0)
    st.reset()
    assert st.stamp(3.0, -1_000_000.0) == -1_000_000.0


# ------------------------------------------------------------------------------ phone clock



def _ping_times(duration_s: float, start_us: int) -> list[int]:
    """Schedule of SPEC 5.5: 5 Hz for the first ``initial_duration_s``, then ``ping_hz``."""
    out: list[int] = []
    t = start_us
    end = start_us + int(duration_s * US)
    while t < end:
        out.append(t)
        hz = SYNC.ping_hz_initial if t < start_us + SYNC.initial_duration_s * US else SYNC.ping_hz
        t += round(US / hz)
    return out


def _phone_errors(clock: PhoneClock, link: PhoneLink, t0: int, t1: int) -> np.ndarray:
    errs = []
    for h in range(t0, t1, 250_000):
        mapped = clock.to_host_us(link.phone_s(h))
        assert mapped is not None
        errs.append(mapped - h)
    return np.array(errs)


def test_phone_not_ready_until_min_samples() -> None:
    link = PhoneLink()
    clock = PhoneClock(TS, SYNC, device=1)
    assert clock.to_host_us(1.0) is None
    for i, t in enumerate(_ping_times(10.0, link.host0)[: SYNC.min_samples]):
        assert not clock.ready
        clock.add_exchange(*link.exchange(t), ping_seq=make_ping_seq(1, i))
    assert clock.ready


def test_phone_symmetric_accuracy_with_drift() -> None:
    link = PhoneLink(drift_ppm=50.0, fwd_jitter_us=800.0, bwd_jitter_us=800.0)
    clock = PhoneClock(TS, SYNC, device=0)
    for i, t in enumerate(_ping_times(120.0, link.host0)):
        clock.add_exchange(*link.exchange(t), ping_seq=make_ping_seq(0, i))
    errs = _phone_errors(clock, link, link.host0 + 30 * US, link.host0 + 119 * US)
    st = clock.stats()
    print(
        f"phone sym 50ppm: err mean {errs.mean():.0f}us std {errs.std():.0f}us "
        f"max|e| {np.max(np.abs(errs)):.0f}us est drift {st.drift_ppm:+.1f}ppm "
        f"rtt_min {st.rtt_min_us:.0f}us"
    )
    assert np.max(np.abs(errs)) < 1500.0
    assert abs(st.drift_ppm + 50.0) < 25.0
    assert st.n_relocks == 0


def test_phone_min_rtt_beats_mean_with_asymmetric_jitter() -> None:
    """Heavy one-way (return path) jitter: the min-RTT selection must beat a plain average."""
    link = PhoneLink(
        fwd_base_us=1_500.0, bwd_base_us=1_500.0, fwd_jitter_us=300.0, bwd_jitter_us=6_000.0
    )
    clock = PhoneClock(TS, SYNC, device=0)
    naive_d: list[float] = []
    for i, t in enumerate(_ping_times(60.0, link.host0)):
        t_ping, t_phone_s, t_pong = link.exchange(t)
        clock.add_exchange(t_ping, t_phone_s, t_pong, make_ping_seq(0, i))
        naive_d.append((t_ping + t_pong) / 2.0 - t_phone_s * US)
    h = link.host0 + 55 * US
    est = clock.to_host_us(link.phone_s(h))
    assert est is not None
    err_minrtt = est - h
    err_naive = float(np.mean(naive_d)) - (link.host0 - link.phone0_us)
    print(f"phone asym jitter: min-RTT err {err_minrtt:.0f}us vs plain mean {err_naive:.0f}us")
    assert abs(err_minrtt) < 600.0
    assert abs(err_naive) > 2.0 * abs(err_minrtt)


def test_phone_constant_path_asymmetry_is_the_documented_bias() -> None:
    """A constant forward/backward delay difference cannot be observed: bias = (fwd - bwd) / 2."""
    link = PhoneLink(
        fwd_base_us=4_000.0, bwd_base_us=1_000.0, fwd_jitter_us=50.0, bwd_jitter_us=50.0
    )
    clock = PhoneClock(TS, SYNC, device=0)
    for i, t in enumerate(_ping_times(30.0, link.host0)):
        clock.add_exchange(*link.exchange(t), ping_seq=make_ping_seq(0, i))
    h = link.host0 + 25 * US
    est = clock.to_host_us(link.phone_s(h))
    assert est is not None
    assert est - h == pytest.approx(-1_500.0, abs=150.0)  # ( 1000 - 4000 ) / 2


def test_phone_rejects_bad_and_duplicate_exchanges() -> None:
    clock = PhoneClock(TS, SYNC, device=0)
    ps = make_ping_seq(0, 5)
    t0 = 1_000_000
    assert clock.add_exchange(t0, 1.0, t0 + 3_000, ps) is ClockUpdate.ACCEPTED
    assert clock.add_exchange(t0, 1.0, t0 + 3_000, ps) is ClockUpdate.IGNORED  # duplicate ping_seq
    assert clock.add_exchange(t0, 1.0, t0 - 1, make_ping_seq(0, 6)) is ClockUpdate.IGNORED
    too_long = t0 + int(TS.phone_max_rtt_ms * 1000) + 1
    assert clock.add_exchange(t0, 1.0, too_long, make_ping_seq(0, 7)) is ClockUpdate.IGNORED
    assert clock.add_exchange(t0, math.nan, t0 + 10, make_ping_seq(0, 8)) is ClockUpdate.IGNORED
    st = clock.stats()
    assert st.n_duplicates == 1
    assert st.n_rtt_rejected == 3
    assert st.n_samples == 1


def test_phone_hpog_entry_point() -> None:
    clock = PhoneClock(TS, SYNC, device=1)
    ps = make_ping_seq(1, 1)
    upd = clock.add_hpog(Hpog(ps, 100.0, 5.001), t_pong_us=round(100.0 * US) + 2_000)
    assert upd is ClockUpdate.ACCEPTED
    assert clock.stats().n_total == 1


def test_phone_clock_reset_relocks() -> None:
    """The phone reboots (its uptime clock restarts): consistent exchanges re-lock the mapping."""
    link = PhoneLink(seed=3)
    clock = PhoneClock(TS, SYNC, device=0)
    times = _ping_times(40.0, link.host0)
    results: list[ClockUpdate] = []
    jump = 5_000 * US
    for i, t in enumerate(times):
        t_ping, t_phone_s, t_pong = link.exchange(t)
        if t > link.host0 + 20 * US:
            t_phone_s -= jump / US  # the phone's clock restarted
        results.append(clock.add_exchange(t_ping, t_phone_s, t_pong, make_ping_seq(0, i)))
    assert results.count(ClockUpdate.RELOCKED) == 1
    assert clock.epoch == 1
    first_after = next(i for i, t in enumerate(times) if t > link.host0 + 20 * US)
    relock_at = results.index(ClockUpdate.RELOCKED)
    assert first_after <= relock_at < first_after + TS.phone_relock_samples + 2
    h = times[-1]
    est = clock.to_host_us(link.phone_s(h) - jump / US)
    assert est is not None
    assert abs(est - h) < 1500.0


def test_phone_world_reset_detection() -> None:
    clock = PhoneClock(TS, SYNC, device=0)
    assert not clock.observe_hcap(10, 100.0)
    assert not clock.observe_hcap(11, 100.01)
    assert not clock.observe_hcap(9, 99.99)  # UDP reordering: older seq AND older time
    assert clock.world_epoch == 0
    assert clock.observe_hcap(0, 105.0)  # app restart: seq back to 0, time moves on
    assert clock.world_epoch == 1
    assert clock.n_world_resets == 1
    assert not clock.observe_hcap(1, 105.01)
    assert clock.world_epoch == 1
