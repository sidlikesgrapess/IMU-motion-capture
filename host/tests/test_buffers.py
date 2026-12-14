"""Tests for mocap.buffers: ordering, interpolation, staleness, loss accounting, phone epochs."""

from __future__ import annotations

import numpy as np
import pytest
from ingest_helpers import default_config

from mocap import math3d
from mocap.buffers import (
    EvalStatus,
    ImuBuffer,
    InsertResult,
    PhoneBuffer,
)
from mocap.types import ImuSample, PhoneSample

CFG = default_config()
BUF = CFG.solver.buffers
MAX_GAP = CFG.nodes.liveness.max_seq_gap
PERIOD = 10_000
T0 = 1_000_000_000
MS = 1000


def imu(
    seq: int,
    t_us: int,
    yaw_deg: float = 0.0,
    flags: int = 0,
    acc_z: float = 9.80665,
    q: np.ndarray | None = None,
) -> ImuSample:
    if q is None:
        q = math3d.quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), np.radians(yaw_deg))
    return ImuSample(
        node_id=3,
        seq=seq & 0xFFFF,
        t_us=t_us,
        q=np.asarray(q, dtype=np.float64),
        acc=np.array([0.0, 0.0, acc_z]),
        gyr=np.zeros(3),
        flags=flags,
        batt_v=4.0,
        temp_c=25,
        rssi=-50,
    )


def fill(buf: ImuBuffer, n: int, start_seq: int = 0, t0: int = T0, latency: int = 15_000) -> None:
    for i in range(n):
        t = t0 + i * PERIOD
        buf.insert(imu(start_seq + i, t, yaw_deg=i), t + latency)


def new_buf() -> ImuBuffer:
    return ImuBuffer(3, BUF, MAX_GAP)


# ------------------------------------------------------------------------------ evaluation
def test_empty_buffer() -> None:
    ev = new_buf().sample_at(T0)
    assert ev.status is EvalStatus.EMPTY
    assert not ev.valid
    assert ev.age_lo_us is None


def test_exact_and_interpolated_sample() -> None:
    buf = new_buf()
    fill(buf, 10)
    ev = buf.sample_at(T0 + 3 * PERIOD)
    assert ev.status is EvalStatus.OK
    assert ev.age_lo_us == 0
    np.testing.assert_allclose(math3d.quat_angle(ev.q, math3d.quat_identity()), np.radians(3))
    # quarter way between yaw 3 deg and 4 deg
    ev = buf.sample_at(T0 + 3 * PERIOD + PERIOD // 4)
    assert ev.status is EvalStatus.OK
    assert ev.age_lo_us == PERIOD // 4
    assert ev.age_hi_us == PERIOD - PERIOD // 4
    np.testing.assert_allclose(
        math3d.quat_angle(ev.q, math3d.quat_identity()), np.radians(3.25), atol=1e-9
    )
    assert float(np.linalg.norm(ev.q)) == pytest.approx(1.0)


def test_interpolates_vectors_and_picks_nearest_flags() -> None:
    buf = new_buf()
    buf.insert(imu(0, T0, flags=0, acc_z=0.0), T0)
    buf.insert(imu(1, T0 + PERIOD, flags=1, acc_z=10.0), T0 + PERIOD)
    ev = buf.sample_at(T0 + PERIOD // 4)
    assert ev.acc[2] == pytest.approx(2.5)
    assert ev.flags == 0
    ev = buf.sample_at(T0 + 3 * PERIOD // 4)
    assert ev.acc[2] == pytest.approx(7.5)
    assert ev.flags == 1


def test_hold_then_extrapolation_limit_then_stale() -> None:
    buf = new_buf()
    fill(buf, 5)
    t_new = T0 + 4 * PERIOD
    held = buf.sample_at(t_new + int(BUF.max_extrapolation_ms * MS))
    assert held.status is EvalStatus.HELD
    assert held.valid
    np.testing.assert_allclose(held.q, buf.sample_at(t_new).q)  # zero-order hold, no extrapolation
    over = buf.sample_at(t_new + int(BUF.max_extrapolation_ms * MS) + 1)
    assert over.status is EvalStatus.EXTRAPOLATION_LIMIT
    assert not over.valid
    stale = buf.sample_at(t_new + int(BUF.stale_ms * MS) + 1)
    assert stale.status is EvalStatus.STALE
    assert not stale.valid
    assert buf.age_us(t_new + 123) == 123


def test_before_oldest() -> None:
    buf = new_buf()
    fill(buf, 5)
    ev = buf.sample_at(T0 - 1)
    assert ev.status is EvalStatus.BEFORE_OLDEST
    assert not ev.valid
    assert ev.age_hi_us == 1


def test_gap_is_held_then_invalid_never_interpolated() -> None:
    buf = new_buf()
    t_gap = T0 + int(BUF.max_gap_ms * MS) + 50 * MS
    buf.insert(imu(0, T0, yaw_deg=0.0), T0)
    buf.insert(imu(1, t_gap, yaw_deg=90.0), t_gap)
    during = buf.sample_at(T0 + int(BUF.max_extrapolation_ms * MS) // 2)
    assert during.status is EvalStatus.HELD
    assert math3d.quat_angle(during.q, math3d.quat_identity()) == pytest.approx(0.0, abs=1e-9)
    mid = buf.sample_at(T0 + int(BUF.max_extrapolation_ms * MS) + 5 * MS)
    assert mid.status is EvalStatus.GAP
    assert not mid.valid
    assert buf.sample_at(t_gap).status is EvalStatus.OK  # the new sample itself is fine


def test_quaternion_sign_continuity_on_insert() -> None:
    """q and -q are the same rotation; the buffer must not SLERP the long way round."""
    buf = new_buf()
    q0 = math3d.quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), np.radians(10))
    q1 = math3d.quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), np.radians(12))
    buf.insert(imu(0, T0, q=q0), T0)
    buf.insert(imu(1, T0 + PERIOD, q=-q1), T0 + PERIOD)  # flipped sign on the wire
    ev = buf.sample_at(T0 + PERIOD // 2)
    assert math3d.quat_angle(ev.q, math3d.quat_identity()) == pytest.approx(np.radians(11))
    win = buf.window(T0, T0 + PERIOD)
    assert float(np.dot(win.q[0], win.q[1])) > 0.0


def test_sign_continuity_when_inserted_out_of_order() -> None:
    buf = new_buf()
    q = [
        math3d.quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), np.radians(a)) for a in (0, 1, 2, 3)
    ]
    buf.insert(imu(0, T0, q=q[0]), T0)
    buf.insert(imu(3, T0 + 3 * PERIOD, q=q[3]), T0 + 3 * PERIOD)
    buf.insert(imu(2, T0 + 2 * PERIOD, q=-q[2]), T0 + 3 * PERIOD)
    buf.insert(imu(1, T0 + PERIOD, q=-q[1]), T0 + 3 * PERIOD)
    qs = buf.window(T0, T0 + 3 * PERIOD).q
    assert np.all(np.sum(qs[:-1] * qs[1:], axis=1) > 0.0)


def test_insert_that_prunes_the_whole_history() -> None:
    """A time jump beyond the capacity prunes every old row (live: receiver re-lock); used to
    return a negative row index and raise in the sign-continuity fix-up."""
    buf = new_buf()
    fill(buf, 50)
    t = T0 + round(BUF.capacity_s * 1e6) + 100 * PERIOD
    q = math3d.quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), np.radians(5))
    buf.insert(imu(50, t, q=-q), t)
    buf.insert(imu(51, t + PERIOD, q=q), t + PERIOD)
    qs = buf.window(t, t + PERIOD).q
    assert len(qs) == 2 and float(np.dot(qs[0], qs[1])) > 0.0


# ------------------------------------------------------------------------------ ordering
def test_out_of_order_insert_is_sorted_and_flagged() -> None:
    buf = new_buf()
    for i in (0, 1, 3, 2, 4):
        res = buf.insert(imu(i, T0 + i * PERIOD, yaw_deg=i), T0 + 5 * PERIOD)
        assert res is (InsertResult.OUT_OF_ORDER if i == 2 else InsertResult.INSERTED)
    win = buf.window(T0, T0 + 4 * PERIOD)
    assert list(win.seq) == [0, 1, 2, 3, 4]
    assert list(np.diff(win.t_us)) == [PERIOD] * 4
    st = buf.stats()
    assert st.reordered == 1
    assert st.lost == 0  # the late sample filled the hole it had opened
    assert st.received == 5


def test_duplicates_rejected() -> None:
    buf = new_buf()
    fill(buf, 5)
    assert buf.insert(imu(2, T0 + 2 * PERIOD), T0 + 10 * PERIOD) is InsertResult.DUPLICATE
    # a re-stamped duplicate (clock refit between copies) within half a period is a duplicate too
    assert buf.insert(imu(2, T0 + 2 * PERIOD + 800), T0 + 10 * PERIOD) is InsertResult.DUPLICATE
    assert len(buf) == 5
    st = buf.stats()
    assert st.duplicates == 2
    assert st.received == 5


def test_same_seq_far_apart_in_time_is_not_a_duplicate() -> None:
    """uint16 seq repeats every 655 s; the time check keeps that from being a duplicate."""
    buf = new_buf()
    buf.insert(imu(7, T0), T0)
    assert buf.insert(imu(7, T0 + 60_000_000), T0 + 60_000_000) is InsertResult.INSERTED


def test_too_old_rejected_and_capacity_bounded() -> None:
    buf = new_buf()
    n = int(BUF.capacity_s * 100) * 3
    fill(buf, n)
    assert len(buf) <= int(BUF.capacity_s * 100) + 2
    newest = buf.t_newest_us
    assert newest == T0 + (n - 1) * PERIOD
    assert buf.t_oldest_us is not None
    assert newest - buf.t_oldest_us <= BUF.capacity_s * 1_000_000
    res = buf.insert(imu(5, T0 + 5 * PERIOD), newest)
    assert res is InsertResult.TOO_OLD
    assert buf.stats().too_old == 1


def test_window_inclusive_bounds() -> None:
    buf = new_buf()
    fill(buf, 20)
    w = buf.window(T0 + 5 * PERIOD, T0 + 9 * PERIOD)
    assert len(w) == 5
    assert w.t_us[0] == T0 + 5 * PERIOD
    assert w.t_us[-1] == T0 + 9 * PERIOD
    assert len(buf.window(T0 + 100 * PERIOD, T0 + 200 * PERIOD)) == 0
    w.q[:] = 0.0  # a copy: mutating it must not corrupt the buffer
    assert float(np.linalg.norm(buf.sample_at(T0 + 5 * PERIOD).q)) == pytest.approx(1.0)


# ------------------------------------------------------------------------------ loss counting
def test_seq_loss_counted_across_uint16_wrap() -> None:
    buf = new_buf()
    seqs = [65530, 65531, 65532, 65533, 65534, 65535, 0, 1, 2]
    for i, s in enumerate(seqs):
        buf.insert(imu(s, T0 + i * PERIOD), T0 + i * PERIOD)
    st = buf.stats()
    assert (st.received, st.lost, st.restarts) == (9, 0, 0)
    # skip 3 samples across the wrap
    buf = new_buf()
    seqs = [65533, 65534, 1, 2, 3]  # 65535 and 0 missing
    for i, s in enumerate(seqs):
        buf.insert(imu(s, T0 + i * PERIOD), T0 + i * PERIOD)
    st = buf.stats()
    assert st.lost == 2
    assert st.loss_fraction == pytest.approx(2 / 7)
    assert st.last_seq == 3


def test_large_seq_jump_is_a_restart_not_loss() -> None:
    buf = new_buf()
    for i, s in enumerate([100, 101, 102, 5000, 5001]):
        buf.insert(imu(s, T0 + i * PERIOD), T0 + i * PERIOD)
    st = buf.stats()
    assert st.restarts == 1
    assert st.lost == 0
    for i, s in enumerate([0, 1, 2], start=5):  # node rebooted: seq back to 0
        buf.insert(imu(s, T0 + i * PERIOD), T0 + i * PERIOD)
    assert buf.stats().restarts == 2
    assert buf.stats().last_seq == 2


def test_small_seq_jump_inconsistent_with_time_is_restart() -> None:
    """seq is the grid index: a receiver reboot shifts it by an arbitrary amount, even a small one.

    A step that disagrees with the elapsed sample time must never be counted as loss/reorder.
    """
    buf = new_buf()
    for i in range(5):
        buf.insert(imu(1000 + i, T0 + i * PERIOD), T0 + i * PERIOD)
    buf.insert(imu(1020, T0 + 5 * PERIOD), T0 + 5 * PERIOD)  # +16 slots in 10 ms: not loss
    st = buf.stats()
    assert (st.lost, st.restarts, st.reordered) == (0, 1, 0)
    buf.insert(imu(1010, T0 + 6 * PERIOD), T0 + 6 * PERIOD)  # -10 slots while time moved on
    st = buf.stats()
    assert (st.lost, st.restarts, st.reordered) == (0, 2, 0)
    assert st.last_seq == 1010


def test_rebase_seq_accepts_next_sample_without_accounting() -> None:
    buf = new_buf()
    for i in range(5):
        buf.insert(imu(1000 + i, T0 + i * PERIOD), T0 + i * PERIOD)
    buf.rebase_seq()
    for i in range(5, 10):
        buf.insert(imu(30 + i, T0 + i * PERIOD), T0 + i * PERIOD)
    st = buf.stats()
    assert (st.lost, st.restarts, st.reordered, st.received) == (0, 0, 0, 10)
    assert buf.rebases == 1


def test_stats_rate_and_latency() -> None:
    buf = new_buf()
    fill(buf, 300, latency=12_000)
    st = buf.stats()
    assert st.rate_hz == pytest.approx(100.0, rel=0.01)
    assert st.latency_ms_mean == pytest.approx(12.0)
    assert st.latency_ms_min == pytest.approx(12.0)
    assert st.latency_ms_max == pytest.approx(12.0)
    assert st.n_buffered == 300


# ------------------------------------------------------------------------------ phone buffer
def phone(
    seq: int,
    t_us: int,
    x: float = 0.0,
    yaw_deg: float = 0.0,
    blend: float | None = None,
    state: int = 2,
) -> PhoneSample:
    return PhoneSample(
        device=1,
        seq=seq,
        t_us=t_us,
        pos=np.array([x, 0.0, 0.0]),
        quat=math3d.quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), np.radians(yaw_deg)),
        tracking_state=state,
        tracking_reason=0,
        face_tracked=blend is not None,
        blendshapes=None if blend is None else np.full(52, blend),
    )


def test_phone_interpolation_and_hold() -> None:
    buf = PhoneBuffer(1, BUF)
    dt = 33_333
    buf.insert(phone(0, T0, x=0.0, yaw_deg=0.0, blend=0.0), T0 + 20_000)
    buf.insert(phone(1, T0 + dt, x=1.0, yaw_deg=10.0, blend=1.0, state=1), T0 + dt + 20_000)
    ev = buf.sample_at(T0 + dt // 2)
    assert ev.status is EvalStatus.OK
    assert ev.pos[0] == pytest.approx(0.5, abs=1e-4)
    angle = math3d.quat_angle(ev.quat, math3d.quat_identity())
    assert angle == pytest.approx(np.radians(5), abs=1e-4)
    assert ev.tracking_state == 2  # nearest (ties go to the earlier sample)
    assert ev.blendshapes is not None
    ev = buf.sample_at(T0 + dt * 3 // 4)
    assert ev.tracking_state == 1
    assert ev.blendshapes is not None
    assert ev.blendshapes[0] == pytest.approx(1.0)
    assert buf.sample_at(T0 + dt + 10_000).status is EvalStatus.HELD
    assert buf.sample_at(T0 + dt + int(BUF.stale_ms * MS) + 1).status is EvalStatus.STALE


def test_phone_world_reset_is_never_interpolated() -> None:
    buf = PhoneBuffer(1, BUF)
    dt = 33_333
    buf.insert(phone(10, T0, x=5.0), T0, epoch=0)
    buf.insert(phone(0, T0 + dt, x=0.0), T0 + dt, epoch=1)  # the app restarted: new world
    ev = buf.sample_at(T0 + dt // 2)
    assert ev.status is EvalStatus.HELD  # earlier sample held within the extrapolation limit
    assert ev.pos[0] == pytest.approx(5.0, abs=1e-4)
    assert ev.epoch == 0
    ev = buf.sample_at(T0 + dt)
    assert ev.status is EvalStatus.OK
    assert ev.epoch == 1
    st = buf.stats()
    assert st.restarts == 1
    assert st.lost == 0  # no bogus loss from the seq reset


def test_world_reset_beyond_hold_is_invalid() -> None:
    buf = PhoneBuffer(1, BUF)
    far = int(BUF.max_extrapolation_ms * MS) + 10 * MS
    buf.insert(phone(10, T0, x=5.0), T0, epoch=0)
    buf.insert(phone(0, T0 + far + 1000, x=0.0), T0 + far + 1000, epoch=1)
    assert buf.sample_at(T0 + far).status is EvalStatus.WORLD_RESET


def test_phone_duplicates_and_loss() -> None:
    buf = PhoneBuffer(1, BUF)
    dt = 33_333
    for i, s in enumerate([0, 1, 2, 5, 6]):
        res = buf.insert(phone(s, T0 + i * dt), T0 + i * dt + 20_000)
        assert res is InsertResult.INSERTED
    assert buf.insert(phone(5, T0 + 3 * dt), T0 + 6 * dt) is InsertResult.DUPLICATE
    st = buf.stats()
    assert st.received == 5
    assert st.duplicates == 1
    assert st.lost == 2
    assert st.latency_ms_mean == pytest.approx(20.0)
