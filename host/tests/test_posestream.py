"""MPOS v1 sender / receiver over localhost (SPEC 5.6)."""

from __future__ import annotations

import socket
import time

import numpy as np
import pytest
from outputs_helpers import make_pose, truth_frames

from mocap import protocol as P
from mocap.outputs.posestream import PoseStreamReceiver, PoseStreamSender

WAIT_S = 2.0


def test_roundtrip_localhost() -> None:
    frames = truth_frames("walk", 5)
    with PoseStreamReceiver("127.0.0.1", 0) as rx, PoseStreamSender("127.0.0.1", rx.port) as tx:
        for f in frames:
            assert tx.send(f)
        got = []
        deadline = time.monotonic() + WAIT_S
        while rx.received < len(frames) and time.monotonic() < deadline:
            rx.wait(0.05)
            if rx.latest is not None:
                got.append(rx.latest)
        assert rx.received == len(frames)
        last = rx.latest
        assert last is not None
        assert last.seq == len(frames) - 1
        ref = P.mpos_from_pose(len(frames) - 1, frames[-1])
        assert last.t_us == ref.t_us
        np.testing.assert_allclose(last.root_pos, ref.root_pos, atol=1e-6)
        np.testing.assert_allclose(last.seg_quat, ref.seg_quat, atol=1e-6)
        assert rx.lost == 0 and rx.bad == 0
        assert rx.age_s() is not None


def test_poll_is_nonblocking_and_returns_newest() -> None:
    frames = truth_frames("walk", 10)
    with PoseStreamReceiver("127.0.0.1", 0) as rx:
        t0 = time.monotonic()
        assert rx.poll() is None
        assert time.monotonic() - t0 < 0.1
        with PoseStreamSender("127.0.0.1", rx.port) as tx:
            for f in frames:
                tx.send(f)
            time.sleep(0.1)
            newest = rx.poll()
        assert newest is not None and newest.seq == len(frames) - 1
        assert rx.skipped == len(frames) - 1
        assert rx.poll() is None


def test_rate_decimation() -> None:
    frames = truth_frames("walk", 20)
    with PoseStreamReceiver("127.0.0.1", 0) as rx:
        with PoseStreamSender("127.0.0.1", rx.port, rate_hz=50.0, source_rate_hz=100.0) as tx:
            sent = sum(tx.send(f) for f in frames)
        assert sent == 10
        assert tx.seq == 10


def test_bad_datagrams_and_loss_counting() -> None:
    with PoseStreamReceiver("127.0.0.1", 0) as rx:
        raw = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            raw.sendto(b"garbage", ("127.0.0.1", rx.port))
            raw.sendto(bytes(P.MPOS_SIZE), ("127.0.0.1", rx.port))  # right size, bad magic
            for seq in (0, 1, 4):  # two packets lost
                raw.sendto(P.pack_mpos(P.mpos_from_pose(seq, make_pose())), ("127.0.0.1", rx.port))
            time.sleep(0.1)
            rx.poll()
        finally:
            raw.close()
        assert rx.bad == 2
        assert rx.received == 3
        assert rx.lost == 2


def test_sender_restart_resynchronises() -> None:
    with PoseStreamReceiver("127.0.0.1", 0) as rx:
        raw = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            for seq in (100_000, 100_001, 5, 6):  # sender restarted at seq 5
                raw.sendto(P.pack_mpos(P.mpos_from_pose(seq, make_pose())), ("127.0.0.1", rx.port))
                time.sleep(0.02)
                rx.poll()
            # a small step back is reordering, not a restart
            raw.sendto(P.pack_mpos(P.mpos_from_pose(4, make_pose())), ("127.0.0.1", rx.port))
            time.sleep(0.05)
            rx.poll()
        finally:
            raw.close()
        assert rx.received == 4
        assert rx.reordered == 1
        assert rx.latest is not None and rx.latest.seq == 6


def test_restart_from_low_seq_is_not_dropped_as_reordering() -> None:
    """Sender restarts at seq 0 while the last seq was 11 (< RESTART_BACKWARD_PACKETS): newer
    timestamps mean a restart, so the packets after it are not dropped until seq catches up."""
    with PoseStreamReceiver("127.0.0.1", 0) as rx:
        raw = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            for seq, t in ((10, 1_000_000), (11, 1_010_000), (0, 1_020_000), (1, 1_030_000)):
                pkt = P.pack_mpos(P.mpos_from_pose(seq, make_pose(t_us=t)))
                raw.sendto(pkt, ("127.0.0.1", rx.port))
                time.sleep(0.02)
                rx.poll()
            # a stale packet (older timestamp) stepping back is still reordering
            stale = P.pack_mpos(P.mpos_from_pose(0, make_pose(t_us=1_020_000)))
            raw.sendto(stale, ("127.0.0.1", rx.port))
            time.sleep(0.05)
            rx.poll()
        finally:
            raw.close()
        assert rx.received == 4
        assert rx.reordered == 1
        assert rx.latest is not None and rx.latest.seq == 1


def test_restart_with_t_us_going_backwards_is_not_dropped() -> None:
    """Replay -> live switch: seq AND t_us jump back (>1 s) while the last seq was < 1000."""
    with PoseStreamReceiver("127.0.0.1", 0) as rx:
        raw = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            steps = (
                (10, 60_000_000),
                (11, 60_010_000),
                (0, 1_000_000),
                (1, 1_010_000),
                (0, 1_000_000),
            )
            for seq, t in steps:  # the last one is a late duplicate of the restarted stream
                pkt = P.pack_mpos(P.mpos_from_pose(seq, make_pose(t_us=t)))
                raw.sendto(pkt, ("127.0.0.1", rx.port))
                time.sleep(0.02)
                rx.poll()
        finally:
            raw.close()
        assert rx.received == 4
        assert rx.reordered == 1
        assert rx.latest is not None and rx.latest.seq == 1


def test_sender_to_closed_port_does_not_raise() -> None:
    with PoseStreamSender("127.0.0.1", 9) as tx:  # discard port, nobody listening
        for _ in range(3):
            tx.send(make_pose())


def test_invalid_rates() -> None:
    with pytest.raises(ValueError):
        PoseStreamSender(rate_hz=0)
