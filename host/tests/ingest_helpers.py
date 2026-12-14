"""Shared synthetic sources for the ingestion tests (no pytest fixtures, plain helpers)."""

from __future__ import annotations

import functools
from collections.abc import Collection, Iterator
from dataclasses import dataclass, field

import numpy as np

from mocap import protocol as P
from mocap.config import Config
from mocap.logfmt import encode_event

UINT32 = 1 << 32
US = 1_000_000
GRID_US = 10_000  #: the nodes' sampling grid (SAMPLE seq = grid index mod 65536)
TIME_PERIOD_US = 50_000
Record = tuple[int, int, bytes]  #: (source, t_host_us, payload)


@functools.lru_cache(maxsize=1)
def default_config() -> Config:
    """The shipped ``config/*.yaml`` (immutable, shared)."""
    return Config.load()


@dataclass
class RxLink:
    """Synthetic receiver -> host link.

    The receiver clock ``x = rx0 + (h - host0) * (1 + drift)`` runs against true host time ``h``;
    a TIME frame written at ``h`` arrives after ``base + Exp(jitter_mean) [+ spike]`` microseconds.
    """

    drift_ppm: float = 0.0
    base_delay_us: float = 200.0
    jitter_mean_us: float = 100.0
    spike_p: float = 0.0
    spike_range_us: tuple[float, float] = (5_000.0, 80_000.0)
    rx0: int = 1_000_000
    host0: int = 5_000_000_000
    seed: int = 1

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def rx_raw(self, h_true_us: float) -> int:
        """Raw uint32 receiver time at true host time ``h_true_us``."""
        x = self.rx0 + (h_true_us - self.host0) * (1.0 + self.drift_ppm * 1e-6)
        return round(x) % UINT32

    def delay_us(self) -> int:
        """One random one-way delay."""
        d = self.base_delay_us
        if self.jitter_mean_us > 0.0:
            d += float(self.rng.exponential(self.jitter_mean_us))
        if self.spike_p > 0.0 and float(self.rng.random()) < self.spike_p:
            d += float(self.rng.uniform(*self.spike_range_us))
        return round(d)

    def time_frames(self, n: int, period_us: int = 50_000) -> Iterator[tuple[int, int, int]]:
        """``(true host time, raw rx time, host arrival)`` of ``n`` consecutive TIME frames."""
        for i in range(n):
            h = self.host0 + i * period_us
            yield h, self.rx_raw(h), h + self.delay_us()


def time_frame_bytes(seq: int, t_rx_raw: int) -> bytes:
    """A 0x12 TIME frame (with CRC, no COBS)."""
    return P.pack_time_frame(P.TimeFrame(seq & 0xFFFF, t_rx_raw))


def sample_frame_bytes(
    node: int,
    seq: int,
    t_rx_raw: int,
    q: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
) -> bytes:
    """A 0x10 SAMPLE frame (with CRC, no COBS)."""
    f = P.sample_frame_from_physical(node, seq, t_rx_raw, q, (0.0, 0.0, 9.80665), (0.0, 0.0, 0.0))
    return P.pack_sample_frame(f)


def hcap_bytes(
    device: int, seq: int, t_phone_s: float, pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
) -> bytes:
    """An HCAP v2 datagram with an identity rotation and translation ``pos`` (native Y-up)."""
    T = np.eye(4, dtype=np.float32)
    T[:3, 3] = pos
    f = P.PhoneFrame(device, seq, t_phone_s, T.reshape(-1, order="F"))
    return P.pack_hcap(f)


def hpog_bytes(ping_seq: int, t_host_s: float, t_phone_s: float) -> bytes:
    """An HPOG reply."""
    return P.pack_hpog(P.Hpog(ping_seq, t_host_s, t_phone_s))


def event_bytes(**fields: object) -> bytes:
    """A canonical JSON event payload."""
    return encode_event(fields)


class PhoneLink:
    """Synthetic phone link with asymmetric delay and a drifting phone clock (host = phone + d)."""

    def __init__(
        self,
        phone0_us: float = 9.0e9,
        drift_ppm: float = 0.0,
        fwd_base_us: float = 2_000.0,
        bwd_base_us: float = 2_000.0,
        fwd_jitter_us: float = 500.0,
        bwd_jitter_us: float = 500.0,
        seed: int = 11,
        host0: int = 1_000_000_000,
    ) -> None:
        self.phone0_us = phone0_us  #: phone clock reading at ``host0``
        self.drift = drift_ppm * 1e-6
        self.fb, self.bb = fwd_base_us, bwd_base_us
        self.fj, self.bj = fwd_jitter_us, bwd_jitter_us
        self.host0 = host0
        self.rng = np.random.default_rng(seed)

    def phone_s(self, h_true_us: float) -> float:
        """Phone clock (seconds) at true host time."""
        return ((h_true_us - self.host0) * (1.0 + self.drift) + self.phone0_us) / US

    def exchange(self, t_ping: int) -> tuple[int, float, int]:
        """``(t_ping, t_phone_s, t_pong)`` of one ping sent at host time ``t_ping``."""
        f = self.fb + float(self.rng.exponential(self.fj))
        b = self.bb + float(self.rng.exponential(self.bj))
        return t_ping, self.phone_s(t_ping + f), round(t_ping + f + b)


@dataclass
class RxStream:
    """Records of a synthetic receiver session plus the true host time of every sample."""

    records: list[Record] = field(default_factory=list)
    truth: dict[int, float] = field(default_factory=dict)  #: seq -> true host time of the grid slot
    dropped: int = 0


def rx_stream(
    link: RxLink,
    duration_s: float,
    nodes: Collection[int] = (0, 1, 2),
    x_first: int | None = None,
    latency_us: int = 8_000,
    latency_jitter_us: float = 1_000.0,
    drop: Collection[tuple[int, int]] = (),
) -> RxStream:
    """TIME (50 ms) and per-node SAMPLE (10 ms grid) frames as the host would log them.

    The receiver time of grid slot ``k`` is ``x_first + 10000 k`` (unwrapped, a multiple of
    10 ms like the real firmware); ``seq = (x / 10000) mod 65536`` is shared by all nodes.  A frame
    is written at the slot's true host time and arrives ``latency + Exp(jitter)`` later; ``drop``
    lists ``(node, k)`` frames that never arrive.  Records come back sorted by arrival.
    """
    out = RxStream()
    recs: list[tuple[int, int, int, bytes]] = []  # (arrival, order, source, payload)
    n_time = int(duration_s * US / TIME_PERIOD_US)
    for i, (_h, raw, arrival) in enumerate(link.time_frames(n_time)):
        recs.append((arrival, i, P.SRC_RX_FRAME, time_frame_bytes(i, raw)))
    x0 = -(-link.rx0 // GRID_US) * GRID_US if x_first is None else x_first
    n_slots = int(duration_s * US / GRID_US)
    for k in range(n_slots):
        x = x0 + k * GRID_US
        h = link.host0 + (x - link.rx0) / (1.0 + link.drift_ppm * 1e-6)
        seq = (x // GRID_US) % (1 << 16)
        out.truth[seq] = h
        for node in nodes:
            if (node, k) in drop:
                out.dropped += 1
                continue
            lat = latency_us + float(link.rng.exponential(latency_jitter_us))
            frame = sample_frame_bytes(node, seq, x % UINT32)
            recs.append((round(h + lat), 1_000_000 + k * 16 + node, P.SRC_RX_FRAME, frame))
    recs.sort(key=lambda r: (r[0], r[1]))
    out.records = [(src, t, payload) for t, _o, src, payload in recs]
    return out


def merge_records(*streams: list[Record]) -> list[Record]:
    """Interleave several record lists by host time (stable)."""
    return sorted((r for s in streams for r in s), key=lambda r: r[1])
