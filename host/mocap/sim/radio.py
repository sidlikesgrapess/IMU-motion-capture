"""ESP-NOW link + receiver + UART/USB delivery model (SPEC 5.1-5.3, docs/notes/firmware.md).

* Node ``i`` sends one NODE_FRAME per 20 ms TDMA frame in its slot
  (``F_j + i * slot_us + guard_us + tx_processing``); the frame of TDMA frame ``F_j`` carries the
  4 instants ``F_j - 40 ms .. F_j - 10 ms`` (2 new + 2 redundant), so every sample travels in two
  frames.  Frames are lost per node with a Gilbert-Elliott (bursty) process.
* The receiver forwards each sample once (per-node newest instant), counts ``lost`` (gaps not
  recovered) and ``dup`` (frames without any new sample), keeps an EWMA RSSI, and emits STATUS
  every 1 s (nodes heard within 5 s) and TIME every 50 ms whose ``t_us`` is the UART write time.
* The UART serialises COBS frames at 921600 8N1; the host sees each frame after the USB bridge
  latency (minimum + exponential jitter + rare spikes), never out of order.

Times here are **unwrapped receiver time** (µs, int); ``rx_to_host`` converts to host time.  The
emitted frames carry the low 32 bits.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .. import protocol as P  # noqa: N812
from ..config import US_PER_S, NodesConfig
from ..types import N_SEG
from .imu import NodeRecords
from .params import RadioParams

FloatArray = NDArray[np.float64]

RX_PROCESSING_US: int = 50  #: receiver callback -> frame queued for the UART
STATUS_HEARD_WINDOW_US: int = 5_000_000  #: STATUS lists nodes heard within this window
RSSI_EWMA_ALPHA: float = 0.1
REDUNDANT_SAMPLES: int = 2  #: older samples repeated in each frame
NEW_SAMPLES: int = 2  #: new samples per frame


@dataclass
class RxFrameOut:
    """One receiver -> host frame with its host arrival time."""

    t_host_us: int
    frame: bytes  # decoded frame incl. CRC (log source 0); COBS-encode for the serial stream


def gilbert_losses(
    rng: np.random.Generator, n: int, p_loss: float, burst_len: float
) -> NDArray[np.bool_]:
    """Bursty loss sequence with stationary loss ``p_loss`` and mean burst length ``burst_len``."""
    if p_loss <= 0.0:
        return np.zeros(n, dtype=bool)
    p_bg = 1.0 / max(burst_len, 1.0)
    p_gb = min(1.0, p_loss * p_bg / max(1.0 - p_loss, 1e-9))
    u = rng.random(n)
    out = np.zeros(n, dtype=bool)
    bad = rng.random() < p_loss
    for k in range(n):
        bad = (u[k] >= p_bg) if bad else (u[k] < p_gb)
        out[k] = bad
    return out


def simulate_receiver(
    rec: NodeRecords,
    nodes_cfg: NodesConfig,
    rp: RadioParams,
    rx_to_host: Callable[[FloatArray], FloatArray],
    rng: np.random.Generator,
    enabled: tuple[int, ...],
    t_rx_end: int,
) -> tuple[list[RxFrameOut], dict[str, object]]:
    """Return host-arrival-stamped receiver frames (SAMPLE, STATUS, TIME) and link statistics."""
    td = nodes_cfg.tdma
    period = td.sample_period_us
    frame_us = td.frame_us
    inst = rec.instants_rx
    idx_of = {int(t): k for k, t in enumerate(inst)}
    first, last = int(inst[0]), int(inst[-1])
    # TDMA frames whose carried window intersects the instants
    f0 = (first // frame_us) * frame_us
    frames = np.arange(f0, last + (NEW_SAMPLES + REDUNDANT_SAMPLES) * period + frame_us, frame_us)
    queue: list[tuple[int, int, int, bytes]] = []  # (t_rx_enqueue, order, kind, payload-or-empty)
    order = 0
    stats_per_node: dict[int, dict[str, int]] = {}
    events: list[
        tuple[int, int, int, int]
    ] = []  # (t_rx, node, n_new, n_lost) for STATUS bookkeeping
    rssi_rec: list[tuple[int, int, float]] = []
    node_rngs = rng.spawn(N_SEG)
    for i in enabled:
        r = node_rngs[i]
        p_loss = float(r.uniform(rp.frame_loss_min, rp.frame_loss_max))
        lost = gilbert_losses(r, len(frames), p_loss, rp.loss_burst_len)
        last_fwd = -1
        n_fwd = n_lost = n_dup = 0
        for j, F in enumerate(frames):
            if lost[j]:
                continue
            carried = [int(F) - k * period for k in range(NEW_SAMPLES + REDUNDANT_SAMPLES, 0, -1)]
            carried = [c for c in carried if c in idx_of]
            if not carried:
                continue
            t_rx = int(F) + td.slot_offset_us(i) + rp.tx_processing_us + rp.airtime_us
            new = [c for c in carried if c > last_fwd]
            k_rssi = idx_of[carried[-1]]
            rssi_rec.append((t_rx, i, float(rec.rssi[i, k_rssi])))
            if not new:
                n_dup += 1
                events.append((t_rx, i, 0, 0))
                continue
            gap = 0
            if last_fwd >= 0:
                gap = (new[0] - last_fwd) // period - 1
            n_lost += gap
            for c in new:
                k = idx_of[c]
                sf = P.sample_frame_from_physical(
                    i,
                    int(rec.seq[k]),
                    c,
                    rec.q[i, k],
                    rec.acc[i, k],
                    rec.gyr[i, k],
                    int(rec.flags[i, k]),
                    float(rec.batt_v[i, k]),
                    int(rec.temp_c[i, k]),
                    int(rec.rssi[i, k]),
                )
                queue.append((t_rx + RX_PROCESSING_US, order, 0, P.pack_sample_frame(sf)))
                order += 1
            n_fwd += len(new)
            last_fwd = new[-1]
            events.append((t_rx, i, len(new), gap))
        stats_per_node[i] = {"frame_loss": p_loss, "forwarded": n_fwd, "lost": n_lost, "dup": n_dup}  # type: ignore[dict-item]
    # TIME and STATUS schedule (receiver time)
    t_begin = first - frame_us
    time_period = td.time_frame_period_ms * 1000
    status_period = td.status_period_ms * 1000
    for t in range((t_begin // time_period + 1) * time_period, t_rx_end, time_period):
        queue.append((t, order, 1, b""))
        order += 1
    events.sort()
    rssi_rec.sort()
    ev_t = np.array([e[0] for e in events], dtype=np.int64)
    rs_t = np.array([e[0] for e in rssi_rec], dtype=np.int64)
    ewma: dict[int, float] = {}
    last_heard: dict[int, int] = {}
    rs_ptr = 0
    time_seq = 0
    for t in range((t_begin // status_period + 1) * status_period, t_rx_end, status_period):
        while rs_ptr < len(rssi_rec) and rs_t[rs_ptr] <= t:
            _, node, val = rssi_rec[rs_ptr]
            ewma[node] = (
                val
                if node not in ewma
                else (1 - RSSI_EWMA_ALPHA) * ewma[node] + RSSI_EWMA_ALPHA * val
            )
            last_heard[node] = int(rs_t[rs_ptr])
            rs_ptr += 1
        lo, hi = np.searchsorted(ev_t, [t - status_period, t], side="right")
        win = events[lo:hi]
        entries = []
        for node in sorted(last_heard):
            if t - last_heard[node] > STATUS_HEARD_WINDOW_US:
                continue
            rx = sum(e[2] for e in win if e[1] == node)
            lost = sum(e[3] for e in win if e[1] == node)
            dup = sum(1 for e in win if e[1] == node and e[2] == 0)
            entries.append(
                P.NodeStatus(
                    node, round(ewma[node]), min(rx, 0xFFFF), min(lost, 0xFFFF), min(dup, 0xFFFF)
                )
            )
        queue.append((t, order, 2, P.pack_status_frame(P.StatusFrame(t, tuple(entries)))))
        order += 1
    # UART serialisation
    queue.sort(key=lambda x: (x[0], x[1]))
    us_per_byte = rp.uart_bits_per_byte * US_PER_S / rp.uart_baud
    t_free = 0.0
    out_rx_end: list[float] = []
    payloads: list[bytes] = []
    for t_enq, _, kind, payload in queue:
        start = max(float(t_enq), t_free)
        if kind == 1:
            # stamped when handed to the UART driver (firmware notes, "UART backlog")
            payload = P.pack_time_frame(P.TimeFrame(time_seq, int(t_enq)))
            time_seq += 1
        n_bytes = len(P.cobs_frame(payload))
        t_free = start + n_bytes * us_per_byte
        out_rx_end.append(t_free)
        payloads.append(payload)
    host_end = rx_to_host(np.asarray(out_rx_end))
    delay = rp.usb_latency_us + rng.exponential(rp.usb_jitter_us, len(host_end))
    spikes = rng.random(len(host_end)) < rp.usb_spike_prob
    delay = delay + np.where(spikes, rng.exponential(rp.usb_spike_us, len(host_end)), 0.0)
    arrival = np.maximum.accumulate(np.rint(host_end + delay)).astype(np.int64)
    out = [RxFrameOut(int(a), p) for a, p in zip(arrival, payloads, strict=True)]
    return out, {"nodes": stats_per_node, "n_frames": len(out)}
