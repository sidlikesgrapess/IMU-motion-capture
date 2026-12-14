"""Phone model: AR-world pose stream (HCAP v2), HPNG/HPOG time-sync replies (SPEC 5.4, 5.5).

Each phone is rigidly mounted on a segment (``network.yaml``; the true mount can deviate from the
nominal one by ``phone.mount_*_error``).  Its AR world is Y-up with a random origin and yaw relative
to W (the wire format), drifts slowly (random walk in position and yaw), and has white pose noise.
Frames are produced at ``rate_hz`` on the phone clock (offset + drift vs host), delivered with
latency, jitter and loss.  Tracking dropouts are LIMITED (more noise) or NOT_AVAILABLE (pose
frozen);
after a NOT_AVAILABLE dropout the AR session may reset (new world, ``seq`` restarts at 0).  The
iPhone sends synthetic face blendshapes.

The wire pose is the **device** pose (original device axes) in the Y-up AR world:
``R_yup = C^T R_zup``, ``p_yup = C^T p_zup`` (world-only change of basis, the inverse of
``protocol.phone_frame_to_phone_sample``).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from .. import math3d
from .. import protocol as P  # noqa: N812
from ..config import US_PER_S, PhoneConfig, PhoneSyncConfig
from ..skeleton import SEGMENT_ORIGIN_BONE, Skeleton
from ..timesync import make_ping_seq
from .params import PhoneParams

FloatArray = NDArray[np.float64]

MS_TO_S: float = 1e-3
TRACKING_REASON_LIMITED: int = 1  #: "platform specific" reason code used for simulated LIMITED
TRACKING_REASON_LOST: int = 2
BLINK_SHAPES: tuple[str, ...] = ("eyeBlinkLeft", "eyeBlinkRight")
BLENDSHAPE_AMPLITUDE: float = 0.35
#: fake source addresses of the phones in the log's phone_addr tags
PHONE_ADDR: dict[int, str] = {P.DEVICE_ANDROID: "192.168.1.21", P.DEVICE_IOS: "192.168.1.22"}
PHONE_SRC_PORT: int = 50000


@dataclass
class PhoneTruth:
    """True parameters of one simulated phone."""

    name: str
    device: int
    mount_segment: str
    R_seg_phone_true: FloatArray
    p_seg_phone_true: FloatArray
    clock_offset_s: float  # phone clock at host time 0
    clock_drift_ppm: float
    worlds: list[dict[str, object]] = field(default_factory=list)  # yaw/origin per AR epoch

    def phone_clock(self, t_host_us: FloatArray) -> FloatArray:
        return self.clock_offset_s + np.asarray(t_host_us, dtype=np.float64) / US_PER_S * (
            1.0 + self.clock_drift_ppm * 1e-6
        )

    def host_from_phone(self, t_phone_s: FloatArray) -> FloatArray:
        return (
            (np.asarray(t_phone_s) - self.clock_offset_s)
            / (1.0 + self.clock_drift_ppm * 1e-6)
            * US_PER_S
        )


@dataclass
class PhoneOutput:
    """Records produced by one phone (host arrival time, source, payload)."""

    truth: PhoneTruth
    records: list[tuple[int, int, bytes]]  # (t_host_us, source, payload)
    first_arrival_us: int
    tracking_intervals: list[tuple[float, float, int]]  # (t0_host_us, t1_host_us, state)
    reset_times_us: list[float]


def _blendshapes(t: FloatArray, rng: np.random.Generator, p: PhoneParams) -> FloatArray:
    n = len(P.ARKIT_BLENDSHAPES)
    freq = p.blendshape_rate_hz * rng.uniform(0.5, 1.5, n)
    phase = rng.uniform(0, 2 * math.pi, n)
    out = (
        BLENDSHAPE_AMPLITUDE
        * 0.5
        * (1.0 + np.sin(2 * math.pi * freq[None, :] * t[:, None] + phase[None, :]))
    )
    blink = (np.mod(t, p.blink_period_s) < p.blink_duration_s).astype(np.float64)
    for name in BLINK_SHAPES:
        out[:, P.ARKIT_BLENDSHAPES.index(name)] = blink
    return np.clip(out, 0.0, 1.0)


def simulate_phone(
    phone: PhoneConfig,
    skel: Skeleton,
    truth_fn: Callable[[FloatArray], tuple[FloatArray, FloatArray]],
    t_sess0_us: float,
    t_start_us: float,
    t_end_us: float,
    t_motion_us: float,
    p: PhoneParams,
    sync: PhoneSyncConfig,
    rng: np.random.Generator,
) -> PhoneOutput:
    """Simulate one phone between host times ``t_start_us`` and ``t_end_us``.

    ``truth_fn(t_sim_s) -> (root (N,3), seg_quat (N,15,4))``; session time 0 is host time
    ``t_sess0_us``.  Dropouts only start after ``t_motion_us`` (calibration stays clean).
    """
    seg = phone.mount_index
    err_rot = math3d.quat_from_rotvec(
        rng.normal(size=3) / np.sqrt(3.0) * math.radians(p.mount_rot_error_deg)
    )
    R_true = math3d.quat_multiply(phone.R_seg_phone, err_rot)
    p_true = phone.p_seg_phone + rng.normal(0.0, p.mount_pos_error_m, 3)
    truth = PhoneTruth(
        phone.name,
        phone.device,
        phone.mount_segment,
        R_true,
        p_true,
        float(rng.uniform(p.clock_offset_min_s, p.clock_offset_max_s)),
        float(rng.normal(0.0, p.clock_drift_ppm_std)),
    )
    # frame times on the phone clock
    tp0, tp1 = truth.phone_clock(np.array([t_start_us, t_end_us]))
    k = np.arange(int((tp1 - tp0) * p.rate_hz))
    t_ph = tp0 + k / p.rate_hz + rng.normal(0.0, p.frame_jitter_ms * MS_TO_S, len(k))
    t_ph.sort()
    t_host = truth.host_from_phone(t_ph)
    t_sim = (t_host - t_sess0_us) / US_PER_S
    root, q = truth_fn(t_sim)
    joints = skel.fk(root, q)
    q_seg = q[:, seg]
    p_dev = joints[:, SEGMENT_ORIGIN_BONE[seg]] + math3d.quat_rotate(q_seg, p_true)
    q_dev = math3d.quat_multiply(q_seg, R_true)
    n = len(t_ph)
    # tracking state timeline
    state = np.full(n, P.TRACKING_NORMAL, dtype=np.int64)
    intervals: list[tuple[float, float, int]] = []
    resets: list[float] = []
    if p.dropout_rate_per_min > 0:
        t = t_motion_us
        while True:
            t += rng.exponential(60.0 / p.dropout_rate_per_min) * US_PER_S
            if t >= t_end_us:
                break
            dur = rng.uniform(p.dropout_min_s, p.dropout_max_s) * US_PER_S
            st = (
                P.TRACKING_NOT_AVAILABLE
                if rng.random() < p.dropout_not_available_fraction
                else P.TRACKING_LIMITED
            )
            m = (t_host >= t) & (t_host < t + dur)
            state[m] = np.minimum(state[m], st)
            intervals.append((t, t + dur, st))
            if (
                st == P.TRACKING_NOT_AVAILABLE
                and rng.random() < p.world_reset_after_dropout_fraction
            ):
                resets.append(t + dur)
            t += dur
    # AR worlds (epochs split by resets) and drift
    epoch = np.searchsorted(np.asarray(resets), t_host, side="right")
    start_xy = p_dev[0, :2]
    worlds = []
    for _ in range(len(resets) + 1):
        yaw = float(rng.uniform(-math.pi, math.pi))
        origin = np.array(
            [
                *(start_xy + rng.uniform(-p.origin_range_m, p.origin_range_m, 2)),
                rng.uniform(-0.3, 0.3),
            ]
        )
        worlds.append({"yaw_rad": yaw, "origin_m": origin.tolist()})
    truth.worlds = worlds
    dt = np.diff(t_host, prepend=t_host[0]) / US_PER_S
    sq = np.sqrt(np.maximum(dt, 0.0))
    drift_yaw = np.cumsum(rng.normal(0.0, math.radians(p.drift_yaw_deg_per_sqrt_s), n) * sq)
    drift_pos = np.cumsum(rng.normal(0.0, p.drift_pos_m_per_sqrt_s, (n, 3)) * sq[:, None], axis=0)
    yaw_w = np.array([worlds[e]["yaw_rad"] for e in epoch], dtype=np.float64)
    org_w = np.array([worlds[e]["origin_m"] for e in epoch], dtype=np.float64)
    # p_W = Rz(yaw) p_AR + origin  =>  p_AR = Rz(-yaw) (p_W - origin)
    q_inv = math3d.quat_from_yaw(-yaw_w)
    p_ar = math3d.quat_rotate(q_inv, p_dev - org_w)
    q_ar = math3d.quat_multiply(q_inv, q_dev)
    # drift of the AR estimate
    qd = math3d.quat_from_yaw(drift_yaw)
    p_ar = math3d.quat_rotate(qd, p_ar) + drift_pos
    q_ar = math3d.quat_multiply(qd, q_ar)
    noise_k = np.where(state == P.TRACKING_LIMITED, p.limited_noise_factor, 1.0)
    p_ar = p_ar + rng.normal(0.0, p.pos_noise_m, (n, 3)) * noise_k[:, None]
    rv = rng.normal(0.0, math.radians(p.rot_noise_deg), (n, 3)) * noise_k[:, None]
    q_ar = math3d.quat_multiply(math3d.quat_from_rotvec(rv), q_ar)
    # frozen pose while not tracking
    for i in range(1, n):
        if state[i] == P.TRACKING_NOT_AVAILABLE and epoch[i] == epoch[i - 1]:
            p_ar[i] = p_ar[i - 1]
            q_ar[i] = q_ar[i - 1]
    # wire format: Y-up world, device axes unchanged
    R_zup = math3d.quat_to_matrix(q_ar)
    R_yup = math3d.YUP_TO_ZUP_MATRIX.T @ R_zup
    p_yup = math3d.zup_to_yup_points(p_ar)
    T = np.zeros((n, 4, 4))
    T[:, :3, :3] = R_yup
    T[:, :3, 3] = p_yup
    T[:, 3, 3] = 1.0
    flat = math3d.mat4_to_column_major(T).astype(np.float32)
    ios = phone.device == P.DEVICE_IOS
    bs = _blendshapes(t_sim, rng, p).astype(np.float32) if ios else None
    seq = np.zeros(n, dtype=np.int64)
    for e in range(len(worlds)):
        m = np.flatnonzero(epoch == e)
        seq[m] = np.arange(len(m))
    lost = rng.random(n) < p.loss
    arrival = t_host + (p.latency_ms + rng.exponential(p.jitter_ms, n)) * 1000.0
    records: list[tuple[int, int, bytes]] = []
    for i in range(n):
        if lost[i]:
            continue
        st = int(state[i])
        reason = (
            0
            if st == P.TRACKING_NORMAL
            else (TRACKING_REASON_LIMITED if st == P.TRACKING_LIMITED else TRACKING_REASON_LOST)
        )
        face = ios and st != P.TRACKING_NOT_AVAILABLE
        flags = (P.HCAP_FLAG_FACE_TRACKED | P.HCAP_FLAG_BLENDSHAPES_VALID) if face else 0
        frame = P.PhoneFrame(
            device=phone.device,
            seq=int(seq[i]),
            t_phone_s=float(t_ph[i]),
            T_world_phone=flat[i],
            tracking_state=st,
            tracking_reason=reason,
            flags=flags,
            blendshapes=bs[i]
            if (bs is not None and face)
            else np.zeros(P.N_BLENDSHAPES, np.float32),
        )
        records.append((round(arrival[i]), P.SRC_HCAP, P.pack_hcap(frame)))
    # HPNG/HPOG exchanges
    t = t_start_us
    counter = 0
    while t < t_end_us:
        d1 = (p.ping_one_way_ms + rng.exponential(p.ping_jitter_ms)) * 1000.0
        d2 = (p.ping_one_way_ms + rng.exponential(p.ping_jitter_ms)) * 1000.0
        lost_ping = rng.random() < p.ping_loss
        if not lost_ping:
            t_rx = t + d1
            t_phone = float(truth.phone_clock(np.array([t_rx]))[0])
            pog = P.Hpog(make_ping_seq(phone.device, counter), t / US_PER_S, t_phone)
            records.append(
                (round(t_rx + p.reply_processing_ms * 1000.0 + d2), P.SRC_HPOG, P.pack_hpog(pog))
            )
        counter += 1
        hz = (
            sync.ping_hz_initial
            if t - t_start_us < sync.initial_duration_s * US_PER_S
            else sync.ping_hz
        )
        t += US_PER_S / hz
    records.sort(key=lambda r: r[0])
    first = records[0][0] if records else round(t_start_us)
    return PhoneOutput(truth, records, first, intervals, resets)
