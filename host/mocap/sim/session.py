"""Full simulated session: motion -> nodes -> receiver -> phones -> ``.mclg`` + ground truth.

::

    res = simulate(cfg, "walk", phones=("android", "ios"), seed=1)
    write_session(res, "logs/walk")          # logs/walk.mclg + logs/walk_truth.npz
    for delay_s, rec in iter_realtime(res.records): ...   # live streaming order

Clocks: host time (µs) is the truth clock of the log.  The receiver clock is
``rx = rx0 + (t_host - host0) * (1 + drift)`` (unwrapped; the wire carries the low 32 bits, and
``near_wrap_s`` places the 2^32 wrap that many seconds after the session start).  Session time
``t = 0`` (start of the calibration sequence) is host time ``host0 + lead_in``.  Everything is
deterministic for a given seed (all randomness comes from one ``numpy`` generator tree).
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .. import protocol as P  # noqa: N812
from ..config import US_PER_S, Config
from ..logfmt import MclgRecord, MclgWriter
from ..skeleton import Skeleton, flexion_angle
from ..types import N_SEG, SEGMENTS
from .imu import NodeRecords, simulate_nodes
from .motions import Session, build_session
from .params import SimParams, load_sim_params
from .phone import PHONE_ADDR, PHONE_SRC_PORT, PhoneOutput, simulate_phone
from .radio import simulate_receiver

FloatArray = NDArray[np.float64]

UINT32_RANGE: int = 1 << 32
PHONE_NAMES: dict[str, int] = {"android": P.DEVICE_ANDROID, "ios": P.DEVICE_IOS}
TRUTH_SUFFIX: str = "_truth.npz"
LOG_SUFFIX: str = ".mclg"
#: Ordering of records with equal arrival time: tags/events before data.
_SOURCE_PRIORITY: dict[int, int] = {
    P.SRC_EVENT: 0,
    P.SRC_PHONE_TAG: 1,
    P.SRC_RX_FRAME: 2,
    P.SRC_HCAP: 3,
    P.SRC_HPOG: 4,
}


@dataclass
class SimResult:
    """Everything a simulated session produced."""

    records: list[MclgRecord]
    t_start_host_us: int
    truth: dict[str, Any]
    meta: dict[str, Any]
    session: Session
    nodes: NodeRecords
    phones: list[PhoneOutput] = field(default_factory=list)
    rx_to_host: Callable[[FloatArray], FloatArray] | None = None
    host_to_rx: Callable[[FloatArray], FloatArray] | None = None

    def phone_clock(self, device: int) -> Callable[[float], float] | None:
        """Phone clock (s) as a function of host time (µs), for live ping replies."""
        for ph in self.phones:
            if ph.truth.device == device:
                tr = ph.truth
                return lambda t_host_us: float(tr.phone_clock(np.array([t_host_us]))[0])
        return None


def parse_phones(spec: str | Sequence[str] | None) -> tuple[str, ...]:
    """``"android,ios"`` / ``"none"`` / ``""`` -> tuple of phone names."""
    if spec is None:
        return ()
    items = spec.split(",") if isinstance(spec, str) else list(spec)
    out = tuple(s.strip().lower() for s in items if s.strip() and s.strip().lower() != "none")
    bad = [s for s in out if s not in PHONE_NAMES]
    if bad:
        raise ValueError(f"unknown phone(s) {bad}; use {sorted(PHONE_NAMES)}")
    return out


def simulate(
    cfg: Config,
    motion: str,
    phones: Sequence[str] | str = (),
    seed: int = 0,
    params: SimParams | None = None,
    clean: bool = False,
    near_wrap_s: float | None = None,
    with_calibration: bool = True,
    skeleton: Skeleton | None = None,
) -> SimResult:
    """Simulate one session (calibration sequence + ``motion``)."""
    sp = params or load_sim_params(clean=clean)
    skel = skeleton or Skeleton.from_config(cfg.body)
    phone_names = parse_phones(phones)
    root_rng = np.random.default_rng(seed)
    r_motion, r_clock, r_nodes, r_radio, r_phone = root_rng.spawn(5)
    sess = build_session(skel, motion, sp, r_motion, with_calibration)
    tm = sp.timing
    td = cfg.nodes.tdma
    period = td.sample_period_us
    # ---- clocks
    host0 = int(tm.host_start_us + r_clock.integers(0, tm.host_start_jitter_us))
    t_sess0 = host0 + round(tm.lead_in_s * US_PER_S)
    drift = float(r_clock.normal(0.0, sp.radio.rx_drift_ppm_std)) * 1e-6
    if near_wrap_s is None:
        rx_at_sess0 = int(r_clock.integers(0, UINT32_RANGE // 2))
    else:
        rx_at_sess0 = UINT32_RANGE - round(near_wrap_s * US_PER_S)
    rx0 = rx_at_sess0 - (t_sess0 - host0) * (1.0 + drift)

    def host_to_rx(h: FloatArray) -> FloatArray:
        return rx0 + (np.asarray(h, dtype=np.float64) - host0) * (1.0 + drift)

    def rx_to_host(r: FloatArray) -> FloatArray:
        return host0 + (np.asarray(r, dtype=np.float64) - rx0) / (1.0 + drift)

    # ---- 500 Hz grid in receiver time
    step = round(US_PER_S / tm.imu_hz)
    spb = period // step
    n_pre = math.ceil(tm.preroll_s * tm.imu_hz / spb) * spb
    n0 = math.ceil(float(host_to_rx(np.array([t_sess0]))[0]) / period) * period
    t_sess_end = t_sess0 + sess.duration * US_PER_S
    r_end = float(host_to_rx(np.array([t_sess_end]))[0])
    n_post = int((r_end - n0) // step) + 1
    r_grid = n0 - n_pre * step + step * np.arange(n_pre + n_post, dtype=np.int64)
    t_sim = (rx_to_host(r_grid) - t_sess0) / US_PER_S
    truth = sess.truth(t_sim)
    enabled = cfg.nodes.enabled_ids
    recs = simulate_nodes(
        skel, truth.root_pos, truth.seg_quat, t_sim, r_grid, n_pre, sp, cfg.nodes, r_nodes, enabled
    )
    t_end_host = (
        float(rx_to_host(np.array([float(recs.instants_rx[-1])]))[0]) + tm.tail_s * US_PER_S
    )
    rx_frames, link_stats = simulate_receiver(
        recs,
        cfg.nodes,
        sp.radio,
        rx_to_host,
        r_radio,
        enabled,
        int(host_to_rx(np.array([t_end_host]))[0]),
    )
    rows: list[tuple[int, int, int, bytes]] = []  # (t, priority, source, payload)
    order = 0

    def add(t: int, source: int, payload: bytes) -> None:
        nonlocal order
        rows.append((int(t), _SOURCE_PRIORITY.get(source, 9), order, source, payload))  # type: ignore[arg-type]
        order += 1

    for fr in rx_frames:
        add(fr.t_host_us, P.SRC_RX_FRAME, fr.frame)
    # ---- phones
    t_motion = t_sess0 + (sess.clips[0].duration if with_calibration else 0.0) * US_PER_S
    phone_outs: list[PhoneOutput] = []

    def truth_fn(t: FloatArray) -> tuple[FloatArray, FloatArray]:
        tr = sess.truth(t)
        return tr.root_pos, tr.seg_quat

    for name, prng in zip(phone_names, r_phone.spawn(max(1, len(phone_names))), strict=False):
        pc = cfg.network.phone_by_device(PHONE_NAMES[name])
        if pc is None or not pc.enabled:
            raise ValueError(f"phone {name!r} is not configured/enabled in network.yaml")
        out = simulate_phone(
            pc,
            skel,
            truth_fn,
            t_sess0,
            host0 + 0.1 * US_PER_S,
            t_end_host,
            t_motion,
            sp.phone,
            cfg.network.phone_sync,
            prng,
        )
        phone_outs.append(out)
        tag = {
            "event": "phone_addr",
            "device": pc.device,
            "name": pc.name,
            "addr": f"{PHONE_ADDR[pc.device]}:{PHONE_SRC_PORT}",
        }
        add(
            out.first_arrival_us,
            P.SRC_PHONE_TAG,
            json.dumps(tag, sort_keys=True, separators=(",", ":")).encode(),
        )
        for t, src, payload in out.records:
            add(t, src, payload)
    # ---- events
    from ..calibration import make_calib_event
    from ..logfmt import encode_event

    sim_info = {
        "event": "sim_info",
        "motion": motion,
        "seed": seed,
        "phones": list(phone_names),
        "clean": clean,
        "session_t0_us": t_sess0,
    }
    add(host0, P.SRC_EVENT, encode_event(sim_info))
    windows = []
    for w in sess.windows:
        t0 = round(t_sess0 + w.t0 * US_PER_S)
        t1 = round(t_sess0 + w.t1 * US_PER_S)
        ev = make_calib_event(w.pose, t0, t1, w.index)
        windows.append(ev)
        add(t1 + round(sp.calib.operator_delay_s * US_PER_S), P.SRC_EVENT, encode_event(ev))
    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    records = [MclgRecord(src, t, payload) for t, _, _, src, payload in rows]  # type: ignore[misc]
    # ---- ground truth at the node instants
    k_rec = n_pre + np.arange(0, len(recs.instants_rx)) * spb
    gt_k = np.arange(n_pre, k_rec[-1] + 1, tm.gt_decimation)
    host_exact = rx_to_host(r_grid[gt_k].astype(np.float64))
    sq = truth.seg_quat[gt_k]
    info = sess.info()
    truth_d: dict[str, Any] = {
        "t_host_us": np.rint(host_exact).astype(np.int64),
        "t_host_us_exact": host_exact,
        "t_sim_s": t_sim[gt_k],
        "rx_instant_us": r_grid[gt_k],
        "root_pos": truth.root_pos[gt_k],
        "seg_quat": sq,
        "contacts": truth.contacts[gt_k],
        "ball_pos": truth.ball[gt_k],
        "heel_pos": truth.heel[gt_k],
        "elbow_flexion_deg": np.degrees(
            np.stack(
                [
                    flexion_angle(sq, "L_upperarm", "L_forearm"),
                    flexion_angle(sq, "R_upperarm", "R_forearm"),
                ],
                axis=1,
            )
        ),
        "knee_flexion_deg": np.degrees(
            np.stack(
                [flexion_angle(sq, "L_thigh", "L_shin"), flexion_angle(sq, "R_thigh", "R_shin")],
                axis=1,
            )
        ),
        "node_q_off": np.array([e.mount for e in recs.errors]),
        "node_lever_m": np.array([e.lever for e in recs.errors]),
        "node_wi_yaw_rad": np.array([e.wi_yaw for e in recs.errors]),
        "node_h_true": recs.h_true.transpose(1, 0, 2).astype(np.float32)
        if tm.gt_decimation == spb
        else np.zeros((0, N_SEG, 4), np.float32),
        "node_enabled": np.array([i in enabled for i in range(N_SEG)]),
        "calib_pose": np.array([w["pose"] for w in windows], dtype="U4"),
        "calib_t0_us": np.array([w["t0_us"] for w in windows], dtype=np.int64),
        "calib_t1_us": np.array([w["t1_us"] for w in windows], dtype=np.int64),
        "rx_clock": np.array([rx0, drift * 1e6, host0], dtype=np.float64),
        "session_t0_us": np.int64(t_sess0),
    }
    takeoffs, landings, stairs = [], [], []
    for c in info["clips"]:
        takeoffs += c.get("takeoff_s", [])
        landings += c.get("landing_s", [])
        stairs += c.get("stair_heights_m", [])
    truth_d["takeoff_us"] = np.array([t_sess0 + x * US_PER_S for x in takeoffs], dtype=np.float64)
    truth_d["landing_us"] = np.array([t_sess0 + x * US_PER_S for x in landings], dtype=np.float64)
    truth_d["airtime_s"] = truth_d["landing_us"] / US_PER_S - truth_d["takeoff_us"] / US_PER_S
    truth_d["stair_heights_m"] = np.asarray(stairs, dtype=np.float64)
    for out in phone_outs:
        pre = f"phone{out.truth.device}_"
        truth_d[pre + "R_seg_phone"] = out.truth.R_seg_phone_true
        truth_d[pre + "p_seg_phone"] = out.truth.p_seg_phone_true
        truth_d[pre + "clock"] = np.array([out.truth.clock_offset_s, out.truth.clock_drift_ppm])
        truth_d[pre + "world_yaw_rad"] = np.array([w["yaw_rad"] for w in out.truth.worlds])
        truth_d[pre + "world_origin_m"] = np.array([w["origin_m"] for w in out.truth.worlds])
        truth_d[pre + "tracking"] = np.array(out.tracking_intervals, dtype=np.float64).reshape(
            -1, 3
        )
        truth_d[pre + "resets_us"] = np.asarray(out.reset_times_us, dtype=np.float64)
    meta = {
        "motion": motion,
        "seed": seed,
        "phones": list(phone_names),
        "clean": clean,
        "near_wrap_s": near_wrap_s,
        "with_calibration": with_calibration,
        "duration_s": sess.duration,
        "session_t0_us": t_sess0,
        "t_start_host_us": host0,
        "rx_drift_ppm": drift * 1e6,
        "rx_at_session_start_us": rx_at_sess0,
        "height_m": skel.height_m,
        "bone_lengths": skel.bone_lengths(),
        "segments": list(SEGMENTS),
        "clips": info["clips"],
        "link": link_stats,
        "n_records": len(records),
        "sim_params": sp.raw,
    }
    truth_d["meta_json"] = np.array(json.dumps(meta, default=_json_default))
    return SimResult(records, host0, truth_d, meta, sess, recs, phone_outs, rx_to_host, host_to_rx)


def _json_default(x: Any) -> Any:
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(f"not JSON serialisable: {type(x)}")


def write_log(result: SimResult, path: str | Path) -> Path:
    """Write the records as an ``.mclg`` file."""
    p = Path(path)
    with MclgWriter(p, result.t_start_host_us) as w:
        for r in result.records:
            w.write(r.source, r.t_host_us, r.payload)
    return p


def write_truth(result: SimResult, path: str | Path) -> Path:
    """Write the ground-truth sidecar (compressed ``.npz``)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **result.truth)
    return p


def write_session(result: SimResult, base: str | Path) -> tuple[Path, Path]:
    """``<base>.mclg`` + ``<base>_truth.npz`` (a ``.mclg`` suffix on ``base`` is accepted)."""
    b = Path(base)
    if b.suffix == LOG_SUFFIX:
        b = b.with_suffix("")
    return write_log(result, b.with_name(b.name + LOG_SUFFIX)), write_truth(
        result, b.with_name(b.name + TRUTH_SUFFIX)
    )


def load_truth(path: str | Path) -> dict[str, Any]:
    """Read a ground-truth sidecar; ``meta`` is decoded from JSON."""
    with np.load(Path(path), allow_pickle=False) as z:
        out = {k: z[k] for k in z.files}
    out["meta"] = json.loads(str(out.pop("meta_json")))
    return out


def iter_realtime(
    records: Iterable[MclgRecord],
    speed: float = 1.0,
    pace: bool = True,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> Iterator[tuple[float, MclgRecord]]:
    """Yield ``(t_rel_s, record)`` in arrival order; with ``pace`` the generator sleeps so that
    each record is yielded at its (scaled) real time after the first one."""
    t_first: int | None = None
    wall0 = clock()
    for r in records:
        if t_first is None:
            t_first = r.t_host_us
        t_rel = (r.t_host_us - t_first) / US_PER_S / speed
        if pace:
            wait = wall0 + t_rel - clock()
            if wait > 0:
                sleep(wait)
        yield t_rel, r
