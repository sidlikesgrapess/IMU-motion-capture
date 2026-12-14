"""Host solver pipeline (SPEC 9.2, 9.9).

ingest -> calibration -> drift -> FK -> contacts -> root KF -> chain::

    pipe = Pipeline(cfg)                     # or Pipeline(cfg, calib) / pipeline.calibration_file
    pipe.feed(source, t_host_us, payload)    # every record, live or from a log (SPEC 5.7 sources)
    frame = pipe.tick(t_us)                  # on the 100 Hz grid -> PoseFrame | None

    for frame in run_log("session.mclg", cfg): ...     # deterministic replay (M4)

Timing
------
Every tick evaluates all sources at ``t_eval = t_tick - latency`` (``solver.yaml latency_ms``) by
interpolation in the ingest ring buffers (SPEC 9.2); ``PoseFrame.t_us`` is ``t_eval``, the instant
the pose describes (``stats["t_tick_us"]`` is the tick).  Fixed firmware timing facts
(``docs/notes/firmware.md``): node stamps are already the physical sample instant (the node removes
the 2 ms DLPF group delay), the quaternion is the value at the instant, while ``acc``/``gyr`` are
means over the 10 ms ending at it, i.e. centred ``pipeline.imu_vector_delay_ms`` (4 ms) earlier;
they are therefore read at ``t_eval + 4 ms``.  Phone poses carry the AR capture time;
``pipeline.phone_time_offset_ms`` can add a known capture->timestamp delay.  The solver latency
(40 ms) also gives the contact / flight detectors a short look-ahead into data that has already
arrived, which is what makes take-off and landing times accurate.  Replay ticks are derived from
the log's arrival stamps only, so the same log always yields bit-identical frames.

Calibration
-----------
* supplied (``Pipeline(cfg, calib)``), or loaded from ``pipeline.calibration_file``;
* online (``pipeline.online_calibration``): every ``calib_pose`` event (log source 3) cuts its
  window out of the ring buffers into a :class:`~mocap.calibration.PoseCapture`; at the next tick
  :func:`~mocap.calibration.solve_calibration` runs over all captures so far and the result is
  adopted if any node calibrated (so N, B, N, C, N refines it five times).  Adopting a calibration
  resets drift, contacts and the root KF (root from the phone if usable, else the N-pose root).
* before any calibration, frames are produced with the **identity** calibration (raw node
  orientations, nominal root, no contacts) and ``stats["calibrated"] = 0`` when
  ``pipeline.pre_calibration_output`` is true, else ``tick`` returns ``None``.  ``tick`` also
  returns ``None`` while nothing at all has been received yet.

Phones
------
Every enabled phone of ``network.yaml`` with a calibration is used for root position (KF update A;
role ``root_yaw`` preferred, the others with ``secondary_phone_sigma_factor``) and yaw anchoring
(drift), 0, 1 or 2 of them.  An AR world reset (``phone_world_reset`` from ingest, a new world
epoch in the phone buffer) makes that phone unusable until it is **re-aligned**: while it tracks
NORMAL, the AR->W yaw and translation that make its mount segment agree with the current solved
pose (IMU orientation + drift, KF root + FK) are averaged over ``pipeline.realign_window_s`` and
replace the calibration's alignment.  No re-calibration is needed; the solved pose simply
continues.  A supplied calibration is assumed to belong to the same AR sessions (epoch 0) unless
``pipeline.realign_on_start`` is set.

Missing data
------------
``valid[i]`` = node ``i`` has a fresh sample at ``t_eval`` and a successful calibration; missing
segments inherit their parent's orientation (``skeleton.fill_missing``).  Drift edges and contact
features of missing nodes are frozen / fall back (shin for foot), the KF falls back to the chest
acceleration.  A receiver re-lock is handled by ingest (buffers re-based, parked samples
re-stamped); the solver just sees a short gap.  If no node is valid, the last pose is held and the
KF is frozen (``valid`` all False).

Stats (``PoseFrame.stats``) keys are documented in ``docs/solver.md``.
"""

from __future__ import annotations

import copy
import dataclasses
import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from . import math3d
from .buffers import PhoneEval
from .calibration import (
    CALIB_EVENT,
    Calibration,
    CalibrationError,
    PhoneCalibration,
    PhoneWindow,
    PoseCapture,
    phone_device_quat,
    solve_calibration,
    validate_calib_event,
)
from .chain import ChainSolver, merge_corrections
from .config import US_PER_MS, US_PER_S, Config, PhoneConfig
from .contacts import ContactDetector, ContactState, FootFeatures, window_features
from .drift import ChainCorrection, DriftEstimator, PhoneYaw, left_yaw
from .ingest import KIND_PHONE_WORLD_RESET, KIND_RX_RELOCK, Ingest, IngestEvent
from .logfmt import MclgRecord, iter_records
from .protocol import (
    SAMPLE_FLAG_AT_REST,
    TRACKING_LIMITED,
    TRACKING_NORMAL,
)
from .root_kf import RootKF
from .skeleton import (
    BONE,
    BONE_PARENTS,
    END_SITE_PARENT,
    N_BONES,
    N_POINTS,
    SEG,
    SEGMENT_ORIGIN_BONE,
    SEGMENT_PARENT,
    Skeleton,
    fill_missing,
)
from .types import N_SEG, SEGMENTS, PoseFrame

FloatArray = NDArray[np.float64]

ROLE_ORDER: tuple[str, ...] = ("root_yaw", "face_head", "aux")  #: phone preference
SIDES: tuple[str, str] = ("L", "R")
FOOT_SEGS: tuple[int, int] = (SEG["L_foot"], SEG["R_foot"])
SHIN_SEGS: tuple[int, int] = (SEG["L_shin"], SEG["R_shin"])
THIGH_SEGS: tuple[int, int] = (SEG["L_thigh"], SEG["R_thigh"])
HEEL, BALL = 0, 1  #: rows of Skeleton.foot_points_local (heel, ball, toe)
PELVIS = SEG["pelvis"]
CHEST = SEG["chest"]
IMU_SAMPLE_PERIOD_US: int = 10_000  #: node sample grid (SPEC 5.1)
LATERAL_AXIS: FloatArray = np.array([1.0, 0.0, 0.0])  #: segment +X: foot/shin pitch axis
#: Nodes whose acc/gyr are re-read at the centre of their averaging interval (KF acceleration,
#: stance-leg rates of the zero-velocity update).
TIMING_CRITICAL_NODES: frozenset[int] = frozenset(
    {PELVIS, CHEST, *THIGH_SEGS, *SHIN_SEGS, *FOOT_SEGS}
)


_BONE_PARENT_IDX: NDArray[np.int64] = np.array(BONE_PARENTS[1:], dtype=np.int64)
_END_PARENT_IDX: NDArray[np.int64] = np.array(END_SITE_PARENT, dtype=np.int64)


def fk_relative(skel: Skeleton, seg_quat: FloatArray) -> FloatArray:
    """``skel.fk(0, seg_quat)`` for one frame, with the bone rotations vectorised (same
    arithmetic, same summation order, so the result equals :meth:`Skeleton.fk` exactly)."""
    qb = skel.bone_quats(seg_quat)
    vecs = math3d.quat_rotate(qb[_BONE_PARENT_IDX], skel.offsets[1:])
    ends = math3d.quat_rotate(qb[_END_PARENT_IDX], skel.end_offsets)
    pos = np.zeros((N_POINTS, 3))
    for b in range(1, N_BONES):
        pos[b] = pos[BONE_PARENTS[b]] + vecs[b - 1]
    for e, p in enumerate(END_SITE_PARENT):
        pos[N_BONES + e] = pos[p] + ends[e]
    return pos


@dataclass
class _PhoneRuntime:
    """Per-phone state of the pipeline."""

    cfg: PhoneConfig
    rank: int
    epoch: int | None = None  #: AR world epoch the current alignment applies to
    realign_epoch: int | None = None
    realign_yaw: list[float] = field(default_factory=list)
    realign_p_w: list[FloatArray] = field(default_factory=list)
    realign_p_ar: list[FloatArray] = field(default_factory=list)
    n_realigns: int = 0


@dataclass
class _PhoneTick:
    """What one phone contributes to the current tick."""

    rt: _PhoneRuntime
    ev: PhoneEval | None
    calib: PhoneCalibration | None
    tracking: int
    aligned: bool
    origin_w: FloatArray | None = None
    q_seg: FloatArray | None = None

    @property
    def device(self) -> int:
        return self.rt.cfg.device

    @property
    def segment(self) -> int:
        return self.rt.cfg.mount_index


class Pipeline:
    """The solver (see module docstring).  API binding per SPEC 9.9."""

    def __init__(self, cfg: Config, calib: Calibration | None = None) -> None:
        self.cfg = cfg
        s = cfg.solver
        self._pc = s.pipeline
        self.ingest = Ingest(cfg)
        self.ingest.add_handler(self._on_event)
        self.skeleton = Skeleton.from_config(cfg.body)
        self.dt = 1.0 / s.tick_hz
        self._latency_us = s.latency_us
        self._vec_delay_us = round(self._pc.imu_vector_delay_ms * US_PER_MS)
        self._phone_offset_us = round(self._pc.phone_time_offset_ms * US_PER_MS)
        self._node_hold_us = round(self._pc.node_hold_ms * US_PER_MS)
        self._last_node_q = math3d.quat_identity((N_SEG,))
        self._last_node_t: list[int | None] = [None] * N_SEG
        self._window_half_us = round(0.5 * s.contacts.window_ms * US_PER_MS)
        self._flight_min_us = round(s.contacts.flight_min_ms * US_PER_MS)
        self._flight_need = max(
            1, math.ceil(s.contacts.flight_min_ms * US_PER_MS / IMU_SAMPLE_PERIOD_US)
        )
        self._flight_thr = s.root_kf.flight_acc_g * s.root_kf.gravity_ms2
        self._g = s.root_kf.gravity_ms2
        self._g_vec = np.array([0.0, 0.0, self._g])
        self._enabled_nodes = np.array([n.enabled for n in cfg.nodes.nodes], dtype=bool)
        self.drift = DriftEstimator(s.drift, self.dt)
        self.contacts = ContactDetector(s.contacts, self.dt)
        self.kf = RootKF(s.root_kf, self.dt, s.tick_hz)
        self.chain = ChainSolver(s.chain)
        self._foot_local = [self.skeleton.foot_points_local(side) for side in SIDES]
        phones = [p for p in cfg.network.phones if p.enabled]
        phones.sort(
            key=lambda p: ROLE_ORDER.index(p.role) if p.role in ROLE_ORDER else len(ROLE_ORDER)
        )
        self._phones = [_PhoneRuntime(p, k) for k, p in enumerate(phones)]
        # calibration state
        self.calibration: Calibration | None = None
        self._captures: list[PoseCapture] = []
        self._calib_dirty = False
        self.n_calibrations = 0
        self._h = math3d.quat_identity((N_SEG,))
        self._q_off = math3d.quat_identity((N_SEG,))
        self._ok = np.zeros(N_SEG, dtype=bool)
        # runtime state
        self._kf_needs_init = True
        self._chain_corr: ChainCorrection | None = None
        self._ff_time_s = 0.0
        self._flight = False
        self._last_frame: PoseFrame | None = None
        self._n_ticks = 0
        self._cached_stats: dict[str, float] = {}
        self.event_counts: dict[str, int] = {}
        if calib is None and self._pc.calibration_file:
            path = Path(self._pc.calibration_file)
            if not path.is_absolute() and cfg.config_dir is not None:
                path = Path(cfg.config_dir) / path
            calib = Calibration.load(path)
        if calib is not None:
            self._adopt(copy.deepcopy(calib), online=False)

    # ================================================================================ input
    def feed(self, source: int, t_host_us: int, payload: bytes) -> None:
        """One record (sources of SPEC 5.7) with its host arrival time."""
        self.ingest.feed(source, t_host_us, payload)

    def feed_fsr(self, side: int, t_us: int, stance_prob: float) -> None:
        """Insole pressure hook (``contacts.fsr_hook``): stance probability of foot ``side``."""
        self.contacts.feed_fsr(side, t_us, stance_prob)

    def _on_event(self, ev: IngestEvent) -> None:
        self.event_counts[ev.kind] = self.event_counts.get(ev.kind, 0) + 1
        if ev.kind == CALIB_EVENT and self._pc.online_calibration:
            try:
                cev = validate_calib_event({"event": ev.kind, **ev.data})
            except CalibrationError:
                return
            self._captures.append(self._capture(cev.pose, cev.t0_us, cev.t1_us, cev.index))
            self._calib_dirty = True

    def _capture(self, pose: str, t0: int, t1: int, index: int) -> PoseCapture:
        margin = round(self.cfg.solver.calibration.window_margin_s * US_PER_S)
        a, b = t0 + margin, t1 - margin
        if b <= a:
            a, b = t0, t1
        cap = PoseCapture(pose, a, b, {}, index=index)
        for node, buf in sorted(self.ingest.imu_buffers.items()):
            w = buf.window(a, b)
            if len(w):
                cap.quats[node] = w.q
                cap.times[node] = w.t_us
                cap.gyros[node] = w.gyr
        for dev, pbuf in sorted(self.ingest.phone_buffers.items()):
            pw = pbuf.window(a, b)
            if len(pw):
                cap.phones[dev] = PhoneWindow(
                    dev,
                    pw.t_us,
                    pw.pos,
                    phone_device_quat(pw.quat),
                    pw.tracking_state.astype(np.int64),
                    pw.seq,
                )
        return cap

    # ========================================================================== calibration
    @property
    def calibrated(self) -> bool:
        return self.calibration is not None

    def _adopt(self, cal: Calibration, online: bool) -> None:
        self.calibration = cal
        self._h = np.asarray(cal.h, dtype=np.float64)
        self._q_off = np.asarray(cal.q_off, dtype=np.float64)
        self._ok = np.asarray(cal.valid, dtype=bool) & self._enabled_nodes
        for rt in self._phones:
            rt.realign_yaw.clear()
            rt.realign_p_w.clear()
            rt.realign_p_ar.clear()
            rt.realign_epoch = None
            pc = cal.phones.get(rt.cfg.device)
            if pc is None or not pc.ok:
                rt.epoch = None
            elif online:
                buf = self.ingest.phone_buffer(rt.cfg.device)
                rt.epoch = buf.sample_at(pc.t_calib_us).epoch if buf is not None else None
            else:
                rt.epoch = None if self._pc.realign_on_start else 0
        self.drift.reset()
        self.chain.reset()
        self._chain_corr = None
        self._kf_needs_init = True
        self.n_calibrations += 1

    def _maybe_solve(self) -> None:
        if not self._calib_dirty:
            return
        self._calib_dirty = False
        try:
            cal = solve_calibration(self._captures, self.cfg, self.skeleton)
        except CalibrationError:
            return
        if cal.valid.any():
            self._adopt(cal, online=True)

    # ================================================================================= tick
    def tick(self, t_us: int) -> PoseFrame | None:
        """Solve the pose for host tick ``t_us`` (evaluated at ``t_us - latency``)."""
        self._n_ticks += 1
        t_eval = int(t_us) - self._latency_us
        self._maybe_solve()
        q_s, acc, gyr, flags, fresh, held = self._eval_nodes(t_eval)
        phones = self._eval_phones(t_eval)
        if (
            not fresh.any()
            and self._last_frame is None
            and not any(p.ev is not None for p in phones)
        ):
            return None
        if self.calibration is None:
            if not self._pc.pre_calibration_output:
                return None
            frame = self._uncalibrated_frame(int(t_us), t_eval, q_s, fresh, held, phones)
        else:
            frame = self._solve(int(t_us), t_eval, q_s, acc, gyr, flags, fresh, held, phones)
        self._last_frame = frame
        return frame

    # --------------------------------------------------------------------------- evaluation
    def _eval_nodes(
        self, t_eval: int
    ) -> tuple[
        FloatArray, FloatArray, FloatArray, NDArray[np.int64], NDArray[np.bool_], NDArray[np.bool_]
    ]:
        """Node values at ``t_eval``: ``(q_s, acc, gyr, flags, fresh, held)``.  ``held``: no fresh
        sample, but the last orientation is younger than ``node_hold_ms`` and is reused."""
        q_s = math3d.quat_identity((N_SEG,))
        acc = np.zeros((N_SEG, 3))
        gyr = np.zeros((N_SEG, 3))
        flags = np.zeros(N_SEG, dtype=np.int64)
        fresh = np.zeros(N_SEG, dtype=bool)
        held = np.zeros(N_SEG, dtype=bool)
        for i in range(N_SEG):
            if not self._enabled_nodes[i]:
                continue
            buf = self.ingest.imu_buffer(i)
            if buf is None:
                continue
            ev = buf.sample_at(t_eval)
            if not ev.valid:
                last_t = self._last_node_t[i]
                if last_t is not None and 0 <= t_eval - last_t <= self._node_hold_us:
                    q_s[i] = self._last_node_q[i]
                    held[i] = True
                continue
            q_s[i] = ev.q
            flags[i] = ev.flags
            fresh[i] = True
            self._last_node_q[i] = ev.q
            self._last_node_t[i] = t_eval
            # acc/gyr are interval means centred imu_vector_delay earlier than their stamp; the
            # re-evaluation matters for the KF acceleration and the leg rates (ZUPT) only
            src = ev
            if self._vec_delay_us and i in TIMING_CRITICAL_NODES:
                ev_v = buf.sample_at(t_eval + self._vec_delay_us)
                if ev_v.valid:
                    src = ev_v
            acc[i] = src.acc
            gyr[i] = src.gyr
        return q_s, acc, gyr, flags, fresh, held

    def _eval_phones(self, t_eval: int) -> list[_PhoneTick]:
        out = []
        cal = self.calibration
        for rt in self._phones:
            buf = self.ingest.phone_buffer(rt.cfg.device)
            ev = buf.sample_at(t_eval + self._phone_offset_us) if buf is not None else None
            pc = cal.phones.get(rt.cfg.device) if cal is not None else None
            if pc is not None and not pc.ok:
                pc = None
            tracking = ev.tracking_state if ev is not None and ev.valid else 0
            aligned = (
                pc is not None and ev is not None and rt.epoch is not None and ev.epoch == rt.epoch
            )
            pt = _PhoneTick(rt, ev, pc, tracking, aligned)
            if aligned and tracking >= TRACKING_LIMITED and pc is not None and ev is not None:
                pt.origin_w, pt.q_seg = pc.segment_pose(ev.pos, ev.quat)
            out.append(pt)
        return out

    def _blendshapes(self, phones: list[_PhoneTick]) -> FloatArray | None:
        for p in sorted(phones, key=lambda p: p.rt.cfg.role != "face_head"):
            if p.ev is not None and p.ev.valid and p.ev.blendshapes is not None:
                return np.asarray(p.ev.blendshapes, dtype=np.float64)
        return self.ingest.face_blendshapes()

    # -------------------------------------------------------------------- uncalibrated
    def _uncalibrated_frame(
        self,
        t_tick: int,
        t_eval: int,
        q_s: FloatArray,
        fresh: NDArray[np.bool_],
        held: NDArray[np.bool_],
        phones: list[_PhoneTick],
    ) -> PoseFrame:
        stats = self._common_stats(t_tick, phones)
        stats["calibrated"] = 0.0
        stats["n_valid"] = float(fresh.sum())
        return PoseFrame(
            t_us=t_eval,
            root_pos=self.skeleton.nominal_root_pos,
            seg_quat=fill_missing(q_s, fresh | held),
            valid=fresh.copy(),
            contacts=np.zeros(2),
            blendshapes=self._blendshapes(phones),
            stats=stats,
        )

    # --------------------------------------------------------------------------- the solver
    def _solve(
        self,
        t_tick: int,
        t_eval: int,
        q_s: FloatArray,
        acc: FloatArray,
        gyr: FloatArray,
        flags: NDArray[np.int64],
        fresh: NDArray[np.bool_],
        held: NDArray[np.bool_],
        phones: list[_PhoneTick],
    ) -> PoseFrame:
        valid = fresh & self._ok
        have = (fresh | held) & self._ok  # orientation known (fresh or briefly held)
        if not valid.any() and self._last_frame is not None:
            return self._hold_frame(t_tick, t_eval, phones)
        # ---- orientations: calibration, drift, missing segments
        q_sw0 = math3d.quat_multiply(self._h, q_s)  # sensor -> W without drift
        q0 = math3d.quat_multiply(q_sw0, self._q_off)
        omega0 = math3d.quat_rotate(q_sw0, gyr)
        at_rest = (flags & SAMPLE_FLAG_AT_REST) != 0
        yaw_meas = [
            PhoneYaw(
                p.device,
                p.segment,
                p.q_seg,
                p.tracking >= self.cfg.solver.drift.phone_min_tracking_state,
            )
            for p in phones
            if p.q_seg is not None
        ]
        delta = self.drift.update(q0, omega0, valid, at_rest, yaw_meas, self._chain_corr)
        self._chain_corr = None
        q_seg = fill_missing(math3d.quat_normalize(math3d.quat_multiply(delta, q0)), have)
        omega = self._fill_vectors(math3d.quat_rotate(delta, omega0), valid)
        # a leg whose orientations are not all fresh (transient gap) neither pins nor updates;
        # a missing thigh/shin node (inherits its parent: straight knee) never pins - its foot
        # position is off by the knee bend.  A missing pelvis/foot node only costs a few cm.
        leg_fresh = [
            bool(valid[THIGH_SEGS[k]] and valid[SHIN_SEGS[k]])
            and all(valid[s] or not self._ok[s] for s in (PELVIS, FOOT_SEGS[k]))
            for k in range(2)
        ]
        pos_rel = fk_relative(self.skeleton, q_seg)
        # a missing foot node inherits the shin (toes down); its contact points use a flat foot
        q_feet = [
            q_seg[s] if self._ok[s] else math3d.quat_from_yaw(left_yaw(q_seg[s])) for s in FOOT_SEGS
        ]
        feet_pts = [
            pos_rel[BONE[f"{side}_foot"]] + math3d.quat_rotate(q_feet[k], self._foot_local[k])
            for k, side in enumerate(SIDES)
        ]
        # ---- KF initialisation after a (re)calibration
        if self._kf_needs_init:
            self._init_kf(phones, pos_rel)
        # ---- predict
        a_src, a_s, q_src = self._accel_source(valid, acc, q_sw0, delta)
        flight = self._detect_flight(t_eval, a_src, a_s)
        a_w = None if a_s is None or q_src is None else math3d.quat_rotate(q_src, a_s) - self._g_vec
        self.kf.predict(a_w, flight)
        # ---- contacts
        feats = self._foot_features(t_eval, valid, feet_pts, pos_rel, omega)
        cs = self.contacts.update(t_eval, feats, flight)
        # ---- stance pinning + ZUPT
        phone_recent = self.kf.t_since_phone_s <= self.cfg.solver.root_kf.phone_ground_max_age_s
        for k in range(2):
            if not cs.stance[k]:
                self.kf.release_pin(k)
                self.chain.restart(k)
                continue
            if not leg_fresh[k]:
                self.chain.restart(k)
                continue
            pin_rel = feet_pts[k][cs.pin[k]]
            if cs.onset[k] or cs.switched[k] or self.kf.pins[k] is None:
                self.kf.place_pin(
                    k,
                    pin_rel,
                    int(cs.pin[k]),
                    bool(cs.onset[k] or self.kf.pins[k] is None),
                    phone_recent,
                )
                self.chain.restart(k)
            terms = self._pin_velocity_terms(k, pos_rel, omega, pin_rel)
            budget = float(np.sum(np.linalg.norm(terms, axis=1)))
            self.kf.update_stance(k, pin_rel, terms.sum(axis=0), budget)
        # ---- phone root updates (update A)
        accepted: dict[int, bool] = {}
        n_used = 0
        for p in phones:
            if p.origin_w is None:
                continue
            sigma = self.cfg.solver.root_kf.phone_sigma_m
            if p.tracking == TRACKING_LIMITED:
                sigma *= self.cfg.solver.root_kf.phone_limited_inflation
            if n_used > 0:
                sigma *= self.cfg.solver.root_kf.secondary_phone_sigma_factor
            z = p.origin_w - pos_rel[SEGMENT_ORIGIN_BONE[p.segment]]
            accepted[p.device] = self.kf.update_phone(z, sigma, f"phone{p.device}")
            n_used += 1
        # ---- realignment of phones whose AR world was reset
        for p in phones:
            self._realign(p, q_seg, pos_rel, valid)
        # ---- chain consistency -> drift (next tick)
        self._chain_corr = self._chain(phones, accepted, cs, pos_rel, feet_pts)
        stats = self._common_stats(t_tick, phones)
        self._solver_stats(stats, valid, cs, phones, accepted, flight)
        for k, side in enumerate(SIDES):
            stats[f"contact_gyro_rms_{side}"] = feats[k].gyro_rms
            stats[f"contact_acc_dev_{side}"] = feats[k].acc_dev_rms
            stats[f"contact_height_{side}"] = feats[k].height_m
            stats[f"contact_heel_ball_{side}"] = feats[k].heel_minus_ball_m
            stats[f"contact_gyro_roll_free_{side}"] = feats[k].gyro_roll_free_rms
            stats[f"contact_speed_{side}"] = feats[k].speed_ms
        return PoseFrame(
            t_us=t_eval,
            root_pos=self.kf.pos,
            seg_quat=q_seg,
            valid=valid,
            contacts=cs.prob,
            blendshapes=self._blendshapes(phones),
            stats=stats,
        )

    def _hold_frame(self, t_tick: int, t_eval: int, phones: list[_PhoneTick]) -> PoseFrame:
        last = self._last_frame
        assert last is not None
        stats = self._common_stats(t_tick, phones)
        stats["calibrated"] = 1.0 if self.calibration is not None else 0.0
        stats["n_valid"] = 0.0
        stats["held"] = 1.0
        return PoseFrame(
            t_us=t_eval,
            root_pos=last.root_pos.copy(),
            seg_quat=last.seg_quat.copy(),
            valid=np.zeros(N_SEG, dtype=bool),
            contacts=last.contacts.copy(),
            blendshapes=self._blendshapes(phones),
            stats=stats,
        )

    @staticmethod
    def _fill_vectors(v: FloatArray, valid: NDArray[np.bool_]) -> FloatArray:
        """Missing segments take their parent's vector (like ``fill_missing``)."""
        out = np.array(v, copy=True)
        if not valid[PELVIS]:
            out[PELVIS] = out[CHEST] if valid[CHEST] else 0.0
        for s in range(1, N_SEG):
            if not valid[s]:
                out[s] = out[SEGMENT_PARENT[s]]
        return out

    def _init_kf(self, phones: list[_PhoneTick], pos_rel: FloatArray) -> None:
        root = self.skeleton.nominal_root_pos
        for p in phones:
            if p.origin_w is not None and p.tracking >= TRACKING_NORMAL:
                root = p.origin_w - pos_rel[SEGMENT_ORIGIN_BONE[p.segment]]
                break
        self.kf.reset(root, ground_z=0.0)
        self.contacts.reset(stance=True)
        self.chain.reset()
        self._flight = False
        self._ff_time_s = 0.0
        self._kf_needs_init = False

    @staticmethod
    def _accel_source(
        valid: NDArray[np.bool_], acc: FloatArray, q_sw0: FloatArray, delta: FloatArray
    ) -> tuple[int | None, FloatArray | None, FloatArray | None]:
        """Node used for the KF acceleration (pelvis, else chest), its specific force (already
        read at the centre of its averaging interval) and its sensor->W orientation."""
        for node in (PELVIS, CHEST):
            if valid[node]:
                q = math3d.quat_multiply(delta[node], q_sw0[node])
                return node, np.asarray(acc[node], dtype=np.float64), q
        return None, None, None

    def _detect_flight(self, t_eval: int, node: int | None, a_s: FloatArray | None) -> bool:
        """Pelvis free fall: ``|a_s| < flight_acc_g g`` for ``flight_min_ms``, counted as the run
        of consecutive free-fall samples through the evaluation instant, i.e. including samples
        that already arrived after it (look-ahead within the solver latency)."""
        if node is None or a_s is None:
            self._flight = False
            return False
        ff_now = float(np.linalg.norm(a_s)) < self._flight_thr
        if not ff_now:
            self._flight = False
            return False
        if self._flight:
            return True
        buf = self.ingest.imu_buffer(node)
        if buf is None:
            return False
        t_c = t_eval + self._vec_delay_us
        w = buf.window(t_c - self._flight_min_us, t_c + self._flight_min_us)
        if len(w) == 0:
            return False
        low = np.linalg.norm(w.acc, axis=1) < self._flight_thr
        k = int(np.searchsorted(w.t_us, t_c, side="right"))  # samples <= t_c: [0, k)
        before = 0
        while before < k and low[k - 1 - before]:
            before += 1
        after = 0
        while k + after < len(low) and low[k + after]:
            after += 1
        self._flight = before + after >= self._flight_need
        return self._flight

    def _foot_features(
        self,
        t_eval: int,
        valid: NDArray[np.bool_],
        feet_pts: list[FloatArray],
        pos_rel: FloatArray,
        omega: FloatArray,
    ) -> tuple[FootFeatures, FootFeatures]:
        c = self.cfg.solver.contacts
        t_c = t_eval + self._vec_delay_us
        v_root = self.kf.vel
        out = []
        for k in range(2):
            pts = feet_pts[k]
            z_low = float(self.kf.x[2] + min(pts[HEEL, 2], pts[BALL, 2])) - self.kf.ground_z
            dz = float(pts[HEEL, 2] - pts[BALL, 2])
            speed = min(
                float(np.linalg.norm(v_root + self._pin_velocity(k, pos_rel, omega, pts[i])))
                for i in (HEEL, BALL)
            )
            if not (self._ok[THIGH_SEGS[k]] and self._ok[SHIN_SEGS[k]]):
                z_low = speed = math.nan  # leg kinematics unknown: inertial features only
            node = (
                FOOT_SEGS[k]
                if valid[FOOT_SEGS[k]]
                else (SHIN_SEGS[k] if c.fallback_to_shin and valid[SHIN_SEGS[k]] else None)
            )
            g_rms = a_rms = g_free = math.nan
            if node is not None:
                buf = self.ingest.imu_buffer(node)
                if buf is not None:
                    w = buf.window(t_c - self._window_half_us, t_c + self._window_half_us)
                    g_rms, a_rms = window_features(w.gyr, w.acc, self._g)
                    # segment lateral (pitch) axis in sensor coordinates: since
                    # q_seg = h q_s q_off, q_off maps segment-frame vectors to the sensor frame
                    lat = math3d.quat_rotate(self._q_off[node], LATERAL_AXIS)
                    free = w.gyr - np.outer(w.gyr @ lat, lat)
                    g_free, _ = window_features(free, w.acc, self._g)
            out.append(
                FootFeatures(
                    g_rms,
                    a_rms,
                    z_low,
                    dz,
                    node == SHIN_SEGS[k],
                    gyro_roll_free_rms=g_free,
                    speed_ms=speed,
                )
            )
        return out[0], out[1]

    @staticmethod
    def _pin_velocity_terms(
        side: int, pos_rel: FloatArray, omega: FloatArray, pin_rel: FloatArray
    ) -> FloatArray:
        """``(4, 3)`` contributions ``omega_b x r_b`` of pelvis, thigh, shin and foot to the
        velocity of a foot point relative to the root."""
        s = SIDES[side]
        hip = pos_rel[BONE[f"{s}_thigh"]]
        knee = pos_rel[BONE[f"{s}_shin"]]
        ankle = pos_rel[BONE[f"{s}_foot"]]
        segs = np.array([PELVIS, THIGH_SEGS[side], SHIN_SEGS[side], FOOT_SEGS[side]])
        levers = np.stack([hip, knee - hip, ankle - knee, pin_rel - ankle])
        return math3d.cross(omega[segs], levers)

    @classmethod
    def _pin_velocity(
        cls, side: int, pos_rel: FloatArray, omega: FloatArray, pin_rel: FloatArray
    ) -> FloatArray:
        """Velocity of a foot point relative to the root from the segment angular rates."""
        return cls._pin_velocity_terms(side, pos_rel, omega, pin_rel).sum(axis=0)

    # ------------------------------------------------------------------------- re-alignment
    def _realign(
        self, p: _PhoneTick, q_seg: FloatArray, pos_rel: FloatArray, valid: NDArray[np.bool_]
    ) -> None:
        rt = p.rt
        pc = p.calib
        ev = p.ev
        if pc is None or ev is None or p.aligned or not ev.valid:
            return
        if p.tracking < TRACKING_NORMAL or not valid[p.segment]:
            return
        if rt.realign_epoch != ev.epoch:
            rt.realign_epoch = ev.epoch
            rt.realign_yaw.clear()
            rt.realign_p_w.clear()
            rt.realign_p_ar.clear()
        s = p.segment
        q_w_dev = math3d.quat_multiply(q_seg[s], pc.R_seg_phone)
        yaw = float(left_yaw(math3d.quat_multiply(q_w_dev, math3d.quat_conjugate(ev.quat))))
        p_w = (
            self.kf.pos
            + pos_rel[SEGMENT_ORIGIN_BONE[s]]
            + math3d.quat_rotate(q_seg[s], pc.p_seg_phone)
        )
        rt.realign_yaw.append(yaw)
        rt.realign_p_w.append(p_w)
        rt.realign_p_ar.append(np.asarray(ev.pos, dtype=np.float64))
        need = max(1, round(self._pc.realign_window_s / self.dt))
        if len(rt.realign_yaw) < need:
            return
        ys = np.asarray(rt.realign_yaw)
        yaw_m = math.atan2(float(np.mean(np.sin(ys))), float(np.mean(np.cos(ys))))
        q_yaw = math3d.quat_from_yaw(yaw_m)
        t_w = np.mean(
            np.asarray(rt.realign_p_w) - math3d.quat_rotate(q_yaw, np.asarray(rt.realign_p_ar)),
            axis=0,
        )
        assert self.calibration is not None
        self.calibration.phones[rt.cfg.device] = dataclasses.replace(pc, q_W_AR=q_yaw, t_W_AR=t_w)
        rt.epoch = ev.epoch
        rt.n_realigns += 1
        rt.realign_yaw.clear()
        rt.realign_p_w.clear()
        rt.realign_p_ar.clear()

    # ------------------------------------------------------------------------------- chain
    def _chain(
        self,
        phones: list[_PhoneTick],
        accepted: dict[int, bool],
        cs: ContactState,
        pos_rel: FloatArray,
        feet_pts: list[FloatArray],
    ) -> ChainCorrection | None:
        if not self.cfg.solver.chain.enabled:
            return None
        anchor = next(
            (p for p in phones if p.origin_w is not None and p.tracking >= TRACKING_NORMAL), None
        )
        if (
            anchor is None
            or not accepted.get(anchor.device, False)
            or self.drift.root != anchor.segment
        ):
            return None
        assert anchor.origin_w is not None
        items = []
        for k in range(2):
            pin = self.kf.pins[k]
            if not cs.stance[k] or pin is None:
                continue
            corr = self.chain.solve(
                anchor.segment,
                anchor.origin_w,
                pos_rel,
                k,
                pin.pos,
                feet_pts[k][pin.point],
                float(cs.age_s[k]),
            )
            if corr is not None:
                items.append(corr)
        return merge_corrections(items)

    # ------------------------------------------------------------------------------- stats
    def _common_stats(self, t_tick: int, phones: list[_PhoneTick]) -> dict[str, float]:
        if self._n_ticks % self._pc.stats_period_ticks == 1 or not self._cached_stats:
            self._cached_stats = self._slow_stats()
        st = dict(self._cached_stats)
        st["t_tick_us"] = float(t_tick)
        st["latency_ms"] = float(self.cfg.solver.latency_ms)
        st["n_calibrations"] = float(self.n_calibrations)
        st["rx_relocks"] = float(self.event_counts.get(KIND_RX_RELOCK, 0))
        for p in phones:
            d = p.device
            st[f"phone{d}_tracking"] = float(p.tracking)
            st[f"phone{d}_aligned"] = 1.0 if p.aligned else 0.0
            st[f"phone{d}_realigns"] = float(p.rt.n_realigns)
        st["phone_world_resets"] = float(self.event_counts.get(KIND_PHONE_WORLD_RESET, 0))
        return st

    def _slow_stats(self) -> dict[str, float]:
        """Buffer / clock statistics (recomputed every ``stats_period_ticks``)."""
        st: dict[str, float] = {}
        losses, lats = [], []
        for i in range(N_SEG):
            buf = self.ingest.imu_buffer(i)
            if buf is None:
                st[f"loss_{SEGMENTS[i]}"] = math.nan
                st[f"lat_ms_{SEGMENTS[i]}"] = math.nan
                continue
            ss = buf.stats()
            st[f"loss_{SEGMENTS[i]}"] = ss.loss_fraction
            st[f"lat_ms_{SEGMENTS[i]}"] = ss.latency_ms_mean
            losses.append(ss.loss_fraction)
            if math.isfinite(ss.latency_ms_mean):
                lats.append(ss.latency_ms_mean)
        st["loss_mean"] = float(np.mean(losses)) if losses else math.nan
        st["loss_max"] = float(np.max(losses)) if losses else math.nan
        st["lat_ms_mean"] = float(np.mean(lats)) if lats else math.nan
        st["lat_ms_max"] = float(np.max(lats)) if lats else math.nan
        st["n_nodes_seen"] = float(len(losses))
        clk = self.ingest.rx_clock
        st["rx_ready"] = 1.0 if clk.ready else 0.0
        st["rx_drift_ppm"] = float(clk.drift_ppm) if clk.ready else math.nan
        st["rx_jitter_us"] = float(clk.jitter_us) if clk.ready else math.nan
        for dev, pclk in sorted(self.ingest.phone_clocks.items()):
            st[f"phone{dev}_clock_ready"] = 1.0 if pclk.ready else 0.0
            st[f"phone{dev}_drift_ppm"] = float(pclk.drift_ppm)
            st[f"phone{dev}_jitter_us"] = float(pclk.jitter_us)
            st[f"phone{dev}_rtt_min_us"] = float(pclk.rtt_min_us)
            pbuf = self.ingest.phone_buffer(dev)
            if pbuf is not None:
                ps = pbuf.stats()
                st[f"phone{dev}_rate_hz"] = ps.rate_hz
                st[f"phone{dev}_loss"] = ps.loss_fraction
                st[f"phone{dev}_lat_ms"] = ps.latency_ms_mean
        return st

    def _solver_stats(
        self,
        st: dict[str, float],
        valid: NDArray[np.bool_],
        cs: ContactState,
        phones: list[_PhoneTick],
        accepted: dict[int, bool],
        flight: bool,
    ) -> None:
        kf = self.kf
        st["calibrated"] = 1.0
        st["n_valid"] = float(valid.sum())
        st["kf_pos_sigma_m"] = kf.pos_sigma_m
        st["kf_vel_x"], st["kf_vel_y"], st["kf_vel_z"] = (float(v) for v in kf.vel)
        st["kf_t_since_phone_s"] = min(kf.t_since_phone_s, 1e6)
        st["ground_z_m"] = kf.ground_z
        st["flight"] = 1.0 if flight else 0.0
        st["n_flights"] = float(self.contacts.n_flights)
        for name, inn in kf.innov.items():
            st[f"kf_{name}_innov_m"] = inn.last_norm_m
            st[f"kf_{name}_innov_rms_m"] = inn.rms_m
            st[f"kf_{name}_nis_mean"] = inn.mean_nis
            st[f"kf_{name}_rejected"] = float(inn.n_rejected)
            st[f"kf_{name}_soft_gated"] = float(inn.n_soft_gated)
        for p in phones:
            st[f"phone{p.device}_used"] = 1.0 if accepted.get(p.device, False) else 0.0
        for k, side in enumerate(SIDES):
            st[f"stance_{side}"] = 1.0 if cs.stance[k] else 0.0
            st[f"pin_{side}"] = float(cs.pin[k])
        ds = self.drift.stats
        st["drift_anchor"] = float(ds.anchor)
        st["drift_hinge_updates"] = float(ds.n_hinge_updates)
        st["drift_phone_outliers"] = float(ds.n_phone_outliers)
        for dev, err in ds.phone_err_deg.items():
            st[f"drift_phone{dev}_err_deg"] = err
        for i in range(N_SEG):
            st[f"drift_yaw_deg_{SEGMENTS[i]}"] = math.degrees(float(self.drift.psi[i]))
        st["chain_active"] = 1.0 if self._chain_corr is not None else 0.0
        st["chain_residual_m"] = self.chain.last_residual_m


# ================================================================================ replay
def replay_records(pipe: Pipeline, records: Iterable[MclgRecord]) -> Iterator[PoseFrame]:
    """Feed ``records`` (arrival order) into ``pipe`` and tick on the 100 Hz grid of host time.

    Tick instants are multiples of the tick period derived only from the records' arrival stamps:
    every tick ``T`` with ``T < t_record`` runs before that record is fed (so a tick sees exactly
    the records that had arrived by then), and after the last record the remaining ticks up to
    ``t_last + latency`` run.  Same records -> same frames, bit for bit.
    """
    period = pipe.cfg.solver.tick_period_us
    next_tick: int | None = None
    t_last = 0
    for rec in records:
        t = int(rec.t_host_us)
        if next_tick is None:
            next_tick = (t // period + 1) * period
        while next_tick < t:
            frame = pipe.tick(next_tick)
            if frame is not None:
                yield frame
            next_tick += period
        pipe.feed(rec.source, t, rec.payload)
        t_last = max(t_last, t)
    if next_tick is None:
        return
    end = t_last + pipe.cfg.solver.latency_us
    while next_tick <= end:
        frame = pipe.tick(next_tick)
        if frame is not None:
            yield frame
        next_tick += period


def run_log(
    path: str | Path, cfg: Config, *, calib: Calibration | None = None
) -> Iterator[PoseFrame]:
    """Deterministic replay of a ``.mclg`` log through a fresh :class:`Pipeline` (SPEC 9.9, M4)."""
    pipe = Pipeline(cfg, calib)
    yield from replay_records(pipe, iter_records(path))
