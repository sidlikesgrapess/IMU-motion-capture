"""Sensor-to-segment and heading calibration (SPEC section 9.3).

Runtime model per node ``i`` (segment ``i``)::

    q_seg,i(t) = delta_i(t) (x) h_i (x) q_s,i(t) (x) q_off,i

``q_s`` is the node's fusion output (sensor -> Wi, Wi = Z-up with an arbitrary yaw), ``q_off`` the
sensor -> segment rotation, ``h`` the yaw rotation Wi -> W, ``delta`` the runtime yaw-drift
correction
(identity at calibration, from ``drift.py``).  :func:`apply` implements this formula.

Solver (:func:`solve_calibration`)
----------------------------------
1. **N-pose** (all segments aligned with W): robust average ``q_N`` of every node over the still
   window; ``q_off = (h (x) q_N)^-1``.
2. **Heading poses** (``solver.yaml`` ``calibration.heading.poses``, B "ski pose" and C "tiptoe"):
   ``Delta = q_X (x) q_N^-1`` (both in Wi).  Its rotation vector ``r`` must map to ``sign * (+X)``
   in W
   (sign per segment and pose from config), which fixes the yaw ``h``.  Of all heading captures that
   list the segment, the one with the largest horizontal rotation component is used if its rotation
   exceeds ``min_rotation_deg``; the N capture closest in time is paired with it.  Quality per node:
   rotation magnitude, tilt of the axis out of the horizontal plane, N-window spread, repeatability
   across N captures.
3. **Phones**: at the N capture the phone's AR-world pose is matched to the nominal mount
   (``network.yaml``: ``mount_segment``, ``R_seg_phone``, ``p_seg_phone``) on the N-pose skeleton
   standing at the origin facing -Y -> a yaw + translation AR(Z-up) -> W.  Optional refinements:
   ``R_seg_phone`` from the N->B rotation of the mount segment, ``p_seg_phone`` by a pivot fit over
   a "P" capture.
4. **Bone lengths** from ``body.yaml`` via :class:`mocap.skeleton.Skeleton`.

Inputs are :class:`PoseCapture` windows, built either in memory (:func:`captures_from_samples`
from ``ImuSample`` / ``PhoneSample`` streams and :class:`CalibPoseEvent` windows) or from a
``.mclg`` log containing ``calib_pose`` events (:func:`calibrate_from_log`).  The event schema and
the operator script are in ``docs/calibration.md``.

Phone orientation convention: ``protocol.phone_frame_to_phone_sample`` converts only the world side
of HCAP poses (Y-up -> Z-up), so ``PhoneSample.quat`` is already device -> AR world (Z-up) in the
**original device axes**, the axes ``R_seg_phone`` is written in (``network.yaml``).
:func:`phone_device_quat` is kept for API compatibility and is the identity (normalised copy).
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import math3d
from . import protocol as P  # noqa: N812
from .config import US_PER_S, Config, PhoneConfig
from .logfmt import MclgRecord, iter_records
from .skeleton import SEGMENT_ORIGIN_BONE, Skeleton
from .types import N_SEG, SEGMENTS, ImuSample, PhoneSample

FloatArray = NDArray[np.float64]

# ----------------------------------------------------------------------------- constants
POSE_N: str = "N"  #: N-pose (segments aligned with W)
POSE_B: str = "B"  #: ski pose (heading for torso, legs, arms)
POSE_C: str = "C"  #: tiptoe (heading for the feet)
POSE_P: str = "P"  #: optional pivot capture for the phone lever arm
CALIB_POSES: tuple[str, ...] = (POSE_N, POSE_B, POSE_C, POSE_P)
CALIB_EVENT: str = "calib_pose"
CALIB_EVENT_VERSION: int = 1
CALIB_FILE_VERSION: int = 1
Z_AXIS: FloatArray = np.array([0.0, 0.0, 1.0])
#: Bin width for the lower-envelope receiver-clock fit of :func:`estimate_rx_clock_map`.
RX_FIT_BIN_US: int = 1_000_000
#: Bin width for the min-RTT phone-clock fit of :func:`estimate_phone_clock_map`.
PHONE_FIT_BIN_S: float = 5.0
#: Minimum HPOG replies before the phone clock map is trusted (else arrival time is used).
PHONE_FIT_MIN_REPLIES: int = 3
#: ``ping_seq = device << 24 | counter`` (convention shared with ``timesync``/``io_phone``), so an
#: HPOG identifies its phone.
PING_SEQ_DEVICE_SHIFT: int = 24
#: A non-still heading window whose spread exceeds this multiple of the threshold is rejected.
NOT_STILL_REJECT_FACTOR: float = 3.0
#: Phone rotation refinement needs at least this much horizontal N->B rotation (deg).
REFINE_MIN_HORIZONTAL_DEG: float = 1.0


class CalibrationError(ValueError):
    """Calibration cannot be computed (e.g. no usable N-pose capture)."""


# =========================================================================== events
@dataclass(frozen=True)
class CalibPoseEvent:
    """One ``calib_pose`` window (host time, µs, inclusive)."""

    pose: str
    t0_us: int
    t1_us: int
    index: int = 0


def make_calib_event(pose: str, t0_us: int, t1_us: int, index: int = 0) -> dict[str, Any]:
    """Build a ``calib_pose`` event dict.  ``t0_us``/``t1_us`` are host time (µs) of the first and
    last sample instant of the still window; ``index`` counts captures within a session."""
    ev = {
        "event": CALIB_EVENT,
        "version": CALIB_EVENT_VERSION,
        "pose": pose,
        "t0_us": int(t0_us),
        "t1_us": int(t1_us),
        "index": int(index),
    }
    validate_calib_event(ev)
    return ev


def validate_calib_event(ev: Mapping[str, Any]) -> CalibPoseEvent:
    """Check a ``calib_pose`` event dict and convert it; raises :class:`CalibrationError`."""
    if ev.get("event") != CALIB_EVENT:
        raise CalibrationError(f"not a {CALIB_EVENT} event: {ev!r}")
    pose = ev.get("pose")
    if not isinstance(pose, str) or not pose:
        raise CalibrationError(f"calib_pose: bad pose {pose!r}")
    try:
        t0 = int(ev["t0_us"])
        t1 = int(ev["t1_us"])
    except (KeyError, TypeError, ValueError) as exc:
        raise CalibrationError(f"calib_pose: bad t0_us/t1_us in {ev!r}") from exc
    if t1 <= t0:
        raise CalibrationError(f"calib_pose: t1_us must be > t0_us ({t0} >= {t1})")
    version = ev.get("version", CALIB_EVENT_VERSION)
    if version != CALIB_EVENT_VERSION:
        raise CalibrationError(f"calib_pose: unsupported version {version}")
    return CalibPoseEvent(pose, t0, t1, int(ev.get("index", 0)))


def calib_events_from_records(records: Iterable[MclgRecord]) -> list[CalibPoseEvent]:
    """All ``calib_pose`` events of a record stream, in log order."""
    out = []
    for rec in records:
        if rec.source != P.SRC_EVENT:
            continue
        ev = rec.event
        if ev is not None and ev.get("event") == CALIB_EVENT:
            out.append(validate_calib_event(ev))
    return out


# =========================================================================== captures
@dataclass
class PhoneWindow:
    """Phone samples of one capture window (host time).

    ``quat`` is device -> AR world (Z-up) in the **original device axes** (see
    :func:`phone_device_quat`); ``pos`` is the device position in the AR world (Z-up).
    """

    device: int
    t_us: NDArray[np.int64]
    pos: FloatArray
    quat: FloatArray
    tracking_state: NDArray[np.int64]
    seq: NDArray[np.int64]


@dataclass
class PoseCapture:
    """Samples of one calibration pose window.

    ``quats[node] (n,4)`` sensor -> Wi, ``times[node] (n,)`` host µs, ``gyros[node] (n,3)`` rad/s
    (optional, used for the stillness test), ``phones[device]`` phone windows.
    """

    pose: str
    t0_us: int
    t1_us: int
    quats: dict[int, FloatArray]
    times: dict[int, NDArray[np.int64]] = field(default_factory=dict)
    gyros: dict[int, FloatArray] = field(default_factory=dict)
    phones: dict[int, PhoneWindow] = field(default_factory=dict)
    index: int = 0

    @property
    def t_mid_us(self) -> float:
        return 0.5 * (self.t0_us + self.t1_us)


def phone_device_quat(sample_quat: ArrayLike) -> FloatArray:
    """``PhoneSample.quat`` -> device -> AR(Z-up) in the original device axes.

    Since ``protocol.phone_frame_to_phone_sample`` converts only the world side (SPEC 9.1), the
    sample quaternion already has this meaning; this returns a normalised copy.  (Before that fix
    the protocol used ``C R C^T`` and this function compensated with ``q (x) q_c``.)
    """
    return math3d.quat_normalize(np.asarray(sample_quat, dtype=np.float64))


def captures_from_samples(
    events: Sequence[CalibPoseEvent],
    imu_samples: Iterable[ImuSample],
    phone_samples: Iterable[PhoneSample] = (),
    margin_s: float = 0.0,
) -> list[PoseCapture]:
    """Cut host-time ``ImuSample`` / ``PhoneSample`` streams into one :class:`PoseCapture` per
    event (window shrunk by ``margin_s`` at both ends; the full window is kept if that would
    empty it)."""
    by_node: dict[int, list[ImuSample]] = {}
    for s in imu_samples:
        by_node.setdefault(s.node_id, []).append(s)
    by_phone: dict[int, list[PhoneSample]] = {}
    for p in phone_samples:
        by_phone.setdefault(p.device, []).append(p)
    node_arrays = {
        n: (
            np.array([s.t_us for s in lst], dtype=np.int64),
            np.array([s.q for s in lst], dtype=np.float64),
            np.array([s.gyr for s in lst], dtype=np.float64),
        )
        for n, lst in by_node.items()
    }
    phone_arrays = {
        d: (
            np.array([p.t_us for p in lst], dtype=np.int64),
            np.array([p.pos for p in lst], dtype=np.float64),
            phone_device_quat(np.array([p.quat for p in lst], dtype=np.float64)),
            np.array([p.tracking_state for p in lst], dtype=np.int64),
            np.array([p.seq for p in lst], dtype=np.int64),
        )
        for d, lst in by_phone.items()
    }
    return captures_from_arrays(events, node_arrays, phone_arrays, margin_s)


def captures_from_arrays(
    events: Sequence[CalibPoseEvent],
    nodes: Mapping[int, tuple[NDArray[np.int64], FloatArray, FloatArray | None]],
    phones: Mapping[
        int, tuple[NDArray[np.int64], FloatArray, FloatArray, NDArray[np.int64], NDArray[np.int64]]
    ]
    | None = None,
    margin_s: float = 0.0,
) -> list[PoseCapture]:
    """Like :func:`captures_from_samples` but from arrays.

    ``nodes[id] = (t_us (n,), q (n,4), gyr (n,3) | None)``;
    ``phones[device] = (t_us, pos (n,3), quat_device (n,4), tracking_state, seq)`` with the
    quaternion
    already in original device axes.
    """
    margin = round(margin_s * US_PER_S)
    out: list[PoseCapture] = []
    for ev in events:
        t0, t1 = ev.t0_us + margin, ev.t1_us - margin
        if t1 <= t0:
            t0, t1 = ev.t0_us, ev.t1_us
        cap = PoseCapture(ev.pose, t0, t1, {}, index=ev.index)
        for n, (t, q, g) in nodes.items():
            sel = (t >= t0) & (t <= t1)
            if not np.any(sel):
                continue
            cap.quats[n] = np.asarray(q[sel], dtype=np.float64)
            cap.times[n] = np.asarray(t[sel], dtype=np.int64)
            if g is not None:
                cap.gyros[n] = np.asarray(g[sel], dtype=np.float64)
        for d, (t, pos, quat, trk, seq) in (phones or {}).items():
            sel = (t >= t0) & (t <= t1)
            if np.any(sel):
                cap.phones[d] = PhoneWindow(d, t[sel], pos[sel], quat[sel], trk[sel], seq[sel])
        out.append(cap)
    return out


# =========================================================================== results
@dataclass
class NodeCalibration:
    """Calibration of one node and its quality metrics (angles in degrees)."""

    node_id: int
    ok: bool
    q_off: FloatArray  # sensor -> segment
    h: FloatArray  # pure yaw, Wi -> W
    heading_pose: str | None = None
    rotation_deg: float = math.nan  # rotation magnitude in the heading pose
    axis_tilt_deg: float = math.nan  # heading-pose axis tilt out of the horizontal plane
    still_std_deg: float = math.nan  # RMS spread over the N window used
    gyro_mean_rads: float = math.nan  # mean |gyro| over the N window used
    n_repeat_deg: float = math.nan  # max angle between N captures (pose repeatability + drift)
    warnings: list[str] = field(default_factory=list)

    @property
    def segment(self) -> str:
        return SEGMENTS[self.node_id]


@dataclass
class PhoneCalibration:
    """AR world (Z-up) -> W alignment of one phone plus its (possibly refined) mount.

    ``p_W = R(q_W_AR) p_AR + t_W_AR``; ``q_W_device = q_W_AR (x) q_AR_device``;
    ``q_W_segment = q_W_device (x) R_seg_phone^-1``.
    """

    name: str
    device: int
    mount_segment: str
    ok: bool
    q_W_AR: FloatArray  # noqa: N815
    t_W_AR: FloatArray  # noqa: N815
    R_seg_phone: FloatArray
    p_seg_phone: FloatArray
    tilt_residual_deg: float = math.nan
    seq_at_calib: int = -1
    t_calib_us: int = 0
    rotation_refined: bool = False
    lever_refined: bool = False
    pivot_rms_m: float = math.nan
    warnings: list[str] = field(default_factory=list)

    @property
    def yaw_deg(self) -> float:
        return math.degrees(float(math3d.quat_yaw(self.q_W_AR)))

    def ar_to_world(
        self, pos_ar: ArrayLike, quat_ar_device: ArrayLike
    ) -> tuple[FloatArray, FloatArray]:
        """Device pose in the AR world (Z-up, original device axes) -> ``(p_W, q_W_device)``."""
        p = math3d.quat_rotate(self.q_W_AR, pos_ar) + self.t_W_AR
        q = math3d.quat_multiply(self.q_W_AR, quat_ar_device)
        return p, q

    def segment_pose(
        self, pos_ar: ArrayLike, quat_ar_device: ArrayLike
    ) -> tuple[FloatArray, FloatArray]:
        """Mount-segment pose in W: ``(origin position, q_W_segment)``."""
        p_dev, q_dev = self.ar_to_world(pos_ar, quat_ar_device)
        q_seg = math3d.quat_multiply(q_dev, math3d.quat_conjugate(self.R_seg_phone))
        origin = p_dev - math3d.quat_rotate(q_seg, self.p_seg_phone)
        return origin, q_seg


@dataclass
class Calibration:
    """Complete calibration: 15 nodes, phones (by HCAP device byte), bone lengths."""

    nodes: list[NodeCalibration]
    phones: dict[int, PhoneCalibration] = field(default_factory=dict)
    bone_lengths: dict[str, float] = field(default_factory=dict)
    height_m: float = math.nan
    t_calib_us: int = 0
    warnings: list[str] = field(default_factory=list)
    version: int = CALIB_FILE_VERSION

    # -- array views ---------------------------------------------------------------------------
    @property
    def q_off(self) -> FloatArray:
        """``(15, 4)`` sensor -> segment (identity for failed nodes)."""
        return np.array([n.q_off for n in self.nodes], dtype=np.float64)

    @property
    def h(self) -> FloatArray:
        """``(15, 4)`` yaw Wi -> W (identity for failed nodes)."""
        return np.array([n.h for n in self.nodes], dtype=np.float64)

    @property
    def valid(self) -> NDArray[np.bool_]:
        """``(15,)`` True where the node calibration succeeded."""
        return np.array([n.ok for n in self.nodes], dtype=bool)

    # -- persistence -----------------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable dict (inverse of :meth:`from_dict`)."""

        def node(n: NodeCalibration) -> dict[str, Any]:
            return {
                "node_id": n.node_id,
                "segment": n.segment,
                "ok": n.ok,
                "q_off": _list(n.q_off),
                "h": _list(n.h),
                "heading_pose": n.heading_pose,
                "rotation_deg": _num(n.rotation_deg),
                "axis_tilt_deg": _num(n.axis_tilt_deg),
                "still_std_deg": _num(n.still_std_deg),
                "gyro_mean_rads": _num(n.gyro_mean_rads),
                "n_repeat_deg": _num(n.n_repeat_deg),
                "warnings": list(n.warnings),
            }

        def phone(p: PhoneCalibration) -> dict[str, Any]:
            return {
                "name": p.name,
                "device": p.device,
                "mount_segment": p.mount_segment,
                "ok": p.ok,
                "q_W_AR": _list(p.q_W_AR),
                "t_W_AR": _list(p.t_W_AR),
                "R_seg_phone": _list(p.R_seg_phone),
                "p_seg_phone": _list(p.p_seg_phone),
                "tilt_residual_deg": _num(p.tilt_residual_deg),
                "seq_at_calib": p.seq_at_calib,
                "t_calib_us": p.t_calib_us,
                "rotation_refined": p.rotation_refined,
                "lever_refined": p.lever_refined,
                "pivot_rms_m": _num(p.pivot_rms_m),
                "warnings": list(p.warnings),
            }

        return {
            "format": "mocap-calibration",
            "version": self.version,
            "height_m": _num(self.height_m),
            "t_calib_us": self.t_calib_us,
            "bone_lengths": dict(self.bone_lengths),
            "nodes": [node(n) for n in self.nodes],
            "phones": [phone(p) for p in self.phones.values()],
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Calibration:
        """Rebuild from :meth:`to_dict` output."""
        if d.get("format") != "mocap-calibration":
            raise CalibrationError("not a calibration file")
        if d.get("version") != CALIB_FILE_VERSION:
            raise CalibrationError(f"unsupported calibration version {d.get('version')}")
        try:
            return cls._build(d)
        except KeyError as e:
            raise CalibrationError(f"malformed calibration file: missing key {e.args[0]!r}") from e

    @classmethod
    def _build(cls, d: Mapping[str, Any]) -> Calibration:
        nodes = [
            NodeCalibration(
                node_id=int(n["node_id"]),
                ok=bool(n["ok"]),
                q_off=np.asarray(n["q_off"], dtype=np.float64),
                h=np.asarray(n["h"], dtype=np.float64),
                heading_pose=n.get("heading_pose"),
                rotation_deg=_unnum(n.get("rotation_deg")),
                axis_tilt_deg=_unnum(n.get("axis_tilt_deg")),
                still_std_deg=_unnum(n.get("still_std_deg")),
                gyro_mean_rads=_unnum(n.get("gyro_mean_rads")),
                n_repeat_deg=_unnum(n.get("n_repeat_deg")),
                warnings=list(n.get("warnings", [])),
            )
            for n in d["nodes"]
        ]
        phones = {}
        for p in d.get("phones", []):
            pc = PhoneCalibration(
                name=p["name"],
                device=int(p["device"]),
                mount_segment=p["mount_segment"],
                ok=bool(p["ok"]),
                q_W_AR=np.asarray(p["q_W_AR"], dtype=np.float64),
                t_W_AR=np.asarray(p["t_W_AR"], dtype=np.float64),
                R_seg_phone=np.asarray(p["R_seg_phone"], dtype=np.float64),
                p_seg_phone=np.asarray(p["p_seg_phone"], dtype=np.float64),
                tilt_residual_deg=_unnum(p.get("tilt_residual_deg")),
                seq_at_calib=int(p.get("seq_at_calib", -1)),
                t_calib_us=int(p.get("t_calib_us", 0)),
                rotation_refined=bool(p.get("rotation_refined", False)),
                lever_refined=bool(p.get("lever_refined", False)),
                pivot_rms_m=_unnum(p.get("pivot_rms_m")),
                warnings=list(p.get("warnings", [])),
            )
            phones[pc.device] = pc
        return cls(
            nodes=nodes,
            phones=phones,
            bone_lengths={k: float(v) for k, v in d.get("bone_lengths", {}).items()},
            height_m=_unnum(d.get("height_m")),
            t_calib_us=int(d.get("t_calib_us", 0)),
            warnings=list(d.get("warnings", [])),
        )

    def save(self, path: str | Path) -> None:
        """Write JSON (UTF-8, indented)."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Calibration:
        """Read a file written by :meth:`save`."""
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def report(self) -> str:
        """Human-readable quality report."""
        lines = [
            "node segment      ok  pose  rot[deg] tilt[deg] Nstd[deg] Nrep[deg]  warnings",
        ]
        for n in self.nodes:
            lines.append(
                f"{n.node_id:4d} {n.segment:11s} {'yes' if n.ok else 'NO ':3s} "
                f"{(n.heading_pose or '-'):>4s} {n.rotation_deg:9.1f} {n.axis_tilt_deg:9.1f} "
                f"{n.still_std_deg:9.2f} {n.n_repeat_deg:9.2f}  {'; '.join(n.warnings)}"
            )
        for p in self.phones.values():
            lines.append(
                f"phone {p.name} (device {p.device}) on {p.mount_segment}: "
                f"{'ok' if p.ok else 'FAILED'}, yaw {p.yaw_deg:.1f} deg, "
                f"t {np.round(p.t_W_AR, 3)}, "
                f"tilt residual {p.tilt_residual_deg:.1f} deg  {'; '.join(p.warnings)}"
            )
        lines.extend(f"warning: {w}" for w in self.warnings)
        return "\n".join(lines)


def _list(a: ArrayLike) -> list[float]:
    return [float(x) for x in np.asarray(a, dtype=np.float64).ravel()]


def _num(x: float) -> float | None:
    return None if x is None or not math.isfinite(x) else float(x)


def _unnum(x: Any) -> float:
    return math.nan if x is None else float(x)


# =========================================================================== runtime
def apply(calib: Calibration, node_quats: ArrayLike, drift: ArrayLike | None = None) -> FloatArray:
    """Segment orientations ``q_seg = delta (x) h (x) q_s (x) q_off`` for
    ``node_quats (..., 15, 4)``.

    ``drift`` is ``delta (..., 15, 4)`` (yaw corrections, identity if ``None``).  Failed nodes use
    identity ``q_off``/``h``; mask them with ``calib.valid`` (and fill with
    :func:`mocap.skeleton.fill_missing`).
    """
    q = np.asarray(node_quats, dtype=np.float64)
    out = math3d.quat_multiply(math3d.quat_multiply(calib.h, q), calib.q_off)
    if drift is not None:
        out = math3d.quat_multiply(drift, out)
    return math3d.quat_normalize(out)


# =========================================================================== solver pieces
def robust_quat_mean(q: ArrayLike, k_mad: float, floor_deg: float) -> tuple[FloatArray, float, int]:
    """Outlier-robust mean of ``q (n, 4)``: average, drop samples farther than
    ``max(floor, median + k * MAD)`` from it, average again.
    Returns ``(mean, rms_deg, n_used)``."""
    qq = math3d.quat_normalize(np.asarray(q, dtype=np.float64))
    mean = math3d.quat_average(qq)
    ang = np.degrees(math3d.quat_angle(mean, qq))
    med = float(np.median(ang))
    mad = float(np.median(np.abs(ang - med)))
    keep = ang <= max(floor_deg, med + k_mad * mad)
    if np.count_nonzero(keep) >= 1:
        mean = math3d.quat_average(qq[keep])
        ang = np.degrees(math3d.quat_angle(mean, qq[keep]))
    rms = float(np.sqrt(np.mean(ang**2))) if ang.size else math.nan
    return math3d.quat_canonical(mean), rms, int(np.count_nonzero(keep))


def heading_from_delta(
    q_n: ArrayLike, q_x: ArrayLike, sign: int
) -> tuple[FloatArray, float, float, float]:
    """Yaw ``h`` (Wi -> W) from the N and heading-pose orientations of one node.

    Returns ``(h, rotation_deg, axis_tilt_deg, horizontal_rotation_deg)`` where the rotation vector
    of ``Delta = q_x (x) q_n^-1`` is mapped by ``h`` so that its horizontal part points to
    ``sign * (+X)``.
    """
    delta = math3d.quat_multiply(q_x, math3d.quat_conjugate(q_n))
    r = math3d.quat_to_rotvec(delta)
    rh = float(np.hypot(r[0], r[1]))
    rot = float(np.linalg.norm(r))
    tilt = math.degrees(math.atan2(abs(float(r[2])), rh))
    target = 0.0 if sign > 0 else math.pi
    yaw = target - math.atan2(float(r[1]), float(r[0]))
    return math3d.quat_from_yaw(yaw), math.degrees(rot), tilt, math.degrees(rh)


def pivot_fit(p_world: ArrayLike, q_world_seg: ArrayLike) -> tuple[FloatArray, FloatArray, float]:
    """Least-squares pivot fit ``p_world(t) = c + R(q(t)) p_local``.

    Returns ``(c (3,), p_local (3,), rms_m)``.  Needs at least two clearly different orientations.
    """
    p = np.asarray(p_world, dtype=np.float64)
    R = math3d.quat_to_matrix(q_world_seg)
    n = p.shape[0]
    A = np.zeros((3 * n, 6))
    A[:, :3] = np.tile(np.eye(3), (n, 1))
    A[:, 3:] = R.reshape(3 * n, 3)
    b = p.reshape(3 * n)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    res = A @ x - b
    rms = float(np.sqrt(np.mean(res.reshape(n, 3) ** 2) * 3.0))
    return x[:3], x[3:], rms


@dataclass
class _NodeStill:
    q: FloatArray
    std_deg: float
    gyro: float
    still: bool
    n: int


def _node_still(cap: PoseCapture, node: int, cfg: Config) -> _NodeStill | None:
    c = cfg.solver.calibration
    q = cap.quats.get(node)
    if q is None or len(q) < c.min_window_samples:
        return None
    mean, std, n_used = robust_quat_mean(q, c.outlier_k_mad, c.outlier_floor_deg)
    g = cap.gyros.get(node)
    gyro = float(np.mean(np.linalg.norm(g, axis=-1))) if g is not None and len(g) else math.nan
    still = std <= c.still_quat_std_deg and not (
        math.isfinite(gyro) and gyro > c.still_gyro_max_rads
    )
    return _NodeStill(mean, std, gyro, still, n_used)


def _solve_node(
    node: int, n_caps: list[PoseCapture], heading_caps: list[PoseCapture], cfg: Config
) -> NodeCalibration:
    c = cfg.solver.calibration
    hc = c.heading
    seg = SEGMENTS[node]
    ident = math3d.quat_identity()
    res = NodeCalibration(node, False, ident.copy(), ident.copy())
    n_stats = [(cap, _node_still(cap, node, cfg)) for cap in n_caps]
    n_ok = [(cap, st) for cap, st in n_stats if st is not None and st.still]
    if not n_ok:
        reason = (
            "no data in any N capture"
            if all(st is None for _, st in n_stats)
            else ("not still in any N capture")
        )
        res.warnings.append(reason)
        return res
    if len(n_ok) > 1:
        qs = np.array([st.q for _, st in n_ok])
        res.n_repeat_deg = float(
            np.degrees(np.max(math3d.quat_angle(qs[:, None, :], qs[None, :, :])))
        )
    best: tuple[float, FloatArray, float, float, str, _NodeStill] | None = None
    for cap in heading_caps:
        sign = hc.poses[cap.pose].axis_sign.get(seg) if cap.pose in hc.poses else None
        if sign is None:
            continue
        st_x = _node_still(cap, node, cfg)
        if st_x is None:
            continue
        if not st_x.still and st_x.std_deg > NOT_STILL_REJECT_FACTOR * c.still_quat_std_deg:
            res.warnings.append(f"{cap.pose}#{cap.index} rejected: not still")
            continue
        _, st_n = min(n_ok, key=lambda cs: abs(cs[0].t_mid_us - cap.t_mid_us))
        h, rot, tilt, rh = heading_from_delta(st_n.q, st_x.q, sign)
        if rot < hc.min_rotation_deg:
            continue
        if best is None or rh > best[0]:
            if not st_x.still:
                res.warnings.append(f"{cap.pose}#{cap.index} not fully still")
            best = (rh, h, rot, tilt, cap.pose, st_n)
    if best is None:
        res.warnings.append(
            f"too little rotation (< {hc.min_rotation_deg:g} deg) in every heading pose"
        )
        st0 = n_ok[-1][1]
        res.still_std_deg, res.gyro_mean_rads = st0.std_deg, st0.gyro
        return res
    _, h, rot, tilt, pose, st_n = best
    res.ok = True
    res.h = h
    res.q_off = math3d.quat_canonical(math3d.quat_conjugate(math3d.quat_multiply(h, st_n.q)))
    res.heading_pose = pose
    res.rotation_deg = rot
    res.axis_tilt_deg = tilt
    res.still_std_deg = st_n.std_deg
    res.gyro_mean_rads = st_n.gyro
    if tilt > hc.max_axis_tilt_deg:
        res.warnings.append(f"axis tilt {tilt:.0f} deg > {hc.max_axis_tilt_deg:g}")
    if rot < hc.min_quality_rotation_deg:
        res.warnings.append(f"weak heading ({rot:.0f} deg < {hc.min_quality_rotation_deg:g})")
    return res


def _phone_mean(win: PhoneWindow, cfg: Config) -> tuple[FloatArray, FloatArray, int, int] | None:
    pa = cfg.solver.calibration.phone_alignment
    c = cfg.solver.calibration
    good = win.tracking_state >= pa.min_tracking_state
    if np.count_nonzero(good) < pa.min_samples:
        return None
    q, _, _ = robust_quat_mean(win.quat[good], c.outlier_k_mad, c.outlier_floor_deg)
    p = np.median(win.pos[good], axis=0)
    return p, q, int(win.seq[good][-1]), int(win.t_us[good][-1])


def _solve_phone(
    phone: PhoneConfig,
    captures: Sequence[PoseCapture],
    nodes: list[NodeCalibration],
    skel: Skeleton,
    cfg: Config,
) -> PhoneCalibration | None:
    c = cfg.solver.calibration
    seg = phone.mount_index
    ident = math3d.quat_identity()
    out = PhoneCalibration(
        phone.name,
        phone.device,
        phone.mount_segment,
        False,
        ident.copy(),
        np.zeros(3),
        np.asarray(phone.R_seg_phone, dtype=np.float64).copy(),
        np.asarray(phone.p_seg_phone, dtype=np.float64).copy(),
    )
    n_caps = [cap for cap in captures if cap.pose == POSE_N and phone.device in cap.phones]
    means = [(cap, _phone_mean(cap.phones[phone.device], cfg)) for cap in n_caps]
    means = [(cap, m) for cap, m in means if m is not None]
    if not means:
        if any(phone.device in cap.phones for cap in captures):
            out.warnings.append("no N capture with enough tracked phone frames")
            return out
        return None
    cap_n, (p_ar, q_ar, seq, t_last) = means[-1]  # the most recent N capture
    rest = skel.rest_positions()
    origin = rest[SEGMENT_ORIGIN_BONE[seg]]

    q_w_dev = out.R_seg_phone  # segment frame == W at N
    M = math3d.quat_multiply(q_w_dev, math3d.quat_conjugate(q_ar))
    swing, _ = math3d.quat_swing_twist(M, Z_AXIS)
    yaw = float(math3d.quat_twist_angle(M, Z_AXIS))
    out.tilt_residual_deg = math.degrees(float(math3d.quat_angle(swing, ident)))
    out.q_W_AR = math3d.quat_from_yaw(yaw)

    node = nodes[seg]
    if c.phone_alignment.refine_rotation:
        refined = _refine_phone_rotation(phone.device, cap_n, q_ar, captures, node)
        if refined is None:
            out.warnings.append("rotation refinement skipped (no usable B capture / node)")
        else:
            out.q_W_AR = refined
            out.R_seg_phone = math3d.quat_canonical(math3d.quat_multiply(refined, q_ar))
            out.rotation_refined = True
            out.tilt_residual_deg = 0.0
    if out.tilt_residual_deg > c.phone_alignment.max_tilt_residual_deg:
        out.warnings.append(
            f"mount tilt residual {out.tilt_residual_deg:.1f} deg: check R_seg_phone / N-pose"
        )
    if c.pivot_fit.enabled:
        lever = _pivot_lever(phone.device, out, captures, node, cfg)
        if lever is None:
            out.warnings.append("pivot fit skipped (no usable P capture)")
        else:
            out.p_seg_phone, out.pivot_rms_m = lever
            out.lever_refined = True
    p_w_dev = origin + out.p_seg_phone
    out.t_W_AR = p_w_dev - math3d.quat_rotate(out.q_W_AR, p_ar)
    out.seq_at_calib = seq
    out.t_calib_us = t_last
    out.ok = True
    return out


def _node_to_segment(node: NodeCalibration, q_s: ArrayLike) -> FloatArray:
    """``h (x) q_s (x) q_off`` for one node (no drift correction)."""
    return math3d.quat_multiply(math3d.quat_multiply(node.h, q_s), node.q_off)


def _refine_phone_rotation(
    device: int,
    cap_n: PoseCapture,
    q_ar_n: FloatArray,
    captures: Sequence[PoseCapture],
    node: NodeCalibration,
) -> FloatArray | None:
    """Yaw AR -> W from the N->B rotation of the mount segment (seen by the phone and by the
    calibrated node)."""
    if not node.ok:
        return None
    for cap in captures:
        if cap.pose != POSE_B or device not in cap.phones or node.node_id not in cap.quats:
            continue
        win = cap.phones[device]
        if len(win.quat) == 0:
            continue
        q_ar_b = math3d.quat_average(win.quat)
        q_s_b = math3d.quat_average(cap.quats[node.node_id])
        q_s_n = cap_n.quats.get(node.node_id)
        if q_s_n is None:
            continue
        q_seg_b = _node_to_segment(node, q_s_b)
        q_seg_n = _node_to_segment(node, math3d.quat_average(q_s_n))
        r_w = math3d.quat_to_rotvec(math3d.quat_multiply(q_seg_b, math3d.quat_conjugate(q_seg_n)))
        r_ar = math3d.quat_to_rotvec(math3d.quat_multiply(q_ar_b, math3d.quat_conjugate(q_ar_n)))
        min_h = math.radians(REFINE_MIN_HORIZONTAL_DEG)
        if np.hypot(r_w[0], r_w[1]) < min_h or np.hypot(r_ar[0], r_ar[1]) < min_h:
            continue
        yaw = math.atan2(r_w[1], r_w[0]) - math.atan2(r_ar[1], r_ar[0])
        return math3d.quat_from_yaw(yaw)
    return None


def _pivot_lever(
    device: int,
    pc: PhoneCalibration,
    captures: Sequence[PoseCapture],
    node: NodeCalibration,
    cfg: Config,
) -> tuple[FloatArray, float] | None:
    pf = cfg.solver.calibration.pivot_fit
    if not node.ok:
        return None
    for cap in captures:
        if cap.pose != pf.pose or device not in cap.phones or node.node_id not in cap.quats:
            continue
        win = cap.phones[device]
        t_n = cap.times.get(node.node_id)
        if t_n is None or len(win.t_us) < cfg.solver.calibration.phone_alignment.min_samples:
            continue
        idx = np.clip(np.searchsorted(t_n, win.t_us), 0, len(t_n) - 1)
        q_seg = _node_to_segment(node, cap.quats[node.node_id][idx])
        spread = np.degrees(np.max(math3d.quat_angle(q_seg[:, None], q_seg[None, :])))
        if spread < pf.min_rotation_deg:
            continue
        p_w = math3d.quat_rotate(pc.q_W_AR, win.pos)
        _, p_local, rms = pivot_fit(p_w, q_seg)
        return p_local, rms
    return None


def solve_calibration(
    captures: Sequence[PoseCapture], cfg: Config, skeleton: Skeleton | None = None
) -> Calibration:
    """Compute a :class:`Calibration` from pose captures (see module docstring).

    Raises :class:`CalibrationError` if there is no N capture at all.  Per-node and per-phone
    problems do not raise; they set ``ok = False`` and add warnings.
    """
    skel = skeleton or Skeleton.from_config(cfg.body)
    n_caps = [c for c in captures if c.pose == POSE_N]
    if not n_caps:
        raise CalibrationError("no N-pose capture")
    heading_caps = [c for c in captures if c.pose in cfg.solver.calibration.heading.poses]
    enabled = set(cfg.nodes.enabled_ids)
    nodes = []
    for i in range(N_SEG):
        if i not in enabled:
            ident = math3d.quat_identity()
            nodes.append(
                NodeCalibration(i, False, ident.copy(), ident.copy(), warnings=["disabled"])
            )
            continue
        nodes.append(_solve_node(i, n_caps, heading_caps, cfg))
    calib = Calibration(
        nodes,
        bone_lengths=skel.bone_lengths(),
        height_m=skel.height_m,
        t_calib_us=int(max(c.t1_us for c in captures)),
    )
    for phone in cfg.network.phones:
        if not phone.enabled:
            continue
        pc = _solve_phone(phone, captures, nodes, skel, cfg)
        if pc is not None:
            calib.phones[phone.device] = pc
    bad = [n.segment for n in nodes if not n.ok and n.node_id in enabled]
    if bad:
        calib.warnings.append(f"uncalibrated nodes: {', '.join(bad)}")
    return calib


# =========================================================================== from a log
def estimate_rx_clock_map(
    rx_us: ArrayLike, host_us: ArrayLike
) -> Callable[[ArrayLike], FloatArray]:
    """Receiver time (unwrapped µs) -> host time map from TIME-frame pairs: lower-envelope linear
    fit (minimum host-minus-receiver offset per 1 s bin).  A simple stand-in for ``timesync.py``."""
    r = np.asarray(rx_us, dtype=np.float64)
    h = np.asarray(host_us, dtype=np.float64)
    if r.size == 0:
        raise CalibrationError("no TIME frames to map receiver time")
    off = h - r
    bins = np.floor((r - r[0]) / RX_FIT_BIN_US).astype(np.int64)
    rs, os_ = [], []
    for b in np.unique(bins):
        sel = np.flatnonzero(bins == b)
        k = sel[np.argmin(off[sel])]
        rs.append(r[k])
        os_.append(off[k])
    if len(rs) >= 2:
        slope, icpt = np.polyfit(np.asarray(rs) - r[0], np.asarray(os_), 1)
    else:
        slope, icpt = 0.0, float(os_[0])
    r0 = float(r[0])

    def fmap(x: ArrayLike) -> FloatArray:
        xx = np.asarray(x, dtype=np.float64)
        return xx + icpt + slope * (xx - r0)

    return fmap


def estimate_phone_clock_map(
    t_send_s: ArrayLike, t_arrive_s: ArrayLike, t_phone_s: ArrayLike
) -> Callable[[ArrayLike], FloatArray]:
    """Phone clock (s) -> host time (µs) from HPNG/HPOG exchanges: NTP-style offset of the
    minimum-RTT reply per bin, linear fit over bins.  A simple stand-in for ``timesync.py``."""
    ts = np.asarray(t_send_s, dtype=np.float64)
    ta = np.asarray(t_arrive_s, dtype=np.float64)
    tp = np.asarray(t_phone_s, dtype=np.float64)
    if ts.size == 0:
        raise CalibrationError("no HPOG replies")
    rtt = ta - ts
    mid = 0.5 * (ts + ta)
    off = tp - mid  # phone - host
    bins = np.floor((mid - mid[0]) / PHONE_FIT_BIN_S).astype(np.int64)
    xs, os_ = [], []
    for b in np.unique(bins):
        sel = np.flatnonzero(bins == b)
        k = sel[np.argmin(rtt[sel])]
        xs.append(tp[k])
        os_.append(off[k])
    if len(xs) >= 2:
        slope, icpt = np.polyfit(np.asarray(xs) - xs[0], np.asarray(os_), 1)
    else:
        slope, icpt = 0.0, float(os_[0])
    x0 = float(xs[0])

    def fmap(t_phone: ArrayLike) -> FloatArray:
        t = np.asarray(t_phone, dtype=np.float64)
        return (t - (icpt + slope * (t - x0))) * US_PER_S

    return fmap


@dataclass
class LogStreams:
    """Calibration-relevant content of a log, in host time."""

    events: list[CalibPoseEvent]
    nodes: dict[int, tuple[NDArray[np.int64], FloatArray, FloatArray]]
    phones: dict[
        int, tuple[NDArray[np.int64], FloatArray, FloatArray, NDArray[np.int64], NDArray[np.int64]]
    ]


def read_log_streams(
    source: str | Path | bytes,
    rx_time_map: Callable[[ArrayLike], FloatArray] | None = None,
    phone_time_maps: Mapping[int, Callable[[ArrayLike], FloatArray]] | None = None,
) -> LogStreams:
    """Decode node samples, phone frames and ``calib_pose`` events of a log into host-time arrays.

    Receiver time is unwrapped and mapped with ``rx_time_map`` (default
    :func:`estimate_rx_clock_map` over the TIME frames); phone time with ``phone_time_maps[device]``
    (default :func:`estimate_phone_clock_map` from the HPOG records, or the HCAP arrival time when
    there are too few replies).  Duplicate node samples (same node and unwrapped time) are dropped.
    """
    unwrap = P.Unwrapper(32)
    events: list[CalibPoseEvent] = []
    time_pairs: list[tuple[int, int]] = []
    raw_nodes: dict[int, list[tuple[int, Any, Any]]] = {}
    raw_phones: dict[int, list[tuple[float, int, P.PhoneFrame]]] = {}
    hpog: list[tuple[float, float, float, int]] = []
    for rec in iter_records(source):
        if rec.source == P.SRC_RX_FRAME:
            try:
                fr = P.decode_rx_frame(rec.payload)
            except P.ProtocolError:
                continue
            t = unwrap.unwrap(fr.t_us)
            if isinstance(fr, P.TimeFrame):
                time_pairs.append((t, rec.t_host_us))
            elif isinstance(fr, P.SampleFrame):
                raw_nodes.setdefault(fr.node_id, []).append((t, fr.q, fr.gyr))
        elif rec.source == P.SRC_HCAP:
            try:
                ph = P.unpack_hcap(rec.payload)
            except P.ProtocolError:
                continue
            raw_phones.setdefault(ph.device, []).append((rec.t_host_us / US_PER_S, ph.seq, ph))
        elif rec.source == P.SRC_HPOG:
            try:
                pg = P.unpack_hpog(rec.payload)
            except P.ProtocolError:
                continue
            hpog.append(
                (
                    pg.t_host_s,
                    rec.t_host_us / US_PER_S,
                    pg.t_phone_s,
                    (pg.ping_seq >> PING_SEQ_DEVICE_SHIFT) & 0xFF,
                )
            )
        elif rec.source == P.SRC_EVENT:
            ev = rec.event
            if ev is not None and ev.get("event") == CALIB_EVENT:
                events.append(validate_calib_event(ev))
    if rx_time_map is None and time_pairs:
        tp = np.asarray(time_pairs, dtype=np.float64)
        rx_time_map = estimate_rx_clock_map(tp[:, 0], tp[:, 1])
    nodes: dict[int, tuple[NDArray[np.int64], FloatArray, FloatArray]] = {}
    if raw_nodes and rx_time_map is None:
        raise CalibrationError("log has node samples but no TIME frames")
    for n, lst in raw_nodes.items():
        t_rx = np.array([x[0] for x in lst], dtype=np.float64)
        order = np.argsort(t_rx, kind="stable")
        t_rx = t_rx[order]
        keep = np.concatenate([[True], np.diff(t_rx) > 0])
        sel = order[keep]
        q = math3d.quat_normalize(P.q14_to_float(np.array([lst[i][1] for i in sel])))
        g = P.gyr_raw_to_rads(np.array([lst[i][2] for i in sel]))
        assert rx_time_map is not None
        t_host = np.rint(rx_time_map(t_rx[keep])).astype(np.int64)
        nodes[n] = (t_host, q, g)
    phones: dict[
        int, tuple[NDArray[np.int64], FloatArray, FloatArray, NDArray[np.int64], NDArray[np.int64]]
    ] = {}
    maps = dict(phone_time_maps or {})
    hp = np.asarray(hpog, dtype=np.float64).reshape(-1, 4)
    for d, lst in raw_phones.items():
        fmap = maps.get(d)
        mine = hp[hp[:, 3] == d]
        if fmap is None and mine.shape[0] >= PHONE_FIT_MIN_REPLIES:
            fmap = estimate_phone_clock_map(mine[:, 0], mine[:, 1], mine[:, 2])
        frames = [x[2] for x in lst]
        if fmap is not None:
            t_host = np.rint(fmap(np.array([f.t_phone_s for f in frames]))).astype(np.int64)
        else:
            t_host = np.rint(np.array([x[0] for x in lst]) * US_PER_S).astype(np.int64)
        samples = [P.phone_frame_to_phone_sample(f, 0) for f in frames]
        phones[d] = (
            t_host,
            np.array([s.pos for s in samples]),
            phone_device_quat(np.array([s.quat for s in samples])),
            np.array([s.tracking_state for s in samples], dtype=np.int64),
            np.array([s.seq for s in samples], dtype=np.int64),
        )
    return LogStreams(events, nodes, phones)


def calibrate_from_log(
    source: str | Path | bytes,
    cfg: Config,
    skeleton: Skeleton | None = None,
    rx_time_map: Callable[[ArrayLike], FloatArray] | None = None,
    phone_time_maps: Mapping[int, Callable[[ArrayLike], FloatArray]] | None = None,
) -> Calibration:
    """Reproduce the calibration of a session from the ``calib_pose`` events of its log.

    HPOG replies are attributed to phones by the device byte in the top byte of ``ping_seq``;
    ``rx_time_map`` / ``phone_time_maps`` (e.g. from ``timesync``) override the simple built-in
    clock fits.
    """
    streams = read_log_streams(source, rx_time_map, phone_time_maps)
    if not streams.events:
        raise CalibrationError("log contains no calib_pose events")
    caps = captures_from_arrays(
        streams.events, streams.nodes, streams.phones, cfg.solver.calibration.window_margin_s
    )
    return solve_calibration(caps, cfg, skeleton)
