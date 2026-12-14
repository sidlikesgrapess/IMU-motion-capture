"""Solver accuracy metrics against a simulator ground-truth sidecar (``*_truth.npz``).

Used by ``tools/replay.py`` and the solver acceptance tests (SPEC 10, M7).  All metrics are
computed on the *calibrated* frames of the motion part (after the last calibration window plus
``settle_s``), with the truth interpolated to the frame times (``PoseFrame.t_us`` = the instant the
pose describes).

* ``seg_rms_deg`` / ``seg_yaw_rms_deg``: per-segment orientation / heading error (RMS);
* ``root_rms_m``, ``root_max_m`` (3-D) and ``root_h_rms_m`` (horizontal);
* ``loop_closure_m``: horizontal error of the displacement first -> last frame (a closed walk
  returns to its start, so this is the return error);
* contacts: frame accuracy and an event F1 (touchdowns + lift-offs matched within
  ``event_tol_s``);
* jumps: per truth flight, the estimated flight interval (both feet off) that overlaps it, with
  duration (airtime), take-off and landing errors;
* steps: per estimated stance interval the median height of the foot's lowest point (estimate vs
  truth); the step height is the level change between consecutive stance intervals and its error
  is reported where the truth changes level by more than ``step_min_m``.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from . import math3d
from .skeleton import Skeleton
from .types import N_SEG, SEGMENTS, PoseFrame

FloatArray = NDArray[np.float64]
US_PER_S: float = 1e6
CONTACT_THRESHOLD: float = 0.5  #: PoseFrame.contacts >= this counts as stance
DEFAULT_SETTLE_S: float = 0.5  #: metrics start this long after the last calibration window
DEFAULT_EVENT_TOL_S: float = 0.05
DEFAULT_STEP_MIN_M: float = 0.05
Z_AXIS: FloatArray = np.array([0.0, 0.0, 1.0])


@dataclass
class FrameArrays:
    """A frame sequence as arrays."""

    t_us: NDArray[np.int64]
    root: FloatArray
    quat: FloatArray
    valid: NDArray[np.bool_]
    contacts: FloatArray
    calibrated: NDArray[np.bool_]
    stats: dict[str, FloatArray] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.t_us.shape[0])

    def select(self, m: NDArray[np.bool_]) -> FrameArrays:
        return FrameArrays(
            self.t_us[m], self.root[m], self.quat[m], self.valid[m], self.contacts[m],
            self.calibrated[m], {k: v[m] for k, v in self.stats.items()},
        )  # fmt: skip

    def save(self, path: str) -> None:
        """``np.savez_compressed`` with the stats as ``stat_<key>`` arrays."""
        np.savez_compressed(
            path,
            t_us=self.t_us,
            root_pos=self.root,
            seg_quat=self.quat,
            valid=self.valid,
            contacts=self.contacts,
            calibrated=self.calibrated,
            **{f"stat_{k}": v for k, v in self.stats.items()},
        )


def frames_to_arrays(
    frames: Iterable[PoseFrame], stat_keys: Iterable[str] | None = None
) -> FrameArrays:
    """Stack frames (``stat_keys`` None: every key seen, missing values nan)."""
    fl = list(frames)
    keys = sorted({k for f in fl for k in f.stats}) if stat_keys is None else list(stat_keys)
    stats = {k: np.array([f.stats.get(k, math.nan) for f in fl], dtype=np.float64) for k in keys}
    n = len(fl)
    return FrameArrays(
        t_us=np.array([f.t_us for f in fl], dtype=np.int64),
        root=np.array([f.root_pos for f in fl], dtype=np.float64).reshape(n, 3),
        quat=np.array([f.seg_quat for f in fl], dtype=np.float64).reshape(n, N_SEG, 4),
        valid=np.array([f.valid for f in fl], dtype=bool).reshape(n, N_SEG),
        contacts=np.array([f.contacts for f in fl], dtype=np.float64).reshape(n, 2),
        calibrated=np.array([f.stats.get("calibrated", 0.0) == 1.0 for f in fl], dtype=bool),
        stats=stats,
    )


# ============================================================================ truth sampling
@dataclass
class TruthAt:
    """Ground truth interpolated at given times."""

    root: FloatArray
    quat: FloatArray
    contacts: NDArray[np.bool_]
    low_z: FloatArray  #: (n, 2) lowest of heel/ball height per foot


def truth_at(truth: Mapping[str, Any], t_us: NDArray[np.int64]) -> TruthAt:
    """Interpolate the sidecar at ``t_us`` (lerp positions, slerp orientations, nearest
    contacts)."""
    tt = np.asarray(truth["t_host_us_exact"], dtype=np.float64)
    t = np.asarray(t_us, dtype=np.float64)
    i = np.clip(np.searchsorted(tt, t, side="right") - 1, 0, len(tt) - 2)
    u = np.clip((t - tt[i]) / (tt[i + 1] - tt[i]), 0.0, 1.0)
    root = truth["root_pos"][i] * (1 - u)[:, None] + truth["root_pos"][i + 1] * u[:, None]
    q0 = truth["seg_quat"][i]
    q1 = truth["seg_quat"][i + 1]
    quat = math3d.quat_slerp(q0, q1, np.repeat(u[:, None], N_SEG, axis=1))
    near = np.where(u > 0.5, i + 1, i)
    contacts = np.asarray(truth["contacts"][near], dtype=bool)
    low = np.minimum(truth["ball_pos"][..., 2], truth["heel_pos"][..., 2])
    low_z = low[i] * (1 - u)[:, None] + low[i + 1] * u[:, None]
    return TruthAt(root, quat, contacts, low_z)


def motion_start_us(truth: Mapping[str, Any], settle_s: float = DEFAULT_SETTLE_S) -> int:
    """First instant of the motion part: end of the last calibration window + ``settle_s``."""
    t1 = np.asarray(truth.get("calib_t1_us", np.zeros(0)), dtype=np.int64)
    base = int(t1.max()) if t1.size else int(np.asarray(truth["t_host_us"])[0])
    return base + round(settle_s * US_PER_S)


# ================================================================================== helpers
def _intervals(mask: NDArray[np.bool_], t: FloatArray) -> list[tuple[float, float, int, int]]:
    """``(t_start, t_end, i0, i1)`` of runs of True (``i1`` exclusive)."""
    out = []
    m = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(m)
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    for a, b in zip(starts, ends, strict=True):
        out.append((float(t[a]), float(t[b - 1]), int(a), int(b)))
    return out


def _events(mask: NDArray[np.bool_], t: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Times of rising (touchdown) and falling (lift-off) edges."""
    d = np.diff(mask.astype(np.int8))
    return t[1:][d == 1], t[1:][d == -1]


def _match_f1(est: FloatArray, ref: FloatArray, tol: float) -> tuple[int, int, int]:
    """Greedy one-to-one matching within ``tol``: ``(tp, fp, fn)``."""
    used = np.zeros(len(est), dtype=bool)
    tp = 0
    for r in ref:
        if len(est) == 0:
            break
        d = np.abs(est - r)
        d[used] = np.inf
        k = int(np.argmin(d))
        if d[k] <= tol:
            used[k] = True
            tp += 1
    return tp, int(len(est) - tp), int(len(ref) - tp)


# ================================================================================== metrics
def evaluate(
    fa: FrameArrays,
    truth: Mapping[str, Any],
    skeleton: Skeleton,
    *,
    t_start_us: int | None = None,
    t_end_us: int | None = None,
    settle_s: float = DEFAULT_SETTLE_S,
    event_tol_s: float = DEFAULT_EVENT_TOL_S,
    step_min_m: float = DEFAULT_STEP_MIN_M,
) -> dict[str, Any]:
    """All metrics (see module docstring) as a JSON-friendly dict."""
    t0 = motion_start_us(truth, settle_s) if t_start_us is None else t_start_us
    t_last_truth = int(np.asarray(truth["t_host_us"])[-1])
    t1 = t_last_truth if t_end_us is None else t_end_us
    m = fa.calibrated & (fa.t_us >= t0) & (fa.t_us <= t1) & fa.valid.any(axis=1)
    f = fa.select(m)
    out: dict[str, Any] = {"n_frames": len(f), "t_start_us": t0, "t_end_us": t1}
    if len(f) < 2:
        return out
    tr = truth_at(truth, f.t_us)
    ts = f.t_us.astype(np.float64) / US_PER_S
    # ---- orientations
    err = np.degrees(math3d.quat_angle(f.quat, tr.quat))
    yaw = np.degrees(
        np.abs(
            math3d.wrap_angle(
                math3d.quat_twist_angle(
                    math3d.quat_multiply(f.quat, math3d.quat_conjugate(tr.quat)), Z_AXIS
                )
            )
        )
    )
    out["seg_rms_deg"] = {
        s: float(np.sqrt(np.mean(err[:, i] ** 2))) for i, s in enumerate(SEGMENTS)
    }
    out["seg_yaw_rms_deg"] = {
        s: float(np.sqrt(np.mean(yaw[:, i] ** 2))) for i, s in enumerate(SEGMENTS)
    }
    out["seg_yaw_final_deg"] = {s: float(np.mean(yaw[-100:, i])) for i, s in enumerate(SEGMENTS)}
    out["orientation_rms_deg"] = float(np.sqrt(np.mean(err**2)))
    out["yaw_rms_deg"] = float(np.sqrt(np.mean(yaw**2)))
    # ---- root
    d = f.root - tr.root
    dn = np.linalg.norm(d, axis=1)
    out["root_rms_m"] = float(np.sqrt(np.mean(dn**2)))
    out["root_max_m"] = float(dn.max())
    out["root_h_rms_m"] = float(np.sqrt(np.mean(np.sum(d[:, :2] ** 2, axis=1))))
    out["root_v_rms_m"] = float(np.sqrt(np.mean(d[:, 2] ** 2)))
    disp_e = f.root[-1] - f.root[0]
    disp_t = tr.root[-1] - tr.root[0]
    out["loop_closure_m"] = float(np.linalg.norm((disp_e - disp_t)[:2]))
    out["loop_closure_3d_m"] = float(np.linalg.norm(disp_e - disp_t))
    out["end_error_m"] = float(np.linalg.norm(d[-1]))
    out["path_length_m"] = float(np.sum(np.linalg.norm(np.diff(tr.root[:, :2], axis=0), axis=1)))
    # ---- contacts
    est_c = f.contacts >= CONTACT_THRESHOLD
    out["contact_accuracy"] = float(np.mean(est_c == tr.contacts))
    tp = fp = fn = 0
    for k in range(2):
        for ev_e, ev_t in zip(
            _events(est_c[:, k], ts), _events(tr.contacts[:, k], ts), strict=True
        ):
            a, b, c = _match_f1(ev_e, ev_t, event_tol_s)
            tp, fp, fn = tp + a, fp + b, fn + c
    prec = tp / (tp + fp) if tp + fp else math.nan
    rec = tp / (tp + fn) if tp + fn else math.nan
    out["contact_events"] = {"tp": tp, "fp": fp, "fn": fn}
    out["contact_f1"] = (
        float(2 * prec * rec / (prec + rec))
        if tp and prec + rec > 0
        else (math.nan if tp + fn == 0 else 0.0)
    )
    # ---- jumps
    takeoff = np.asarray(truth.get("takeoff_us", np.zeros(0)), dtype=np.float64) / US_PER_S
    landing = np.asarray(truth.get("landing_us", np.zeros(0)), dtype=np.float64) / US_PER_S
    flights = _intervals(~est_c.any(axis=1), ts)
    jumps = []
    period = float(np.median(np.diff(ts))) if len(ts) > 1 else 0.0
    for to, la in zip(takeoff, landing, strict=True):
        cand = [iv for iv in flights if iv[1] >= to and iv[0] <= la]
        if not cand:
            jumps.append({"airtime_true_s": la - to, "airtime_est_s": math.nan})
            continue
        a = min(iv[0] for iv in cand)
        b = max(iv[1] for iv in cand) + period  # a run of frames covers [first, last + period)
        jumps.append(
            {
                "airtime_true_s": float(la - to),
                "airtime_est_s": float(b - a),
                "airtime_err_s": float((b - a) - (la - to)),
                "takeoff_err_s": float(a - to),
                "landing_err_s": float(b - la),
            }
        )
    out["jumps"] = jumps
    errs = [abs(j["airtime_err_s"]) for j in jumps if "airtime_err_s" in j]
    out["airtime_err_max_s"] = float(max(errs)) if errs else math.nan
    # ---- step heights
    pts = skeleton.foot_contact_points(f.root, f.quat)  # (n, 2, 3, 3)
    low_e = np.minimum(pts[:, :, 0, 2], pts[:, :, 1, 2])
    levels = []
    for k in range(2):
        for _, _, i0, i1 in _intervals(est_c[:, k], ts):
            if i1 - i0 < 2:
                continue
            levels.append(
                (
                    float(ts[i0]),
                    float(np.median(low_e[i0:i1, k])),
                    float(np.median(tr.low_z[i0:i1, k])),
                )
            )
    levels.sort()
    steps = []
    for (_, e0, g0), (_, e1, g1) in itertools.pairwise(levels):
        if abs(g1 - g0) > step_min_m:
            steps.append(
                {"step_true_m": g1 - g0, "step_est_m": e1 - e0, "err_m": (e1 - e0) - (g1 - g0)}
            )
    out["steps"] = steps
    out["step_err_max_m"] = float(max(abs(s["err_m"]) for s in steps)) if steps else math.nan
    lv = np.array([[e, g] for _, e, g in levels]) if levels else np.zeros((0, 2))
    out["stance_level_err_max_m"] = (
        float(np.max(np.abs(lv[:, 0] - lv[:, 1]))) if len(lv) else math.nan
    )
    return out


def summary_lines(res: Mapping[str, Any]) -> list[str]:
    """Human-readable metric lines."""
    if res.get("n_frames", 0) < 2:
        return ["no calibrated frames in the evaluation window"]
    r = res
    cm = {k: r[k] * 100 for k in ("root_rms_m", "root_max_m", "root_h_rms_m", "root_v_rms_m")}
    lines = [
        f"frames evaluated            {r['n_frames']}",
        f"orientation RMS             {r['orientation_rms_deg']:.2f} deg"
        f" (yaw {r['yaw_rms_deg']:.2f} deg)",
        "per-segment RMS / yaw RMS   "
        + ", ".join(
            f"{s} {r['seg_rms_deg'][s]:.1f}/{r['seg_yaw_rms_deg'][s]:.1f}" for s in SEGMENTS
        ),
        f"root RMS / max              {cm['root_rms_m']:.1f} / {cm['root_max_m']:.1f} cm"
        f" (horizontal RMS {cm['root_h_rms_m']:.1f} cm, vertical {cm['root_v_rms_m']:.1f} cm)",
        f"loop closure (return) err   {r['loop_closure_m'] * 100:.1f} cm"
        f" over a {r['path_length_m']:.1f} m path",
        f"contacts                    accuracy {r['contact_accuracy'] * 100:.1f} %,"
        f" event F1 {r['contact_f1']:.3f} {r['contact_events']}",
    ]
    for j in r.get("jumps", []):
        if "airtime_err_s" not in j:
            lines.append("jump airtime                not detected")
            continue
        ms = {k: v * 1000 for k, v in j.items()}
        lines.append(
            f"jump airtime                true {ms['airtime_true_s']:.0f} ms,"
            f" est {ms['airtime_est_s']:.0f} ms, err {ms['airtime_err_s']:+.0f} ms"
            f" (take-off {ms['takeoff_err_s']:+.0f}, landing {ms['landing_err_s']:+.0f})"
        )
    for s in r.get("steps", []):
        lines.append(
            f"step height                 true {s['step_true_m'] * 100:.1f} cm,"
            f" est {s['step_est_m'] * 100:.1f} cm, err {s['err_m'] * 100:+.1f} cm"
        )
    return lines
