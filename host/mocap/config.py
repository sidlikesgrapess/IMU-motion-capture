"""Typed loader for ``config/{nodes,body,network,solver}.yaml``.

::

    cfg = Config.load()                       # repo-root config/ (or $MOCAP_CONFIG_DIR)
    cfg = Config.load("dir", {"solver": {"latency_ms": 60}})   # custom path + overrides
    cfg.solver.latency_ms, cfg.nodes.tdma.frame_us, cfg.network.phones[0].mount_segment
    cfg.get("solver", "root_kf.phone_sigma_m")            # dotted access into the merged raw data

Every YAML file maps to a frozen dataclass tree (``cfg.nodes``, ``cfg.body``, ``cfg.network``,
``cfg.solver``).  The loader is strict: unknown keys, wrong types and missing keys without a
dataclass default raise :class:`ConfigError`, so typos never pass silently.  To add a setting, add
it to the YAML (documented) **and** as a field to the matching dataclass here (with a default if
older YAML files should keep loading).  Each section object also keeps the merged raw mapping in
``.raw`` for tools that want to dump or forward it.
"""

from __future__ import annotations

import copy
import dataclasses
import os
import types
import typing
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray

from . import math3d
from .types import N_SEG, SEGMENTS

CONFIG_FILES: tuple[str, ...] = ("nodes", "body", "network", "solver")
ENV_CONFIG_DIR: str = "MOCAP_CONFIG_DIR"
PHONE_ROLES: tuple[str, ...] = ("root_yaw", "face_head", "aux")
PHONE_DEVICES: tuple[int, ...] = (0, 1)  #: 0 iOS/ARKit, 1 Android/ARCore (HCAP device byte)
MAX_PORT: int = 65535
QUAT_NORM_TOL: float = 1e-3  #: tolerance for a quaternion given in YAML
MATRIX_ORTHO_TOL: float = 1e-4  #: tolerance for a rotation matrix given in YAML
US_PER_MS: float = 1000.0
US_PER_S: float = 1_000_000.0
_MISSING: Any = object()
#: ``body.yaml`` ratios that ``Skeleton.from_lengths`` reads.
REQUIRED_RATIOS: tuple[str, ...] = (
    "torso", "neck", "head", "shoulder_width", "hip_width", "upperarm", "forearm", "hand",
    "thigh", "shin", "ankle_height", "foot_length",
)  # fmt: skip


class ConfigError(ValueError):
    """Invalid or inconsistent configuration."""


def default_config_dir() -> Path:
    """``$MOCAP_CONFIG_DIR`` if set, else ``<repo root>/config``."""
    env = os.environ.get(ENV_CONFIG_DIR)
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "config"


# =========================================================================== generic builder
def _is_dataclass_type(tp: Any) -> bool:
    return isinstance(tp, type) and dataclasses.is_dataclass(tp)


def _convert(tp: Any, value: Any, path: str) -> Any:
    """Convert a YAML value to the annotated type ``tp`` (strict)."""
    if tp is Any:
        return copy.deepcopy(value)
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if origin in (typing.Union, types.UnionType):
        if value is None and type(None) in args:
            return None
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) != 1:
            raise ConfigError(f"{path}: unsupported union type {tp}")
        return _convert(non_none[0], value, path)
    if origin is tuple:
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{path}: expected a list, got {type(value).__name__}")
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_convert(args[0], v, f"{path}[{i}]") for i, v in enumerate(value))
        if len(args) != len(value):
            raise ConfigError(f"{path}: expected {len(args)} items, got {len(value)}")
        return tuple(
            _convert(a, v, f"{path}[{i}]") for i, (a, v) in enumerate(zip(args, value, strict=True))
        )
    if origin is dict:
        if not isinstance(value, Mapping):
            raise ConfigError(f"{path}: expected a mapping, got {type(value).__name__}")
        return {str(k): _convert(args[1], v, f"{path}.{k}") for k, v in value.items()}
    if _is_dataclass_type(tp):
        hook = getattr(tp, "_from_config", None)
        if hook is not None:
            return hook(value, path)
        return _build(tp, value, path)
    if tp is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{path}: expected a bool, got {value!r}")
        return value
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{path}: expected an int, got {value!r}")
        return value
    if tp is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{path}: expected a number, got {value!r}")
        return float(value)
    if tp is str:
        if not isinstance(value, str):
            raise ConfigError(f"{path}: expected a string, got {value!r}")
        return value
    raise ConfigError(f"{path}: unsupported annotation {tp}")  # pragma: no cover


def _build(cls: type, data: Any, path: str) -> Any:
    """Instantiate dataclass ``cls`` from a mapping, rejecting unknown/missing keys."""
    if not isinstance(data, Mapping):
        raise ConfigError(f"{path}: expected a mapping, got {type(data).__name__}")
    hints = typing.get_type_hints(cls)
    fields = {f.name: f for f in dataclasses.fields(cls)}
    known = set(fields) - {"raw"}
    unknown = set(data) - known
    if unknown:
        raise ConfigError(f"{path}: unknown key(s) {sorted(unknown)}; known: {sorted(known)}")
    kwargs: dict[str, Any] = {}
    for name, f in fields.items():
        if name == "raw":
            kwargs["raw"] = copy.deepcopy(dict(data))
            continue
        if name in data:
            kwargs[name] = _convert(hints[name], data[name], f"{path}.{name}")
        elif f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
            raise ConfigError(f"{path}: missing required key '{name}'")
    return cls(**kwargs)


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise ConfigError(msg)


def _port_ok(port: int) -> bool:
    return 1 <= port <= MAX_PORT


# =========================================================================== nodes.yaml
@dataclass(frozen=True)
class NodeInfo:
    """One entry of the node map (index == node_id == segment index)."""

    id: int
    segment: str
    mount: str = ""
    enabled: bool = True


@dataclass(frozen=True)
class TdmaConfig:
    """TDMA / timing constants (SPEC 5.2)."""

    n_slots: int
    frame_us: int
    slot_us: int
    guard_us: int
    sample_period_us: int
    beacon_period_ms: int
    time_frame_period_ms: int
    status_period_ms: int
    espnow_channel: int
    samples_per_frame: int

    def slot_offset_us(self, node_id: int) -> int:
        """Transmit offset inside the TDMA frame of ``node_id``."""
        return node_id * self.slot_us + self.guard_us


@dataclass(frozen=True)
class SerialConfig:
    """Receiver serial link."""

    port: str
    url: str | None
    baud: int
    read_timeout_s: float
    reconnect_delay_s: float
    read_chunk_bytes: int

    @property
    def target(self) -> str:
        """What to open: the URL if given (``socket://...`` for the simulator), else the port."""
        return self.url if self.url else self.port


@dataclass(frozen=True)
class ImuConfig:
    """Node IMU constants."""

    chip: str
    accel_range_g: int
    gyro_range_dps: int
    fusion_rate_hz: int
    output_rate_hz: int
    saturation_fraction: float


@dataclass(frozen=True)
class BatteryConfig:
    """Battery thresholds."""

    low_v: float
    critical_v: float
    full_v: float


@dataclass(frozen=True)
class LivenessConfig:
    """When a node counts as stale/lost."""

    stale_ms: float
    lost_ms: float
    max_seq_gap: int


@dataclass(frozen=True)
class NodesConfig:
    """``config/nodes.yaml``."""

    nodes: tuple[NodeInfo, ...]
    tdma: TdmaConfig
    serial: SerialConfig
    imu: ImuConfig
    battery: BatteryConfig
    liveness: LivenessConfig
    raw: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)

    @property
    def enabled_ids(self) -> tuple[int, ...]:
        """Node ids that are enabled."""
        return tuple(n.id for n in self.nodes if n.enabled)

    def node_for_segment(self, segment: str) -> NodeInfo:
        """Node entry of a segment name."""
        try:
            return self.nodes[SEGMENTS.index(segment)]
        except ValueError:
            raise ConfigError(f"unknown segment '{segment}'") from None

    def validate(self) -> None:
        """Cross-field checks."""
        _check(len(self.nodes) == N_SEG, f"nodes: expected {N_SEG} entries, got {len(self.nodes)}")
        for i, n in enumerate(self.nodes):
            _check(n.id == i, f"nodes[{i}]: id must equal its list index, got {n.id}")
            _check(n.segment == SEGMENTS[i], f"nodes[{i}]: segment must be '{SEGMENTS[i]}'")
        t = self.tdma
        _check(t.n_slots >= N_SEG, "tdma.n_slots must cover all nodes")
        _check(t.n_slots * t.slot_us == t.frame_us, "tdma: n_slots * slot_us must equal frame_us")
        _check(0 <= t.guard_us < t.slot_us, "tdma.guard_us must be in [0, slot_us)")
        _check(
            t.frame_us % t.sample_period_us == 0,
            "tdma: frame_us must be a multiple of sample_period_us",
        )
        _check(t.samples_per_frame >= 1, "tdma.samples_per_frame must be >= 1")
        _check(self.serial.baud > 0, "serial.baud must be > 0")
        _check(self.liveness.stale_ms <= self.liveness.lost_ms, "liveness: stale_ms <= lost_ms")
        _check(
            self.battery.critical_v <= self.battery.low_v <= self.battery.full_v,
            "battery thresholds",
        )


# =========================================================================== body.yaml
@dataclass(frozen=True)
class BodyGeometryConfig:
    """Rest-pose geometry details of ``mocap.skeleton`` that are not bone lengths."""

    spine_fraction: float = 0.25  #: pelvis -> spine joint, fraction of torso
    chest_fraction: float = 0.50  #: pelvis -> chest joint, fraction of torso
    shoulder_drop_ratio: float = 0.012  #: glenohumeral joints below the chest top, x height
    clavicle_inset_fraction: float = 0.15  #: clavicle start, fraction of half shoulder width
    heel_back_fraction: float = 0.22  #: heel behind the ankle, fraction of foot length
    ball_fraction: float = 0.73  #: heel -> ball, fraction of foot length


@dataclass(frozen=True)
class BodyConfig:
    """``config/body.yaml``: height, anthropometric ratios, per-subject overrides."""

    height_m: float
    ratios: dict[str, float]
    bone_length_overrides: dict[str, float] = field(default_factory=dict)
    geometry: BodyGeometryConfig = field(default_factory=BodyGeometryConfig)
    raw: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)

    def bone_length(self, name: str) -> float:
        """Length in metres: the override if present, else ``ratio * height_m``."""
        if name in self.bone_length_overrides:
            return self.bone_length_overrides[name]
        if name not in self.ratios:
            raise ConfigError(f"unknown anthropometric entry '{name}'")
        return self.ratios[name] * self.height_m

    def bone_lengths(self) -> dict[str, float]:
        """All entries of ``ratios`` as metres (overrides applied)."""
        return {k: self.bone_length(k) for k in self.ratios}

    def validate(self) -> None:
        """Cross-field checks."""
        _check(self.height_m > 0, "height_m must be > 0")
        missing = [k for k in REQUIRED_RATIOS if k not in self.ratios]
        _check(not missing, f"ratios: missing required entries {missing}")
        _check(all(v > 0 for v in self.ratios.values()), "ratios must be > 0")
        bad = set(self.bone_length_overrides) - set(self.ratios)
        _check(not bad, f"bone_length_overrides: unknown name(s) {sorted(bad)}")
        _check(all(v > 0 for v in self.bone_length_overrides.values()), "overrides must be > 0")
        g = self.geometry
        _check(
            0 < g.spine_fraction < g.chest_fraction < 1,
            "geometry: need 0 < spine_fraction < chest_fraction < 1",
        )
        _check(0 <= g.clavicle_inset_fraction < 1, "geometry.clavicle_inset_fraction in [0, 1)")
        _check(g.shoulder_drop_ratio >= 0, "geometry.shoulder_drop_ratio must be >= 0")
        _check(
            0 <= g.heel_back_fraction < g.ball_fraction < 1,
            "geometry: need 0 <= heel_back_fraction < ball_fraction < 1",
        )


# =========================================================================== network.yaml
@dataclass(frozen=True)
class UdpConfig:
    """UDP sockets of the host."""

    bind_address: str
    hcap_port: int
    ping_port: int
    recv_buffer_bytes: int


@dataclass(frozen=True)
class PhoneSyncConfig:
    """HPNG ping schedule (SPEC 5.5)."""

    ping_hz_initial: float
    initial_duration_s: float
    ping_hz: float
    window_s: float
    min_samples: int


@dataclass(frozen=True)
class FaceConfig:
    """Live Link Face (iPhone face stream) listener; the iPhone sends to ``port`` of this host."""

    enabled: bool
    port: int


@dataclass(frozen=True)
class MposConfig:
    """MPOS pose-stream output."""

    enabled: bool
    host: str
    port: int
    rate_hz: int


@dataclass(frozen=True)
class VmcConfig:
    """VMC/OSC output."""

    enabled: bool
    host: str
    port: int
    rate_hz: int
    send_blendshapes: bool = True
    root_mode: str = "floor"  #: "floor": Root/Pos = floor point under the pelvis; "hips": = pelvis
    blend_name_style: str = "arkit"  #: "arkit" (eyeBlinkLeft) or "pascal" (EyeBlinkLeft)
    rest_arm_abduction_deg: float = 90.0  #: arm angle from vertical of the receiver's rest pose (T)


@dataclass(frozen=True)
class BvhConfig:
    """BVH recording output."""

    enabled: bool
    directory: str
    rate_hz: int
    units: str = "m"  #: "m" or "cm"
    rest_pose: str = "N"  #: "N" (calibration rest, arms down) or "T" (arms out)
    rotation_order: str = "ZXY"  #: BVH Euler channel order (3 letters, a permutation of XYZ)
    file_prefix: str = "capture"


@dataclass(frozen=True)
class VizConfig:
    """Live stick-figure viewer (``tools/viz.py``)."""

    fps: float = 30.0
    trail_s: float = 5.0
    view_radius_m: float = 1.5


@dataclass(frozen=True)
class OutputsConfig:
    """Other outputs (SPEC 9.11)."""

    vmc: VmcConfig
    bvh: BvhConfig
    viz: VizConfig = field(default_factory=VizConfig)


@dataclass(frozen=True, eq=False)
class PhoneConfig:
    """One phone rigidly mounted on a body segment.

    ``R_seg_phone`` is the unit quaternion (w,x,y,z) rotating phone-device-frame vectors into the
    mount-segment frame (a 3x3 matrix in YAML is converted); ``p_seg_phone`` the lever arm in m.
    """

    name: str
    device: int
    mount_segment: str
    role: str
    R_seg_phone: NDArray[np.float64]
    p_seg_phone: NDArray[np.float64]
    enabled: bool = True

    @property
    def mount_index(self) -> int:
        """Segment index of ``mount_segment``."""
        return SEGMENTS.index(self.mount_segment)

    @classmethod
    def _from_config(cls, data: Any, path: str) -> PhoneConfig:
        if not isinstance(data, Mapping):
            raise ConfigError(f"{path}: expected a mapping")
        allowed = {
            "name",
            "device",
            "mount_segment",
            "role",
            "R_seg_phone",
            "p_seg_phone",
            "enabled",
        }
        unknown = set(data) - allowed
        _check(not unknown, f"{path}: unknown key(s) {sorted(unknown)}")
        missing = allowed - {"enabled"} - set(data)
        _check(not missing, f"{path}: missing key(s) {sorted(missing)}")
        name = _convert(str, data["name"], f"{path}.name")
        device = _convert(int, data["device"], f"{path}.device")
        seg = _convert(str, data["mount_segment"], f"{path}.mount_segment")
        role = _convert(str, data["role"], f"{path}.role")
        enabled = _convert(bool, data.get("enabled", True), f"{path}.enabled")
        _check(device in PHONE_DEVICES, f"{path}.device must be one of {PHONE_DEVICES}")
        _check(seg in SEGMENTS, f"{path}.mount_segment '{seg}' is not a segment name")
        _check(role in PHONE_ROLES, f"{path}.role must be one of {PHONE_ROLES}")
        return cls(
            name,
            device,
            seg,
            role,
            _parse_rotation(data["R_seg_phone"], f"{path}.R_seg_phone"),
            _parse_vec3(data["p_seg_phone"], f"{path}.p_seg_phone"),
            enabled,
        )


def _parse_vec3(value: Any, path: str) -> NDArray[np.float64]:
    try:
        v = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise ConfigError(f"{path}: expected 3 numbers") from None
    _check(v.shape == (3,) and bool(np.all(np.isfinite(v))), f"{path}: expected 3 finite numbers")
    return v


def _parse_rotation(value: Any, path: str) -> NDArray[np.float64]:
    """Quaternion [w,x,y,z] or 3x3 rotation matrix (rows) -> canonical unit quaternion."""
    try:
        a = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise ConfigError(f"{path}: expected a quaternion or a 3x3 matrix") from None
    _check(bool(np.all(np.isfinite(a))), f"{path}: non-finite values")
    if a.shape == (4,):
        _check(
            abs(float(np.linalg.norm(a)) - 1.0) <= QUAT_NORM_TOL,
            f"{path}: quaternion is not normalised (norm {np.linalg.norm(a):.4f})",
        )
        return np.asarray(math3d.quat_canonical(math3d.quat_normalize(a)), dtype=np.float64)
    if a.shape == (3, 3):
        _check(
            bool(np.allclose(a @ a.T, np.eye(3), atol=MATRIX_ORTHO_TOL))
            and float(np.linalg.det(a)) > 0,
            f"{path}: matrix is not a proper rotation",
        )
        return np.asarray(math3d.quat_from_matrix(a), dtype=np.float64)
    raise ConfigError(f"{path}: expected 4 numbers or a 3x3 matrix, got shape {a.shape}")


@dataclass(frozen=True)
class NetworkConfig:
    """``config/network.yaml``."""

    udp: UdpConfig
    phone_sync: PhoneSyncConfig
    mpos: MposConfig
    outputs: OutputsConfig
    phones: tuple[PhoneConfig, ...]
    face: FaceConfig = FaceConfig(enabled=True, port=11111)
    raw: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)

    def phone_by_device(self, device: int) -> PhoneConfig | None:
        """Phone entry for an HCAP ``device`` byte (None if not configured)."""
        return next((p for p in self.phones if p.device == device), None)

    def phone_by_name(self, name: str) -> PhoneConfig | None:
        """Phone entry by name."""
        return next((p for p in self.phones if p.name == name), None)

    def validate(self) -> None:
        """Cross-field checks."""
        for label, port in (
            ("udp.hcap_port", self.udp.hcap_port),
            ("udp.ping_port", self.udp.ping_port),
            ("face.port", self.face.port),
            ("mpos.port", self.mpos.port),
            ("outputs.vmc.port", self.outputs.vmc.port),
        ):
            _check(_port_ok(port), f"{label}: {port} is not a valid port")
        s = self.phone_sync
        _check(s.ping_hz > 0 and s.ping_hz_initial > 0, "phone_sync: ping rates must be > 0")
        _check(s.window_s > 0 and s.min_samples >= 1, "phone_sync: window_s / min_samples")
        _check(self.mpos.rate_hz > 0, "mpos.rate_hz must be > 0")
        vmc, bvh, viz = self.outputs.vmc, self.outputs.bvh, self.outputs.viz
        _check(vmc.rate_hz > 0 and bvh.rate_hz > 0, "outputs: rate_hz must be > 0")
        _check(vmc.root_mode in ("floor", "hips"), "outputs.vmc.root_mode: 'floor' or 'hips'")
        _check(
            vmc.blend_name_style in ("arkit", "pascal"),
            "outputs.vmc.blend_name_style: 'arkit' or 'pascal'",
        )
        _check(
            0.0 <= vmc.rest_arm_abduction_deg <= 90.0,
            "outputs.vmc.rest_arm_abduction_deg must be in [0, 90]",
        )
        _check(bvh.units in ("m", "cm"), "outputs.bvh.units: 'm' or 'cm'")
        _check(bvh.rest_pose in ("N", "T"), "outputs.bvh.rest_pose: 'N' or 'T'")
        _check(
            len(bvh.rotation_order) == 3 and sorted(bvh.rotation_order.upper()) == ["X", "Y", "Z"],
            "outputs.bvh.rotation_order must be a permutation of XYZ",
        )
        _check(viz.fps > 0 and viz.trail_s >= 0 and viz.view_radius_m > 0, "outputs.viz values")
        names = [p.name for p in self.phones]
        _check(len(set(names)) == len(names), "phones: duplicate names")
        devices = [p.device for p in self.phones]
        _check(len(set(devices)) == len(devices), "phones: duplicate device ids")


# =========================================================================== solver.yaml
@dataclass(frozen=True)
class BuffersConfig:
    """Ingestion ring buffers."""

    capacity_s: float
    stale_ms: float
    max_extrapolation_ms: float
    max_gap_ms: float
    phone_max_rate_hz: float = 120.0  #: upper bound of the phone HCAP rate (sizes the ring)
    stats_window_s: float = 1.0  #: window of the per-source rate / latency statistics


@dataclass(frozen=True)
class TimesyncConfig:
    """Receiver and phone time mapping (see ``docs/notes/ingestion.md`` for the algorithms)."""

    rx_fit_window_s: float
    rx_fit_min_samples: int
    rx_fit_min_delay_fraction: float
    rx_fit_max_drift_ppm: float
    phone_offset_window_s: float
    phone_max_rtt_ms: float
    # -- receiver clock (TIME frames) ---------------------------------------------------------
    rx_fit_min_span_s: float = 2.0  #: below this window span the drift is not estimated (0 ppm)
    rx_fit_min_select: int = 5  #: lowest-delay points used at least, whatever the fraction
    rx_reject_delay_ms: float = 20.0  #: later than the fit by this much: delay spike, ignored
    rx_reject_early_ms: float = 5.0  #: earlier than the fit by this much: relock candidate
    rx_relock_samples: int = 5  #: consecutive consistent candidates that force a re-lock
    rx_relock_consistency_ms: float = 10.0  #: max spread of the candidates' offsets
    rx_map_max_backstep_us: float = 2000.0  #: emitted sample time may step back at most this
    rx_sample_max_latency_ms: float = 500.0  #: older (at arrival) mapped samples are implausible
    rx_sample_max_future_ms: float = 5.0  #: mapped samples later than arrival + this: implausible
    rx_pending_max_samples: int = 4096  #: samples held while the receiver clock is not ready
    rx_pending_max_ms: float = 2000.0  #: ... for at most this long (log time)
    # -- phone clock (HPNG/HPOG) -----------------------------------------------------------------
    phone_fit_fraction: float = 0.3  #: lowest-RTT fraction of the window used for the fit
    phone_drift_min_span_s: float = 10.0  #: below this window span the drift is not estimated
    phone_max_drift_ppm: float = 200.0  #: fitted drift beyond this is clamped
    phone_relock_ms: float = 500.0  #: offset step beyond this is a relock candidate
    phone_relock_samples: int = 3  #: consecutive consistent candidates that force a re-lock
    phone_map_max_backstep_us: float = 2000.0  #: emitted phone sample time may step back this much
    phone_sample_max_latency_ms: float = 1000.0  #: older (at arrival) mapped samples: implausible
    phone_sample_max_future_ms: float = 20.0  #: later than arrival + this: implausible
    phone_pending_max_samples: int = 512  #: HCAP samples held while the phone clock is not ready
    phone_pending_max_ms: float = 3000.0  #: ... for at most this long (log time)


@dataclass(frozen=True)
class HeadingPoseConfig:
    """Heading pose (B/C): expected sign of the world-X component of the rotation vector."""

    axis_sign: dict[str, int]


@dataclass(frozen=True)
class HeadingConfig:
    """Heading-pose parameters."""

    min_rotation_deg: float
    max_axis_tilt_deg: float
    min_quality_rotation_deg: float
    poses: dict[str, HeadingPoseConfig]


@dataclass(frozen=True)
class PhoneAlignmentConfig:
    """Phone AR-world -> W alignment."""

    min_tracking_state: int
    min_samples: int = 30
    max_tilt_residual_deg: float = 10.0
    refine_rotation: bool = False


@dataclass(frozen=True)
class PivotFitConfig:
    """Lever-arm pivot fit."""

    enabled: bool
    min_rotation_deg: float
    pose: str = "P"


@dataclass(frozen=True)
class CalibrationConfig:
    """Calibration (SPEC 9.3)."""

    still_duration_s: float
    still_gyro_max_rads: float
    still_quat_std_deg: float
    heading: HeadingConfig
    phone_alignment: PhoneAlignmentConfig
    pivot_fit: PivotFitConfig
    window_margin_s: float = 0.25
    min_window_samples: int = 30
    outlier_k_mad: float = 4.0
    outlier_floor_deg: float = 0.5


@dataclass(frozen=True)
class DriftPriorsConfig:
    """Weak zero-mean twist priors (time constants, s)."""

    pelvis_chest_tau_s: float
    shin_foot_tau_s: float
    forearm_hand_tau_s: float
    pelvis_thigh_tau_s: float
    chest_head_tau_s: float = 60.0  #: head vs chest (used when no phone anchors the head)
    chest_upperarm_tau_s: float = 60.0  #: upper arm vs chest (the only link of the arm chain)


@dataclass(frozen=True)
class DriftConfig:
    """Yaw drift correction (SPEC 9.5)."""

    phone_yaw_tau_s: float
    hinge_tau_s: float
    hinge_axis_vertical_max_deg: float
    hinge_min_flexion_deg: float
    hinge_min_angular_speed_rads: float
    priors: DriftPriorsConfig
    max_correction_rate_deg_s: float
    enabled: bool = True  #: False -> delta = identity (for comparisons)
    phone_min_tracking_state: int = 2  #: phone yaw anchor only with this tracking state or better
    phone_max_rate_rads: float = 3.0  #: gate: mount segment turning faster -> no phone yaw update
    phone_max_error_deg: float = 45.0  #: larger phone/IMU yaw disagreement: treated as an outlier
    hinge_min_sensitivity: float = 0.25  #: gate: |d(constraint)/d(yaw)| below this -> skip
    freeze_at_rest: bool = True  #: no relative-yaw updates on edges with a node at rest
    chain_tau_s: float = 5.0  #: low-pass of the chain.py corrections fed into the edges
    max_lean_deg: float = 2.0  #: bound of the accumulated lean correction per segment


@dataclass(frozen=True)
class ContactsConfig:
    """Foot contact detector (SPEC 9.6)."""

    min_stance_ms: float
    window_ms: float
    gyro_enter_rads: float
    gyro_exit_rads: float
    acc_dev_enter_ms2: float
    acc_dev_exit_ms2: float
    height_enter_m: float
    height_exit_m: float
    fallback_to_shin: bool
    fsr_hook: bool
    height_step_allowance_m: float = 0.25  #: extra height a stance foot may have (stairs)
    pivot_switch_m: float = 0.01  #: heel/ball height difference that moves the pinned point
    require_support: bool = True  #: never both feet in swing unless the pelvis is in free fall
    shin_threshold_scale: float = 2.0  #: gyro/acc thresholds x this when the shin node is used
    landing_height_m: float = 0.10  #: at the end of a flight feet lower than this land at once
    flight_min_ms: float = 20.0  #: pelvis free fall must last this long to count as flight
    stance_ignore_pitch_rate: bool = True  #: stance exit ignores rolling about the lateral axis
    foot_speed_enter_ms: float = 0.25  #: kinematic foot speed below this: early stance entry
    foot_speed_max_ms: float = 0.8  #: kinematic foot speed above this: no stance entry
    stationary_exit_factor: float = 2.0  #: acc exit threshold x this while the foot is still
    fsr_threshold: float = 0.5  #: FSR stance probability above this -> stance (fsr_hook)
    fsr_max_age_ms: float = 50.0  #: older FSR readings are ignored


@dataclass(frozen=True)
class RootKfConfig:
    """Root position Kalman filter (SPEC 9.7)."""

    gravity_ms2: float
    accel_noise_ms2: float
    phone_sigma_m: float
    phone_limited_inflation: float
    innovation_gate_chi2: float
    stance_sigma_base_m: float
    stance_sigma_growth_m_per_s: float
    zupt_sigma_ms: float
    flight_acc_g: float
    ground_follow_phone: bool
    initial_pos_sigma_m: float
    initial_vel_sigma_ms: float
    flight_accel_noise_ms2: float = 0.3  #: process noise in flight (ballistic, well known)
    no_accel_noise_ms2: float = 3.0  #: process noise when no pelvis/chest acceleration exists
    secondary_phone_sigma_factor: float = 2.0  #: sigma x this for the non-preferred phone
    phone_gate_reset_s: float = 1.0  #: phone rejected this long -> accept it and re-init
    stance_sigma_max_m: float = 0.05  #: cap of the growing stance noise
    ground_snap_m: float = 0.08  #: new stance within this of the ground height -> on the ground
    phone_ground_max_age_s: float = 0.5  #: ground follows the phone only if this recent
    no_phone_steps: bool = False  #: without phone: accept kinematic step heights (else hold)
    stats_window_s: float = 2.0  #: window of the innovation statistics
    zupt_sigma_rate_factor: float = 0.1  #: ZUPT sigma += this x sum |omega_b x r_b| of the leg
    innovation_gate_hard_factor: float = 25.0  #: NIS > gate x this: outlier (else soft gate)
    pin_follow_soft_gate: bool = True  #: soft-gated phone update also shifts the stance pins


@dataclass(frozen=True)
class ChainConfig:
    """Chain consistency (SPEC 9.8)."""

    enabled: bool
    damping: float
    max_yaw_correction_deg: float
    max_lean_correction_deg: float
    min_residual_m: float
    lean: bool = True  #: also estimate lean (tilt) corrections of pelvis / thigh / shin
    max_residual_m: float = 0.25  #: larger residuals are not plausible orientation errors: skip
    min_stance_ms: float = 100.0  #: stance must be this old before its residual is used


@dataclass(frozen=True)
class PipelineConfig:
    """Pipeline orchestration (SPEC 9.2, 9.9).  Defaults apply when the YAML has no section."""

    pre_calibration_output: bool = True  #: emit frames before calibration (stats calibrated=0)
    online_calibration: bool = True  #: solve the calibration from calib_pose events in the stream
    calibration_file: str | None = None  #: calibration JSON loaded at start (relative: config dir)
    imu_vector_delay_ms: float = 4.0  #: acc/gyr are means over the 10 ms ending at the stamp
    phone_time_offset_ms: float = 0.0  #: capture->timestamp delay of the phones (added)
    stats_period_ticks: int = 10  #: per-node buffer statistics recomputed every n ticks
    realign_window_s: float = 0.5  #: phone world re-alignment (after a reset) averaging window
    realign_on_start: bool = False  #: supplied calibration: align phone worlds at first tracking
    node_hold_ms: float = 200.0  #: a node gap this short keeps its last orientation (not parent's)


@dataclass(frozen=True)
class SolverConfig:
    """``config/solver.yaml``."""

    tick_hz: int
    latency_ms: float
    buffers: BuffersConfig
    timesync: TimesyncConfig
    calibration: CalibrationConfig
    drift: DriftConfig
    contacts: ContactsConfig
    root_kf: RootKfConfig
    chain: ChainConfig
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    raw: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)

    @property
    def tick_period_us(self) -> int:
        """Solver tick period in microseconds."""
        return round(US_PER_S / self.tick_hz)

    @property
    def latency_us(self) -> int:
        """Render latency in microseconds (sources are evaluated at ``t_tick - latency``)."""
        return round(self.latency_ms * US_PER_MS)

    def validate(self) -> None:
        """Cross-field checks."""
        _check(self.tick_hz > 0, "tick_hz must be > 0")
        _check(self.latency_ms >= 0, "latency_ms must be >= 0")
        _check(self.buffers.capacity_s > 0, "buffers.capacity_s must be > 0")
        for pose, cfg in self.calibration.heading.poses.items():
            for seg, sign in cfg.axis_sign.items():
                _check(
                    seg in SEGMENTS, f"calibration.heading.poses.{pose}: unknown segment '{seg}'"
                )
                _check(sign in (-1, 1), f"calibration.heading.poses.{pose}.{seg}: sign must be +-1")
        c = self.contacts
        _check(c.gyro_enter_rads <= c.gyro_exit_rads, "contacts: gyro enter must be <= exit")
        _check(c.acc_dev_enter_ms2 <= c.acc_dev_exit_ms2, "contacts: acc_dev enter must be <= exit")
        _check(c.height_enter_m <= c.height_exit_m, "contacts: height enter must be <= exit")
        _check(c.min_stance_ms >= 0, "contacts.min_stance_ms must be >= 0")
        k = self.root_kf
        _check(k.phone_sigma_m > 0 and k.stance_sigma_base_m > 0, "root_kf: sigmas must be > 0")
        _check(k.gravity_ms2 > 0, "root_kf.gravity_ms2 must be > 0")
        _check(k.stance_sigma_max_m >= k.stance_sigma_base_m, "root_kf: stance sigma max < base")
        d = self.drift
        for name in ("phone_yaw_tau_s", "hinge_tau_s", "chain_tau_s"):
            _check(getattr(d, name) > 0, f"drift.{name} must be > 0")
        for name, tau in vars(d.priors).items():
            _check(tau > 0, f"drift.priors.{name} must be > 0")
        _check(d.max_correction_rate_deg_s > 0, "drift.max_correction_rate_deg_s must be > 0")
        _check(self.chain.damping >= 0, "chain.damping must be >= 0")
        _check(self.pipeline.stats_period_ticks >= 1, "pipeline.stats_period_ticks must be >= 1")


# =========================================================================== Config
_SECTION_TYPES: dict[str, type] = {
    "nodes": NodesConfig,
    "body": BodyConfig,
    "network": NetworkConfig,
    "solver": SolverConfig,
}


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return data


def _deep_merge(base: dict[str, Any], over: Mapping[str, Any]) -> dict[str, Any]:
    """Recursive merge: mappings merge key by key, everything else is replaced."""
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class Config:
    """The four config files as typed sections plus the merged raw mappings.

    Attributes: ``nodes``, ``body``, ``network``, ``solver`` (typed), ``config_dir`` (where the
    YAML came from, ``None`` for ``from_dicts`` without a directory).
    """

    nodes: NodesConfig
    body: BodyConfig
    network: NetworkConfig
    solver: SolverConfig

    def __init__(
        self, raw: Mapping[str, Mapping[str, Any]], config_dir: Path | None = None
    ) -> None:
        missing = [n for n in CONFIG_FILES if n not in raw]
        if missing:
            raise ConfigError(f"missing config section(s): {missing}")
        unknown = set(raw) - set(CONFIG_FILES)
        if unknown:
            raise ConfigError(f"unknown config section(s): {sorted(unknown)}")
        self._raw: dict[str, dict[str, Any]] = {
            k: copy.deepcopy(dict(raw[k])) for k in CONFIG_FILES
        }
        self.config_dir = config_dir
        for name in CONFIG_FILES:
            section = _build(_SECTION_TYPES[name], self._raw[name], name)
            section.validate()
            setattr(self, name, section)

    # -- construction --------------------------------------------------------------------------
    @classmethod
    def load(
        cls,
        config_dir: str | Path | None = None,
        overrides: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> Config:
        """Load the four YAML files from ``config_dir`` (default: repo ``config/``).

        ``overrides`` is ``{"solver": {"latency_ms": 60.0}, ...}``, deep-merged over the files.
        """
        directory = Path(config_dir) if config_dir is not None else default_config_dir()
        raw = {name: _read_yaml(directory / f"{name}.yaml") for name in CONFIG_FILES}
        return cls(cls._apply_overrides(raw, overrides), directory)

    @classmethod
    def from_dicts(
        cls,
        nodes: Mapping[str, Any] | None = None,
        body: Mapping[str, Any] | None = None,
        network: Mapping[str, Any] | None = None,
        solver: Mapping[str, Any] | None = None,
        *,
        config_dir: str | Path | None = None,
        overrides: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> Config:
        """Build from in-memory dicts; sections left ``None`` are read from ``config_dir``."""
        given = {"nodes": nodes, "body": body, "network": network, "solver": solver}
        directory = Path(config_dir) if config_dir is not None else default_config_dir()
        raw: dict[str, dict[str, Any]] = {}
        for name in CONFIG_FILES:
            src = given[name]
            raw[name] = dict(src) if src is not None else _read_yaml(directory / f"{name}.yaml")
        return cls(cls._apply_overrides(raw, overrides), None if all(given.values()) else directory)

    @staticmethod
    def _apply_overrides(
        raw: dict[str, dict[str, Any]], overrides: Mapping[str, Mapping[str, Any]] | None
    ) -> dict[str, dict[str, Any]]:
        if not overrides:
            return raw
        bad = set(overrides) - set(CONFIG_FILES)
        if bad:
            raise ConfigError(f"overrides: unknown file(s) {sorted(bad)}; use {CONFIG_FILES}")
        return {k: _deep_merge(v, overrides[k]) if k in overrides else v for k, v in raw.items()}

    def with_overrides(self, overrides: Mapping[str, Mapping[str, Any]]) -> Config:
        """A new ``Config`` with ``overrides`` deep-merged over the current raw data."""
        return Config(self._apply_overrides(self.raw(), overrides), self.config_dir)

    # -- access --------------------------------------------------------------------------------
    def raw(self) -> dict[str, dict[str, Any]]:
        """Deep copy of the merged raw mappings, keyed by file name (suitable for dumping)."""
        return copy.deepcopy(self._raw)

    def get(self, file: str, dotted_path: str, default: Any = _MISSING) -> Any:
        """Look up ``a.b.c`` in the merged raw data of ``file``; list items by integer index.

        Returns ``default`` if given, else raises :class:`ConfigError` when the path is absent.
        """
        if file not in self._raw:
            raise ConfigError(f"unknown config file '{file}'")
        node: Any = self._raw[file]
        for part in dotted_path.split("."):
            if isinstance(node, Mapping) and part in node:
                node = node[part]
            elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
                node = node[int(part)]
            elif default is not _MISSING:
                return default
            else:
                raise ConfigError(f"{file}.yaml: no such key '{dotted_path}' (stopped at '{part}')")
        return copy.deepcopy(node)
