"""Simulator parameters (``config/sim.yaml``), loaded with the same strict rules as
:mod:`mocap.config` (unknown keys raise).  Every field has a default equal to the shipped YAML so
``SimParams()`` works without the file; the YAML is the documented source of truth.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ..config import ConfigError, _build, _deep_merge, default_config_dir

SIM_CONFIG_FILE: str = "sim.yaml"


@dataclass(frozen=True)
class TimingParams:
    """Rates and session timing."""

    imu_hz: int = 500  #: node IMU / fusion rate
    gt_decimation: int = 5  #: ground truth stored every n-th IMU sample (5 -> node sample instants)
    preroll_s: float = 3.0  #: static N-pose before t=0 (VQF warm-up), not emitted
    lead_in_s: float = 0.5  #: log starts this long before the first sample
    tail_s: float = 0.3  #: records continue this long after the last sample
    host_start_us: int = 5_000_000_000  #: host monotonic clock at the log start (+ random jitter)
    host_start_jitter_us: int = 1_000_000_000


@dataclass(frozen=True)
class ImuErrorParams:
    """MPU6050-like sensor errors and the on-node calibration that removes most of them."""

    gyro_noise_dps: float = 0.07  #: white noise std per 500 Hz sample
    accel_noise_mg: float = 6.0
    gyro_bias_dps: float = 2.0  #: raw turn-on bias std (per axis)
    gyro_bias_tempco_dps_per_c: float = 0.03  #: raw bias temperature coefficient std (per axis)
    gyro_scale_error: float = 0.03  #: raw per-axis scale error, uniform in +-this
    accel_bias_mg: float = 40.0
    accel_scale_error: float = 0.02
    temp_start_c: float = 27.0
    temp_rise_c: float = 8.0  #: warm-up after power-on (exponential)
    temp_tau_s: float = 400.0
    temp_spread_c: float = 2.0  #: per-node offset std
    powered_s: float = 60.0  #: node power-on time before the session starts
    cal_gyro_bias_residual_dps: float = 0.04  #: std of the bias left after firmware calibration
    cal_gyro_scale_residual: float = 0.002  #: per-axis scale left after the turn calibration
    cal_tempco_residual_fraction: float = 0.2  #: share of the temperature drift not compensated
    cal_accel_bias_residual_mg: float = 8.0
    cal_accel_scale_residual: float = 0.003
    lever_jitter_m: float = 0.01  #: random offset of each node from its nominal mount point


@dataclass(frozen=True)
class NodeParams:
    """Node hardware/firmware constants that are not in ``nodes.yaml``."""

    batt_start_v: float = 4.1
    batt_start_spread_v: float = 0.05
    batt_drain_v_per_h: float = 0.25
    rssi_min_dbm: int = -72
    rssi_max_dbm: int = -45
    rssi_noise_db: float = 2.0
    random_yaw: bool = True  #: extra random yaw of each node's VQF world frame Wi
    vqf_rest_bias: bool = True
    vqf_motion_bias: bool = True


@dataclass(frozen=True)
class RadioParams:
    """ESP-NOW link, receiver clock and UART/USB delivery."""

    frame_loss_min: float = 0.0  #: per-node NODE_FRAME loss probability, uniform in [min, max]
    frame_loss_max: float = 0.03
    loss_burst_len: float = 1.5  #: mean length of loss bursts in frames (Gilbert model; 1 = iid)
    tx_processing_us: int = 150  #: node: slot start -> frame on air
    airtime_us: int = 250  #: frame on air -> receiver callback
    rx_drift_ppm_std: float = 25.0  #: receiver crystal vs host clock
    uart_baud: int = 921_600
    uart_bits_per_byte: int = 10  #: 8N1
    usb_latency_us: int = 1_000  #: USB bridge + OS, minimum
    usb_jitter_us: float = 800.0  #: exponential extra delay (mean)
    usb_spike_prob: float = 0.002  #: probability of a delayed USB transfer
    usb_spike_us: float = 15_000.0  #: mean extra delay of a spike


@dataclass(frozen=True)
class PhoneParams:
    """Phone (AR pose source) model."""

    rate_hz: float = 60.0
    frame_jitter_ms: float = 0.5
    pos_noise_m: float = 0.002
    rot_noise_deg: float = 0.15
    drift_pos_m_per_sqrt_s: float = 0.0008  #: random-walk drift of the AR world origin
    drift_yaw_deg_per_sqrt_s: float = 0.03  #: random-walk drift of the AR world yaw
    limited_noise_factor: float = 5.0  #: noise multiplier while tracking is LIMITED
    clock_offset_min_s: float = 100.0  #: phone monotonic clock at host time 0, uniform range
    clock_offset_max_s: float = 50_000.0
    clock_drift_ppm_std: float = 20.0
    latency_ms: float = 25.0  #: AR frame timestamp -> datagram at the host, minimum
    jitter_ms: float = 4.0  #: exponential extra delay (mean)
    loss: float = 0.01
    ping_one_way_ms: float = 2.5  #: HPNG/HPOG one-way minimum
    ping_jitter_ms: float = 2.0
    ping_loss: float = 0.02
    reply_processing_ms: float = 0.3
    dropout_rate_per_min: float = 0.0  #: tracking dropouts during the motion part (Poisson)
    dropout_min_s: float = 0.3
    dropout_max_s: float = 1.5
    dropout_not_available_fraction: float = 0.3  #: rest of the dropouts are LIMITED
    world_reset_after_dropout_fraction: float = 0.0  #: share of NOT_AVAILABLE dropouts that reset
    mount_rot_error_deg: float = 0.0  #: true mount deviates from the nominal R_seg_phone by this
    mount_pos_error_m: float = 0.0
    origin_range_m: float = 3.0  #: AR world origin uniform within +-this of the start position
    blendshape_rate_hz: float = 0.4  #: dominant frequency of the synthetic face animation
    blink_period_s: float = 4.0
    blink_duration_s: float = 0.15


@dataclass(frozen=True)
class CalibSeqParams:
    """Calibration sequence N -> B -> N -> C -> N and its poses."""

    n_first_hold_s: float = 3.6
    hold_s: float = 2.6  #: B, C and the later N holds
    transition_s: float = 1.2
    tiptoe_transition_s: float = 0.8
    window_margin_s: float = 0.2  #: calib_pose window inside the hold (each end)
    operator_delay_s: float = 0.3  #: event record written this long after t1
    b_crouch_m: float = 0.12
    b_hip_back_m: float = 0.05
    b_pelvis_tilt_deg: float = 30.0
    b_chest_tilt_deg: float = 35.0
    b_head_tilt_deg: float = 35.0
    b_arm_raise_deg: float = 90.0
    c_heel_raise_deg: float = 32.0
    pose_noise_deg: float = 0.0  #: random per-segment deviation from the ideal poses


@dataclass(frozen=True)
class WalkParams:
    """Walking (square and stairs)."""

    step_length_m: float = 0.55
    step_time_s: float = 0.55
    double_support_fraction: float = 0.25
    pelvis_drop_m: float = 0.05
    settle_s: float = 0.8
    bob_m: float = 0.012
    sway_m: float = 0.025
    swing_clearance_m: float = 0.06
    arm_swing_deg: float = 25.0
    elbow_bend_deg: float = 15.0
    torso_twist_deg: float = 6.0
    square_side_m: float = 5.0
    corner_steps: int = 2
    stair_count: int = 4
    stair_rise_m: float = 0.17
    stair_run_m: float = 0.30
    stair_approach_steps: int = 2
    stair_clearance_m: float = 0.10


@dataclass(frozen=True)
class JumpParams:
    """Vertical jumps (push-off/landing durations follow from height and crouch)."""

    count: int = 3
    height_m: float = 0.25  #: pelvis rise during flight
    crouch_m: float = 0.15
    crouch_s: float = 0.6
    recover_s: float = 0.7
    rest_s: float = 0.8
    arm_swing_deg: float = 60.0


@dataclass(frozen=True)
class DanceParams:
    """Dance-like sequence: side steps with arm swings, a pirouette, a jump, windmills."""

    side_step_m: float = 0.35
    step_time_s: float = 0.6
    arm_swing_deg: float = 70.0
    arm_rate_hz: float = 1.2
    torso_twist_deg: float = 25.0
    spin_turns: float = 2.0
    spin_time_s: float = 1.6
    releve_deg: float = 30.0
    windmill_hz: float = 1.0
    windmill_s: float = 4.0
    head_nod_deg: float = 15.0


@dataclass(frozen=True)
class ElbowParams:
    """Elbow-flexion sweep with holds at known angles."""

    angles_deg: tuple[float, ...] = (0.0, 30.0, 60.0, 90.0, 120.0, 60.0, 0.0)
    hold_s: float = 1.0
    transition_s: float = 0.8
    upperarm_raise_deg: float = 30.0  #: second pass with the upper arms raised forward


@dataclass(frozen=True)
class StaticParams:
    """Static stand."""

    duration_s: float = 10.0
    sway_deg: float = 0.3
    sway_hz: float = 0.25


@dataclass(frozen=True)
class SimParams:
    """``config/sim.yaml``."""

    timing: TimingParams = field(default_factory=TimingParams)
    imu: ImuErrorParams = field(default_factory=ImuErrorParams)
    node: NodeParams = field(default_factory=NodeParams)
    radio: RadioParams = field(default_factory=RadioParams)
    phone: PhoneParams = field(default_factory=PhoneParams)
    calib: CalibSeqParams = field(default_factory=CalibSeqParams)
    walk: WalkParams = field(default_factory=WalkParams)
    jump: JumpParams = field(default_factory=JumpParams)
    dance: DanceParams = field(default_factory=DanceParams)
    elbow: ElbowParams = field(default_factory=ElbowParams)
    static: StaticParams = field(default_factory=StaticParams)
    #: nominal sensor positions in segment frames (m, for a 1.75 m subject; scaled by height)
    mount_points: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)


#: Clean-sensor overrides (``--clean``): no noise, bias, scale error, loss or phone noise.
CLEAN_OVERRIDES: dict[str, dict[str, Any]] = {
    "imu": {
        "gyro_noise_dps": 0.0,
        "accel_noise_mg": 0.0,
        "gyro_bias_dps": 0.0,
        "gyro_bias_tempco_dps_per_c": 0.0,
        "gyro_scale_error": 0.0,
        "accel_bias_mg": 0.0,
        "accel_scale_error": 0.0,
        "cal_gyro_bias_residual_dps": 0.0,
        "cal_gyro_scale_residual": 0.0,
        "cal_accel_bias_residual_mg": 0.0,
        "cal_accel_scale_residual": 0.0,
    },
    "radio": {"frame_loss_min": 0.0, "frame_loss_max": 0.0},
    "phone": {
        "pos_noise_m": 0.0,
        "rot_noise_deg": 0.0,
        "drift_pos_m_per_sqrt_s": 0.0,
        "drift_yaw_deg_per_sqrt_s": 0.0,
        "loss": 0.0,
        "ping_loss": 0.0,
    },
}


def load_sim_params(
    path: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
    clean: bool = False,
) -> SimParams:
    """Load ``sim.yaml`` (default: ``<config dir>/sim.yaml``; built-in defaults if absent),
    deep-merge ``overrides`` (and :data:`CLEAN_OVERRIDES` if ``clean``)."""
    p = Path(path) if path is not None else default_config_dir() / SIM_CONFIG_FILE
    data: dict[str, Any] = {}
    if p.is_file():
        loaded = yaml.safe_load(p.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ConfigError(f"{p}: top level must be a mapping")
        data = loaded
    elif path is not None:
        raise ConfigError(f"sim config not found: {p}")
    if clean:
        data = _deep_merge(data, CLEAN_OVERRIDES)
    if overrides:
        data = _deep_merge(data, overrides)
    params: SimParams = _build(SimParams, copy.deepcopy(data), "sim")
    return params
