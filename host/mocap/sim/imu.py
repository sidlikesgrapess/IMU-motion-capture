"""MPU6050-like sensor model and the node's on-board processing (SPEC 9.10, docs/notes/firmware.md).

Per node ``i`` on segment ``i``:

* a fixed random mounting rotation ``m_i`` (sensor -> segment, uniform on SO(3)) and a lever arm
  ``r_i`` (nominal mount point from ``sim.yaml`` scaled by height + random jitter);
* true sensor orientation ``q_WS = q_seg (x) m_i^-1`` and position ``p = origin + R(q_seg) r_i``;
* true gyro = body rate between consecutive 500 Hz samples, ``rotvec(q_k^-1 q_k+1) / dt`` (so
  integrating it reproduces the orientation exactly); true specific force
  ``f = R_WS^T (a_W + g e_z)`` with ``a_W`` the second difference of ``p`` (includes the
  centripetal/tangential terms of the lever arm);
* raw errors: per-axis scale error, turn-on bias, temperature-dependent bias (warming node),
  white noise, int16 quantisation at +-2000 dps / +-16 g with saturation;
* on-node processing like the firmware: calibration (bias, temperature table, scale) with a
  configurable residual, VQF 6D at 500 Hz (rest + motion bias estimation), an extra random yaw of
  the node world frame Wi, and the 10 ms records: quaternion at the instant, mean acc / gyro over
  the 5 samples ending at the instant (gyro minus VQF's bias estimate, firmware note 5), flags
  (``at_rest`` from the variance detector of firmware note 6, saturation > 98 % FS).

Sample instants are multiples of 10 000 µs of the *unwrapped* receiver time and ``seq`` is the
grid index ``(t / 10000) mod 65536`` shared by all nodes (firmware notes 2 and 3).  The DLPF is
modelled as ideal (no group delay), which is what the firmware's 2 ms timestamp shift achieves:
``t_us`` is the physical instant (firmware note 7).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from vqf import VQF

from .. import math3d
from ..config import NodesConfig
from ..protocol import (
    SAMPLE_FLAG_ACCEL_SATURATED,
    SAMPLE_FLAG_AT_REST,
    SAMPLE_FLAG_GYRO_SATURATED,
    STANDARD_GRAVITY,
)
from ..skeleton import SEGMENT_ORIGIN_BONE, Skeleton
from ..types import N_SEG, SEGMENTS
from .params import ImuErrorParams, NodeParams, SimParams

FloatArray = NDArray[np.float64]

INT16_FS: int = 32768  #: full-scale counts of the MPU6050 int16 outputs
NOMINAL_HEIGHT_M: float = 1.75  #: height the mount points in sim.yaml are written for
#: firmware at_rest detector (firmware note 6)
REST_WINDOW_S: float = 0.5
REST_GYRO_RANGE_DPS: float = 1.0
REST_ACCEL_RANGE_G: float = 0.030
REST_NORM_TOL_G: float = 0.1
#: Seq field width (uint16)
SEQ_MOD: int = 1 << 16

DEFAULT_MOUNT_POINTS: dict[str, tuple[float, float, float]] = {
    "pelvis": (0.0, 0.10, 0.06),
    "chest": (0.0, -0.11, 0.17),
    "head": (0.0, 0.11, 0.10),
    "L_thigh": (0.09, 0.0, -0.21),
    "R_thigh": (-0.09, 0.0, -0.21),
    "L_shin": (0.0, -0.05, -0.17),
    "R_shin": (0.0, -0.05, -0.17),
    "L_upperarm": (0.05, 0.0, -0.16),
    "R_upperarm": (-0.05, 0.0, -0.16),
    "L_forearm": (0.035, 0.0, -0.20),
    "R_forearm": (-0.035, 0.0, -0.20),
    "L_foot": (0.0, -0.06, -0.01),
    "R_foot": (0.0, -0.06, -0.01),
    "L_hand": (0.025, 0.0, -0.05),
    "R_hand": (-0.025, 0.0, -0.05),
}


def random_rotation(rng: np.random.Generator, n: int | None = None) -> FloatArray:
    """Uniformly distributed unit quaternion(s) (canonical sign)."""
    q = rng.normal(size=(4,) if n is None else (n, 4))
    return math3d.quat_canonical(math3d.quat_normalize(q))


@dataclass
class NodeErrors:
    """Fixed random properties of one node."""

    mount: FloatArray  # (4,) sensor -> segment (the true q_off)
    lever: FloatArray  # (3,) sensor position in the segment frame
    wi_yaw: float  # extra yaw of Wi (rad)
    gyro_scale: FloatArray  # (3,) raw scale error
    gyro_bias_dps: FloatArray  # (3,)
    gyro_tempco: FloatArray  # (3,) dps / degC
    acc_scale: FloatArray
    acc_bias_g: FloatArray
    cal_gyro_bias_dps: FloatArray  # firmware's estimate of the bias at temp_ref
    cal_gyro_scale: FloatArray
    cal_tempco: FloatArray
    cal_acc_bias_g: FloatArray
    cal_acc_scale: FloatArray
    temp_offset_c: float
    batt_v0: float
    rssi_dbm: float


def draw_node_errors(
    rng: np.random.Generator, imu: ImuErrorParams, node: NodeParams, lever_nominal: FloatArray
) -> NodeErrors:
    """Draw the fixed properties of one node."""
    gs = rng.uniform(-imu.gyro_scale_error, imu.gyro_scale_error, 3)
    gb = rng.normal(0.0, imu.gyro_bias_dps, 3)
    tc = rng.normal(0.0, imu.gyro_bias_tempco_dps_per_c, 3)
    acs = rng.uniform(-imu.accel_scale_error, imu.accel_scale_error, 3)
    ab = rng.normal(0.0, imu.accel_bias_mg * 1e-3, 3)
    return NodeErrors(
        mount=random_rotation(rng),
        lever=lever_nominal + rng.normal(0.0, imu.lever_jitter_m, 3),
        wi_yaw=float(rng.uniform(-math.pi, math.pi)) if node.random_yaw else 0.0,
        gyro_scale=gs,
        gyro_bias_dps=gb,
        gyro_tempco=tc,
        acc_scale=acs,
        acc_bias_g=ab,
        cal_gyro_bias_dps=gb + rng.normal(0.0, imu.cal_gyro_bias_residual_dps, 3),
        cal_gyro_scale=gs + rng.normal(0.0, imu.cal_gyro_scale_residual, 3),
        cal_tempco=tc * (1.0 - imu.cal_tempco_residual_fraction),
        cal_acc_bias_g=ab + rng.normal(0.0, imu.cal_accel_bias_residual_mg * 1e-3, 3),
        cal_acc_scale=acs + rng.normal(0.0, imu.cal_accel_scale_residual, 3),
        temp_offset_c=float(rng.normal(0.0, imu.temp_spread_c)),
        batt_v0=float(node.batt_start_v + rng.normal(0.0, node.batt_start_spread_v)),
        rssi_dbm=float(rng.uniform(node.rssi_min_dbm, node.rssi_max_dbm)),
    )


@dataclass
class NodeTruthKinematics:
    """True sensor kinematics on the 500 Hz grid (for tests)."""

    q_ws: FloatArray  # (T, 4) sensor -> W
    gyr: FloatArray  # (T, 3) rad/s, sensor frame
    acc: FloatArray  # (T, 3) m/s^2 specific force, sensor frame
    pos: FloatArray  # (T, 3) sensor position in W


def sensor_kinematics(
    skel: Skeleton,
    root: FloatArray,
    seg_quat: FloatArray,
    seg: int,
    err: NodeErrors,
    dt: float,
    joints: FloatArray | None = None,
) -> NodeTruthKinematics:
    """True gyro / specific force / orientation of one node from the segment trajectory."""
    pos_all = skel.fk(root, seg_quat) if joints is None else joints
    origin = pos_all[:, SEGMENT_ORIGIN_BONE[seg]]
    qs = seg_quat[:, seg]
    pos = origin + math3d.quat_rotate(qs, err.lever)
    q_ws = math3d.quat_ensure_continuity(
        math3d.quat_normalize(math3d.quat_multiply(qs, math3d.quat_conjugate(err.mount))), axis=0
    )
    dq = math3d.quat_multiply(math3d.quat_conjugate(q_ws[:-1]), q_ws[1:])
    gyr = np.empty((len(qs), 3))
    gyr[:-1] = math3d.quat_to_rotvec(dq) / dt
    gyr[-1] = gyr[-2]
    a_w = np.empty_like(pos)
    a_w[1:-1] = (pos[2:] - 2.0 * pos[1:-1] + pos[:-2]) / (dt * dt)
    a_w[0] = a_w[1]
    a_w[-1] = a_w[-2]
    f_w = a_w + np.array([0.0, 0.0, STANDARD_GRAVITY])
    acc = math3d.quat_rotate_inverse(q_ws, f_w)
    return NodeTruthKinematics(q_ws, gyr, acc, pos)


@dataclass
class NodeRecords:
    """10 ms node records of all nodes on the common grid (``(N_SEG, n)`` arrays)."""

    instants_rx: NDArray[
        np.int64
    ]  # (n,) unwrapped receiver time of the instants (multiples of 10000)
    q: FloatArray  # (N_SEG, n, 4) sensor -> Wi
    acc: FloatArray  # (N_SEG, n, 3) m/s^2
    gyr: FloatArray  # (N_SEG, n, 3) rad/s
    flags: NDArray[np.int64]  # (N_SEG, n)
    temp_c: NDArray[np.int64]
    batt_v: FloatArray
    rssi: NDArray[np.int64]
    seq: NDArray[np.int64]  # (n,) shared grid index mod 65536
    h_true: FloatArray  # (N_SEG, n, 4) true Wi -> W yaw-ish rotation q_WS (x) q_s^-1
    errors: list[NodeErrors]


def _rest_flags(
    raw_gyr_dps: FloatArray, raw_acc_g: FloatArray, samples_per_block: int, n_window: int
) -> NDArray[np.bool_]:
    """Firmware ``at_rest`` detector on 10 ms block means of raw data (firmware note 6)."""
    nb = raw_gyr_dps.shape[0] // samples_per_block
    gb = raw_gyr_dps[: nb * samples_per_block].reshape(nb, samples_per_block, 3).mean(axis=1)
    ab = raw_acc_g[: nb * samples_per_block].reshape(nb, samples_per_block, 3).mean(axis=1)
    out = np.zeros(nb, dtype=bool)
    if nb < n_window:
        return out
    from numpy.lib.stride_tricks import sliding_window_view

    gw = sliding_window_view(gb, n_window, axis=0)  # (nb-n+1, 3, n)
    aw = sliding_window_view(ab, n_window, axis=0)
    g_ok = np.all(gw.max(axis=-1) - gw.min(axis=-1) < REST_GYRO_RANGE_DPS, axis=-1)
    a_ok = np.all(aw.max(axis=-1) - aw.min(axis=-1) < REST_ACCEL_RANGE_G, axis=-1)
    n_ok = np.abs(np.linalg.norm(ab[n_window - 1 :], axis=-1) - 1.0) < REST_NORM_TOL_G
    out[n_window - 1 :] = g_ok & a_ok & n_ok
    return out


def simulate_nodes(
    skel: Skeleton,
    root: FloatArray,
    seg_quat: FloatArray,
    t_sim_s: FloatArray,
    r_grid: NDArray[np.int64],
    first_record: int,
    params: SimParams,
    nodes_cfg: NodesConfig,
    rng: np.random.Generator,
    enabled: tuple[int, ...] | None = None,
) -> NodeRecords:
    """Run sensor model + firmware processing for all nodes.

    ``root``/``seg_quat``/``t_sim_s`` are the truth on the 500 Hz grid whose receiver times are
    ``r_grid`` (unwrapped µs, step 2000); records are produced at grid indices ``k`` with
    ``r_grid[k] % 10000 == 0`` and ``k >= first_record``.
    """
    imu = params.imu
    fs_hz = params.timing.imu_hz
    dt = float(np.mean(np.diff(t_sim_s)))
    spb = round(fs_hz * nodes_cfg.tdma.sample_period_us / 1e6)  # samples per 10 ms
    gyro_fs = float(nodes_cfg.imu.gyro_range_dps)
    acc_fs = float(nodes_cfg.imu.accel_range_g)
    sat = nodes_cfg.imu.saturation_fraction
    gyro_lsb = INT16_FS / gyro_fs
    acc_lsb = INT16_FS / acc_fs
    period = nodes_cfg.tdma.sample_period_us
    rec_idx = np.flatnonzero((r_grid % period == 0) & (np.arange(len(r_grid)) >= first_record))
    # align blocks: block b covers grid samples rec - spb + 1 .. rec
    scale = skel.height_m / NOMINAL_HEIGHT_M
    mounts = {**DEFAULT_MOUNT_POINTS, **params.mount_points}
    joints = skel.fk(root, seg_quat)
    temp_true = imu.temp_start_c + imu.temp_rise_c * (
        1.0 - np.exp(-(t_sim_s + imu.powered_s) / imu.temp_tau_s)
    )
    n = len(rec_idx)
    out_q = np.zeros((N_SEG, n, 4))
    out_acc = np.zeros((N_SEG, n, 3))
    out_gyr = np.zeros((N_SEG, n, 3))
    out_flags = np.zeros((N_SEG, n), dtype=np.int64)
    out_temp = np.zeros((N_SEG, n), dtype=np.int64)
    out_batt = np.zeros((N_SEG, n))
    out_rssi = np.zeros((N_SEG, n), dtype=np.int64)
    h_true = np.zeros((N_SEG, n, 4))
    errors = []
    node_rng = rng.spawn(N_SEG)
    for i in range(N_SEG):
        r = node_rng[i]
        err = draw_node_errors(r, imu, params.node, np.asarray(mounts[SEGMENTS[i]]) * scale)
        errors.append(err)
        if enabled is not None and i not in enabled:
            continue
        kin = sensor_kinematics(skel, root, seg_quat, i, err, dt, joints)
        temp = temp_true + err.temp_offset_c
        dT = (temp - imu.temp_start_c)[:, None]
        # ---- raw sensor
        g_dps = np.degrees(kin.gyr)
        raw_g = (1.0 + err.gyro_scale) * g_dps + err.gyro_bias_dps + err.gyro_tempco * dT
        raw_g = raw_g + r.normal(0.0, imu.gyro_noise_dps, raw_g.shape)
        cnt_g = np.clip(np.rint(raw_g * gyro_lsb), -INT16_FS, INT16_FS - 1)
        raw_a = (1.0 + err.acc_scale) * kin.acc / STANDARD_GRAVITY + err.acc_bias_g
        raw_a = raw_a + r.normal(0.0, imu.accel_noise_mg * 1e-3, raw_a.shape)
        cnt_a = np.clip(np.rint(raw_a * acc_lsb), -INT16_FS, INT16_FS - 1)
        sat_g = np.any(np.abs(cnt_g) >= sat * INT16_FS, axis=1)
        sat_a = np.any(np.abs(cnt_a) >= sat * INT16_FS, axis=1)
        meas_g = cnt_g / gyro_lsb
        meas_a = cnt_a / acc_lsb
        # ---- firmware calibration
        cal_g = np.radians(
            (meas_g - err.cal_gyro_bias_dps - err.cal_tempco * dT) / (1.0 + err.cal_gyro_scale)
        )
        cal_a = (meas_a - err.cal_acc_bias_g) / (1.0 + err.cal_acc_scale) * STANDARD_GRAVITY
        # ---- VQF 6D
        v = VQF(1.0 / fs_hz)
        v.setRestBiasEstEnabled(params.node.vqf_rest_bias)
        v.setMotionBiasEstEnabled(params.node.vqf_motion_bias)
        res = v.updateBatch(np.ascontiguousarray(cal_g), np.ascontiguousarray(cal_a))
        q_vqf = math3d.quat_multiply(math3d.quat_from_yaw(err.wi_yaw), res["quat6D"])
        gyr_out = cal_g - res["bias"]
        # ---- 10 ms records
        blk = rec_idx[:, None] + np.arange(-spb + 1, 1)[None, :]
        out_q[i] = math3d.quat_canonical(q_vqf[rec_idx])
        out_acc[i] = cal_a[blk].mean(axis=1)
        out_gyr[i] = gyr_out[blk].mean(axis=1)
        flags = np.zeros(n, dtype=np.int64)
        flags |= np.where(sat_a[blk].any(axis=1), SAMPLE_FLAG_ACCEL_SATURATED, 0)
        flags |= np.where(sat_g[blk].any(axis=1), SAMPLE_FLAG_GYRO_SATURATED, 0)
        # rest detector over all complete blocks ending at grid instants
        start = int(rec_idx[0] - spb + 1) % spb
        nwin = round(REST_WINDOW_S * 1e6 / period)
        rest_blocks = _rest_flags(meas_g[start:], meas_a[start:], spb, nwin)
        block_of_rec = (rec_idx - start) // spb
        flags |= np.where(rest_blocks[block_of_rec], SAMPLE_FLAG_AT_REST, 0)
        out_flags[i] = flags
        out_temp[i] = np.rint(temp[rec_idx]).astype(np.int64)
        hours = t_sim_s[rec_idx] / 3600.0
        out_batt[i] = err.batt_v0 - params.node.batt_drain_v_per_h * np.maximum(hours, 0.0)
        out_rssi[i] = np.rint(err.rssi_dbm + r.normal(0.0, params.node.rssi_noise_db, n)).astype(
            np.int64
        )
        h_true[i] = math3d.quat_multiply(kin.q_ws[rec_idx], math3d.quat_conjugate(q_vqf[rec_idx]))
    instants = r_grid[rec_idx]
    return NodeRecords(
        instants_rx=instants,
        q=out_q,
        acc=out_acc,
        gyr=out_gyr,
        flags=out_flags,
        temp_c=out_temp,
        batt_v=out_batt,
        rssi=out_rssi,
        seq=(instants // period) % SEQ_MOD,
        h_true=h_true,
        errors=errors,
    )
