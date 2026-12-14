"""Shared host data types (SPEC section 9.1) -- binding; extend, never change."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Segment names in node_id / segment-index order (SPEC section 2).
SEGMENTS: tuple[str, ...] = (
    "pelvis",
    "chest",
    "head",
    "L_thigh",
    "R_thigh",
    "L_shin",
    "R_shin",
    "L_upperarm",
    "R_upperarm",
    "L_forearm",
    "R_forearm",
    "L_foot",
    "R_foot",
    "L_hand",
    "R_hand",
)
N_SEG: int = 15


@dataclass(frozen=True)
class ImuSample:
    """One decoded 0x10 frame, after time mapping."""

    node_id: int
    seq: int
    t_us: int  # host time, us
    q: np.ndarray  # (4,) sensor->Wi
    acc: np.ndarray  # (3,) m/s^2, sensor frame, specific force
    gyr: np.ndarray  # (3,) rad/s, sensor frame
    flags: int
    batt_v: float
    temp_c: int
    rssi: int


@dataclass(frozen=True)
class PhoneSample:
    """One decoded HCAP, converted to Z-up, host time."""

    device: int
    seq: int
    t_us: int
    pos: np.ndarray  # (3,) phone position in its AR world, Z-up
    quat: np.ndarray  # (4,) phone->AR world (Z-up)
    tracking_state: int
    tracking_reason: int
    face_tracked: bool
    blendshapes: np.ndarray | None  # (52,)


@dataclass
class PoseFrame:
    """Solver output, one per 100 Hz tick."""

    t_us: int
    root_pos: np.ndarray  # (3,) pelvis joint in W
    seg_quat: np.ndarray  # (15,4) segment->W
    valid: np.ndarray  # (15,) bool -- node data fresh at this tick
    contacts: np.ndarray  # (2,) L,R foot contact probability
    blendshapes: np.ndarray | None
    stats: dict[str, float]  # packet loss, latency, KF innovations ...
