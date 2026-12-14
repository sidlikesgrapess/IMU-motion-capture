"""Shared fixtures for the output-stage tests: simulator ground truth as ``PoseFrame`` s and
hand-built poses."""

from __future__ import annotations

import functools
import math

import numpy as np

from mocap import math3d
from mocap.config import Config
from mocap.outputs.rest import RestPose
from mocap.outputs.truth_frames import frames_from_truth
from mocap.sim import simulate
from mocap.skeleton import BONE, Skeleton
from mocap.types import N_SEG, SEGMENTS, PoseFrame

ARM_SEGMENTS = {
    "L": ("L_upperarm", "L_forearm", "L_hand"),
    "R": ("R_upperarm", "R_forearm", "R_hand"),
}


@functools.lru_cache(maxsize=1)
def default_config() -> Config:
    return Config.load()


@functools.lru_cache(maxsize=1)
def default_skeleton() -> Skeleton:
    return Skeleton.from_config(default_config().body)


@functools.lru_cache(maxsize=4)
def truth(motion: str = "walk") -> dict:
    """Clean 100 Hz ground truth of a simulated session without calibration poses."""
    return simulate(default_config(), motion, clean=True, with_calibration=False).truth


def truth_frames(motion: str = "walk", n: int = 400, start: int = 0) -> list[PoseFrame]:
    return list(frames_from_truth(truth(motion), start, start + n))


def make_pose(
    seg_quat: np.ndarray | None = None,
    root: tuple[float, float, float] | None = None,
    t_us: int = 0,
    blend: np.ndarray | None = None,
) -> PoseFrame:
    sk = default_skeleton()
    return PoseFrame(
        t_us=t_us,
        root_pos=np.array(root if root is not None else sk.nominal_root_pos, dtype=float),
        seg_quat=math3d.quat_identity((N_SEG,)) if seg_quat is None else seg_quat,
        valid=np.ones(N_SEG, dtype=bool),
        contacts=np.array([1.0, 1.0]),
        blendshapes=blend,
        stats={},
    )


def t_pose_seg_quat() -> np.ndarray:
    """Segment orientations of a subject standing in the T-pose (arms abducted 90 degrees)."""
    rest = RestPose(default_skeleton(), 90.0)
    q = math3d.quat_identity((N_SEG,))
    for names in ARM_SEGMENTS.values():
        for name in names:
            q[SEGMENTS.index(name)] = rest.rest_quat[BONE[name]]
    return q


def arm_raised_forward_seg_quat(side: str = "L", angle_deg: float = 90.0) -> np.ndarray:
    """N-pose with one arm (all three arm segments) raised forward by ``angle_deg``."""
    q = math3d.quat_identity((N_SEG,))
    # rotating the hanging arm (0, 0, -1) forward (0, -1, 0) is a rotation of -angle about +X
    rot = math3d.quat_from_axis_angle([1.0, 0.0, 0.0], -math.radians(angle_deg))
    for name in ARM_SEGMENTS[side]:
        q[SEGMENTS.index(name)] = rot
    return q
