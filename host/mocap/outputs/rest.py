"""Alternative rest poses for output writers (N-pose -> T-pose arm correction).

Our skeleton's rest pose is the N-pose (arms hanging, every segment frame = W).  Unity humanoids
(VMC receivers) and optionally BVH files use a **T-pose** rest: arms horizontal, bone-local
rotations are measured relative to that rest pose.  This module derives the correction from the
skeleton geometry:

``R_rest[b]`` is the world rotation that takes bone ``b`` from its N-pose arrangement to its rest
arrangement.  It is the identity for every bone except the arm chains (upper arm, forearm, hand);
for those it is the rotation about the axis ``d_N x d_T`` (``d_N`` = the arm direction in the
N-pose, taken from the skeleton's forearm offset; ``d_T`` = horizontal, pointing away from the
body, ``+-X``) by the abduction angle (90 deg = T-pose).  For the default skeleton the axis is the
body's forward/backward axis ``Y``, so palms that face the thighs in the N-pose face down in the
T-pose.

A measured segment orientation ``q_b`` (segment -> W, identity in the N-pose) expressed relative
to the rest arrangement is ``Q_b = q_b (x) R_rest[b]^-1``: it is the identity when the subject
stands in the rest pose, and ``R_rest^-1`` (arms down) in the N-pose.  Parent-relative rotations
follow from ``Q`` with :func:`mocap.skeleton.local_rotations`.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .. import math3d
from ..skeleton import (
    BONE,
    BONE_PARENTS,
    END_SITE_PARENT,
    N_BONES,
    N_POINTS,
    Skeleton,
    local_rotations,
)

FloatArray = NDArray[np.float64]

#: Arm chains (upper arm, forearm, hand) per side that are rotated into the rest pose.
ARM_CHAINS: dict[str, tuple[str, ...]] = {
    "L": ("L_upperarm", "L_forearm", "L_hand"),
    "R": ("R_upperarm", "R_forearm", "R_hand"),
}

#: Abduction (arm angle from vertical) of a T-pose.
T_POSE_ABDUCTION_DEG: float = 90.0


def arm_rest_rotation(skeleton: Skeleton, side: str, abduction_deg: float) -> FloatArray:
    """Rotation quaternion (w,x,y,z) of the ``side`` ("L"/"R") arm chain from the N-pose towards
    the horizontal: ``abduction_deg`` = 90 (T-pose) maps the N-pose arm direction exactly onto the
    horizontal, 0 is the identity, in between the angle is scaled linearly (equal to the arm angle
    from vertical for a vertical N-pose arm)."""
    upper = BONE[ARM_CHAINS[side][0]]
    forearm = BONE[ARM_CHAINS[side][1]]
    d_n = skeleton.offsets[forearm] / np.linalg.norm(skeleton.offsets[forearm])
    outward = 1.0 if skeleton.offsets[upper][0] >= 0.0 else -1.0  # shoulder -> upper arm along +-X
    d_t = np.array([outward, 0.0, 0.0])
    axis = np.cross(d_n, d_t)
    norm = float(np.linalg.norm(axis))
    if norm < math3d.EPS:
        return math3d.quat_identity()
    full = math.atan2(norm, float(np.dot(d_n, d_t)))  # angle that maps d_N onto d_T (90 deg here)
    return math3d.quat_from_axis_angle(axis / norm, full * abduction_deg / T_POSE_ABDUCTION_DEG)


class RestPose:
    """Rest arrangement of a skeleton with the arms abducted by ``arm_abduction_deg``.

    Attributes
    ----------
    rest_quat:
        ``(N_BONES, 4)`` world rotation N-arrangement -> rest arrangement of every bone.
    offsets / end_offsets:
        Rest offsets of every bone head from its parent head (and of the end sites), in W axes.
    """

    def __init__(self, skeleton: Skeleton, arm_abduction_deg: float = T_POSE_ABDUCTION_DEG) -> None:
        self.skeleton = skeleton
        self.arm_abduction_deg = float(arm_abduction_deg)
        rq = math3d.quat_identity((N_BONES,))
        for side, chain in ARM_CHAINS.items():
            r = arm_rest_rotation(skeleton, side, arm_abduction_deg)
            for name in chain:
                rq[BONE[name]] = r
        self.rest_quat: FloatArray = rq
        self._rest_inv: FloatArray = math3d.quat_conjugate(rq)
        self.offsets: FloatArray = np.zeros((N_BONES, 3))
        for b in range(1, N_BONES):
            p = BONE_PARENTS[b]
            self.offsets[b] = math3d.quat_rotate(rq[p], skeleton.offsets[b])
        self.end_offsets: FloatArray = np.stack(
            [
                math3d.quat_rotate(rq[p], skeleton.end_offsets[e])
                for e, p in enumerate(END_SITE_PARENT)
            ]
        )

    # -- geometry --------------------------------------------------------------------------------
    def positions(self, root_pos: ArrayLike, bone_quat_rel: ArrayLike | None = None) -> FloatArray:
        """``(N_POINTS, 3)`` joint positions of the rest arrangement (optionally posed by
        rest-relative bone world rotations ``Q``)."""
        root = np.asarray(root_pos, dtype=np.float64)
        q = (
            math3d.quat_identity((N_BONES,))
            if bone_quat_rel is None
            else np.asarray(bone_quat_rel, dtype=np.float64)
        )
        pos = np.empty((N_POINTS, 3))
        pos[0] = root
        for b in range(1, N_BONES):
            p = BONE_PARENTS[b]
            pos[b] = pos[p] + math3d.quat_rotate(q[p], self.offsets[b])
        for e, p in enumerate(END_SITE_PARENT):
            pos[N_BONES + e] = pos[p] + math3d.quat_rotate(q[p], self.end_offsets[e])
        return pos

    # -- rotations -------------------------------------------------------------------------------
    def world_quats(self, seg_quat: ArrayLike, valid: ArrayLike | None = None) -> FloatArray:
        """``(..., N_BONES, 4)`` bone world rotations relative to the rest arrangement,
        ``Q_b = q_b (x) R_rest[b]^-1``."""
        qb = self.skeleton.bone_quats(seg_quat, valid)
        return math3d.quat_multiply(qb, self._rest_inv)

    def local_quats(self, seg_quat: ArrayLike, valid: ArrayLike | None = None) -> FloatArray:
        """``(..., N_BONES, 4)`` parent-relative bone rotations relative to the rest arrangement
        (identity when the subject stands in the rest pose)."""
        return local_rotations(self.world_quats(seg_quat, valid), BONE_PARENTS)
