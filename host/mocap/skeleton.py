"""Body skeleton: joint hierarchy, N-pose rest geometry, forward kinematics (SPEC section 9.4).

Bones and joints
----------------
Every *bone* is a joint of the hierarchy (BVH style): it has a parent bone, a rest offset of its
head (the joint) from the parent's head, and an orientation.  In the N-pose all segment frames are
aligned with W (SPEC 3), so rest offsets are written directly in W coordinates (Z up, subject faces
-Y, subject's left is +X) and FK is ``p[b] = p[parent] + R(q_bone[parent]) @ offset[b]``.

::

    pelvis(root) -> spine -> chest -> neck -> head -> (head_end)
    chest -> {L,R}_shoulder -> {L,R}_upperarm -> {L,R}_forearm -> {L,R}_hand -> (hand_end)
    pelvis -> {L,R}_thigh -> {L,R}_shin -> {L,R}_foot -> {L,R}_toe -> (toe_end)

Joint positions (names of the bone whose head is there): ``pelvis`` = midpoint of the hip joints,
``spine``/``chest`` on the torso line, ``neck`` = chest top (C7), ``head`` = skull base (the "neck
joint" of ``body.yaml``), ``*_shoulder`` = clavicle start, ``*_upperarm`` = glenohumeral joint,
``*_forearm`` = elbow, ``*_hand`` = wrist, ``*_thigh`` = hip, ``*_shin`` = knee, ``*_foot`` = ankle,
``*_toe`` = ball of the foot (toe joint).  End sites have no orientation.

Orientation sources (SPEC 9.4): sensor bones take their segment quaternion; ``spine`` =
slerp(pelvis, chest, 0.5), ``neck`` = slerp(chest, head, 0.5); shoulders are rigid with the chest,
toes rigid with the foot.

Segment origins: a segment's frame origin is the head of the bone that carries its node (pelvis ->
pelvis joint, chest -> chest joint, head -> skull base, thigh -> hip, shin -> knee, foot -> ankle,
upperarm -> glenohumeral joint, forearm -> elbow, hand -> wrist).  Local points on a segment (sensor
positions, phone lever arms ``p_seg_phone``) are measured from this origin in the segment frame.

All functions are vectorised over arbitrary leading (time) dimensions; quaternion math is in
:mod:`mocap.math3d`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import math3d
from .config import BodyConfig, BodyGeometryConfig
from .types import N_SEG, SEGMENTS

FloatArray = NDArray[np.float64]

SEG: dict[str, int] = {name: i for i, name in enumerate(SEGMENTS)}

#: Parent segment of every segment (index order of ``SEGMENTS``); -1 for the root (pelvis).
#: Parents always have a smaller index than their children (topological order).
SEGMENT_PARENT: tuple[int, ...] = (
    -1,  # pelvis
    SEG["pelvis"],  # chest
    SEG["chest"],  # head
    SEG["pelvis"],  # L_thigh
    SEG["pelvis"],  # R_thigh
    SEG["L_thigh"],  # L_shin
    SEG["R_thigh"],  # R_shin
    SEG["chest"],  # L_upperarm
    SEG["chest"],  # R_upperarm
    SEG["L_upperarm"],  # L_forearm
    SEG["R_upperarm"],  # R_forearm
    SEG["L_shin"],  # L_foot
    SEG["R_shin"],  # R_foot
    SEG["L_forearm"],  # L_hand
    SEG["R_forearm"],  # R_hand
)

#: Interpolation weight of the non-sensor spine/neck bones between their two segments.
SPINE_SLERP_T: float = 0.5
NECK_SLERP_T: float = 0.5

#: Long-axis direction of limb segments in their own frame (they hang down in the N-pose).
LIMB_AXIS: FloatArray = np.array([0.0, 0.0, -1.0])

SourceKind = Literal["segment", "slerp", "rigid"]


@dataclass(frozen=True)
class OrientationSource:
    """How a bone's orientation is obtained from the 15 segment quaternions.

    ``segment``: ``seg_quat[seg_a]``; ``rigid``: same as segment ``seg_a`` (no own sensor);
    ``slerp``: ``slerp(seg_quat[seg_a], seg_quat[seg_b], t)``.
    """

    kind: SourceKind
    seg_a: int
    seg_b: int = -1
    t: float = 0.0


def _seg_src(name: str) -> OrientationSource:
    return OrientationSource("segment", SEG[name])


def _rigid_src(name: str) -> OrientationSource:
    return OrientationSource("rigid", SEG[name])


#: Bones in topological order (parents first).
BONES: tuple[str, ...] = (
    "pelvis",
    "spine",
    "chest",
    "neck",
    "head",
    "L_shoulder",
    "L_upperarm",
    "L_forearm",
    "L_hand",
    "R_shoulder",
    "R_upperarm",
    "R_forearm",
    "R_hand",
    "L_thigh",
    "L_shin",
    "L_foot",
    "L_toe",
    "R_thigh",
    "R_shin",
    "R_foot",
    "R_toe",
)
N_BONES: int = len(BONES)
BONE: dict[str, int] = {name: i for i, name in enumerate(BONES)}

_BONE_PARENT_NAMES: dict[str, str | None] = {
    "pelvis": None,
    "spine": "pelvis",
    "chest": "spine",
    "neck": "chest",
    "head": "neck",
    "L_shoulder": "chest",
    "L_upperarm": "L_shoulder",
    "L_forearm": "L_upperarm",
    "L_hand": "L_forearm",
    "R_shoulder": "chest",
    "R_upperarm": "R_shoulder",
    "R_forearm": "R_upperarm",
    "R_hand": "R_forearm",
    "L_thigh": "pelvis",
    "L_shin": "L_thigh",
    "L_foot": "L_shin",
    "L_toe": "L_foot",
    "R_thigh": "pelvis",
    "R_shin": "R_thigh",
    "R_foot": "R_shin",
    "R_toe": "R_foot",
}

#: Parent bone index of every bone (-1 for the root) -- the table output writers (BVH, VMC) use.
BONE_PARENTS: tuple[int, ...] = tuple(
    -1 if _BONE_PARENT_NAMES[b] is None else BONE[_BONE_PARENT_NAMES[b]]  # type: ignore[index]
    for b in BONES
)

#: Orientation source of every bone.
BONE_SOURCES: tuple[OrientationSource, ...] = tuple(
    {
        "spine": OrientationSource("slerp", SEG["pelvis"], SEG["chest"], SPINE_SLERP_T),
        "neck": OrientationSource("slerp", SEG["chest"], SEG["head"], NECK_SLERP_T),
        "L_shoulder": _rigid_src("chest"),
        "R_shoulder": _rigid_src("chest"),
        "L_toe": _rigid_src("L_foot"),
        "R_toe": _rigid_src("R_foot"),
    }.get(b, _seg_src(b) if b in SEG else _rigid_src("pelvis"))
    for b in BONES
)

#: End sites (no orientation) and the bone they hang from.
END_SITES: tuple[str, ...] = ("head_end", "L_hand_end", "R_hand_end", "L_toe_end", "R_toe_end")
END_SITE_PARENT: tuple[int, ...] = (
    BONE["head"],
    BONE["L_hand"],
    BONE["R_hand"],
    BONE["L_toe"],
    BONE["R_toe"],
)

#: Names of the points returned by :meth:`Skeleton.fk` (bones first, then end sites).
POINTS: tuple[str, ...] = BONES + END_SITES
POINT: dict[str, int] = {name: i for i, name in enumerate(POINTS)}
N_POINTS: int = len(POINTS)

#: Bone whose head is the origin of each segment frame (SEGMENTS order).
SEGMENT_ORIGIN_BONE: tuple[int, ...] = tuple(BONE[s] for s in SEGMENTS)

FOOT_SEGMENTS: tuple[int, int] = (SEG["L_foot"], SEG["R_foot"])

#: Unity Humanoid (``HumanBodyBones``) names, as used by VMC ``/VMC/Ext/Bone/Pos``.
UNITY_BONE_NAMES: dict[str, str] = {
    "pelvis": "Hips",
    "spine": "Spine",
    "chest": "Chest",
    "neck": "Neck",
    "head": "Head",
    "L_shoulder": "LeftShoulder",
    "L_upperarm": "LeftUpperArm",
    "L_forearm": "LeftLowerArm",
    "L_hand": "LeftHand",
    "R_shoulder": "RightShoulder",
    "R_upperarm": "RightUpperArm",
    "R_forearm": "RightLowerArm",
    "R_hand": "RightHand",
    "L_thigh": "LeftUpperLeg",
    "L_shin": "LeftLowerLeg",
    "L_foot": "LeftFoot",
    "L_toe": "LeftToes",
    "R_thigh": "RightUpperLeg",
    "R_shin": "RightLowerLeg",
    "R_foot": "RightFoot",
    "R_toe": "RightToes",
}

#: BVH joint names (Mixamo/Blender-friendly); end sites are written as ``End Site``.
BVH_BONE_NAMES: dict[str, str] = {
    "pelvis": "Hips",
    "spine": "Spine",
    "chest": "Chest",
    "neck": "Neck",
    "head": "Head",
    "L_shoulder": "LeftShoulder",
    "L_upperarm": "LeftArm",
    "L_forearm": "LeftForeArm",
    "L_hand": "LeftHand",
    "R_shoulder": "RightShoulder",
    "R_upperarm": "RightArm",
    "R_forearm": "RightForeArm",
    "R_hand": "RightHand",
    "L_thigh": "LeftUpLeg",
    "L_shin": "LeftLeg",
    "L_foot": "LeftFoot",
    "L_toe": "LeftToeBase",
    "R_thigh": "RightUpLeg",
    "R_shin": "RightLeg",
    "R_foot": "RightFoot",
    "R_toe": "RightToeBase",
}

_SIDE_SIGN: dict[str, float] = {"L": 1.0, "R": -1.0}  # subject's left is +X


def _seg_index(segment: int | str) -> int:
    return SEG[segment] if isinstance(segment, str) else int(segment)


# =========================================================================== skeleton geometry
@dataclass(frozen=True, eq=False)
class Skeleton:
    """Rest geometry of one subject.  Build with :meth:`from_config` or :meth:`from_height`.

    Attributes
    ----------
    height_m:
        Standing height.
    lengths:
        Bone lengths in metres (keys of ``body.yaml`` ``ratios``, overrides applied).
    offsets:
        ``(N_BONES, 3)`` rest offset of each bone head from its parent's head (W = parent frame in
        the N-pose); the root row is zero.
    end_offsets:
        ``(len(END_SITES), 3)`` rest offsets of the end sites from their parent bone heads.
    foot_points:
        ``(3, 3)`` heel, ball, toe tip in the foot segment frame (origin = ankle), at sole level,
        for the **left** foot; the right foot mirrors X (see :meth:`foot_points_local`).
    root_height:
        Height of the pelvis joint above the floor in the N-pose.
    """

    height_m: float
    lengths: Mapping[str, float]
    offsets: FloatArray
    end_offsets: FloatArray
    foot_points: FloatArray
    root_height: float
    geometry: BodyGeometryConfig = field(default_factory=BodyGeometryConfig)

    # -- construction --------------------------------------------------------------------------
    @classmethod
    def from_config(cls, body: BodyConfig) -> Skeleton:
        """Skeleton from ``config/body.yaml`` (height, ratios, overrides, geometry)."""
        return cls.from_lengths(body.height_m, body.bone_lengths(), body.geometry)

    @classmethod
    def from_height(
        cls,
        height_m: float,
        ratios: Mapping[str, float],
        overrides: Mapping[str, float] | None = None,
        geometry: BodyGeometryConfig | None = None,
    ) -> Skeleton:
        """Skeleton from a height and anthropometric ratios (``length = ratio * height``)."""
        lengths = {k: v * height_m for k, v in ratios.items()}
        lengths.update(overrides or {})
        return cls.from_lengths(height_m, lengths, geometry or BodyGeometryConfig())

    @classmethod
    def from_lengths(
        cls, height_m: float, lengths: Mapping[str, float], geometry: BodyGeometryConfig
    ) -> Skeleton:
        """Skeleton from explicit bone lengths (keys as in ``body.yaml`` ``ratios``)."""
        L = dict(lengths)
        g = geometry
        torso = L["torso"]
        half_sw = 0.5 * L["shoulder_width"]
        half_hw = 0.5 * L["hip_width"]
        fl = L["foot_length"]
        ah = L["ankle_height"]
        drop = g.shoulder_drop_ratio * height_m
        heel_back = g.heel_back_fraction * fl
        ankle_to_ball = (g.ball_fraction - g.heel_back_fraction) * fl
        ball_to_toe = (1.0 - g.ball_fraction) * fl

        off = np.zeros((N_BONES, 3))
        off[BONE["spine"]] = (0.0, 0.0, g.spine_fraction * torso)
        off[BONE["chest"]] = (0.0, 0.0, (g.chest_fraction - g.spine_fraction) * torso)
        off[BONE["neck"]] = (0.0, 0.0, (1.0 - g.chest_fraction) * torso)
        off[BONE["head"]] = (0.0, 0.0, L["neck"])
        for side, sx in _SIDE_SIGN.items():
            inset = g.clavicle_inset_fraction * half_sw
            off[BONE[f"{side}_shoulder"]] = (sx * inset, 0.0, (1.0 - g.chest_fraction) * torso)
            off[BONE[f"{side}_upperarm"]] = (sx * (half_sw - inset), 0.0, -drop)
            off[BONE[f"{side}_forearm"]] = (0.0, 0.0, -L["upperarm"])
            off[BONE[f"{side}_hand"]] = (0.0, 0.0, -L["forearm"])
            off[BONE[f"{side}_thigh"]] = (sx * half_hw, 0.0, 0.0)
            off[BONE[f"{side}_shin"]] = (0.0, 0.0, -L["thigh"])
            off[BONE[f"{side}_foot"]] = (0.0, 0.0, -L["shin"])
            off[BONE[f"{side}_toe"]] = (0.0, -ankle_to_ball, -ah)

        end = np.zeros((len(END_SITES), 3))
        end[END_SITES.index("head_end")] = (0.0, 0.0, L["head"])
        end[END_SITES.index("L_hand_end")] = (0.0, 0.0, -L["hand"])
        end[END_SITES.index("R_hand_end")] = (0.0, 0.0, -L["hand"])
        end[END_SITES.index("L_toe_end")] = (0.0, -ball_to_toe, 0.0)
        end[END_SITES.index("R_toe_end")] = (0.0, -ball_to_toe, 0.0)

        foot = np.array(
            [
                (0.0, heel_back, -ah),  # heel
                (0.0, -ankle_to_ball, -ah),  # ball
                (0.0, -(ankle_to_ball + ball_to_toe), -ah),  # toe tip
            ]
        )
        root_height = ah + L["shin"] + L["thigh"]
        return cls(height_m, L, off, end, foot, root_height, g)

    # -- rest pose -------------------------------------------------------------------------------
    @property
    def nominal_root_pos(self) -> FloatArray:
        """Pelvis joint position at calibration: ``(0, 0, root_height)`` (SPEC 3)."""
        return np.array([0.0, 0.0, self.root_height])

    def rest_positions(self) -> FloatArray:
        """``(N_POINTS, 3)`` joint positions in the N-pose with the subject at the origin."""
        return self.fk(self.nominal_root_pos, math3d.quat_identity((N_SEG,)))

    def leg_length(self) -> float:
        """Hip joint -> ankle joint with the knee straight."""
        return float(self.lengths["thigh"] + self.lengths["shin"])

    def foot_points_local(self, side: str) -> FloatArray:
        """``(3, 3)`` heel/ball/toe of the ``"L"`` or ``"R"`` foot in its segment frame."""
        p = self.foot_points.copy()
        p[:, 0] *= _SIDE_SIGN[side]
        return p

    def bone_lengths(self) -> dict[str, float]:
        """Copy of the bone-length table (metres)."""
        return dict(self.lengths)

    # -- kinematics --------------------------------------------------------------------------------
    def bone_quats(self, seg_quat: ArrayLike, valid: ArrayLike | None = None) -> FloatArray:
        """World orientation ``(..., N_BONES, 4)`` of every bone from ``seg_quat (..., 15, 4)``.

        If ``valid (..., 15)`` is given, missing segments are first filled by :func:`fill_missing`.
        """
        q = np.asarray(seg_quat, dtype=np.float64)
        if valid is not None:
            q = fill_missing(q, valid)
        out = np.empty((*q.shape[:-2], N_BONES, 4))
        for b, src in enumerate(BONE_SOURCES):
            if src.kind == "slerp":
                out[..., b, :] = math3d.quat_slerp(
                    q[..., src.seg_a, :], q[..., src.seg_b, :], src.t
                )
            else:
                out[..., b, :] = q[..., src.seg_a, :]
        return out

    def fk(
        self, root_pos: ArrayLike, seg_quat: ArrayLike, valid: ArrayLike | None = None
    ) -> FloatArray:
        """World positions ``(..., N_POINTS, 3)`` of all joints and end sites (order ``POINTS``).

        ``root_pos (..., 3)`` is the pelvis joint in W, ``seg_quat (..., 15, 4)`` segment->W.
        """
        qb = self.bone_quats(seg_quat, valid)
        root = np.asarray(root_pos, dtype=np.float64)
        batch = np.broadcast_shapes(root.shape[:-1], qb.shape[:-2])
        pos = np.empty((*batch, N_POINTS, 3))
        pos[..., 0, :] = root
        for b in range(1, N_BONES):
            p = BONE_PARENTS[b]
            pos[..., b, :] = pos[..., p, :] + math3d.quat_rotate(qb[..., p, :], self.offsets[b])
        for e, p in enumerate(END_SITE_PARENT):
            pos[..., N_BONES + e, :] = pos[..., p, :] + math3d.quat_rotate(
                qb[..., p, :], self.end_offsets[e]
            )
        return pos

    def point_world(
        self,
        root_pos: ArrayLike,
        seg_quat: ArrayLike,
        segment: int | str,
        local: ArrayLike,
        valid: ArrayLike | None = None,
    ) -> FloatArray:
        """World position ``(..., 3)`` of a point given in a segment frame (origin = segment
        origin, see module docstring)."""
        s = _seg_index(segment)
        q = np.asarray(seg_quat, dtype=np.float64)
        if valid is not None:
            q = fill_missing(q, valid)
        pos = self.fk(root_pos, q)
        origin = pos[..., SEGMENT_ORIGIN_BONE[s], :]
        return origin + math3d.quat_rotate(q[..., s, :], np.asarray(local, dtype=np.float64))

    def lever_arm_to_pelvis(
        self,
        seg_quat: ArrayLike,
        segment: int | str,
        local: ArrayLike,
        valid: ArrayLike | None = None,
    ) -> FloatArray:
        """Vector ``(..., 3)`` in W from a segment point to the pelvis joint:
        ``p_pelvis = p_point + lever`` (used by the root KF for phone positions)."""
        q = np.asarray(seg_quat, dtype=np.float64)
        zero = np.zeros(3)
        return -self.point_world(zero, q, segment, local, valid)

    def foot_contact_points(
        self, root_pos: ArrayLike, seg_quat: ArrayLike, valid: ArrayLike | None = None
    ) -> FloatArray:
        """``(..., 2, 3, 3)`` world positions of [L, R] x [heel, ball, toe] at sole level."""
        q = np.asarray(seg_quat, dtype=np.float64)
        if valid is not None:
            q = fill_missing(q, valid)
        pos = self.fk(root_pos, q)
        out = []
        for side, s in zip(("L", "R"), FOOT_SEGMENTS, strict=True):
            ankle = pos[..., SEGMENT_ORIGIN_BONE[s], None, :]
            local = self.foot_points_local(side)
            out.append(ankle + math3d.quat_rotate(q[..., s, None, :], local))
        return np.stack(out, axis=-3)


# =========================================================================== helpers
def fill_missing(seg_quat: ArrayLike, valid: ArrayLike) -> FloatArray:
    """Replace missing segments by their parent's orientation (SPEC 2).

    ``seg_quat (..., 15, 4)``, ``valid (..., 15)`` bool.  Processed in topological order, so a
    missing chain inherits from the nearest valid ancestor.  A missing pelvis takes the chest
    orientation if the chest is valid, else the identity.
    """
    q = np.array(seg_quat, dtype=np.float64, copy=True)
    v = np.asarray(valid, dtype=bool)
    ident = math3d.quat_identity(q.shape[:-2])
    pelvis = SEG["pelvis"]
    chest = SEG["chest"]
    q[..., pelvis, :] = np.where(
        v[..., pelvis, None],
        q[..., pelvis, :],
        np.where(v[..., chest, None], q[..., chest, :], ident),
    )
    for s in range(1, N_SEG):
        p = SEGMENT_PARENT[s]
        q[..., s, :] = np.where(v[..., s, None], q[..., s, :], q[..., p, :])
    return q


def local_rotations(world_quat: ArrayLike, parents: tuple[int, ...] | list[int]) -> FloatArray:
    """Parent-relative rotations ``q_local[i] = q_world[parent]^-1 (x) q_world[i]`` for a hierarchy
    given by its parent table (root entries -1 keep their world rotation).
    ``world_quat (..., n, 4)``.
    """
    w = np.asarray(world_quat, dtype=np.float64)
    out = np.empty_like(w)
    for i, p in enumerate(parents):
        if p < 0:
            out[..., i, :] = w[..., i, :]
        else:
            out[..., i, :] = math3d.quat_multiply(math3d.quat_conjugate(w[..., p, :]), w[..., i, :])
    return out


def flexion_angle(seg_quat: ArrayLike, parent: int | str, child: int | str) -> FloatArray:
    """Unsigned angle (rad) between the long axes (segment -Z) of two limb segments, e.g.
    ``flexion_angle(q, "L_upperarm", "L_forearm")`` is the left elbow flexion (0 = straight)."""
    q = np.asarray(seg_quat, dtype=np.float64)
    a = math3d.quat_rotate(q[..., _seg_index(parent), :], LIMB_AXIS)
    b = math3d.quat_rotate(q[..., _seg_index(child), :], LIMB_AXIS)
    c = np.clip(np.sum(a * b, axis=-1), -1.0, 1.0)
    return np.arccos(c)
