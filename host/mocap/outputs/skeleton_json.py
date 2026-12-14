"""JSON description of the skeleton for external consumers (the Blender add-on).

The add-on cannot import the host package, so everything it needs to build an armature and to turn
the 15 segment quaternions of an MPOS frame into bone orientations is exported here (see
``tools/export_skeleton.py``).  Format (``"format": "mocap-skeleton"``, ``"version": 1``), all
vectors in the world frame W (right-handed, Z-up, metres, subject faces -Y, left = +X) of the
N-pose with every segment frame equal to W::

    {
      "height_m": 1.75, "root_height_m": 0.92,
      "segments": ["pelvis", "chest", ...15 names in MPOS order...],
      "bones": [{"name": "pelvis", "parent": -1,            # index into "bones", -1 = root
                 "offset": [x, y, z],                       # head - parent head (root: 0)
                 "tail": "spine",                           # bone or end site the bone points to
                 "tail_offset": [x, y, z],                  # tail - head
                 "source": {"kind": "segment|rigid|slerp", "a": seg, "b": seg, "t": 0.5},
                 "unity": "Hips", "bvh": "Hips"}, ... 21 bones, parents first ...],
      "end_sites": [{"name": "head_end", "parent": 4, "offset": [x, y, z]}, ... 5 ...]
    }

A bone's world orientation is ``seg_quat[a]`` (``segment``/``rigid``) or
``slerp(seg_quat[a], seg_quat[b], t)`` (``slerp``); ``seg_quat`` is segment -> W (w, x, y, z).
"""

from __future__ import annotations

from typing import Any

from ..skeleton import (
    BONE,
    BONE_PARENTS,
    BONE_SOURCES,
    BONES,
    BVH_BONE_NAMES,
    END_SITE_PARENT,
    END_SITES,
    UNITY_BONE_NAMES,
    Skeleton,
)
from ..types import SEGMENTS

FORMAT_NAME: str = "mocap-skeleton"
FORMAT_VERSION: int = 1

#: The bone / end site each bone points to (its Blender tail).
BONE_TAIL: dict[str, str] = {
    "pelvis": "spine",
    "spine": "chest",
    "chest": "neck",
    "neck": "head",
    "head": "head_end",
    "L_shoulder": "L_upperarm",
    "L_upperarm": "L_forearm",
    "L_forearm": "L_hand",
    "L_hand": "L_hand_end",
    "R_shoulder": "R_upperarm",
    "R_upperarm": "R_forearm",
    "R_forearm": "R_hand",
    "R_hand": "R_hand_end",
    "L_thigh": "L_shin",
    "L_shin": "L_foot",
    "L_foot": "L_toe",
    "L_toe": "L_toe_end",
    "R_thigh": "R_shin",
    "R_shin": "R_foot",
    "R_foot": "R_toe",
    "R_toe": "R_toe_end",
}


def skeleton_description(skeleton: Skeleton) -> dict[str, Any]:
    """The JSON-serialisable description of ``skeleton`` (floats rounded to 1e-7 m)."""

    def vec(v: Any) -> list[float]:
        return [round(float(x), 7) + 0.0 for x in v]

    def tail_offset(name: str) -> list[float]:
        t = BONE_TAIL[name]
        if t in BONE:
            return vec(skeleton.offsets[BONE[t]])
        return vec(skeleton.end_offsets[END_SITES.index(t)])

    bones: list[dict[str, Any]] = []
    for b, name in enumerate(BONES):
        src = BONE_SOURCES[b]
        source: dict[str, Any] = {"kind": src.kind, "a": src.seg_a}
        if src.kind == "slerp":
            source.update({"b": src.seg_b, "t": src.t})
        bones.append(
            {
                "name": name,
                "parent": BONE_PARENTS[b],
                "offset": vec(skeleton.offsets[b]),
                "tail": BONE_TAIL[name],
                "tail_offset": tail_offset(name),
                "source": source,
                "unity": UNITY_BONE_NAMES[name],
                "bvh": BVH_BONE_NAMES[name],
            }
        )
    return {
        "format": FORMAT_NAME,
        "version": FORMAT_VERSION,
        "height_m": round(float(skeleton.height_m), 7),
        "root_height_m": round(float(skeleton.root_height), 7),
        "segments": list(SEGMENTS),
        "bones": bones,
        "end_sites": [
            {"name": n, "parent": END_SITE_PARENT[i], "offset": vec(skeleton.end_offsets[i])}
            for i, n in enumerate(END_SITES)
        ],
    }
