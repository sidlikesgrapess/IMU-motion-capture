"""Armature creation and rest-data extraction (needs ``bpy``)."""

from __future__ import annotations

import bpy
import numpy as np
from mathutils import Vector

from .retarget import MIN_BONE_LENGTH, RetargetError, SourceSkeleton, TargetRig
from .skeleton_data import OBJECT_PROP

DEFAULT_ARMATURE_NAME = "MocapArmature"


def create_armature(
    context: bpy.types.Context,
    source: SourceSkeleton,
    skeleton_text: str,
    name: str = DEFAULT_ARMATURE_NAME,
) -> bpy.types.Object:
    """Build an armature in the N-pose (every bone orientation equals the world frame).

    Bone heads / tails are the host skeleton's joints, pelvis at ``(0, 0, root_height)``; pose bones
    use quaternion rotation.  The JSON text is stored on the object so live retargeting uses the
    same skeleton even if the settings point elsewhere.
    """
    if context.object is not None and context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    arm = bpy.data.armatures.new(name)
    obj = bpy.data.objects.new(name, arm)
    context.scene.collection.objects.link(obj)
    try:
        for other in context.view_layer.objects:
            other.select_set(False)
        context.view_layer.objects.active = obj
        obj.select_set(True)

        heads = source.rest_heads()
        tails = heads + source.tail_offsets
        bpy.ops.object.mode_set(mode="EDIT")
        try:
            edit_bones: list[bpy.types.EditBone] = []
            for i, bone_name in enumerate(source.names):
                if np.linalg.norm(source.tail_offsets[i]) < MIN_BONE_LENGTH:
                    raise RetargetError(f"bone {bone_name} has zero length")
                eb = arm.edit_bones.new(bone_name)
                eb.head = Vector(heads[i])
                eb.tail = Vector(tails[i])
                eb.roll = 0.0
                if source.parents[i] >= 0:
                    eb.parent = edit_bones[source.parents[i]]
                eb.use_connect = False
                edit_bones.append(eb)
        finally:
            bpy.ops.object.mode_set(mode="OBJECT")
        for pb in obj.pose.bones:
            pb.rotation_mode = "QUATERNION"
        obj.show_in_front = True
        obj[OBJECT_PROP] = skeleton_text
    except Exception:  # no orphan object or armature left behind
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.armatures.remove(arm)
        raise
    return obj


def rig_from_armature(obj: bpy.types.Object) -> TargetRig:
    """Rest matrices / hierarchy of ``obj`` as a :class:`TargetRig`."""
    if obj is None or obj.type != "ARMATURE":
        raise RetargetError("no armature selected")
    bones = list(obj.data.bones)
    index = {b.name: i for i, b in enumerate(bones)}
    return TargetRig(
        names=tuple(b.name for b in bones),
        parents=tuple(index[b.parent.name] if b.parent else -1 for b in bones),
        rest=np.array([np.array(b.matrix_local) for b in bones], dtype=np.float64),
        lengths=np.array([b.length for b in bones], dtype=np.float64),
        object_matrix=np.array(obj.matrix_world, dtype=np.float64),
    )
