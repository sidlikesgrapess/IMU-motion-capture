"""Operators of the add-on (needs ``bpy``).

No ``from __future__ import annotations``: Blender reads properties from class annotations.
"""

import bpy
from bpy.props import StringProperty

from . import live
from . import settings as settings_mod
from .armature import DEFAULT_ARMATURE_NAME, create_armature
from .presets import PRESET_MOCAP, guess_preset
from .retarget import RetargetError
from .skeleton_data import load_skeleton


def _settings(context: bpy.types.Context) -> settings_mod.MocapLiveSettings:
    return context.scene.mocap_live  # type: ignore[attr-defined, no-any-return]


class MOCAP_LIVE_OT_create_armature(bpy.types.Operator):
    bl_idname = "mocap_live.create_armature"
    bl_label = "Create Mocap Armature"
    bl_description = (
        "Create an armature in the N-pose from the skeleton description "
        "(host export or the built-in default)"
    )
    bl_options = {"REGISTER", "UNDO"}

    armature_name: StringProperty(name="Name", default=DEFAULT_ARMATURE_NAME)  # type: ignore[valid-type]
    skeleton_json: StringProperty(  # type: ignore[valid-type]
        name="Skeleton JSON",
        subtype="FILE_PATH",
        description="JSON from tools/export_skeleton.py; empty uses the scene setting or default",
    )

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        self.skeleton_json = _settings(context).skeleton_json
        return self.execute(context)

    def execute(self, context: bpy.types.Context) -> set[str]:
        st = _settings(context)
        path = bpy.path.abspath(self.skeleton_json or st.skeleton_json)
        try:
            source, text = load_skeleton(path)
            name = self.armature_name or DEFAULT_ARMATURE_NAME
            obj = create_armature(context, source, text, name)
        except RetargetError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        st.armature = obj
        st.preset = PRESET_MOCAP
        settings_mod.fill_mapping(st, PRESET_MOCAP)
        self.report({"INFO"}, f"Created '{obj.name}' ({len(obj.data.bones)} bones)")
        return {"FINISHED"}


class MOCAP_LIVE_OT_start(bpy.types.Operator):
    bl_idname = "mocap_live.start"
    bl_label = "Start"
    bl_description = "Listen for MPOS packets and drive the armature"

    def execute(self, context: bpy.types.Context) -> set[str]:
        st = _settings(context)
        if len(st.mapping) == 0:
            settings_mod.fill_mapping(st)
        try:
            live.start(st)
        except RetargetError as exc:
            st.status = f"Error: {exc}"
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class MOCAP_LIVE_OT_stop(bpy.types.Operator):
    bl_idname = "mocap_live.stop"
    bl_label = "Stop"
    bl_description = "Stop listening"

    def execute(self, context: bpy.types.Context) -> set[str]:
        live.stop(_settings(context))
        return {"FINISHED"}


class MOCAP_LIVE_OT_guess_preset(bpy.types.Operator):
    bl_idname = "mocap_live.guess_preset"
    bl_label = "Auto-detect"
    bl_description = "Pick the mapping preset that matches the most bones of the armature"

    def execute(self, context: bpy.types.Context) -> set[str]:
        st = _settings(context)
        obj = st.armature
        if obj is None or obj.type != "ARMATURE":
            self.report({"ERROR"}, "Choose an armature first")
            return {"CANCELLED"}
        source = live.source_for(obj, st.skeleton_json)
        preset, n = guess_preset([b.name for b in obj.data.bones], source)
        st.preset = preset
        self.report({"INFO"}, f"{preset}: {n} bones matched")
        return {"FINISHED"}


class MOCAP_LIVE_OT_reset_pose(bpy.types.Operator):
    bl_idname = "mocap_live.reset_pose"
    bl_label = "Reset Pose"
    bl_description = "Set all pose bones of the armature back to their rest transform"

    def execute(self, context: bpy.types.Context) -> set[str]:
        obj = _settings(context).armature
        if obj is None or obj.type != "ARMATURE":
            self.report({"ERROR"}, "Choose an armature first")
            return {"CANCELLED"}
        live.reset_pose(obj)
        return {"FINISHED"}


CLASSES = (
    MOCAP_LIVE_OT_create_armature,
    MOCAP_LIVE_OT_start,
    MOCAP_LIVE_OT_stop,
    MOCAP_LIVE_OT_guess_preset,
    MOCAP_LIVE_OT_reset_pose,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
