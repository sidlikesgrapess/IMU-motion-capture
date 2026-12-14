"""Sidebar panel (3D viewport > N panel > Mocap) (needs ``bpy``)."""

from __future__ import annotations

import bpy

from . import live

CATEGORY = "Mocap"


class MOCAP_PT_live(bpy.types.Panel):
    bl_label = "Mocap Live"
    bl_idname = "MOCAP_PT_live"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = CATEGORY

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        st = context.scene.mocap_live  # type: ignore[attr-defined]
        running = live.STATE.running

        box = layout.box()
        col = box.column(align=True)
        col.enabled = not running
        col.prop(st, "host")
        col.prop(st, "port")
        row = box.row(align=True)
        if running:
            row.operator("mocap_live.stop", icon="PAUSE")
        else:
            row.operator("mocap_live.start", icon="PLAY")
        row.prop(st, "record", toggle=True, icon="REC")
        box.label(text=st.status, icon="INFO")
        if running:
            box.label(text=f"{st.fps:.0f} packets/s   lost {st.lost}   bad {st.bad}")

        box = layout.box()
        box.label(text="Armature")
        box.prop(st, "armature", text="")
        box.operator("mocap_live.create_armature", icon="ARMATURE_DATA")
        row = box.row(align=True)
        row.prop(st, "preset", text="Map")
        row.operator("mocap_live.guess_preset", text="", icon="VIEWZOOM")

        col = layout.column(align=True)
        col.prop(st, "root_location")
        if st.root_location:
            row = col.row(align=True)
            row.prop(st, "root_scale_mode", text="")
            if st.root_scale_mode == "CUSTOM":
                row.prop(st, "root_scale", text="")
        col.prop(st, "blendshapes")
        if st.blendshapes:
            col.prop(st, "mesh", text="")
        layout.operator("mocap_live.reset_pose", icon="LOOP_BACK")


class MOCAP_PT_mapping(bpy.types.Panel):
    bl_label = "Bone Mapping"
    bl_idname = "MOCAP_PT_mapping"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = CATEGORY
    bl_parent_id = "MOCAP_PT_live"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        st = context.scene.mocap_live  # type: ignore[attr-defined]
        obj = st.armature
        if obj is None or obj.type != "ARMATURE":
            layout.label(text="Choose an armature")
            return
        for item in st.mapping:
            row = layout.row(align=True)
            row.label(text=item.source)
            row.prop_search(item, "target", obj.data, "bones", text="")


CLASSES = (MOCAP_PT_live, MOCAP_PT_mapping)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
