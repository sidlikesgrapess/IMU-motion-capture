"""Scene settings (property groups) of the add-on (needs ``bpy``).

No ``from __future__ import annotations`` here: Blender reads property definitions from the
class annotations, which must stay real objects.
"""

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from . import live, mpos
from .presets import (
    PRESET_CUSTOM,
    PRESET_ITEMS,
    PRESET_MOCAP,
    guess_preset,
    preset_mapping,
    resolve_mapping,
)
from .retarget import RetargetError

ROOT_SCALE_ITEMS = (
    ("AUTO", "Auto", "Scale the root translation by (target hip height) / (subject hip height)"),
    ("NONE", "1:1", "Use the root translation in metres as measured"),
    ("CUSTOM", "Custom", "Multiply the root translation by the value below"),
)
MAX_UDP_PORT = 65535


def fill_mapping(settings: "MocapLiveSettings", preset: str | None = None) -> None:
    """Rebuild the bone-mapping list from a preset (``CUSTOM`` only makes sure rows exist)."""
    obj = settings.armature
    preset = preset or settings.preset
    try:
        source = live.source_for(obj, settings.skeleton_json)
    except RetargetError:
        return
    if preset == PRESET_CUSTOM:
        if len(settings.mapping) == 0:
            for name in source.names:
                settings.mapping.add().source = name
        return
    names = [b.name for b in obj.data.bones] if obj is not None and obj.type == "ARMATURE" else []
    resolved, _missing = resolve_mapping(preset_mapping(preset, source), names)
    target_of = {s: t for t, s in resolved.items()}
    settings.mapping.clear()
    for name in source.names:
        item = settings.mapping.add()
        item.source = name
        item.target = target_of.get(name, "")


def _on_preset(self: "MocapLiveSettings", _context: bpy.types.Context) -> None:
    fill_mapping(self)


def _on_armature(self: "MocapLiveSettings", _context: bpy.types.Context) -> None:
    obj = self.armature
    if obj is None or obj.type != "ARMATURE":
        return
    try:
        source = live.source_for(obj, self.skeleton_json)
    except RetargetError:
        return
    preset, _n = guess_preset([b.name for b in obj.data.bones], source)
    self.preset = preset


def _poll_armature(_self: "MocapLiveSettings", obj: bpy.types.Object) -> bool:
    return bool(obj.type == "ARMATURE")


def _poll_mesh(_self: "MocapLiveSettings", obj: bpy.types.Object) -> bool:
    return bool(obj.type == "MESH")


class MocapBoneMap(bpy.types.PropertyGroup):
    """One row of the bone mapping: mocap source bone -> bone of the target armature."""

    source: StringProperty(name="Mocap Bone")  # type: ignore[valid-type]
    target: StringProperty(name="Armature Bone", description="Empty = not driven")  # type: ignore[valid-type]


class MocapLiveSettings(bpy.types.PropertyGroup):
    """Settings stored on ``Scene.mocap_live``."""

    host: StringProperty(  # type: ignore[valid-type]
        name="Address",
        default=mpos.DEFAULT_HOST,
        description="Local address to listen on (0.0.0.0 to accept other machines)",
    )
    port: IntProperty(  # type: ignore[valid-type]
        name="Port", default=mpos.DEFAULT_PORT, min=1, max=MAX_UDP_PORT, description="UDP port"
    )
    skeleton_json: StringProperty(  # type: ignore[valid-type]
        name="Skeleton JSON",
        subtype="FILE_PATH",
        description="Skeleton description exported by tools/export_skeleton.py (empty: built-in)",
    )
    armature: PointerProperty(  # type: ignore[valid-type]
        name="Armature", type=bpy.types.Object, poll=_poll_armature, update=_on_armature
    )
    mesh: PointerProperty(  # type: ignore[valid-type]
        name="Face Mesh",
        type=bpy.types.Object,
        poll=_poll_mesh,
        description="Mesh whose shape keys receive the ARKit blendshapes",
    )
    preset: EnumProperty(  # type: ignore[valid-type]
        name="Mapping", items=PRESET_ITEMS, default=PRESET_MOCAP, update=_on_preset
    )
    mapping: CollectionProperty(type=MocapBoneMap)  # type: ignore[valid-type]
    root_location: BoolProperty(  # type: ignore[valid-type]
        name="Root Location", default=True, description="Move the root bone with the subject"
    )
    root_scale_mode: EnumProperty(  # type: ignore[valid-type]
        name="Root Scale", items=ROOT_SCALE_ITEMS, default="AUTO"
    )
    root_scale: FloatProperty(  # type: ignore[valid-type]
        name="Scale", default=1.0, min=0.01, soft_max=10.0, description="Custom root scale"
    )
    blendshapes: BoolProperty(  # type: ignore[valid-type]
        name="Blendshapes", default=False, description="Drive shape keys on the face mesh"
    )
    record: BoolProperty(  # type: ignore[valid-type]
        name="Record",
        default=False,
        description="Insert keyframes while receiving (frame numbers follow the packet time)",
    )
    status: StringProperty(name="Status", default=live.STATUS_STOPPED)  # type: ignore[valid-type]
    fps: FloatProperty(name="Packets/s", default=0.0)  # type: ignore[valid-type]
    packets: IntProperty(name="Packets", default=0)  # type: ignore[valid-type]
    lost: IntProperty(name="Lost", default=0)  # type: ignore[valid-type]
    bad: IntProperty(name="Bad", default=0)  # type: ignore[valid-type]


CLASSES = (MocapBoneMap, MocapLiveSettings)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mocap_live = PointerProperty(type=MocapLiveSettings)  # type: ignore[attr-defined]


def unregister() -> None:
    del bpy.types.Scene.mocap_live  # type: ignore[attr-defined]
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
