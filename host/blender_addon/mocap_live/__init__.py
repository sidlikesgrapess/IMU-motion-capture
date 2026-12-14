"""Mocap Live: drive an armature (and shape keys) from the IMU mocap host's MPOS pose stream.

Workflow: sidebar > Mocap > *Create Mocap Armature* (or pick your own rig and a name-mapping
preset), *Start*, optionally *Record* to insert keyframes.  The add-on does not import the host
package; the MPOS decoder is vendored (``mpos.py``) and the retargeting maths is bpy-free
(``retarget.py``).
"""

from __future__ import annotations

bl_info = {
    "name": "Mocap Live",
    "author": "imu-mocap-suit",
    "version": (1, 0, 0),
    "blender": (4, 2, 0),
    "location": "3D Viewport > Sidebar > Mocap",
    "description": "Live IMU mocap (MPOS UDP stream) to armature, shape keys and keyframes",
    "category": "Animation",
}

try:
    import bpy
    from bpy.app.handlers import persistent
except ImportError:  # pure-math import outside Blender (unit tests)
    bpy = None  # type: ignore[assignment]

if bpy is not None:
    from . import live, operators, panel, settings

    @persistent  # type: ignore[untyped-decorator]
    def _on_load(_dummy: object = None) -> None:
        """A loaded file invalidates object references: stop listening, drop saved status."""
        live.shutdown()
        for scene in bpy.data.scenes:
            scene.mocap_live.status = live.STATUS_STOPPED
            scene.mocap_live.fps = 0.0

    def register() -> None:
        settings.register()
        operators.register()
        panel.register()
        if _on_load not in bpy.app.handlers.load_post:
            bpy.app.handlers.load_post.append(_on_load)

    def unregister() -> None:
        if _on_load in bpy.app.handlers.load_post:
            bpy.app.handlers.load_post.remove(_on_load)
        live.shutdown()
        panel.unregister()
        operators.unregister()
        settings.unregister()
