"""Live MPOS listener on ``bpy.app.timers`` and pose application (needs ``bpy``).

Everything runs on Blender's main thread: the UDP socket is non-blocking and polled from a timer,
so no thread ever touches ``bpy``.  :func:`apply_frame` is the testable core (decode -> retarget ->
write pose bones / shape keys / keyframes); :func:`tick` is the timer callback around it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import bpy
import numpy as np

from . import mpos
from .armature import rig_from_armature
from .listener import MposListener, RateMeter
from .retarget import (
    RetargetError,
    RetargetPlan,
    RetargetResult,
    SourceSkeleton,
    frame_number,
    match_blendshapes,
    q_align_sign,
)
from .skeleton_data import OBJECT_PROP, load_skeleton, parse_skeleton

#: timer period (s); matches the 100 Hz stream
TICK_S = 0.01
#: minimum time between viewport redraw requests (s)
REDRAW_INTERVAL_S = 0.02
#: no packet for this long -> status "no data" and 0 fps
STALE_S = 1.0
#: shape-key / bone value precision below which a write is skipped (avoids needless updates)
BLEND_EPS = 1e-4

STATUS_STOPPED = "Stopped"
STATUS_WAITING = "Listening, waiting for data"
STATUS_LIVE = "Receiving"
STATUS_STALE = "No data"


@dataclass
class LiveState:
    """Module-level runtime state of the listener (not stored in the .blend)."""

    listener: MposListener | None = None
    plan: RetargetPlan | None = None
    obj_name: str = ""
    mesh_name: str = ""
    shape_map: dict[int, str] = field(default_factory=dict)
    meter: RateMeter = field(default_factory=RateMeter)
    prev_quat: np.ndarray | None = None
    rec_t0_us: int | None = None
    rec_start_frame: int = 0
    last_key_frame: int | None = None
    last_redraw: float = 0.0

    @property
    def running(self) -> bool:
        return self.listener is not None


STATE = LiveState()


# ------------------------------------------------------------------------------------------ setup
def source_for(obj: bpy.types.Object | None, settings_path: str = "") -> SourceSkeleton:
    """The mocap skeleton for ``obj``: its stored JSON, else the settings path, else the default."""
    if obj is not None and OBJECT_PROP in obj:
        return parse_skeleton(str(obj[OBJECT_PROP]))
    path = bpy.path.abspath(settings_path) if settings_path else ""
    return load_skeleton(path)[0]


def mapping_from_settings(
    settings: bpy.types.PropertyGroup, bone_names: set[str]
) -> dict[str, str]:
    """``{target: source}`` of the non-empty mapping rows that name an existing bone."""
    out: dict[str, str] = {}
    for item in settings.mapping:
        if item.target and item.target in bone_names and item.target not in out:
            out[item.target] = item.source
    return out


def build_plan(settings: bpy.types.PropertyGroup, obj: bpy.types.Object) -> RetargetPlan:
    """Retarget plan for the current settings (raises :class:`RetargetError`)."""
    rig = rig_from_armature(obj)
    source = source_for(obj, settings.skeleton_json)
    mapping = mapping_from_settings(settings, set(rig.names))
    return RetargetPlan.build(
        source, rig, mapping, settings.root_scale_mode, float(settings.root_scale)
    )


def reset_pose(obj: bpy.types.Object) -> None:
    """Identity basis transforms on every pose bone."""
    for pb in obj.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.location = (0.0, 0.0, 0.0)


def prepare(settings: bpy.types.PropertyGroup) -> None:
    """Validate the settings and build the plan / shape-key map into :data:`STATE`."""
    obj = settings.armature
    if obj is None or obj.type != "ARMATURE":
        raise RetargetError("choose an armature (or press 'Create Mocap Armature')")
    STATE.plan = build_plan(settings, obj)
    STATE.obj_name = obj.name
    STATE.prev_quat = None
    STATE.rec_t0_us = None
    STATE.last_key_frame = None
    reset_pose(obj)
    mesh = settings.mesh
    STATE.mesh_name = mesh.name if mesh is not None else ""
    STATE.shape_map = {}
    if mesh is not None and mesh.type == "MESH" and mesh.data.shape_keys is not None:
        names = [kb.name for kb in mesh.data.shape_keys.key_blocks]
        STATE.shape_map = match_blendshapes(names, mpos.ARKIT_BLENDSHAPES)


def start(settings: bpy.types.PropertyGroup) -> None:
    """Build the plan, bind the socket and register the timer."""
    stop(settings, quiet=True)
    prepare(settings)
    try:
        STATE.listener = MposListener(settings.host, int(settings.port))
    except OSError as exc:
        raise RetargetError(f"cannot listen on {settings.host}:{settings.port}: {exc}") from exc
    STATE.meter = RateMeter()
    settings.status = STATUS_WAITING
    settings.fps = 0.0
    if not bpy.app.timers.is_registered(tick):
        bpy.app.timers.register(tick, first_interval=TICK_S, persistent=False)


def stop(settings: bpy.types.PropertyGroup | None = None, quiet: bool = False) -> None:
    """Unregister the timer and close the socket."""
    if bpy.app.timers.is_registered(tick):
        bpy.app.timers.unregister(tick)
    if STATE.listener is not None:
        STATE.listener.close()
        STATE.listener = None
    STATE.rec_t0_us = None
    if settings is not None and not quiet:
        settings.status = STATUS_STOPPED
        settings.fps = 0.0


def shutdown() -> None:
    """Stop everything without touching scene properties (add-on unregister, file load)."""
    stop(None, quiet=True)
    STATE.plan = None
    STATE.obj_name = ""


# ---------------------------------------------------------------------------------------- applying
def apply_frame(
    frame: mpos.MposFrame,
    obj: bpy.types.Object,
    plan: RetargetPlan,
    *,
    root_location: bool = True,
    mesh: bpy.types.Object | None = None,
    shape_map: dict[int, str] | None = None,
    prev_quat: np.ndarray | None = None,
    keyframe: int | None = None,
) -> np.ndarray:
    """Write one MPOS frame into ``obj`` (pose bones) and ``mesh`` (shape keys).

    ``keyframe`` is the timeline frame to insert keyframes at (``None``: no keyframes).
    Returns the quaternions written (for sign continuity of the next call).
    """
    res: RetargetResult = plan.solve(frame.seg_quat, frame.root_pos)
    quats = res.basis_quat.copy()
    if prev_quat is not None:
        for b in range(len(quats)):
            quats[b] = q_align_sign(quats[b], prev_quat[b])
    pose_bones = obj.pose.bones
    for b, name in enumerate(plan.rig.names):
        if plan.src_of[b] < 0:
            continue
        pb = pose_bones[name]
        pb.rotation_quaternion = quats[b]
        if keyframe is not None:
            pb.keyframe_insert("rotation_quaternion", frame=keyframe, group=name)
    if plan.root_bone >= 0:
        pb = pose_bones[plan.rig.names[plan.root_bone]]
        pb.location = res.root_location if root_location else (0.0, 0.0, 0.0)
        if keyframe is not None and root_location:
            pb.keyframe_insert("location", frame=keyframe, group=pb.name)
    if mesh is not None and shape_map and frame.blendshapes is not None:
        keys = mesh.data.shape_keys.key_blocks if mesh.data.shape_keys else {}
        for idx, key_name in shape_map.items():
            kb = keys.get(key_name)
            if kb is None:
                continue
            value = float(np.clip(frame.blendshapes[idx], kb.slider_min, kb.slider_max))
            if abs(kb.value - value) > BLEND_EPS:
                kb.value = value
            if keyframe is not None:
                kb.keyframe_insert("value", frame=keyframe)
    return quats


def _tag_redraw(now: float) -> None:
    if now - STATE.last_redraw < REDRAW_INTERVAL_S:
        return
    STATE.last_redraw = now
    wm = bpy.context.window_manager
    for window in wm.windows:
        for area in window.screen.areas:
            if area.type in {"VIEW_3D", "PROPERTIES"}:
                area.tag_redraw()


def process(frames: list[mpos.MposFrame], settings: bpy.types.PropertyGroup) -> int:
    """Apply the packets drained in one tick; returns how many pose writes were made.

    The newest frame is always applied; while *Record* is on every frame that lands on a new
    timeline frame is applied and keyframed (frame number from the packet time, not wall clock).
    """
    obj = bpy.data.objects.get(STATE.obj_name)
    plan = STATE.plan
    if obj is None or plan is None or not frames:
        return 0
    mesh = bpy.data.objects.get(STATE.mesh_name) if STATE.mesh_name else None
    use_blend = bool(settings.blendshapes) and mesh is not None
    scene = bpy.context.scene
    written = 0
    last = len(frames) - 1
    for i, fr in enumerate(frames):
        key_frame: int | None = None
        if settings.record:
            if STATE.rec_t0_us is None:
                STATE.rec_t0_us = fr.t_us
                STATE.rec_start_frame = scene.frame_current
                STATE.last_key_frame = None
            f_no = frame_number(
                fr.t_us,
                STATE.rec_t0_us,
                STATE.rec_start_frame,
                scene.render.fps,
                scene.render.fps_base,
            )
            if f_no != STATE.last_key_frame:
                key_frame = f_no
                STATE.last_key_frame = f_no
        else:
            STATE.rec_t0_us = None
        if key_frame is None and i != last:
            continue
        STATE.prev_quat = apply_frame(
            fr,
            obj,
            plan,
            root_location=bool(settings.root_location),
            mesh=mesh if use_blend else None,
            shape_map=STATE.shape_map if use_blend else None,
            prev_quat=STATE.prev_quat,
            keyframe=key_frame,
        )
        written += 1
    return written


def tick() -> float | None:
    """Timer callback: drain the socket, apply, update the status. Returns the next interval."""
    listener = STATE.listener
    scene = bpy.context.scene
    settings = getattr(scene, "mocap_live", None)
    if listener is None or settings is None:
        return None
    try:
        frames = listener.drain()
        now = time.monotonic()
        hz = STATE.meter.update(len(frames), now)
        if frames:
            process(frames, settings)
            settings.status = STATUS_LIVE
            _tag_redraw(now)
        else:
            age = listener.age_s()
            if age is not None and age > STALE_S:
                settings.status = STATUS_STALE
                hz = 0.0
        settings.fps = float(hz)
        settings.packets = listener.received
        settings.lost = listener.lost
        settings.bad = listener.bad
    except Exception as exc:  # keep Blender alive; report in the panel
        settings.status = f"Error: {type(exc).__name__}: {exc}"
        stop(settings, quiet=True)
        return None
    return TICK_S
