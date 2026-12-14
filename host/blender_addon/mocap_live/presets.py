"""Bone-name mapping presets (no ``bpy``): source mocap bone -> target armature bone name.

A preset is a dict ``{source bone: wanted target bone}``; :func:`resolve_mapping` matches the wanted
names against the bones that actually exist in the target armature (exact, then separator- and
case-insensitive, then unique suffix, e.g. ``Armature_Hips``) and returns ``{target: source}`` for
:meth:`retarget.RetargetPlan.build`.  Source bones with no target are simply not driven;
target bones with no source follow their parent.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence

from .retarget import SourceSkeleton

PRESET_MOCAP = "MOCAP_LIVE"
PRESET_UNITY = "UNITY_HUMANOID"
PRESET_BVH = "BVH_NAMES"
PRESET_MIXAMO = "MIXAMO"
PRESET_RIGIFY = "RIGIFY_METARIG"
PRESET_CUSTOM = "CUSTOM"

#: (identifier, UI label, description) for the enum property
PRESET_ITEMS: tuple[tuple[str, str, str], ...] = (
    (PRESET_MOCAP, "Mocap Live", "Bones created by 'Create Mocap Armature' (host skeleton names)"),
    (
        PRESET_UNITY,
        "Unity Humanoid",
        "Hips, Spine, Chest, LeftUpperArm, ... (also VRM / VRChat rigs)",
    ),
    (PRESET_BVH, "BVH Names", "Names written by the host BVH exporter"),
    (PRESET_MIXAMO, "Mixamo", "mixamorig:Hips, mixamorig:Spine1, mixamorig:LeftArm, ..."),
    (PRESET_RIGIFY, "Rigify Metarig", "Rigify human metarig: spine, spine.001, upper_arm.L, ..."),
    (PRESET_CUSTOM, "Custom", "Mapping as edited in the list"),
)

_RIGIFY_CENTRE = {
    "pelvis": "spine",
    "spine": "spine.001",
    "chest": "spine.002",
    "neck": "spine.004",
    "head": "spine.006",
}
_RIGIFY_SIDE = {
    "shoulder": "shoulder",
    "upperarm": "upper_arm",
    "forearm": "forearm",
    "hand": "hand",
    "thigh": "thigh",
    "shin": "shin",
    "foot": "foot",
    "toe": "toe",
}
_MIXAMO_CENTRE = {
    "pelvis": "Hips",
    "spine": "Spine1",
    "chest": "Spine2",
    "neck": "Neck",
    "head": "Head",
}
_MIXAMO_SIDE = {
    "shoulder": "Shoulder",
    "upperarm": "Arm",
    "forearm": "ForeArm",
    "hand": "Hand",
    "thigh": "UpLeg",
    "shin": "Leg",
    "foot": "Foot",
    "toe": "ToeBase",
}


def _side_split(name: str) -> tuple[str, str] | None:
    """``"L_upperarm"`` -> ``("L", "upperarm")``; ``None`` for centre bones."""
    if name[:2] in ("L_", "R_"):
        return name[0], name[2:]
    return None


def _rigify(source: SourceSkeleton) -> dict[str, str]:
    out: dict[str, str] = {}
    for name in source.names:
        sp = _side_split(name)
        if sp is None:
            if name in _RIGIFY_CENTRE:
                out[name] = _RIGIFY_CENTRE[name]
        elif sp[1] in _RIGIFY_SIDE:
            out[name] = f"{_RIGIFY_SIDE[sp[1]]}.{sp[0]}"
    return out


def _mixamo(source: SourceSkeleton) -> dict[str, str]:
    out: dict[str, str] = {}
    for name in source.names:
        sp = _side_split(name)
        if sp is None:
            if name in _MIXAMO_CENTRE:
                out[name] = f"mixamorig:{_MIXAMO_CENTRE[name]}"
        elif sp[1] in _MIXAMO_SIDE:
            side = "Left" if sp[0] == "L" else "Right"
            out[name] = f"mixamorig:{side}{_MIXAMO_SIDE[sp[1]]}"
    return out


_BUILDERS: dict[str, Callable[[SourceSkeleton], dict[str, str]]] = {
    PRESET_MOCAP: lambda s: {n: n for n in s.names},
    PRESET_UNITY: lambda s: dict(zip(s.names, s.unity_names, strict=True)),
    PRESET_BVH: lambda s: dict(zip(s.names, s.bvh_names, strict=True)),
    PRESET_MIXAMO: _mixamo,
    PRESET_RIGIFY: _rigify,
}


def preset_mapping(preset: str, source: SourceSkeleton) -> dict[str, str]:
    """``{source bone: wanted target bone name}`` of a named preset (``CUSTOM`` -> empty)."""
    if preset == PRESET_CUSTOM:
        return {}
    try:
        return _BUILDERS[preset](source)
    except KeyError:
        raise ValueError(f"unknown preset {preset!r}") from None


def _norm(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


def resolve_name(wanted: str, available: Iterable[str]) -> str | None:
    """The existing bone name best matching ``wanted`` (or ``None``)."""
    names = list(available)
    if wanted in names:
        return wanted
    key = _norm(wanted)
    exact = [n for n in names if _norm(n) == key]
    if len(exact) == 1:
        return exact[0]
    suffix = [n for n in names if _norm(n).endswith(key)] if key else []
    if len(suffix) == 1:
        return suffix[0]
    return None


def resolve_mapping(
    wanted: Mapping[str, str], available: Sequence[str]
) -> tuple[dict[str, str], list[str]]:
    """Match a ``{source: wanted target}`` mapping to real bones.

    Returns ``({target: source}, [source bones without a target bone])``.  A target bone is used
    only once (first source in iteration order wins).
    """
    out: dict[str, str] = {}
    missing: list[str] = []
    for src, want in wanted.items():
        tgt = resolve_name(want, available)
        if tgt is None or tgt in out:
            missing.append(src)
        else:
            out[tgt] = src
    return out, missing


def guess_preset(available: Sequence[str], source: SourceSkeleton) -> tuple[str, int]:
    """The preset that resolves the most bones in ``available`` (``(preset id, bones matched)``)."""
    best = (PRESET_MOCAP, -1)
    for preset in _BUILDERS:
        matched = len(resolve_mapping(preset_mapping(preset, source), available)[0])
        if matched > best[1]:
            best = (preset, matched)
    return best
