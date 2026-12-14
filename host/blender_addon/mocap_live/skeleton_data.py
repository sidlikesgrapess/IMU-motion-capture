"""Loading of the skeleton description (JSON) that the host exports (no ``bpy``)."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from .retarget import RetargetError, SourceSkeleton

DEFAULT_SKELETON_PATH = Path(__file__).with_name("default_skeleton.json")
#: custom property on armature objects created by the add-on (the JSON text they were built from)
OBJECT_PROP = "mocap_live_skeleton"


@lru_cache(maxsize=8)
def parse_skeleton(text: str) -> SourceSkeleton:
    """Parse JSON text (cached: the text is the key)."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RetargetError(f"skeleton JSON is not valid: {exc}") from exc
    return SourceSkeleton.from_dict(data)


def read_skeleton_text(path: str = "") -> str:
    """The JSON text at ``path`` (``//`` Blender-relative paths must be resolved by the caller);
    the built-in default skeleton when ``path`` is empty."""
    p = Path(path) if path else DEFAULT_SKELETON_PATH
    try:
        return p.read_text(encoding="utf-8")
    except OSError as exc:
        raise RetargetError(f"cannot read skeleton JSON {p}: {exc}") from exc


def load_skeleton(path: str = "") -> tuple[SourceSkeleton, str]:
    """``(skeleton, json text)`` from ``path`` or the built-in default."""
    text = read_skeleton_text(path)
    return parse_skeleton(text), text
