"""Small, independent BVH reader for tests (shares no code with ``mocap.outputs.bvh``).

Parses HIERARCHY / MOTION, and computes joint and end-site positions per frame with plain 3x3
rotation matrices built from the channel order of each joint (``R = R_a1 R_a2 R_a3``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

AXES = {"X": 0, "Y": 1, "Z": 2}


@dataclass
class Joint:
    name: str
    parent: int  # -1 for the root
    offset: np.ndarray
    channels: list[str] = field(default_factory=list)
    is_end: bool = False
    first_channel: int = 0


@dataclass
class Bvh:
    joints: list[Joint]
    frame_time: float
    data: np.ndarray  # (frames, channels)

    @property
    def n_frames(self) -> int:
        return int(self.data.shape[0])

    def index(self, name: str) -> int:
        return next(i for i, j in enumerate(self.joints) if j.name == name)

    def positions(self, frame: int) -> np.ndarray:
        """``(n_joints, 3)`` world positions (file axes and units) of all joints and end sites."""
        row = self.data[frame]
        pos = np.zeros((len(self.joints), 3))
        rot = [np.eye(3) for _ in self.joints]
        for i, j in enumerate(self.joints):
            local = np.eye(3)
            trans = np.zeros(3)
            for k, ch in enumerate(j.channels):
                v = float(row[j.first_channel + k])
                if ch.endswith("position"):
                    trans[AXES[ch[0]]] = v
                else:
                    local = local @ axis_rotation(ch[0], math.radians(v))
            if j.parent < 0:
                pos[i] = j.offset + trans
                rot[i] = local
            else:
                pos[i] = pos[j.parent] + rot[j.parent] @ (j.offset + trans)
                rot[i] = rot[j.parent] @ local
        return pos

    def rotations(self, frame: int) -> list[np.ndarray]:
        """World rotation matrices of every joint at ``frame`` (end sites inherit the parent's)."""
        row = self.data[frame]
        rot: list[np.ndarray] = []
        for j in self.joints:
            local = np.eye(3)
            for k, ch in enumerate(j.channels):
                if not ch.endswith("position"):
                    local = local @ axis_rotation(
                        ch[0], math.radians(float(row[j.first_channel + k]))
                    )
            rot.append(local if j.parent < 0 else rot[j.parent] @ local)
        return rot


def axis_rotation(axis: str, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    if axis == "X":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)
    if axis == "Y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def parse_bvh(text: str) -> Bvh:
    tokens = text.replace("{", " { ").replace("}", " } ").split()
    pos = 0

    def take() -> str:
        nonlocal pos
        t = tokens[pos]
        pos += 1
        return t

    assert take() == "HIERARCHY"
    joints: list[Joint] = []
    n_channels = 0

    def parse_joint(parent: int, is_end: bool) -> None:
        nonlocal n_channels
        if is_end:
            assert take() == "Site"
            name = f"{joints[parent].name}_End"
        else:
            name = take()
        idx = len(joints)
        joint = Joint(name, parent, np.zeros(3), is_end=is_end)
        joints.append(joint)
        assert take() == "{"
        while True:
            t = take()
            if t == "OFFSET":
                joint.offset = np.array([float(take()) for _ in range(3)])
            elif t == "CHANNELS":
                n = int(take())
                joint.channels = [take() for _ in range(n)]
                joint.first_channel = n_channels
                n_channels += n
            elif t == "JOINT":
                parse_joint(idx, False)
            elif t == "End":
                parse_joint(idx, True)
            elif t == "}":
                return
            else:
                raise ValueError(f"unexpected token {t!r}")

    assert take() == "ROOT"
    parse_joint(-1, False)
    assert take() == "MOTION"
    assert take() == "Frames:"
    n_frames = int(take())
    assert take() == "Frame"
    assert take() == "Time:"
    frame_time = float(take())
    values = np.array([float(t) for t in tokens[pos:]])
    data = values.reshape(n_frames, n_channels)
    return Bvh(joints, frame_time, data)


def read_bvh(path: str | Path) -> Bvh:
    return parse_bvh(Path(path).read_text(encoding="utf-8"))
