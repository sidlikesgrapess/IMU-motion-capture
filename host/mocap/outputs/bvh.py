"""BVH writer (SPEC 9.11): HIERARCHY from the skeleton, MOTION from ``PoseFrame`` s.

Axis convention
---------------
Files are written in the common **Y-up** convention with the character facing **+Z** (left = +X):
``(x, y, z)_file = (x_W, z_W, -y_W)`` (:func:`mocap.math3d.zup_to_yup_points`).  With Blender's
BVH importer defaults (*Forward -Z, Up Y*) this imports **upright, facing -Y, left = +X**, i.e.
the same as our world W.  Rotations are converted with the matching change of basis
(:func:`mocap.math3d.zup_to_yup_quat`).

Hierarchy
---------
The 21 bones of :mod:`mocap.skeleton` become joints (names from ``skeleton.BVH_BONE_NAMES``),
``pelvis`` is the ROOT with six channels (``Xposition Yposition Zposition`` + three rotations, root
OFFSET 0 -- the channels carry the absolute pelvis position), every other joint has three rotation
channels in ``rotation_order`` (default ``ZXY``: the first letter is the outermost rotation,
``R = R_z R_x R_y`` for ZXY).  The five end sites (head, hands, toes) are ``End Site``
blocks.  Joint OFFSETs are the N-pose rest offsets (``rest_pose="N"``, every rotation is then
relative to the N-pose = identity in the file at the calibration pose) or the offsets of a T-pose
(``rest_pose="T"``, arms rotated out by :class:`mocap.outputs.rest.RestPose`; rotations relative
to that T-pose).  Lengths are written in metres (``units="m"``) or centimetres (``"cm"``).

Frames
------
Frames are placed on a fixed ``rate_hz`` grid from their ``t_us`` (the first frame is time 0): a
frame is emitted for every grid instant less than half a period past its timestamp, so a gap in the
input repeats the next frame (hold), and an input faster than ``rate_hz`` is decimated.  Euler
angles are unwrapped over time (no +-180 deg flips); they may leave +-180 deg.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .. import math3d
from ..skeleton import (
    BONE,
    BONE_PARENTS,
    BONES,
    BVH_BONE_NAMES,
    END_SITE_PARENT,
    END_SITES,
    N_BONES,
    Skeleton,
)
from ..types import PoseFrame
from .rest import T_POSE_ABDUCTION_DEG, RestPose

FloatArray = NDArray[np.float64]

#: Metres -> file length unit.
UNIT_SCALE: dict[str, float] = {"m": 1.0, "cm": 100.0}
DEFAULT_ROTATION_ORDER: str = "ZXY"
BVH_DEFAULT_RATE_HZ: float = 100.0
US_PER_S: float = 1_000_000.0
INDENT: str = "  "
NUMBER_DECIMALS: int = 6
NUMBER_FORMAT: str = "{:." + str(NUMBER_DECIMALS) + "f}"


def _num(x: float) -> str:
    """Format a number (``x + 0.0`` turns ``-0.0`` into ``0.0``)."""
    return NUMBER_FORMAT.format(round(float(x), NUMBER_DECIMALS) + 0.0)


POSITION_CHANNELS: tuple[str, str, str] = ("Xposition", "Yposition", "Zposition")


def _children() -> dict[int, list[int]]:
    ch: dict[int, list[int]] = {b: [] for b in range(N_BONES)}
    for b, p in enumerate(BONE_PARENTS):
        if p >= 0:
            ch[p].append(b)
    return ch


def joint_order() -> list[int]:
    """Bone indices in file (depth-first) order -- also the order of the MOTION columns."""
    ch = _children()
    out: list[int] = []

    def visit(b: int) -> None:
        out.append(b)
        for c in ch[b]:
            visit(c)

    visit(0)
    return out


class BvhWriter:
    """Accumulates ``PoseFrame`` s and writes a BVH file.

    Parameters
    ----------
    skeleton:
        Rest geometry (N-pose offsets).
    units, rest_pose, rotation_order:
        See the module docstring.
    rate_hz:
        Output frame rate (``Frame Time = 1 / rate_hz``).
    """

    def __init__(
        self,
        skeleton: Skeleton,
        *,
        units: str = "m",
        rest_pose: str = "N",
        rotation_order: str = DEFAULT_ROTATION_ORDER,
        rate_hz: float = BVH_DEFAULT_RATE_HZ,
    ) -> None:
        if units not in UNIT_SCALE:
            raise ValueError(f"units must be one of {sorted(UNIT_SCALE)}")
        if rest_pose not in ("N", "T"):
            raise ValueError("rest_pose must be 'N' or 'T'")
        order = rotation_order.upper()
        if len(order) != 3 or sorted(order) != ["X", "Y", "Z"]:
            raise ValueError("rotation_order must be a permutation of XYZ")
        if rate_hz <= 0:
            raise ValueError("rate_hz must be > 0")
        self.skeleton = skeleton
        self.units = units
        self.scale = UNIT_SCALE[units]
        self.rest_pose = rest_pose
        self.rotation_order = order
        self.rate_hz = float(rate_hz)
        self.rest = RestPose(skeleton, T_POSE_ABDUCTION_DEG if rest_pose == "T" else 0.0)
        self._order = joint_order()
        self._period_us = US_PER_S / self.rate_hz
        self._t0_us: int | None = None
        self._next_us: float = 0.0
        self._roots: list[FloatArray] = []
        self._locals: list[FloatArray] = []

    # -- input -----------------------------------------------------------------------------------
    @property
    def n_frames(self) -> int:
        """Number of frames accumulated so far."""
        return len(self._roots)

    def add(self, pose: PoseFrame) -> int:
        """Add one solver frame; returns the number of BVH frames emitted for it (0, 1, ...)."""
        t = int(pose.t_us)
        if self._t0_us is None:
            self._t0_us = t
            self._next_us = float(t)
        emitted = 0
        local: FloatArray | None = None
        while self._next_us < t + 0.5 * self._period_us:
            if local is None:
                local = self.rest.local_quats(pose.seg_quat, pose.valid)
            self._roots.append(np.asarray(pose.root_pos, dtype=np.float64).copy())
            self._locals.append(local)
            self._next_us += self._period_us
            emitted += 1
        return emitted

    def add_frames(self, poses: Iterable[PoseFrame]) -> None:
        """Add many solver frames."""
        for p in poses:
            self.add(p)

    # -- output ----------------------------------------------------------------------------------
    def _motion_matrix(self) -> FloatArray:
        """``(n_frames, 6 + 3 * (N_BONES - 1))`` channel values: root position (file units) and
        rotation angles in degrees, in file order."""
        n = self.n_frames
        cols = 3 + 3 * N_BONES
        out = np.zeros((n, cols))
        if n == 0:
            return out
        roots = math3d.zup_to_yup_points(np.stack(self._roots)) * self.scale
        local_w = np.stack(self._locals)  # (n, N_BONES, 4) in W axes
        local_f = math3d.zup_to_yup_quat(local_w)
        ang = math3d.quat_to_euler(local_f, self.rotation_order)  # (n, N_BONES, 3) rad
        ang = np.unwrap(ang, axis=0)
        out[:, 0:3] = roots
        for k, b in enumerate(self._order):
            out[:, 3 + 3 * k : 6 + 3 * k] = np.degrees(ang[:, b, :])
        return out

    def hierarchy_text(self) -> str:
        """The HIERARCHY section."""
        ch = _children()
        end_of: dict[int, list[int]] = {}
        for e, p in enumerate(END_SITE_PARENT):
            end_of.setdefault(p, []).append(e)
        lines: list[str] = ["HIERARCHY"]
        rot = " ".join(f"{a}rotation" for a in self.rotation_order)

        def fmt(v: FloatArray) -> str:
            return " ".join(_num(x) for x in v)

        def joint(b: int, depth: int) -> None:
            pad = INDENT * depth
            name = BVH_BONE_NAMES[BONES[b]]
            keyword = "ROOT" if b == 0 else "JOINT"
            off = math3d.zup_to_yup_points(self.rest.offsets[b]) * self.scale
            lines.append(f"{pad}{keyword} {name}")
            lines.append(f"{pad}{{")
            lines.append(f"{pad}{INDENT}OFFSET {fmt(off)}")
            if b == 0:
                lines.append(f"{pad}{INDENT}CHANNELS 6 {' '.join(POSITION_CHANNELS)} {rot}")
            else:
                lines.append(f"{pad}{INDENT}CHANNELS 3 {rot}")
            for c in ch[b]:
                joint(c, depth + 1)
            for e in end_of.get(b, []):
                eoff = math3d.zup_to_yup_points(self.rest.end_offsets[e]) * self.scale
                lines.append(f"{pad}{INDENT}End Site")
                lines.append(f"{pad}{INDENT}{{")
                lines.append(f"{pad}{INDENT * 2}OFFSET {fmt(eoff)}")
                lines.append(f"{pad}{INDENT}}}")
            lines.append(f"{pad}}}")

        joint(BONE["pelvis"], 0)
        return "\n".join(lines)

    def to_string(self) -> str:
        """The whole BVH file as text."""
        m = self._motion_matrix()
        head = [
            self.hierarchy_text(),
            "MOTION",
            f"Frames: {m.shape[0]}",
            f"Frame Time: {1.0 / self.rate_hz:.8f}",
        ]
        rows = [" ".join(_num(x) for x in row) for row in m]
        return "\n".join([*head, *rows]) + "\n"

    def write(self, path: str | Path) -> Path:
        """Write the file (UTF-8, ``\\n`` line ends); returns the path."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8", newline="\n") as f:
            f.write(self.to_string())
        return p

    @property
    def joint_names(self) -> list[str]:
        """Joint names in file order (end sites excluded)."""
        return [BVH_BONE_NAMES[BONES[b]] for b in self._order]

    @property
    def n_end_sites(self) -> int:
        """Number of End Site blocks."""
        return len(END_SITES)


def write_bvh(
    path: str | Path, skeleton: Skeleton, poses: Iterable[PoseFrame], **kwargs: object
) -> Path:
    """Convenience: write ``poses`` to ``path`` (kwargs: see :class:`BvhWriter`)."""
    w = BvhWriter(skeleton, **kwargs)  # type: ignore[arg-type]
    w.add_frames(poses)
    return w.write(path)
