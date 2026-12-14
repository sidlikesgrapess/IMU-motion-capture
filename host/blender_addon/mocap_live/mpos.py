"""MPOS v1 pose-stream datagram decoder / encoder (SPEC 5.6), vendored for the add-on.

The add-on must not import the host package, so this module re-implements the 488-byte wire
format with ``struct`` and ``numpy`` only.  It is kept bit-compatible with
``mocap.protocol.unpack_mpos`` (the host test-suite checks both against each other).

Layout (little endian): ``'MPOS', u8 version=1, u8 n_seg=15, u8 flags (bit0 blendshapes valid),
u8 rsv, u32 seq, u64 t_us, f32 root_pos[3], f32 seg_quat[15][4] (w,x,y,z, segment -> W),
f32 contacts[2], f32 blendshapes[52]``.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

MAGIC = b"MPOS"
VERSION = 1
N_SEG = 15
N_BLENDSHAPES = 52
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 39560
FLAG_BLENDSHAPES_VALID = 1 << 0

_HEADER = struct.Struct("<4sBBBBIQ")
HEADER_SIZE = _HEADER.size
N_FLOATS = 3 + 4 * N_SEG + 2 + N_BLENDSHAPES
SIZE = HEADER_SIZE + 4 * N_FLOATS  # 488

#: ARKit ``ARFaceAnchor.BlendShapeLocation`` names in wire order.
ARKIT_BLENDSHAPES: tuple[str, ...] = (
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",
    "mouthClose",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "noseSneerLeft",
    "noseSneerRight",
    "tongueOut",
)


class MposError(ValueError):
    """A datagram that is not a valid MPOS v1 packet."""


@dataclass
class MposFrame:
    """One decoded pose-stream packet."""

    seq: int
    t_us: int
    root_pos: np.ndarray  # (3,) pelvis joint in W, metres
    seg_quat: np.ndarray  # (15, 4) w, x, y, z, segment -> W
    contacts: np.ndarray  # (2,) left, right foot contact probability
    blendshapes: np.ndarray | None  # (52,) or None when the valid flag is clear


def decode(data: bytes | bytearray | memoryview) -> MposFrame:
    """Parse one datagram; raises :class:`MposError` on any mismatch."""
    buf = bytes(data)
    if len(buf) != SIZE:
        raise MposError(f"expected {SIZE} bytes, got {len(buf)}")
    magic, version, n_seg, flags, _rsv, seq, t_us = _HEADER.unpack_from(buf, 0)
    if magic != MAGIC:
        raise MposError("bad magic")
    if version != VERSION or n_seg != N_SEG:
        raise MposError(f"unsupported version/n_seg {version}/{n_seg}")
    f = np.frombuffer(buf, dtype="<f4", offset=HEADER_SIZE).astype(np.float64)
    quat_end = 3 + 4 * N_SEG
    return MposFrame(
        seq=seq,
        t_us=t_us,
        root_pos=f[:3].copy(),
        seg_quat=f[3:quat_end].reshape(N_SEG, 4).copy(),
        contacts=f[quat_end : quat_end + 2].copy(),
        blendshapes=f[quat_end + 2 :].copy() if flags & FLAG_BLENDSHAPES_VALID else None,
    )


def encode(frame: MposFrame) -> bytes:
    """Serialise a frame (used by tests and by tools that feed the add-on)."""
    flags = FLAG_BLENDSHAPES_VALID if frame.blendshapes is not None else 0
    bs = np.zeros(N_BLENDSHAPES) if frame.blendshapes is None else frame.blendshapes
    head = _HEADER.pack(MAGIC, VERSION, N_SEG, flags, 0, frame.seq & 0xFFFFFFFF, frame.t_us)
    body = np.concatenate(
        [
            np.asarray(frame.root_pos, dtype=np.float64).reshape(3),
            np.asarray(frame.seg_quat, dtype=np.float64).reshape(4 * N_SEG),
            np.asarray(frame.contacts, dtype=np.float64).reshape(2),
            np.asarray(bs, dtype=np.float64).reshape(N_BLENDSHAPES),
        ]
    ).astype("<f4")
    return head + body.tobytes()
