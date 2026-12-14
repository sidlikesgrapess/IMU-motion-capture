"""Decoder for the UDP packets of Epic's Live Link Face iPhone app (``docs/notes/livelinkface.md``).

Packet (version 6), **big endian**, one datagram per video frame::

    u8   version = 6
    u32  n, char[n]    device id (UTF-8, not terminated)
    u32  n, char[n]    subject name
    i32  frame, f32 subframe, i32 fps, i32 fps_denominator      (the app's timecode)
    u8   count = 61
    f32  values[61]    52 blendshapes in the app's order, then HeadYaw/Pitch/Roll and the eye
                       rotations (LeftEye / RightEye yaw, pitch, roll)

The app's frame time is its own timecode, so the host ignores it and uses the arrival time.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .protocol import ARKIT_BLENDSHAPES, N_BLENDSHAPES, ProtocolError

LLF_VERSION: int = 6
LLF_N_VALUES: int = 61  #: 52 blendshapes + 3 head rotation + 6 eye rotation curves
LLF_DEFAULT_PORT: int = 11111
_MAX_STRING = 256  #: sanity bound on the device id / subject name length

#: Blendshape order of the app (left eye, right eye, jaw, mouth, brow, cheek, nose, tongue).
_LLF_ORDER: tuple[str, ...] = (
    "eyeBlinkLeft", "eyeLookDownLeft", "eyeLookInLeft", "eyeLookOutLeft", "eyeLookUpLeft",
    "eyeSquintLeft", "eyeWideLeft",
    "eyeBlinkRight", "eyeLookDownRight", "eyeLookInRight", "eyeLookOutRight", "eyeLookUpRight",
    "eyeSquintRight", "eyeWideRight",
    "jawForward", "jawLeft", "jawRight", "jawOpen",
    "mouthClose", "mouthFunnel", "mouthPucker", "mouthLeft", "mouthRight",
    "mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthDimpleLeft", "mouthDimpleRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthPressLeft", "mouthPressRight", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthUpperUpLeft", "mouthUpperUpRight",
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "noseSneerLeft", "noseSneerRight", "tongueOut",
)  # fmt: skip
assert len(_LLF_ORDER) == N_BLENDSHAPES
#: ``values[:52][_TO_ARKIT]`` is in :data:`mocap.protocol.ARKIT_BLENDSHAPES` order.
_TO_ARKIT: NDArray[np.intp] = np.array([_LLF_ORDER.index(n) for n in ARKIT_BLENDSHAPES])
_U32 = struct.Struct(">I")
_FRAME = struct.Struct(">ifii")


@dataclass(frozen=True)
class LiveLinkFacePacket:
    """One decoded datagram."""

    device_id: str
    subject: str
    blendshapes: NDArray[np.float32]  #: (52,), ARKIT_BLENDSHAPES order, clipped to [0, 1]
    head_rotation: tuple[
        float, float, float
    ]  #: HeadYaw, HeadPitch, HeadRoll as sent (unit unverified)


def _string(data: bytes, off: int) -> tuple[str, int]:
    if len(data) < off + 4:
        raise ProtocolError("Live Link Face: truncated string length")
    (n,) = _U32.unpack_from(data, off)
    off += 4
    if n > _MAX_STRING or len(data) < off + n:
        raise ProtocolError("Live Link Face: bad string length")
    return data[off : off + n].decode("utf-8", errors="replace"), off + n


def decode_livelink_face(data: bytes) -> LiveLinkFacePacket:
    """Decode one datagram; :class:`~mocap.protocol.ProtocolError` if it is not a v6 packet."""
    if not data or data[0] != LLF_VERSION:
        raise ProtocolError("Live Link Face: not a version 6 packet")
    device_id, off = _string(data, 1)
    subject, off = _string(data, off)
    off += _FRAME.size
    if len(data) < off + 1 + 4 * LLF_N_VALUES:
        raise ProtocolError("Live Link Face: truncated packet")
    if data[off] != LLF_N_VALUES:
        raise ProtocolError(f"Live Link Face: {data[off]} values, expected {LLF_N_VALUES}")
    vals = np.frombuffer(data, dtype=">f4", count=LLF_N_VALUES, offset=off + 1).astype(np.float32)
    bs = np.clip(np.nan_to_num(vals[:N_BLENDSHAPES]), 0.0, 1.0)[_TO_ARKIT]
    yaw, pitch, roll = (float(v) for v in vals[N_BLENDSHAPES : N_BLENDSHAPES + 3])
    return LiveLinkFacePacket(device_id, subject, bs.astype(np.float32), (yaw, pitch, roll))
