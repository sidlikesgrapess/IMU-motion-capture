"""VMC protocol (OSC over UDP) output, SPEC 9.11.

Messages sent per frame, bundled into **one** OSC bundle::

    /VMC/Ext/OK        i  loaded (1)
    /VMC/Ext/T         f  seconds since the first frame
    /VMC/Ext/Root/Pos  s f f f f f f f   "root", position (x y z), rotation (x y z w)
    /VMC/Ext/Bone/Pos  s f f f f f f f   Unity HumanBodyBones name, local position, local rotation
                                         (21 mapped bones, see ``skeleton.UNITY_BONE_NAMES``)
    /VMC/Ext/Blend/Val s f               ARKit blendshape name, value (52 of them, if available)
    /VMC/Ext/Blend/Apply                 (no arguments; after the blendshapes)

Coordinate conventions
----------------------
Our world W is right-handed, Z-up, the subject faces -Y and the subject's left is +X.  VMC uses
Unity coordinates: **left-handed**, Y-up, the character faces +Z, so the character's left is -X.
:data:`W_TO_UNITY_MATRIX` maps points ``(x, y, z)_W -> (-x, z, -y)_U``; it has determinant -1
(a reflection), so rotations are not conjugated like a plain change of basis: a rotation
``R_W`` becomes ``R_U = M R_W M^T`` which, as a quaternion ``(w, v)``, is ``(w, det(M) * M v)``
(the axis is a pseudovector).  Both are implemented once, in :func:`w_to_unity_quat`, and
tested with basis vectors.  Quaternions on the wire are ``(x, y, z, w)``.

Bone rotations are **local** (parent-relative) rotations relative to a **T-pose** rest (Unity
humanoid): the N-pose -> T-pose correction of the arm chains is derived from the skeleton by
:class:`mocap.outputs.rest.RestPose`; a subject standing in the N-pose therefore produces arms
rotated down by 90 deg, a subject in a T-pose produces identity rotations for every bone.

Root handling (``root_mode``): ``"floor"`` -- ``Root/Pos`` is the point on the floor under the
pelvis (x, 0, z in Unity), identity rotation, and the Hips bone carries ``(0, height, 0)`` as its
local position; ``"hips"`` -- ``Root/Pos`` is the pelvis itself and Hips has local position 0.
"""

from __future__ import annotations

import socket
from collections.abc import Iterable
from types import TracebackType

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pythonosc.osc_bundle import OscBundle
from pythonosc.osc_bundle_builder import IMMEDIATELY, OscBundleBuilder
from pythonosc.osc_message_builder import OscMessageBuilder

from ..protocol import ARKIT_BLENDSHAPES
from ..skeleton import BONES, UNITY_BONE_NAMES, Skeleton
from ..types import PoseFrame
from .rest import RestPose

FloatArray = NDArray[np.float64]

VMC_DEFAULT_HOST: str = "127.0.0.1"
VMC_DEFAULT_PORT: int = 39539
SOURCE_RATE_HZ: float = 100.0
US_PER_S: float = 1_000_000.0

ADDR_OK = "/VMC/Ext/OK"
ADDR_TIME = "/VMC/Ext/T"
ADDR_ROOT = "/VMC/Ext/Root/Pos"
ADDR_BONE = "/VMC/Ext/Bone/Pos"
ADDR_BLEND_VAL = "/VMC/Ext/Blend/Val"
ADDR_BLEND_APPLY = "/VMC/Ext/Blend/Apply"
ROOT_NAME = "root"
OK_LOADED = 1

#: W (Z-up, right-handed, subject faces -Y, left = +X) -> Unity (Y-up, left-handed, faces +Z,
#: left = -X):  (x, y, z)_U = (-x_W, z_W, -y_W).
W_TO_UNITY_MATRIX: FloatArray = np.array(
    [
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
    ]
)
_HANDEDNESS: float = float(np.sign(np.linalg.det(W_TO_UNITY_MATRIX)))  # -1: reflection


def w_to_unity_point(p: ArrayLike) -> FloatArray:
    """Convert points/vectors ``(..., 3)`` from W to Unity coordinates."""
    return np.asarray(p, dtype=np.float64) @ W_TO_UNITY_MATRIX.T


def w_to_unity_quat(q: ArrayLike) -> FloatArray:
    """Convert rotation quaternions ``(..., 4)`` ``(w, x, y, z)`` of W to Unity ``(x, y, z, w)``.

    ``R_U = M R_W M^T`` (``M`` = :data:`W_TO_UNITY_MATRIX`); as quaternions the vector part is
    ``det(M) * M v`` and the scalar part is unchanged, so that for any vector ``u`` in W
    ``q_U (M u) q_U^* = M (q_W u q_W^*)``.
    """
    a = np.asarray(q, dtype=np.float64)
    v = _HANDEDNESS * (a[..., 1:] @ W_TO_UNITY_MATRIX.T)
    return np.concatenate([v, a[..., :1]], axis=-1)


def blend_name(arkit_name: str, style: str) -> str:
    """Blendshape name as sent: ``"arkit"`` (``eyeBlinkLeft``) or ``"pascal"``
    (``EyeBlinkLeft``)."""
    if style == "pascal":
        return arkit_name[:1].upper() + arkit_name[1:]
    return arkit_name


def _message(address: str, *args: tuple[str, object]) -> object:
    mb = OscMessageBuilder(address=address)
    for arg_type, value in args:
        mb.add_arg(value, arg_type)
    return mb.build()


def _bone_args(name: str, pos: FloatArray, quat_xyzw: FloatArray) -> tuple[tuple[str, object], ...]:
    return (
        ("s", name),
        *(("f", float(v)) for v in pos),
        *(("f", float(v)) for v in quat_xyzw),
    )


class VmcEncoder:
    """Builds the per-frame OSC bundle from a ``PoseFrame`` (no sockets)."""

    def __init__(
        self,
        skeleton: Skeleton,
        *,
        send_blendshapes: bool = True,
        root_mode: str = "floor",
        blend_name_style: str = "arkit",
        arm_abduction_deg: float = 90.0,
    ) -> None:
        if root_mode not in ("floor", "hips"):
            raise ValueError("root_mode must be 'floor' or 'hips'")
        self.skeleton = skeleton
        self.rest = RestPose(skeleton, arm_abduction_deg)
        self.send_blendshapes = send_blendshapes
        self.root_mode = root_mode
        self.blend_names = tuple(blend_name(n, blend_name_style) for n in ARKIT_BLENDSHAPES)
        self._bone_pos_unity = w_to_unity_point(self.rest.offsets)  # (N_BONES, 3) local positions
        self._t0_us: int | None = None

    def bone_messages_data(self, pose: PoseFrame) -> tuple[FloatArray, FloatArray, FloatArray]:
        """``(root_pos_U (3,), bone_pos_U (N_BONES,3), bone_quat_U (N_BONES,4 xyzw))`` of a pose."""
        local = self.rest.local_quats(pose.seg_quat, pose.valid)
        q_u = w_to_unity_quat(local)
        q_u /= np.linalg.norm(q_u, axis=-1, keepdims=True)
        root_w = np.asarray(pose.root_pos, dtype=np.float64)
        bone_pos = self._bone_pos_unity.copy()
        if self.root_mode == "floor":
            root_u = w_to_unity_point(np.array([root_w[0], root_w[1], 0.0]))
            bone_pos[0] = w_to_unity_point(np.array([0.0, 0.0, root_w[2]]))
        else:
            root_u = w_to_unity_point(root_w)
            bone_pos[0] = 0.0
        return root_u, bone_pos, q_u

    def encode(self, pose: PoseFrame) -> OscBundle:
        """OSC bundle for one pose (OK, T, Root/Pos, 21 x Bone/Pos, [52 x Blend/Val, Apply])."""
        if self._t0_us is None:
            self._t0_us = int(pose.t_us)
        root_u, bone_pos, q_u = self.bone_messages_data(pose)
        bb = OscBundleBuilder(IMMEDIATELY)
        bb.add_content(_message(ADDR_OK, ("i", OK_LOADED)))
        bb.add_content(_message(ADDR_TIME, ("f", (int(pose.t_us) - self._t0_us) / US_PER_S)))
        identity = np.array([0.0, 0.0, 0.0, 1.0])
        bb.add_content(_message(ADDR_ROOT, *_bone_args(ROOT_NAME, root_u, identity)))
        for b, bone in enumerate(BONES):
            bb.add_content(
                _message(ADDR_BONE, *_bone_args(UNITY_BONE_NAMES[bone], bone_pos[b], q_u[b]))
            )
        if self.send_blendshapes and pose.blendshapes is not None:
            vals = np.asarray(pose.blendshapes, dtype=np.float64)
            for name, v in zip(self.blend_names, vals, strict=True):
                bb.add_content(_message(ADDR_BLEND_VAL, ("s", name), ("f", float(v))))
            bb.add_content(_message(ADDR_BLEND_APPLY))
        return bb.build()


class VmcSender:
    """Sends ``PoseFrame`` s as VMC bundles over UDP (default 127.0.0.1:39539).

    ``rate_hz`` decimates the 100 Hz tick stream (every ``round(source_rate_hz / rate_hz)``-th
    frame is sent).
    """

    def __init__(
        self,
        skeleton: Skeleton,
        host: str = VMC_DEFAULT_HOST,
        port: int = VMC_DEFAULT_PORT,
        rate_hz: float = SOURCE_RATE_HZ,
        source_rate_hz: float = SOURCE_RATE_HZ,
        **encoder_kwargs: object,
    ) -> None:
        if rate_hz <= 0 or source_rate_hz <= 0:
            raise ValueError("rates must be > 0")
        self.encoder = VmcEncoder(skeleton, **encoder_kwargs)  # type: ignore[arg-type]
        self.addr = (host, int(port))
        self.stride = max(1, round(source_rate_hz / rate_hz))
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setblocking(False)
        self._count = 0
        self.sent = 0
        self.errors = 0

    def send(self, pose: PoseFrame) -> bool:
        """Send ``pose`` as one bundle (subject to decimation).  True if a datagram went out."""
        take = self._count % self.stride == 0
        self._count += 1
        if not take:
            return False
        try:
            self._sock.sendto(self.encoder.encode(pose).dgram, self.addr)
        except OSError:
            self.errors += 1
            return False
        self.sent += 1
        return True

    def close(self) -> None:
        """Close the socket (idempotent)."""
        self._sock.close()

    def __enter__(self) -> VmcSender:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def parse_bundle(data: bytes) -> list[tuple[str, tuple[object, ...]]]:
    """Decode a received VMC datagram into ``[(address, args), ...]`` (used by tests and tools)."""
    bundle = OscBundle(data)
    out: list[tuple[str, tuple[object, ...]]] = []
    for item in _walk(bundle):
        out.append((item.address, tuple(item.params)))
    return out


def _walk(bundle: OscBundle) -> Iterable[object]:
    for content in bundle:
        if isinstance(content, OscBundle):
            yield from _walk(content)
        else:
            yield content
