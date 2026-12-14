"""Rest-matrix retargeting of MPOS segment quaternions onto an arbitrary armature (no ``bpy``).

Everything here is plain numpy so it can be unit-tested outside Blender
(``tests/test_addon_retarget``).
The Blender glue (``armature.py`` / ``live.py``) only reads rest matrices into a :class:`TargetRig`,
calls :meth:`RetargetPlan.solve` and writes the returned basis quaternions / root location into the
pose bones.

Conventions
-----------
* Quaternions are ``(w, x, y, z)``, local -> world; world W is right-handed, Z-up, metres, the
  subject faces -Y at calibration and every segment frame equals W in the N-pose (SPEC 3).
  Blender's world frame is the same, so no axis conversion is needed.
* ``seg_quat`` (15 segments) -> source bone world orientations ``Q_s`` through the skeleton JSON
  (``segment`` / ``rigid`` bones take one segment, ``slerp`` bones blend two).  ``Q_s`` is the
  rotation *relative to the N-pose*, so it is the identity in the N-pose.

Retargeting
-----------
For a target bone ``b`` mapped to source bone ``s``:

``W_b = Q_s . T'_b``    (desired world rotation of the bone)

where ``T'_b`` is the target's world rest rotation with the minimal swing applied that takes the
bone's rest direction (+Y) onto the source's N-pose bone direction ``d_s``.  Hence a character that
rests in an A- or T-pose hangs its arms down when the subject is in the N-pose, and a bone that
already points along ``d_s`` (our own armature) keeps its rest orientation exactly.  The roll about
the bone axis is the target's own roll.  Unmapped bones follow their parent rigidly
(basis = identity).

Blender evaluates ``P_b = P_p . Rest_p^-1 . Rest_b . B_b`` (armature space), so the basis rotation
to write into ``pose_bone.rotation_quaternion`` is ``B_b = Rest_b^-1 Rest_p P_p^-1 P_b``.  Object
transforms cancel in the adjacent pairs, so it is computed from world rest matrices and world
``W_b`` directly.

Root location: the target bone mapped from the source root (``pelvis``) is translated so that its
head moves by ``s . (root_pos - (0, 0, root_height_src))`` away from its rest head, with ``s`` the
ratio of the target's hip height to the source root height (``auto``), 1 (``none``) or custom.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

FORMAT_NAME = "mocap-skeleton"
SUPPORTED_VERSION = 1
ROOT_SOURCE_BONE = "pelvis"
EPS = 1e-9
#: smallest usable bone length (m); shorter bones are treated as degenerate
MIN_BONE_LENGTH = 1e-6

ROOT_SCALE_MODES = ("AUTO", "NONE", "CUSTOM")


class RetargetError(ValueError):
    """Invalid skeleton description, rig or mapping."""


# ------------------------------------------------------------------------------ quaternion maths
def q_normalize(q: np.ndarray) -> np.ndarray:
    """Unit quaternions along the last axis (zero quaternions become the identity)."""
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    out = np.where(n > EPS, q / np.maximum(n, EPS), np.array([1.0, 0.0, 0.0, 0.0]))
    return np.asarray(out)


def q_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product ``a * b`` (apply ``b`` first, then ``a``)."""
    aw, ax, ay, az = np.moveaxis(np.asarray(a, dtype=np.float64), -1, 0)
    bw, bx, by, bz = np.moveaxis(np.asarray(b, dtype=np.float64), -1, 0)
    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


def q_to_mat(q: np.ndarray) -> np.ndarray:
    """Rotation matrices ``(..., 3, 3)`` of unit quaternions ``(..., 4)``."""
    w, x, y, z = np.moveaxis(q_normalize(q), -1, 0)
    m = np.empty((*w.shape, 3, 3))
    m[..., 0, 0] = 1 - 2 * (y * y + z * z)
    m[..., 0, 1] = 2 * (x * y - z * w)
    m[..., 0, 2] = 2 * (x * z + y * w)
    m[..., 1, 0] = 2 * (x * y + z * w)
    m[..., 1, 1] = 1 - 2 * (x * x + z * z)
    m[..., 1, 2] = 2 * (y * z - x * w)
    m[..., 2, 0] = 2 * (x * z - y * w)
    m[..., 2, 1] = 2 * (y * z + x * w)
    m[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return m


def mat_to_q(m: np.ndarray) -> np.ndarray:
    """Unit quaternion (w >= 0) of one rotation matrix (Shepperd's method)."""
    m = np.asarray(m, dtype=np.float64)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        q = np.array(
            [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
        )
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = np.array(
            [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
        )
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = np.array(
            [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
        )
    else:
        s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = np.array(
            [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
        )
    q = q / np.linalg.norm(q)
    return -q if q[0] < 0.0 else q


def q_slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Shortest-path slerp between unit quaternions (batched along leading axes)."""
    a = q_normalize(a)
    b = q_normalize(b)
    d = np.sum(a * b, axis=-1, keepdims=True)
    b = np.where(d < 0.0, -b, b)
    d = np.abs(d)
    theta = np.arccos(np.clip(d, -1.0, 1.0))
    sin_t = np.sin(theta)
    small = sin_t < 1e-6
    wa = np.where(small, 1.0 - t, np.sin((1.0 - t) * theta) / np.where(small, 1.0, sin_t))
    wb = np.where(small, t, np.sin(t * theta) / np.where(small, 1.0, sin_t))
    return q_normalize(wa * a + wb * b)


def q_align_sign(q: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """``q`` or ``-q``, whichever is closer to ``reference`` (keeps F-curves continuous)."""
    return -q if float(np.dot(q, reference)) < 0.0 else q


def swing_matrix(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Minimal rotation matrix taking direction ``u`` onto direction ``v``."""
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    u = u / np.linalg.norm(u)
    v = v / np.linalg.norm(v)
    c = float(np.dot(u, v))
    axis = np.cross(u, v)
    s = float(np.linalg.norm(axis))
    if s < EPS:
        if c > 0.0:
            return np.eye(3)
        # opposite directions: half turn about any axis perpendicular to u
        helper = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(u, helper)
        axis /= np.linalg.norm(axis)
        return np.asarray(2.0 * np.outer(axis, axis) - np.eye(3))
    axis /= s
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.asarray(np.eye(3) + s * k + (1.0 - c) * (k @ k))


# --------------------------------------------------------------------------------- source skeleton
@dataclass(frozen=True)
class SourceSkeleton:
    """The mocap skeleton description (``tools/export_skeleton.py``), N-pose = rest."""

    height_m: float
    root_height_m: float
    segments: tuple[str, ...]
    names: tuple[str, ...]
    parents: tuple[int, ...]
    offsets: np.ndarray  # (n, 3) head - parent head in the N-pose (root: 0)
    tail_offsets: np.ndarray  # (n, 3) tail - head
    kinds: tuple[str, ...]
    seg_a: tuple[int, ...]
    seg_b: tuple[int, ...]
    slerp_t: tuple[float, ...]
    unity_names: tuple[str, ...]
    bvh_names: tuple[str, ...]
    end_sites: tuple[tuple[str, int, tuple[float, float, float]], ...] = field(default=())

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> SourceSkeleton:
        if d.get("format") != FORMAT_NAME or int(d.get("version", 0)) != SUPPORTED_VERSION:
            raise RetargetError(f"not a '{FORMAT_NAME}' v{SUPPORTED_VERSION} description")
        bones = d["bones"]
        names = tuple(str(b["name"]) for b in bones)
        parents = tuple(int(b["parent"]) for b in bones)
        for i, p in enumerate(parents):
            if not -1 <= p < i:
                raise RetargetError(f"bone {names[i]}: parent {p} must precede it")
        if len(set(names)) != len(names):
            raise RetargetError("duplicate bone names")
        segments = tuple(str(s) for s in d["segments"])
        seg_a: list[int] = []
        seg_b: list[int] = []
        ts: list[float] = []
        for b in bones:
            src = b["source"]
            if src["kind"] not in ("segment", "rigid", "slerp"):
                raise RetargetError(f"unknown source kind {src['kind']!r}")
            a = int(src["a"])
            bb = int(src.get("b", a))
            if not (0 <= a < len(segments) and 0 <= bb < len(segments)):
                raise RetargetError("bone source segment index out of range")
            seg_a.append(a)
            seg_b.append(bb)
            ts.append(float(src.get("t", 0.0)))
        return cls(
            height_m=float(d["height_m"]),
            root_height_m=float(d["root_height_m"]),
            segments=segments,
            names=names,
            parents=parents,
            offsets=np.array([b["offset"] for b in bones], dtype=np.float64),
            tail_offsets=np.array([b["tail_offset"] for b in bones], dtype=np.float64),
            kinds=tuple(str(b["source"]["kind"]) for b in bones),
            seg_a=tuple(seg_a),
            seg_b=tuple(seg_b),
            slerp_t=tuple(ts),
            unity_names=tuple(str(b.get("unity", b["name"])) for b in bones),
            bvh_names=tuple(str(b.get("bvh", b["name"])) for b in bones),
            end_sites=tuple(
                (str(e["name"]), int(e["parent"]), tuple(float(x) for x in e["offset"]))  # type: ignore[misc]
                for e in d.get("end_sites", [])
            ),
        )

    @property
    def n_bones(self) -> int:
        return len(self.names)

    def index(self, name: str) -> int:
        try:
            return self.names.index(name)
        except ValueError:
            raise RetargetError(f"unknown source bone {name!r}") from None

    def rest_heads(self, root_pos: Sequence[float] | None = None) -> np.ndarray:
        """N-pose joint positions ``(n, 3)`` (pelvis at ``(0, 0, root_height)`` by default)."""
        heads = np.zeros((self.n_bones, 3))
        heads[0] = (0.0, 0.0, self.root_height_m) if root_pos is None else root_pos
        for i in range(1, self.n_bones):
            heads[i] = heads[self.parents[i]] + self.offsets[i]
        return heads

    def rest_directions(self) -> np.ndarray:
        """Unit N-pose bone directions ``(n, 3)`` (head -> tail)."""
        length = np.linalg.norm(self.tail_offsets, axis=1, keepdims=True)
        if np.any(length < MIN_BONE_LENGTH):
            raise RetargetError("zero-length source bone")
        return np.asarray(self.tail_offsets / length)

    def bone_quats(self, seg_quat: np.ndarray) -> np.ndarray:
        """World orientation ``(n, 4)`` of each source bone from ``seg_quat (15, 4)``."""
        q = q_normalize(np.asarray(seg_quat, dtype=np.float64).reshape(len(self.segments), 4))
        out = np.empty((self.n_bones, 4))
        for i in range(self.n_bones):
            if self.kinds[i] == "slerp":
                out[i] = q_slerp(q[self.seg_a[i]], q[self.seg_b[i]], self.slerp_t[i])
            else:
                out[i] = q[self.seg_a[i]]
        return out

    def joint_positions(
        self, root_pos: Sequence[float], seg_quat: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Forward kinematics: (bone heads ``(n, 3)``, bone tails ``(n, 3)``) in W."""
        qb = self.bone_quats(seg_quat)
        rot = q_to_mat(qb)
        heads = np.zeros((self.n_bones, 3))
        heads[0] = root_pos
        for i in range(1, self.n_bones):
            p = self.parents[i]
            heads[i] = heads[p] + rot[p] @ self.offsets[i]
        tails = heads + np.einsum("bij,bj->bi", rot, self.tail_offsets)
        return heads, tails


# ----------------------------------------------------------------------------------- target rig
@dataclass(frozen=True)
class TargetRig:
    """Rest data of the target armature, as Blender reports it.

    ``rest`` are ``Bone.matrix_local`` (armature space, +Y = bone direction, translation = head),
    ``lengths`` the ``Bone.length``; ``object_matrix`` is the armature object's world matrix.
    """

    names: tuple[str, ...]
    parents: tuple[int, ...]  # -1 = no parent; any order
    rest: np.ndarray  # (n, 4, 4)
    lengths: np.ndarray  # (n,)
    object_matrix: np.ndarray = field(default_factory=lambda: np.eye(4))

    def __post_init__(self) -> None:
        n = len(self.names)
        if not (len(self.parents) == n and self.rest.shape == (n, 4, 4) and len(self.lengths) == n):
            raise RetargetError("inconsistent TargetRig shapes")

    @property
    def object_scale(self) -> float:
        return float(np.linalg.norm(self.object_matrix[:3, 0]))

    @property
    def object_rotation(self) -> np.ndarray:
        return np.asarray(self.object_matrix[:3, :3] / max(self.object_scale, EPS))

    def order(self) -> list[int]:
        """Bone indices with every parent before its children."""
        done: set[int] = set()
        order: list[int] = []
        remaining = list(range(len(self.names)))
        while remaining:
            progressed = False
            for i in list(remaining):
                p = self.parents[i]
                if p < 0 or p in done:
                    order.append(i)
                    done.add(i)
                    remaining.remove(i)
                    progressed = True
            if not progressed:
                raise RetargetError("cyclic bone hierarchy")
        return order


@dataclass(frozen=True)
class RetargetResult:
    """Per-frame output of :meth:`RetargetPlan.solve`."""

    basis_quat: np.ndarray  # (n_target, 4) pose_bone.rotation_quaternion values
    root_bone: int  # target bone index that receives ``root_location`` (-1: none)
    root_location: np.ndarray  # (3,) pose_bone.location of that bone


@dataclass
class RetargetPlan:
    """Precomputed constants for a (source skeleton, target rig, mapping) triple."""

    source: SourceSkeleton
    rig: TargetRig
    src_of: list[int]  # per target bone: source bone index or -1
    root_bone: int
    root_scale: float
    order: list[int]
    rest_rot: np.ndarray  # (n, 3, 3) world rest rotation
    rest_head: np.ndarray  # (n, 3) world rest head
    t_prime: np.ndarray  # (n, 3, 3) swing-aligned rest rotation of mapped bones
    unmapped_source: list[str]
    unmapped_target: list[str]

    @classmethod
    def build(
        cls,
        source: SourceSkeleton,
        rig: TargetRig,
        mapping: Mapping[str, str],
        root_scale_mode: str = "AUTO",
        root_scale: float = 1.0,
    ) -> RetargetPlan:
        """``mapping`` is ``{target bone name: source bone name}``; unknown names raise."""
        if root_scale_mode not in ROOT_SCALE_MODES:
            raise RetargetError(f"root_scale_mode must be one of {ROOT_SCALE_MODES}")
        index = {n: i for i, n in enumerate(rig.names)}
        src_of = [-1] * len(rig.names)
        used: dict[int, str] = {}
        for tgt, src in mapping.items():
            if tgt not in index:
                raise RetargetError(f"target bone {tgt!r} not in the armature")
            s = source.index(src)
            if s in used:
                raise RetargetError(f"source bone {src!r} mapped twice ({used[s]!r}, {tgt!r})")
            used[s] = tgt
            src_of[index[tgt]] = s
        if not used:
            raise RetargetError("empty bone mapping")
        rot_o = rig.object_rotation
        rest_rot = np.einsum("ij,bjk->bik", rot_o, rig.rest[:, :3, :3])
        # normalise away any scale baked into the rest matrices
        norms = np.linalg.norm(rest_rot[:, :, 1], axis=1)
        rest_rot = rest_rot / np.maximum(norms, EPS)[:, None, None]
        rest_head = (rig.object_matrix[:3, :3] @ rig.rest[:, :3, 3].T).T + rig.object_matrix[:3, 3]
        d_src = source.rest_directions()
        t_prime = rest_rot.copy()
        for b, s in enumerate(src_of):
            if s >= 0:
                t_prime[b] = swing_matrix(rest_rot[b][:, 1], d_src[s]) @ rest_rot[b]
        root_src = source.index(ROOT_SOURCE_BONE)
        root_bone = used.get(root_src)
        root_idx = index[root_bone] if root_bone is not None else -1
        if root_scale_mode == "AUTO":
            hip = float(rest_head[root_idx, 2]) if root_idx >= 0 else 0.0
            scale = hip / source.root_height_m if hip > MIN_BONE_LENGTH else 1.0
        elif root_scale_mode == "NONE":
            scale = 1.0
        else:
            scale = float(root_scale)
        return cls(
            source=source,
            rig=rig,
            src_of=src_of,
            root_bone=root_idx,
            root_scale=scale,
            order=rig.order(),
            rest_rot=rest_rot,
            rest_head=rest_head,
            t_prime=t_prime,
            unmapped_source=[source.names[i] for i in range(source.n_bones) if i not in used],
            unmapped_target=[rig.names[b] for b in range(len(rig.names)) if src_of[b] < 0],
        )

    # ------------------------------------------------------------------------------- per frame
    def world_rotations(self, seg_quat: np.ndarray) -> np.ndarray:
        """Desired world rotation ``(n, 3, 3)`` of every target bone for one frame."""
        rq = q_to_mat(self.source.bone_quats(seg_quat))
        w = np.empty_like(self.rest_rot)
        for b in self.order:
            s = self.src_of[b]
            p = self.rig.parents[b]
            if s >= 0:
                w[b] = rq[s] @ self.t_prime[b]
            elif p >= 0:
                w[b] = w[p] @ self.rest_rot[p].T @ self.rest_rot[b]
            else:
                w[b] = self.rest_rot[b]
        return w

    def solve(self, seg_quat: np.ndarray, root_pos: Sequence[float]) -> RetargetResult:
        """Basis quaternions and root location for one MPOS frame."""
        w = self.world_rotations(seg_quat)
        n = len(self.rig.names)
        basis = np.zeros((n, 4))
        basis[:, 0] = 1.0
        for b in range(n):
            if self.src_of[b] < 0:
                continue
            p = self.rig.parents[b]
            if p >= 0:
                rot_b = self.rest_rot[b].T @ self.rest_rot[p] @ w[p].T @ w[b]
            else:
                rot_b = self.rest_rot[b].T @ w[b]
            basis[b] = mat_to_q(rot_b)
        loc = np.zeros(3)
        if self.root_bone >= 0:
            loc = self._root_location(w, np.asarray(root_pos, dtype=np.float64))
        return RetargetResult(basis, self.root_bone, loc)

    def _root_location(self, w: np.ndarray, root_pos: np.ndarray) -> np.ndarray:
        b0 = self.root_bone
        chain: list[int] = []
        b = b0
        while b >= 0:
            chain.append(b)
            b = self.rig.parents[b]
        chain.reverse()
        head = self.rest_head[chain[0]].copy()
        for prev, cur in itertools.pairwise(chain):
            head = head + w[prev] @ self.rest_rot[prev].T @ (
                self.rest_head[cur] - self.rest_head[prev]
            )
        offset = np.array([0.0, 0.0, self.source.root_height_m])
        desired = self.rest_head[b0] + self.root_scale * (root_pos - offset)
        p = self.rig.parents[b0]
        frame = self.rest_rot[b0] if p < 0 else w[p] @ self.rest_rot[p].T @ self.rest_rot[b0]
        return np.asarray(frame.T @ (desired - head) / max(self.rig.object_scale, EPS))

    # ------------------------------------------------------------------------ Blender emulation
    def evaluate_pose(self, result: RetargetResult) -> np.ndarray:
        """Armature-space pose matrices ``(n, 4, 4)`` exactly as Blender evaluates them.

        ``P_b = P_p . Rest_p^-1 . Rest_b . B_b`` with ``B_b`` built from the basis quaternion (and
        the location for the root bone).  Used by tests to check the solver without Blender.
        """
        n = len(self.rig.names)
        pose = np.zeros((n, 4, 4))
        for b in self.order:
            basis = np.eye(4)
            basis[:3, :3] = q_to_mat(result.basis_quat[b])
            if b == result.root_bone:
                basis[:3, 3] = result.root_location
            p = self.rig.parents[b]
            if p < 0:
                pose[b] = self.rig.rest[b] @ basis
            else:
                pose[b] = pose[p] @ np.linalg.inv(self.rig.rest[p]) @ self.rig.rest[b] @ basis
        return pose

    def bone_head_tail_world(self, result: RetargetResult) -> tuple[np.ndarray, np.ndarray]:
        """World heads / tails ``(n, 3)`` of the posed target bones."""
        pose = self.evaluate_pose(result)
        obj = self.rig.object_matrix
        heads = (obj[:3, :3] @ pose[:, :3, 3].T).T + obj[:3, 3]
        axes = np.einsum("ij,bj->bi", obj[:3, :3], pose[:, :3, 1])
        tails = heads + axes * (self.rig.lengths * self.rig.object_scale)[:, None]
        return heads, tails


# ----------------------------------------------------------------------------------- blendshapes
def _blend_key(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


def match_blendshapes(shape_key_names: Sequence[str], arkit_names: Sequence[str]) -> dict[int, str]:
    """``{ARKit index: shape key name}``: case / separator-insensitive, exact name wins.

    ``eyeBlinkLeft`` matches ``eyeBlinkLeft``, ``eyeblinkleft``, ``eye_blink_left`` ...
    """
    exact = {n: n for n in shape_key_names}
    loose: dict[str, str] = {}
    for n in shape_key_names:
        loose.setdefault(_blend_key(n), n)
    out: dict[int, str] = {}
    for i, a in enumerate(arkit_names):
        if a in exact:
            out[i] = exact[a]
        elif _blend_key(a) in loose:
            out[i] = loose[_blend_key(a)]
    return out


def frame_number(
    t_us: int, t0_us: int, start_frame: int, scene_fps: float, fps_base: float = 1.0
) -> int:
    """Timeline frame for a packet time: ``start + round((t - t0) * fps / fps_base)``."""
    seconds = (t_us - t0_us) * 1e-6
    return int(start_frame + round(seconds * scene_fps / fps_base))
