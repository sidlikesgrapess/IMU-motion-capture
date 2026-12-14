"""Rotation and frame math (SPEC section 3).  All rotation math in the project lives here.

Conventions
-----------
* Quaternions are Hamilton quaternions stored as ``(w, x, y, z)`` in arrays of shape ``(..., 4)``.
  A unit quaternion ``q`` is a local->world rotation: ``v_w = q (x) v_l (x) q*``.
* Composition: ``quat_multiply(a, b)`` applies ``b`` first, then ``a`` (as the matrix product
  ``R(a) @ R(b)``).
* Every function is vectorised over arbitrary leading dimensions and broadcasts like numpy.
* Angles are radians; lengths metres.  Functions never modify their inputs.
* Euler angles: a sequence string of three axis letters, e.g. ``"ZYX"``.  **Upper case =
  intrinsic** rotations (each rotation about an axis of the already-rotated frame), **lower case =
  extrinsic** rotations (all about the fixed frame), exactly like ``scipy.spatial.transform``.
  ``angles[..., k]`` is the angle about the k-th letter of the sequence, in application order.
  The default ``"ZYX"`` is aerospace yaw-pitch-roll: ``angles = (yaw, pitch, roll)``.
  ``quat_to_euler`` returns angles in ``(-pi, pi]`` for the outer angles and the middle angle in
  ``[-pi/2, pi/2]`` (Tait-Bryan) or ``[0, pi]`` (proper Euler).  At gimbal lock one outer angle is
  set to zero (the last for lower-case/extrinsic, the first for upper-case/intrinsic sequences).
* AR frames: ARKit/ARCore worlds are Y-up.  The Y-up -> Z-up conversion is the proper rotation
  ``C = Rx(+90 deg)``: ``(x, y, z) -> (x, -z, y)``.  Points use ``C p``; rotation matrices and
  quaternions use the change of basis ``C R C^T`` / ``q_c (x) q (x) q_c*`` (both the source and the
  target frame of the rotation are re-expressed, so the *local* device frame is relabelled the
  same way as the world frame); 4x4 transforms use ``C4 T C4^T``.  The conversion is a pure
  rotation, so handedness is preserved.  ``yup_to_zup_quat_world_only`` converts only the world
  side; it is what phone poses use (``protocol.phone_frame_to_phone_sample``: the phone's device
  axes are kept as documented by the apps, SPEC 9.1).
* 4x4 transforms are ordinary ``(..., 4, 4)`` matrices acting on column vectors.  The wire format
  stores them column-major as a flat 16 vector (``flat[col * 4 + row] = T[row, col]``); use
  ``mat4_from_column_major`` / ``mat4_to_column_major``.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]

#: Norms / sines below this are treated as zero.
EPS: float = 1e-12
#: Below this sin(theta) SLERP degrades to normalised LERP.
SLERP_NEAR_PARALLEL: float = 1e-6
#: Gimbal-lock threshold for the middle Euler angle (radians).
GIMBAL_EPS: float = 1e-7
#: Below this angle the small-angle series are used for rotation vectors.
SMALL_ANGLE: float = 1e-8

_AXIS_INDEX = {"x": 0, "y": 1, "z": 2}


def _f(x: ArrayLike) -> FloatArray:
    return np.asarray(x, dtype=np.float64)


# --------------------------------------------------------------------------- basic quaternion ops
def quat_identity(shape: tuple[int, ...] = ()) -> FloatArray:
    """Identity quaternion(s) with leading ``shape``; result has shape ``(*shape, 4)``."""
    q = np.zeros((*shape, 4))
    q[..., 0] = 1.0
    return q


def quat_multiply(a: ArrayLike, b: ArrayLike) -> FloatArray:
    """Hamilton product ``a (x) b`` (``b`` applied first), broadcasting over leading dims."""
    a = _f(a)
    b = _f(b)
    if a.ndim == 1 and b.ndim == 1:  # single quaternions: scalar fast path
        aw, ax, ay, az = a.tolist()
        bw, bx, by, bz = b.tolist()
        return np.array(
            [
                aw * bw - ax * bx - ay * by - az * bz,
                aw * bx + ax * bw + ay * bz - az * by,
                aw * by - ax * bz + ay * bw + az * bx,
                aw * bz + ax * by - ay * bx + az * bw,
            ]
        )
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


def quat_conjugate(q: ArrayLike) -> FloatArray:
    """Conjugate ``(w, -x, -y, -z)``."""
    q = _f(q)
    return np.concatenate([q[..., :1], -q[..., 1:]], axis=-1)


def quat_norm(q: ArrayLike) -> FloatArray:
    """Euclidean norm over the last axis."""
    return np.linalg.norm(_f(q), axis=-1)


def quat_normalize(q: ArrayLike) -> FloatArray:
    """Normalise to unit length; zero quaternions become the identity."""
    q = _f(q)
    if q.ndim == 1:  # single quaternion: scalar fast path (per-sample buffer evaluation)
        n1 = math.sqrt(float(q @ q))
        return q / n1 if n1 > EPS else quat_identity()
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    safe = n > EPS
    out = q / np.where(safe, n, 1.0)
    ident = np.zeros_like(q)
    ident[..., 0] = 1.0
    return np.where(safe, out, ident)


def quat_inverse(q: ArrayLike) -> FloatArray:
    """Multiplicative inverse ``q* / |q|^2`` (equals the conjugate for unit quaternions)."""
    q = _f(q)
    n2 = np.sum(q * q, axis=-1, keepdims=True)
    return quat_conjugate(q) / np.maximum(n2, EPS)


def quat_canonical(q: ArrayLike) -> FloatArray:
    """Flip sign so that ``w >= 0`` (q and -q are the same rotation)."""
    q = _f(q)
    return np.where(q[..., :1] < 0.0, -q, q)


def cross(a: ArrayLike, b: ArrayLike) -> FloatArray:
    """Cross product over the last axis (size 3), broadcasting like numpy.

    Same arithmetic as ``np.cross`` (bit-identical results) without its axis-handling overhead,
    which dominates for the small arrays of the per-tick solver.
    """
    a = _f(a)
    b = _f(b)
    if a.ndim == 1 and b.ndim == 1:  # single vectors: scalar (IEEE double) arithmetic
        a0, a1, a2 = a.tolist()
        b0, b1, b2 = b.tolist()
        return np.array([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0])
    a0, a1, a2 = a[..., 0], a[..., 1], a[..., 2]
    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    return np.stack([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0], axis=-1)


def quat_rotate(q: ArrayLike, v: ArrayLike) -> FloatArray:
    """Rotate vector(s) ``v`` (..., 3) by unit quaternion(s) ``q`` (local -> world)."""
    q = _f(q)
    v = _f(v)
    qv = q[..., 1:]
    w = q[..., :1]
    t = 2.0 * cross(qv, v)
    return v + w * t + cross(qv, t)


def quat_rotate_inverse(q: ArrayLike, v: ArrayLike) -> FloatArray:
    """Rotate ``v`` by the inverse of ``q`` (world -> local)."""
    return quat_rotate(quat_conjugate(q), v)


def quat_from_two_vectors(a: ArrayLike, b: ArrayLike) -> FloatArray:
    """Shortest-arc unit quaternion rotating direction ``a`` onto direction ``b``.

    Anti-parallel inputs yield a 180 degree rotation about an arbitrary perpendicular axis.
    """
    a = _f(a)
    b = _f(b)
    a, b = np.broadcast_arrays(a, b)
    an = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), EPS)
    bn = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), EPS)
    d = np.sum(an * bn, axis=-1)
    c = np.cross(an, bn)
    q = np.concatenate([(1.0 + d)[..., None], c], axis=-1)
    anti = d < -1.0 + 1e-9
    if np.any(anti):
        # perpendicular axis: cross with the coordinate axis least aligned with a
        least = np.argmin(np.abs(an), axis=-1)
        helper = np.zeros_like(an)
        np.put_along_axis(helper, least[..., None], 1.0, axis=-1)
        perp = np.cross(an, helper)
        perp /= np.maximum(np.linalg.norm(perp, axis=-1, keepdims=True), EPS)
        flip = np.concatenate([np.zeros_like(d)[..., None], perp], axis=-1)
        q = np.where(anti[..., None], flip, q)
    return quat_normalize(q)


# --------------------------------------------------------------------------- matrix conversions
def quat_to_matrix(q: ArrayLike) -> FloatArray:
    """Unit quaternion(s) -> rotation matrix (..., 3, 3)."""
    q = quat_normalize(q)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    r = np.stack(
        [
            1 - 2 * (yy + zz),
            2 * (xy - wz),
            2 * (xz + wy),
            2 * (xy + wz),
            1 - 2 * (xx + zz),
            2 * (yz - wx),
            2 * (xz - wy),
            2 * (yz + wx),
            1 - 2 * (xx + yy),
        ],
        axis=-1,
    )
    return r.reshape((*q.shape[:-1], 3, 3))


def quat_from_matrix(R: ArrayLike) -> FloatArray:
    """Rotation matrix (..., 3, 3) -> unit quaternion with ``w >= 0`` (Shepperd's method)."""
    R = _f(R)
    r00, r01, r02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    r10, r11, r12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    r20, r21, r22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]
    tr = r00 + r11 + r22
    # candidates are 4 * q_i^2; they always sum to 4, so the maximum is >= 1
    c = np.stack([1 + tr, 1 + 2 * r00 - tr, 1 + 2 * r11 - tr, 1 + 2 * r22 - tr], axis=-1)
    idx = np.argmax(c, axis=-1)
    s = 0.5 * np.sqrt(np.maximum(c, 1e-300))  # q_i for each branch
    d = 4.0 * np.maximum(s, 1e-150)
    qw = np.stack(
        [s[..., 0], (r21 - r12) / d[..., 1], (r02 - r20) / d[..., 2], (r10 - r01) / d[..., 3]],
        axis=-1,
    )
    qx = np.stack(
        [(r21 - r12) / d[..., 0], s[..., 1], (r01 + r10) / d[..., 2], (r02 + r20) / d[..., 3]],
        axis=-1,
    )
    qy = np.stack(
        [(r02 - r20) / d[..., 0], (r01 + r10) / d[..., 1], s[..., 2], (r12 + r21) / d[..., 3]],
        axis=-1,
    )
    qz = np.stack(
        [(r10 - r01) / d[..., 0], (r02 + r20) / d[..., 1], (r12 + r21) / d[..., 2], s[..., 3]],
        axis=-1,
    )
    sel = idx[..., None]
    w = np.take_along_axis(qw, sel, axis=-1)[..., 0]
    x = np.take_along_axis(qx, sel, axis=-1)[..., 0]
    y = np.take_along_axis(qy, sel, axis=-1)[..., 0]
    z = np.take_along_axis(qz, sel, axis=-1)[..., 0]
    return quat_canonical(quat_normalize(np.stack([w, x, y, z], axis=-1)))


# --------------------------------------------------------------------------- axis-angle / rotvec
def quat_from_axis_angle(axis: ArrayLike, angle: ArrayLike) -> FloatArray:
    """Quaternion for a rotation of ``angle`` about ``axis`` (axis need not be normalised;
    a zero axis gives the identity)."""
    axis = _f(axis)
    angle = _f(angle)
    n = np.linalg.norm(axis, axis=-1, keepdims=True)
    u = np.where(n > EPS, axis / np.maximum(n, EPS), 0.0)
    batch = np.broadcast_shapes(u.shape[:-1], angle.shape)
    u = np.broadcast_to(u, (*batch, 3))
    half = np.broadcast_to(0.5 * angle, batch)[..., None]
    half = np.where(np.broadcast_to(n > EPS, (*batch, 1)), half, 0.0)
    return np.concatenate([np.cos(half), np.sin(half) * u], axis=-1)


def quat_to_axis_angle(q: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Unit quaternion -> ``(axis, angle)`` with ``angle`` in ``[0, pi]``.

    For (near-)identity rotations the axis is ``(1, 0, 0)``.
    """
    q = quat_canonical(quat_normalize(q))
    v = q[..., 1:]
    s = np.linalg.norm(v, axis=-1)
    angle = 2.0 * np.arctan2(s, q[..., 0])
    ok = s > EPS
    axis = np.where(ok[..., None], v / np.where(ok, s, 1.0)[..., None], np.array([1.0, 0.0, 0.0]))
    return axis, angle


def quat_from_rotvec(rotvec: ArrayLike) -> FloatArray:
    """Rotation vector (axis * angle, rad) -> quaternion."""
    r = _f(rotvec)
    theta = np.linalg.norm(r, axis=-1, keepdims=True)
    half = 0.5 * theta
    small = theta < SMALL_ANGLE
    # sin(theta/2)/theta with its series for small angles
    k = np.where(small, 0.5 - theta * theta / 48.0, np.sin(half) / np.where(small, 1.0, theta))
    return np.concatenate([np.cos(half), k * r], axis=-1)


def quat_to_rotvec(q: ArrayLike) -> FloatArray:
    """Unit quaternion -> rotation vector with angle in ``[0, pi]``."""
    q = quat_canonical(quat_normalize(q))
    v = q[..., 1:]
    s = np.linalg.norm(v, axis=-1, keepdims=True)
    w = q[..., :1]
    small = s < SMALL_ANGLE
    angle = 2.0 * np.arctan2(s, w)
    k = np.where(small, 2.0 / np.maximum(w, EPS), angle / np.where(small, 1.0, s))
    return k * v


# --------------------------------------------------------------------------- Euler angles
def _parse_seq(seq: str) -> tuple[bool, tuple[int, int, int]]:
    if len(seq) != 3 or not (seq.islower() or seq.isupper()):
        raise ValueError(
            f"invalid Euler sequence {seq!r}: need 3 letters, all upper or all lower case"
        )
    axes = tuple(_AXIS_INDEX.get(c) for c in seq.lower())
    if None in axes:
        raise ValueError(f"invalid Euler sequence {seq!r}: letters must be x, y or z")
    i, j, k = axes  # type: ignore[misc]
    if i == j or j == k:
        raise ValueError(f"invalid Euler sequence {seq!r}: consecutive axes must differ")
    return seq.islower(), (i, j, k)


def quat_from_euler(angles: ArrayLike, seq: str = "ZYX") -> FloatArray:
    """Euler angles (..., 3) -> quaternion.  See the module docstring for the convention."""
    extrinsic, axes = _parse_seq(seq)
    a = _f(angles)
    unit = np.eye(3)
    qs = [quat_from_axis_angle(unit[ax], a[..., n]) for n, ax in enumerate(axes)]
    if extrinsic:
        q = quat_multiply(qs[2], quat_multiply(qs[1], qs[0]))
    else:
        q = quat_multiply(qs[0], quat_multiply(qs[1], qs[2]))
    return quat_normalize(q)


def _wrap_pi(a: FloatArray) -> FloatArray:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def wrap_angle(a: ArrayLike) -> FloatArray:
    """Wrap angle(s) to ``[-pi, pi)``."""
    return _wrap_pi(_f(a))


def quat_to_euler(q: ArrayLike, seq: str = "ZYX") -> FloatArray:
    """Quaternion -> Euler angles (..., 3) for sequence ``seq`` (Bernardes & Viollet 2022)."""
    extrinsic, axes = _parse_seq(seq)
    if not extrinsic:
        # the algorithm is formulated for extrinsic rotations; intrinsic abc == extrinsic cba
        axes = (axes[2], axes[1], axes[0])
    i, j, k = axes
    symmetric = i == k
    if symmetric:
        k = 3 - i - j
    sign = (i - j) * (j - k) * (k - i) // 2
    q = quat_normalize(q)
    w = q[..., 0]
    qi, qj, qk = q[..., 1 + i], q[..., 1 + j], q[..., 1 + k]
    if symmetric:
        a, b, c, d = w, qi, qj, qk * sign
    else:
        a, b, c, d = w - qj, qi + qk * sign, qj + w, qk * sign - qi
    theta2 = 2.0 * np.arctan2(np.hypot(c, d), np.hypot(a, b))
    half_sum = np.arctan2(b, a)
    half_diff = np.arctan2(d, c)
    lock_zero = np.abs(theta2) <= GIMBAL_EPS
    lock_pi = np.abs(theta2 - np.pi) <= GIMBAL_EPS
    lock = lock_zero | lock_pi
    theta1 = np.where(
        lock, np.where(lock_zero, 2.0 * half_sum, -2.0 * half_diff), half_sum - half_diff
    )
    theta3 = np.where(lock, 0.0, half_sum + half_diff)
    if not symmetric:
        theta3 = theta3 * sign
        theta2 = theta2 - np.pi / 2.0
    out = _wrap_pi(np.stack([theta1, theta2, theta3], axis=-1))
    if not extrinsic:
        out = out[..., ::-1]
    return np.ascontiguousarray(out)


# ------------------------------------------------------------------------ interpolation, distance
def quat_slerp(q0: ArrayLike, q1: ArrayLike, t: ArrayLike) -> FloatArray:
    """Spherical linear interpolation along the shortest path.

    ``t`` broadcasts against the leading dims of ``q0``/``q1`` (``t=0`` -> ``q0``, ``t=1`` -> ``q1``
    up to sign).  Near-parallel inputs fall back to normalised LERP.
    """
    q0 = _f(q0)
    q1 = _f(q1)
    if q0.ndim == 1 and q1.ndim == 1 and np.ndim(t) == 0:  # single pair: scalar fast path
        a, b, u = q0.tolist(), q1.tolist(), float(t)
        dd = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
        if dd < 0.0:
            b, dd = [-x for x in b], -dd
        th = math.acos(min(dd, 1.0))
        st = math.sin(th)
        if st < SLERP_NEAR_PARALLEL:
            k0, k1 = 1.0 - u, u
        else:
            k0, k1 = math.sin((1.0 - u) * th) / st, math.sin(u * th) / st
        return quat_normalize(np.array([k0 * x + k1 * y for x, y in zip(a, b, strict=True)]))
    t = _f(t)[..., None]
    d = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(d < 0.0, -q1, q1)
    d = np.abs(d)
    theta = np.arccos(np.clip(d, -1.0, 1.0))
    sin_t = np.sin(theta)
    near = sin_t < SLERP_NEAR_PARALLEL
    safe = np.where(near, 1.0, sin_t)
    s0 = np.where(near, 1.0 - t, np.sin((1.0 - t) * theta) / safe)
    s1 = np.where(near, t, np.sin(t * theta) / safe)
    return quat_normalize(s0 * q0 + s1 * q1)


def quat_nlerp(q0: ArrayLike, q1: ArrayLike, t: ArrayLike) -> FloatArray:
    """Normalised linear interpolation along the shortest path."""
    q0 = _f(q0)
    q1 = _f(q1)
    t = _f(t)[..., None]
    d = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(d < 0.0, -q1, q1)
    return quat_normalize((1.0 - t) * q0 + t * q1)


def quat_angle(a: ArrayLike, b: ArrayLike) -> FloatArray:
    """Angular distance in ``[0, pi]`` between the rotations ``a`` and ``b``."""
    d = quat_multiply(quat_conjugate(quat_normalize(a)), quat_normalize(b))
    return 2.0 * np.arctan2(np.linalg.norm(d[..., 1:], axis=-1), np.abs(d[..., 0]))


# --------------------------------------------------------------------------- yaw, swing-twist
def quat_from_yaw(yaw: ArrayLike) -> FloatArray:
    """Quaternion for a rotation of ``yaw`` radians about +Z."""
    yaw = _f(yaw)
    half = 0.5 * yaw
    z = np.zeros_like(half)
    return np.stack([np.cos(half), z, z, np.sin(half)], axis=-1)


def quat_yaw(q: ArrayLike) -> FloatArray:
    """Heading of ``q``: the ZYX-Euler yaw, i.e. the angle of the rotated x axis projected on the
    XY plane, in ``(-pi, pi]``.  Undefined (returns 0) when the x axis is vertical."""
    q = quat_normalize(q)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def quat_yaw_only(q: ArrayLike) -> FloatArray:
    """The pure-yaw (about +Z) quaternion with the heading of ``q`` (``q ~ yaw_only (x) tilt``)."""
    return quat_from_yaw(quat_yaw(q))


def quat_swing_twist(q: ArrayLike, axis: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Decompose ``q = swing (x) twist`` where ``twist`` is a rotation about ``axis``.

    ``axis`` is expressed in the frame in which ``twist`` acts (the right-hand factor, i.e. the
    frame of ``q``); it is normalised internally.  ``swing`` has no component about ``axis``.  When
    the twist is undefined (``q`` is a 180 degree swing) the twist is the identity.
    """
    q = quat_normalize(q)
    axis = _f(axis)
    axis = axis / np.maximum(np.linalg.norm(axis, axis=-1, keepdims=True), EPS)
    v = q[..., 1:]
    proj = np.sum(v * axis, axis=-1, keepdims=True) * axis
    tw = np.concatenate([q[..., :1], proj], axis=-1)
    n = np.linalg.norm(tw, axis=-1, keepdims=True)
    ok = n > EPS
    twist = np.where(ok, tw / np.where(ok, n, 1.0), quat_identity(tw.shape[:-1]))
    swing = quat_multiply(q, quat_conjugate(twist))
    return swing, twist


def quat_twist_angle(q: ArrayLike, axis: ArrayLike) -> FloatArray:
    """Signed twist angle of ``q`` about ``axis`` in ``(-pi, pi]`` (see ``quat_swing_twist``)."""
    _, twist = quat_swing_twist(q, axis)
    twist = quat_canonical(twist)  # q and -q are the same rotation: keep the angle in (-pi, pi]
    axis = _f(axis)
    axis = axis / np.maximum(np.linalg.norm(axis, axis=-1, keepdims=True), EPS)
    return 2.0 * np.arctan2(np.sum(twist[..., 1:] * axis, axis=-1), twist[..., 0])


# ------------------------------------------------------------------------ continuity, averaging
def quat_ensure_continuity(q: ArrayLike, axis: int = 0) -> FloatArray:
    """Flip signs along ``axis`` so consecutive quaternions have a non-negative dot product.

    ``axis`` indexes the time dimension of an array shaped ``(..., T, ..., 4)``; the last axis must
    be the quaternion axis.  The first element along ``axis`` is left unchanged.
    """
    q = _f(q)
    ax = axis % (q.ndim - 1)
    qm = np.moveaxis(q, ax, 0)
    if qm.shape[0] < 2:
        return q.copy()
    dots = np.sum(qm[1:] * qm[:-1], axis=-1)
    step = np.where(dots < 0.0, -1.0, 1.0)
    signs = np.concatenate([np.ones((1, *step.shape[1:])), np.cumprod(step, axis=0)], axis=0)
    return np.moveaxis(qm * signs[..., None], 0, ax)


def quat_average(q: ArrayLike, weights: ArrayLike | None = None) -> FloatArray:
    """Weighted average of quaternions (Markley et al. 2007).

    ``q`` has shape ``(..., N, 4)``; the result ``(..., 4)`` is the principal eigenvector of
    ``sum_i w_i q_i q_i^T``, sign-chosen to have a non-negative dot with the first quaternion.
    """
    q = quat_normalize(q)
    w = np.ones(q.shape[:-1]) if weights is None else np.broadcast_to(_f(weights), q.shape[:-1])
    m = np.einsum("...n,...ni,...nj->...ij", w, q, q)
    _, vecs = np.linalg.eigh(m)
    avg = vecs[..., :, -1]
    sgn = np.where(np.sum(avg * q[..., 0, :], axis=-1, keepdims=True) < 0.0, -1.0, 1.0)
    return avg * sgn


# ------------------------------------------------------------------------ Y-up -> Z-up (AR)
#: Rotation matrix C with ``p_zup = C @ p_yup``: (x, y, z) -> (x, -z, y)  (Rx(+90 deg)).
YUP_TO_ZUP_MATRIX: FloatArray = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
#: The same rotation as a quaternion (w, x, y, z).
YUP_TO_ZUP_QUAT: FloatArray = np.array([math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0])

_C4 = np.eye(4)
_C4[:3, :3] = YUP_TO_ZUP_MATRIX


def yup_to_zup_points(p: ArrayLike) -> FloatArray:
    """Convert points/vectors (..., 3) from a Y-up to a Z-up frame: ``(x, y, z) -> (x, -z, y)``."""
    p = _f(p)
    return np.stack([p[..., 0], -p[..., 2], p[..., 1]], axis=-1)


def zup_to_yup_points(p: ArrayLike) -> FloatArray:
    """Inverse of ``yup_to_zup_points``: ``(x, y, z) -> (x, z, -y)``."""
    p = _f(p)
    return np.stack([p[..., 0], p[..., 2], -p[..., 1]], axis=-1)


def yup_to_zup_rotmat(R: ArrayLike) -> FloatArray:
    """Change of basis ``C R C^T`` of rotation matrices (..., 3, 3)."""
    return YUP_TO_ZUP_MATRIX @ _f(R) @ YUP_TO_ZUP_MATRIX.T


def zup_to_yup_rotmat(R: ArrayLike) -> FloatArray:
    """Inverse of ``yup_to_zup_rotmat``."""
    return YUP_TO_ZUP_MATRIX.T @ _f(R) @ YUP_TO_ZUP_MATRIX


def yup_to_zup_quat(q: ArrayLike) -> FloatArray:
    """Change of basis of quaternions: ``q_c (x) q (x) q_c*`` (both frames converted)."""
    return quat_multiply(quat_multiply(YUP_TO_ZUP_QUAT, q), quat_conjugate(YUP_TO_ZUP_QUAT))


def zup_to_yup_quat(q: ArrayLike) -> FloatArray:
    """Inverse of ``yup_to_zup_quat``."""
    return quat_multiply(quat_multiply(quat_conjugate(YUP_TO_ZUP_QUAT), q), YUP_TO_ZUP_QUAT)


def yup_to_zup_quat_world_only(q: ArrayLike) -> FloatArray:
    """Convert only the world (target) side: ``q_c (x) q``.  The local frame is left unchanged."""
    return quat_multiply(YUP_TO_ZUP_QUAT, q)


def yup_to_zup_transform(T: ArrayLike) -> FloatArray:
    """Convert 4x4 transforms (..., 4, 4) from Y-up to Z-up: ``C4 T C4^T``."""
    return _C4 @ _f(T) @ _C4.T


def zup_to_yup_transform(T: ArrayLike) -> FloatArray:
    """Inverse of ``yup_to_zup_transform``."""
    return _C4.T @ _f(T) @ _C4


# --------------------------------------------------------------------------- 4x4 transforms
def mat4_from_column_major(flat: ArrayLike) -> FloatArray:
    """Flat column-major 16-vector(s) (..., 16) -> matrix (..., 4, 4)."""
    flat = _f(flat)
    if flat.shape[-1] != 16:
        raise ValueError(f"expected last dimension 16, got {flat.shape}")
    return np.swapaxes(flat.reshape((*flat.shape[:-1], 4, 4)), -1, -2).copy()


def mat4_to_column_major(T: ArrayLike) -> FloatArray:
    """Matrix (..., 4, 4) -> flat column-major (..., 16)."""
    T = _f(T)
    return np.swapaxes(T, -1, -2).reshape((*T.shape[:-2], 16)).copy()


def transform_compose(pos: ArrayLike, quat: ArrayLike) -> FloatArray:
    """Build 4x4 transform(s) from position (..., 3) and quaternion (..., 4)."""
    pos = _f(pos)
    R = quat_to_matrix(quat)
    batch = np.broadcast_shapes(pos.shape[:-1], R.shape[:-2])
    T = np.zeros((*batch, 4, 4))
    T[..., :3, :3] = R
    T[..., :3, 3] = pos
    T[..., 3, 3] = 1.0
    return T


def transform_decompose(T: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """4x4 transform(s) -> ``(position (...,3), quaternion (...,4))``."""
    T = _f(T)
    return T[..., :3, 3].copy(), quat_from_matrix(T[..., :3, :3])


def transform_inverse(T: ArrayLike) -> FloatArray:
    """Inverse of rigid 4x4 transform(s) (rotation + translation)."""
    T = _f(T)
    Rt = np.swapaxes(T[..., :3, :3], -1, -2)
    out = np.zeros_like(T)
    out[..., :3, :3] = Rt
    out[..., :3, 3] = -np.einsum("...ij,...j->...i", Rt, T[..., :3, 3])
    out[..., 3, 3] = 1.0
    return out
