"""Wire protocols of SPEC section 5: exact pack/unpack, CRC-16, COBS, unit conversions.

All multi-byte fields are little-endian and packed.  Decoders return plain dataclasses in **wire
units and raw receiver time** (``t_us`` is the receiver/node ``uint32``; mapping to host time is
done elsewhere).  ``sample_frame_to_imu_sample`` / ``phone_frame_to_phone_sample`` convert to the
shared ``ImuSample`` / ``PhoneSample`` once a host timestamp is known.

Every ``unpack_*`` raises :class:`ProtocolError` on a wrong length, type/magic/version or CRC.
Byte offsets of every format are tabulated in ``docs/protocol.md``; the tables live in
:func:`protocol_tables` (rendered by :func:`protocol_doc_markdown`) and are cross-checked against
the struct layouts in the tests.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
from cobs import cobs as _cobs
from numpy.typing import ArrayLike, NDArray

from . import math3d
from .types import ImuSample, PhoneSample, PoseFrame

# =========================================================================== constants
N_NODES: int = 15
TDMA_SLOTS: int = 16
FRAME_US: int = 20_000  #: TDMA frame length
SLOT_US: int = 1_250  #: TDMA slot length
GUARD_US: int = 100  #: TX guard inside the slot
SAMPLE_PERIOD_US: int = 10_000  #: node sample grid (100 Hz)
BEACON_PERIOD_MS: int = 100
TIME_FRAME_PERIOD_MS: int = 50
STATUS_PERIOD_MS: int = 1_000
NODE_MAX_SAMPLES: int = 4  #: samples per NODE_FRAME (2 new + 2 redundant)

# ---- frame type bytes
TYPE_NODE_FRAME: int = 0x01
TYPE_BEACON: int = 0x02
TYPE_SAMPLE: int = 0x10
TYPE_STATUS: int = 0x11
TYPE_TIME: int = 0x12

# ---- NODE_FRAME status bits
NODE_STATUS_TIME_SYNCED: int = 1 << 0
NODE_STATUS_GYRO_BIAS_VALID: int = 1 << 1
NODE_STATUS_ACCEL_CAL: int = 1 << 2
NODE_STATUS_GYRO_SCALE_CAL: int = 1 << 3

# ---- per-sample flag bits
SAMPLE_FLAG_AT_REST: int = 1 << 0
SAMPLE_FLAG_ACCEL_SATURATED: int = 1 << 1
SAMPLE_FLAG_GYRO_SATURATED: int = 1 << 2

# ---- phone protocol
HCAP_MAGIC: bytes = b"HCAP"
HCAP_VERSION: int = 2
HPNG_MAGIC: bytes = b"HPNG"
HPOG_MAGIC: bytes = b"HPOG"
MPOS_MAGIC: bytes = b"MPOS"
MPOS_VERSION: int = 1
HCAP_PORT: int = 39540  #: host listens
PING_PORT: int = 39541  #: phone listens
MPOS_DEFAULT_HOST: str = "127.0.0.1"
MPOS_DEFAULT_PORT: int = 39560
MPOS_RATE_HZ: int = 100

DEVICE_IOS: int = 0  #: iOS / ARKit
DEVICE_ANDROID: int = 1  #: Android / ARCore
TRACKING_NOT_AVAILABLE: int = 0
TRACKING_LIMITED: int = 1
TRACKING_NORMAL: int = 2
HCAP_FLAG_FACE_TRACKED: int = 1 << 0
HCAP_FLAG_BLENDSHAPES_VALID: int = 1 << 1
MPOS_FLAG_BLENDSHAPES_VALID: int = 1 << 0

# ---- log sources (SPEC 5.7)
SRC_RX_FRAME: int = 0
SRC_HCAP: int = 1
SRC_HPOG: int = 2
SRC_EVENT: int = 3
SRC_PHONE_TAG: int = 4
SRC_FACE: int = 5  #: Live Link Face UDP datagram (docs/notes/livelinkface.md)

# ---- unit conversions
Q14_ONE: int = 16384  #: Q14 scale: ``round(q * 16384)``
STANDARD_GRAVITY: float = 9.80665  #: m/s^2
MG_TO_MS2: float = STANDARD_GRAVITY / 1000.0
GYR_LSB_RAD_S: float = math.radians(0.1)  #: 0.1 dps per LSB
BATT_V_PER_LSB: float = 0.020  #: 20 mV per LSB
INT16_MIN: int = -32768
INT16_MAX: int = 32767

# ---- CRC
CRC16_POLY: int = 0x1021
CRC16_INIT: int = 0xFFFF
CRC16_CHECK: int = 0x29B1  #: CRC of b"123456789"
CRC_SIZE: int = 2

# ---- struct layouts (little endian, packed) --------------------------------------------------
_NODE_HEADER = struct.Struct("<BBHBBbB")  # type,node_id,seq,n,batt,temp_c,status
_NODE_SAMPLE = struct.Struct("<I4h3h3hBB")  # t_us,q[4],acc[3],gyr[3],flags,rsv
_BEACON_BODY = struct.Struct("<BBHIHH")  # type,rsv,beacon_seq,t_us,frame_us,slot_us
_RX_SAMPLE_BODY = struct.Struct("<BBHI4h3h3hBBbb")
_RX_STATUS_HEADER = struct.Struct("<BBHI")
_RX_STATUS_ENTRY = struct.Struct("<BbHHH")
_RX_TIME_BODY = struct.Struct("<BBHI")
_HCAP_HEADER = struct.Struct("<4s5B3xId")  # magic,ver,dev,trk,reason,flags,pad[3],seq,t_phone_s
_HPNG = struct.Struct("<4sId")
_HPOG = struct.Struct("<4sIdd")
_MPOS_HEADER = struct.Struct("<4sBBBBIQ")  # magic,ver,n_seg,flags,rsv,seq,t_us
_CRC = struct.Struct("<H")

N_BLENDSHAPES: int = 52
N_TRANSFORM: int = 16
N_SEG_WIRE: int = 15

NODE_HEADER_SIZE: int = _NODE_HEADER.size  # 8
NODE_SAMPLE_SIZE: int = _NODE_SAMPLE.size  # 26
NODE_FRAME_MAX_SIZE: int = NODE_HEADER_SIZE + NODE_MAX_SAMPLES * NODE_SAMPLE_SIZE + CRC_SIZE  # 114
BEACON_SIZE: int = _BEACON_BODY.size + CRC_SIZE  # 14
RX_SAMPLE_SIZE: int = _RX_SAMPLE_BODY.size + CRC_SIZE  # 34
RX_STATUS_HEADER_SIZE: int = _RX_STATUS_HEADER.size  # 8
RX_STATUS_ENTRY_SIZE: int = _RX_STATUS_ENTRY.size  # 8
RX_TIME_SIZE: int = _RX_TIME_BODY.size + CRC_SIZE  # 10
HCAP_HEADER_SIZE: int = _HCAP_HEADER.size  # 24
HCAP_SIZE: int = HCAP_HEADER_SIZE + 4 * N_TRANSFORM + 4 * N_BLENDSHAPES  # 296
HPNG_SIZE: int = _HPNG.size  # 16
HPOG_SIZE: int = _HPOG.size  # 24
MPOS_HEADER_SIZE: int = _MPOS_HEADER.size  # 20
MPOS_SIZE: int = MPOS_HEADER_SIZE + 4 * (3 + N_SEG_WIRE * 4 + 2 + N_BLENDSHAPES)  # 488

#: Largest decoded receiver->host frame we accept (STATUS with all 16 slots is 138 B).
RX_MAX_FRAME_LEN: int = 512
#: Largest COBS-encoded chunk accepted without a delimiter before the splitter resyncs.
RX_MAX_ENCODED_LEN: int = RX_MAX_FRAME_LEN + 8
COBS_DELIMITER: int = 0x00

#: ARKit ``ARFaceAnchor.BlendShapeLocation`` names, in the fixed wire order (alphabetical by API).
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
assert len(ARKIT_BLENDSHAPES) == N_BLENDSHAPES


class ProtocolError(ValueError):
    """Malformed packet: wrong size, type, magic, version or CRC."""


# =========================================================================== CRC-16/CCITT-FALSE
def _make_crc_table() -> tuple[int, ...]:
    table = []
    for byte in range(256):
        crc = byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ CRC16_POLY) if crc & 0x8000 else (crc << 1)
        table.append(crc & 0xFFFF)
    return tuple(table)


_CRC_TABLE = _make_crc_table()


def crc16_ccitt(data: bytes | bytearray | memoryview, crc: int = CRC16_INIT) -> int:
    """CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF, no reflection, xorout 0)."""
    for b in bytes(data):
        crc = ((crc << 8) & 0xFFFF) ^ _CRC_TABLE[((crc >> 8) ^ b) & 0xFF]
    return crc


def append_crc(body: bytes) -> bytes:
    """Append the little-endian CRC-16 of ``body``."""
    return body + _CRC.pack(crc16_ccitt(body))


def check_crc(frame: bytes | bytearray | memoryview) -> bool:
    """True when the last two bytes are the LE CRC-16 of all preceding bytes."""
    frame = bytes(frame)
    if len(frame) < CRC_SIZE:
        return False
    return _CRC.unpack_from(frame, len(frame) - CRC_SIZE)[0] == crc16_ccitt(frame[:-CRC_SIZE])


def _require(data: bytes, size: int | None, type_byte: int | None, name: str) -> None:
    if size is not None and len(data) != size:
        raise ProtocolError(f"{name}: expected {size} bytes, got {len(data)}")
    if type_byte is not None and (len(data) == 0 or data[0] != type_byte):
        got = data[0] if data else None
        raise ProtocolError(f"{name}: bad type byte {got!r}, expected 0x{type_byte:02X}")


def _require_crc(data: bytes, name: str) -> None:
    if not check_crc(data):
        raise ProtocolError(f"{name}: CRC mismatch")


def _clip16(v: ArrayLike) -> NDArray[np.int64]:
    return np.clip(np.rint(np.asarray(v, dtype=np.float64)), INT16_MIN, INT16_MAX).astype(np.int64)


# =========================================================================== unit conversions
def q14_to_float(raw: ArrayLike) -> NDArray[np.float64]:
    """Q14 integers (..., 4) -> float quaternion (not re-normalised)."""
    return np.asarray(raw, dtype=np.float64) / Q14_ONE


def float_to_q14(q: ArrayLike) -> tuple[int, int, int, int]:
    """Quaternion (4,) -> Q14 ``round(q * 16384)`` clipped to int16."""
    r = _clip16(np.asarray(q, dtype=np.float64) * Q14_ONE)
    return int(r[0]), int(r[1]), int(r[2]), int(r[3])


def acc_mg_to_ms2(raw: ArrayLike) -> NDArray[np.float64]:
    """Accelerometer mg -> m/s^2."""
    return np.asarray(raw, dtype=np.float64) * MG_TO_MS2


def ms2_to_acc_mg(acc: ArrayLike) -> tuple[int, int, int]:
    """m/s^2 -> int16 mg (rounded, saturating)."""
    r = _clip16(np.asarray(acc, dtype=np.float64) / MG_TO_MS2)
    return int(r[0]), int(r[1]), int(r[2])


def gyr_raw_to_rads(raw: ArrayLike) -> NDArray[np.float64]:
    """Gyro 0.1 dps/LSB -> rad/s."""
    return np.asarray(raw, dtype=np.float64) * GYR_LSB_RAD_S


def rads_to_gyr_raw(gyr: ArrayLike) -> tuple[int, int, int]:
    """rad/s -> int16 0.1 dps (rounded, saturating)."""
    r = _clip16(np.asarray(gyr, dtype=np.float64) / GYR_LSB_RAD_S)
    return int(r[0]), int(r[1]), int(r[2])


def batt_raw_to_v(raw: int) -> float:
    """Battery byte (20 mV/LSB) -> volts."""
    return float(raw) * BATT_V_PER_LSB


def v_to_batt_raw(volts: float) -> int:
    """Volts -> battery byte (rounded, saturating to 0..255)."""
    return int(min(255, max(0, round(volts / BATT_V_PER_LSB))))


# =========================================================================== node frames
@dataclass(frozen=True)
class NodeSample:
    """One 26-byte sample record of a NODE_FRAME (wire units)."""

    t_us: int  # receiver-synced time, uint32
    q: tuple[int, int, int, int]  # Q14 (w,x,y,z)
    acc: tuple[int, int, int]  # mg
    gyr: tuple[int, int, int]  # 0.1 dps
    flags: int = 0
    rsv: int = 0


@dataclass(frozen=True)
class NodeFrame:
    """NODE_FRAME (type 0x01)."""

    node_id: int
    seq: int  # seq of the newest sample
    batt: int  # 20 mV/LSB
    temp_c: int
    status: int
    samples: tuple[NodeSample, ...]  # oldest -> newest, seqs seq-n+1 .. seq

    @property
    def batt_v(self) -> float:
        return batt_raw_to_v(self.batt)


def pack_node_frame(frame: NodeFrame) -> bytes:
    """Serialise a NODE_FRAME including CRC."""
    n = len(frame.samples)
    if not 1 <= n <= NODE_MAX_SAMPLES:
        raise ProtocolError(f"NODE_FRAME: n must be 1..{NODE_MAX_SAMPLES}, got {n}")
    parts = [
        _NODE_HEADER.pack(
            TYPE_NODE_FRAME,
            frame.node_id,
            frame.seq & 0xFFFF,
            n,
            frame.batt,
            frame.temp_c,
            frame.status,
        )
    ]
    for s in frame.samples:
        parts.append(_NODE_SAMPLE.pack(s.t_us & 0xFFFFFFFF, *s.q, *s.acc, *s.gyr, s.flags, s.rsv))
    return append_crc(b"".join(parts))


def unpack_node_frame(data: bytes) -> NodeFrame:
    """Parse and CRC-check a NODE_FRAME."""
    data = bytes(data)
    if len(data) < NODE_HEADER_SIZE + NODE_SAMPLE_SIZE + CRC_SIZE:
        raise ProtocolError(f"NODE_FRAME: too short ({len(data)} B)")
    _require(data, None, TYPE_NODE_FRAME, "NODE_FRAME")
    _, node_id, seq, n, batt, temp_c, status = _NODE_HEADER.unpack_from(data, 0)
    if not 1 <= n <= NODE_MAX_SAMPLES:
        raise ProtocolError(f"NODE_FRAME: bad sample count {n}")
    _require(data, NODE_HEADER_SIZE + n * NODE_SAMPLE_SIZE + CRC_SIZE, None, "NODE_FRAME")
    _require_crc(data, "NODE_FRAME")
    samples = []
    for i in range(n):
        f = _NODE_SAMPLE.unpack_from(data, NODE_HEADER_SIZE + i * NODE_SAMPLE_SIZE)
        samples.append(NodeSample(f[0], f[1:5], f[5:8], f[8:11], f[11], f[12]))
    return NodeFrame(node_id, seq, batt, temp_c, status, tuple(samples))


# =========================================================================== beacon
@dataclass(frozen=True)
class Beacon:
    """BEACON (type 0x02)."""

    beacon_seq: int
    t_us: int  # receiver esp_timer low 32 bits at TX
    frame_us: int = FRAME_US
    slot_us: int = SLOT_US
    rsv: int = 0


def pack_beacon(beacon: Beacon) -> bytes:
    """Serialise a BEACON including CRC (14 B)."""
    return append_crc(
        _BEACON_BODY.pack(
            TYPE_BEACON,
            beacon.rsv,
            beacon.beacon_seq & 0xFFFF,
            beacon.t_us & 0xFFFFFFFF,
            beacon.frame_us,
            beacon.slot_us,
        )
    )


def unpack_beacon(data: bytes) -> Beacon:
    """Parse and CRC-check a BEACON."""
    data = bytes(data)
    _require(data, BEACON_SIZE, TYPE_BEACON, "BEACON")
    _require_crc(data, "BEACON")
    _, rsv, seq, t_us, frame_us, slot_us = _BEACON_BODY.unpack_from(data, 0)
    return Beacon(seq, t_us, frame_us, slot_us, rsv)


# =========================================================================== receiver -> host
@dataclass(frozen=True)
class SampleFrame:
    """0x10 SAMPLE (wire units, receiver time)."""

    node_id: int
    seq: int
    t_us: int  # receiver time, uint32
    q: tuple[int, int, int, int]  # Q14
    acc: tuple[int, int, int]  # mg
    gyr: tuple[int, int, int]  # 0.1 dps
    flags: int
    batt: int  # 20 mV/LSB
    temp_c: int
    rssi: int

    @property
    def batt_v(self) -> float:
        return batt_raw_to_v(self.batt)


def pack_sample_frame(f: SampleFrame) -> bytes:
    """Serialise a 0x10 SAMPLE including CRC (34 B)."""
    return append_crc(
        _RX_SAMPLE_BODY.pack(
            TYPE_SAMPLE,
            f.node_id,
            f.seq & 0xFFFF,
            f.t_us & 0xFFFFFFFF,
            *f.q,
            *f.acc,
            *f.gyr,
            f.flags,
            f.batt,
            f.temp_c,
            f.rssi,
        )
    )


def unpack_sample_frame(data: bytes) -> SampleFrame:
    """Parse and CRC-check a 0x10 SAMPLE."""
    data = bytes(data)
    _require(data, RX_SAMPLE_SIZE, TYPE_SAMPLE, "SAMPLE")
    _require_crc(data, "SAMPLE")
    v = _RX_SAMPLE_BODY.unpack_from(data, 0)
    return SampleFrame(v[1], v[2], v[3], v[4:8], v[8:11], v[11:14], v[14], v[15], v[16], v[17])


def sample_frame_from_physical(
    node_id: int,
    seq: int,
    t_us: int,
    q: ArrayLike,
    acc_ms2: ArrayLike,
    gyr_rads: ArrayLike,
    flags: int = 0,
    batt_v: float = 4.0,
    temp_c: int = 25,
    rssi: int = -50,
) -> SampleFrame:
    """Quantise physical quantities to wire units (used by the simulator and tests)."""
    return SampleFrame(
        node_id,
        seq & 0xFFFF,
        t_us & 0xFFFFFFFF,
        float_to_q14(math3d.quat_normalize(q)),
        ms2_to_acc_mg(acc_ms2),
        rads_to_gyr_raw(gyr_rads),
        flags,
        v_to_batt_raw(batt_v),
        temp_c,
        rssi,
    )


@dataclass(frozen=True)
class NodeStatus:
    """One per-node entry of a STATUS frame."""

    node_id: int
    rssi: int
    rx: int  # unique samples in the last 1 s
    lost: int  # seq gaps
    dup: int


@dataclass(frozen=True)
class StatusFrame:
    """0x11 STATUS (1 Hz)."""

    t_us: int
    nodes: tuple[NodeStatus, ...]
    rsv: int = 0


def pack_status_frame(f: StatusFrame) -> bytes:
    """Serialise a 0x11 STATUS including CRC."""
    parts = [_RX_STATUS_HEADER.pack(TYPE_STATUS, len(f.nodes), f.rsv, f.t_us & 0xFFFFFFFF)]
    for s in f.nodes:
        parts.append(_RX_STATUS_ENTRY.pack(s.node_id, s.rssi, s.rx, s.lost, s.dup))
    return append_crc(b"".join(parts))


def unpack_status_frame(data: bytes) -> StatusFrame:
    """Parse and CRC-check a 0x11 STATUS."""
    data = bytes(data)
    if len(data) < RX_STATUS_HEADER_SIZE + CRC_SIZE:
        raise ProtocolError(f"STATUS: too short ({len(data)} B)")
    _require(data, None, TYPE_STATUS, "STATUS")
    _, n, rsv, t_us = _RX_STATUS_HEADER.unpack_from(data, 0)
    _require(data, RX_STATUS_HEADER_SIZE + n * RX_STATUS_ENTRY_SIZE + CRC_SIZE, None, "STATUS")
    _require_crc(data, "STATUS")
    nodes = tuple(
        NodeStatus(
            *_RX_STATUS_ENTRY.unpack_from(data, RX_STATUS_HEADER_SIZE + i * RX_STATUS_ENTRY_SIZE)
        )
        for i in range(n)
    )
    return StatusFrame(t_us, nodes, rsv)


@dataclass(frozen=True)
class TimeFrame:
    """0x12 TIME (every 50 ms): receiver time when the frame was written to the UART."""

    seq: int
    t_us: int
    rsv: int = 0


def pack_time_frame(f: TimeFrame) -> bytes:
    """Serialise a 0x12 TIME including CRC (10 B)."""
    return append_crc(_RX_TIME_BODY.pack(TYPE_TIME, f.rsv, f.seq & 0xFFFF, f.t_us & 0xFFFFFFFF))


def unpack_time_frame(data: bytes) -> TimeFrame:
    """Parse and CRC-check a 0x12 TIME."""
    data = bytes(data)
    _require(data, RX_TIME_SIZE, TYPE_TIME, "TIME")
    _require_crc(data, "TIME")
    _, rsv, seq, t_us = _RX_TIME_BODY.unpack_from(data, 0)
    return TimeFrame(seq, t_us, rsv)


RxFrame = SampleFrame | StatusFrame | TimeFrame


def decode_rx_frame(data: bytes) -> RxFrame:
    """Dispatch a decoded receiver->host frame on its type byte."""
    if not data:
        raise ProtocolError("empty receiver frame")
    t = data[0]
    if t == TYPE_SAMPLE:
        return unpack_sample_frame(data)
    if t == TYPE_STATUS:
        return unpack_status_frame(data)
    if t == TYPE_TIME:
        return unpack_time_frame(data)
    raise ProtocolError(f"unknown receiver frame type 0x{t:02X}")


def encode_rx_frame(frame: RxFrame) -> bytes:
    """Serialise any receiver->host frame (without COBS)."""
    if isinstance(frame, SampleFrame):
        return pack_sample_frame(frame)
    if isinstance(frame, StatusFrame):
        return pack_status_frame(frame)
    return pack_time_frame(frame)


# =========================================================================== phone: HCAP, HPNG/HPOG
@dataclass(frozen=True, eq=False)
class PhoneFrame:
    """HCAP v2 datagram in wire units (native Y-up AR world, phone clock)."""

    device: int
    seq: int
    t_phone_s: float
    T_world_phone: NDArray[np.float32]  # (16,) column-major, native AR world
    tracking_state: int = TRACKING_NORMAL
    tracking_reason: int = 0
    flags: int = 0
    blendshapes: NDArray[np.float32] = field(
        default_factory=lambda: np.zeros(N_BLENDSHAPES, np.float32)
    )
    version: int = HCAP_VERSION

    @property
    def face_tracked(self) -> bool:
        return bool(self.flags & HCAP_FLAG_FACE_TRACKED)

    @property
    def blendshapes_valid(self) -> bool:
        return bool(self.flags & HCAP_FLAG_BLENDSHAPES_VALID)


def pack_hcap(f: PhoneFrame) -> bytes:
    """Serialise an HCAP v2 datagram (296 B, no CRC)."""
    T = np.asarray(f.T_world_phone, dtype="<f4")
    bs = np.asarray(f.blendshapes, dtype="<f4")
    if T.shape != (N_TRANSFORM,) or bs.shape != (N_BLENDSHAPES,):
        raise ProtocolError("HCAP: T_world_phone must be (16,) and blendshapes (52,)")
    head = _HCAP_HEADER.pack(
        HCAP_MAGIC,
        f.version,
        f.device,
        f.tracking_state,
        f.tracking_reason,
        f.flags,
        f.seq & 0xFFFFFFFF,
        f.t_phone_s,
    )
    return head + T.tobytes() + bs.tobytes()


def unpack_hcap(data: bytes) -> PhoneFrame:
    """Parse an HCAP v2 datagram (checks length, magic, version)."""
    data = bytes(data)
    if len(data) != HCAP_SIZE:
        raise ProtocolError(f"HCAP: expected {HCAP_SIZE} bytes, got {len(data)}")
    magic, version, device, trk, reason, flags, seq, t_phone = _HCAP_HEADER.unpack_from(data, 0)
    if magic != HCAP_MAGIC:
        raise ProtocolError("HCAP: bad magic")
    if version != HCAP_VERSION:
        raise ProtocolError(f"HCAP: unsupported version {version}")
    T = np.frombuffer(data, dtype="<f4", count=N_TRANSFORM, offset=HCAP_HEADER_SIZE).astype(
        np.float32
    )
    bs = np.frombuffer(
        data, dtype="<f4", count=N_BLENDSHAPES, offset=HCAP_HEADER_SIZE + 4 * N_TRANSFORM
    ).astype(np.float32)
    return PhoneFrame(device, seq, t_phone, T, trk, reason, flags, bs, version)


@dataclass(frozen=True)
class Hpng:
    """HPNG time-sync request (host -> phone)."""

    ping_seq: int
    t_host_s: float


@dataclass(frozen=True)
class Hpog:
    """HPOG time-sync reply (phone -> host)."""

    ping_seq: int
    t_host_s: float  # echo of the request
    t_phone_s: float  # phone clock, same clock as HCAP t_phone_s


def pack_hpng(p: Hpng) -> bytes:
    """Serialise an HPNG (16 B)."""
    return _HPNG.pack(HPNG_MAGIC, p.ping_seq & 0xFFFFFFFF, p.t_host_s)


def unpack_hpng(data: bytes) -> Hpng:
    """Parse an HPNG."""
    data = bytes(data)
    if len(data) != HPNG_SIZE:
        raise ProtocolError(f"HPNG: expected {HPNG_SIZE} bytes, got {len(data)}")
    magic, seq, t = _HPNG.unpack(data)
    if magic != HPNG_MAGIC:
        raise ProtocolError("HPNG: bad magic")
    return Hpng(seq, t)


def pack_hpog(p: Hpog) -> bytes:
    """Serialise an HPOG (24 B)."""
    return _HPOG.pack(HPOG_MAGIC, p.ping_seq & 0xFFFFFFFF, p.t_host_s, p.t_phone_s)


def unpack_hpog(data: bytes) -> Hpog:
    """Parse an HPOG."""
    data = bytes(data)
    if len(data) != HPOG_SIZE:
        raise ProtocolError(f"HPOG: expected {HPOG_SIZE} bytes, got {len(data)}")
    magic, seq, th, tp = _HPOG.unpack(data)
    if magic != HPOG_MAGIC:
        raise ProtocolError("HPOG: bad magic")
    return Hpog(seq, th, tp)


# =========================================================================== MPOS pose stream
@dataclass(frozen=True, eq=False)
class MposFrame:
    """MPOS v1 pose-stream datagram."""

    seq: int
    t_us: int
    root_pos: NDArray[np.float32]  # (3,)
    seg_quat: NDArray[np.float32]  # (15,4) w,x,y,z segment -> W
    contacts: NDArray[np.float32]  # (2,)
    blendshapes: NDArray[np.float32] | None = None  # (52,) or None when flag bit0 clear
    version: int = MPOS_VERSION
    n_seg: int = N_SEG_WIRE


def pack_mpos(f: MposFrame) -> bytes:
    """Serialise an MPOS v1 datagram (488 B).  Blendshapes are zeros when ``None``."""
    root = np.asarray(f.root_pos, dtype="<f4")
    quat = np.asarray(f.seg_quat, dtype="<f4")
    cont = np.asarray(f.contacts, dtype="<f4")
    if f.blendshapes is None:
        bs = np.zeros(N_BLENDSHAPES, dtype="<f4")
        flags = 0
    else:
        bs = np.asarray(f.blendshapes, dtype="<f4")
        flags = MPOS_FLAG_BLENDSHAPES_VALID
    if (
        root.shape != (3,)
        or quat.shape != (N_SEG_WIRE, 4)
        or cont.shape != (2,)
        or bs.shape != (N_BLENDSHAPES,)
    ):
        raise ProtocolError("MPOS: bad array shapes")
    head = _MPOS_HEADER.pack(
        MPOS_MAGIC, f.version, N_SEG_WIRE, flags, 0, f.seq & 0xFFFFFFFF, f.t_us & 0xFFFFFFFFFFFFFFFF
    )
    return head + root.tobytes() + quat.tobytes() + cont.tobytes() + bs.tobytes()


def unpack_mpos(data: bytes) -> MposFrame:
    """Parse an MPOS v1 datagram."""
    data = bytes(data)
    if len(data) != MPOS_SIZE:
        raise ProtocolError(f"MPOS: expected {MPOS_SIZE} bytes, got {len(data)}")
    magic, version, n_seg, flags, _rsv, seq, t_us = _MPOS_HEADER.unpack_from(data, 0)
    if magic != MPOS_MAGIC:
        raise ProtocolError("MPOS: bad magic")
    if version != MPOS_VERSION or n_seg != N_SEG_WIRE:
        raise ProtocolError(f"MPOS: unsupported version/n_seg {version}/{n_seg}")
    f = np.frombuffer(data, dtype="<f4", offset=MPOS_HEADER_SIZE).astype(np.float32)
    root = f[:3]
    quat = f[3 : 3 + 4 * N_SEG_WIRE].reshape(N_SEG_WIRE, 4)
    cont = f[3 + 4 * N_SEG_WIRE : 5 + 4 * N_SEG_WIRE]
    bs = f[5 + 4 * N_SEG_WIRE :]
    return MposFrame(
        seq,
        t_us,
        root,
        quat,
        cont,
        bs if flags & MPOS_FLAG_BLENDSHAPES_VALID else None,
        version,
        n_seg,
    )


def mpos_from_pose(seq: int, pose: PoseFrame) -> MposFrame:
    """Build an MPOS frame from a solver ``PoseFrame``."""
    return MposFrame(
        seq,
        pose.t_us,
        np.asarray(pose.root_pos, dtype=np.float32),
        np.asarray(pose.seg_quat, dtype=np.float32),
        np.asarray(pose.contacts, dtype=np.float32),
        None if pose.blendshapes is None else np.asarray(pose.blendshapes, dtype=np.float32),
    )


# =========================================================================== converters
def sample_frame_to_imu_sample(f: SampleFrame, t_host_us: int) -> ImuSample:
    """Wire SAMPLE -> ``ImuSample`` (SI units, unit quaternion) at host time ``t_host_us``."""
    return ImuSample(
        node_id=f.node_id,
        seq=f.seq,
        t_us=int(t_host_us),
        q=math3d.quat_normalize(q14_to_float(f.q)),
        acc=acc_mg_to_ms2(f.acc),
        gyr=gyr_raw_to_rads(f.gyr),
        flags=f.flags,
        batt_v=f.batt_v,
        temp_c=f.temp_c,
        rssi=f.rssi,
    )


def phone_frame_to_phone_sample(f: PhoneFrame, t_host_us: int) -> PhoneSample:
    """Wire HCAP -> ``PhoneSample``: Y-up -> Z-up conversion (SPEC section 3) at host time.

    Only the **world** side is converted (SPEC 9.1: ``PhoneSample.quat`` is phone -> AR world
    (Z-up), the phone frame being the device/camera frame documented by the apps): the position
    uses the point map ``(x, y, z) -> (x, -z, y)`` and the rotation ``q_c (x) q_wire``
    (:func:`math3d.yup_to_zup_quat_world_only`).  The device axes are *not* re-labelled, so
    ``R_seg_phone`` in ``network.yaml`` applies directly to ``PhoneSample.quat``.
    """
    T = math3d.mat4_from_column_major(np.asarray(f.T_world_phone, dtype=np.float64))
    pos_yup, quat_yup = math3d.transform_decompose(T)
    pos = math3d.yup_to_zup_points(pos_yup)
    quat = math3d.quat_canonical(
        math3d.quat_normalize(math3d.yup_to_zup_quat_world_only(quat_yup))
    )
    blend = np.asarray(f.blendshapes, dtype=np.float64) if f.blendshapes_valid else None
    return PhoneSample(
        device=f.device,
        seq=f.seq,
        t_us=int(t_host_us),
        pos=pos,
        quat=quat,
        tracking_state=f.tracking_state,
        tracking_reason=f.tracking_reason,
        face_tracked=f.face_tracked,
        blendshapes=blend,
    )


# =========================================================================== COBS framing
def cobs_encode(data: bytes) -> bytes:
    """COBS-encode ``data`` (output contains no 0x00)."""
    return bytes(_cobs.encode(bytes(data)))


def cobs_decode(data: bytes) -> bytes:
    """COBS-decode; raises :class:`ProtocolError` on invalid input."""
    try:
        return bytes(_cobs.decode(bytes(data)))
    except _cobs.DecodeError as exc:
        raise ProtocolError(f"COBS decode failed: {exc}") from exc


def cobs_frame(payload: bytes) -> bytes:
    """COBS-encode ``payload`` and append the 0x00 delimiter (what the receiver writes to UART)."""
    return cobs_encode(payload) + bytes([COBS_DELIMITER])


class CobsFrameSplitter:
    """Streaming COBS deframer: bytes in -> complete decoded frames out.

    Frames are delimited by 0x00.  A chunk that fails COBS decoding, fails the trailing CRC-16
    (``validate_crc=True``) or is shorter than a CRC is dropped and counted; an over-long run
    without a delimiter is discarded together with the remainder up to the next delimiter.
    Since 0x00 never occurs inside a valid frame, the stream resynchronises at the next delimiter
    after any garbage (a valid frame glued to preceding garbage without a delimiter in between is
    lost).
    """

    def __init__(
        self, validate_crc: bool = True, max_encoded_len: int = RX_MAX_ENCODED_LEN
    ) -> None:
        self.validate_crc = validate_crc
        self.max_encoded_len = max_encoded_len
        self._buf = bytearray()
        self._discarding = False
        self.frames_ok = 0
        self.bad_cobs = 0
        self.bad_crc = 0
        self.overflow = 0

    def reset(self) -> None:
        """Drop any partial frame (e.g. after a reconnect); counters are kept."""
        self._buf.clear()
        self._discarding = False

    def feed(self, data: bytes) -> list[bytes]:
        """Consume ``data`` and return the list of frames completed by it (CRC included)."""
        out: list[bytes] = []
        buf = self._buf
        buf.extend(data)
        while True:
            idx = buf.find(COBS_DELIMITER)
            if idx < 0:
                break
            chunk = bytes(buf[:idx])
            del buf[: idx + 1]
            if self._discarding:
                self._discarding = False
                continue
            if not chunk:
                continue
            try:
                frame = cobs_decode(chunk)
            except ProtocolError:
                self.bad_cobs += 1
                continue
            if self.validate_crc and not check_crc(frame):
                self.bad_crc += 1
                continue
            self.frames_ok += 1
            out.append(frame)
        if len(buf) > self.max_encoded_len:
            if not self._discarding:  # one runaway run counts once, however many chunks it spans
                self.overflow += 1
            buf.clear()
            self._discarding = True
        return out


# =========================================================================== wrap-around helpers
class Unwrapper:
    """Unwrap a free-running ``bits``-wide counter (default uint32 time) into a monotone int.

    The first value passes through unchanged; later values are placed within half a range of the
    previous unwrapped value, so small out-of-order steps are handled too.
    """

    def __init__(self, bits: int = 32) -> None:
        self._mod = 1 << bits
        self._half = self._mod >> 1
        self._last_raw: int | None = None
        self._last: int = 0

    def unwrap(self, value: int) -> int:
        """Return the unwrapped value."""
        if self._last_raw is None:
            self._last_raw = value
            self._last = value
            return value
        delta = (value - self._last_raw) % self._mod
        if delta >= self._half:
            delta -= self._mod
        self._last_raw = value
        self._last += delta
        return self._last


# =========================================================================== documentation
@dataclass(frozen=True)
class FieldDoc:
    """One row of the protocol reference table."""

    offset: int
    size: int
    ctype: str
    name: str
    note: str = ""


def _rows(spec: Iterable[tuple[str, str, str]]) -> list[FieldDoc]:
    out, off = [], 0
    sizes = {
        "u8": 1,
        "i8": 1,
        "u16": 2,
        "i16": 2,
        "u32": 4,
        "u64": 8,
        "f32": 4,
        "f64": 8,
    }
    for ctype, name, note in spec:
        if "[" in ctype:
            base, count = ctype[:-1].split("[")
            size = sizes.get(base, 1) * int(count)
        else:
            size = sizes.get(ctype, 1)
        if ctype.endswith("B") and ctype[:-1].isdigit():
            size = int(ctype[:-1])
        out.append(FieldDoc(off, size, ctype, name, note))
        off += size
    return out


def protocol_tables() -> dict[str, tuple[int, Sequence[FieldDoc]]]:
    """Field tables (name -> (total size, rows)) for every packet.  Sizes are cross-checked
    against the struct layouts by ``tests/test_protocol.py`` and drive ``docs/protocol.md``."""
    return {
        "NODE_FRAME header (type 0x01)": (
            NODE_HEADER_SIZE,
            _rows(
                [
                    ("u8", "type", "0x01"),
                    ("u8", "node_id", "0..14"),
                    ("u16", "seq", "seq of the newest sample"),
                    ("u8", "n", "samples in frame, 1..4, oldest -> newest"),
                    ("u8", "batt", "20 mV/LSB"),
                    ("i8", "temp_c", "IMU die temperature, deg C"),
                    (
                        "u8",
                        "status",
                        "bit0 synced, bit1 gyro bias valid, bit2 accel cal, bit3 gyro scale cal",
                    ),
                ]
            ),
        ),
        "NODE_FRAME sample record (n x 26 B, from offset 8)": (
            NODE_SAMPLE_SIZE,
            _rows(
                [
                    ("u32", "t_us", "receiver-synced time of the sample instant"),
                    ("i16[4]", "q", "Q14 (w,x,y,z), sensor -> Wi"),
                    ("i16[3]", "acc", "mg, sensor frame, +1000 up at rest"),
                    ("i16[3]", "gyr", "0.1 dps/LSB, sensor frame"),
                    ("u8", "flags", "bit0 at_rest, bit1 accel sat, bit2 gyro sat"),
                    ("u8", "rsv", ""),
                ]
            ),
        ),
        "NODE_FRAME trailer (offset 8 + 26 n)": (
            CRC_SIZE,
            _rows([("u16", "crc16", "CRC-16/CCITT-FALSE over all preceding bytes")]),
        ),
        "BEACON (type 0x02, 14 B)": (
            BEACON_SIZE,
            _rows(
                [
                    ("u8", "type", "0x02"),
                    ("u8", "rsv", ""),
                    ("u16", "beacon_seq", ""),
                    ("u32", "t_us", "receiver esp_timer low 32 bits at TX"),
                    ("u16", "frame_us", "20000"),
                    ("u16", "slot_us", "1250"),
                    ("u16", "crc16", ""),
                ]
            ),
        ),
        "SAMPLE (type 0x10, 34 B)": (
            RX_SAMPLE_SIZE,
            _rows(
                [
                    ("u8", "type", "0x10"),
                    ("u8", "node_id", ""),
                    ("u16", "seq", ""),
                    ("u32", "t_us", "receiver time"),
                    ("i16[4]", "q", "Q14"),
                    ("i16[3]", "acc", "mg"),
                    ("i16[3]", "gyr", "0.1 dps"),
                    ("u8", "flags", ""),
                    ("u8", "batt", "20 mV/LSB"),
                    ("i8", "temp_c", ""),
                    ("i8", "rssi", "dBm"),
                    ("u16", "crc16", ""),
                ]
            ),
        ),
        "STATUS header (type 0x11, 8 + 8 n + 2 B)": (
            RX_STATUS_HEADER_SIZE,
            _rows(
                [
                    ("u8", "type", "0x11"),
                    ("u8", "n", "number of node entries"),
                    ("u16", "rsv", ""),
                    ("u32", "t_us", "receiver time"),
                ]
            ),
        ),
        "STATUS node entry (n x 8 B, from offset 8)": (
            RX_STATUS_ENTRY_SIZE,
            _rows(
                [
                    ("u8", "node_id", ""),
                    ("i8", "rssi", ""),
                    ("u16", "rx", "unique samples in the last 1 s"),
                    ("u16", "lost", "seq gaps"),
                    ("u16", "dup", ""),
                ]
            ),
        ),
        "TIME (type 0x12, 10 B)": (
            RX_TIME_SIZE,
            _rows(
                [
                    ("u8", "type", "0x12"),
                    ("u8", "rsv", ""),
                    ("u16", "seq", ""),
                    ("u32", "t_us", "receiver time when written to the UART"),
                    ("u16", "crc16", ""),
                ]
            ),
        ),
        "HCAP v2 (UDP :39540, 296 B, no CRC)": (
            HCAP_SIZE,
            _rows(
                [
                    ("4B", "magic", "'HCAP'"),
                    ("u8", "version", "2"),
                    ("u8", "device", "0 iOS/ARKit, 1 Android/ARCore"),
                    ("u8", "tracking_state", "0 n/a, 1 limited, 2 normal"),
                    ("u8", "tracking_reason", "platform specific, 0 = none"),
                    ("u8", "flags", "bit0 face_tracked, bit1 blendshapes valid"),
                    ("3B", "pad", "0"),
                    ("u32", "seq", ""),
                    ("f64", "t_phone_s", "phone monotonic clock, s"),
                    ("f32[16]", "T_world_phone", "column-major, native Y-up AR world"),
                    ("f32[52]", "blendshapes", "ARKIT_BLENDSHAPES order; zeros if invalid"),
                ]
            ),
        ),
        "HPNG (host -> phone :39541, 16 B)": (
            HPNG_SIZE,
            _rows([("4B", "magic", "'HPNG'"), ("u32", "ping_seq", ""), ("f64", "t_host_s", "")]),
        ),
        "HPOG (phone -> host, 24 B)": (
            HPOG_SIZE,
            _rows(
                [
                    ("4B", "magic", "'HPOG'"),
                    ("u32", "ping_seq", ""),
                    ("f64", "t_host_s", "echo of HPNG"),
                    ("f64", "t_phone_s", "same clock as HCAP t_phone_s"),
                ]
            ),
        ),
        "MPOS v1 (UDP 127.0.0.1:39560, 488 B, no CRC)": (
            MPOS_SIZE,
            _rows(
                [
                    ("4B", "magic", "'MPOS'"),
                    ("u8", "version", "1"),
                    ("u8", "n_seg", "15"),
                    ("u8", "flags", "bit0 blendshapes valid"),
                    ("u8", "rsv", ""),
                    ("u32", "seq", ""),
                    ("u64", "t_us", "host time"),
                    ("f32[3]", "root_pos", "pelvis joint in W, m"),
                    ("f32[60]", "seg_quat", "15 x (w,x,y,z), segment -> W"),
                    ("f32[2]", "contacts", "L, R foot"),
                    ("f32[52]", "blendshapes", "zeros if flag clear"),
                ]
            ),
        ),
    }


def protocol_doc_markdown() -> str:
    """Render :func:`protocol_tables` as the byte-level reference (``docs/protocol.md`` body)."""
    lines: list[str] = []
    for title, (total, rows) in protocol_tables().items():
        lines.append(f"### {title}")
        lines.append("")
        lines.append("| offset | size | type | field | notes |")
        lines.append("|---:|---:|---|---|---|")
        for r in rows:
            lines.append(f"| {r.offset} | {r.size} | {r.ctype} | {r.name} | {r.note} |")
        lines.append("")
        lines.append(f"Size of this block: **{total} B**.")
        lines.append("")
    return "\n".join(lines)
