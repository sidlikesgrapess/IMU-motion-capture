"""Tests for mocap.protocol: wire formats, CRC, COBS framing, unit conversions."""

from __future__ import annotations

import math
import struct

import numpy as np
import pytest

from mocap import math3d
from mocap import protocol as P
from mocap.types import PoseFrame

RNG = np.random.default_rng(1234)


# ------------------------------------------------------------------ CRC
def test_crc_check_value() -> None:
    assert P.crc16_ccitt(b"123456789") == P.CRC16_CHECK == 0x29B1


def test_crc_empty_and_incremental() -> None:
    assert P.crc16_ccitt(b"") == P.CRC16_INIT
    data = b"hello world"
    part = P.crc16_ccitt(data[:5])
    assert P.crc16_ccitt(data[5:], part) == P.crc16_ccitt(data)


def test_append_and_check_crc() -> None:
    frame = P.append_crc(b"\x01\x02\x03")
    assert len(frame) == 5
    assert frame[-2:] == struct.pack("<H", P.crc16_ccitt(b"\x01\x02\x03"))
    assert P.check_crc(frame)
    assert not P.check_crc(frame[:-1] + bytes([frame[-1] ^ 0x01]))
    assert not P.check_crc(b"\x01")
    assert P.check_crc(bytearray(frame)) and P.check_crc(memoryview(frame))


# ------------------------------------------------------------------ sizes
def test_sizes() -> None:
    assert P.NODE_HEADER_SIZE == 8
    assert P.NODE_SAMPLE_SIZE == 26
    assert P.NODE_FRAME_MAX_SIZE == 114
    assert P.BEACON_SIZE == 14
    assert P.RX_SAMPLE_SIZE == 34
    assert P.RX_TIME_SIZE == 10
    assert P.HCAP_SIZE == 296
    assert P.HPNG_SIZE == 16
    assert P.HPOG_SIZE == 24
    assert P.MPOS_SIZE == 488


def test_protocol_tables_match_struct_sizes() -> None:
    tables = P.protocol_tables()
    for title, (total, rows) in tables.items():
        assert sum(r.size for r in rows) == total, title
        off = 0
        for r in rows:
            assert r.offset == off
            off += r.size
    assert tables["HCAP v2 (UDP :39540, 296 B, no CRC)"][0] == 296
    md = P.protocol_doc_markdown()
    assert "| 24 | 64 | f32[16] | T_world_phone |" in md
    assert "| 88 | 208 | f32[52] | blendshapes |" in md


def test_blendshape_names() -> None:
    assert len(P.ARKIT_BLENDSHAPES) == 52
    assert len(set(P.ARKIT_BLENDSHAPES)) == 52
    assert P.ARKIT_BLENDSHAPES[0] == "browDownLeft"
    assert P.ARKIT_BLENDSHAPES[24] == "jawOpen"
    assert P.ARKIT_BLENDSHAPES[-1] == "tongueOut"
    assert list(P.ARKIT_BLENDSHAPES) == sorted(P.ARKIT_BLENDSHAPES)


# ------------------------------------------------------------------ NODE_FRAME
def _node_frame(n: int = 4, node_id: int = 7) -> P.NodeFrame:
    samples = tuple(
        P.NodeSample(
            t_us=(0xFFFFFF00 + 10_000 * i) & 0xFFFFFFFF,  # wraps inside the frame
            q=(16384 - i, -5, 6, i),
            acc=(-1000 + i, 20, 30),
            gyr=(-32768, 32767, i),
            flags=P.SAMPLE_FLAG_AT_REST | P.SAMPLE_FLAG_GYRO_SATURATED,
            rsv=0,
        )
        for i in range(n)
    )
    return P.NodeFrame(node_id, 65535, 200, -3, 0b1011, samples)


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_node_frame_roundtrip(n: int) -> None:
    f = _node_frame(n)
    raw = P.pack_node_frame(f)
    assert len(raw) == 8 + 26 * n + 2
    assert raw[0] == P.TYPE_NODE_FRAME
    assert P.unpack_node_frame(raw) == f
    assert f.batt_v == pytest.approx(4.0)


def test_node_frame_byte_layout() -> None:
    f = P.NodeFrame(
        3,
        0x1234,
        0xAB,
        -1,
        0x05,
        (P.NodeSample(0x04030201, (1, 2, 3, 4), (5, 6, 7), (8, 9, 10), 3, 0),),
    )
    raw = P.pack_node_frame(f)
    assert raw[:8] == bytes([0x01, 3, 0x34, 0x12, 1, 0xAB, 0xFF, 0x05])
    assert raw[8:12] == bytes([1, 2, 3, 4])
    assert raw[12:20] == struct.pack("<4h", 1, 2, 3, 4)
    assert raw[20:26] == struct.pack("<3h", 5, 6, 7)
    assert raw[26:32] == struct.pack("<3h", 8, 9, 10)
    assert raw[32:34] == bytes([3, 0])
    assert P.check_crc(raw)


def test_node_frame_rejects() -> None:
    raw = P.pack_node_frame(_node_frame(2))
    with pytest.raises(P.ProtocolError, match="CRC"):
        P.unpack_node_frame(raw[:-1] + bytes([raw[-1] ^ 0xFF]))
    with pytest.raises(P.ProtocolError, match="expected"):
        P.unpack_node_frame(raw + b"\x00")
    with pytest.raises(P.ProtocolError, match="expected"):
        P.unpack_node_frame(raw[:-1])
    with pytest.raises(P.ProtocolError, match="too short"):
        P.unpack_node_frame(raw[:10])
    with pytest.raises(P.ProtocolError, match="type"):
        P.unpack_node_frame(bytes([0x02]) + raw[1:])
    bad_n = bytearray(raw)
    bad_n[4] = 5
    with pytest.raises(P.ProtocolError, match="sample count"):
        P.unpack_node_frame(bytes(bad_n))
    bad_n[4] = 0
    with pytest.raises(P.ProtocolError, match="sample count"):
        P.unpack_node_frame(bytes(bad_n))
    with pytest.raises(P.ProtocolError, match="n must"):
        P.pack_node_frame(P.NodeFrame(0, 0, 0, 0, 0, ()))
    with pytest.raises(P.ProtocolError, match="n must"):
        P.pack_node_frame(P.NodeFrame(0, 0, 0, 0, 0, _node_frame(4).samples * 2))


# ------------------------------------------------------------------ BEACON
def test_beacon_roundtrip_and_layout() -> None:
    b = P.Beacon(beacon_seq=0xBEEF, t_us=0xDEADBEEF)
    raw = P.pack_beacon(b)
    assert len(raw) == 14
    assert raw[:2] == bytes([0x02, 0x00])
    assert raw[2:4] == bytes([0xEF, 0xBE])
    assert raw[4:8] == bytes([0xEF, 0xBE, 0xAD, 0xDE])
    assert struct.unpack_from("<HH", raw, 8) == (20000, 1250)
    assert P.unpack_beacon(raw) == b


def test_beacon_rejects() -> None:
    raw = P.pack_beacon(P.Beacon(1, 2))
    with pytest.raises(P.ProtocolError):
        P.unpack_beacon(raw[:-1])
    with pytest.raises(P.ProtocolError, match="CRC"):
        P.unpack_beacon(raw[:5] + b"\xff" + raw[6:])
    with pytest.raises(P.ProtocolError, match="expected"):
        P.unpack_beacon(b"")
    with pytest.raises(P.ProtocolError, match="type"):
        P.unpack_beacon(bytes([0x03]) + raw[1:])


# ------------------------------------------------------------------ receiver -> host
def _sample_frame() -> P.SampleFrame:
    return P.SampleFrame(
        node_id=14,
        seq=0xFFFE,
        t_us=0xFFFFFFF0,
        q=(16384, 0, 0, 0),
        acc=(1, -2, 1000),
        gyr=(-1, 2, 3),
        flags=5,
        batt=190,
        temp_c=-4,
        rssi=-71,
    )


def test_sample_frame_roundtrip_and_layout() -> None:
    f = _sample_frame()
    raw = P.pack_sample_frame(f)
    assert len(raw) == 34
    assert raw[:4] == bytes([0x10, 14, 0xFE, 0xFF])
    assert raw[4:8] == struct.pack("<I", 0xFFFFFFF0)
    assert raw[8:16] == struct.pack("<4h", 16384, 0, 0, 0)
    assert raw[16:22] == struct.pack("<3h", 1, -2, 1000)
    assert raw[22:28] == struct.pack("<3h", -1, 2, 3)
    assert raw[28:32] == struct.pack("<BBbb", 5, 190, -4, -71)
    assert P.unpack_sample_frame(raw) == f
    assert f.batt_v == pytest.approx(3.8)


def test_sample_frame_rejects() -> None:
    raw = P.pack_sample_frame(_sample_frame())
    with pytest.raises(P.ProtocolError):
        P.unpack_sample_frame(raw[:-2])
    with pytest.raises(P.ProtocolError, match="CRC"):
        P.unpack_sample_frame(raw[:10] + bytes([raw[10] ^ 0x55]) + raw[11:])


def test_status_roundtrip() -> None:
    f = P.StatusFrame(
        t_us=123456,
        nodes=tuple(P.NodeStatus(i, -40 - i, 100 - i, i, 2 * i) for i in range(15)),
    )
    raw = P.pack_status_frame(f)
    assert len(raw) == 8 + 8 * 15 + 2
    assert raw[:2] == bytes([0x11, 15])
    assert raw[8:16] == struct.pack("<BbHHH", 0, -40, 100, 0, 0)
    assert P.unpack_status_frame(raw) == f
    empty = P.StatusFrame(7, ())
    assert P.unpack_status_frame(P.pack_status_frame(empty)) == empty


def test_status_rejects() -> None:
    raw = P.pack_status_frame(P.StatusFrame(1, (P.NodeStatus(1, -1, 1, 1, 1),)))
    with pytest.raises(P.ProtocolError, match="too short"):
        P.unpack_status_frame(raw[:5])
    with pytest.raises(P.ProtocolError, match="expected"):
        P.unpack_status_frame(raw[:-1])
    with pytest.raises(P.ProtocolError, match="CRC"):
        P.unpack_status_frame(raw[:9] + b"\x55" + raw[10:])
    with pytest.raises(P.ProtocolError, match="type"):
        P.unpack_status_frame(bytes([0x10]) + raw[1:])


def test_time_roundtrip_and_layout() -> None:
    f = P.TimeFrame(seq=513, t_us=0x01020304)
    raw = P.pack_time_frame(f)
    assert len(raw) == 10
    assert raw[:8] == bytes([0x12, 0, 0x01, 0x02, 0x04, 0x03, 0x02, 0x01])
    assert P.unpack_time_frame(raw) == f
    with pytest.raises(P.ProtocolError):
        P.unpack_time_frame(raw[:-1])
    with pytest.raises(P.ProtocolError, match="CRC"):
        P.unpack_time_frame(raw[:4] + b"\x00" + raw[5:])


def test_decode_encode_dispatch() -> None:
    frames: list[P.RxFrame] = [
        _sample_frame(),
        P.StatusFrame(5, (P.NodeStatus(2, -3, 4, 5, 6),)),
        P.TimeFrame(9, 10),
    ]
    for f in frames:
        assert P.decode_rx_frame(P.encode_rx_frame(f)) == f
    with pytest.raises(P.ProtocolError, match="empty"):
        P.decode_rx_frame(b"")
    with pytest.raises(P.ProtocolError, match="unknown"):
        P.decode_rx_frame(P.pack_beacon(P.Beacon(1, 2)))


# ------------------------------------------------------------------ unit conversions
def test_q14_roundtrip() -> None:
    q = math3d.quat_normalize(RNG.normal(size=4))
    raw = P.float_to_q14(q)
    back = P.q14_to_float(raw)
    assert np.max(np.abs(back - q)) <= 0.5 / P.Q14_ONE + 1e-12
    assert P.float_to_q14([2.5, 0, 0, -3.0])[0] == 32767
    assert P.float_to_q14([2.5, 0, 0, -3.0])[3] == -32768


def test_acc_gyr_batt_conversions() -> None:
    assert P.acc_mg_to_ms2([1000, 0, -1000])[0] == pytest.approx(9.80665)
    assert P.ms2_to_acc_mg([9.80665, 0.0, -9.80665]) == (1000, 0, -1000)
    assert P.ms2_to_acc_mg([1e6, -1e6, 0]) == (32767, -32768, 0)
    assert P.gyr_raw_to_rads([10, 0, -10])[0] == pytest.approx(math.radians(1.0))
    assert P.rads_to_gyr_raw([math.radians(1.0), 0.0, -math.radians(1.0)]) == (10, 0, -10)
    assert P.rads_to_gyr_raw([1e9, -1e9, 0]) == (32767, -32768, 0)
    assert P.batt_raw_to_v(200) == pytest.approx(4.0)
    assert P.v_to_batt_raw(4.0) == 200
    assert P.v_to_batt_raw(100.0) == 255
    assert P.v_to_batt_raw(-1.0) == 0


def test_sample_from_physical_and_to_imu_sample() -> None:
    q = math3d.quat_from_axis_angle([0, 0, 1], 0.7)
    f = P.sample_frame_from_physical(
        3, 70000, 5_000_000_000, q, [0.0, 0.0, 9.80665], [0.1, -0.2, 0.3], flags=1, batt_v=3.9
    )
    assert f.seq == 70000 & 0xFFFF
    assert f.t_us == 5_000_000_000 & 0xFFFFFFFF
    s = P.sample_frame_to_imu_sample(f, 123_456_789)
    assert s.node_id == 3 and s.t_us == 123_456_789 and s.flags == 1
    assert s.batt_v == pytest.approx(3.9, abs=0.011)
    assert np.linalg.norm(s.q) == pytest.approx(1.0)
    assert math3d.quat_angle(s.q, q) < 1e-3
    np.testing.assert_allclose(s.acc, [0, 0, 9.80665], atol=0.005)
    np.testing.assert_allclose(s.gyr, [0.1, -0.2, 0.3], atol=math.radians(0.05) + 1e-9)


# ------------------------------------------------------------------ HCAP
def _hcap(flags: int = 3) -> P.PhoneFrame:
    T = math3d.transform_compose(
        np.array([0.1, 1.2, -0.3]), math3d.quat_from_axis_angle([0, 1, 0], 0.5)
    )
    bs = RNG.random(52).astype(np.float32)
    return P.PhoneFrame(
        device=P.DEVICE_IOS,
        seq=77,
        t_phone_s=12345.678901,
        T_world_phone=math3d.mat4_to_column_major(T).astype(np.float32),
        tracking_state=P.TRACKING_NORMAL,
        tracking_reason=0,
        flags=flags,
        blendshapes=bs,
    )


def test_hcap_roundtrip_and_layout() -> None:
    f = _hcap()
    raw = P.pack_hcap(f)
    assert len(raw) == 296
    assert raw[:4] == b"HCAP"
    assert raw[4:9] == bytes([2, 0, 2, 0, 3])
    assert raw[9:12] == b"\x00\x00\x00"
    assert struct.unpack_from("<I", raw, 12)[0] == 77
    assert struct.unpack_from("<d", raw, 16)[0] == 12345.678901
    assert np.frombuffer(raw, "<f4", 16, 24).tolist() == f.T_world_phone.tolist()
    assert np.frombuffer(raw, "<f4", 52, 88).tolist() == f.blendshapes.tolist()
    g = P.unpack_hcap(raw)
    assert (g.device, g.seq, g.t_phone_s, g.flags, g.version) == (0, 77, 12345.678901, 3, 2)
    assert g.face_tracked and g.blendshapes_valid
    np.testing.assert_array_equal(g.T_world_phone, f.T_world_phone)
    np.testing.assert_array_equal(g.blendshapes, f.blendshapes)


def test_hcap_rejects() -> None:
    raw = P.pack_hcap(_hcap())
    with pytest.raises(P.ProtocolError, match="expected"):
        P.unpack_hcap(raw[:-1])
    with pytest.raises(P.ProtocolError, match="magic"):
        P.unpack_hcap(b"XCAP" + raw[4:])
    with pytest.raises(P.ProtocolError, match="version"):
        P.unpack_hcap(raw[:4] + b"\x01" + raw[5:])
    bad = P.PhoneFrame(0, 0, 0.0, np.zeros(15, np.float32))
    with pytest.raises(P.ProtocolError, match="must be"):
        P.pack_hcap(bad)


def test_phone_frame_to_phone_sample_converts_yup_to_zup() -> None:
    f = _hcap(flags=P.HCAP_FLAG_FACE_TRACKED | P.HCAP_FLAG_BLENDSHAPES_VALID)
    s = P.phone_frame_to_phone_sample(f, 42)
    # position: (x, y, z) -> (x, -z, y)
    np.testing.assert_allclose(s.pos, [0.1, 0.3, 1.2], atol=1e-6)
    assert s.t_us == 42 and s.device == 0 and s.seq == 77 and s.face_tracked
    # world-only conversion (SPEC 9.1): device axes unchanged, q_zup = q_c (x) q_yup
    q_yup = math3d.quat_from_axis_angle([0, 1, 0], 0.5)
    expected = math3d.quat_multiply(math3d.YUP_TO_ZUP_QUAT, q_yup)
    assert math3d.quat_angle(s.quat, expected) < 1e-6
    # the device's +Y axis (world up in the Y-up AR frame, it is a yaw about Y) maps to +Z (up)
    np.testing.assert_allclose(math3d.quat_rotate(s.quat, [0, 1, 0]), [0, 0, 1], atol=1e-6)
    # its +X axis keeps its horizontal direction: Y-up (cos, 0, -sin) -> Z-up (cos, sin, 0)
    np.testing.assert_allclose(
        math3d.quat_rotate(s.quat, [1, 0, 0]), [np.cos(0.5), np.sin(0.5), 0.0], atol=1e-6
    )
    assert s.blendshapes is not None and s.blendshapes.shape == (52,)
    no_bs = P.phone_frame_to_phone_sample(_hcap(flags=0), 1)
    assert no_bs.blendshapes is None and not no_bs.face_tracked


# ------------------------------------------------------------------ HPNG / HPOG
def test_hpng_hpog() -> None:
    ping = P.Hpng(99, 1234.5)
    raw = P.pack_hpng(ping)
    assert len(raw) == 16 and raw[:4] == b"HPNG"
    assert P.unpack_hpng(raw) == ping
    pong = P.Hpog(99, 1234.5, 777.25)
    raw2 = P.pack_hpog(pong)
    assert len(raw2) == 24 and raw2[:4] == b"HPOG"
    assert struct.unpack_from("<Idd", raw2, 4) == (99, 1234.5, 777.25)
    assert P.unpack_hpog(raw2) == pong
    for fn, data in ((P.unpack_hpng, raw), (P.unpack_hpog, raw2)):
        with pytest.raises(P.ProtocolError, match="expected"):
            fn(data[:-1])
        with pytest.raises(P.ProtocolError, match="magic"):
            fn(b"XXXX" + data[4:])


# ------------------------------------------------------------------ MPOS
def _mpos(with_bs: bool = True) -> P.MposFrame:
    quat = math3d.quat_normalize(RNG.normal(size=(15, 4))).astype(np.float32)
    return P.MposFrame(
        seq=5,
        t_us=2**40 + 3,
        root_pos=np.array([0.0, 0.1, 0.95], np.float32),
        seg_quat=quat,
        contacts=np.array([1.0, 0.25], np.float32),
        blendshapes=RNG.random(52).astype(np.float32) if with_bs else None,
    )


def test_mpos_roundtrip_and_layout() -> None:
    f = _mpos()
    raw = P.pack_mpos(f)
    assert len(raw) == 488
    assert raw[:8] == b"MPOS" + bytes([1, 15, 1, 0])
    assert struct.unpack_from("<IQ", raw, 8) == (5, 2**40 + 3)
    assert np.frombuffer(raw, "<f4", 3, 20).tolist() == f.root_pos.tolist()
    assert np.frombuffer(raw, "<f4", 60, 32).tolist() == f.seg_quat.reshape(-1).tolist()
    assert np.frombuffer(raw, "<f4", 2, 272).tolist() == [1.0, 0.25]
    assert np.frombuffer(raw, "<f4", 52, 280).tolist() == f.blendshapes.tolist()
    g = P.unpack_mpos(raw)
    assert g.seq == 5 and g.t_us == 2**40 + 3
    np.testing.assert_array_equal(g.seg_quat, f.seg_quat)
    np.testing.assert_array_equal(g.blendshapes, f.blendshapes)


def test_mpos_without_blendshapes() -> None:
    raw = P.pack_mpos(_mpos(with_bs=False))
    assert len(raw) == 488 and raw[6] == 0
    assert not np.frombuffer(raw, "<f4", 52, 280).any()
    assert P.unpack_mpos(raw).blendshapes is None


def test_mpos_rejects() -> None:
    raw = P.pack_mpos(_mpos())
    with pytest.raises(P.ProtocolError, match="expected"):
        P.unpack_mpos(raw[:-4])
    with pytest.raises(P.ProtocolError, match="magic"):
        P.unpack_mpos(b"XPOS" + raw[4:])
    with pytest.raises(P.ProtocolError, match="version"):
        P.unpack_mpos(raw[:4] + b"\x02" + raw[5:])
    with pytest.raises(P.ProtocolError, match="version"):
        P.unpack_mpos(raw[:5] + b"\x0e" + raw[6:])
    bad = P.MposFrame(0, 0, np.zeros(2, np.float32), np.zeros((15, 4)), np.zeros(2))
    with pytest.raises(P.ProtocolError, match="shapes"):
        P.pack_mpos(bad)


def test_mpos_from_pose() -> None:
    quat = math3d.quat_identity((15,))
    pose = PoseFrame(
        t_us=9,
        root_pos=np.array([1.0, 2.0, 3.0]),
        seg_quat=quat,
        valid=np.ones(15, bool),
        contacts=np.array([0.0, 1.0]),
        blendshapes=None,
        stats={},
    )
    m = P.mpos_from_pose(4, pose)
    assert m.seq == 4 and m.t_us == 9 and m.blendshapes is None
    assert m.seg_quat.dtype == np.float32
    pose.blendshapes = np.full(52, 0.5)
    assert P.mpos_from_pose(4, pose).blendshapes is not None
    assert len(P.pack_mpos(P.mpos_from_pose(4, pose))) == 488


# ------------------------------------------------------------------ COBS
def test_cobs_roundtrip_and_no_zero() -> None:
    for payload in (b"\x00", b"\x00\x00", bytes(range(256)), b"\x01" * 300, b"abc"):
        enc = P.cobs_encode(payload)
        assert 0 not in enc
        assert P.cobs_decode(enc) == payload
    assert P.cobs_frame(b"\x11\x22")[-1] == 0


def test_cobs_decode_error() -> None:
    with pytest.raises(P.ProtocolError, match="COBS"):
        P.cobs_decode(b"\x05\x01")


def _wire(frame: bytes) -> bytes:
    return P.cobs_frame(frame)


def test_splitter_basic_stream_in_chunks() -> None:
    frames = [
        P.pack_sample_frame(_sample_frame()),
        P.pack_time_frame(P.TimeFrame(1, 2)),
        P.pack_status_frame(P.StatusFrame(3, (P.NodeStatus(1, 2, 3, 4, 5),))),
    ]
    stream = b"".join(_wire(f) for f in frames)
    sp = P.CobsFrameSplitter()
    out: list[bytes] = []
    for i in range(0, len(stream), 3):  # awkward chunking
        out.extend(sp.feed(stream[i : i + 3]))
    assert out == frames
    assert sp.frames_ok == 3 and sp.bad_cobs == sp.bad_crc == sp.overflow == 0


def test_splitter_resync_after_garbage_and_corruption() -> None:
    good1 = P.pack_time_frame(P.TimeFrame(1, 100))
    good2 = P.pack_time_frame(P.TimeFrame(2, 200))
    corrupt = bytearray(_wire(P.pack_time_frame(P.TimeFrame(9, 900))))
    corrupt[3] ^= 0x40  # CRC fail (or COBS fail)
    garbage = b"\x07\x09\x05"  # starts mid-frame, then a delimiter
    stream = garbage + b"\x00" + _wire(good1) + bytes(corrupt) + b"\x00\x00" + _wire(good2)
    sp = P.CobsFrameSplitter()
    out = sp.feed(stream)
    assert out == [good1, good2]
    assert sp.bad_cobs + sp.bad_crc == 2
    assert sp.frames_ok == 2


def test_splitter_bad_crc_counted() -> None:
    raw = bytearray(P.pack_time_frame(P.TimeFrame(1, 2)))
    raw[-1] ^= 0xFF
    sp = P.CobsFrameSplitter()
    assert sp.feed(_wire(bytes(raw))) == []
    assert sp.bad_crc == 1
    sp2 = P.CobsFrameSplitter(validate_crc=False)
    assert sp2.feed(_wire(bytes(raw))) == [bytes(raw)]


def test_splitter_overflow_and_recovery() -> None:
    good = P.pack_time_frame(P.TimeFrame(1, 2))
    sp = P.CobsFrameSplitter(max_encoded_len=40)
    assert sp.feed(b"\x01" * 100) == []  # no delimiter, too long
    assert sp.overflow == 1
    # the rest of the over-long frame (up to the delimiter) is discarded, next frame survives
    out = sp.feed(b"\x01\x01\x00" + _wire(good))
    assert out == [good]
    assert sp.frames_ok == 1


def test_splitter_one_runaway_run_counts_once() -> None:
    sp = P.CobsFrameSplitter(max_encoded_len=40)
    for _ in range(20):  # one long run without a delimiter, spread over many chunks
        sp.feed(b"\x01" * 25)
    assert sp.overflow == 1
    sp.feed(b"\x00")  # delimiter ends the run; a second run counts again
    sp.feed(b"\x01" * 100)
    assert sp.overflow == 2


def test_splitter_reset() -> None:
    sp = P.CobsFrameSplitter()
    sp.feed(b"\x05\x01")  # partial
    sp.reset()
    good = P.pack_time_frame(P.TimeFrame(1, 2))
    assert sp.feed(_wire(good)) == [good]


def test_splitter_fuzz_never_raises() -> None:
    sp = P.CobsFrameSplitter()
    good = _wire(P.pack_sample_frame(_sample_frame()))
    for _ in range(200):
        blob = RNG.integers(0, 256, size=int(RNG.integers(0, 80)), dtype=np.uint8).tobytes()
        sp.feed(blob)
    sp.feed(b"\x00")
    assert sp.feed(good) == [P.pack_sample_frame(_sample_frame())]


# ------------------------------------------------------------------ Unwrapper
def test_unwrapper_u32() -> None:
    u = P.Unwrapper(32)
    assert u.unwrap(0xFFFFFFF0) == 0xFFFFFFF0
    assert u.unwrap(0x00000010) == 0x100000010
    assert u.unwrap(0x00000020) == 0x100000020
    # small out-of-order step backwards stays near
    assert u.unwrap(0x00000018) == 0x100000018
    assert u.unwrap(0x00000100) == 0x100000100


def test_unwrapper_u16() -> None:
    u = P.Unwrapper(16)
    vals = [65530, 65534, 2, 6, 10]
    assert [u.unwrap(v) for v in vals] == [65530, 65534, 65538, 65542, 65546]
