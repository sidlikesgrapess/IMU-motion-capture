"""Live Link Face stream: packet decoder (byte vectors), ingest, UDP listener, and blendshapes
reaching PoseFrame / MPOS / VMC with an Android-only rig (docs/notes/livelinkface.md)."""

from __future__ import annotations

import socket
import struct

import numpy as np
import pytest
from ingest_helpers import default_config
from outputs_helpers import default_skeleton
from solver_helpers import truth_calibration

from mocap import protocol as P
from mocap.ingest import FACE_MAX_AGE_US, Ingest, QueueSink
from mocap.io_phone import PhoneIO
from mocap.livelink import LLF_N_VALUES, decode_livelink_face
from mocap.logfmt import MclgRecord
from mocap.outputs.vmc import ADDR_BLEND_VAL, VmcEncoder, parse_bundle
from mocap.pipeline import Pipeline, replay_records
from mocap.sim import simulate

CFG = default_config()
ARKIT = P.ARKIT_BLENDSHAPES


def llf_packet(
    values: list[float] | None = None,
    device: bytes = b"$7A9B1C2D-0000-4000-8000-0123456789AB",
    subject: bytes = b"iPhone17",
    version: int = 6,
    count: int = LLF_N_VALUES,
) -> bytes:
    """Datagram laid out as in the cited sources: big endian, u8 version, u32-length strings,
    frame i32 / subframe f32 / fps i32 / denominator i32, u8 count, f32 values."""
    vals = values if values is not None else [0.0] * LLF_N_VALUES
    return (
        struct.pack(">B", version)
        + struct.pack(">I", len(device)) + device
        + struct.pack(">I", len(subject)) + subject
        + struct.pack(">ifii", 1234, 0.5, 60, 1)
        + struct.pack(">B", count)
        + struct.pack(f">{len(vals)}f", *vals)
    )  # fmt: skip


def vector(**by_app_index: float) -> list[float]:
    """61 values, set by *app* index (the order of the Live Link Face stream)."""
    v = [0.0] * LLF_N_VALUES
    for k, x in by_app_index.items():
        v[int(k[1:])] = x
    return v


# ---------------------------------------------------------------------------------- decoder
def test_decode_known_vector_and_arkit_reordering() -> None:
    # app indices: 0 EyeBlinkLeft, 7 EyeBlinkRight, 17 JawOpen, 23 MouthSmileLeft,
    # 41 BrowDownLeft, 51 TongueOut, 52..54 HeadYaw/Pitch/Roll
    data = llf_packet(vector(i0=0.25, i7=0.5, i17=0.75, i23=0.125, i41=1.0, i51=0.0625,
                             i52=-0.5, i53=0.25, i54=0.125))  # fmt: skip
    assert len(data) == 1 + 4 + 37 + 4 + 8 + 16 + 1 + 244
    pkt = decode_livelink_face(data)
    assert pkt.device_id.startswith("$7A9B") and pkt.subject == "iPhone17"
    assert pkt.blendshapes.shape == (52,) and pkt.blendshapes.dtype == np.float32
    got = dict(zip(ARKIT, pkt.blendshapes.tolist(), strict=True))
    assert got["eyeBlinkLeft"] == 0.25 and got["eyeBlinkRight"] == 0.5
    assert got["jawOpen"] == 0.75 and got["mouthSmileLeft"] == 0.125
    assert got["browDownLeft"] == 1.0 and got["tongueOut"] == 0.0625
    assert sum(v != 0.0 for v in got.values()) == 6
    assert pkt.head_rotation == (-0.5, 0.25, 0.125)


def test_decode_clips_and_sanitises() -> None:
    pkt = decode_livelink_face(llf_packet(vector(i17=1.7, i18=-0.3, i19=float("nan"))))
    got = dict(zip(ARKIT, pkt.blendshapes.tolist(), strict=True))
    assert got["jawOpen"] == 1.0 and got["mouthClose"] == 0.0 and got["mouthFunnel"] == 0.0


def test_decode_variable_length_strings() -> None:
    pkt = decode_livelink_face(llf_packet(device=b"", subject=b"A" * 40))
    assert pkt.device_id == "" and pkt.subject == "A" * 40


@pytest.mark.parametrize(
    "data",
    [
        b"",
        llf_packet(version=5),
        llf_packet(count=60, values=[0.0] * 60),
        llf_packet()[:-1],  # truncated
        llf_packet()[:20],
        b"\x06\xff\xff\xff\xff",  # absurd string length
    ],
)
def test_decode_rejects(data: bytes) -> None:
    with pytest.raises(P.ProtocolError):
        decode_livelink_face(data)


# ---------------------------------------------------------------------------------- ingest
def test_ingest_face_latest_and_stale() -> None:
    ing = Ingest(CFG)
    assert ing.face_blendshapes() is None
    ing.feed(P.SRC_FACE, 1_000_000, llf_packet(vector(i17=0.5)))
    assert ing.face_blendshapes()[ARKIT.index("jawOpen")] == 0.5  # type: ignore[index]
    ing.feed(P.SRC_FACE, 1_016_000, llf_packet(vector(i17=0.875)))
    assert ing.face_blendshapes()[ARKIT.index("jawOpen")] == 0.875  # type: ignore[index]
    ing.feed(P.SRC_FACE, 1_020_000, b"garbage")
    assert ing.counters.n_face == 2 and ing.counters.n_decode_errors == 1
    assert ing.face_blendshapes() is not None  # a bad packet does not replace the last frame
    ing.feed(P.SRC_EVENT, 1_016_000 + FACE_MAX_AGE_US + 1, b'{"event":"x"}')
    assert ing.face_blendshapes() is None


# ---------------------------------------------------------------------------------- UDP
def test_udp_listener_logs_face_datagrams() -> None:
    sink = QueueSink()
    io = PhoneIO(CFG.network, sink, bind_port=0, send_pings=False)
    assert io.face_port is not None
    io.start()
    pkt = llf_packet(vector(i17=0.5))
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.sendto(pkt, ("127.0.0.1", io.face_port))
        rec = sink.get(timeout=5.0)
    finally:
        io.stop()
    assert rec is not None and rec[0] == P.SRC_FACE and rec[2] == pkt


def test_face_listener_follows_enable_flag() -> None:
    cfg = CFG.with_overrides({"network": {"face": {"enabled": False}}})
    io = PhoneIO(cfg.network, QueueSink(), bind_port=0, send_pings=False)
    try:
        assert io.face_port is None and io.face_listener is None
    finally:
        io.stop()


# ------------------------------------------------------- end to end: Android chest phone only
@pytest.fixture(scope="module")
def android_only():
    return simulate(CFG, "static", "android", seed=1, with_calibration=False)


def test_face_only_iphone_reaches_poseframe_mpos_and_vmc(android_only) -> None:
    res = android_only
    assert {p.truth.device for p in res.phones} == {1}  # no HCAP from the iPhone
    t0, t1 = res.records[0].t_host_us, res.records[-1].t_host_us
    t_mid = (t0 + t1) // 2
    step = 16_667  # ~60 fps, host arrival time
    face = [
        MclgRecord(P.SRC_FACE, t, llf_packet(vector(i17=0.25 if t < t_mid else 0.75, i0=0.5)))
        for t in range(t0, t1, step)
    ]
    recs = sorted([*res.records, *face], key=lambda r: r.t_host_us)  # stable: log order
    cal = truth_calibration(res, CFG)
    # nothing before the first face packet, then the live values; the Android phone is the root
    pipe = Pipeline(CFG, cal)
    frames = list(replay_records(pipe, recs))
    assert frames and pipe.ingest.counters.n_face == len(face)
    assert pipe.ingest.phone_buffer(0) is None and pipe.ingest.phone_buffer(1) is not None
    with_bs = [f for f in frames if f.blendshapes is not None]
    assert len(with_bs) > 0.9 * len(frames)
    jaw, blink = ARKIT.index("jawOpen"), ARKIT.index("eyeBlinkLeft")
    first, last = with_bs[0], with_bs[-1]
    assert first.blendshapes is not None and last.blendshapes is not None
    assert first.blendshapes[jaw] == pytest.approx(0.25)
    assert last.blendshapes[jaw] == pytest.approx(0.75)
    assert last.blendshapes[blink] == pytest.approx(0.5)
    assert np.isfinite(last.root_pos).all() and last.root_pos[2] > 0.6
    # MPOS
    mpos = P.unpack_mpos(P.pack_mpos(P.mpos_from_pose(1, last)))
    assert mpos.blendshapes is not None
    np.testing.assert_allclose(mpos.blendshapes, last.blendshapes, atol=1e-6)
    # VMC
    msgs = parse_bundle(VmcEncoder(default_skeleton()).encode(last).dgram)
    names = [a[1][0] for a in msgs if a[0] == ADDR_BLEND_VAL]
    values = [a[1][1] for a in msgs if a[0] == ADDR_BLEND_VAL]
    assert names == list(ARKIT)
    np.testing.assert_allclose(values, last.blendshapes, atol=1e-6)
    # replay is bit-identical
    again = list(replay_records(Pipeline(CFG, cal), recs))
    assert [f.blendshapes is None for f in again] == [f.blendshapes is None for f in frames]
    for a, b in zip(again, frames, strict=True):
        if a.blendshapes is not None:
            np.testing.assert_array_equal(a.blendshapes, b.blendshapes)
