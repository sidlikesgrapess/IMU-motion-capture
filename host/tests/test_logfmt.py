"""Tests for mocap.logfmt (.mclg writer/reader)."""

from __future__ import annotations

import io
import struct
from pathlib import Path

import pytest

from mocap import logfmt, protocol


def _sample_log(path: Path) -> list[tuple[int, int, bytes]]:
    frame = protocol.pack_time_frame(protocol.TimeFrame(1, 2))
    recs = [
        (protocol.SRC_RX_FRAME, 1000, frame),
        (protocol.SRC_HCAP, 1500, b"H" * 296),
        (protocol.SRC_HPOG, 1600, b"P" * 24),
        (protocol.SRC_EVENT, 2000, logfmt.encode_event({"event": "calib_pose", "pose": "N"})),
        (protocol.SRC_PHONE_TAG, 2100, logfmt.encode_event({"event": "phone_addr", "device": 1})),
        (protocol.SRC_RX_FRAME, 2**40, b""),
    ]
    with logfmt.MclgWriter(path, t_start_host_us=77) as w:
        for s, t, p in recs:
            w.write(s, t, p)
        assert w.n_records == len(recs)
    return recs


def test_constants() -> None:
    assert logfmt.HEADER_SIZE == 16
    assert logfmt.RECORD_HEADER_SIZE == 12


def test_roundtrip_and_byte_layout(tmp_path: Path) -> None:
    p = tmp_path / "sub" / "a.mclg"
    recs = _sample_log(p)
    raw = p.read_bytes()
    assert raw[:4] == b"MCLG"
    assert struct.unpack_from("<HHQ", raw, 4) == (1, 0, 77)
    assert raw[16:28] == struct.pack("<BBHQ", 0, 0, len(recs[0][2]), 1000)
    t_start, got = logfmt.read_log(p)
    assert t_start == 77
    assert [(r.source, r.t_host_us, r.payload) for r in got] == recs
    assert got[0].event is None
    assert got[3].event == {"event": "calib_pose", "pose": "N"}
    assert got[4].event == {"event": "phone_addr", "device": 1}
    assert [r.source for r in logfmt.iter_records(raw)] == [r.source for r in got]
    w = logfmt.MclgWriter(tmp_path / "b.mclg", 0)
    w.close()
    w.close()  # closing an owned file twice is harmless


def test_typed_writers_and_canonical_json() -> None:
    buf = io.BytesIO()
    w = logfmt.MclgWriter(buf, t_start_host_us=5)
    w.write_rx_frame(1, b"\x01")
    w.write_hcap(2, b"\x02")
    w.write_hpog(3, b"\x03")
    w.write_event(4, {"b": 1, "event": "x", "a": [1, 2]})
    w.write_phone_tag(5, {"event": "phone_addr", "ip": "1.2.3.4"})
    w.flush()
    w.close()
    w.close()  # idempotent
    assert not buf.closed  # caller-owned file is left open
    recs = logfmt.read_log(buf.getvalue())[1]
    assert [r.source for r in recs] == [0, 1, 2, 3, 4]
    assert recs[3].payload == b'{"a":[1,2],"b":1,"event":"x"}'
    with pytest.raises(logfmt.LogFormatError, match="event"):
        w.write_event(1, {"x": 1})
    with pytest.raises(logfmt.LogFormatError, match="event"):
        w.write_phone_tag(1, {"x": 1})


def test_default_t_start_uses_host_clock() -> None:
    buf = io.BytesIO()
    before = logfmt.host_time_us()
    w = logfmt.MclgWriter(buf)
    assert w.t_start_host_us >= before


def test_writer_limits() -> None:
    w = logfmt.MclgWriter(io.BytesIO(), 0)
    with pytest.raises(logfmt.LogFormatError, match="too long"):
        w.write(0, 0, b"x" * 70000)
    with pytest.raises(logfmt.LogFormatError, match="source"):
        w.write(300, 0, b"")
    w.write(0, 0, b"x" * 65535)  # exactly the maximum is fine


def test_deterministic_bytes(tmp_path: Path) -> None:
    _sample_log(tmp_path / "1.mclg")
    _sample_log(tmp_path / "2.mclg")
    assert (tmp_path / "1.mclg").read_bytes() == (tmp_path / "2.mclg").read_bytes()


def test_truncated_tail_is_tolerated(tmp_path: Path) -> None:
    p = tmp_path / "t.mclg"
    recs = _sample_log(p)
    raw = p.read_bytes()
    # cut inside the payload of the HCAP record (record index 1)
    cut_payload = 16 + 12 + len(recs[0][2]) + 12 + 100
    with logfmt.MclgReader(raw[:cut_payload]) as r:
        assert len(r.read_all()) == 1 and r.truncated
    # the final record has an empty payload: cutting its header partially
    with logfmt.MclgReader(raw[:-3]) as r:
        assert len(r.read_all()) == len(recs) - 1 and r.truncated
    # cutting exactly at the end of record 3 is clean
    end3 = 16 + sum(12 + len(x[2]) for x in recs[:3])
    with logfmt.MclgReader(raw[:end3]) as r:
        assert len(r.read_all()) == 3 and not r.truncated
    # header only
    with logfmt.MclgReader(raw[:16]) as r:
        assert r.read_all() == [] and not r.truncated


def test_header_errors(tmp_path: Path) -> None:
    with pytest.raises(logfmt.LogFormatError, match="too short"):
        logfmt.MclgReader(b"MCL")
    with pytest.raises(logfmt.LogFormatError, match="magic"):
        logfmt.MclgReader(b"XXXX" + bytes(12))
    with pytest.raises(logfmt.LogFormatError, match="version"):
        logfmt.MclgReader(b"MCLG" + struct.pack("<HHQ", 2, 0, 0))
    p = tmp_path / "bad.mclg"
    p.write_bytes(b"nope")
    with pytest.raises(logfmt.LogFormatError):
        logfmt.MclgReader(p)


def test_bad_event_payload() -> None:
    bad_json = logfmt.MclgRecord(protocol.SRC_EVENT, 0, b"{not json")
    with pytest.raises(logfmt.LogFormatError, match="JSON"):
        _ = bad_json.event
    bad_utf = logfmt.MclgRecord(protocol.SRC_EVENT, 0, b"\xff\xfe")
    with pytest.raises(logfmt.LogFormatError, match="JSON"):
        _ = bad_utf.event
    not_obj = logfmt.MclgRecord(protocol.SRC_PHONE_TAG, 0, b"[1,2]")
    with pytest.raises(logfmt.LogFormatError, match="object"):
        _ = not_obj.event


def test_reader_on_open_file_leaves_it_open(tmp_path: Path) -> None:
    p = tmp_path / "o.mclg"
    _sample_log(p)
    with p.open("rb") as fh:
        with logfmt.MclgReader(fh) as r:
            assert r.version == 1 and r.t_start_host_us == 77
            assert len(r.read_all()) == 6
        assert not fh.closed
