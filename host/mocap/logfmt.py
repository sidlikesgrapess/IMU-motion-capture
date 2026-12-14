"""``.mclg`` record/replay log files (SPEC section 5.7).

Layout (little endian)::

    header   16 B   'M','C','L','G', u16 version=1, u16 rsv, u64 t_start_host_us
    record   12 B   u8 source, u8 rsv, u16 len, u64 t_host_us (arrival)  + payload[len]

Sources (constants live in :mod:`mocap.protocol`): 0 receiver frame (COBS-decoded, CRC included),
1 HCAP datagram, 2 HPOG datagram, 3 event (UTF-8 JSON object with an ``"event"`` key),
4 phone source tag (JSON event ``{"event": "phone_addr", ...}``),
5 Live Link Face datagram (raw bytes of the iPhone face stream, ``docs/notes/livelinkface.md``).

Events are serialised canonically (sorted keys, compact separators) so that identical event
dictionaries always produce identical bytes -- "same log in -> bit-identical output" starts here.
A log whose tail was cut off (power loss, ``kill -9``) is read up to the last complete record and
``MclgReader.truncated`` is set.
"""

from __future__ import annotations

import json
import struct
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, BinaryIO

from .protocol import SRC_EVENT, SRC_HCAP, SRC_HPOG, SRC_PHONE_TAG, SRC_RX_FRAME

MAGIC: bytes = b"MCLG"
VERSION: int = 1
_HEADER = struct.Struct("<4sHHQ")
_RECORD = struct.Struct("<BBHQ")
HEADER_SIZE: int = _HEADER.size  # 16
RECORD_HEADER_SIZE: int = _RECORD.size  # 12
MAX_PAYLOAD: int = 0xFFFF
EVENT_SOURCES: frozenset[int] = frozenset({SRC_EVENT, SRC_PHONE_TAG})
_US_PER_NS: int = 1000


class LogFormatError(ValueError):
    """The file is not a valid ``.mclg`` log (bad magic/version, oversized payload, bad JSON)."""


def host_time_us() -> int:
    """Host arrival clock in microseconds (monotonic); use it for ``t_host_us`` when recording."""
    return time.monotonic_ns() // _US_PER_NS


def encode_event(event: Mapping[str, Any]) -> bytes:
    """Canonical UTF-8 JSON of an event dict (sorted keys, no whitespace)."""
    return json.dumps(event, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


@dataclass(frozen=True)
class MclgRecord:
    """One log record."""

    source: int
    t_host_us: int
    payload: bytes
    rsv: int = 0

    @property
    def event(self) -> dict[str, Any] | None:
        """Decoded JSON for event sources (3, 4); ``None`` for binary sources."""
        if self.source not in EVENT_SOURCES:
            return None
        try:
            obj = json.loads(self.payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LogFormatError(f"event record is not valid UTF-8 JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise LogFormatError("event record is not a JSON object")
        return obj


class MclgWriter:
    """Append records to a ``.mclg`` file.  Use as a context manager.

    ``dest`` is a path (created/truncated) or an already-open binary file object (not closed by
    :meth:`close` unless the writer opened it).  ``t_start_host_us`` defaults to the current
    :func:`host_time_us`; pass an explicit value for reproducible files.
    """

    def __init__(self, dest: str | Path | BinaryIO, t_start_host_us: int | None = None) -> None:
        if isinstance(dest, (str, Path)):
            path = Path(dest)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._fh: BinaryIO = path.open("wb")
            self._owns = True
        else:
            self._fh = dest
            self._owns = False
        self.t_start_host_us = host_time_us() if t_start_host_us is None else int(t_start_host_us)
        self.n_records = 0
        self._fh.write(_HEADER.pack(MAGIC, VERSION, 0, self.t_start_host_us))

    # -- raw ---------------------------------------------------------------------------------
    def write(self, source: int, t_host_us: int, payload: bytes) -> None:
        """Append one record."""
        payload = bytes(payload)
        if len(payload) > MAX_PAYLOAD:
            raise LogFormatError(f"payload too long ({len(payload)} > {MAX_PAYLOAD})")
        if not 0 <= source <= 0xFF:
            raise LogFormatError(f"bad source id {source}")
        self._fh.write(_RECORD.pack(source, 0, len(payload), int(t_host_us)))
        self._fh.write(payload)
        self.n_records += 1

    # -- typed helpers -------------------------------------------------------------------------
    def write_rx_frame(self, t_host_us: int, frame: bytes) -> None:
        """Source 0: a COBS-decoded receiver frame including its CRC."""
        self.write(SRC_RX_FRAME, t_host_us, frame)

    def write_hcap(self, t_host_us: int, datagram: bytes) -> None:
        """Source 1: a raw HCAP datagram."""
        self.write(SRC_HCAP, t_host_us, datagram)

    def write_hpog(self, t_host_us: int, datagram: bytes) -> None:
        """Source 2: a raw HPOG datagram."""
        self.write(SRC_HPOG, t_host_us, datagram)

    def write_event(self, t_host_us: int, event: Mapping[str, Any]) -> None:
        """Source 3: a JSON event; ``event`` must contain the key ``"event"``."""
        if "event" not in event:
            raise LogFormatError('event dict needs an "event" key')
        self.write(SRC_EVENT, t_host_us, encode_event(event))

    def write_phone_tag(self, t_host_us: int, tag: Mapping[str, Any]) -> None:
        """Source 4: phone source tag (``{"event": "phone_addr", ...}``)."""
        if "event" not in tag:
            raise LogFormatError('tag dict needs an "event" key')
        self.write(SRC_PHONE_TAG, t_host_us, encode_event(tag))

    # -- lifecycle -----------------------------------------------------------------------------
    def flush(self) -> None:
        """Flush buffered records to the OS."""
        self._fh.flush()

    def close(self) -> None:
        """Flush and (if owned) close the file; safe to call twice."""
        if self._fh.closed:
            return
        self._fh.flush()
        if self._owns:
            self._fh.close()

    def __enter__(self) -> MclgWriter:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class MclgReader:
    """Iterate the records of a ``.mclg`` log.

    Accepts a path, ``bytes`` or an open binary file.  Iteration stops quietly at a truncated tail
    and then ``truncated`` is True.  Header problems raise :class:`LogFormatError` at construction.
    """

    def __init__(self, source: str | Path | bytes | BinaryIO) -> None:
        if isinstance(source, (bytes, bytearray)):
            import io

            self._fh: BinaryIO = io.BytesIO(bytes(source))
            self._owns = True
        elif isinstance(source, (str, Path)):
            self._fh = Path(source).open("rb")  # noqa: SIM115 -- closed in close()
            self._owns = True
        else:
            self._fh = source
            self._owns = False
        head = self._fh.read(HEADER_SIZE)
        if len(head) < HEADER_SIZE:
            self.close()
            raise LogFormatError("file too short for an .mclg header")
        magic, version, _rsv, t_start = _HEADER.unpack(head)
        if magic != MAGIC:
            self.close()
            raise LogFormatError("bad magic, not an .mclg file")
        if version != VERSION:
            self.close()
            raise LogFormatError(f"unsupported .mclg version {version}")
        self.version: int = version
        self.t_start_host_us: int = t_start
        self.truncated: bool = False

    def __iter__(self) -> Iterator[MclgRecord]:
        while True:
            head = self._fh.read(RECORD_HEADER_SIZE)
            if not head:
                return
            if len(head) < RECORD_HEADER_SIZE:
                self.truncated = True
                return
            source, rsv, length, t_host = _RECORD.unpack(head)
            payload = self._fh.read(length)
            if len(payload) < length:
                self.truncated = True
                return
            yield MclgRecord(source, t_host, payload, rsv)

    def read_all(self) -> list[MclgRecord]:
        """Remaining records as a list."""
        return list(self)

    def close(self) -> None:
        """Close the underlying file if this reader opened it."""
        if self._owns and not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> MclgReader:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def iter_records(source: str | Path | bytes | BinaryIO) -> Iterator[MclgRecord]:
    """Yield all records of a log (closes the file when exhausted)."""
    with MclgReader(source) as reader:
        yield from reader


def read_log(source: str | Path | bytes | BinaryIO) -> tuple[int, list[MclgRecord]]:
    """Read a whole log: returns ``(t_start_host_us, records)``."""
    with MclgReader(source) as reader:
        return reader.t_start_host_us, reader.read_all()
