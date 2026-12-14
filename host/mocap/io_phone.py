"""Phone UDP I/O: HCAP listener and HPNG time-sync pinger on one socket (SPEC 5.5).

The host binds UDP ``hcap_port`` (39540) and

* receives HCAP v2 datagrams (296 B) and HPOG replies (24 B), stamps each with the injected
  ``clock`` immediately after ``recvfrom`` returns and hands it to the record sink as
  ``SRC_HCAP`` / ``SRC_HPOG`` -- exactly the records the log stores;
* sends HPNG (16 B) to every known phone at ``ping_port`` (39541): 5 Hz for the first
  ``initial_duration_s``, then ``ping_hz`` (``PingSchedule``).  Pings are sent **from the bound
  socket**, because iOS answers to the address and port the ping came from (docs/notes/ios.md).

The phone's address is learned from its HCAP / HPOG source and logged as an ``SRC_PHONE_TAG`` record
``{"event":"phone_addr","device":..,"addr":"ip:port"}`` whenever it is new or changed, so a replay
knows who was who.  The HPOG carries no device field; the host encodes the device byte in the top
byte of ``ping_seq`` (:func:`mocap.timesync.make_ping_seq`) and recovers it from the echo.  One
phone per device byte (documented limitation).

Everything with logic is pure and unit-tested without sockets: :func:`classify_datagram`,
:class:`PhoneRouter` and :class:`PingSchedule`.  The threads only move bytes.
"""

from __future__ import annotations

import socket
import threading
from collections.abc import Callable, Mapping

from .config import US_PER_S, NetworkConfig, PhoneSyncConfig, UdpConfig
from .ingest import RecordSink
from .logfmt import encode_event, host_time_us
from .protocol import (
    HCAP_MAGIC,
    HCAP_SIZE,
    HPNG_SIZE,
    HPOG_MAGIC,
    HPOG_SIZE,
    SRC_FACE,
    SRC_HCAP,
    SRC_HPOG,
    SRC_PHONE_TAG,
    Hpng,
    pack_hpng,
    unpack_hpog,
)
from .timesync import make_ping_seq, ping_seq_device

Clock = Callable[[], int]

MAGIC_SIZE: int = 4
HCAP_DEVICE_OFFSET: int = 5  #: magic[4], version, device, ...
MAX_DATAGRAM_BYTES: int = 2048  #: receive buffer of one ``recvfrom`` (HCAP is 296 B)
SOCKET_TIMEOUT_S: float = 0.1  #: wake-up period of the threads to notice ``stop``
MAX_WAIT_S: float = 0.1  #: the pinger never sleeps longer than this
JOIN_TIMEOUT_S: float = 2.0


def classify_datagram(data: bytes) -> int | None:
    """``SRC_HCAP`` / ``SRC_HPOG`` by size and magic, ``None`` for anything else."""
    if len(data) == HCAP_SIZE and data[:MAGIC_SIZE] == HCAP_MAGIC:
        return SRC_HCAP
    if len(data) == HPOG_SIZE and data[:MAGIC_SIZE] == HPOG_MAGIC:
        return SRC_HPOG
    return None


def datagram_device(data: bytes, source: int) -> int:
    """Device byte of a classified datagram (HCAP header byte, or HPOG ``ping_seq`` top byte)."""
    if source == SRC_HCAP:
        return data[HCAP_DEVICE_OFFSET]
    return ping_seq_device(unpack_hpog(data).ping_seq)


def format_addr(addr: tuple[str, int]) -> str:
    """``("1.2.3.4", 39540)`` -> ``"1.2.3.4:39540"``."""
    return f"{addr[0]}:{addr[1]}"


def addr_ip(addr: str) -> str:
    """Host part of an ``ip:port`` string."""
    return addr.rpartition(":")[0] or addr


class PhoneRouter:
    """Classify datagrams, forward them to the sink, track phone addresses (thread-safe)."""

    def __init__(self, sink: RecordSink, known_addrs: Mapping[int, str] | None = None) -> None:
        self._sink = sink
        self._lock = threading.Lock()
        self._addr: dict[int, str] = {}
        self._known: dict[int, str] = dict(known_addrs or {})
        self.n_hcap = 0
        self.n_hpog = 0
        self.n_ignored = 0

    def on_datagram(self, data: bytes, addr: tuple[str, int], t_host_us: int) -> int | None:
        """Handle one datagram; returns its record source or ``None`` if it was ignored."""
        source = classify_datagram(data)
        if source is None:
            self.n_ignored += 1
            return None
        device = datagram_device(data, source)
        text = format_addr(addr)
        with self._lock:
            changed = self._addr.get(device) != text
            self._addr[device] = text
        if changed:
            tag = {"event": "phone_addr", "device": device, "addr": text}
            self._sink(SRC_PHONE_TAG, t_host_us, encode_event(tag))
        if source == SRC_HCAP:
            self.n_hcap += 1
        else:
            self.n_hpog += 1
        self._sink(source, t_host_us, bytes(data))
        return source

    def targets(self) -> dict[int, str]:
        """Device -> ip to ping: configured addresses overridden by learned ones."""
        with self._lock:
            out = {d: addr_ip(a) for d, a in self._known.items()}
            out.update({d: addr_ip(a) for d, a in self._addr.items()})
        return out

    def addr_of(self, device: int) -> str | None:
        """Last ``ip:port`` the phone sent from (None if it has not sent anything yet)."""
        with self._lock:
            return self._addr.get(device)


class PingSchedule:
    """Pure HPNG timing: ``ping_hz_initial`` for ``initial_duration_s``, then ``ping_hz``."""

    def __init__(self, sync: PhoneSyncConfig, t_start_us: int) -> None:
        self._sync = sync
        self._t_start_us = int(t_start_us)
        self._initial_end_us = self._t_start_us + int(sync.initial_duration_s * US_PER_S)

    def period_us(self, t_us: int) -> int:
        """Ping period in effect at ``t_us``."""
        hz = self._sync.ping_hz_initial if t_us < self._initial_end_us else self._sync.ping_hz
        return round(US_PER_S / hz)

    def next_after(self, t_prev_us: int) -> int:
        """Time of the ping following one sent at ``t_prev_us``."""
        return int(t_prev_us) + self.period_us(t_prev_us)


def open_udp_socket(udp: UdpConfig, port: int | None = None) -> socket.socket:
    """Bind the shared UDP socket (``port=0`` for an ephemeral port, e.g. in tests)."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, udp.recv_buffer_bytes)
        if hasattr(socket, "SIO_UDP_CONNRESET"):  # Windows: ICMP unreachable must not kill recv
            sock.ioctl(socket.SIO_UDP_CONNRESET, False)  # type: ignore[attr-defined]
        sock.bind((udp.bind_address, udp.hcap_port if port is None else port))
        sock.settimeout(SOCKET_TIMEOUT_S)
    except OSError:
        sock.close()
        raise
    return sock


class UdpListener:
    """Thread: ``recvfrom`` -> stamp -> :class:`PhoneRouter`."""

    def __init__(self, sock: socket.socket, router: PhoneRouter, clock: Clock = host_time_us):
        self._sock = sock
        self._router = router
        self._clock = clock
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.n_datagrams = 0
        self.n_errors = 0

    def start(self) -> None:
        """Start the thread (idempotent)."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="udp-listener", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop and join."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(JOIN_TIMEOUT_S)
        self._thread = None

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                data, addr = self._sock.recvfrom(MAX_DATAGRAM_BYTES)
            except TimeoutError:
                continue
            except ConnectionResetError:  # Windows: ICMP port unreachable for an earlier send
                self.n_errors += 1
                continue
            except OSError:
                if self._stop.is_set():
                    break
                self.n_errors += 1
                self._stop.wait(SOCKET_TIMEOUT_S)
                continue
            t = self._clock()
            self.n_datagrams += 1
            try:
                self._router.on_datagram(data, addr, t)
            except Exception:  # the sink (e.g. disk full while logging) must not kill the thread
                self.n_errors += 1


class Pinger:
    """Thread: HPNG to every known phone on the :class:`PingSchedule`, from the shared socket."""

    def __init__(
        self,
        sock: socket.socket,
        sync: PhoneSyncConfig,
        router: PhoneRouter,
        ping_port: int,
        clock: Clock = host_time_us,
    ) -> None:
        self._sock = sock
        self._sync = sync
        self._router = router
        self._ping_port = ping_port
        self._clock = clock
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._schedules: dict[int, PingSchedule] = {}
        self._due: dict[int, int] = {}
        self._counter: dict[int, int] = {}
        self.n_sent = 0
        self.n_errors = 0

    def start(self) -> None:
        """Start the thread (idempotent)."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="udp-pinger", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop and join."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(JOIN_TIMEOUT_S)
        self._thread = None

    def send_ping(self, device: int, ip: str) -> int:
        """Send one HPNG now; returns its ``ping_seq``.  Stamped right before ``sendto``."""
        counter = self._counter.get(device, 0) + 1
        self._counter[device] = counter
        ping_seq = make_ping_seq(device, counter)
        t_us = self._clock()
        packet = pack_hpng(Hpng(ping_seq, t_us / US_PER_S))
        assert len(packet) == HPNG_SIZE
        self._sock.sendto(packet, (ip, self._ping_port))
        self.n_sent += 1
        return ping_seq

    def _run(self) -> None:
        while not self._stop.is_set():
            now = self._clock()
            for device, ip in self._router.targets().items():
                sched = self._schedules.get(device)
                if sched is None:
                    sched = self._schedules[device] = PingSchedule(self._sync, now)
                    self._due[device] = now
                if now >= self._due[device]:
                    try:
                        self.send_ping(device, ip)
                    except OSError:
                        self.n_errors += 1
                    self._due[device] = max(sched.next_after(self._due[device]), now + 1)
            wait_us = min((d - now for d in self._due.values()), default=US_PER_S)
            self._stop.wait(min(MAX_WAIT_S, max(0.0, wait_us / US_PER_S)))


class _FaceRouter:
    """Forwards every Live Link Face datagram (decoded and validated by ingest) as ``SRC_FACE``."""

    def __init__(self, sink: RecordSink) -> None:
        self._sink = sink

    def on_datagram(self, data: bytes, addr: tuple[str, int], t_host_us: int) -> None:
        self._sink(SRC_FACE, t_host_us, bytes(data))


class PhoneIO:
    """HCAP listener + pinger on one socket, and the Live Link Face listener on another.

    ``bind_port`` / ``ping_port`` override config (tests); with ``bind_port`` the face socket binds
    an ephemeral port, else ``network.face.port``.  The face listener exists only if
    ``network.face.enabled`` (``face_port`` is ``None`` otherwise).
    """

    def __init__(
        self,
        network: NetworkConfig,
        sink: RecordSink,
        clock: Clock = host_time_us,
        known_addrs: Mapping[int, str] | None = None,
        bind_port: int | None = None,
        ping_port: int | None = None,
        send_pings: bool = True,
    ) -> None:
        self.router = PhoneRouter(sink, known_addrs)
        self.sock = open_udp_socket(network.udp, bind_port)
        self.port: int = self.sock.getsockname()[1]
        self.listener = UdpListener(self.sock, self.router, clock)
        self.face_sock: socket.socket | None = None
        self.face_listener: UdpListener | None = None
        self.face_port: int | None = None
        if network.face.enabled:
            try:
                self.face_sock = open_udp_socket(
                    network.udp, 0 if bind_port is not None else network.face.port
                )
            except OSError:
                self.sock.close()
                raise
            self.face_port = self.face_sock.getsockname()[1]
            self.face_listener = UdpListener(self.face_sock, _FaceRouter(sink), clock)
        self.pinger = (
            Pinger(
                self.sock,
                network.phone_sync,
                self.router,
                network.udp.ping_port if ping_port is None else ping_port,
                clock,
            )
            if send_pings
            else None
        )

    def start(self) -> None:
        """Start the listener and, if enabled, the pinger."""
        self.listener.start()
        if self.face_listener is not None:
            self.face_listener.start()
        if self.pinger is not None:
            self.pinger.start()

    def stop(self) -> None:
        """Stop the threads and close the socket."""
        if self.pinger is not None:
            self.pinger.stop()
        self.listener.stop()
        self.sock.close()
        if self.face_listener is not None and self.face_sock is not None:
            self.face_listener.stop()
            self.face_sock.close()
