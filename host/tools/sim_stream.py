"""Live simulator stream (SPEC 9.10): serves a simulated session in real time.

* Receiver frames: a TCP server (default ``127.0.0.1:39570``) usable as a pyserial URL
  ``socket://127.0.0.1:39570``; every connected client gets the COBS-framed byte stream
  (``0x00`` delimited) exactly as the receiver writes it to its UART.
* Phones: HCAP datagrams are sent to the host's HCAP port (default ``127.0.0.1:39540``) from one
  UDP socket per phone; each phone socket is bound to its own port and also answers HPNG pings
  (``'HPNG'`` -> ``'HPOG'`` with the simulated phone clock).  Pings sent by the host to the default
  phone port (39541) may arrive at any phone socket; the reply is sent from the socket of the phone
  named by the ``device`` byte in ``ping_seq`` (``device << 24 | counter``), with that phone's
  clock, so the host keeps each phone's address stable.
* Precomputed HPOG records of the simulation are **not** sent live; replies are generated on
  demand from real pings.  Events (``calib_pose``) are printed, not sent (a live operator marks
  calibration windows in the host UI).

Usage::

    python tools/sim_stream.py --motion dance --phones android,ios --seed 1 [--loop] [--speed 1]
"""

from __future__ import annotations

import argparse
import socket
import sys
import threading
import time
from collections.abc import Callable, Sequence

from mocap import protocol as P  # noqa: N812
from mocap.config import US_PER_S, Config
from mocap.sim import MOTIONS, iter_realtime, load_sim_params, parse_phones, simulate
from mocap.sim.session import SimResult
from mocap.timesync import ping_seq_device

DEFAULT_TCP_PORT: int = 39570
SOCKET_TIMEOUT_S: float = 0.2
UDP_RECV_BYTES: int = 2048


class SerialServer:
    """TCP server broadcasting bytes to all connected clients."""

    def __init__(self, host: str, port: int) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((host, port))
        self.sock.listen()
        self.sock.settimeout(SOCKET_TIMEOUT_S)
        self.clients: list[socket.socket] = []
        self.lock = threading.Lock()
        self.running = True
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        while self.running:
            try:
                c, addr = self.sock.accept()
            except (TimeoutError, OSError):
                continue
            c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            print(f"serial client connected: {addr}")
            with self.lock:
                self.clients.append(c)

    def send(self, data: bytes) -> None:
        with self.lock:
            dead = []
            for c in self.clients:
                try:
                    c.sendall(data)
                except OSError:
                    dead.append(c)
            for c in dead:
                self.clients.remove(c)

    def close(self) -> None:
        self.running = False
        self.sock.close()
        with self.lock:
            for c in self.clients:
                c.close()


class PhoneSocket:
    """One simulated phone: sends HCAP, answers HPNG with HPOG using the simulated clock."""

    def __init__(
        self,
        device: int,
        bind: tuple[str, int],
        clocks: dict[int, Callable[[float], float]],
        peers: dict[int, PhoneSocket] | None = None,
    ) -> None:
        self.device = device
        self.clocks = clocks  # device -> (host time µs -> phone clock s)
        self.peers = peers if peers is not None else {}  # device -> socket, shared by all phones
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(bind)
        self.sock.settimeout(SOCKET_TIMEOUT_S)
        self.running = True
        # sim host time = wall monotonic µs * speed + offset; None until a session plays (no replies
        # then: an unaligned clock would feed the host a bogus offset and force a re-lock)
        self.sim_offset_us: float | None = None
        self.sim_speed = 1.0
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self) -> None:
        while self.running:
            try:
                data, addr = self.sock.recvfrom(UDP_RECV_BYTES)
            except (TimeoutError, OSError):
                continue
            try:
                ping = P.unpack_hpng(data)
            except P.ProtocolError:
                continue
            offset = self.sim_offset_us
            if offset is None:
                continue
            t_sim = time.monotonic_ns() / 1000.0 * self.sim_speed + offset
            target = ping_seq_device(ping.ping_seq)
            clock = self.clocks.get(target, self.clocks[self.device])
            reply = P.Hpog(ping.ping_seq, ping.t_host_s, clock(t_sim))
            # answer from the socket of the phone named in ping_seq, so the host sees its address
            sender = self.peers.get(target, self)
            sender.sock.sendto(P.pack_hpog(reply), addr)

    def start_playback(self, t_first_us: float, speed: float) -> None:
        """Sim time ``t_first_us`` is now; it then advances ``speed`` x real time."""
        self.sim_speed = speed
        self.sim_offset_us = t_first_us - time.monotonic_ns() / 1000.0 * speed

    def close(self) -> None:
        self.running = False
        self.sock.close()


def stream_once(
    res: SimResult,
    server: SerialServer,
    phones: dict[int, PhoneSocket],
    hcap_addr: tuple[str, int],
    speed: float,
) -> None:
    """Play one session in real time."""
    t_first = res.records[0].t_host_us
    for ph in phones.values():
        ph.start_playback(t_first, speed)
    for _, rec in iter_realtime(res.records, speed=speed):
        if rec.source == P.SRC_RX_FRAME:
            server.send(P.cobs_frame(rec.payload))
        elif rec.source == P.SRC_HCAP:
            dev = rec.payload[5]
            ph = phones.get(dev)
            if ph is not None:
                ph.sock.sendto(rec.payload, hcap_addr)
        elif rec.source == P.SRC_EVENT:
            print(f"event @ {(rec.t_host_us - t_first) / US_PER_S:7.2f} s: {rec.payload.decode()}")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--motion", choices=MOTIONS, default="dance")
    ap.add_argument("--phones", default="android,ios")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--near-wrap", type=float, default=None)
    ap.add_argument("--tcp-host", default="127.0.0.1")
    ap.add_argument("--tcp-port", type=int, default=DEFAULT_TCP_PORT)
    ap.add_argument("--udp-host", default="127.0.0.1", help="host running the pipeline")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--loop", action="store_true", help="repeat the session forever")
    ap.add_argument(
        "--wait-client", action="store_true", help="start only after a serial client connects"
    )
    args = ap.parse_args(argv)
    cfg = Config.load()
    res = simulate(
        cfg,
        args.motion,
        parse_phones(args.phones),
        args.seed,
        load_sim_params(clean=args.clean),
        clean=args.clean,
        near_wrap_s=args.near_wrap,
    )
    print(f"simulated {args.motion}: {res.meta['duration_s']:.1f} s, {len(res.records)} records")
    server = SerialServer(args.tcp_host, args.tcp_port)
    print(f"serial: socket://{args.tcp_host}:{args.tcp_port}")
    hcap_addr = (args.udp_host, cfg.network.udp.hcap_port)
    phones: dict[int, PhoneSocket] = {}
    clocks: dict[int, Callable[[float], float]] = {}
    for out in res.phones:
        clock = res.phone_clock(out.truth.device)
        assert clock is not None
        clocks[out.truth.device] = clock
    for k, out in enumerate(res.phones):
        dev = out.truth.device
        port = cfg.network.udp.ping_port + k  # first phone on the default ping port
        phones[dev] = PhoneSocket(dev, ("0.0.0.0", port), clocks, peers=phones)
        print(f"phone {out.truth.name} (device {dev}): HCAP -> {hcap_addr}, pings on UDP :{port}")
    try:
        while True:
            if args.wait_client:
                while not server.clients:
                    time.sleep(SOCKET_TIMEOUT_S)
            stream_once(res, server, phones, hcap_addr, args.speed)
            if not args.loop:
                break
    except KeyboardInterrupt:
        pass
    finally:
        server.close()
        for ph in phones.values():
            ph.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
