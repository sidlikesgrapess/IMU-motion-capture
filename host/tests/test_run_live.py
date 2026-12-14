"""tools/run_live.py against the live simulator stream (socket:// serial + UDP phones)."""

from __future__ import annotations

import importlib.util
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import yaml
from solver_helpers import truth_calibration

from mocap.config import Config
from mocap.logfmt import iter_records
from mocap.outputs.posestream import PoseStreamReceiver
from mocap.protocol import SRC_EVENT, MposFrame
from mocap.recorder import MarkSpec
from mocap.sim import load_truth

TOOLS = Path(__file__).resolve().parents[1] / "tools"
RUN_S = 8.0  # the jump session lasts 9.3 s
LOCAL = "127.0.0.1"


def _load_tool(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def run_live() -> ModuleType:
    return _load_tool("run_live")


class _Collector(threading.Thread):
    """Drains an MPOS receiver, keeping every frame and its arrival time."""

    def __init__(self, rx: PoseStreamReceiver) -> None:
        super().__init__(daemon=True)
        self.rx = rx
        self.stop_flag = threading.Event()
        self.frames: list[MposFrame] = []
        self.t_arrive: list[float] = []

    def run(self) -> None:
        # poll() keeps only the newest frame of a drain; this loop is much faster than the 10 ms
        # frame period, except after a stall (catch-up ticks come as a burst): those frames are
        # counted by the receiver (``received``, ``lost``) but not kept here.
        while not self.stop_flag.is_set():
            f = self.rx.wait(0.05)
            if f is not None:
                self.frames.append(f)
                self.t_arrive.append(time.monotonic())


def _free_udp_ports(n: int) -> int:
    """First of ``n`` consecutive free UDP ports on localhost (best effort)."""
    for _ in range(50):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.bind((LOCAL, 0))
            base = s.getsockname()[1]
        socks = []
        try:
            for k in range(n):
                t = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                socks.append(t)
                t.bind((LOCAL, base + k))
        except OSError:
            continue
        finally:
            for t in socks:
                t.close()
        return base
    raise RuntimeError("no free UDP ports")


def _free_tcp_port() -> int:
    with socket.socket() as s:
        s.bind((LOCAL, 0))
        return int(s.getsockname()[1])


# The simulator runs in its own process (as in real use: a GIL shared with it would starve the
# 100 Hz loop); without the calibration prelude, so the ground-truth calibration applies from t=0.
_SIM_DRIVER = """
import sys
sys.path.insert(0, {tools!r})
import sim_stream
from mocap.sim.session import write_truth
_simulate = sim_stream.simulate
def simulate(*a, **k):
    res = _simulate(*a, with_calibration=False, **k)
    write_truth(res, {truth!r})
    return res
sim_stream.simulate = simulate
sys.exit(sim_stream.main(sys.argv[1:]))
"""


def test_run_live_against_sim_stream(run_live, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    # --- a private config: own UDP / MPOS ports, so nothing else on the machine interferes
    cfg_dir = tmp_path / "config"
    shutil.copytree(Config.load().config_dir, cfg_dir)
    hcap_port = _free_udp_ports(1)
    ping_port = _free_udp_ports(2)
    net_path = cfg_dir / "network.yaml"
    net = yaml.safe_load(net_path.read_text(encoding="utf-8"))
    net["udp"].update(hcap_port=hcap_port, ping_port=ping_port, bind_address=LOCAL)
    with PoseStreamReceiver(LOCAL, 0) as rx:
        net["mpos"].update(host=LOCAL, port=rx.port, rate_hz=100, enabled=True)
        net_path.write_text(yaml.safe_dump(net), encoding="utf-8")
        cfg = Config.load(cfg_dir)
        tcp_port = _free_tcp_port()
        truth_path = tmp_path / "truth.npz"
        env = {**os.environ, "MOCAP_CONFIG_DIR": str(cfg_dir), "PYTHONUNBUFFERED": "1"}
        sim = subprocess.Popen(
            [
                sys.executable, "-c",
                _SIM_DRIVER.format(tools=str(TOOLS), truth=str(truth_path)),
                "--motion", "jump", "--phones", "android,ios", "--seed", "3",
                "--tcp-port", str(tcp_port), "--udp-host", LOCAL, "--wait-client",
            ],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
        )  # fmt: skip
        out_lines: list[str] = []
        ready = threading.Event()

        def read_out() -> None:
            assert sim.stdout is not None
            for line in sim.stdout:
                out_lines.append(line.rstrip())
                if sum("pings on UDP" in x for x in out_lines) >= 2:
                    ready.set()

        threading.Thread(target=read_out, daemon=True).start()
        coll = _Collector(rx)
        status: list[str] = []
        sess = None
        try:
            assert ready.wait(240.0), f"simulator did not start: {out_lines[-5:]}"
            calib = truth_calibration(SimpleNamespace(truth=load_truth(truth_path)), cfg)  # type: ignore[arg-type]
            log_path = tmp_path / "live.mclg"
            sess = run_live.LiveSession(
                cfg, calib, serial_target=f"socket://{LOCAL}:{tcp_port}", record_path=log_path
            )
            coll.start()
            sess.start()  # the simulator starts streaming when this client connects
            sess.run(RUN_S, on_status=status.append)
        finally:
            coll.stop_flag.set()
            coll.join(2.0)
            if sess is not None:
                sess.stop()
            sim.kill()
            sim.wait(10.0)

    last = status[-1] if status else ""
    frames, ta = coll.frames, np.asarray(coll.t_arrive)
    n_rx = rx.stats.received
    assert n_rx > 0.8 * RUN_S * 100, f"only {n_rx} MPOS frames in {RUN_S} s; {last}"
    assert rx.stats.lost <= 0.02 * n_rx and rx.stats.bad == 0  # loopback: nothing is lost
    # --- rate: frames come out at ~100 Hz and regularly
    seq = np.asarray([f.seq for f in frames])
    assert (np.diff(seq) >= 1).all()
    rate = (n_rx - 1) / (ta[-1] - ta[0])
    assert 90.0 <= rate <= 110.0, f"MPOS rate {rate:.1f} Hz; {last}"
    t_us = np.asarray([f.t_us for f in frames], dtype=np.float64)
    assert abs(np.median(np.diff(t_us)) - 10_000) < 100
    assert sess.n_skipped_ticks <= 5 and sess.n_errors == 0, last
    # --- content: finite, unit quaternions, a person standing near the origin
    root = np.stack([f.root_pos for f in frames]).astype(np.float64)
    quats = np.stack([f.seg_quat for f in frames]).astype(np.float64)
    assert np.isfinite(root).all() and np.isfinite(quats).all()
    assert np.allclose(np.linalg.norm(quats, axis=-1), 1.0, atol=1e-3)
    late = slice(len(frames) // 2, None)  # after the start-up transients
    assert ((root[late, 2] > 0.6) & (root[late, 2] < 1.3)).all(), root[late, 2]
    assert np.abs(root[late, :2]).max() < 5.0
    # the log written alongside is complete (replayable with tools/replay.py)
    recs = list(iter_records(log_path))
    assert len(recs) == sess.n_records > 1000
    assert "calib 1" in last, last


def test_run_live_marks_reach_pipeline_and_log(run_live, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    """A mark becomes a calib_pose event in both the pipeline and the log (fake clock/sleep)."""
    now = [1_000_000_000]

    def clock() -> int:
        return now[0]

    def sleep(s: float) -> None:
        now[0] += round(s * 1e6)

    cfg = Config.load()
    log = tmp_path / "m.mclg"
    sess = run_live.LiveSession(
        cfg,
        use_serial=False,
        use_phones=False,
        record_path=log,
        clock=clock,
        sleep=sleep,
    )
    sess.start()
    ev = sess.capture(MarkSpec("n", "N", 2.0), countdown_s=2.0)
    assert ev is not None and ev["pose"] == "N"
    assert ev["t1_us"] - ev["t0_us"] == pytest.approx(2.0e6, abs=1e5)
    sess._pump()
    assert sess.pipe.event_counts.get("calib_pose") == 1
    sess.stop()
    events = [r for r in iter_records(log) if r.source == SRC_EVENT]
    assert len(events) == 1 and b"calib_pose" in events[0].payload


def test_run_live_cli_smoke(run_live, tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    rc = run_live.main(
        [
            "--no-serial",
            "--no-phones",
            "--no-mpos",
            "--duration",
            "0.3",
            "--quiet",
            "--record",
            str(tmp_path / "x.mclg"),
        ]
    )
    assert rc == 0
    assert "done:" in capsys.readouterr().out
    assert run_live.main(["--auto-mark", "zz@1", "--no-serial", "--duration", "0.1"]) == 2
