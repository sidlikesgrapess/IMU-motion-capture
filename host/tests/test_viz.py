"""Tests of tools/viz.py: view model, sources, offline rendering and the CLI (Agg, no window)."""

from __future__ import annotations

import importlib.util
import math
import sys
import time
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from outputs_helpers import default_config, default_skeleton, make_pose, truth_frames

from mocap import protocol as P
from mocap.outputs.posestream import PoseStreamSender
from mocap.types import N_SEG

pytest.importorskip("matplotlib")

VIZ_PATH = Path(__file__).resolve().parents[1] / "tools" / "viz.py"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
GIF_SIGNATURES = (b"GIF87a", b"GIF89a")
N_FRAMES = 60
FRAME_STRIDE = 3
TRAIL_S = 5.0
RADIUS_M = 1.5
RECEIVE_TIMEOUT_S = 2.0


def load_viz() -> ModuleType:
    spec = importlib.util.spec_from_file_location("viz_tool", VIZ_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


viz = load_viz()


def walk_view_frames(n: int = N_FRAMES) -> list:
    poses = truth_frames("walk", n * FRAME_STRIDE, 100)[::FRAME_STRIDE]
    return [viz.view_frame_from_pose(p) for p in poses]


def make_view(title: str = "test"):
    fig = viz.make_offscreen_figure()
    return fig, viz.StickFigureView(
        fig, default_skeleton(), trail_s=TRAIL_S, view_radius_m=RADIUS_M, title=title
    )


def test_view_frame_from_pose_and_mpos() -> None:
    pose = make_pose()
    vf = viz.view_frame_from_pose(pose)
    assert vf.valid.all() and vf.seg_quat.shape == (N_SEG, 4)
    mp = viz.view_frame_from_mpos(P.mpos_from_pose(7, pose))
    np.testing.assert_allclose(mp.root_pos, pose.root_pos, atol=1e-5)
    assert mp.valid.all()


def test_points_match_forward_kinematics() -> None:
    _, view = make_view()
    pose = truth_frames("walk", 1, 100)[0]
    pts = view.points(viz.view_frame_from_pose(pose))
    expected = default_skeleton().fk(pose.root_pos, pose.seg_quat, pose.valid)
    np.testing.assert_allclose(pts, expected)


def test_projection_handedness_subject_left_is_screen_right() -> None:
    """The camera is on the -Y side facing the subject: +X (the subject's left) is on the right,
    +Z is up and farther points (+Y) appear higher."""
    _, view = make_view()
    uv = view._project(
        np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=float), 0.0, 0.0
    )
    assert uv[1, 0] > uv[0, 0]
    assert uv[2, 1] > uv[0, 1] and uv[2, 0] == pytest.approx(uv[0, 0])
    assert uv[3, 1] > uv[0, 1] and uv[3, 0] == pytest.approx(uv[0, 0])
    # centring on the root cancels its horizontal position
    shifted = view._project(np.array([[3.0, 4.0, 0.0]]), 3.0, 4.0)
    np.testing.assert_allclose(shifted, [[0.0, 0.0]], atol=1e-12)


def test_show_updates_artists_and_contact_colours() -> None:
    _, view = make_view()
    frame = walk_view_frames(1)[0]
    frame.contacts = np.array([1.0, 0.0])
    view.show(frame)
    assert view.n_shown == 1
    on, off = view._contact_marks
    assert on.get_markerfacecolor() == viz.COLOR_CONTACT
    assert off.get_markerfacecolor() == viz.COLOR_AIR
    n_bones = sum(len(s) for s in view._segments.values())
    drawn = sum(len(line.get_xdata()) for line in view._side_lines.values())
    assert drawn == 3 * n_bones  # (start, end, NaN separator) per bone
    assert len(view._joints.get_xdata()) == len(view.points(frame))


def test_trail_is_limited_to_trail_seconds_and_resets_on_time_reversal() -> None:
    _, view = make_view()
    frames = walk_view_frames(N_FRAMES)
    for f in frames:
        view.observe(f)
    span_us = frames[-1].t_us - frames[0].t_us
    assert span_us < TRAIL_S * viz.US_PER_S  # the whole walk fits: nothing dropped
    assert len(view._trail) == len(frames)
    late = viz.ViewFrame(
        t_us=frames[-1].t_us + int(2 * TRAIL_S * viz.US_PER_S),
        root_pos=frames[-1].root_pos,
        seg_quat=frames[-1].seg_quat,
        contacts=frames[-1].contacts,
        valid=frames[-1].valid,
    )
    view.observe(late)
    assert len(view._trail) == 1  # everything older than trail_s dropped
    view.observe(frames[0])  # time went backwards (log loop / restart)
    assert len(view._trail) == 1


def test_panel_text_has_stats_and_counts_the_rest() -> None:
    frame = walk_view_frames(1)[0]
    frame.stats = {"n_valid": 15.0, "latency_ms": 12.3456, "some_unlisted_stat": 1.0}
    frame.info = {"source": "unit"}
    text = viz.StickFigureView.panel_text(frame, {"packets/s": "100.0"}, "title")
    assert text.splitlines()[0] == "title"
    for needle in (
        "n_valid",
        "15",
        "latency_ms",
        "12.35",
        "packets/s",
        "source",
        "(+1 more stats)",
    ):
        assert needle in text
    assert "some_unlisted_stat" not in text


def test_pump_draws_latest_frame_and_reports_finish() -> None:
    _, view = make_view()

    class Burst(viz.FrameSource):
        name = "burst"

        def __init__(self, batches: list[list]) -> None:
            self.batches = batches

        def poll(self) -> list:
            out = self.batches.pop(0) if self.batches else []
            self.finished = not self.batches
            return out

        def info(self) -> dict[str, str]:
            return {"k": "v"}

    fr = walk_view_frames(3)
    src = Burst([fr, []])
    assert viz.pump(src, view) is True
    assert view.n_shown == 1 and len(view._trail) == 3  # older frames only feed the trail
    assert "k" in view._text.get_text()
    assert viz.pump(src, view) is False
    assert view.n_shown == 1  # an empty poll draws nothing
    # panel=False keeps the previous panel text
    before = view._text.get_text()
    src2 = Burst([walk_view_frames(1)])
    viz.pump(src2, view, panel=False)
    assert view._text.get_text() == before and view.n_shown == 2


def test_replay_source_releases_frames_in_real_time() -> None:
    poses = truth_frames("walk", 30, 100)
    span_s = (poses[-1].t_us - poses[0].t_us) / viz.US_PER_S
    src = viz.ReplaySource(iter(poses), "r", speed=20.0)
    first = src.poll()
    assert len(first) >= 1 and not src.finished
    seen = len(first)
    deadline = time.monotonic() + span_s / 20.0 + 1.0
    while not src.finished and time.monotonic() < deadline:
        seen += len(src.poll())
        time.sleep(0.002)
    assert src.finished and seen == len(poses)
    assert src.poll() == []
    with pytest.raises(ValueError):
        viz.ReplaySource(iter([]), "bad", speed=0.0)
    assert viz.ReplaySource(iter([]), "empty").finished


def test_stream_source_receives_mpos_packets() -> None:
    src = viz.StreamSource("127.0.0.1", 0)
    try:
        assert src.info()["stream"] == "waiting for packets"
        poses = truth_frames("walk", 5, 100)
        with PoseStreamSender("127.0.0.1", src.receiver.port) as tx:
            for pose in poses:
                assert tx.send(pose)
        got: list = []
        deadline = time.monotonic() + RECEIVE_TIMEOUT_S
        while not got and time.monotonic() < deadline:
            got = src.poll()
            time.sleep(0.005)
        assert len(got) == 1  # latest-frame semantics
        np.testing.assert_allclose(got[0].root_pos, poses[-1].root_pos, atol=1e-5)
        info = src.info()
        assert info["stream"] == "live" and int(info["received"]) == len(poses)
        _, view = make_view()
        viz.pump(src, view)  # nothing new: no crash
    finally:
        src.close()


def test_parse_udp() -> None:
    assert viz.parse_udp("39560") == (P.MPOS_DEFAULT_HOST, 39560)
    assert viz.parse_udp("0.0.0.0:1234") == ("0.0.0.0", 1234)
    assert viz.parse_udp(":99") == (P.MPOS_DEFAULT_HOST, 99)
    import argparse

    with pytest.raises(argparse.ArgumentTypeError):
        viz.parse_udp("host:port")


def test_render_png_is_a_png_with_content(tmp_path: Path) -> None:
    out = viz.render_frames(
        walk_view_frames(),
        tmp_path / "sub" / "walk.png",
        default_skeleton(),
        trail_s=TRAIL_S,
        view_radius_m=RADIUS_M,
        title="smoke",
    )
    data = out.read_bytes()
    assert data.startswith(PNG_SIGNATURE) and len(data) > 5_000
    from matplotlib.image import imread

    img = imread(out)
    assert img.shape[0] > 100 and img.shape[1] > 100
    assert np.ptp(img[..., :3]) > 0.5  # not a blank canvas


def test_render_gif_has_several_frames(tmp_path: Path) -> None:
    from PIL import Image

    frames = walk_view_frames()
    out = viz.render_frames(
        frames,
        tmp_path / "walk.gif",
        default_skeleton(),
        trail_s=TRAIL_S,
        view_radius_m=RADIUS_M,
        fps=10.0,
    )
    assert out.read_bytes()[:6] in GIF_SIGNATURES
    with Image.open(out) as im:
        assert im.n_frames >= 2
        assert im.size[0] > 100


def test_render_rejects_bad_requests(tmp_path: Path) -> None:
    sk = default_skeleton()
    with pytest.raises(ValueError, match="supports"):
        viz.render_frames(
            walk_view_frames(2), tmp_path / "x.jpg", sk, trail_s=1.0, view_radius_m=RADIUS_M
        )
    with pytest.raises(ValueError, match="no frames"):
        viz.render_frames([], tmp_path / "x.png", sk, trail_s=1.0, view_radius_m=RADIUS_M)


def test_windowed_selects_the_requested_span() -> None:
    poses = truth_frames("walk", 200, 0)
    dt_s = (poses[1].t_us - poses[0].t_us) / viz.US_PER_S
    got = list(viz._windowed(iter(poses), skip_s=0.5, max_s=0.5))
    assert got and got[0].t_us >= poses[0].t_us + 0.5 * viz.US_PER_S - 1
    assert (got[-1].t_us - got[0].t_us) / viz.US_PER_S <= 0.5 + dt_s
    assert math.isclose(len(got) * dt_s, 0.5, abs_tol=3 * dt_s)


def test_cli_demo_renders_png(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "demo.png"
    rc = viz.main(["--demo", "walk", "--render", str(out), "--skip-s", "1", "--max-s", "1"])
    assert rc == 0 and out.read_bytes().startswith(PNG_SIGNATURE)
    assert "wrote" in capsys.readouterr().out


def test_cli_render_rejects_live_stream(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="live stream"):
        viz.main(["--udp", "39999", "--render", str(tmp_path / "x.png")])


def test_cli_sources_are_mutually_exclusive(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        viz.main(["--demo", "--log", "x.mclg"])
    assert "not allowed with" in capsys.readouterr().err


def test_log_source_reports_missing_pipeline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setitem(sys.modules, "mocap.pipeline", None)  # makes the import raise ImportError
    args = viz.build_parser().parse_args(["--log", str(tmp_path / "x.mclg")])
    with pytest.raises(SystemExit, match=r"mocap\.pipeline\.run_log"):
        viz._frames_for(args, default_config())


def test_missing_matplotlib_gives_install_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    with pytest.raises(SystemExit) as exc:
        viz.require_matplotlib()
    assert "pip install" in str(exc.value) and "matplotlib" in str(exc.value)


def test_live_loop_blits_between_panel_refreshes() -> None:
    """The live loop with a fake canvas: dynamic artists animated, panel refreshed rarely."""
    fig, view = make_view()
    frames = walk_view_frames(10)

    class Endless(viz.FrameSource):
        name = "endless"

        def __init__(self) -> None:
            self.i = 0

        def poll(self) -> list:
            self.i += 1
            return [frames[self.i % len(frames)]]

    class FakeCanvas:
        def __init__(self, real) -> None:
            self.real = real
            self.blits = 0
            self.draws = 0
            self.restores = 0

        def mpl_connect(self, *_a):
            return 0

        def new_timer(self, interval):
            class T:
                def add_callback(self, *_a):
                    pass

                def start(self):
                    pass

                def stop(self):
                    pass

            self.interval = interval
            return T()

        def copy_from_bbox(self, bbox):
            return bbox

        def restore_region(self, _bg):
            self.restores += 1

        def blit(self, _bbox):
            self.blits += 1

        def draw_idle(self):
            self.draws += 1

    canvas = FakeCanvas(fig.canvas)
    fig.canvas = canvas  # type: ignore[assignment]
    fig.draw_artist = lambda _a: None  # type: ignore[method-assign]
    loop = viz.LiveLoop(Endless(), view, fps=1000.0)
    assert all(a.get_animated() for a in view.dynamic_artists())
    assert canvas.interval == viz.TIMER_TICK_MS
    loop.step()  # no background yet: asks for a full draw
    assert canvas.draws == 1 and canvas.blits == 0
    loop._on_draw(None)
    time.sleep(0.002)
    loop.step()
    assert canvas.restores == 1 and canvas.blits == 2  # figure region + panel (first panel due)
    time.sleep(0.002)
    loop.step()
    assert canvas.blits == 3  # panel not due again: figure region only
    loop.stop()
    time.sleep(0.002)
    loop.step()
    assert canvas.blits == 3 and not loop.running


def test_live_loop_reaches_target_rate_on_coarse_timer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ticks on a 15.6 ms grid (Windows timer) still give ``fps`` steps/s on average."""
    fig, view = make_view()
    clock = [100.0]
    monkeypatch.setattr(viz.time, "monotonic", lambda: clock[0])

    class Canvas:
        def mpl_connect(self, *_a):
            return 0

        def new_timer(self, interval):
            return type("T", (), {"add_callback": lambda *_a: None, "stop": lambda *_a: None})()

        def draw_idle(self):
            pass

    fig.canvas = Canvas()  # type: ignore[assignment]
    loop = viz.LiveLoop(viz.FrameSource(), view, fps=30.0)
    monkeypatch.setattr(viz, "pump", lambda *_a, **_k: True)
    for _ in range(round(10 / 0.0156)):
        clock[0] += 0.0156
        loop.step()
    assert loop.n_steps == pytest.approx(300, abs=3)
