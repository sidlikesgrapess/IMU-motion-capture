"""Live 3D stick-figure viewer for the mocap host (needs the optional ``viz`` extra: matplotlib).

Run from ``host/`` with the venv python (``py`` below)::

    py tools/viz.py                          # live MPOS stream on 127.0.0.1:39560
    py tools/viz.py --udp 0.0.0.0:39560      # accept the stream from other hosts
    py tools/viz.py --log ../logs/reference/walk.mclg     # replay a log through the pipeline
    py tools/viz.py --truth ../logs/reference/walk_truth.npz
    py tools/viz.py --demo walk              # simulated ground truth, no hardware
    py tools/viz.py --log LOG --render out.gif            # offline, no window
    py tools/viz.py --demo walk --render out.png --skip-s 2

The figure shows the skeleton (left side blue, right side red) in the world frame W (Z up, the
subject faces -Y at calibration, +X is the subject's left, viewed from the front), the ground grid,
the foot contact indicators (filled = in contact), the root trail on the ground, and a text panel
with the frame statistics (``PoseFrame.stats`` for logs; packet statistics for the live stream).

``--render`` uses the Agg backend, never opens a window and works headless (also from tests).
Install the dependency with ``pip install matplotlib`` or ``pip install -e .[viz]``.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from mocap.config import Config
from mocap.outputs.posestream import PoseStreamReceiver
from mocap.outputs.truth_frames import frames_from_truth
from mocap.protocol import MPOS_DEFAULT_HOST, MPOS_DEFAULT_PORT, MposFrame
from mocap.skeleton import (
    BONE_PARENTS,
    BONES,
    END_SITE_PARENT,
    POINT,
    POINTS,
    Skeleton,
)
from mocap.types import N_SEG, PoseFrame

if TYPE_CHECKING:  # matplotlib is an optional dependency, imported lazily
    from matplotlib.figure import Figure

INSTALL_HINT = (
    "tools/viz.py needs matplotlib (optional 'viz' extra): "
    "pip install matplotlib   (or: pip install -e .[viz] from host/)"
)
US_PER_S = 1_000_000.0
CONTACT_THRESHOLD = 0.5  #: contact probability above which a foot is drawn as "in contact"
GRID_STEP_M = 0.5
GRID_Z_M = 0.0
HEADROOM_RATIO = 1.15  #: z axis extent as a multiple of the standing height
FIGURE_SIZE_IN = (9.0, 6.0)
FIGURE_DPI = 100
AXES_RECT = (0.0, 0.0, 0.68, 1.0)
PANEL_X = 0.69
PANEL_Y = 0.97
PANEL_FONT_SIZE = 9
CAMERA_ELEV_DEG = 20.0  #: camera on the -Y side: the subject faces the viewer, +X to the right
VIEW_MARGIN = 1.1  #: view half-width as a multiple of the view radius
GROUND_PAD_M = 0.05
CUE_INSET_M = 0.2
CUE_LENGTH_M = 0.3
CUE_FONT_SIZE = 8
#: ``PoseFrame.stats`` keys shown in the panel, in order (those present in the frame; the full set
#: is large -- see ``mocap.pipeline`` -- and the rest is summarised as a count)
PANEL_STAT_KEYS: tuple[str, ...] = (
    "calibrated",
    "n_valid",
    "held",
    "latency_ms",
    "lat_ms_max",
    "loss_mean",
    "loss_max",
    "stance_L",
    "stance_R",
    "pin_L",
    "pin_R",
    "flight",
    "ground_z_m",
    "chain_active",
    "chain_residual_m",
    "kf_pos_sigma_m",
    "kf_t_since_phone_s",
    "drift_anchor",
    "drift_phone0_err_deg",
    "drift_phone1_err_deg",
    "phone0_used",
    "phone1_used",
)
TIMER_TICK_MS = 4
PANEL_REFRESH_S = 0.5  #: live window: the text panel is redrawn at most this often
STREAM_RATE_WINDOW_S = 1.0
STREAM_STALE_S = 1.0
DEFAULT_RENDER_SECONDS = 6.0
DEFAULT_RENDER_FPS = 20.0
DEFAULT_DEMO_MOTION = "walk"
RENDER_SUFFIXES = (".png", ".gif")

COLOR_CENTER = "#555555"
COLOR_LEFT = "#1f77b4"
COLOR_RIGHT = "#d62728"
COLOR_GRID = "#cccccc"
COLOR_AXIS_Y = "#888888"
COLOR_TRAIL = "#2ca02c"
COLOR_CONTACT = "#2ca02c"
COLOR_AIR = "#bbbbbb"


# ------------------------------------------------------------------------------- frames
@dataclass
class ViewFrame:
    """What the viewer needs of one pose: a ``PoseFrame`` or a decoded MPOS packet."""

    t_us: int
    root_pos: np.ndarray
    seg_quat: np.ndarray
    contacts: np.ndarray
    valid: np.ndarray
    stats: dict[str, float] = field(default_factory=dict)
    info: dict[str, str] = field(default_factory=dict)


def view_frame_from_pose(pose: PoseFrame) -> ViewFrame:
    return ViewFrame(
        t_us=int(pose.t_us),
        root_pos=np.asarray(pose.root_pos, dtype=np.float64),
        seg_quat=np.asarray(pose.seg_quat, dtype=np.float64),
        contacts=np.asarray(pose.contacts, dtype=np.float64),
        valid=np.asarray(pose.valid, dtype=bool),
        stats=dict(pose.stats),
    )


def view_frame_from_mpos(frame: MposFrame) -> ViewFrame:
    return ViewFrame(
        t_us=int(frame.t_us),
        root_pos=np.asarray(frame.root_pos, dtype=np.float64),
        seg_quat=np.asarray(frame.seg_quat, dtype=np.float64),
        contacts=np.asarray(frame.contacts, dtype=np.float64),
        valid=np.ones(N_SEG, dtype=bool),
    )


# ------------------------------------------------------------------------------- sources
class FrameSource:
    """Something the live loop polls: returns the frames that became due since the last call."""

    name: str = "source"
    finished: bool = False

    def poll(self) -> list[ViewFrame]:
        raise NotImplementedError

    def info(self) -> dict[str, str]:
        return {}

    def close(self) -> None:
        return None


class StreamSource(FrameSource):
    """Live MPOS stream (latest-frame semantics)."""

    def __init__(self, host: str = MPOS_DEFAULT_HOST, port: int = MPOS_DEFAULT_PORT) -> None:
        self.receiver = PoseStreamReceiver(host, port)
        self.name = f"MPOS udp {host}:{self.receiver.port}"
        self._marks: deque[tuple[float, int]] = deque()

    def poll(self) -> list[ViewFrame]:
        frame = self.receiver.poll()
        return [] if frame is None else [view_frame_from_mpos(frame)]

    def info(self) -> dict[str, str]:
        now = time.monotonic()
        rx = self.receiver
        self._marks.append((now, rx.received))
        while len(self._marks) > 1 and now - self._marks[0][0] > STREAM_RATE_WINDOW_S:
            self._marks.popleft()
        t0, n0 = self._marks[0]
        rate = (rx.received - n0) / (now - t0) if now > t0 else 0.0
        age = rx.age_s()
        state = (
            "waiting for packets"
            if age is None
            else ("no data" if age > STREAM_STALE_S else "live")
        )
        return {
            "stream": state,
            "packets/s": f"{rate:6.1f}",
            "received": str(rx.received),
            "lost": str(rx.lost),
            "bad": str(rx.bad),
            "reordered": str(rx.reordered),
        }

    def close(self) -> None:
        self.receiver.close()


class ReplaySource(FrameSource):
    """Frames from an iterator, released in real time (times from ``t_us``)."""

    def __init__(self, frames: Iterator[PoseFrame], name: str, speed: float = 1.0) -> None:
        if speed <= 0:
            raise ValueError("speed must be > 0")
        self.name = name
        self.speed = speed
        self._frames = frames
        self._pending: PoseFrame | None = next(frames, None)
        self._t0_us = self._pending.t_us if self._pending is not None else 0
        self._wall0: float | None = None
        self.finished = self._pending is None

    def poll(self) -> list[ViewFrame]:
        if self.finished:
            return []
        now = time.monotonic()
        if self._wall0 is None:
            self._wall0 = now
        due_us = self._t0_us + (now - self._wall0) * self.speed * US_PER_S
        out: list[ViewFrame] = []
        while self._pending is not None and self._pending.t_us <= due_us:
            out.append(view_frame_from_pose(self._pending))
            self._pending = next(self._frames, None)
        if self._pending is None:
            self.finished = True
        return out


# ------------------------------------------------------------------------------- the view
class StickFigureView:
    """Draws one pose onto a matplotlib ``Figure`` (no pyplot: works with any canvas).

    ``observe`` only records a frame (root trail); ``show`` records it and updates the artists.
    """

    def __init__(
        self,
        fig: Figure,
        skeleton: Skeleton,
        *,
        trail_s: float,
        view_radius_m: float,
        title: str = "",
    ) -> None:
        self.fig = fig
        self.skeleton = skeleton
        self.trail_us = trail_s * US_PER_S
        self.radius = view_radius_m
        self.z_top = HEADROOM_RATIO * self._standing_height()
        self._sin_elev = math.sin(math.radians(CAMERA_ELEV_DEG))
        self._cos_elev = math.cos(math.radians(CAMERA_ELEV_DEG))
        self._trail: deque[tuple[int, float, float]] = deque()
        self.n_shown = 0
        self._build(title)

    def _standing_height(self) -> float:
        rest = self.skeleton.fk(
            self.skeleton.nominal_root_pos,
            np.tile([1.0, 0.0, 0.0, 0.0], (N_SEG, 1)),
        )
        return float(rest[:, 2].max())

    # -- construction --------------------------------------------------------------------------
    def _build(self, title: str) -> None:
        # A plain 2D axes with an orthographic projection computed here: mplot3d spends ~150 ms per
        # draw on tick text and panes, which cannot reach the target frame rate.
        self.ax = self.fig.add_axes(AXES_RECT)
        ax = self.ax
        ax.set_axis_off()
        ax.set_aspect("equal", adjustable="box")
        r = self.radius
        sin_e, cos_e = self._sin_elev, self._cos_elev
        ax.set_xlim(-VIEW_MARGIN * r, VIEW_MARGIN * r)
        ax.set_ylim(-VIEW_MARGIN * r * sin_e - GROUND_PAD_M, self.z_top * cos_e + r * sin_e)
        (self._grid,) = ax.plot([], [], color=COLOR_GRID, lw=0.6)
        (self._trail_line,) = ax.plot([], [], color=COLOR_TRAIL, lw=1.4, alpha=0.8)
        self._side_lines = {
            side: ax.plot([], [], color=color, lw=2.4, solid_capstyle="round")[0]
            for side, color in (("C", COLOR_CENTER), ("L", COLOR_LEFT), ("R", COLOR_RIGHT))
        }
        (self._joints,) = ax.plot([], [], "o", color="#222222", ms=3.0)
        self._contact_marks = [
            ax.plot([], [], "o", ms=14, mfc=COLOR_AIR, mec="#333333", mew=1.0)[0] for _ in range(2)
        ]
        self._segments = self._bone_segments()
        self._title = title
        self._text = self.fig.text(
            PANEL_X,
            PANEL_Y,
            "",
            va="top",
            ha="left",
            family="monospace",
            fontsize=PANEL_FONT_SIZE,
        )
        self._build_axis_cue()

    def _build_axis_cue(self) -> None:
        """Static world-axes gizmo in the lower-left corner of the axes."""
        r = self.radius
        origin = np.array([-VIEW_MARGIN * r + CUE_INSET_M, 0.0, 0.0])
        origin_uv = self._project(origin[None, :], 0.0, 0.0)[0]
        for label, axis, color in (
            ("X (left)", (1.0, 0.0, 0.0), COLOR_LEFT),
            ("Y (back)", (0.0, 1.0, 0.0), COLOR_AXIS_Y),
            ("Z (up)", (0.0, 0.0, 1.0), COLOR_CENTER),
        ):
            tip = self._project((origin + CUE_LENGTH_M * np.asarray(axis))[None, :], 0.0, 0.0)[0]
            self.ax.plot(
                [origin_uv[0], tip[0]], [origin_uv[1], tip[1]], color=color, lw=1.6, alpha=0.9
            )
            self.ax.text(
                float(tip[0]),
                float(tip[1]),
                label,
                fontsize=CUE_FONT_SIZE,
                color="#444444",
                ha="center",
                va="bottom",
            )

    def _project(self, pts: np.ndarray, cx: float, cy: float) -> np.ndarray:
        """Orthographic camera on the -Y side, looking +Y from ``CAMERA_ELEV_DEG`` above the
        ground, centred on ``(cx, cy)``: screen ``u`` = world X (the subject's left is on the
        right), ``v`` = height plus the depth term that makes farther points appear higher."""
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
        out = np.empty((len(pts), 2))
        out[:, 0] = pts[:, 0] - cx
        out[:, 1] = pts[:, 2] * self._cos_elev + (pts[:, 1] - cy) * self._sin_elev
        return out

    def _bone_segments(self) -> dict[str, list[tuple[int, int]]]:
        """Point-index pairs per side ("C"/"L"/"R") of every drawn line."""
        out: dict[str, list[tuple[int, int]]] = {"C": [], "L": [], "R": []}

        def side_of(point: int) -> str:
            name = POINTS[point]
            return name[0] if name[:2] in ("L_", "R_") else "C"

        for b, parent in enumerate(BONE_PARENTS):
            if parent >= 0:
                out[side_of(b)].append((parent, b))
        for k, parent in enumerate(END_SITE_PARENT):
            end = len(BONES) + k
            out[side_of(end)].append((parent, end))
        return out

    # -- drawing -------------------------------------------------------------------------------
    def _grid_lines(self, cx: float, cy: float) -> np.ndarray:
        """NaN-separated polyline coordinates ``(n, 3)`` of the ground grid around ``(cx, cy)``."""
        r = self.radius * VIEW_MARGIN
        lo_x, hi_x = cx - r, cx + r
        lo_y, hi_y = cy - r, cy + r
        pts: list[tuple[float, float, float]] = []
        nan = (math.nan, math.nan, math.nan)
        x = math.ceil(lo_x / GRID_STEP_M) * GRID_STEP_M
        while x <= hi_x:
            pts += [(x, lo_y, GRID_Z_M), (x, hi_y, GRID_Z_M), nan]
            x += GRID_STEP_M
        y = math.ceil(lo_y / GRID_STEP_M) * GRID_STEP_M
        while y <= hi_y:
            pts += [(lo_x, y, GRID_Z_M), (hi_x, y, GRID_Z_M), nan]
            y += GRID_STEP_M
        return np.array(pts)

    def observe(self, frame: ViewFrame) -> None:
        """Record the root position for the trail without redrawing."""
        if self._trail and self._trail[-1][0] > frame.t_us:  # time went backwards (loop / restart)
            self._trail.clear()
        self._trail.append((frame.t_us, float(frame.root_pos[0]), float(frame.root_pos[1])))
        while frame.t_us - self._trail[0][0] > self.trail_us:
            self._trail.popleft()

    def points(self, frame: ViewFrame) -> np.ndarray:
        """World positions of all skeleton points ``(N_POINTS, 3)`` for a frame."""
        return np.asarray(self.skeleton.fk(frame.root_pos, frame.seg_quat, frame.valid))

    def show(
        self, frame: ViewFrame, extra: dict[str, str] | None = None, *, panel: bool = True
    ) -> None:
        """Update every artist for ``frame``; ``panel=False`` keeps the (costly) text panel."""
        self.observe(frame)
        pts = self.points(frame)
        cx, cy = float(frame.root_pos[0]), float(frame.root_pos[1])
        grid = self._project(self._grid_lines(cx, cy), cx, cy)
        self._grid.set_data(grid[:, 0], grid[:, 1])
        uv = self._project(pts, cx, cy)
        for side, segs in self._segments.items():
            xy = np.full((3 * len(segs), 2), math.nan)
            for i, (a, b) in enumerate(segs):
                xy[3 * i] = uv[a]
                xy[3 * i + 1] = uv[b]
            self._side_lines[side].set_data(xy[:, 0], xy[:, 1])
        self._joints.set_data(uv[:, 0], uv[:, 1])
        trail = np.array([(x, y, GRID_Z_M) for _, x, y in self._trail])
        trail_uv = self._project(trail, cx, cy)
        self._trail_line.set_data(trail_uv[:, 0], trail_uv[:, 1])
        for mark, foot_name, prob in zip(
            self._contact_marks, ("L_toe", "R_toe"), frame.contacts, strict=True
        ):
            foot = pts[POINT[foot_name]]
            ground = self._project(np.array([[foot[0], foot[1], GRID_Z_M]]), cx, cy)[0]
            mark.set_data([ground[0]], [ground[1]])
            mark.set_markerfacecolor(COLOR_CONTACT if prob > CONTACT_THRESHOLD else COLOR_AIR)
        if panel:
            self._text.set_text(self.panel_text(frame, extra or {}, self._title))
        self.n_shown += 1

    def dynamic_artists(self) -> list[Any]:
        """Artists that change on every frame (everything except the text panel)."""
        return [
            self._grid,
            self._trail_line,
            *self._side_lines.values(),
            self._joints,
            *self._contact_marks,
        ]

    @property
    def panel_artist(self) -> Any:
        """The text panel artist."""
        return self._text

    def set_animated(self, flag: bool) -> None:
        """Exclude the dynamic artists and the text panel from full draws (for blitting)."""
        for artist in [*self.dynamic_artists(), self._text]:
            artist.set_animated(flag)

    @staticmethod
    def panel_text(frame: ViewFrame, extra: dict[str, str], title: str = "") -> str:
        lines = [title] if title else []
        lines += [
            f"t            {frame.t_us / US_PER_S:9.3f} s",
            f"contact L/R  {frame.contacts[0]:4.2f} / {frame.contacts[1]:4.2f}",
            "root [m]     " + " ".join(f"{v:6.2f}" for v in frame.root_pos),
            f"valid segs   {int(np.count_nonzero(frame.valid))}/{len(frame.valid)}",
        ]
        merged: dict[str, str] = dict(extra)
        shown = [k for k in PANEL_STAT_KEYS if k in frame.stats]
        merged.update({k: _fmt(frame.stats[k]) for k in shown})
        merged.update(frame.info)
        width = max((len(k) for k in merged), default=0)
        lines.append("")
        lines += [f"{k:<{width}}  {v}" for k, v in merged.items()]
        hidden = len(frame.stats) - len(shown)
        if hidden > 0:
            lines.append(f"(+{hidden} more stats)")
        return "\n".join(lines)


def _fmt(value: float) -> str:
    return f"{value:.0f}" if float(value).is_integer() else f"{value:.4g}"


# ------------------------------------------------------------------------------- matplotlib
def require_matplotlib() -> None:
    """Exit with a clear message when matplotlib is not installed."""
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        raise SystemExit(INSTALL_HINT) from None


def make_offscreen_figure() -> Figure:
    """A figure with an Agg canvas that never touches pyplot or a GUI backend."""
    require_matplotlib()
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=FIGURE_SIZE_IN, dpi=FIGURE_DPI)
    FigureCanvasAgg(fig)
    return fig


def render_frames(
    frames: Iterable[ViewFrame],
    out: str | Path,
    skeleton: Skeleton,
    *,
    trail_s: float,
    view_radius_m: float,
    fps: float = DEFAULT_RENDER_FPS,
    title: str = "",
) -> Path:
    """Render ``frames`` to ``out`` (``.png``: last frame with the trail of all; ``.gif``: all
    frames resampled to ``fps``).  Uses the Agg backend only."""
    out = Path(out)
    suffix = out.suffix.lower()
    if suffix not in RENDER_SUFFIXES:
        raise ValueError(f"--render supports {', '.join(RENDER_SUFFIXES)}, not {suffix!r}")
    frame_list = list(frames)
    if not frame_list:
        raise ValueError("nothing to render: the source produced no frames")
    fig = make_offscreen_figure()
    view = StickFigureView(fig, skeleton, trail_s=trail_s, view_radius_m=view_radius_m, title=title)
    out.parent.mkdir(parents=True, exist_ok=True)
    if suffix == ".png":
        for fr in frame_list[:-1]:
            view.observe(fr)
        view.show(frame_list[-1])
        fig.savefig(out, dpi=FIGURE_DPI)
        return out
    from PIL import Image

    period_us = US_PER_S / fps
    next_us = float(frame_list[0].t_us)
    images: list[Image.Image] = []
    for fr in frame_list:
        view.observe(fr)
        if fr.t_us + 0.5 * period_us >= next_us:
            view.show(fr)
            fig.canvas.draw()
            rgba = np.asarray(fig.canvas.buffer_rgba())  # type: ignore[attr-defined]
            images.append(
                Image.fromarray(rgba[:, :, :3].copy()).convert("P", palette=Image.ADAPTIVE)
            )
            next_us += period_us
    images[0].save(
        out,
        save_all=True,
        append_images=images[1:],
        duration=round(1000.0 / fps),
        loop=0,
    )
    return out


# ------------------------------------------------------------------------------- CLI
def parse_udp(spec: str) -> tuple[str, int]:
    """``"PORT"`` or ``"HOST:PORT"`` -> ``(host, port)``."""
    host, sep, port = spec.rpartition(":")
    if not sep:
        host, port = MPOS_DEFAULT_HOST, spec
    try:
        n = int(port)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"bad --udp value {spec!r} (expected [HOST:]PORT)"
        ) from None
    return host or MPOS_DEFAULT_HOST, n


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Live 3D stick-figure viewer for the IMU mocap host.")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--udp", metavar="[HOST:]PORT", type=parse_udp, help="MPOS stream (default)")
    src.add_argument("--log", type=Path, help=".mclg log replayed through the solver pipeline")
    src.add_argument("--truth", type=Path, help="simulator ground-truth .npz")
    src.add_argument(
        "--demo", nargs="?", const=DEFAULT_DEMO_MOTION, metavar="MOTION", help="simulated motion"
    )
    ap.add_argument("--config-dir", type=Path)
    ap.add_argument("--fps", type=float, help="display rate (default: outputs.viz.fps)")
    ap.add_argument(
        "--trail-s", type=float, help="root trail length (default: outputs.viz.trail_s)"
    )
    ap.add_argument(
        "--radius", type=float, help="view half-width in m (default: outputs.viz.view_radius_m)"
    )
    ap.add_argument("--speed", type=float, default=1.0, help="replay speed factor (live window)")
    ap.add_argument(
        "--render", type=Path, metavar="OUT.png|OUT.gif", help="render offline, no window"
    )
    ap.add_argument("--skip-s", type=float, default=0.0, help="--render: skip this much data first")
    ap.add_argument(
        "--max-s",
        type=float,
        default=DEFAULT_RENDER_SECONDS,
        help="--render: seconds of data to use",
    )
    return ap


def _frames_for(args: argparse.Namespace, cfg: Config) -> tuple[Iterator[PoseFrame], str]:
    """Pose iterator and a display name for ``--log`` / ``--truth`` / ``--demo``."""
    if args.log is not None:
        try:
            from mocap.pipeline import run_log
        except ImportError as exc:
            raise SystemExit(
                f"--log needs mocap.pipeline.run_log, which could not be imported ({exc}). "
                "Use --truth, --demo or the live stream instead."
            ) from None
        return iter(run_log(args.log, cfg)), f"log {args.log.name}"
    if args.truth is not None:
        from mocap.sim import load_truth

        return frames_from_truth(load_truth(args.truth)), f"truth {args.truth.name}"
    from mocap.sim import simulate

    motion = args.demo or DEFAULT_DEMO_MOTION
    sim = simulate(cfg, motion, clean=True, with_calibration=False)
    return frames_from_truth(sim.truth), f"demo {motion}"


def _windowed(frames: Iterator[PoseFrame], skip_s: float, max_s: float) -> Iterator[ViewFrame]:
    first: int | None = None
    for pose in frames:
        if first is None:
            first = pose.t_us
        t = (pose.t_us - first) / US_PER_S
        if t < skip_s:
            continue
        if t > skip_s + max_s:
            return
        yield view_frame_from_pose(pose)


def pump(source: FrameSource, view: StickFigureView, *, panel: bool = True) -> bool:
    """One viewer step: draw the newest due frame of ``source``; False once the source ended."""
    frames = source.poll()
    for fr in frames[:-1]:
        view.observe(fr)
    if frames:
        view.show(frames[-1], source.info() if panel else None, panel=panel)
    return not source.finished


class LiveLoop:
    """Timer-driven blitting loop.  Per step only the stick-figure region of the window is
    redrawn and blitted; the text panel (25 lines: ~25 ms to render) is redrawn and blitted at most
    every ``PANEL_REFRESH_S``; a full redraw happens only on resize/expose.  On the Tk backend the
    blit of the figure region itself takes ~30 ms, which bounds the frame rate."""

    def __init__(self, source: FrameSource, view: StickFigureView, fps: float) -> None:
        self.source = source
        self.view = view
        self.fps = fps
        self.canvas = view.fig.canvas
        self._background: Any = None
        self._last_panel = -math.inf
        self.running = True
        self.n_steps = 0
        view.set_animated(True)
        self.canvas.mpl_connect("draw_event", self._on_draw)
        self.canvas.mpl_connect("close_event", lambda _event: self.stop())
        # GUI timers re-arm after the callback ends and (Windows) fire on a ~15.6 ms grid, so a
        # timer at the frame period would run at well below ``fps``: tick fast and let ``step``
        # skip the ticks that are not yet due; ``_due`` advances by whole periods (not from "now")
        # so late ticks are made up for and the average rate is ``fps``.
        self._period_s = 1.0 / fps
        self._due = -math.inf
        self.timer = self.canvas.new_timer(interval=TIMER_TICK_MS)
        self.timer.add_callback(self.step)

    def start(self) -> None:
        self.timer.start()

    def stop(self) -> None:
        self.running = False
        self.timer.stop()

    def _draw_dynamic(self) -> None:
        for artist in self.view.dynamic_artists():
            self.view.fig.draw_artist(artist)

    def _panel_bbox(self) -> Any:
        from matplotlib.transforms import Bbox

        box = self.view.fig.bbox
        return Bbox.from_extents(PANEL_X * box.width, 0.0, box.width, box.height)

    def _on_draw(self, _event: Any) -> None:
        self._background = self.canvas.copy_from_bbox(self.view.fig.bbox)
        self._draw_dynamic()
        self.view.fig.draw_artist(self.view.panel_artist)

    def step(self) -> None:
        now = time.monotonic()
        if self.view.fig.canvas is not self.canvas:  # the window was closed under the timer
            self.stop()
        if not self.running or now < self._due:
            return
        self._due = (
            self._due + self._period_s if now - self._due < self._period_s else now + self._period_s
        )
        panel = now - self._last_panel >= PANEL_REFRESH_S
        more = pump(self.source, self.view, panel=panel)
        self.n_steps += 1
        if not more:
            self.timer.stop()  # the source ended; the last frame stays on screen
        if self._background is None:
            self.canvas.draw_idle()
            return
        self.canvas.restore_region(self._background)
        self._draw_dynamic()
        self.canvas.blit(self.view.ax.bbox)
        if panel:
            self._last_panel = now
            self.view.fig.draw_artist(self.view.panel_artist)
            self.canvas.blit(self._panel_bbox())


def run_live(source: FrameSource, view: StickFigureView, fps: float) -> None:
    """Interactive loop on the default (GUI) matplotlib backend; returns when the window closes."""
    import matplotlib.pyplot as plt

    loop = LiveLoop(source, view, fps)
    loop.start()
    plt.show()


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    require_matplotlib()
    cfg = Config.load(args.config_dir) if args.config_dir else Config.load()
    viz = cfg.network.outputs.viz
    fps = args.fps or viz.fps
    trail_s = args.trail_s if args.trail_s is not None else viz.trail_s
    radius = args.radius or viz.view_radius_m
    skeleton = Skeleton.from_config(cfg.body)

    if args.render is not None:
        if args.udp is not None:
            raise SystemExit("--render works on --log / --truth / --demo, not on a live stream")
        frames, name = _frames_for(args, cfg)
        out = render_frames(
            _windowed(frames, args.skip_s, args.max_s),
            args.render,
            skeleton,
            trail_s=trail_s,
            view_radius_m=radius,
            title=name,
        )
        print(f"wrote {out}")
        return 0

    import matplotlib.pyplot as plt

    source: FrameSource
    if args.log is None and args.truth is None and args.demo is None:
        host, port = args.udp or (MPOS_DEFAULT_HOST, MPOS_DEFAULT_PORT)
        source = StreamSource(host, port)
    else:
        frames, name = _frames_for(args, cfg)
        source = ReplaySource(frames, name, args.speed)
    fig = plt.figure(figsize=FIGURE_SIZE_IN, dpi=FIGURE_DPI)
    view = StickFigureView(fig, skeleton, trail_s=trail_s, view_radius_m=radius, title=source.name)
    try:
        run_live(source, view, fps)
    finally:
        source.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
