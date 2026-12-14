"""Fan-out of the solver's ``PoseFrame`` stream to the configured outputs (SPEC 9.11)."""

from __future__ import annotations

import time
from pathlib import Path
from types import TracebackType

from ..config import Config
from ..skeleton import Skeleton
from ..types import PoseFrame
from .bvh import BvhWriter
from .posestream import PoseStreamSender
from .vmc import VmcSender

SOURCE_RATE_HZ: float = 100.0
TIMESTAMP_FORMAT: str = "%Y%m%d_%H%M%S"
BVH_SUFFIX: str = ".bvh"


class OutputHub:
    """Owns the enabled output sinks of a ``Config`` and feeds them every solver frame.

    * MPOS (``network.mpos``) and VMC (``network.outputs.vmc``) send immediately (with their own
      rate decimation).
    * BVH (``network.outputs.bvh``) records from construction until :meth:`stop_bvh` / :meth:`close`
      and then writes ``<directory>/<file_prefix>_<timestamp>.bvh``.  Pass ``record_bvh=False`` to
      start recording later with :meth:`start_bvh`.
    """

    def __init__(
        self,
        cfg: Config,
        skeleton: Skeleton | None = None,
        *,
        record_bvh: bool | None = None,
        base_dir: Path | None = None,
    ) -> None:
        net = cfg.network
        self.cfg = cfg
        self.skeleton = skeleton if skeleton is not None else Skeleton.from_config(cfg.body)
        self._base_dir = base_dir
        self.mpos: PoseStreamSender | None = None
        self.vmc: VmcSender | None = None
        self.bvh: BvhWriter | None = None
        self.bvh_paths: list[Path] = []
        if net.mpos.enabled:
            self.mpos = PoseStreamSender(
                net.mpos.host, net.mpos.port, float(net.mpos.rate_hz), SOURCE_RATE_HZ
            )
        v = net.outputs.vmc
        if v.enabled:
            self.vmc = VmcSender(
                self.skeleton,
                v.host,
                v.port,
                float(v.rate_hz),
                SOURCE_RATE_HZ,
                send_blendshapes=v.send_blendshapes,
                root_mode=v.root_mode,
                blend_name_style=v.blend_name_style,
                arm_abduction_deg=v.rest_arm_abduction_deg,
            )
        if net.outputs.bvh.enabled if record_bvh is None else record_bvh:
            self.start_bvh()

    # -- BVH ---------------------------------------------------------------------------------------
    def start_bvh(self) -> None:
        """Begin (or restart, discarding the current take) a BVH recording."""
        b = self.cfg.network.outputs.bvh
        self.bvh = BvhWriter(
            self.skeleton,
            units=b.units,
            rest_pose=b.rest_pose,
            rotation_order=b.rotation_order,
            rate_hz=float(b.rate_hz),
        )

    def stop_bvh(self) -> Path | None:
        """Finish the recording and write the file; returns its path (None if not recording or
        no frames were captured)."""
        w = self.bvh
        if w is None or w.n_frames == 0:
            self.bvh = None
            return None
        b = self.cfg.network.outputs.bvh
        directory = Path(b.directory)
        if not directory.is_absolute():
            root = self._base_dir if self._base_dir is not None else Path.cwd()
            directory = root / directory
        stamp = time.strftime(TIMESTAMP_FORMAT)
        path = directory / f"{b.file_prefix}_{stamp}{BVH_SUFFIX}"
        n = 1
        while path.exists():
            path = directory / f"{b.file_prefix}_{stamp}_{n}{BVH_SUFFIX}"
            n += 1
        w.write(path)  # on failure the take stays in self.bvh: nothing is lost, retry possible
        self.bvh = None
        self.bvh_paths.append(path)
        return path

    # -- per frame ---------------------------------------------------------------------------------
    def send(self, pose: PoseFrame) -> None:
        """Feed one solver frame to every enabled output."""
        if self.mpos is not None:
            self.mpos.send(pose)
        if self.vmc is not None:
            self.vmc.send(pose)
        if self.bvh is not None:
            self.bvh.add(pose)

    def close(self) -> list[Path]:
        """Flush the BVH file, close the sockets; returns every BVH path written."""
        try:
            self.stop_bvh()
        finally:  # the sockets are released even when the BVH file cannot be written
            for sink in (self.mpos, self.vmc):
                if sink is not None:
                    sink.close()
            self.mpos = None
            self.vmc = None
        return list(self.bvh_paths)

    def __enter__(self) -> OutputHub:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
