"""Output stage of the host (SPEC 9.11): MPOS pose stream, VMC, BVH writer.

* :mod:`mocap.outputs.posestream` -- MPOS v1 UDP sender and non-blocking receiver.
* :mod:`mocap.outputs.vmc` -- VMC (OSC) sender with explicit Unity handedness conversion.
* :mod:`mocap.outputs.bvh` -- BVH writer (Y-up, ZXY, 100 Hz).
* :mod:`mocap.outputs.rest` -- N-pose -> T-pose arm correction derived from the skeleton.
* :mod:`mocap.outputs.hub` -- :class:`OutputHub`, fans one ``PoseFrame`` stream out to all enabled
  outputs according to ``config/network.yaml``.
* :mod:`mocap.outputs.truth_frames` -- ``PoseFrame`` s from simulator ground truth (tests, demos).
"""

from __future__ import annotations

from .bvh import BvhWriter, write_bvh
from .hub import OutputHub
from .posestream import PoseStreamReceiver, PoseStreamSender
from .rest import RestPose
from .vmc import VmcEncoder, VmcSender

__all__ = [
    "BvhWriter",
    "OutputHub",
    "PoseStreamReceiver",
    "PoseStreamSender",
    "RestPose",
    "VmcEncoder",
    "VmcSender",
    "write_bvh",
]
