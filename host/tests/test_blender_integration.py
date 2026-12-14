"""Headless Blender integration of the Mocap Live add-on and the BVH writer (SPEC 9.11, M8).

Builds a fixture of MPOS packets with the host's ground-truth ``Skeleton.fk`` positions, runs
``tests/blender_scripts/addon_check.py`` inside ``blender --background`` and asserts each check it
reports.  Skipped when Blender is not installed (set ``MOCAP_BLENDER`` to the executable to use a
specific build).
"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from outputs_helpers import (
    arm_raised_forward_seg_quat,
    default_skeleton,
    make_pose,
    t_pose_seg_quat,
    truth_frames,
)

from mocap import protocol as P
from mocap import skeleton as S
from mocap.outputs.bvh import BvhWriter
from mocap.outputs.skeleton_json import skeleton_description
from mocap.types import PoseFrame

TESTS_DIR = Path(__file__).resolve().parent
ADDON_SRC = TESTS_DIR.parent / "blender_addon" / "mocap_live"
SCRIPT = TESTS_DIR / "blender_scripts" / "addon_check.py"
BLENDER_ENV = "MOCAP_BLENDER"
DEFAULT_BLENDER_PATHS = (
    Path(r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"),
    Path(r"C:\Program Files\Blender Foundation\Blender 5.1\blender.exe"),
    Path(r"C:\Program Files\Blender Foundation\Blender 5.0\blender.exe"),
    Path(r"C:\Program Files\Blender Foundation\Blender 4.5\blender.exe"),
    Path(r"C:\Program Files\Blender Foundation\Blender 4.2\blender.exe"),
)
BLENDER_TIMEOUT_S = 600
POS_TOL_M = 3e-3  # "a few mm"
DIR_TOL_DEG = 0.5
BVH_POS_TOL_M = 1e-3
PACKET_PERIOD_US = 10_000
WALK_START = 100
WALK_STRIDE = 7
N_WALK_FRAMES = 14
N_BVH_FRAMES = 40
BVH_SAMPLE_INDICES = (0, 7, 20, N_BVH_FRAMES - 1)
ROOT_OFFSET = (0.3, -0.2, 0.95)
BLEND_SEED = 5
EXPECTED_CHECKS = (
    "addon_enable",
    "addon_has_no_host_import",
    "create_armature_matches_fk",
    "create_armature_cleans_up_on_failure",
    "apply_frames_match_fk",
    "root_location_flag",
    "udp_listener_timer_and_tick",
    "record_keyframes_from_packet_time",
    "blendshapes_to_shape_keys",
    "rigify_preset_retargets_t_pose_rig",
    "status_reset_on_file_load",
    "unregister_is_clean",
    "bvh_import_orientation_and_counts",
)


def find_blender() -> Path | None:
    env = os.environ.get(BLENDER_ENV)
    if env and Path(env).exists():
        return Path(env)
    found = shutil.which("blender")
    if found:
        return Path(found)
    return next((p for p in DEFAULT_BLENDER_PATHS if p.exists()), None)


def points_of(pose: PoseFrame) -> dict[str, list[float]]:
    pts = default_skeleton().fk(pose.root_pos, pose.seg_quat, pose.valid)
    return {name: [float(v) for v in pts[i]] for i, name in enumerate(S.POINTS)}


def packet_entry(seq: int, pose: PoseFrame, label: str) -> dict:
    # expected positions come from the float32 values that are actually on the wire
    frame = P.mpos_from_pose(seq, pose)
    wire = P.pack_mpos(frame)
    decoded = P.unpack_mpos(wire)
    wire_pose = dataclasses.replace(
        pose,
        root_pos=np.asarray(decoded.root_pos, dtype=np.float64),
        seg_quat=np.asarray(decoded.seg_quat, dtype=np.float64),
    )
    return {"hex": wire.hex(), "points": points_of(wire_pose), "label": label}


def build_fixture(tmp: Path) -> dict:
    sk = default_skeleton()
    poses: list[tuple[str, PoseFrame]] = []
    walk = truth_frames("walk", N_WALK_FRAMES * WALK_STRIDE, WALK_START)[::WALK_STRIDE]
    poses.extend((f"walk{i}", p) for i, p in enumerate(walk))
    poses.append(("arm_forward", make_pose(arm_raised_forward_seg_quat("L", 90.0))))
    poses.append(("t_pose_offset", make_pose(t_pose_seg_quat(), root=ROOT_OFFSET)))
    entries = []
    for i, (label, pose) in enumerate(poses):
        entries.append(
            packet_entry(i + 1, dataclasses.replace(pose, t_us=i * PACKET_PERIOD_US), label)
        )
    rest_pose = make_pose()
    rng = np.random.default_rng(BLEND_SEED)
    blend = rng.random(52).astype(np.float32)
    blend_pose = dataclasses.replace(make_pose(), blendshapes=blend)
    blend_wire = P.pack_mpos(P.mpos_from_pose(1, blend_pose))
    skeleton_json = tmp / "skeleton.json"
    skeleton_json.write_text(json.dumps(skeleton_description(sk)), encoding="utf-8")

    bvh_poses = [
        dataclasses.replace(p, t_us=i * PACKET_PERIOD_US)
        for i, p in enumerate(truth_frames("walk", N_BVH_FRAMES, WALK_START))
    ]
    writer = BvhWriter(sk, units="m", rest_pose="N", rate_hz=100.0)
    writer.add_frames(bvh_poses)
    assert writer.n_frames == N_BVH_FRAMES
    bvh_path = writer.write(tmp / "walk.bvh")
    samples = []
    for idx in BVH_SAMPLE_INDICES:
        pts = points_of(bvh_poses[idx])
        samples.append(
            {
                "index": idx,
                "joints": {S.BVH_BONE_NAMES[b]: pts[b] for b in S.BONES},
            }
        )
    names = S.BVH_BONE_NAMES
    return {
        "pos_tol_m": POS_TOL_M,
        "dir_tol_deg": DIR_TOL_DEG,
        "skeleton_json": str(skeleton_json),
        "rest": {"points": points_of(rest_pose)},
        "frames": entries,
        "blend": {"hex": blend_wire.hex(), "values": [float(v) for v in blend]},
        "bvh": {
            "path": str(bvh_path),
            "n_frames": writer.n_frames,
            "n_joints": len(writer.joint_names),
            "n_end_sites": writer.n_end_sites,
            "axis_forward": "-Z",
            "axis_up": "Y",
            "samples": samples,
            "head": names["head"],
            "pelvis": names["pelvis"],
            "left_thigh": names["L_thigh"],
            "right_thigh": names["R_thigh"],
            "left_foot": names["L_foot"],
            "left_toe": names["L_toe"],
        },
    }


@pytest.fixture(scope="module")
def blender_results(tmp_path_factory: pytest.TempPathFactory) -> dict:
    exe = find_blender()
    if exe is None:
        pytest.skip(f"Blender not found (install it or set {BLENDER_ENV})")
    tmp = tmp_path_factory.mktemp("blender")
    fixture = build_fixture(tmp)
    fixture_path = tmp / "fixture.json"
    fixture_path.write_text(json.dumps(fixture), encoding="utf-8")
    scripts = tmp / "scripts"
    shutil.copytree(
        ADDON_SRC, scripts / "addons" / "mocap_live", ignore=shutil.ignore_patterns("__pycache__")
    )
    result_path = tmp / "result.json"
    env = dict(os.environ, BLENDER_USER_SCRIPTS=str(scripts))
    proc = subprocess.run(
        [
            str(exe),
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "3",
            "--python",
            str(SCRIPT),
            "--",
            str(fixture_path),
            str(result_path),
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=BLENDER_TIMEOUT_S,
        check=False,
    )
    if not result_path.exists():
        pytest.fail(
            f"Blender produced no result (rc={proc.returncode})\n{proc.stdout}\n{proc.stderr}"
        )
    return json.loads(result_path.read_text(encoding="utf-8"))


def test_manifest_and_bl_info_agree() -> None:
    import tomllib

    manifest = tomllib.loads((ADDON_SRC / "blender_manifest.toml").read_text(encoding="utf-8"))
    assert manifest["id"] == "mocap_live"
    text = (ADDON_SRC / "__init__.py").read_text(encoding="utf-8")
    version = tuple(int(x) for x in manifest["version"].split("."))
    assert f'"version": {version}' in text


@pytest.mark.parametrize("name", EXPECTED_CHECKS)
def test_blender_check(blender_results: dict, name: str) -> None:
    checks = blender_results["checks"]
    assert name in checks, f"check {name} did not run; ran {sorted(checks)}"
    assert checks[name]["ok"], checks[name]["detail"]


def test_blender_reports_all_checks(blender_results: dict) -> None:
    assert set(blender_results["checks"]) == set(EXPECTED_CHECKS)
