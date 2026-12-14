"""Tests for mocap.config: real repo config, overrides, strict validation."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from mocap import math3d
from mocap.config import (
    CONFIG_FILES,
    ENV_CONFIG_DIR,
    Config,
    ConfigError,
    PhoneConfig,
    default_config_dir,
)
from mocap.types import N_SEG, SEGMENTS


@pytest.fixture(scope="module")
def cfg() -> Config:
    return Config.load()


@pytest.fixture
def raw(cfg: Config) -> dict[str, dict[str, Any]]:
    return cfg.raw()


def build(raw: dict[str, dict[str, Any]]) -> Config:
    return Config.from_dicts(**raw)


# ------------------------------------------------------------------ real repo config
def test_default_dir_is_repo_config() -> None:
    d = default_config_dir()
    for name in CONFIG_FILES:
        assert (d / f"{name}.yaml").is_file()


def test_env_override_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(ENV_CONFIG_DIR, str(tmp_path))
    assert default_config_dir() == tmp_path


def test_real_config_nodes(cfg: Config) -> None:
    assert len(cfg.nodes.nodes) == N_SEG
    assert [n.segment for n in cfg.nodes.nodes] == list(SEGMENTS)
    assert cfg.nodes.enabled_ids == tuple(range(N_SEG))
    assert cfg.nodes.node_for_segment("L_shin").id == 5
    with pytest.raises(ConfigError):
        cfg.nodes.node_for_segment("tail")
    t = cfg.nodes.tdma
    assert t.n_slots * t.slot_us == t.frame_us == 20000
    assert t.slot_offset_us(3) == 3 * t.slot_us + t.guard_us
    assert cfg.nodes.serial.target == "COM3"
    assert cfg.nodes.serial.baud == 921600


def test_serial_url_wins(raw: dict[str, dict[str, Any]]) -> None:
    raw["nodes"]["serial"]["url"] = "socket://127.0.0.1:39570"
    assert build(raw).nodes.serial.target == "socket://127.0.0.1:39570"


def test_real_config_solver(cfg: Config) -> None:
    s = cfg.solver
    assert s.tick_hz == 100
    assert s.latency_us == 40000
    assert s.tick_period_us == 10000
    assert s.root_kf.innovation_gate_chi2 == pytest.approx(11.34)
    assert s.calibration.heading.poses["B"].axis_sign["L_thigh"] == -1
    assert set(s.calibration.heading.poses["C"].axis_sign) == {"L_foot", "R_foot"}
    assert s.calibration.pivot_fit.enabled is False
    assert s.drift.priors.pelvis_chest_tau_s > 0


def test_heading_table_covers_all_segments(cfg: Config) -> None:
    covered: set[str] = set()
    for pose in cfg.solver.calibration.heading.poses.values():
        covered |= set(pose.axis_sign)
    assert covered == set(SEGMENTS)


def test_real_config_body(cfg: Config) -> None:
    b = cfg.body
    assert b.height_m == pytest.approx(1.75)
    assert b.bone_length("thigh") == pytest.approx(0.245 * 1.75)
    assert set(b.bone_lengths()) == set(b.ratios)
    with pytest.raises(ConfigError):
        b.bone_length("tail")


def test_body_override(raw: dict[str, dict[str, Any]]) -> None:
    raw["body"]["bone_length_overrides"] = {"thigh": 0.43}
    b = build(raw).body
    assert b.bone_length("thigh") == 0.43
    assert b.bone_length("shin") == pytest.approx(0.246 * 1.75)


def test_real_config_network(cfg: Config) -> None:
    n = cfg.network
    assert n.udp.hcap_port == 39540
    assert n.udp.ping_port == 39541
    assert n.mpos.port == 39560
    assert n.outputs.vmc.send_blendshapes is True
    assert len(n.phones) == 2
    android = n.phone_by_device(1)
    ios = n.phone_by_device(0)
    assert android is not None and android.name == "oneplus11"
    assert ios is not None and ios.mount_segment == "head"
    assert n.phone_by_device(7) is None
    assert n.phone_by_name("iphone17") is ios
    assert n.phone_by_name("nope") is None
    assert android.mount_index == SEGMENTS.index("chest")


def test_phone_matrix_to_quaternion(cfg: Config) -> None:
    android = cfg.network.phone_by_device(1)
    ios = cfg.network.phone_by_device(0)
    assert android is not None and ios is not None
    for phone in (android, ios):
        assert np.linalg.norm(phone.R_seg_phone) == pytest.approx(1.0)
        assert phone.R_seg_phone[0] >= 0  # canonical
        assert phone.p_seg_phone.shape == (3,)
    rm = math3d.quat_to_matrix(android.R_seg_phone)
    np.testing.assert_allclose(rm, [[-1, 0, 0], [0, 0, 1], [0, 1, 0]], atol=1e-12)
    rm = math3d.quat_to_matrix(ios.R_seg_phone)
    np.testing.assert_allclose(rm, [[0, -1, 0], [0, 0, 1], [-1, 0, 0]], atol=1e-12)
    np.testing.assert_allclose(ios.R_seg_phone, [0.5, -0.5, 0.5, 0.5], atol=1e-12)


def test_phone_quaternion_input(raw: dict[str, dict[str, Any]]) -> None:
    raw["network"]["phones"][0]["R_seg_phone"] = [-1.0, 0.0, 0.0, 0.0]  # canonicalised to w >= 0
    q = build(raw).network.phones[0].R_seg_phone
    np.testing.assert_allclose(q, [1.0, 0.0, 0.0, 0.0])


def test_phone_defaults_and_eq(raw: dict[str, dict[str, Any]]) -> None:
    del raw["network"]["phones"][0]["enabled"]
    p = build(raw).network.phones[0]
    assert p.enabled is True
    assert isinstance(p, PhoneConfig)


# ------------------------------------------------------------------ overrides / access
def test_overrides_deep_merge() -> None:
    c = Config.load(overrides={"solver": {"latency_ms": 60.0, "root_kf": {"phone_sigma_m": 0.05}}})
    assert c.solver.latency_us == 60000
    assert c.solver.root_kf.phone_sigma_m == 0.05
    assert c.solver.root_kf.gravity_ms2 == pytest.approx(9.80665)  # untouched sibling


def test_with_overrides(cfg: Config) -> None:
    c2 = cfg.with_overrides({"network": {"mpos": {"enabled": False}}})
    assert c2.network.mpos.enabled is False
    assert cfg.network.mpos.enabled is True
    assert c2.config_dir == cfg.config_dir


def test_override_unknown_file() -> None:
    with pytest.raises(ConfigError, match="unknown file"):
        Config.load(overrides={"bogus": {"a": 1}})


def test_override_unknown_key() -> None:
    with pytest.raises(ConfigError, match="unknown key"):
        Config.load(overrides={"solver": {"not_a_key": 1}})


def test_override_replaces_list() -> None:
    c = Config.load(overrides={"network": {"phones": []}})
    assert c.network.phones == ()


def test_get(cfg: Config) -> None:
    assert cfg.get("solver", "root_kf.phone_sigma_m") == 0.02
    assert cfg.get("nodes", "nodes.3.segment") == "L_thigh"
    assert cfg.get("solver", "nope.nada", default=5) == 5
    assert cfg.get("nodes", "nodes.99", default=None) is None
    with pytest.raises(ConfigError, match="no such key"):
        cfg.get("solver", "nope")
    with pytest.raises(ConfigError, match="unknown config file"):
        cfg.get("other", "x")


def test_raw_is_copy(cfg: Config) -> None:
    r = cfg.raw()
    r["solver"]["tick_hz"] = 1
    assert cfg.solver.tick_hz == 100
    assert cfg.solver.raw["tick_hz"] == 100


def test_get_returns_copy(cfg: Config) -> None:
    ph = cfg.get("network", "phones")
    ph.clear()
    assert len(cfg.network.phones) == 2


def test_custom_directory(tmp_path: Path, cfg: Config) -> None:
    for name, data in cfg.raw().items():
        (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    c = Config.load(tmp_path)
    assert c.config_dir == tmp_path
    assert c.solver.tick_hz == 100
    assert c.network.phones[1].R_seg_phone == pytest.approx(cfg.network.phones[1].R_seg_phone)


def test_from_dicts_partial_reads_dir(cfg: Config) -> None:
    c = Config.from_dicts(solver=cfg.raw()["solver"])
    assert c.config_dir is not None
    full = Config.from_dicts(**cfg.raw())
    assert full.config_dir is None


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        Config.load(tmp_path)


def test_bad_yaml(tmp_path: Path, cfg: Config) -> None:
    for name, data in cfg.raw().items():
        (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    (tmp_path / "body.yaml").write_text("a: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid YAML"):
        Config.load(tmp_path)
    (tmp_path / "body.yaml").write_text("- just\n- a list\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="top level"):
        Config.load(tmp_path)


def test_constructor_section_errors(cfg: Config) -> None:
    r = cfg.raw()
    with pytest.raises(ConfigError, match="missing config section"):
        Config({"nodes": r["nodes"]})
    r["extra"] = {}
    with pytest.raises(ConfigError, match="unknown config section"):
        Config(r)


# ------------------------------------------------------------------ strictness
def test_unknown_key_rejected(raw: dict[str, dict[str, Any]]) -> None:
    raw["solver"]["contacts"]["typo_key"] = 1
    with pytest.raises(ConfigError, match=r"solver\.contacts: unknown key"):
        build(raw)


def test_missing_key_rejected(raw: dict[str, dict[str, Any]]) -> None:
    del raw["solver"]["chain"]["damping"]
    with pytest.raises(ConfigError, match="missing required key 'damping'"):
        build(raw)


@pytest.mark.parametrize(
    ("file", "path", "value", "msg"),
    [
        ("solver", ["tick_hz"], "fast", "expected an int"),
        ("solver", ["tick_hz"], True, "expected an int"),
        ("solver", ["latency_ms"], "x", "expected a number"),
        ("solver", ["latency_ms"], True, "expected a number"),
        ("solver", ["chain", "enabled"], 1, "expected a bool"),
        ("nodes", ["serial", "port"], 5, "expected a string"),
        ("nodes", ["serial", "url"], 5, "expected a string"),
        ("nodes", ["nodes"], "x", "expected a list"),
        ("body", ["ratios"], [1], "expected a mapping"),
        ("solver", ["chain"], 3, "expected a mapping"),
    ],
)
def test_type_errors(
    raw: dict[str, dict[str, Any]], file: str, path: list[str], value: Any, msg: str
) -> None:
    node = raw[file]
    for p in path[:-1]:
        node = node[p]
    node[path[-1]] = value
    with pytest.raises(ConfigError, match=msg):
        build(raw)


def test_int_accepted_as_float(raw: dict[str, dict[str, Any]]) -> None:
    raw["solver"]["latency_ms"] = 50
    c = build(raw)
    assert c.solver.latency_ms == 50.0
    assert isinstance(c.solver.latency_ms, float)


# ------------------------------------------------------------------ validation
def _expect(raw: dict[str, dict[str, Any]], msg: str) -> None:
    with pytest.raises(ConfigError, match=msg):
        build(raw)


def test_nodes_wrong_count(raw: dict[str, dict[str, Any]]) -> None:
    raw["nodes"]["nodes"].pop()
    _expect(raw, "expected 15 entries")


def test_nodes_wrong_id(raw: dict[str, dict[str, Any]]) -> None:
    raw["nodes"]["nodes"][2]["id"] = 9
    _expect(raw, "id must equal")


def test_nodes_wrong_segment(raw: dict[str, dict[str, Any]]) -> None:
    raw["nodes"]["nodes"][2]["segment"] = "L_hand"
    _expect(raw, "segment must be")


@pytest.mark.parametrize(
    ("section", "key", "value", "msg"),
    [
        ("tdma", "slot_us", 1000, "n_slots"),
        ("tdma", "n_slots", 8, "cover all nodes"),
        ("tdma", "guard_us", 5000, "guard_us"),
        ("tdma", "sample_period_us", 7000, "multiple"),
        ("tdma", "samples_per_frame", 0, "samples_per_frame"),
        ("serial", "baud", 0, "baud"),
        ("liveness", "stale_ms", 5000, "stale_ms"),
        ("battery", "critical_v", 4.0, "battery"),
    ],
)
def test_nodes_validation(
    raw: dict[str, dict[str, Any]], section: str, key: str, value: Any, msg: str
) -> None:
    raw["nodes"][section][key] = value
    _expect(raw, msg)


@pytest.mark.parametrize(
    ("patch", "msg"),
    [
        ({"height_m": 0.0}, "height_m"),
        ({"bone_length_overrides": {"tail": 0.3}}, "unknown name"),
        ({"bone_length_overrides": {"thigh": -0.3}}, "overrides must be"),
    ],
)
def test_body_validation(raw: dict[str, dict[str, Any]], patch: dict[str, Any], msg: str) -> None:
    raw["body"].update(patch)
    _expect(raw, msg)


def test_body_negative_ratio(raw: dict[str, dict[str, Any]]) -> None:
    raw["body"]["ratios"]["thigh"] = -0.1
    _expect(raw, "ratios must be")


def test_body_missing_ratio(raw: dict[str, dict[str, Any]]) -> None:
    del raw["body"]["ratios"]["foot_length"]
    _expect(raw, "missing required entries.*foot_length")


def test_network_ports(raw: dict[str, dict[str, Any]]) -> None:
    raw["network"]["udp"]["hcap_port"] = 70000
    _expect(raw, "not a valid port")


def test_network_sync_and_rates(raw: dict[str, dict[str, Any]]) -> None:
    r = copy.deepcopy(raw)
    r["network"]["phone_sync"]["ping_hz"] = 0.0
    _expect(r, "ping rates")
    r = copy.deepcopy(raw)
    r["network"]["phone_sync"]["min_samples"] = 0
    _expect(r, "min_samples")
    r = copy.deepcopy(raw)
    r["network"]["mpos"]["rate_hz"] = 0
    _expect(r, "mpos.rate_hz")


def test_phone_duplicates(raw: dict[str, dict[str, Any]]) -> None:
    r = copy.deepcopy(raw)
    r["network"]["phones"][1]["device"] = 1
    _expect(r, "duplicate device")
    r = copy.deepcopy(raw)
    r["network"]["phones"][1]["name"] = "oneplus11"
    _expect(r, "duplicate names")


@pytest.mark.parametrize(
    ("key", "value", "msg"),
    [
        ("device", 5, "device must be one of"),
        ("mount_segment", "tail", "not a segment name"),
        ("role", "boss", "role must be one of"),
        ("R_seg_phone", [1, 0, 0], "4 numbers or a 3x3"),
        ("R_seg_phone", [2.0, 0, 0, 0], "not normalised"),
        ("R_seg_phone", [[1, 0, 0], [0, 1, 0], [0, 0, -1]], "proper rotation"),
        ("R_seg_phone", [[1, 1, 0], [0, 1, 0], [0, 0, 1]], "proper rotation"),
        ("R_seg_phone", "abc", "quaternion or a 3x3"),
        ("R_seg_phone", [1, 0, 0, float("nan")], "non-finite"),
        ("p_seg_phone", [0, 0], "3 finite"),
        ("p_seg_phone", "abc", "3 numbers"),
    ],
)
def test_phone_validation(raw: dict[str, dict[str, Any]], key: str, value: Any, msg: str) -> None:
    raw["network"]["phones"][0][key] = value
    _expect(raw, msg)


def test_phone_unknown_and_missing_keys(raw: dict[str, dict[str, Any]]) -> None:
    r = copy.deepcopy(raw)
    r["network"]["phones"][0]["bogus"] = 1
    _expect(r, "unknown key")
    r = copy.deepcopy(raw)
    del r["network"]["phones"][0]["role"]
    _expect(r, "missing key")
    r = copy.deepcopy(raw)
    r["network"]["phones"][0] = 5
    _expect(r, "expected a mapping")


@pytest.mark.parametrize(
    ("patch", "msg"),
    [
        ({"tick_hz": 0}, "tick_hz"),
        ({"latency_ms": -1.0}, "latency_ms"),
    ],
)
def test_solver_top_validation(
    raw: dict[str, dict[str, Any]], patch: dict[str, Any], msg: str
) -> None:
    raw["solver"].update(patch)
    _expect(raw, msg)


def test_solver_heading_validation(raw: dict[str, dict[str, Any]]) -> None:
    r = copy.deepcopy(raw)
    r["solver"]["calibration"]["heading"]["poses"]["B"]["axis_sign"]["tail"] = 1
    _expect(r, "unknown segment")
    r = copy.deepcopy(raw)
    r["solver"]["calibration"]["heading"]["poses"]["B"]["axis_sign"]["pelvis"] = 2
    _expect(r, "sign must be")


@pytest.mark.parametrize(
    ("section", "key", "value", "msg"),
    [
        ("buffers", "capacity_s", 0.0, "capacity_s"),
        ("contacts", "gyro_enter_rads", 5.0, "gyro enter"),
        ("contacts", "acc_dev_enter_ms2", 9.0, "acc_dev enter"),
        ("contacts", "height_enter_m", 1.0, "height enter"),
        ("contacts", "min_stance_ms", -1.0, "min_stance_ms"),
        ("root_kf", "phone_sigma_m", 0.0, "sigmas"),
        ("root_kf", "gravity_ms2", 0.0, "gravity_ms2"),
    ],
)
def test_solver_section_validation(
    raw: dict[str, dict[str, Any]], section: str, key: str, value: Any, msg: str
) -> None:
    raw["solver"][section][key] = value
    _expect(raw, msg)


def test_unsupported_union_and_any_paths() -> None:
    # exercise the generic builder directly on small ad-hoc dataclasses
    from dataclasses import dataclass

    from mocap.config import _build, _convert

    @dataclass
    class Small:
        a: tuple[int, int]
        b: tuple[float, ...]
        c: dict[str, int]
        d: int | None = None

    s = _build(Small, {"a": [1, 2], "b": [1, 2.5], "c": {"k": 1}, "d": None}, "t")
    assert s.a == (1, 2) and s.b == (1.0, 2.5) and s.c == {"k": 1} and s.d is None
    s = _build(Small, {"a": [1, 2], "b": [], "c": {}, "d": 4}, "t")
    assert s.d == 4
    with pytest.raises(ConfigError, match="expected 2 items"):
        _build(Small, {"a": [1], "b": [], "c": {}}, "t")
    with pytest.raises(ConfigError, match="expected a mapping"):
        _build(Small, [], "t")
    with pytest.raises(ConfigError, match="unsupported union"):
        _convert(int | str, 1, "t")
    assert _convert(Any, {"x": [1]}, "t") == {"x": [1]}
