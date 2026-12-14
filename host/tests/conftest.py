"""Shared pytest configuration.

``@pytest.mark.slow`` marks long scenarios (multi-minute simulations, full reference-log replays).
They are skipped by default; run them with ``pytest --runslow`` (or only them: ``pytest --runslow
-m slow``).
"""

from __future__ import annotations

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--runslow", action="store_true", default=False, help="run slow scenarios")


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "slow: long scenario, skipped unless --runslow is given")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--runslow"):
        return
    skip = pytest.mark.skip(reason="slow scenario: use --runslow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
