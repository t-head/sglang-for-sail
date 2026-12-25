"""Fixtures for opt-in release candidates on dedicated PPU test resources."""

import json
import os
from contextlib import contextmanager
from pathlib import Path

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--ppu-recipes", help="JSON file containing feature-specific recipes"
    )


@pytest.fixture(scope="session", autouse=True)
def require_ppu():
    from sglang.srt.utils.device import is_sail

    if not is_sail():
        pytest.skip("requires a PPU runtime")


@pytest.fixture(scope="session")
def recipes(pytestconfig):
    filename = pytestconfig.getoption("--ppu-recipes") or os.getenv(
        "PPU_REVIEW_RECIPES"
    )
    data = json.loads(Path(filename).read_text()) if filename else {}

    def get(key):
        if key not in data:
            pytest.skip(f"{key}: no checkpoint/topology recipe configured")
        return data[key]

    return get


@pytest.fixture
def serve():
    from sglang.test.test_utils import (
        DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
        find_available_port,
        popen_launch_server,
        terminate_and_kill_process_tree,
    )

    @contextmanager
    def launch(spec, extra=()):
        url = f"http://127.0.0.1:{find_available_port(28700)}"
        process = popen_launch_server(
            spec["model"],
            url,
            timeout=spec.get("timeout", DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH),
            other_args=[*spec.get("args", []), *extra],
            env=spec.get("env", {}),
        )
        try:
            yield url
        finally:
            terminate_and_kill_process_tree(process)

    return launch
