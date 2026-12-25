# SPDX-License-Identifier: Apache-2.0
"""Registered PPU CI entry point for Kimi-K3.1 Mega DSA decode unit tests."""

import sys
from pathlib import Path

import pytest

from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=60, suite="extra-test-1-gpu-ppu")

_UNIT_TEST = (
    Path(__file__).resolve().parents[2]
    / "ppu"
    / "unit"
    / "layers"
    / "attention"
    / "test_kimi_dsa_mega.py"
)


def test_kimi_dsa_mega_suite():
    assert pytest.main(["-q", str(_UNIT_TEST)]) == 0


if __name__ == "__main__":
    sys.exit(pytest.main(["-v", str(_UNIT_TEST)]))
