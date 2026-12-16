"""Run the native DSV4 paged/state round trips in the one-device PPU suite."""

import sys
from pathlib import Path

import pytest

from sglang.srt.utils.device import is_sail
from sglang.test.ci.ci_register import register_ppu_ci

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from registered.kernels.ops.kvcache.test_page_unified_host_pool import (
    test_dsv4_native_page_unified as test_dsv4_native_page_unified,
)

register_ppu_ci(est_time=60, suite="extra-test-1-gpu-ppu")
pytestmark = pytest.mark.skipif(not is_sail(), reason="requires a PPU")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
