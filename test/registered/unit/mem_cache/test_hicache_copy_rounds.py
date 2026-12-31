"""The copy-round screen in kvcache/hicache.py must agree with pick_group_bytes()
in kvcacheio/hicache.cuh: a size the screen admits has to compile, and a size the
kernel cannot tile has to be turned away before the JIT ever sees it."""

import pathlib
import unittest
from unittest import mock

from sglang.kernels.ops.kvcache import hicache
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

_HICACHE_CUH = (
    pathlib.Path(__file__).resolve().parents[4]
    / "python/sglang/kernels/jit/csrc/kvcacheio/hicache.cuh"
)


def _screen(
    element_size: int, unroll: int, *, is_hip: bool = False, is_sail: bool = False
) -> bool:
    """Run _tiles_across_lanes() as the given platform would see it."""
    group_bytes = hicache._group_bytes(is_hip=is_hip, is_sail=is_sail)
    with mock.patch.object(hicache, "GROUP_BYTES", group_bytes):
        return hicache._tiles_across_lanes(element_size, unroll)


class TestHiCacheCopyRounds(unittest.TestCase):
    def test_mla_fp8_row_is_admitted_on_rocm_and_sail_only(self):
        # 576 B is MLA's raw-FP8 row (9 x 64 B) and the reason the narrow rounds
        # exist: 128 does not divide it, so ROCm and SAIL admit it via 64 B rounds
        # while the 128-only CUDA screen keeps turning it away.
        unroll = hicache._default_unroll(576)
        self.assertEqual(unroll, 2)
        self.assertTrue(_screen(576, unroll=unroll, is_hip=True))
        self.assertTrue(_screen(576, unroll=unroll, is_sail=True))
        self.assertFalse(_screen(576, unroll=unroll, is_hip=False, is_sail=False))

    def test_hicache_cuh_platform_guard_matches_python_screen(self):
        src = _HICACHE_CUH.read_text(encoding="utf-8")
        self.assertIn(
            "#if defined(USE_ROCM) || defined(SGL_SAIL) || defined(__HGGCCC__)",
            src,
        )

    def test_a_size_128_divides_is_admitted_everywhere(self):
        self.assertTrue(_screen(512, unroll=4, is_hip=True))
        self.assertTrue(_screen(512, unroll=4, is_sail=True))
        self.assertTrue(_screen(512, unroll=4, is_hip=False, is_sail=False))

    def test_an_odd_size_is_turned_away_everywhere(self):
        # 100 B is divisible by no round, so no lane split can cover it.
        self.assertFalse(_screen(100, unroll=4, is_hip=True))
        self.assertFalse(_screen(100, unroll=4, is_sail=True))
        self.assertFalse(_screen(100, unroll=4, is_hip=False, is_sail=False))

    def test_invalid_unroll_is_turned_away(self):
        for unroll in (-1, 0, 3, 5, 7, 33, 64):
            with self.subTest(unroll=unroll):
                self.assertFalse(_screen(576, unroll=unroll, is_hip=True))
                self.assertFalse(_screen(576, unroll=unroll, is_sail=True))

    def test_default_unrolls_use_expected_logical_worker_widths(self):
        cases = ((128, 8), (576, 16), (1152, 32))
        for element_size, expected_lanes in cases:
            with self.subTest(element_size=element_size):
                unroll = hicache._default_unroll(element_size)
                self.assertEqual(hicache.COPY_GROUP_THREADS // unroll, expected_lanes)


if __name__ == "__main__":
    unittest.main()
