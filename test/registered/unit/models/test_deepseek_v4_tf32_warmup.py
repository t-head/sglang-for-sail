import unittest

import torch

from sglang.srt.models.deepseek_v4_tf32_warmup import _compile_rows, tf32_prefill_rows
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _DeepGemm:
    def __init__(self, fail=False):
        self.mode = 0
        self.fail = fail
        self.calls = []

    def get_compile_mode(self):
        return self.mode

    def set_compile_mode(self, mode):
        self.mode = mode

    def tf32_hc_prenorm_gemm(self, x, weight, dot, sq, *, num_splits):
        self.calls.append((self.mode, x, weight, dot, sq, num_splits))
        if self.fail:
            raise RuntimeError("compile failed")


class _Stream:
    def __init__(self):
        self.syncs = 0

    def synchronize(self):
        self.syncs += 1


class TestDeepSeekV4TF32Warmup(CustomTestCase):
    @staticmethod
    def _rows(chunk, *, cp=1, interleave=True, backend="megamoe", minimum=1):
        return tf32_prefill_rows(
            chunk,
            cp_size=cp,
            interleave=interleave,
            attn_tp=1,
            attn_dp=4,
            tp=4,
            ep=4,
            page_size=64,
            moe_backend=backend,
            min_rows=minimum,
        )

    def test_cp_uses_local_padded_bound_and_includes_exact_tails(self):
        # ceil(16385 / 4) = 4097 logical rows, padded to 4100.
        for backend in ("megamoe", "none", "deepep", "mori"):
            rows = self._rows(16385, cp=4, backend=backend)
            self.assertEqual(rows, range(4100, 0, -1))
            self.assertIn(4096, rows)
            self.assertIn(4097, rows)
        self.assertFalse(self._rows(16385, cp=4, interleave=False))
        self.assertFalse(self._rows(2, cp=4))

    def test_static_dp_and_fallback_lower_bound(self):
        self.assertEqual(self._rows(2048, minimum=1024), range(2048, 1023, -1))
        self.assertFalse(self._rows(512, minimum=1024))
        self.assertFalse(self._rows(2049))
        self.assertFalse(self._rows(2048, backend="deepep"))
        self.assertFalse(self._rows(None))

    def test_compile_order_split_axis_and_mode_restore(self):
        weight = torch.empty((24, 16), dtype=torch.float32)
        x = torch.empty((4, 16), dtype=torch.bfloat16)
        dot = torch.empty((4, 24), dtype=torch.float32)
        sq = torch.empty((4,), dtype=torch.float32)
        dg = _DeepGemm()
        stream = _Stream()
        _compile_rows(dg, range(4, 1, -1), weight, x, dot, sq, stream)
        self.assertEqual([call[1].shape[0] for call in dg.calls], [4, 3, 2])
        self.assertEqual(dg.mode, 0)
        self.assertEqual(stream.syncs, 1)
        for mode, lhs, rhs, out, sums, splits in dg.calls:
            m = lhs.shape[0]
            self.assertEqual(mode, 1)
            self.assertIs(rhs, weight)
            self.assertEqual(splits, 1)
            self.assertEqual(out.shape, (1, m, 24))
            self.assertEqual(out.stride(), (m * 24, 24, 1))
            self.assertEqual(sums.shape, (1, m))
            self.assertEqual(sums.stride(), (m, 1))

    def test_compile_error_restores_previous_mode(self):
        dg = _DeepGemm(fail=True)
        dg.mode = 2
        weight = torch.empty((24, 16))
        x = torch.empty((4, 16))
        dot = torch.empty((4, 24))
        sq = torch.empty((4,))
        with self.assertRaisesRegex(RuntimeError, "compile failed"):
            _compile_rows(dg, range(4, 1, -1), weight, x, dot, sq, _Stream())
        self.assertEqual(dg.mode, 2)


if __name__ == "__main__":
    unittest.main()
