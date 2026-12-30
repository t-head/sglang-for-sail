"""CPU checks of MegaMHC startup sequencing and compile-only safety."""

import unittest
from unittest.mock import Mock, patch

import torch

from sglang.srt.models.deepseek_v4_mega_mhc_warmup import (
    _SENTINEL,
    _compile_bf16_rows,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _DeepGemm:
    mode = 0

    def get_compile_mode(self):
        return self.mode

    def set_compile_mode(self, value):
        self.mode = value


class TestDeepSeekV4MegaMhcWarmup(CustomTestCase):
    def test_cp_warmup_only_prepares_interleaved_extend(self):
        from sglang.srt.environ import envs
        from sglang.srt.layers.cp import base
        from sglang.srt.layers.cp.interleave import is_interleave_extend
        from sglang.srt.models import deepseek_v4_mega_mhc_warmup as warmup
        from sglang.srt.models import deepseek_v4_mhc as mhc

        model, stream, layer = Mock(), Mock(), Mock()
        model.model.layers = [layer]
        for interleave in (False, True):
            with (
                self.subTest(interleave=interleave),
                patch.object(
                    envs.SGLANG_OPT_DSV41_MEGA_MHC_PREFILL, "get", return_value=True
                ),
                patch.object(base, "is_interleave", return_value=interleave),
                patch.object(
                    warmup,
                    "resolve_dsv41_prefill_warmup",
                    return_value=(model, stream, [1]),
                ),
                patch.object(warmup, "_valid_boundary", return_value=True),
                patch.object(
                    mhc,
                    "_can_use_mega_mhc",
                    side_effect=lambda cfg, batch: is_interleave_extend(batch),
                ),
                patch.object(warmup, "_prepare_bf16") as prepare,
            ):
                warmup.prewarm_dsv41_mega_mhc(
                    model=model,
                    chunk_size=4,
                    is_mixed_chunk=False,
                    page_size=1,
                    stream=stream,
                )
                if interleave:
                    prepare.assert_called_once_with(
                        layer.attn_hc, rows=[1], stream=stream
                    )
                else:
                    prepare.assert_not_called()

    def setUp(self):
        super().setUp()
        self.dg = _DeepGemm()
        self.stream = Mock()
        self.out = (torch.full((4, 2), 7.0), torch.full((4, 3), 7.0))
        self.calls = []

    def test_full_domain_then_one_real_launch(self):
        def launch(m):
            self.calls.append((m, self.dg.mode))
            if self.dg.mode == 0:
                for tensor in self.out:
                    tensor[:m].zero_()

        self.assertTrue(
            _compile_bf16_rows(self.dg, launch, range(4, 0, -1), self.out, self.stream)
        )
        self.assertEqual(self.calls, [(1, 1), (4, 1), (3, 1), (2, 1), (1, 0)])
        self.assertEqual(self.dg.mode, 0)
        self.assertEqual(self.stream.synchronize.call_count, 3)
        for tensor in self.out:
            self.assertTrue(bool((tensor[0] == 0).all()))
            self.assertTrue(bool((tensor[1:] == _SENTINEL).all()))

    def test_declines_unexpected_native_execution(self):
        def launch(m):
            self.calls.append((m, self.dg.mode))
            self.out[0][0].zero_()

        self.assertFalse(
            _compile_bf16_rows(self.dg, launch, range(4, 0, -1), self.out, self.stream)
        )
        self.assertEqual(self.calls, [(1, 1)])
        self.assertEqual(self.dg.mode, 0)

    def test_restores_mode_if_sweep_raises(self):
        def launch(m):
            self.calls.append((m, self.dg.mode))
            if m == 4:
                raise RuntimeError("native compile failure")

        with self.assertRaisesRegex(RuntimeError, "native compile failure"):
            _compile_bf16_rows(self.dg, launch, range(4, 0, -1), self.out, self.stream)
        self.assertEqual(self.calls, [(1, 1), (4, 1)])
        self.assertEqual(self.dg.mode, 0)

    def test_declines_a_later_shape_that_writes_output(self):
        def launch(m):
            self.calls.append((m, self.dg.mode))
            if m == 4:
                self.out[1][3].zero_()

        self.assertFalse(
            _compile_bf16_rows(self.dg, launch, range(4, 0, -1), self.out, self.stream)
        )
        self.assertEqual(self.calls, [(1, 1), (4, 1), (3, 1), (2, 1)])
        self.assertEqual(self.dg.mode, 0)

    def test_skips_if_another_compile_mode_is_active(self):
        self.dg.mode = 2
        launch = Mock()
        self.assertFalse(
            _compile_bf16_rows(self.dg, launch, range(4, 0, -1), self.out, self.stream)
        )
        launch.assert_not_called()
        self.assertEqual(self.dg.mode, 2)
        self.assertTrue(bool((self.out[0] == 7).all()))


if __name__ == "__main__":
    unittest.main()
