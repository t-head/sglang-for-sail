"""CPU checks for the PPU Router's fixed-chunk eager warmup domain."""

import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.models.deepseek_v4_router_warmup import (
    prepare_router,
    router_prefill_rows,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def plan(chunk_size=33, **overrides):
    kwargs = dict(
        cp_size=4,
        interleave=True,
        attn_tp=1,
        attn_dp=1,
        tp=4,
        ep=4,
        page_size=64,
        moe_backend="megamoe",
    )
    kwargs.update(overrides)
    return router_prefill_rows(chunk_size, **kwargs)


class TestRouterPrefillRows(CustomTestCase):
    def test_interleave_uses_physical_extent_and_gather(self):
        self.assertEqual(list(plan(32)), [4, 8])
        self.assertEqual(list(plan(33)), [4, 8, 12])
        self.assertEqual(list(plan(33, moe_backend="none")), [16, 32, 48])

    def test_megamoe_dp_covers_each_eager_rank_row_count(self):
        self.assertEqual(
            plan(128, cp_size=1, interleave=False, attn_dp=4), range(1, 129)
        )

    def test_unsupported_topologies_and_limits_do_not_warm(self):
        cases = (
            (None, {}),
            (-1, {}),
            (3, {}),
            (128, {"interleave": False}),
            (128, {"moe_backend": "ascend_ops"}),
            (128, {"cp_size": 1, "attn_dp": 4, "moe_backend": "none"}),
            (128, {"cp_size": 1, "attn_dp": 4, "ep": 2}),
            (127, {"cp_size": 1, "attn_dp": 4}),
            (1 << 20, {"cp_size": 7, "moe_backend": "none"}),
        )
        for chunk, overrides in cases:
            with self.subTest(chunk=chunk, overrides=overrides):
                self.assertFalse(plan(chunk, **overrides))


class TestRouterWarmupBudget(CustomTestCase):
    def setUp(self):
        super().setUp()
        device = SimpleNamespace(type="cuda")
        self.stream = SimpleNamespace(device=device, synchronize=Mock())
        weight = SimpleNamespace(
            device=device,
            dtype="bf16",
            shape=(384, 5120),
            is_contiguous=lambda: True,
            element_size=lambda: 2,
        )

        class MockGate:
            tiny_router_gemm_max_tokens = 8

        gate = MockGate()
        gate.weight = weight
        self.layers = [SimpleNamespace(mlp=SimpleNamespace(gate=gate, is_hash=False))]
        self.cuda = SimpleNamespace(
            device=lambda _: nullcontext(),
            current_stream=lambda: self.stream,
            stream=lambda _: nullcontext(),
            is_current_stream_capturing=lambda: False,
            mem_get_info=Mock(return_value=(1 << 30, 1 << 30)),
        )
        self.torch = SimpleNamespace(
            cuda=self.cuda,
            zeros=Mock(side_effect=lambda shape, **_: range(shape[0])),
            inference_mode=nullcontext,
            bfloat16="bf16",
            float32="fp32",
            OutOfMemoryError=type("FakeCudaOOM", (RuntimeError,), {}),
        )
        self.gemm = Mock(
            side_effect=lambda x, w: SimpleNamespace(
                dtype="fp32", shape=(len(x), w.shape[0])
            )
        )
        self.enterContext(
            patch.dict(
                sys.modules,
                {
                    "torch": self.torch,
                    "sglang.kernels.ops.gemm": SimpleNamespace(
                        bf16_fp32=SimpleNamespace(
                            _linear_bf16_fp32_algo="cublas",
                            linear_bf16_fp32=self.gemm,
                        )
                    ),
                    "sglang.srt.models": SimpleNamespace(
                        deepseek_v2=SimpleNamespace(
                            _is_cuda=True,
                            _use_aiter=False,
                            get_exec=lambda: SimpleNamespace(
                                deterministic=SimpleNamespace(
                                    enable_deterministic_inference=False
                                )
                            ),
                            MoEGate=MockGate,
                            use_intel_amx_backend=lambda _: False,
                        )
                    ),
                },
            )
        )

    def test_original_cp4_chunk_keeps_all_non_tiny_shapes(self):
        rows = plan(16384)
        prepare_router(self.layers, rows=rows, stream=self.stream)
        self.assertEqual(
            [len(call.args[0]) for call in self.gemm.call_args_list], list(rows[2:])
        )
        self.stream.synchronize.assert_called_once()

    def test_large_dp_sweeps_skip_before_allocation(self):
        for chunk in (16384, 1 << 20):
            with self.subTest(chunk=chunk):
                rows = plan(chunk, cp_size=1, interleave=False, attn_dp=4)
                self.assertTrue(rows)
                with self.assertLogs(level="WARNING") as logs:
                    prepare_router(self.layers, rows=rows, stream=self.stream)
                self.assertIn("GEMM rows over", logs.output[0])
        self.cuda.mem_get_info.assert_not_called()
        self.torch.zeros.assert_not_called()
        self.gemm.assert_not_called()

    def test_memory_guard_includes_output_and_reserve(self):
        rows = plan(64)
        required = (256 << 20) + rows[-1] * (5120 * 2 + 384 * 4)
        self.cuda.mem_get_info.return_value = (required - 1, required)
        with self.assertLogs(level="WARNING"):
            prepare_router(self.layers, rows=rows, stream=self.stream)
        self.torch.zeros.assert_not_called()
        self.gemm.assert_not_called()

    def test_oom_is_optional_but_other_runtime_errors_propagate(self):
        self.gemm.side_effect = self.torch.OutOfMemoryError("test OOM")
        with self.assertLogs(level="WARNING"):
            prepare_router(self.layers, rows=plan(64), stream=self.stream)
        self.gemm.assert_called_once()
        self.stream.synchronize.assert_called_once()
        self.gemm.side_effect = RuntimeError("bad kernel result")
        with self.assertRaisesRegex(RuntimeError, "bad kernel result"):
            prepare_router(self.layers, rows=plan(64), stream=self.stream)


if __name__ == "__main__":
    unittest.main()
