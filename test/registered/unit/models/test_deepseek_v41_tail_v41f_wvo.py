"""CPU tests for MegaAttention tail-layer ``v41f_wv_o_proj`` direct output.

The decoder replay tail's attention runs as an eager break inside a breakable
CUDA graph, so it writes into a graph-owned output buffer. These tests pin the
SAIL/weight/TP/tail gates, the direct-write output contract, the existing full
prefill path, the runtime fallback, and the eager-break buffer slicing.
"""

import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import deepseek_v4
from sglang.srt.models.deepseek_v4 import MQALayer
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _make_forward_layer(
    *,
    v41f_o_weight=object(),
    attn_tp_size=1,
    n_local_groups=8,
    o_lora_rank=1024,
):
    layer = object.__new__(MQALayer)
    layer.mega_wq_b_permuted = True
    layer._v41f_o_weight = v41f_o_weight
    layer.attn_tp_size = attn_tp_size
    layer.n_local_groups = n_local_groups
    layer.o_lora_rank = o_lora_rank
    layer.wo_b = SimpleNamespace(deepgemm_mxfp8_input=False)
    return layer


def _run_forward_mega(
    layer,
    *,
    rows=4,
    is_sail=True,
    in_tail=True,
):
    q = torch.zeros((rows, 64, 512), dtype=torch.bfloat16)
    sink = torch.zeros(64)
    kwargs = {}
    with (
        mock.patch.object(
            deepseek_v4,
            "get_platform",
            return_value=SimpleNamespace(is_sail=is_sail),
        ),
        mock.patch.object(deepseek_v4, "in_replay_tail_graph", return_value=in_tail),
        mock.patch.object(deepseek_v4, "is_in_breakable_cuda_graph", return_value=True),
        mock.patch.object(
            deepseek_v4, "bcg_deepseek_v4_mega_attention_with_output"
        ) as bcg,
    ):
        out = layer._forward_mega(
            q,
            64,
            sink,
            SimpleNamespace(forward_mode=ForwardMode.EXTEND),
            SimpleNamespace(packed_query_buffer=None),
        )
        bcg.assert_called_once()
        _, captured_q, captured_out, _ = bcg.call_args.args
        assert captured_q is q
        assert captured_out is out
        _ = kwargs
    return out


def _fake_deep_gemm(fn):
    return SimpleNamespace(experimental=SimpleNamespace(v41f_wv_o_proj=fn))


class TestTailV41fWvO(CustomTestCase):
    def test_tail_forward_allocates_direct_hidden_buffer(self):
        layer = _make_forward_layer()
        out = _run_forward_mega(layer)
        self.assertEqual(out.shape, (4, 5120))
        self.assertEqual(out.dtype, torch.bfloat16)

    def test_tail_forward_allocates_bf16_for_non_bf16_query(self):
        layer = _make_forward_layer()
        q = torch.zeros((4, 64, 512), dtype=torch.float16)
        sink = torch.zeros(64)
        with (
            mock.patch.object(
                deepseek_v4,
                "get_platform",
                return_value=SimpleNamespace(is_sail=True),
            ),
            mock.patch.object(deepseek_v4, "in_replay_tail_graph", return_value=True),
            mock.patch.object(
                deepseek_v4, "is_in_breakable_cuda_graph", return_value=True
            ),
            mock.patch.object(
                deepseek_v4, "bcg_deepseek_v4_mega_attention_with_output"
            ) as bcg,
        ):
            out = layer._forward_mega(
                q,
                64,
                sink,
                SimpleNamespace(forward_mode=ForwardMode.EXTEND),
                SimpleNamespace(packed_query_buffer=None),
            )
        bcg.assert_called_once()
        self.assertEqual(out.shape, (4, 5120))
        self.assertEqual(out.dtype, torch.bfloat16)

    def test_tail_gates_fall_back_to_wo_a_buffer(self):
        cases = (
            ("non_sail", _make_forward_layer(), dict(is_sail=False)),
            ("not_tail", _make_forward_layer(), dict(in_tail=False)),
            (
                "no_weight",
                _make_forward_layer(v41f_o_weight=None),
                dict(),
            ),
            (
                "attn_tp_gt_1",
                _make_forward_layer(attn_tp_size=2),
                dict(),
            ),
        )
        for name, layer, flags in cases:
            with self.subTest(name=name):
                out = _run_forward_mega(layer, **flags)
                self.assertEqual(out.shape, (4, 8, 1024))
                self.assertEqual(out.dtype, torch.bfloat16)

    def test_tail_gate_rejects_empty_and_oversized_rows(self):
        layer = _make_forward_layer()
        with (
            mock.patch.object(
                deepseek_v4,
                "get_platform",
                return_value=SimpleNamespace(is_sail=True),
            ),
            mock.patch.object(deepseek_v4, "in_replay_tail_graph", return_value=True),
        ):
            self.assertFalse(layer._v41f_tail_output_enabled(0))
            self.assertTrue(layer._v41f_tail_output_enabled(2048))
            self.assertFalse(layer._v41f_tail_output_enabled(262144))

    def test_mega_core_writes_v41f_directly_into_out(self):
        layer = object.__new__(MQALayer)
        layer.attn_tp_size = 1
        layer._v41f_o_weight = ("o_weight", "o_scale")
        layer.wo_b = SimpleNamespace(deepgemm_mxfp8_input=False)
        layer.mega_wo_a = ("wv_weight", "wv_scale")
        layer.mega_wo_a_recipe = (1, 1, 4096)
        layer.n_local_groups = 8
        layer.compress_ratio = 0
        layer.mega_cos_sin_cache = None
        layer.attn_mqa = object()
        layer._v41f_reported = set()
        layer._log_v41f_projection = lambda *a, **k: None
        rows = 4
        data = torch.empty((rows, 8, 4096), dtype=torch.float8_e4m3fn)
        scale = torch.zeros((rows, 8), dtype=torch.float32)
        q = torch.zeros((rows, 64, 512), dtype=torch.bfloat16)
        out = torch.empty((rows, 5120), dtype=torch.bfloat16)
        sink = torch.zeros(64)
        backend = SimpleNamespace(forward=lambda **kwargs: (data, scale))
        calls = []

        def fake_v41f(x, wv, o, y):
            calls.append((x, wv, o, y))
            y.fill_(3.5)

        with (
            mock.patch.object(
                deepseek_v4.mhc,
                "run_deferred_attn_stats_fork",
                lambda: None,
            ),
            mock.patch.dict(sys.modules, {"deep_gemm": _fake_deep_gemm(fake_v41f)}),
        ):
            result = layer._mega_core(
                q,
                sink,
                SimpleNamespace(forward_mode=ForwardMode.EXTEND),
                backend,
                out=out,
            )
        self.assertIs(result, out)
        self.assertEqual(len(calls), 1)
        x, wv, o, y = calls[0]
        self.assertIs(y, out)
        self.assertIs(wv, layer.mega_wo_a)
        self.assertIs(o, layer._v41f_o_weight)
        self.assertEqual(x[0].shape, (rows, 8, 4096))
        self.assertEqual(x[0].dtype, torch.float8_e4m3fn)
        self.assertEqual(x[1].shape, (rows, 8, 1))
        self.assertEqual(x[1].dtype, torch.float32)
        self.assertTrue(torch.equal(out, torch.full_like(out, 3.5)))

    def test_mega_core_full_prefill_v41f_path_unchanged(self):
        layer = object.__new__(MQALayer)
        layer.attn_tp_size = 1
        layer._v41f_o_weight = ("o_weight", "o_scale")
        layer.wo_b = SimpleNamespace(deepgemm_mxfp8_input=False)
        layer.mega_wo_a = ("wv_weight", "wv_scale")
        layer.mega_wo_a_recipe = (1, 1, 4096)
        layer.n_local_groups = 8
        layer.compress_ratio = 0
        layer.mega_cos_sin_cache = None
        layer.attn_mqa = object()
        layer._v41f_reported = set()
        layer._log_v41f_projection = lambda *a, **k: None
        rows = 4
        data = torch.empty((rows, 8, 4096), dtype=torch.float8_e4m3fn)
        scale = torch.zeros((rows, 8), dtype=torch.float32)
        q = torch.zeros((rows, 64, 512), dtype=torch.bfloat16)
        sink = torch.zeros(64)
        backend = SimpleNamespace(forward=lambda **kwargs: (data, scale))
        calls = []

        def fake_v41f(x, wv, o, y):
            calls.append(y)
            y.fill_(2.5)

        with (
            mock.patch.object(
                deepseek_v4.mhc,
                "run_deferred_attn_stats_fork",
                lambda: None,
            ),
            mock.patch.dict(sys.modules, {"deep_gemm": _fake_deep_gemm(fake_v41f)}),
        ):
            result = layer._mega_core(
                q,
                sink,
                SimpleNamespace(forward_mode=ForwardMode.EXTEND),
                backend,
                allow_mxfp8_output=True,
            )
        self.assertEqual(len(calls), 1)
        self.assertEqual(result.shape, (rows, 5120))
        self.assertIs(result, calls[0])
        self.assertTrue(torch.equal(result, torch.full_like(result, 2.5)))

    def test_mega_core_tail_fallback_when_v41f_contract_fails(self):
        layer = object.__new__(MQALayer)
        layer.attn_tp_size = 1
        layer._v41f_o_weight = ("o_weight", "o_scale")
        layer.wo_b = SimpleNamespace(deepgemm_mxfp8_input=False)
        layer.mega_wo_a = ("wv_weight", "wv_scale")
        layer.mega_wo_a_recipe = (1, 1, 4096)
        layer.n_local_groups = 8
        layer.compress_ratio = 0
        layer.mega_cos_sin_cache = None
        layer.attn_mqa = object()
        layer._v41f_reported = set()
        layer._log_v41f_projection = lambda *a, **k: None
        rows = 4
        data = torch.empty((rows, 8, 4096), dtype=torch.float8_e4m3fn)
        # Wrong scale dtype makes the v41f runtime contract decline.
        scale = torch.zeros((rows, 8), dtype=torch.float16)
        q = torch.zeros((rows, 64, 512), dtype=torch.bfloat16)
        out = torch.zeros((rows, 5120), dtype=torch.bfloat16)
        sink = torch.zeros(64)
        backend = SimpleNamespace(forward=lambda **kwargs: (data, scale))
        layer._project_wo_b = mock.Mock(return_value=torch.full((rows, 5120), 9.0))
        with (
            mock.patch.object(
                deepseek_v4.mhc,
                "run_deferred_attn_stats_fork",
                lambda: None,
            ),
            mock.patch.object(
                deepseek_v4,
                "_fp8_wo_a_einsum",
                return_value=torch.full((rows, 8, 1024), 7.0),
            ) as einsum,
        ):
            result = layer._mega_core(
                q,
                sink,
                SimpleNamespace(forward_mode=ForwardMode.EXTEND),
                backend,
                out=out,
            )
        self.assertIs(result, out)
        einsum.assert_called_once()
        layer._project_wo_b.assert_called_once()
        self.assertTrue(torch.equal(out, torch.full_like(out, 9.0)))

    def test_mega_attention_break_writes_and_zero_pads_output(self):
        layer = SimpleNamespace(
            _mega_core=mock.Mock(
                side_effect=lambda q, sink, batch, backend, out=None: out.fill_(1)
            )
        )
        output = torch.zeros((4, 5120), dtype=torch.bfloat16)
        query = torch.zeros((4, 64, 512), dtype=torch.bfloat16)
        sink = torch.zeros(64)
        batch = SimpleNamespace(global_num_token_non_padded_cpu=3)
        with (
            mock.patch.object(
                deepseek_v4,
                "get_tc_piecewise_forward_context",
                return_value=SimpleNamespace(forward_batch=batch),
            ),
            mock.patch.object(deepseek_v4, "get_attn_backend", return_value=object()),
        ):
            deepseek_v4.deepseek_v4_mega_attention_with_output(
                layer, query, output, sink
            )
        call = layer._mega_core.call_args
        self.assertEqual(call.args[0].shape, (3, 64, 512))
        self.assertEqual(call.kwargs["out"].shape, (3, 5120))
        self.assertTrue(torch.equal(output[:3], torch.ones((3, 5120)).to(output.dtype)))
        self.assertTrue((output[3:] == 0).all())

        output.zero_()
        layer._mega_core.reset_mock()
        batch_zero = SimpleNamespace(global_num_token_non_padded_cpu=0)
        with (
            mock.patch.object(
                deepseek_v4,
                "get_tc_piecewise_forward_context",
                return_value=SimpleNamespace(forward_batch=batch_zero),
            ),
            mock.patch.object(deepseek_v4, "get_attn_backend", return_value=object()),
        ):
            deepseek_v4.deepseek_v4_mega_attention_with_output(
                layer, query, output, sink
            )
        layer._mega_core.assert_not_called()
        self.assertTrue((output == 0).all())


if __name__ == "__main__":
    unittest.main()
