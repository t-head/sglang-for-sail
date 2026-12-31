import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch.nn import functional as F

from sglang.srt.layers import engram as engram_module
from sglang.srt.layers.engram import Engram, _PPUEngramWKV
from sglang.srt.layers.quantization import unquant
from sglang.test.test_utils import CustomTestCase


@unittest.skipUnless(
    unquant._PPU_BF16_DENSE_DEVICE_SM == 89
    and unquant.deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM,
    "requires M890 and DeepGEMM",
)
class TestEngramWKV(CustomTestCase):
    @torch.inference_mode()
    def test_device_wkv_row_cache_graph_dense_compact_and_hits(self):
        from sglang.kernels.ops.embeddings.engram_wkv_row_cache import (
            EngramWkvRowCache,
            Kernels,
        )
        from sglang.kernels.ops.gemm.ppu_b64_dispatch import ppu_b64_cu_count

        device = torch.device("cuda")
        cu_count = ppu_b64_cu_count(device)
        if cu_count is None:
            self.skipTest("requires SM89 with 36 or 39 CUs")
        # Real Engram has already allocated tensors before loading the module.
        keys = torch.zeros((256, 4), dtype=torch.int64, device=device)
        try:
            kernels = Kernels(cu_count=cu_count)
        except FileNotFoundError as exc:
            self.skipTest(str(exc))
        self.assertEqual(kernels.dispatch[b"engram_dense_miss"][1], cu_count)
        self.assertEqual(kernels.dispatch[b"engram_compact_miss"][1], 35)

        row = torch.randn((1, 6144), dtype=torch.bfloat16, device=device) * 0.01
        x = row.repeat(256, 1)
        weight = torch.randn((25600, 6144), dtype=torch.bfloat16, device=device) * 0.01
        cache = EngramWkvRowCache(device, keys.shape[1], kernels)
        cache.project(keys, x, weight)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out, misses = cache.project(keys, x, weight)

        def check(expected_misses):
            graph.replay()
            torch.cuda.synchronize()
            self.assertEqual(misses.item(), expected_misses)
            torch.testing.assert_close(out, F.linear(x, weight), rtol=0.02, atol=0.02)

        cache.reset()
        check(256)
        check(0)
        keys[:8, 0] = torch.arange(1, 9, dtype=keys.dtype, device=device)
        x[:8].normal_(std=0.01)
        check(8)
        cache.reset()
        check(256)

    @torch.inference_mode()
    def test_markov_midrange_replay_and_fallback(self):
        from sglang.srt.models import deepseek_v4_dspark as dspark
        from sglang.srt.models.deepseek_v4_dspark import DSparkV4MarkovHead

        with torch.device("cuda"):
            w = torch.randn(129280, 256, dtype=torch.bfloat16)
            x = torch.randn(128, 256, dtype=torch.bfloat16)
            ids = torch.arange(128)
        head = SimpleNamespace(
            _tp_shard=SimpleNamespace(org_vocab_start=0, org_vocab_end=w.shape[0]),
            _opt_markov_w2_bf16=True,
            _opt_markov_w2_deepgemm=True,
            _markov_w2_warmup=lambda: (16, 32, 63, 64, 128),
            get_prev_embeddings=lambda t: x[: t.shape[0]],
            markov_w2=SimpleNamespace(weight=w),
        )

        def run(rows):
            y, state = DSparkV4MarkovHead.step_bias(
                head, ids[:rows], hidden_states=None, state=ids
            )
            self.assertIs(state, ids)
            return y

        with patch.object(
            dspark, "sail_deepgemm_bf16_linear", wraps=dspark.sail_deepgemm_bf16_linear
        ) as project:
            for rows in (64, 128, 16, 32, 63):
                project.reset_mock()
                torch.testing.assert_close(
                    run(rows), F.linear(x[:rows], w), rtol=0.02, atol=0.02
                )
                project.assert_called_once()
                self.assertEqual(
                    project.call_args.kwargs["warmup_m_list"], head._markov_w2_warmup()
                )
            head._opt_markov_w2_deepgemm = False
            project.reset_mock()
            torch.testing.assert_close(run(64), F.linear(x[:64], w))
            project.assert_not_called()
        head._opt_markov_w2_deepgemm = True
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            y = run(64)
        x.normal_()
        graph.replay()
        torch.testing.assert_close(y, F.linear(x[:64], w), rtol=0.02, atol=0.02)

    @torch.inference_mode()
    def test_large_wkv(self):
        import deep_gemm

        with torch.device("cuda"):
            layer = _PPUEngramWKV(6144, 25600, bias=False, params_dtype=torch.bfloat16)
            layer.weight.normal_(std=0.01)
            x = torch.randn(1024, 6144, dtype=torch.bfloat16)
        with patch.object(
            deep_gemm, "bf16_gemm_nt", wraps=deep_gemm.bf16_gemm_nt
        ) as op:
            y, _ = layer(x)
            op.assert_called_once()
            torch.testing.assert_close(
                y, F.linear(x, layer.weight), rtol=0.02, atol=0.02
            )
            for rows in (320, 512):
                y, _ = layer(x[:rows])
                torch.testing.assert_close(
                    y, F.linear(x[:rows], layer.weight), rtol=0.02, atol=0.02
                )
            self.assertEqual(op.call_count, 3)
            for rows in (513, 1023):
                y, _ = layer(x[:rows])
                torch.testing.assert_close(
                    y, F.linear(x[:rows], layer.weight), rtol=0.02, atol=0.02
                )

    @torch.inference_mode()
    def test_graph_and_fallback(self):
        import deep_gemm

        with torch.device("cuda"):
            layer = _PPUEngramWKV(6144, 25600, bias=False, params_dtype=torch.bfloat16)
            layer.weight.normal_(std=0.01)
            x = torch.randn(32, 6144, dtype=torch.bfloat16)

        with patch.object(
            deep_gemm, "bf16_gemm_nt", wraps=deep_gemm.bf16_gemm_nt
        ) as op:
            y, bias = layer(x)
            self.assertIsNone(bias)
            op.assert_called_once()
            torch.testing.assert_close(
                y, F.linear(x, layer.weight), rtol=0.02, atol=0.02
            )
            result, _ = layer(x[:0])
            torch.testing.assert_close(result, F.linear(x[:0], layer.weight))
            with patch.object(
                unquant, "is_batch_invariant_mode_enabled", return_value=True
            ):
                layer(x)
            op.assert_called_once()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replayed, _ = layer(x)
        for _ in range(3):
            x.normal_()
            graph.replay()
            torch.testing.assert_close(
                replayed, F.linear(x, layer.weight), rtol=0.02, atol=0.02
            )


class TestEngramWKVControls(CustomTestCase):
    def test_ordinary_wkv_respects_hooks_and_profiler(self):
        layer = _PPUEngramWKV(8, 16, bias=False, params_dtype=torch.bfloat16)
        x = torch.zeros((2, 8), dtype=torch.bfloat16)
        fast = torch.ones((2, 16), dtype=torch.bfloat16)
        dense = torch.zeros_like(fast)
        with (
            patch.object(
                engram_module, "try_ppu_engram_wkv_bf16", return_value=fast
            ) as project,
            patch.object(
                engram_module.ReplicatedLinear, "forward", return_value=(dense, None)
            ),
        ):
            self.assertIs(layer(x)[0], fast)
            project.assert_called_once_with(layer, x)
            project.reset_mock()
            hook = Mock(return_value=None)
            with layer.register_forward_pre_hook(hook):
                self.assertIs(layer(x)[0], dense)
            hook.assert_called_once()
            with patch.object(torch.autograd, "_profiler_enabled", return_value=True):
                self.assertIs(layer(x)[0], dense)
            project.assert_not_called()

    def test_second_engram_lookahead_buckets(self):
        from sglang.srt.models.deepseek_v4 import _can_lookahead_second_engram

        mode = Mock()
        mode.is_target_verify.return_value = True
        batch = SimpleNamespace(
            forward_mode=mode, ragged_verify_layout=None, engram_staged_rows=None
        )
        for bs in (8, 16, 32, 64, 128, 256):
            batch.batch_size = bs
            ids = torch.empty((4 * bs, 2, 24), dtype=torch.int64)
            self.assertTrue(_can_lookahead_second_engram(batch, ids))
            self.assertFalse(_can_lookahead_second_engram(batch, ids[:-1]))
        batch.batch_size = 48
        self.assertFalse(_can_lookahead_second_engram(batch, ids[:192]))
        batch.batch_size = 256
        self.assertFalse(_can_lookahead_second_engram(batch, None))
        for field in ("ragged_verify_layout", "engram_staged_rows"):
            setattr(batch, field, object())
            self.assertFalse(_can_lookahead_second_engram(batch, ids))
            setattr(batch, field, None)
        mode.is_target_verify.return_value = False
        self.assertFalse(_can_lookahead_second_engram(batch, ids))

    def test_cu_dispatch(self):
        from sglang.kernels.ops.gemm.ppu_b64_dispatch import ppu_b64_cu_count

        for sm, count, expected in (
            ((8, 9), 36, 36),
            ((8, 9), 39, 39),
            ((8, 9), 40, None),
            ((8, 0), 39, None),
        ):
            props = SimpleNamespace(
                major=sm[0], minor=sm[1], multi_processor_count=count
            )
            with patch.object(torch.cuda, "get_device_properties", return_value=props):
                self.assertEqual(ppu_b64_cu_count(torch.device("cuda")), expected)

    def test_lookahead_split_default_and_dense_fallback(self):
        from sglang.kernels.ops.gemm import ppu_bf16_projection

        switch = "SGLANG_EXPERIMENT_PPU_DSV41_SECOND_ENGRAM_WKV_SPLIT"
        parts = tuple(torch.tensor([[i]], dtype=torch.bfloat16) for i in range(4))
        dense = torch.zeros((1, 4), dtype=torch.bfloat16)
        chunks = (object(), object(), object(), object())

        class Projection:
            def __call__(self, activation):
                return dense, None

        wkv = Projection()
        wkv.bias = None
        wkv.quant_method = object.__new__(unquant.UnquantizedLinearMethod)
        wkv.weight = SimpleNamespace(
            shape=(25600, 6144),
            dtype=torch.bfloat16,
            is_contiguous=lambda: True,
            split=Mock(return_value=chunks),
        )
        layer = SimpleNamespace(wkv=wkv)
        for flag, rows, cu_count, partial in (
            (None, 256, 36, False),
            ("0", 256, 36, False),
            (None, 512, 36, False),
            (None, 256, 39, False),
            (None, 256, 36, True),
        ):
            with self.subTest(flag=flag, rows=rows, cu_count=cu_count, partial=partial):
                activation = SimpleNamespace(
                    shape=(rows, 6144),
                    dtype=torch.bfloat16,
                    is_cuda=True,
                    is_contiguous=lambda: True,
                    device=torch.device("cuda"),
                )
                results = (parts[0], None) if partial else parts
                props = SimpleNamespace(multi_processor_count=cu_count)
                with (
                    patch.dict(engram_module.os.environ),
                    patch.object(engram_module, "_PPUEngramWKV", Projection),
                    patch.object(
                        torch.cuda, "get_device_properties", return_value=props
                    ),
                    patch.object(
                        ppu_bf16_projection, "try_bf16_projection", side_effect=results
                    ) as project,
                ):
                    if flag is None:
                        engram_module.os.environ.pop(switch, None)
                    else:
                        engram_module.os.environ[switch] = flag
                    output = Engram.project_lookahead_wkv(layer, activation)
                if flag == "0" or rows != 256 or cu_count != 36:
                    self.assertIs(output, dense)
                    project.assert_not_called()
                elif partial:
                    self.assertIs(output, dense)
                    self.assertEqual(project.call_count, 2)
                else:
                    torch.testing.assert_close(output, torch.cat(parts, dim=1))
                    self.assertEqual(project.call_count, 4)

    def test_prepared_projection_skips_lookup_and_projection(self):
        x = torch.empty((1, 4, 8))
        kv = torch.empty((1, 40))
        layer = SimpleNamespace(
            image_token_id=None,
            q_weight=object(),
            k_weight=object(),
            eps=1e-6,
            clamp_value=1e-6,
            embed_rows=Mock(),
            wkv=Mock(),
        )
        with patch.object(engram_module, "engram_gate", return_value=x) as gate:
            actual = Engram.forward(layer, x, None, input_ids=None, prepared_kv=kv)
        self.assertIs(actual, x)
        self.assertIs(gate.call_args.args[1], kv)
        layer.embed_rows.assert_not_called()
        layer.wkv.assert_not_called()

    def test_unavailable_cache_uses_dense_wkv(self):
        layer = SimpleNamespace(
            embed=SimpleNamespace(staged_by_scheduler=False),
            layer_hash_index=0,
            _wkv_row_cache_enabled=True,
            _cached_verify_wkv=Mock(return_value=None),
            embed_rows=Mock(return_value=torch.empty((1, 2, 8))),
            wkv=Mock(return_value=(torch.empty((1, 40)), None)),
            image_token_id=None,
            q_weight=object(),
            k_weight=object(),
            eps=1e-6,
            clamp_value=1e-6,
        )
        x = torch.empty((1, 4, 8))
        with patch.object(engram_module, "engram_gate", return_value=x) as gate:
            self.assertIs(Engram.forward(layer, x, None, input_ids=None), x)
        layer._cached_verify_wkv.assert_called_once()
        layer.wkv.assert_called_once()
        self.assertIs(gate.call_args.args[1], layer.wkv.return_value[0])


if __name__ == "__main__":
    unittest.main()
