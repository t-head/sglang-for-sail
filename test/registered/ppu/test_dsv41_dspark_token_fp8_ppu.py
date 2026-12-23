"""PPU regressions for DSpark per-token FP8 pre-quant reuse.

CommitKvProj and DSparkAttention quantize the same hidden rows for several
qualifying FP8 projections. These tests pin that the shared quantization runs
once and reproduces each projection's standalone result bit for bit, including
under CUDA graph capture and replay.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=120, suite="extra-test-1-gpu-ppu")


def _make_per_channel_fp8_linear(in_features: int, out_features: int, seed: int):
    import torch

    from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8
    from sglang.srt.layers.quantization.w8a8_fp8 import (
        W8A8Fp8Config,
        W8A8Fp8LinearMethod,
    )

    torch.manual_seed(seed)
    w_bf16 = (
        torch.randn((out_features, in_features), device="cuda", dtype=torch.float32)
        * 0.02
    ).bfloat16()
    w_q, w_s = sglang_per_token_quant_fp8(w_bf16)

    method = W8A8Fp8LinearMethod(W8A8Fp8Config(is_checkpoint_fp8_serialized=True))

    class _Linear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.quant_method = method
            self.weight = torch.nn.Parameter(w_q.t(), requires_grad=False)
            self.weight_scale = torch.nn.Parameter(
                w_s.contiguous(), requires_grad=False
            )
            self.bias = None

        def forward(self, x):
            return self.quant_method.apply(self, x, self.bias), None

    return _Linear()


class TestDSparkTokenFP8DedupPPU(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest("torch is not installed")
        if not torch.cuda.is_available():
            raise unittest.SkipTest("PPU is required")
        from sglang.srt.utils.device import is_sail

        if not is_sail():
            raise unittest.SkipTest("SAIL is required for DSpark token-FP8 reuse")
        cls.torch = torch

    def setUp(self):
        super().setUp()
        from sglang.srt.runtime_context import get_context

        context = get_context().override_server_args(model_path="dummy")
        context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)
        from sglang.srt.environ import envs

        # Mirror platform_hook.py on SAIL so apply_fp8_linear routes the
        # per-channel FP8 projections through DeepGEMM.
        dense_ctx = envs.SGLANG_SAIL_DEEPGEMM_DENSE.override(True)
        dense_ctx.__enter__()
        self.addCleanup(dense_ctx.__exit__, None, None, None)

    def test_dspark_commit_kv_proj_prequant_reuse_exact(self):
        torch = self.torch
        from sglang.kernels.ops.quantization import fp8_kernel
        from sglang.kernels.ops.speculative.dspark.dspark_draft_model import (
            CommitKvProj,
        )
        from sglang.srt.layers.quantization import fp8_utils

        wkv_linears = [
            _make_per_channel_fp8_linear(5120, 576, seed=200 + i) for i in range(3)
        ]

        with torch.no_grad():
            for rows in (64, 192, 256):
                with self.subTest(rows=rows):
                    torch.manual_seed(500 + rows)
                    main_x = torch.randn(
                        (rows, 5120), device="cuda", dtype=torch.bfloat16
                    )
                    # Reference: 3 separate linear calls (3x quant).
                    ref_outs = [linear(main_x)[0] for linear in wkv_linears]

                    # Optimized CommitKvProj: 1x quant reused 3 times, bit-exact.
                    quant_calls = []
                    orig_quant = fp8_kernel.sglang_per_token_quant_fp8

                    def _spy_quant(*a, **kw):
                        quant_calls.append(a[0].shape)
                        return orig_quant(*a, **kw)

                    with (
                        patch.object(
                            fp8_kernel,
                            "sglang_per_token_quant_fp8",
                            side_effect=_spy_quant,
                        ),
                        patch.object(
                            fp8_utils,
                            "sglang_per_token_quant_fp8",
                            side_effect=AssertionError(
                                "apply_fp8_linear must not re-quantize"
                            ),
                        ),
                    ):
                        opt_outs = CommitKvProj.execute(
                            main_x=main_x, wkv_linears=wkv_linears
                        )
                    torch.cuda.synchronize()

                    self.assertEqual(len(quant_calls), 1)
                    self.assertEqual(len(opt_outs), 3)
                    for ref, opt in zip(ref_outs, opt_outs):
                        self.assertTrue(torch.equal(ref, opt))

    def test_dspark_attention_shared_q_kv_prequant_exact(self):
        torch = self.torch
        from sglang.kernels.ops.quantization import fp8_kernel
        from sglang.srt.layers.quantization import fp8_utils
        from sglang.srt.models import deepseek_v4_dspark as dspark_mod
        from sglang.srt.models.deepseek_v4_dspark import DSparkAttention

        wkv = _make_per_channel_fp8_linear(5120, 576, seed=301)
        wq_a = _make_per_channel_fp8_linear(5120, 1536, seed=302)

        with torch.no_grad():
            for rows in (64, 192):
                for use_multi_stream in (False, True):
                    with self.subTest(rows=rows, multi_stream=use_multi_stream):
                        torch.manual_seed(600 + rows)
                        hidden_states = torch.randn(
                            (rows, 5120), device="cuda", dtype=torch.bfloat16
                        )
                        ref_kv, _ = wkv(hidden_states)
                        ref_q, _ = wq_a(hidden_states)

                        alt_stream = torch.cuda.Stream() if use_multi_stream else None
                        recorded = {}

                        class _StopAfterProj(RuntimeError):
                            pass

                        class _FakeAttnBackend:
                            def forward(self, *, q, k, v, **kwargs):
                                recorded["q"] = q
                                recorded["kv"] = k
                                raise _StopAfterProj()

                        attn = DSparkAttention.__new__(DSparkAttention)
                        torch.nn.Module.__init__(attn)
                        attn.fuse_wqa_wkv = False
                        attn.wkv = wkv
                        attn.wq_a = wq_a
                        attn.rope_head_dim = 64
                        attn.n_local_heads = 64
                        attn.head_dim = 576
                        attn.q_head_norm = False
                        attn.attn_sink = None
                        attn.attn = SimpleNamespace()
                        attn.alt_streams = (
                            [alt_stream] if alt_stream is not None else None
                        )
                        attn._multi_stream_bs_limit = 256
                        attn._store_block_kv = lambda **kw: None
                        attn._compute_q = lambda x, pos, q_out=None: wq_a(x)[0]

                        self.assertTrue(attn._can_share_q_kv_token_fp8())

                        quant_calls = []
                        orig_quant = fp8_kernel.sglang_per_token_quant_fp8

                        def _spy_quant(*a, **kw):
                            quant_calls.append(a[0].shape)
                            return orig_quant(*a, **kw)

                        fwd_batch = SimpleNamespace(
                            forward_mode=SimpleNamespace(is_idle=lambda: False)
                        )
                        positions = torch.arange(rows, device="cuda", dtype=torch.int64)
                        with (
                            patch.object(
                                dspark_mod,
                                "_resolve_dspark_pool",
                                return_value=SimpleNamespace(uniform_fp8=False),
                            ),
                            patch.object(
                                dspark_mod,
                                "get_is_capture_mode",
                                return_value=use_multi_stream,
                            ),
                            patch(
                                "sglang.srt.model_executor.forward_context.get_attn_backend",
                                return_value=_FakeAttnBackend(),
                            ),
                            patch.object(
                                fp8_kernel,
                                "sglang_per_token_quant_fp8",
                                side_effect=_spy_quant,
                            ),
                            patch.object(
                                fp8_utils,
                                "sglang_per_token_quant_fp8",
                                side_effect=AssertionError(
                                    "wkv and wq_a must reuse shared pre-quant"
                                ),
                            ),
                        ):
                            with self.assertRaises(_StopAfterProj):
                                attn.forward(positions, hidden_states, fwd_batch)
                        torch.cuda.synchronize()

                        self.assertEqual(len(quant_calls), 1)
                        self.assertTrue(torch.equal(ref_kv, recorded["kv"]))
                        self.assertTrue(torch.equal(ref_q, recorded["q"]))

    def test_dspark_commit_kv_proj_graph_replay(self):
        torch = self.torch
        from sglang.kernels.ops.speculative.dspark.dspark_draft_model import (
            CommitKvProj,
        )

        wkv_linears = [
            _make_per_channel_fp8_linear(5120, 576, seed=410 + i) for i in range(3)
        ]

        for rows in (32, 64, 256):
            with self.subTest(rows=rows):
                main_x = torch.randn((rows, 5120), device="cuda", dtype=torch.bfloat16)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())

                with torch.no_grad(), torch.cuda.stream(stream):
                    for _ in range(3):
                        _ = CommitKvProj.execute(main_x=main_x, wkv_linears=wkv_linears)
                torch.cuda.current_stream().wait_stream(stream)

                graph = torch.cuda.CUDAGraph()
                with torch.no_grad(), torch.cuda.graph(graph, stream=stream):
                    kvs_g = CommitKvProj.execute(main_x=main_x, wkv_linears=wkv_linears)

                for factor in (1.0, 0.5, -0.75):
                    main_x.mul_(factor)
                    graph.replay()
                    torch.cuda.synchronize()

                    with torch.no_grad():
                        kvs_ref = [line(main_x)[0] for line in wkv_linears]
                    torch.cuda.synchronize()

                    for kg, kr in zip(kvs_g, kvs_ref):
                        self.assertTrue(torch.equal(kg, kr))


if __name__ == "__main__":
    unittest.main()
