"""Single-PPU unit tests for MegaMHC dual-output FP8 (all rows) and DSpark
duplicate-quant elimination.

Covers:
1. MegaMHC dual-output FP8 numerical alignment across 32/64/128/192/256/512/4096 rows
   plus edge cases (odd rows, zero rows, tiny values).
2. Downstream apply_fp8_linear / W8A8Fp8LinearMethod skipping standalone quantization.
3. DeepseekV2MoE._forward_shared_experts consuming _ppu_mhc_shared_token_fp8 and
   falling back cleanly on copied/sliced tensors or disabled env flag.
4. DSpark CommitKvProj (3 stages) and DSparkAttention (wkv + wq_a, single-stream and
   multi-stream) pre-quant reuse: bit-for-bit identical outputs with 1x quant call.
5. CUDA Graph capture & replay with changing inputs for both MegaMHC dual-output FP8
   and DSpark pre-quant reuse.

MegaMHC tests need the DeepGEMM mega_mhc native y_token_sf binding; DSpark reuse
only needs its linear layers to qualify, so it is gated separately.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=300, suite="extra-test-1-gpu-ppu")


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


def _extend_batch(global_num_token_non_padded_cpu=None):
    return SimpleNamespace(
        forward_mode=SimpleNamespace(
            is_extend=lambda: True,
            is_extend_without_speculative=lambda: True,
            is_decode=lambda: False,
            is_target_verify=lambda: False,
        ),
        global_num_token_non_padded_cpu=global_num_token_non_padded_cpu,
    )


class TestMegaMHCTokenFP8PPU(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest("torch is not installed")
        if not torch.cuda.is_available():
            raise unittest.SkipTest("PPU is required")
        from sglang.srt.utils.device import get_device_sm, is_sail

        if not is_sail() or get_device_sm() < 89:
            raise unittest.SkipTest("SAIL SM89+ is required")
        from sglang.kernels.ops.layernorm.mhc_mega import (
            _supports_token_fp8_binding,
            can_use_mega_mhc_token_fp8,
        )
        from sglang.srt.environ import envs
        from sglang.srt.models import deepseek_v4_mhc as mhc

        cls.batch = _extend_batch()
        with (
            envs.SGLANG_OPT_DSV41_MEGA_MHC_PREFILL.override(True),
            envs.SGLANG_OPT_DSV41_MEGA_MHC_TOKEN_FP8.override(True),
        ):
            if not (
                _supports_token_fp8_binding()
                and can_use_mega_mhc_token_fp8(cls.batch, 64)
            ):
                raise unittest.SkipTest(
                    "DeepGEMM mega_mhc with native y_token_sf binding is required"
                )
        cls.torch = torch
        cls.mhc = mhc
        cls.envs = envs

    def setUp(self):
        super().setUp()
        from sglang.srt.runtime_context import get_context

        context = get_context().override_server_args(model_path="dummy")
        context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)
        # Mirror platform_hook.py on SAIL SM89+ so apply_fp8_linear routes
        # per-channel FP8 linear layers through DeepGEMM.
        dense_ctx = self.envs.SGLANG_SAIL_DEEPGEMM_DENSE.override(True)
        dense_ctx.__enter__()
        self.addCleanup(dense_ctx.__exit__, None, None, None)

    def _make_mhc_inputs(self, rows: int, seed: int = 42808, scale_val: float = 1.0):
        torch = self.torch
        torch.manual_seed(seed)
        hidden = 5120
        rand = lambda shape: torch.randn(shape, device="cuda", dtype=torch.float32)
        return [
            (rand((rows, hidden)) * scale_val).bfloat16(),
            (rand((rows, 4, hidden)) * scale_val).bfloat16(),
            rand((rows, 4)).sigmoid(),
            rand((rows, 4)).sigmoid() * 2,
            rand((rows, 4, 4)).softmax(-1),
            rand((24, 4 * hidden)) * 0.02,
            rand((3,)) * 0.1,
            rand((24,)),
            rand((hidden,)).bfloat16(),
        ]

    def _run_boundary(
        self,
        args,
        *,
        accepts_token_fp8: bool = False,
        accepts_shared_token_fp8: bool = False,
        token_fp8_enabled: bool = True,
        batch=None,
    ):
        mhc = self.mhc
        x, residual, pre, post, comb, fn, scale, base, weight = args
        cfg = mhc.HcConfig(4, 10, 1e-6, 1e-6, x.shape[1], True, False)
        norm = SimpleNamespace(
            weight=weight,
            variance_epsilon=1e-6,
            cast_x_before_out_mul=False,
            variance_size_override=None,
        )
        hc = mhc.HcSubLayer(cfg, fn, scale, base, norm)
        next_boundary = mhc.make_boundary(
            norm,
            accepts_mxfp8=False,
            hc=hc,
            extend=True,
            accepts_token_fp8=accepts_token_fp8,
            accepts_shared_token_fp8=accepts_shared_token_fp8,
        )
        with (
            self.envs.SGLANG_OPT_DSV41_MEGA_MHC_PREFILL.override(True),
            self.envs.SGLANG_OPT_DSV41_MEGA_MHC_TOKEN_FP8.override(token_fp8_enabled),
        ):
            return mhc._post_fusion(
                hc,
                x,
                residual,
                (pre, post, comb),
                next_boundary,
                self.batch if batch is None else batch,
            )

    def test_mega_mhc_dual_output_fp8_all_rows_and_downstream_gemm(self):
        torch = self.torch
        from sglang.kernels.ops.quantization.fp8_kernel import (
            sglang_per_token_quant_fp8,
        )
        from sglang.srt.layers.quantization import fp8_utils

        linear = _make_per_channel_fp8_linear(5120, 2112, seed=77)

        with torch.no_grad():
            for rows in (32, 64, 128, 192, 256, 512, 4096):
                with self.subTest(rows=rows):
                    args = self._make_mhc_inputs(rows, seed=42808 + rows)
                    state_bf16 = self._run_boundary(
                        args, accepts_token_fp8=True, token_fp8_enabled=False
                    )
                    state_fp8 = self._run_boundary(
                        args, accepts_token_fp8=True, token_fp8_enabled=True
                    )
                    torch.cuda.synchronize()

                    self.assertIsInstance(state_bf16.input, self.mhc.HcNormed)
                    self.assertIsInstance(state_fp8.input, self.mhc.HcQuantized)
                    pair = state_fp8.input.pair
                    self.assertIsInstance(pair, self.mhc.HcTokenFP8Input)

                    # BF16 normalized rows & residual are bit-for-bit identical.
                    self.assertTrue(
                        torch.equal(state_bf16.input.rows, state_fp8.input.rows)
                    )
                    self.assertTrue(
                        torch.equal(state_bf16.residual, state_fp8.residual)
                    )

                    # Compare against standalone sglang_per_token_quant_fp8 & FP32 ref.
                    y = state_fp8.input.rows
                    q_sgl, s_sgl = sglang_per_token_quant_fp8(y)
                    self.assertTrue(torch.equal(pair.scale, s_sgl))

                    amax = y.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-4)
                    q_ref = (
                        (y.float() * (448.0 / amax))
                        .clamp(-448.0, 448.0)
                        .to(torch.float8_e4m3fn)
                    )
                    self.assertTrue(
                        torch.equal(
                            pair.values.view(torch.uint8), q_ref.view(torch.uint8)
                        )
                    )

                    # Downstream apply_fp8_linear must skip standalone quant completely.
                    out_base, _ = linear(y)
                    with patch.object(
                        fp8_utils,
                        "sglang_per_token_quant_fp8",
                        side_effect=AssertionError("standalone quant must be skipped"),
                    ):
                        out_fused, _ = linear(pair)
                    torch.cuda.synchronize()
                    self.assertEqual(out_fused.dtype, torch.bfloat16)
                    self.assertEqual(out_fused.shape, (rows, 2112))
                    cos = torch.nn.functional.cosine_similarity(
                        out_base.float().flatten(),
                        out_fused.float().flatten(),
                        dim=0,
                    ).item()
                    self.assertGreater(cos, 0.99999)

    def test_padded_extend_rows_decline_token_fp8(self):
        torch = self.torch
        from sglang.srt.layers.attention import graph_utils

        with torch.no_grad():
            for rows in (64, 256):
                with self.subTest(rows=rows):
                    args = self._make_mhc_inputs(rows, seed=913 + rows)
                    padded = _extend_batch(rows // 2)
                    plans_padded_rows = SimpleNamespace(plans_padded_extend_rows=True)
                    narrows_to_real_rows = SimpleNamespace(
                        plans_padded_extend_rows=False
                    )

                    # A backend whose extend metadata covers the padded rows plans
                    # them itself, so the full-row pair is still emitted.
                    with patch.object(
                        graph_utils, "get_attn_backend", lambda: plans_padded_rows
                    ):
                        state = self._run_boundary(
                            args, accepts_token_fp8=True, batch=padded
                        )
                    torch.cuda.synchronize()
                    self.assertIsInstance(state.input, self.mhc.HcQuantized)
                    self.assertIsInstance(state.input.pair, self.mhc.HcTokenFP8Input)

                    # Attention runs only the real prefix and discards the tail, so
                    # the full-row pair would never be read: decline it.
                    with patch.object(
                        graph_utils, "get_attn_backend", lambda: narrows_to_real_rows
                    ):
                        state = self._run_boundary(
                            args, accepts_token_fp8=True, batch=padded
                        )
                    torch.cuda.synchronize()
                    self.assertIsInstance(state.input, self.mhc.HcNormed)

                    # The same boundary still emits the pair for an unpadded batch.
                    state = self._run_boundary(args, accepts_token_fp8=True)
                    torch.cuda.synchronize()
                    self.assertIsInstance(state.input, self.mhc.HcQuantized)

    def test_mega_mhc_dual_output_edge_cases(self):
        torch = self.torch
        with torch.no_grad():
            for name, rows, scale_val in (
                ("zero_rows", 32, 0.0),
                ("tiny_rows", 32, 1e-6),
                ("odd_17", 17, 1.0),
                ("odd_193", 193, 1.0),
            ):
                with self.subTest(case=name):
                    args = self._make_mhc_inputs(rows, seed=99, scale_val=scale_val)
                    state = self._run_boundary(
                        args, accepts_token_fp8=True, token_fp8_enabled=True
                    )
                    torch.cuda.synchronize()
                    pair = state.input.pair
                    self.assertTrue(torch.isfinite(pair.values.float()).all().item())
                    self.assertTrue(torch.isfinite(pair.scale).all().item())
                    y = state.input.rows
                    amax = y.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-4)
                    q_ref = (
                        (y.float() * (448.0 / amax))
                        .clamp(-448.0, 448.0)
                        .to(torch.float8_e4m3fn)
                    )
                    self.assertTrue(
                        torch.equal(
                            pair.values.view(torch.uint8), q_ref.view(torch.uint8)
                        )
                    )

    def test_shared_expert_consumes_tag_and_falls_back_on_copy_or_off(self):
        torch = self.torch
        from sglang.srt.layers.quantization import fp8_utils
        from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

        gate_up = _make_per_channel_fp8_linear(5120, 1024, seed=101)
        captured = {}

        class _SharedMLP:
            def __init__(self):
                self.gate_up_proj = gate_up

            def __call__(
                self, x, gemm_output_zero_allocator=None, gateup_pre_quant=None
            ):
                captured["gateup_pre_quant"] = gateup_pre_quant
                out, _ = self.gate_up_proj(
                    gateup_pre_quant if gateup_pre_quant is not None else x
                )
                return out

        moe = SimpleNamespace(
            num_fused_shared_experts=0,
            mega_shared_l1_weights=None,
            config=SimpleNamespace(hidden_size=5120),
            shared_experts=_SharedMLP(),
        )
        moe.accepts_ppu_mhc_shared_fp8_input = lambda: (
            DeepseekV2MoE.accepts_ppu_mhc_shared_fp8_input(moe)
        )

        with torch.no_grad():
            args = self._make_mhc_inputs(64, seed=321)
            state = self._run_boundary(
                args, accepts_shared_token_fp8=True, token_fp8_enabled=True
            )
            self.assertIsInstance(state.input, self.mhc.HcNormed)
            rows = state.input.rows
            self.assertTrue(hasattr(rows, self.mhc.PPU_MHC_SHARED_FP8_TAG))

            with (
                self.envs.SGLANG_OPT_DSV41_MEGA_MHC_TOKEN_FP8.override(True),
                patch.object(
                    fp8_utils,
                    "sglang_per_token_quant_fp8",
                    side_effect=AssertionError("shared expert quant must be skipped"),
                ),
            ):
                out_fused = DeepseekV2MoE._forward_shared_experts(moe, rows)
            self.assertIsNotNone(captured["gateup_pre_quant"])

            # Cloned/copied tensor drops the tag and falls back to standalone quant.
            captured.clear()
            out_copy = DeepseekV2MoE._forward_shared_experts(moe, rows.clone())
            self.assertIsNone(captured["gateup_pre_quant"])
            cos = torch.nn.functional.cosine_similarity(
                out_fused.float().flatten(), out_copy.float().flatten(), dim=0
            ).item()
            self.assertGreater(cos, 0.99999)

            # Disabling env flag also falls back cleanly even if tag exists.
            captured.clear()
            with self.envs.SGLANG_OPT_DSV41_MEGA_MHC_TOKEN_FP8.override(False):
                _ = DeepseekV2MoE._forward_shared_experts(moe, rows)
            self.assertIsNone(captured["gateup_pre_quant"])

    def test_cuda_graph_capture_and_replay_megamhc_fp8(self):
        torch = self.torch

        linear = _make_per_channel_fp8_linear(5120, 2112, seed=401)

        for rows in (32, 64, 256):
            with self.subTest(rows=rows):
                args = self._make_mhc_inputs(rows, seed=700 + rows)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())

                with torch.no_grad(), torch.cuda.stream(stream):
                    for _ in range(3):
                        st = self._run_boundary(
                            args, accepts_token_fp8=True, token_fp8_enabled=True
                        )
                        _ = linear(st.input.pair)
                torch.cuda.current_stream().wait_stream(stream)

                graph = torch.cuda.CUDAGraph()
                with torch.no_grad(), torch.cuda.graph(graph, stream=stream):
                    st_g = self._run_boundary(
                        args, accepts_token_fp8=True, token_fp8_enabled=True
                    )
                    proj_g, _ = linear(st_g.input.pair)

                for factor in (1.0, 0.5, -0.75):
                    args[0].mul_(factor)
                    graph.replay()
                    torch.cuda.synchronize()

                    with torch.no_grad():
                        st_ref = self._run_boundary(
                            args, accepts_token_fp8=True, token_fp8_enabled=True
                        )
                        proj_ref, _ = linear(st_ref.input.pair)
                    torch.cuda.synchronize()

                    self.assertTrue(torch.equal(st_g.input.rows, st_ref.input.rows))
                    self.assertTrue(
                        torch.equal(
                            st_g.input.pair.values.view(torch.uint8),
                            st_ref.input.pair.values.view(torch.uint8),
                        )
                    )
                    self.assertTrue(
                        torch.equal(st_g.input.pair.scale, st_ref.input.pair.scale)
                    )
                    self.assertTrue(torch.equal(proj_g, proj_ref))

    def test_non_sail_platform_fallback(self):
        torch = self.torch
        from sglang.kernels.ops.layernorm.mhc_mega import can_use_mega_mhc_token_fp8
        from sglang.kernels.ops.quantization import fp8_kernel
        from sglang.kernels.ops.speculative.dspark.dspark_draft_model import (
            CommitKvProj,
        )
        from sglang.srt.models.deepseek_v2 import DeepseekV2MoE
        from sglang.srt.models.deepseek_v4_dspark import DSparkAttention
        from sglang.srt.runtime_context import override_platform

        wkv_linears = [
            _make_per_channel_fp8_linear(5120, 576, seed=500 + i) for i in range(3)
        ]
        wq_a = _make_per_channel_fp8_linear(5120, 1536, seed=510)
        gate_up = _make_per_channel_fp8_linear(5120, 1024, seed=520)

        moe = SimpleNamespace(
            num_fused_shared_experts=0,
            mega_shared_l1_weights=None,
            config=SimpleNamespace(hidden_size=5120),
            shared_experts=SimpleNamespace(gate_up_proj=gate_up),
        )
        attn = DSparkAttention.__new__(DSparkAttention)
        torch.nn.Module.__init__(attn)
        attn.fuse_wqa_wkv = False
        attn.wkv = wkv_linears[0]
        attn.wq_a = wq_a

        args = self._make_mhc_inputs(64, seed=911)
        main_x = torch.randn((64, 5120), device="cuda", dtype=torch.bfloat16)

        with override_platform(is_sail=False):
            with self.envs.SGLANG_OPT_DSV41_MEGA_MHC_TOKEN_FP8.override(True):
                self.assertFalse(can_use_mega_mhc_token_fp8(self.batch, 64))
                state = self._run_boundary(
                    args, accepts_token_fp8=True, token_fp8_enabled=True
                )
                self.assertIsInstance(state.input, self.mhc.HcNormed)
                self.assertFalse(DeepseekV2MoE.accepts_ppu_mhc_shared_fp8_input(moe))
                self.assertFalse(attn._can_share_q_kv_token_fp8())
                with patch.object(
                    fp8_kernel,
                    "sglang_per_token_quant_fp8",
                    side_effect=AssertionError(
                        "non-SAIL CommitKvProj must not use shared pre-quant"
                    ),
                ):
                    ref_outs = [linear(main_x)[0] for linear in wkv_linears]
                    fallback_outs = CommitKvProj.execute(
                        main_x=main_x, wkv_linears=wkv_linears
                    )
                for r, fb in zip(ref_outs, fallback_outs):
                    self.assertTrue(torch.equal(r, fb))


class TestDSparkTokenFP8DedupPPU(CustomTestCase):
    """DSpark pre-quant reuse needs neither the MegaMHC SM89+ target nor its
    native y_token_sf binding: it activates whenever the linear layers qualify."""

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
                    # Reference: 3 separate linear calls (3x quant)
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

    def test_cuda_graph_capture_and_replay_dspark(self):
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
