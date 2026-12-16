import types
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

import sglang.srt.hardware_backend.sail.bf16_12bit_moe as sail_moe_mod
import sglang.srt.layers.quantization.unquant as unquant_mod
from sglang.kernels.plugin_kernels.sinian_ops import (
    PackedMoeBF16_12Bit,
    gemm_bf16_w12bit,
    moe_bf16_w12bit,
    pack_dense,
    pack_moe,
    supports_moe_shape,
    unpack_moe,
)
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail.bf16_12bit_moe import (
    clear_sail_12bit_moe_scratch,
    is_sail_12bit_moe_shape,
    pack_sail_12bit_moe_weights_inplace,
    try_sail_12bit_moe_forward,
    unpack_sail_12bit_moe_weights,
)
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.runner import MoeRunner
from sglang.srt.layers.moe.token_dispatcher.standard import (
    StandardCombineInput,
    StandardDispatchOutput,
)
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.utils import get_device_sm, is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=180, suite="extra-test-1-gpu-ppu")


def _ref_moe_bf16(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    routed_scaling_factor: float = 1.0,
) -> torch.Tensor:
    """Exact PyTorch FP32 reference for gated-SiLU MoE (handles EP masked IDs)."""
    m, hidden_size = x.shape
    num_experts = w13.shape[0]
    inter_dim = w13.shape[1] // 2
    out = torch.zeros((m, hidden_size), dtype=torch.float32, device=x.device)
    x_f = x.float()
    for tok in range(m):
        for k in range(topk_ids.shape[1]):
            eid = int(topk_ids[tok, k].item())
            if eid < 0 or eid >= num_experts:
                continue
            w = float(topk_weights[tok, k].item()) * routed_scaling_factor
            gate = torch.matmul(x_f[tok], w13[eid, :inter_dim].float().T)
            up = torch.matmul(x_f[tok], w13[eid, inter_dim:].float().T)
            act = F.silu(gate) * up
            down = torch.matmul(act, w2[eid].float().T)
            out[tok] += w * down
    return out.to(torch.bfloat16)


@unittest.skipUnless(
    torch.cuda.is_available() and is_sail() and get_device_sm() >= 89,
    "Requires Sail/PPU SM89+ device",
)
class TestSailBf1612BitMoe(CustomTestCase):
    def tearDown(self):
        clear_sail_12bit_moe_scratch()
        super().tearDown()

    def test_opt_in_flag_and_shape_contract(self):
        self.assertTrue(is_sail_12bit_moe_shape(256, 512, 2048))
        self.assertTrue(supports_moe_shape(8, 1024, 4096))
        self.assertTrue(is_sail_12bit_moe_shape(64, 128, 256))
        self.assertFalse(is_sail_12bit_moe_shape(8, 64, 2048))  # I < 128
        self.assertFalse(is_sail_12bit_moe_shape(8, 512, 128))  # H < 256

        layer = types.SimpleNamespace(
            w13_weight=torch.nn.Parameter(
                torch.randn((8, 512, 512), dtype=torch.bfloat16, device="cuda") * 0.02,
                requires_grad=False,
            ),
            w2_weight=torch.nn.Parameter(
                torch.randn((8, 512, 256), dtype=torch.bfloat16, device="cuda") * 0.02,
                requires_grad=False,
            ),
        )
        # Flag off must not pack MoE weights
        with envs.SGLANG_OPT_SAIL_12BIT_BF16_WEIGHTS.override(False):
            self.assertFalse(pack_sail_12bit_moe_weights_inplace(layer))
            self.assertIsNone(getattr(layer.w13_weight, "_sail_12bit_moe", None))

    def test_inplace_pack_release_and_unpack_accuracy(self):
        torch.manual_seed(7)
        w13_orig = (
            torch.randn((16, 512, 512), dtype=torch.bfloat16, device="cuda") * 0.02
        )
        w2_orig = (
            torch.randn((16, 512, 256), dtype=torch.bfloat16, device="cuda") * 0.02
        )
        w13_orig[:, :, ::19] = 0.0
        w2_orig[:, ::13, :] = 0.0

        layer = types.SimpleNamespace(
            w13_weight=torch.nn.Parameter(w13_orig.clone(), requires_grad=False),
            w2_weight=torch.nn.Parameter(w2_orig.clone(), requires_grad=False),
        )
        with envs.SGLANG_OPT_SAIL_12BIT_BF16_WEIGHTS.override(True):
            # Standalone sinian_ops MoE API check (no SGLang adapter needed)
            packed_direct = pack_moe(w13_orig, w2_orig)
            self.assertIsInstance(packed_direct, PackedMoeBF16_12Bit)
            w13_d, w2_d = unpack_moe(packed_direct)
            self.assertEqual(w13_d.shape, w13_orig.shape)
            self.assertEqual(w2_d.shape, w2_orig.shape)
            x_d = torch.randn((4, 512), dtype=torch.bfloat16, device="cuda") * 0.5
            tid_d = torch.randint(0, 16, (4, 2), dtype=torch.int32, device="cuda")
            tw_d = torch.full((4, 2), 0.5, dtype=torch.float32, device="cuda")
            out_d = moe_bf16_w12bit(x_d, packed_direct, tw_d, tid_d)
            ref_d = _ref_moe_bf16(x_d, w13_orig, w2_orig, tw_d, tid_d)
            cos_d = F.cosine_similarity(
                ref_d.float().flatten(), out_d.float().flatten(), dim=0
            ).item()
            self.assertGreater(cos_d, 0.9995)

            self.assertTrue(
                pack_sail_12bit_moe_weights_inplace(layer, force_release_bf16=True)
            )
            self.assertFalse(layer.w13_weight._sail_12bit_bf16_kept)
            self.assertFalse(layer.w2_weight._sail_12bit_bf16_kept)
            # Underlying raw BF16 storage was released to a 1-element strided dummy
            self.assertEqual(layer.w13_weight.data.untyped_storage().nbytes(), 2)
            self.assertEqual(layer.w2_weight.data.untyped_storage().nbytes(), 2)

            w13_u, w2_u = unpack_sail_12bit_moe_weights(
                layer.w13_weight, layer.w2_weight
            )
            self.assertTrue(
                torch.equal(w13_u[:, :, ::19], torch.zeros_like(w13_orig[:, :, ::19]))
            )
            self.assertTrue(
                torch.equal(w2_u[:, ::13, :], torch.zeros_like(w2_orig[:, ::13, :]))
            )
            rel13 = (
                (w13_u.float() - w13_orig.float()).norm()
                / w13_orig.float().norm().clamp_min(1e-8)
            ).item()
            rel2 = (
                (w2_u.float() - w2_orig.float()).norm()
                / w2_orig.float().norm().clamp_min(1e-8)
            ).item()
            self.assertLess(rel13, 1e-4)
            self.assertLess(rel2, 1e-4)

    def test_generalized_moe_shapes_ep_masking_and_cuda_graph(self):
        torch.manual_seed(123)
        with envs.SGLANG_OPT_SAIL_12BIT_BF16_WEIGHTS.override(True):
            # Multi-architecture MoE shapes: (E, H, I, topk, M_list, scale)
            configs = [
                (256, 2048, 512, 8, [1, 4, 16, 64, 192], 1.0),  # Qwen3.5-35B-A3B
                (8, 4096, 1024, 2, [1, 16, 64], 1.0),  # Mixtral-like
                (64, 2048, 1024, 6, [8, 32], 2.5),  # DeepSeek-like w/ scaling
            ]
            for num_experts, hidden_size, inter_dim, topk, m_list, scale in configs:
                w13_raw = (
                    torch.randn(
                        (num_experts, 2 * inter_dim, hidden_size),
                        dtype=torch.bfloat16,
                        device="cuda",
                    )
                    * 0.02
                )
                w2_raw = (
                    torch.randn(
                        (num_experts, hidden_size, inter_dim),
                        dtype=torch.bfloat16,
                        device="cuda",
                    )
                    * 0.02
                )
                layer = types.SimpleNamespace(
                    w13_weight=torch.nn.Parameter(w13_raw.clone(), requires_grad=False),
                    w2_weight=torch.nn.Parameter(w2_raw.clone(), requires_grad=False),
                )
                self.assertTrue(
                    pack_sail_12bit_moe_weights_inplace(layer, force_release_bf16=True)
                )

                for m in m_list:
                    x = (
                        torch.randn(
                            (m, hidden_size), dtype=torch.bfloat16, device="cuda"
                        )
                        * 0.5
                    )
                    scores = torch.randn(
                        (m, num_experts), dtype=torch.float32, device="cuda"
                    )
                    topk_weights, topk_ids = torch.topk(
                        torch.softmax(scores, dim=-1), k=topk, dim=-1
                    )
                    topk_ids = topk_ids.to(torch.int32)
                    # Test EP remote/masked expert slots (-1 and num_experts) on first token
                    if m >= 4:
                        topk_ids[0, 0] = -1
                        topk_ids[1, -1] = num_experts

                    out_12 = try_sail_12bit_moe_forward(
                        x,
                        layer.w13_weight,
                        layer.w2_weight,
                        topk_weights,
                        topk_ids,
                        routed_scaling_factor=scale,
                    )
                    self.assertIsNotNone(out_12)
                    ref = _ref_moe_bf16(
                        x,
                        w13_raw,
                        w2_raw,
                        topk_weights,
                        topk_ids,
                        routed_scaling_factor=scale,
                    )
                    cos = F.cosine_similarity(
                        ref.float().flatten(), out_12.float().flatten(), dim=0
                    ).item()
                    rel_l2 = (
                        (out_12.float() - ref.float()).norm()
                        / ref.float().norm().clamp_min(1e-6)
                    ).item()
                    self.assertGreater(
                        cos,
                        0.9995,
                        f"cfg={(num_experts, hidden_size, inter_dim, topk, m)} cos={cos}",
                    )
                    self.assertLess(
                        rel_l2,
                        2e-2,
                        f"cfg={(num_experts, hidden_size, inter_dim, topk, m)} rel_l2={rel_l2}",
                    )

            # All-masked EP rank (0 local tokens routed) must output exact zeros
            layer_ep = types.SimpleNamespace(
                w13_weight=torch.nn.Parameter(
                    torch.randn((8, 512, 512), dtype=torch.bfloat16, device="cuda")
                    * 0.02,
                    requires_grad=False,
                ),
                w2_weight=torch.nn.Parameter(
                    torch.randn((8, 512, 256), dtype=torch.bfloat16, device="cuda")
                    * 0.02,
                    requires_grad=False,
                ),
            )
            self.assertTrue(
                pack_sail_12bit_moe_weights_inplace(layer_ep, force_release_bf16=True)
            )
            x_ep = torch.randn((4, 512), dtype=torch.bfloat16, device="cuda")
            tw_ep = torch.ones((4, 2), dtype=torch.float32, device="cuda") * 0.5
            tid_ep = torch.full((4, 2), -1, dtype=torch.int32, device="cuda")
            out_ep = try_sail_12bit_moe_forward(
                x_ep, layer_ep.w13_weight, layer_ep.w2_weight, tw_ep, tid_ep
            )
            self.assertIsNotNone(out_ep)
            self.assertTrue(torch.equal(out_ep, torch.zeros_like(out_ep)))

            # Compute-bound dense-expert regime (M*topk > 16*E) delegates to BF16 fallback
            x_cb = torch.randn((128, 512), dtype=torch.bfloat16, device="cuda")
            tw_cb = torch.full((128, 2), 0.5, dtype=torch.float32, device="cuda")
            tid_cb = torch.randint(0, 8, (128, 2), dtype=torch.int32, device="cuda")
            self.assertIsNone(
                try_sail_12bit_moe_forward(
                    x_cb, layer_ep.w13_weight, layer_ep.w2_weight, tw_cb, tid_cb
                )
            )

            # CUDA Graph capture & replay bit-exactness
            x_g = torch.randn((8, 512), dtype=torch.bfloat16, device="cuda") * 0.5
            tid_g = torch.randint(0, 8, (8, 2), dtype=torch.int32, device="cuda")
            tw_g = torch.full((8, 2), 0.5, dtype=torch.float32, device="cuda")
            ref_g = try_sail_12bit_moe_forward(
                x_g, layer_ep.w13_weight, layer_ep.w2_weight, tw_g, tid_g
            )
            torch.cuda.synchronize()
            out_holder = {}
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out_holder["out"] = try_sail_12bit_moe_forward(
                    x_g, layer_ep.w13_weight, layer_ep.w2_weight, tw_g, tid_g
                )
            g.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(ref_g, out_holder["out"]))

    def test_max_experts_4096_dynamic_smem_and_minimal_shape_buckets(self):
        torch.manual_seed(2026)
        with envs.SGLANG_OPT_SAIL_12BIT_BF16_WEIGHTS.override(True):
            # E=4096 requires 4 * 4096 * 4 B = 64 KiB dynamic smem (> 48 KiB default).
            num_experts_max, hidden_size, inter_dim, topk = 4096, 256, 128, 2
            w13_4k = (
                torch.randn(
                    (num_experts_max, 2 * inter_dim, hidden_size),
                    dtype=torch.bfloat16,
                    device="cuda",
                )
                * 0.02
            )
            w2_4k = (
                torch.randn(
                    (num_experts_max, hidden_size, inter_dim),
                    dtype=torch.bfloat16,
                    device="cuda",
                )
                * 0.02
            )
            packed_4k = pack_moe(w13_4k, w2_4k)
            self.assertIsInstance(packed_4k, PackedMoeBF16_12Bit)
            x_4k = torch.randn((2, hidden_size), dtype=torch.bfloat16, device="cuda")
            tid_4k = torch.tensor(
                [[0, 4095], [2047, 4094]], dtype=torch.int32, device="cuda"
            )
            tw_4k = torch.full((2, topk), 0.5, dtype=torch.float32, device="cuda")
            out_4k = moe_bf16_w12bit(x_4k, packed_4k, tw_4k, tid_4k)
            self.assertIsNotNone(out_4k)
            ref_4k = _ref_moe_bf16(x_4k, w13_4k, w2_4k, tw_4k, tid_4k)
            cos_4k = F.cosine_similarity(
                ref_4k.float().flatten(), out_4k.float().flatten(), dim=0
            ).item()
            self.assertGreater(cos_4k, 0.9995)
            del packed_4k, w13_4k, w2_4k

            # Minimal (I=128, H=256) across all M dispatch buckets (BM=16 and BM=32).
            num_experts = 32
            w13_min = (
                torch.randn(
                    (num_experts, 2 * inter_dim, hidden_size),
                    dtype=torch.bfloat16,
                    device="cuda",
                )
                * 0.02
            )
            w2_min = (
                torch.randn(
                    (num_experts, hidden_size, inter_dim),
                    dtype=torch.bfloat16,
                    device="cuda",
                )
                * 0.02
            )
            packed_min = pack_moe(w13_min, w2_min)
            self.assertIsInstance(packed_min, PackedMoeBF16_12Bit)
            for m in (1, 2, 4, 8, 16, 32, 129):
                x_m = (
                    torch.randn((m, hidden_size), dtype=torch.bfloat16, device="cuda")
                    * 0.5
                )
                tid_m = torch.randint(
                    0, num_experts, (m, topk), dtype=torch.int32, device="cuda"
                )
                tw_m = torch.full((m, topk), 0.5, dtype=torch.float32, device="cuda")
                out_m = moe_bf16_w12bit(x_m, packed_min, tw_m, tid_m)
                self.assertIsNotNone(out_m)
                ref_m = _ref_moe_bf16(x_m, w13_min, w2_min, tw_m, tid_m)
                cos_m = F.cosine_similarity(
                    ref_m.float().flatten(), out_m.float().flatten(), dim=0
                ).item()
                self.assertGreater(cos_m, 0.9995, f"minimal shape M={m} cos={cos_m}")

    def test_partial_release_out_contract_and_edge_cases(self):
        torch.manual_seed(99)
        num_experts, hidden_size, inter_dim = 16, 256, 128
        w13_orig = (
            torch.randn(
                (num_experts, 2 * inter_dim, hidden_size),
                dtype=torch.bfloat16,
                device="cuda",
            )
            * 0.02
        )
        w2_orig = (
            torch.randn(
                (num_experts, hidden_size, inter_dim),
                dtype=torch.bfloat16,
                device="cuda",
            )
            * 0.02
        )

        # Inf / NaN weights must be rejected by accuracy gate.
        w13_nan = w13_orig.clone()
        w13_nan[0, 0, 0] = float("nan")
        self.assertIsNone(pack_moe(w13_nan, w2_orig))
        w2_inf = w2_orig.clone()
        w2_inf[0, 0, 0] = float("inf")
        self.assertIsNone(pack_moe(w13_orig, w2_inf))

        packed = pack_moe(w13_orig, w2_orig)
        self.assertIsInstance(packed, PackedMoeBF16_12Bit)

        # Selective unpack_moe skips unpacking retained weight.
        w13_none, w2_only = unpack_moe(packed, unpack_w13=False, unpack_w2=True)
        self.assertIsNone(w13_none)
        self.assertIsNotNone(w2_only)
        self.assertLess(
            (
                (w2_only.float() - w2_orig.float()).norm() / w2_orig.float().norm()
            ).item(),
            1e-4,
        )

        # Partial release (keep w13, release w2) sets _weight_export_error and
        # returns the retained w13 Parameter without unpacking it.
        layer = types.SimpleNamespace(
            w13_weight=torch.nn.Parameter(w13_orig.clone(), requires_grad=False),
            w2_weight=torch.nn.Parameter(w2_orig.clone(), requires_grad=False),
        )
        with envs.SGLANG_OPT_SAIL_12BIT_BF16_WEIGHTS.override(True):
            self.assertTrue(
                pack_sail_12bit_moe_weights_inplace(layer, force_release_bf16=True)
            )
            self.assertTrue(hasattr(layer, "_weight_export_error"))
            # Simulate partial release: w13 kept, w2 released.
            layer.w13_weight.data = w13_orig.clone()
            layer.w13_weight._sail_12bit_bf16_kept = True
            layer.w2_weight._sail_12bit_bf16_kept = False
            w13_ret, w2_ret = unpack_sail_12bit_moe_weights(
                layer.w13_weight, layer.w2_weight
            )
            self.assertIs(w13_ret, layer.w13_weight)
            self.assertEqual(w2_ret.shape, w2_orig.shape)
            self.assertLess(
                (
                    (w2_ret.float() - w2_orig.float()).norm() / w2_orig.float().norm()
                ).item(),
                1e-4,
            )

        # out= semantics: aligned, non-contiguous, 2B-misaligned, and invalid out.
        m, topk = 4, 2
        x = torch.randn((m, hidden_size), dtype=torch.bfloat16, device="cuda") * 0.5
        tid = torch.randint(0, num_experts, (m, topk), dtype=torch.int64, device="cuda")
        tw = torch.full((m, topk), 0.5, dtype=torch.bfloat16, device="cuda")
        ref = _ref_moe_bf16(x, w13_orig, w2_orig, tw.float(), tid.int())

        out_aligned = torch.empty((m, hidden_size), dtype=torch.bfloat16, device="cuda")
        res_aligned = moe_bf16_w12bit(x, packed, tw, tid, out=out_aligned)
        self.assertIs(res_aligned, out_aligned)
        self.assertGreater(
            F.cosine_similarity(
                ref.float().flatten(), out_aligned.float().flatten(), dim=0
            ).item(),
            0.9995,
        )

        # Non-contiguous out slice (padded stride) must still populate caller's buffer.
        out_backing = torch.empty(
            (m, hidden_size + 16), dtype=torch.bfloat16, device="cuda"
        )
        out_noncontig = out_backing[:, :hidden_size]
        self.assertFalse(out_noncontig.is_contiguous())
        res_nc = moe_bf16_w12bit(x, packed, tw, tid, out=out_noncontig)
        self.assertIs(res_nc, out_noncontig)
        self.assertTrue(torch.equal(out_noncontig, out_aligned))

        # 2B-misaligned contiguous input & output buffers.
        x_buf = torch.empty((m * hidden_size + 1,), dtype=torch.bfloat16, device="cuda")
        x_misaligned = x_buf[1:].view(m, hidden_size)
        x_misaligned.copy_(x)
        self.assertNotEqual(x_misaligned.data_ptr() % 16, 0)
        out_buf = torch.empty(
            (m * hidden_size + 1,), dtype=torch.bfloat16, device="cuda"
        )
        out_misaligned = out_buf[1:].view(m, hidden_size)
        self.assertNotEqual(out_misaligned.data_ptr() % 16, 0)
        res_ma = moe_bf16_w12bit(x_misaligned, packed, tw, tid, out=out_misaligned)
        self.assertIs(res_ma, out_misaligned)
        self.assertTrue(torch.equal(out_misaligned, out_aligned))

        # Invalid out dtype / shape returns None.
        self.assertIsNone(
            moe_bf16_w12bit(
                x,
                packed,
                tw,
                tid,
                out=torch.empty((m, hidden_size), dtype=torch.float32, device="cuda"),
            )
        )
        self.assertIsNone(
            moe_bf16_w12bit(
                x,
                packed,
                tw,
                tid,
                out=torch.empty(
                    (m + 1, hidden_size), dtype=torch.bfloat16, device="cuda"
                ),
            )
        )

        # requires_grad returns None.
        x_grad = x.clone().requires_grad_(True)
        self.assertIsNone(moe_bf16_w12bit(x_grad, packed, tw, tid))

        # apply_router_weight_on_input: topk=1 succeeds, topk=2 returns None.
        self.assertIsNone(
            moe_bf16_w12bit(x, packed, tw, tid, apply_router_weight_on_input=True)
        )
        tid_1 = tid[:, :1].contiguous()
        tw_1 = torch.full((m, 1), 0.75, dtype=torch.float32, device="cuda")
        out_inw = moe_bf16_w12bit(
            x, packed, tw_1, tid_1, apply_router_weight_on_input=True
        )
        self.assertIsNotNone(out_inw)
        ref_inw = _ref_moe_bf16(
            (x * tw_1.to(x.dtype)),
            w13_orig,
            w2_orig,
            torch.ones_like(tw_1),
            tid_1.int(),
        )
        self.assertGreater(
            F.cosine_similarity(
                ref_inw.float().flatten(), out_inw.float().flatten(), dim=0
            ).item(),
            0.9995,
        )

    def test_unquantized_fused_moe_method_and_cudagraph_unpack(self):
        torch.manual_seed(321)
        num_experts, hidden_size, inter_dim, topk = 8, 256, 128, 2
        w13_orig = (
            torch.randn(
                (num_experts, 2 * inter_dim, hidden_size),
                dtype=torch.bfloat16,
                device="cuda",
            )
            * 0.02
        )
        w2_orig = (
            torch.randn(
                (num_experts, hidden_size, inter_dim),
                dtype=torch.bfloat16,
                device="cuda",
            )
            * 0.02
        )

        method = UnquantizedFusedMoEMethod()
        cfg = MoeRunnerConfig(
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=topk,
            hidden_size=hidden_size,
            intermediate_size_per_partition=inter_dim,
            activation="silu",
            is_gated=True,
        )
        method.moe_runner_config = cfg
        fallback_calls = []

        class _SpyRunner:
            runner_backend = MoeRunnerBackend.TRITON

            def run(self, dispatch_output, quant_info):
                fallback_calls.append(
                    (quant_info.w13_weight.clone(), quant_info.w2_weight.clone())
                )
                return StandardCombineInput(
                    hidden_states=torch.zeros_like(dispatch_output.hidden_states)
                )

        method.runner = _SpyRunner()
        layer = types.SimpleNamespace(
            w13_weight=torch.nn.Parameter(w13_orig.clone(), requires_grad=False),
            w2_weight=torch.nn.Parameter(w2_orig.clone(), requires_grad=False),
            moe_runner_config=cfg,
            _skip_aiter_moe_shuffle=True,
        )
        with envs.SGLANG_OPT_SAIL_12BIT_BF16_WEIGHTS.override(True):
            method.process_weights_after_loading(layer)
            self.assertTrue(method._has_sail_12bit_moe)
            # _torch_compile_forward must return None when 12-bit MoE is active.
            self.assertIsNone(method._torch_compile_forward(1))

            # Force release raw BF16 to verify fallback unpack end-to-end.
            layer.w13_weight.data = torch.zeros(
                (1,), dtype=torch.bfloat16, device="cuda"
            ).as_strided(tuple(w13_orig.shape), (0, 0, 0))
            layer.w2_weight.data = torch.zeros(
                (1,), dtype=torch.bfloat16, device="cuda"
            ).as_strided(tuple(w2_orig.shape), (0, 0, 0))
            layer.w13_weight._sail_12bit_bf16_kept = False
            layer.w2_weight._sail_12bit_bf16_kept = False

            # Small-M decode hits 12-bit kernel without touching fallback runner.
            x_dec = torch.randn((4, hidden_size), dtype=torch.bfloat16, device="cuda")
            tid_dec = torch.randint(
                0, num_experts, (4, topk), dtype=torch.int32, device="cuda"
            )
            tw_dec = torch.full((4, topk), 0.5, dtype=torch.float32, device="cuda")
            dispatch_dec = StandardDispatchOutput(
                hidden_states=x_dec,
                hidden_states_scale=None,
                topk_output=StandardTopKOutput(
                    topk_weights=tw_dec, topk_ids=tid_dec, router_logits=None
                ),
            )
            comb_dec = method.forward_cuda(layer, dispatch_dec)
            self.assertEqual(len(fallback_calls), 0)
            ref_dec = _ref_moe_bf16(x_dec, w13_orig, w2_orig, tw_dec, tid_dec)
            self.assertGreater(
                F.cosine_similarity(
                    ref_dec.float().flatten(),
                    comb_dec.hidden_states.float().flatten(),
                    dim=0,
                ).item(),
                0.9995,
            )

            # Large-M fallback (M*topk > 16*E) unpacks real BF16 weights into runner.
            x_pf = torch.randn((128, hidden_size), dtype=torch.bfloat16, device="cuda")
            tid_pf = torch.randint(
                0, num_experts, (128, topk), dtype=torch.int32, device="cuda"
            )
            tw_pf = torch.full((128, topk), 0.5, dtype=torch.float32, device="cuda")
            dispatch_pf = StandardDispatchOutput(
                hidden_states=x_pf,
                hidden_states_scale=None,
                topk_output=StandardTopKOutput(
                    topk_weights=tw_pf, topk_ids=tid_pf, router_logits=None
                ),
            )
            method.forward_cuda(layer, dispatch_pf)
            self.assertEqual(len(fallback_calls), 1)
            unpacked_w13, unpacked_w2 = fallback_calls[0]
            self.assertGreater(unpacked_w13.untyped_storage().nbytes(), 2)
            self.assertLess(
                (
                    (unpacked_w13.float() - w13_orig.float()).norm()
                    / w13_orig.float().norm()
                ).item(),
                1e-4,
            )
            self.assertLess(
                (
                    (unpacked_w2.float() - w2_orig.float()).norm()
                    / w2_orig.float().norm()
                ).item(),
                1e-4,
            )

            # CUDA Graph capture & replay on unpack path must NOT mutate the
            # context-owned scratch store.
            clear_sail_12bit_moe_scratch()
            self.assertEqual(len(sail_moe_mod._get_scratch_store()), 0)
            torch.cuda.synchronize()
            cg_holder = {}
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                cg_holder["w13"], cg_holder["w2"] = unpack_sail_12bit_moe_weights(
                    layer.w13_weight, layer.w2_weight
                )
            self.assertEqual(len(sail_moe_mod._get_scratch_store()), 0)
            cg.replay()
            torch.cuda.synchronize()
            self.assertLess(
                (
                    (cg_holder["w13"].float() - w13_orig.float()).norm()
                    / w13_orig.float().norm()
                ).item(),
                1e-4,
            )
            self.assertLess(
                (
                    (cg_holder["w2"].float() - w2_orig.float()).norm()
                    / w2_orig.float().norm()
                ).item(),
                1e-4,
            )

    def test_real_triton_runner_fallback_streams_and_runtime_guards(self):
        torch.manual_seed(555)
        num_experts, hidden_size, inter_dim, topk = 8, 256, 128, 2
        w13_orig = (
            torch.randn(
                (num_experts, 2 * inter_dim, hidden_size),
                dtype=torch.bfloat16,
                device="cuda",
            )
            * 0.02
        )
        w2_orig = (
            torch.randn(
                (num_experts, hidden_size, inter_dim),
                dtype=torch.bfloat16,
                device="cuda",
            )
            * 0.02
        )

        # 1. Verify 2B-misaligned contiguous input on dense gemm_bf16_w12bit.
        w_dense = torch.randn((4096, 256), dtype=torch.bfloat16, device="cuda") * 0.02
        packed_dense = pack_dense(w_dense, allow_small_shape=True)
        self.assertIsNotNone(packed_dense)
        x_aligned = torch.randn((4, 256), dtype=torch.bfloat16, device="cuda")
        x_buf = torch.empty((4 * 256 + 1,), dtype=torch.bfloat16, device="cuda")
        x_misaligned = x_buf[1:].view(4, 256)
        x_misaligned.copy_(x_aligned)
        self.assertTrue(x_misaligned.is_contiguous())
        self.assertNotEqual(x_misaligned.data_ptr() % 16, 0)
        y_ma = gemm_bf16_w12bit(x_misaligned, packed_dense)
        y_ref = F.linear(x_aligned, w_dense)
        self.assertIsNotNone(y_ma)
        self.assertGreater(
            F.cosine_similarity(
                y_ref.float().flatten(), y_ma.float().flatten(), dim=0
            ).item(),
            0.9995,
        )

        # 2. Load-time workspace pre-reservation + per-stream scratch isolation.
        clear_sail_12bit_moe_scratch()
        layer_ws = types.SimpleNamespace(
            w13_weight=torch.nn.Parameter(w13_orig.clone(), requires_grad=False),
            w2_weight=torch.nn.Parameter(w2_orig.clone(), requires_grad=False),
        )
        with envs.SGLANG_OPT_SAIL_12BIT_BF16_WEIGHTS.override(True):
            self.assertTrue(
                pack_sail_12bit_moe_weights_inplace(layer_ws, force_release_bf16=True)
            )
            store = sail_moe_mod._get_scratch_store()
            self.assertEqual(len(store), 1)
            reserved_buf = next(iter(store.values()))
            self.assertGreaterEqual(
                reserved_buf.numel(), w13_orig.numel() + w2_orig.numel()
            )
            s1 = torch.cuda.Stream()
            s2 = torch.cuda.Stream()
            with torch.cuda.stream(s1):
                w13_s1, _ = unpack_sail_12bit_moe_weights(
                    layer_ws.w13_weight, layer_ws.w2_weight
                )
            with torch.cuda.stream(s2):
                w13_s2, _ = unpack_sail_12bit_moe_weights(
                    layer_ws.w13_weight, layer_ws.w2_weight
                )
            torch.cuda.synchronize()
            self.assertNotEqual(w13_s1.data_ptr(), w13_s2.data_ptr())

        # 3. Real Triton MoeRunner numerical parity on large-M fallback (eager + CG).
        cfg = MoeRunnerConfig(
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=topk,
            hidden_size=hidden_size,
            intermediate_size_per_partition=inter_dim,
            activation="silu",
            is_gated=True,
            inplace=False,
        )
        method = UnquantizedFusedMoEMethod()
        method.moe_runner_config = cfg
        method.runner = MoeRunner(MoeRunnerBackend.TRITON, cfg)
        layer_triton = types.SimpleNamespace(
            w13_weight=torch.nn.Parameter(w13_orig.clone(), requires_grad=False),
            w2_weight=torch.nn.Parameter(w2_orig.clone(), requires_grad=False),
            moe_runner_config=cfg,
            _skip_aiter_moe_shuffle=True,
        )
        with (
            get_context().override_server_args(model_path="dummy"),
            get_parallel().override(tp_group=None),
            envs.SGLANG_OPT_SAIL_12BIT_BF16_WEIGHTS.override(True),
        ):
            self.assertTrue(
                pack_sail_12bit_moe_weights_inplace(
                    layer_triton, force_release_bf16=True
                )
            )
            method._has_sail_12bit_moe = True
            # M=128, topk=2, E=8 -> M*topk = 256 > 16*E = 128 -> forces BF16 fallback
            x_pf = (
                torch.randn((128, hidden_size), dtype=torch.bfloat16, device="cuda")
                * 0.5
            )
            scores = torch.randn((128, num_experts), dtype=torch.float32, device="cuda")
            tw_pf, tid_pf = torch.topk(torch.softmax(scores, dim=-1), k=topk, dim=-1)
            tid_pf = tid_pf.to(torch.int32)
            dispatch_pf = StandardDispatchOutput(
                hidden_states=x_pf,
                hidden_states_scale=None,
                topk_output=StandardTopKOutput(
                    topk_weights=tw_pf, topk_ids=tid_pf, router_logits=None
                ),
            )
            comb_eager = method.forward_cuda(layer_triton, dispatch_pf)
            ref_pf = _ref_moe_bf16(x_pf, w13_orig, w2_orig, tw_pf, tid_pf)
            self.assertGreater(
                F.cosine_similarity(
                    ref_pf.float().flatten(),
                    comb_eager.hidden_states.float().flatten(),
                    dim=0,
                ).item(),
                0.9995,
            )

            # CUDA Graph capture & replay on the real Triton fallback path
            torch.cuda.synchronize()
            cg_out = {}
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                cg_out["res"] = method.forward_cuda(layer_triton, dispatch_pf)
            cg.replay()
            torch.cuda.synchronize()
            self.assertGreater(
                F.cosine_similarity(
                    ref_pf.float().flatten(),
                    cg_out["res"].hidden_states.float().flatten(),
                    dim=0,
                ).item(),
                0.9995,
            )

        # 4. Runtime exclusion guards: DWDP, offload, torch.compile, sharded_state,
        # Inkling direct MoE, and decode-regime-exceeded release guard.
        with patch.object(
            unquant_mod,
            "get_parallel",
            return_value=types.SimpleNamespace(dwdp_size=2),
        ):
            self.assertFalse(unquant_mod._sail_12bit_moe_runtime_allowed())

        with patch.object(
            unquant_mod,
            "get_model",
            return_value=types.SimpleNamespace(load_format="sharded_state"),
        ):
            self.assertTrue(unquant_mod._sail_12bit_preload_hook_unsafe())
            self.assertFalse(unquant_mod._sail_12bit_moe_runtime_allowed())

        with patch.object(
            unquant_mod,
            "get_exec",
            return_value=types.SimpleNamespace(
                moe=types.SimpleNamespace(
                    enable_eplb=False, enable_paged_experts=False
                ),
                offload=types.SimpleNamespace(cpu_offload_gb=4.0, offload_group_size=0),
                graph=types.SimpleNamespace(enable_torch_compile=False),
            ),
        ):
            self.assertFalse(unquant_mod._sail_12bit_moe_runtime_allowed())

        with patch.object(
            unquant_mod,
            "get_flags",
            return_value=types.SimpleNamespace(
                capture=types.SimpleNamespace(enable_torch_compile=True)
            ),
        ):
            self.assertFalse(unquant_mod._sail_12bit_moe_runtime_allowed())

        # Inkling direct MoE layers carrying inference_moe_w13_interleaved skip packing.
        layer_ink = types.SimpleNamespace(
            w13_weight=torch.nn.Parameter(w13_orig.clone(), requires_grad=False),
            w2_weight=torch.nn.Parameter(w2_orig.clone(), requires_grad=False),
            moe_runner_config=cfg,
            _skip_aiter_moe_shuffle=True,
            inference_moe_w13_interleaved=True,
        )
        with envs.SGLANG_OPT_SAIL_12BIT_BF16_WEIGHTS.override(True):
            method.process_weights_after_loading(layer_ink)
            self.assertFalse(method._has_sail_12bit_moe)
            self.assertIsNone(getattr(layer_ink.w13_weight, "_sail_12bit_moe", None))

        # Decode batch exceeding 16*E/topk (E=8, topk=2 -> max 64) skips release when tight.
        layer_reg = types.SimpleNamespace(
            w13_weight=torch.nn.Parameter(w13_orig.clone(), requires_grad=False),
            w2_weight=torch.nn.Parameter(w2_orig.clone(), requires_grad=False),
            moe_runner_config=cfg,
        )
        with (
            envs.SGLANG_OPT_SAIL_12BIT_BF16_WEIGHTS.override(True),
            patch.object(sail_moe_mod, "_configured_max_decode_bs", return_value=128),
            patch.object(
                sail_moe_mod,
                "_effective_free_vram_bytes",
                return_value=(4 * (1024**3), 128 * (1024**3)),
            ),
        ):
            self.assertFalse(pack_sail_12bit_moe_weights_inplace(layer_reg))
            self.assertIsNone(getattr(layer_reg.w13_weight, "_sail_12bit_moe", None))


if __name__ == "__main__":
    unittest.main()
