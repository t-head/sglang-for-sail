import contextlib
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
        clear_sail_12bit_moe_scratch(force=True)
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
        with envs.SGLANG_SAIL_12BIT_BF16_WEIGHTS.override(False):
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
        with envs.SGLANG_SAIL_12BIT_BF16_WEIGHTS.override(True):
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
        with envs.SGLANG_SAIL_12BIT_BF16_WEIGHTS.override(True):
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
        with envs.SGLANG_SAIL_12BIT_BF16_WEIGHTS.override(True):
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
        with envs.SGLANG_SAIL_12BIT_BF16_WEIGHTS.override(True):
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
        v_before = out_aligned._version
        res_aligned = moe_bf16_w12bit(x, packed, tw, tid, out=out_aligned)
        self.assertIs(res_aligned, out_aligned)
        self.assertGreater(out_aligned._version, v_before)
        self.assertGreater(
            F.cosine_similarity(
                ref.float().flatten(), out_aligned.float().flatten(), dim=0
            ).item(),
            0.9995,
        )

        # out overlapping packed buffers must raise ValueError before kernel launch.
        w1_snap = packed.w1_lo.clone()
        out_overlap_packed = packed.w1_lo.view(torch.bfloat16).as_strided(
            (m, hidden_size), (0, 0)
        )
        with self.assertRaises(ValueError):
            moe_bf16_w12bit(x, packed, tw, tid, out=out_overlap_packed)
        self.assertTrue(torch.equal(packed.w1_lo, w1_snap))

        # out overlapping x or topk_weights routes safely via temporary dst + copy_().
        x_inplace = x.clone()
        res_x_alias = moe_bf16_w12bit(x_inplace, packed, tw, tid, out=x_inplace)
        self.assertIs(res_x_alias, x_inplace)
        self.assertTrue(torch.equal(x_inplace, out_aligned))
        tw_arena = torch.empty(
            (max(m * hidden_size, m * topk * 2),), dtype=torch.bfloat16, device="cuda"
        )
        tw_f32_alias = tw_arena[: m * topk * 2].view(torch.float32).view(m, topk)
        tw_f32_alias.fill_(0.5)
        out_tw_alias = tw_arena[: m * hidden_size].view(m, hidden_size)
        res_tw_alias = moe_bf16_w12bit(x, packed, tw_f32_alias, tid, out=out_tw_alias)
        self.assertIs(res_tw_alias, out_tw_alias)
        self.assertTrue(torch.equal(out_tw_alias, out_aligned))

        # unpack_moe dst overlap & _version bump checks.
        dst_w13 = torch.empty(packed.w13_shape, dtype=torch.bfloat16, device="cuda")
        v_u_before = dst_w13._version
        unpack_moe(packed, w13_dst=dst_w13, unpack_w13=True, unpack_w2=False)
        self.assertGreater(dst_w13._version, v_u_before)
        # w2_dst byte-size equals w1_lo byte-size (E * 2 * I * H bytes), so a
        # contiguous 16B-aligned BF16 view of w1_lo directly tests packed overlap.
        w2_overlap_w1_lo = packed.w1_lo.view(torch.bfloat16).view(packed.w2_shape)
        with self.assertRaises(ValueError):
            unpack_moe(
                packed,
                w2_dst=w2_overlap_w1_lo,
                unpack_w13=False,
                unpack_w2=True,
            )
        self.assertTrue(torch.equal(packed.w1_lo, w1_snap))
        shared_dst = torch.empty(
            (max(w13_orig.numel(), w2_orig.numel()),),
            dtype=torch.bfloat16,
            device="cuda",
        )
        with self.assertRaises(ValueError):
            unpack_moe(
                packed,
                w13_dst=shared_dst[: w13_orig.numel()].view(packed.w13_shape),
                w2_dst=shared_dst[: w2_orig.numel()].view(packed.w2_shape),
                unpack_w13=True,
                unpack_w2=True,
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

        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE

        def _make_fused_moe_standin(w13_t, w2_t, cfg_obj, method_obj=None):
            with patch.object(
                FusedMoE, "__init__", lambda self: torch.nn.Module.__init__(self)
            ):
                m_layer = FusedMoE()
            m_layer.register_parameter(
                "w13_weight", torch.nn.Parameter(w13_t, requires_grad=False)
            )
            m_layer.register_parameter(
                "w2_weight", torch.nn.Parameter(w2_t, requires_grad=False)
            )
            m_layer.moe_runner_config = cfg_obj
            m_layer.num_experts = int(w13_t.shape[0])
            m_layer.num_local_experts = int(w13_t.shape[0])
            m_layer._skip_aiter_moe_shuffle = True
            if method_obj is not None:
                m_layer.quant_method = method_obj
            return m_layer

        method.runner = _SpyRunner()
        layer = _make_fused_moe_standin(w13_orig.clone(), w2_orig.clone(), cfg)
        with envs.SGLANG_SAIL_12BIT_BF16_WEIGHTS.override(True):
            method.process_weights_after_loading(layer)
            self.assertTrue(method._has_sail_12bit_moe)
            # Default serving uniformly releases raw BF16 storage across layers/ranks.
            self.assertFalse(layer.w13_weight._sail_12bit_bf16_kept)
            self.assertFalse(layer.w2_weight._sail_12bit_bf16_kept)
            self.assertTrue(hasattr(layer, "_weight_export_error"))
            # _torch_compile_forward must return None when 12-bit MoE is active.
            self.assertIsNone(method._torch_compile_forward(1))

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

        # 2. Deferred post-load workspace materialization + concurrent vs idle stream scratch rules.
        clear_sail_12bit_moe_scratch(force=True)
        sail_moe_mod._get_pending_scratch_elems().clear()
        layer_ws = types.SimpleNamespace(
            w13_weight=torch.nn.Parameter(w13_orig.clone(), requires_grad=False),
            w2_weight=torch.nn.Parameter(w2_orig.clone(), requires_grad=False),
        )
        with envs.SGLANG_SAIL_12BIT_BF16_WEIGHTS.override(True):
            self.assertTrue(
                pack_sail_12bit_moe_weights_inplace(layer_ws, force_release_bf16=True)
            )
            store = sail_moe_mod._get_scratch_store()
            # Deferred until materialize_sail_12bit_moe_scratch() exits CPU-backed weight region.
            self.assertEqual(len(store), 0)
            sail_moe_mod.materialize_sail_12bit_moe_scratch()
            self.assertEqual(len(store), 1)
            reserved_buf = next(iter(store.values()))[0][1]
            self.assertGreaterEqual(
                reserved_buf.numel(), w13_orig.numel() + w2_orig.numel()
            )
            s1 = torch.cuda.Stream()
            s2 = torch.cuda.Stream()
            with torch.cuda.stream(s1):
                w13_s1, _ = unpack_sail_12bit_moe_weights(
                    layer_ws.w13_weight, layer_ws.w2_weight
                )
            # While s1's recorded stream wrapper reports in-flight GPU work
            # (query() == False), concurrent s2 gets an isolated workspace.
            slot_stream_obj = next(iter(store.values()))[0][0]
            with patch.object(slot_stream_obj, "query", return_value=False):
                with torch.cuda.stream(s2):
                    w13_s2, _ = unpack_sail_12bit_moe_weights(
                        layer_ws.w13_weight, layer_ws.w2_weight
                    )
            torch.cuda.synchronize()
            self.assertEqual(w13_s1.data_ptr(), reserved_buf.data_ptr())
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
            envs.SGLANG_SAIL_12BIT_BF16_WEIGHTS.override(True),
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

        # 4. Runtime exclusion guards & deferred loader finalization:
        # DWDP, offload, torch.compile, defer_sail_12bit_prepack + finalize,
        # apply_router_weight_on_input (topk>1), Inkling direct MoE, and
        # decode-regime-exceeded release guard.
        with patch.object(
            unquant_mod,
            "get_parallel",
            return_value=types.SimpleNamespace(dwdp_size=2),
        ):
            self.assertFalse(unquant_mod._sail_12bit_moe_runtime_allowed())

        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE

        def _make_exact_fused_moe(w13_t, w2_t, cfg_obj, method_obj=None):
            with patch.object(
                FusedMoE, "__init__", lambda self: torch.nn.Module.__init__(self)
            ):
                m_layer = FusedMoE()
            m_layer.register_parameter(
                "w13_weight", torch.nn.Parameter(w13_t, requires_grad=False)
            )
            m_layer.register_parameter(
                "w2_weight", torch.nn.Parameter(w2_t, requires_grad=False)
            )
            m_layer.moe_runner_config = cfg_obj
            m_layer.num_experts = int(w13_t.shape[0])
            m_layer.num_local_experts = int(w13_t.shape[0])
            m_layer._skip_aiter_moe_shuffle = True
            if method_obj is not None:
                m_layer.quant_method = method_obj
            return m_layer

        # Deferred loader flow (WeightCacheDaemon / ShardedStateLoader /
        # PreshardedModelLoader._first_time_load_and_dump):
        # process_weights_after_loading inside defer_sail_12bit_prepack() leaves
        # raw BF16 untouched (safe to dump state_dict), and
        # finalize_sail_12bit_model_weights() packs the populated weights.
        deferred_method = UnquantizedFusedMoEMethod()
        deferred_method.moe_runner_config = cfg
        deferred_method.runner = MoeRunner(MoeRunnerBackend.TRITON, cfg)
        deferred_layer = _make_exact_fused_moe(
            torch.zeros_like(w13_orig),
            torch.zeros_like(w2_orig),
            cfg,
            deferred_method,
        )
        with envs.SGLANG_SAIL_12BIT_BF16_WEIGHTS.override(True):
            with unquant_mod.defer_sail_12bit_prepack():
                deferred_layer.quant_method.process_weights_after_loading(
                    deferred_layer
                )
            self.assertFalse(deferred_layer.quant_method._has_sail_12bit_moe)
            self.assertIsNone(
                getattr(deferred_layer.w13_weight, "_sail_12bit_moe", None)
            )
            # Now populate real weights via .data.copy_() (like ShardedStateLoader)
            # and verify state_dict still holds intact full BF16 weights before finalize.
            deferred_layer.w13_weight.data.copy_(w13_orig)
            deferred_layer.w2_weight.data.copy_(w2_orig)
            self.assertTrue(
                torch.equal(deferred_layer.state_dict()["w13_weight"], w13_orig)
            )
            unquant_mod.finalize_sail_12bit_model_weights(deferred_layer)
            self.assertTrue(deferred_layer.quant_method._has_sail_12bit_moe)
            self.assertFalse(deferred_layer.w13_weight._sail_12bit_bf16_kept)
            w13_u_def, w2_u_def = unpack_moe(deferred_layer.w13_weight._sail_12bit_moe)
            self.assertLess(
                (
                    (w13_u_def.float() - w13_orig.float()).norm()
                    / w13_orig.float().norm()
                ).item(),
                1e-4,
            )
            self.assertLess(
                (
                    (w2_u_def.float() - w2_orig.float()).norm() / w2_orig.float().norm()
                ).item(),
                1e-4,
            )

            # Subclasses of FusedMoE (e.g. MuseSpark1xInt4Experts) and subclasses
            # of UnquantizedFusedMoEMethod (e.g. BeamUnquantizedFusedMoEMethod)
            # must be skipped so custom forward paths never see 0-strided dummies.
            class _SubFusedMoE(FusedMoE):
                def __init__(self):
                    torch.nn.Module.__init__(self)

            class _SubUnquantMoEMethod(UnquantizedFusedMoEMethod):
                pass

            sub_layer = _SubFusedMoE()
            sub_layer.register_parameter(
                "w13_weight", torch.nn.Parameter(w13_orig.clone(), requires_grad=False)
            )
            sub_layer.register_parameter(
                "w2_weight", torch.nn.Parameter(w2_orig.clone(), requires_grad=False)
            )
            sub_layer.moe_runner_config = cfg
            sub_layer._skip_aiter_moe_shuffle = True
            base_m = UnquantizedFusedMoEMethod()
            base_m.moe_runner_config = cfg
            base_m.runner = MoeRunner(MoeRunnerBackend.TRITON, cfg)
            base_m.process_weights_after_loading(sub_layer)
            self.assertFalse(base_m._has_sail_12bit_moe)
            self.assertIsNone(getattr(sub_layer.w13_weight, "_sail_12bit_moe", None))

            sub_m = _SubUnquantMoEMethod()
            sub_m.moe_runner_config = cfg
            sub_m.runner = MoeRunner(MoeRunnerBackend.TRITON, cfg)
            exact_for_sub_m = _make_exact_fused_moe(
                w13_orig.clone(), w2_orig.clone(), cfg, sub_m
            )
            sub_m.process_weights_after_loading(exact_for_sub_m)
            self.assertFalse(sub_m._has_sail_12bit_moe)
            self.assertIsNone(
                getattr(exact_for_sub_m.w13_weight, "_sail_12bit_moe", None)
            )

            # Save helpers & WeightChecker must reject / safely handle released MoE weights.
            from sglang.srt.model_executor.weight_checker import WeightChecker
            from sglang.srt.model_loader.loader import ShardedStateLoader

            with self.assertRaises(RuntimeError):
                ShardedStateLoader.save_model(deferred_layer, "/tmp/unused_sharded_out")
            with (
                patch(
                    "sglang.srt.model_executor.weight_checker.assert_weight_cache_inactive"
                ),
                patch(
                    "sglang.srt.model_executor.weight_checker.get_parallel",
                    return_value=types.SimpleNamespace(
                        tp_rank=0,
                        tp_size=1,
                        dp_rank=0,
                        attn_dp_size=1,
                        pp_rank=0,
                        pp_size=1,
                    ),
                ),
            ):
                checker = WeightChecker(get_model=lambda: deferred_layer)
                checker._snapshot()
                checker._reset_tensors()
                checker._compare()

        # apply_router_weight_on_input=True with top_k=2 skips prepack cleanly.
        cfg_inw_k2 = MoeRunnerConfig(
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=2,
            hidden_size=hidden_size,
            intermediate_size_per_partition=inter_dim,
            activation="silu",
            is_gated=True,
            apply_router_weight_on_input=True,
        )
        method_inw = UnquantizedFusedMoEMethod()
        method_inw.moe_runner_config = cfg_inw_k2
        method_inw.runner = MoeRunner(MoeRunnerBackend.TRITON, cfg_inw_k2)
        layer_inw = _make_exact_fused_moe(
            w13_orig.clone(), w2_orig.clone(), cfg_inw_k2, method_inw
        )
        with envs.SGLANG_SAIL_12BIT_BF16_WEIGHTS.override(True):
            method_inw.process_weights_after_loading(layer_inw)
            self.assertFalse(method_inw._has_sail_12bit_moe)
            self.assertIsNone(getattr(layer_inw.w13_weight, "_sail_12bit_moe", None))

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
        layer_ink = _make_exact_fused_moe(
            w13_orig.clone(), w2_orig.clone(), cfg, method
        )
        layer_ink.inference_moe_w13_interleaved = True
        with envs.SGLANG_SAIL_12BIT_BF16_WEIGHTS.override(True):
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
            envs.SGLANG_SAIL_12BIT_BF16_WEIGHTS.override(True),
            patch.object(sail_moe_mod, "_configured_max_decode_bs", return_value=128),
            patch.object(
                sail_moe_mod,
                "_effective_free_vram_bytes",
                return_value=(4 * (1024**3), 128 * (1024**3)),
            ),
        ):
            self.assertFalse(pack_sail_12bit_moe_weights_inplace(layer_reg))
            self.assertIsNone(getattr(layer_reg.w13_weight, "_sail_12bit_moe", None))

        # [P1-1] Forced BaseFusedOp TORCH / native backend unpacks released 12-bit
        # MoE weights instead of reading 0-strided placeholders; load-time forced
        # backend skips 12-bit MoE packing upfront.
        from sglang.kernels.fused_op import set_fused_op_backend
        from sglang.kernels.spec import KernelBackend

        x_nat = torch.randn((5, hidden_size), dtype=torch.bfloat16, device="cuda") * 0.5
        tids_nat = torch.randint(
            0, num_experts, (5, 2), dtype=torch.int32, device="cuda"
        )
        tw_nat = torch.softmax(
            torch.randn((5, 2), dtype=torch.float32, device="cuda"), dim=-1
        )
        disp_nat = StandardDispatchOutput(
            hidden_states=x_nat,
            hidden_states_scale=None,
            topk_output=StandardTopKOutput(
                topk_weights=tw_nat,
                topk_ids=tids_nat,
                router_logits=torch.zeros(
                    (5, num_experts), dtype=torch.float32, device="cuda"
                ),
            ),
        )
        ref_nat = _ref_moe_bf16(x_nat, w13_orig, w2_orig, tw_nat, tids_nat)
        with envs.SGLANG_SAIL_12BIT_BF16_WEIGHTS.override(True):
            out_forced_kw = method(
                deferred_layer, disp_nat, backend=KernelBackend.TORCH
            )
        cos_nat = F.cosine_similarity(
            ref_nat.float().flatten(),
            out_forced_kw.hidden_states.float().flatten(),
            dim=0,
        ).item()
        self.assertGreater(cos_nat, 0.9999)
        try:
            set_fused_op_backend(KernelBackend.TORCH)
            self.assertFalse(unquant_mod._sail_12bit_moe_runtime_allowed())
            out_forced_global = method(deferred_layer, disp_nat)
            cos_global = F.cosine_similarity(
                ref_nat.float().flatten(),
                out_forced_global.hidden_states.float().flatten(),
                dim=0,
            ).item()
            self.assertGreater(cos_global, 0.9999)
            self.assertTrue(
                torch.allclose(
                    out_forced_kw.hidden_states,
                    out_forced_global.hidden_states,
                    atol=1e-2,
                    rtol=1e-2,
                )
            )
        finally:
            set_fused_op_backend(None)

        # [P1-2] UNO speculative LoRA disables 12-bit MoE packing, and
        # FusedMoEWithLoRA rejects MoE layers whose BF16 weights were released.
        with patch(
            "sglang.srt.runtime_context.get_spec",
            return_value=types.SimpleNamespace(
                uno_lora_path="/tmp/uno_adapter", speculative_algorithm="UNO"
            ),
        ):
            self.assertFalse(unquant_mod._sail_12bit_moe_runtime_allowed())

        from sglang.srt.lora.layers import FusedMoEWithLoRA

        with self.assertRaisesRegex(
            ValueError, "Routed-expert LoRA requires retained BF16 MoE weights"
        ):
            FusedMoEWithLoRA(deferred_layer, types.SimpleNamespace())

        # [P1-3] Multi-rank check_weights participates in control_request_all_gather_object
        # even when a local rank raises RuntimeError, and sync_tp_peers / post_load
        # unify pack and _weight_export_error across peers.
        from sglang.srt.managers.io_struct import CheckWeightsReqInput
        from sglang.srt.managers.scheduler_components import weight_updater

        failing_runner = types.SimpleNamespace(
            check_weights=lambda **kw: (_ for _ in ()).throw(
                RuntimeError("raw_checksum unavailable on rank 1")
            )
        )
        fake_mgr = types.SimpleNamespace(
            _select_runners=lambda selector: [("target", failing_runner)],
        )
        gathered_calls = []

        def _fake_control_gather(obj):
            gathered_calls.append(obj)
            return [({"total_Params": 1}, None), obj]

        with patch.object(
            weight_updater,
            "control_request_all_gather_object",
            side_effect=_fake_control_gather,
        ):
            chk_out = weight_updater.SchedulerWeightUpdaterManager.check_weights(
                fake_mgr, CheckWeightsReqInput(action="raw_checksum")
            )
        self.assertEqual(len(gathered_calls), 1)
        self.assertFalse(chk_out.success)
        self.assertIn("rank=1", chk_out.message)

        layer_peer_reject = types.SimpleNamespace(
            w13_weight=torch.nn.Parameter(w13_orig.clone(), requires_grad=False),
            w2_weight=torch.nn.Parameter(w2_orig.clone(), requires_grad=False),
            moe_runner_config=cfg,
        )
        with (
            envs.SGLANG_SAIL_12BIT_BF16_WEIGHTS.override(True),
            patch.object(
                sail_moe_mod,
                "_agree_moe_pack_across_tp_peers",
                return_value=(False, False),
            ),
        ):
            self.assertFalse(
                pack_sail_12bit_moe_weights_inplace(
                    layer_peer_reject, sync_tp_peers=True
                )
            )
            self.assertIsNone(
                getattr(layer_peer_reject.w13_weight, "_sail_12bit_moe", None)
            )
            self.assertEqual(
                layer_peer_reject.w13_weight.untyped_storage().nbytes(),
                w13_orig.numel() * 2,
            )

        # [P1-4] & [P2-3] DP-attention + speculative tokens scale _configured_max_decode_bs,
        # post_load materializes scratch with enable_cpu_backup=False, and
        # _get_prefill_scratch reuses the single buffer across warmup -> CUDA Graph -> idle stream.
        with (
            patch.object(
                sail_moe_mod,
                "get_exec",
                return_value=types.SimpleNamespace(
                    moe=types.SimpleNamespace(moe_a2a_backend="none"),
                    graph=types.SimpleNamespace(
                        cuda_graph_config=types.SimpleNamespace(
                            decode=types.SimpleNamespace(max_bs=16, bs=[1, 8, 16])
                        )
                    ),
                    dllm=types.SimpleNamespace(dllm_algorithm=None),
                ),
            ),
            patch.object(
                sail_moe_mod,
                "get_parallel",
                return_value=types.SimpleNamespace(attn_dp_size=4),
            ),
            patch.object(
                sail_moe_mod,
                "get_schedule",
                return_value=types.SimpleNamespace(max_running_requests=None),
            ),
            patch.object(
                sail_moe_mod, "max_speculative_num_draft_tokens", return_value=3
            ),
        ):
            self.assertEqual(sail_moe_mod._configured_max_decode_bs(), 16 * 4 * 3)

        clear_sail_12bit_moe_scratch(force=True)
        sail_moe_mod._get_pending_scratch_elems().clear()
        region_calls = []

        class _FakeSaver:
            @contextlib.contextmanager
            def region(self, tag, enable_cpu_backup=False):
                region_calls.append((tag, enable_cpu_backup))
                yield

        need_elems = w13_orig.numel() + w2_orig.numel()
        sail_moe_mod._record_required_prefill_scratch(
            need_elems, torch.device("cuda", torch.cuda.current_device())
        )
        dummy_root = torch.nn.Module()
        dummy_root.moe = deferred_layer
        # Disabled by default: finalize_sail_12bit_post_load must be a complete no-op.
        sail_moe_mod.finalize_sail_12bit_post_load(
            dummy_root,
            memory_saver_adapter=_FakeSaver(),
            weight_memory_tag="weights",
            is_draft_worker=False,
        )
        self.assertEqual(region_calls, [])
        self.assertIsNone(getattr(dummy_root, "_weight_export_error", None))
        with envs.SGLANG_SAIL_12BIT_BF16_WEIGHTS.override(True):
            sail_moe_mod.finalize_sail_12bit_post_load(
                dummy_root,
                memory_saver_adapter=_FakeSaver(),
                weight_memory_tag="weights",
                is_draft_worker=False,
            )
        self.assertEqual(region_calls, [("weights", False)])
        self.assertIsNotNone(getattr(dummy_root, "_weight_export_error", None))

        # SchedulerWeightUpdaterManager.check_weights(action="raw_checksum") rejects
        # released 0-strided MoE weights cleanly instead of hashing dummy zeros.
        released_runner = types.SimpleNamespace(
            model=deferred_layer,
            check_weights=lambda **kw: {"ok": True},
        )
        raw_mgr = types.SimpleNamespace(
            _select_runners=lambda selector: [("target", released_runner)],
        )
        with patch.object(
            weight_updater,
            "control_request_all_gather_object",
            side_effect=lambda value: [value],
        ):
            raw_out = weight_updater.SchedulerWeightUpdaterManager.check_weights(
                raw_mgr, CheckWeightsReqInput(action="raw_checksum")
            )
        self.assertFalse(raw_out.success)
        self.assertIn("raw_checksum is unavailable", raw_out.message)

        dev_cur = torch.device("cuda", torch.cuda.current_device())
        s_cap = torch.cuda.Stream(device=dev_cur)
        s_fwd = torch.cuda.Stream(device=dev_cur)
        with torch.cuda.stream(s_cap):
            buf_warm = sail_moe_mod._get_prefill_scratch(need_elems, dev_cur)
            ptr_warm = buf_warm.data_ptr()
        g_sc = torch.cuda.CUDAGraph()
        captured_ptr = {}
        with torch.cuda.graph(g_sc, stream=s_cap):
            buf_cg = sail_moe_mod._get_prefill_scratch(need_elems, dev_cur)
            captured_ptr["ptr"] = buf_cg.data_ptr()
        torch.cuda.synchronize()
        self.assertEqual(captured_ptr["ptr"], ptr_warm)
        with torch.cuda.stream(s_fwd):
            buf_fwd = sail_moe_mod._get_prefill_scratch(need_elems, dev_cur)
            self.assertEqual(buf_fwd.data_ptr(), ptr_warm)
        self.assertEqual(len(sail_moe_mod._get_scratch_store()[dev_cur]), 1)
        # clear_sail_12bit_moe_scratch() preserves graph-captured buffer pointer,
        # while force=True clears both scratch slots and pending element counts.
        clear_sail_12bit_moe_scratch()
        self.assertEqual(len(sail_moe_mod._get_scratch_store()[dev_cur]), 1)
        self.assertEqual(len(sail_moe_mod._get_pending_scratch_elems()), 1)
        clear_sail_12bit_moe_scratch(force=True)
        self.assertEqual(len(sail_moe_mod._get_pending_scratch_elems()), 0)

        # Round-3 [P1-1]: modelexpress skips MoE packing/release, and
        # _maybe_pack_sail_12bit_moe is idempotent across finalize passes.
        with patch(
            "sglang.srt.runtime_context.get_model",
            return_value=types.SimpleNamespace(
                load_format="remote_instance",
                remote_instance_weight_loader_backend="modelexpress",
            ),
        ):
            self.assertFalse(unquant_mod._sail_12bit_moe_runtime_allowed())
            self.assertTrue(sail_moe_mod._transfer_engine_seed_enabled())

        idem_method = UnquantizedFusedMoEMethod()
        idem_method.moe_runner_config = cfg
        idem_method.runner = MoeRunner(MoeRunnerBackend.TRITON, cfg)
        idem_layer = _make_exact_fused_moe(
            w13_orig.clone(), w2_orig.clone(), cfg, idem_method
        )
        with (
            envs.SGLANG_SAIL_12BIT_BF16_WEIGHTS.override(True),
            patch.object(
                unquant_mod,
                "_get_sail_12bit_moe_pack",
                wraps=unquant_mod._get_sail_12bit_moe_pack,
            ) as spy_pack_getter,
        ):
            idem_method.process_weights_after_loading(idem_layer)
            self.assertEqual(spy_pack_getter.call_count, 1)
            unquant_mod.finalize_sail_12bit_model_weights(idem_layer)
            self.assertEqual(spy_pack_getter.call_count, 1)


if __name__ == "__main__":
    unittest.main()
