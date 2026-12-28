"""Isolated PPU1.7 accuracy check and A/B for the CP-local prefill projection."""

import math
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.dsv4 import fused_q_norm_rope, fused_rope_inplace
from sglang.srt.layers.attention.deepseek_v4_mega_backend import (
    interleave_query_rows,
    pack_query,
)
from sglang.srt.layers.attention.dsv4.ppu_mega_prefill import (
    _pack_wo_a_scales,
    _project_wo_a_grouped,
    cos_sin_table,
    interleave_packed_query_scales,
    is_available,
    mega_prefill,
    pack_ppu_gemm_scales,
    prepare_wo_a,
    project_wo_a,
    unpack_output_scales,
)
from sglang.test.test_utils import CustomTestCase


class TestDSV41MegaPrefill(CustomTestCase):
    def test_wqb_packed_norm(self):
        from flashinfer.norm import rmsnorm

        from sglang.kernels.ops.layernorm.rmsnorm_mxfp8 import rmsnorm_mxfp8
        from sglang.kernels.ops.quantization.per_token_group_quant_packed_sfa import (
            sglang_per_token_group_quant_fp8_packed_ue8m0 as quant,
        )

        torch.manual_seed(42)
        w = torch.randn(1280, device="cuda", dtype=torch.bfloat16)
        for m in (1, 24, 127, 128, 129):
            x = torch.randn((m, 1792), device="cuda", dtype=w.dtype)[:, :1280]
            x[0, :32] = 0
            y, q, sf = rmsnorm_mxfp8(x, w, 1e-6, ppu_packed=True)
            torch.testing.assert_close(y, rmsnorm(x, w, 1e-6), rtol=0.008, atol=1e-6)
            ref_q, ref_sf = quant(y)
            self.assertTrue(torch.equal(q.view(torch.uint8), ref_q.view(torch.uint8)))
            self.assertTrue(torch.equal(sf, ref_sf))

    def test_wqb_packed_dispatch(self):
        from sglang.srt.models import deepseek_v4 as v4

        layer = v4.MQALayer.__new__(v4.MQALayer)
        torch.nn.Module.__init__(layer)
        layer.is_dsv41 = True
        layer.wq_b = SimpleNamespace(
            quant_method=SimpleNamespace(), weight_scale_inv_ppu_packed=True
        )
        layer.q_norm = torch.nn.RMSNorm(
            1280, eps=1e-6, device="cuda", dtype=torch.bfloat16
        )
        layer.q_norm.variance_epsilon = 1e-6
        x = torch.randn((24, 1792), device="cuda", dtype=torch.bfloat16)[:, :1280]
        with (
            patch("sglang.srt.runtime_context.get_exec") as ctx,
            patch(
                "sglang.srt.batch_invariant_ops.is_batch_invariant_mode_enabled",
                return_value=False,
            ),
            v4.envs.SGLANG_OPT_FUSED_Q_A_RMSNORM_QUANT.override(True),
        ):
            cfg = ctx.return_value.deterministic
            cfg.enable_deterministic_inference = False
            y, (q, sf) = layer._normalize_q_lora(x)
            self.assertEqual(y.dtype, torch.bfloat16)
            self.assertEqual(q.dtype, torch.float8_e4m3fn)
            self.assertEqual(sf.dtype, torch.int32)
            self.assertEqual(sf.shape, (128, 10))
            with v4.envs.SGLANG_OPT_FUSED_Q_A_RMSNORM_QUANT.override(False):
                y, fallback = layer._normalize_q_lora(x)
                self.assertIs(y, fallback)
            cfg.enable_deterministic_inference = True
            y, fallback = layer._normalize_q_lora(x)
            self.assertIs(y, fallback)
            cfg.enable_deterministic_inference = False
            layer.wq_b.weight_scale_inv_ppu_packed = None
            y, fallback = layer._normalize_q_lora(x)
            self.assertIs(y, fallback)

    def test_dspark_uniform_rows(self):
        from sglang.kernels.ops.attention.dsv4.attn_metadata_kernels import (
            expand_uniform_rows,
        )

        for bs, width in ((1, 5), (4, 6), (43, 6), (64, 5)):
            ids = torch.arange(bs, device="cuda").flip(0)
            for dtype in (torch.int32, torch.int64):
                lens = ids.to(dtype) + 128
                for verify in (False, True):
                    causal, repeated, ends = expand_uniform_rows(
                        lens, ids, width, verify=verify
                    )
                    expected = lens + width if verify else lens
                    offsets = torch.arange(1 - width, 1, device="cuda", dtype=dtype)
                    torch.testing.assert_close(
                        causal, (expected[:, None] + offsets).flatten()
                    )
                    torch.testing.assert_close(repeated, ids.repeat_interleave(width))
                    if verify:
                        torch.testing.assert_close(ends, expected)
                    else:
                        self.assertIsNone(ends)

    def test_dspark_finalize_tokens(self):
        from sglang.kernels.ops.speculative.dspark.dspark_accept import (
            finalize_accept_lens,
        )
        from sglang.kernels.ops.speculative.dspark.dspark_verify_window import (
            build_out_tokens,
            finalize_and_build_tokens,
        )

        ids = torch.arange(64, device="cuda")
        correct, bonus, trim = ids.int() % 6, ids + 1000, ids % 2
        for pad in (0, 1):
            draft = torch.arange(64 * (5 + pad), device="cuda").view(64, -1)[:, pad:]
            prefix = ids + 1024 if pad else ids.int() + 1024
            actual = finalize_and_build_tokens(draft, correct, bonus, prefix, trim)
            ref = finalize_accept_lens(
                correct_len=correct, cap_trim_lens=trim, prefix_lens=prefix
            )
            tokens = build_out_tokens(
                draft_tokens=draft,
                correct_len=correct,
                bonus=bonus,
                verify_num_draft_tokens=6,
                gamma=5,
            )
            torch.testing.assert_close(
                actual, (ref.commit_lens, ref.new_seq_lens, ref.cap_trim_lens, tokens)
            )

    def test_dspark_stack_packed_scales(self):
        import deep_gemm

        from sglang.kernels.ops.speculative.dspark.dspark_draft_model import (
            _build_stacked_wkv_weight,
        )

        def pack(sf):
            return deep_gemm.transform_sf_into_required_layout(
                sf, sf.shape[0] * 32, 5120, (1, 32, 32), is_sfa=False
            )

        method = SimpleNamespace(
            block_quant=True,
            w8a8_block_fp8_linear=True,
            quant_config=SimpleNamespace(weight_block_size=[32, 32]),
        )
        scales = [
            torch.exp2(torch.randint(-8, 8, (16, 160), device="cuda").float())
            for _ in range(3)
        ]
        layers = [
            SimpleNamespace(
                quant_method=method,
                weight=torch.empty(
                    (512, 5120), device="cuda", dtype=torch.float8_e4m3fn
                ),
                weight_scale_inv_ppu_packed=pack(sf),
            )
            for sf in scales
        ]
        stacked = _build_stacked_wkv_weight(wkv_linears=layers)
        torch.testing.assert_close(stacked.fp8_scale, pack(torch.cat(scales)))

    def test_wo_a_switch(self):
        from sglang.srt.layers.attention.dsv4.ppu_mega_prefill import (
            supports_mxfp8_einsum,
        )
        from sglang.srt.models import deepseek_v4 as v4

        torch.manual_seed(17)
        layer = v4.MQALayer.__new__(v4.MQALayer)
        torch.nn.Module.__init__(layer)
        layer.is_dsv41 = True
        layer.n_local_heads, layer.n_local_groups = 64, 8
        layer.head_dim, layer.qk_rope_head_dim = 512, 64
        layer.o_lora_rank = 1024
        layer.compress_ratio = 0
        layer.attn_mqa = layer.mega_cos_sin_cache = None
        layer.wo_b = SimpleNamespace(
            input_is_parallel=True,
            weight=torch.empty(1, 8192, device="meta"),
            weight_scale_inv_ppu_packed=True,
        )
        weight = torch.randn(8192, 4096, device="cuda", dtype=torch.bfloat16)
        layer.wo_a = SimpleNamespace(weight=weight)
        layer.mega_wo_a = prepare_wo_a(weight, 8)
        x = torch.randn(24, 64, 512, device="cuda", dtype=torch.bfloat16)
        positions = torch.arange(24, device="cuda")
        layer.freqs_cis = torch.ones(24, 32, device="cuda", dtype=torch.complex64)
        data = x.view(24, 8, 4096).to(torch.float8_e4m3fn)
        sf = torch.full((24, 8, 32), 0x7F7F7F7F, device="cuda", dtype=torch.int32)
        grouped = (
            data.transpose(0, 1).contiguous(),
            _pack_wo_a_scales(sf),
            sf.new_full((8,), 24),
        )
        backend = SimpleNamespace(
            forward=lambda **kw: grouped if kw.get("grouped_wo_a") else (data, sf),
            is_dspark_draft=False,
            trtllm_attn=False,
        )
        batch = SimpleNamespace(forward_mode=v4.ForwardMode.DECODE)
        outputs = []
        packed = []
        for enabled in (False, True):
            with (
                patch.object(v4, "_FP8_WO_A_GEMM", enabled),
                v4.envs.SGLANG_SAIL_OPT_DSV41_FP8_WO_A_DECODE.override(False),
            ):
                layer.mega_wo_a_einsum = v4._use_ppu_mega_wo_a_einsum()
                self.assertEqual(
                    layer.mega_wo_a_einsum, enabled and supports_mxfp8_einsum()
                )
                outputs.append(layer._mega_core(x, None, batch, backend))
                y, scales = layer._mega_core(
                    x, None, batch, backend, allow_mxfp8_output=True
                )
                # Padded rows are not consumed by WO_B.
                live = scales.view(64, 32, 4)[:, :24, 0]
                packed.append((y.view(torch.uint8), live))
                ordinary = layer._try_ppu_fp8_wo_a(x, positions, batch, backend)
                if enabled:
                    self.assertEqual(ordinary.shape, (24, 8, 1024))
                    self.assertTrue(torch.isfinite(ordinary).all())
                else:
                    self.assertIsNone(ordinary)
        torch.testing.assert_close(outputs[0], outputs[1])
        torch.testing.assert_close(packed[0], packed[1], rtol=0, atol=0)

    def test_mxfp8_wo_a_einsum(self):
        from sglang.srt.layers.attention.dsv4.ppu_mega_prefill import (
            supports_mxfp8_einsum,
        )

        if not supports_mxfp8_einsum():
            self.skipTest("Requires PPU K32 fp8_einsum with FP8 output")
        from deep_gemm.utils.math import per_token_cast_to_fp8

        from sglang.srt.models.deepseek_v4 import _ppu_mega_wo_a_einsum

        def quantize(shape):
            t = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
            x, sf = per_token_cast_to_fp8(t.flatten(0, 1), True, 32, True)
            return x.view_as(t), sf.view(*t.shape[:2], -1)

        def dequantize(x, sf):
            scales = unpack_output_scales(sf)
            return (x.float().unflatten(-1, (-1, 32)) * scales.unsqueeze(-1)).flatten(
                -2
            )

        torch.manual_seed(17)
        w, sw = quantize((8, 1024, 4096))
        wt = dequantize(w, sw).transpose(1, 2)
        weight_sf = torch.stack([pack_ppu_gemm_scales(s) for s in sw])
        for m in (1, 24, 129, 192, 257):
            x, sx = quantize((m, 8, 4096))
            out = torch.empty(m, 8, 1024, device="cuda", dtype=torch.bfloat16)
            actual = _ppu_mega_wo_a_einsum((x, sx), w, weight_sf, out, False)
            self.assertIs(actual, out)
            expected = torch.bmm(dequantize(x, sx).transpose(0, 1), wt).transpose(0, 1)
            torch.testing.assert_close(out.float(), expected, rtol=0.005, atol=0.01)
            if m > 192:
                continue
            grouped = (
                x.transpose(0, 1).contiguous(),
                _pack_wo_a_scales(sx),
                sx.new_full((8,), m),
            )
            y, sf = _ppu_mega_wo_a_einsum(grouped, w, weight_sf, None, True)
            ref, ref_sf = per_token_cast_to_fp8(out.flatten(1), True, 32, True)
            torch.testing.assert_close(y.view(torch.uint8), ref.view(torch.uint8))
            words = sf.view(-1, 64, 32, 4).permute(0, 3, 2, 1).reshape(-1, 64)
            torch.testing.assert_close(words[:m], ref_sf)

    def test_mega_decode_grouped_output(self):
        from sglang.kernels.ops.attention.flash_mla_interface import (
            flash_mla_mega_decode,
        )
        from sglang.kernels.ops.quantization.ppu_wo_a import pack_wo_a_decode

        # Exercise SWA along with a second, FP4-compressed KV pool.
        cache = torch.ones(4, 64, 1, 528, dtype=torch.uint8, device="cuda")
        cache[..., :512].random_(0, 64)
        cache[..., 512:] = 127  # UE8M0 scale 1
        extra = torch.ones_like(cache[..., :288]).contiguous()
        extra[..., :256].random_(0, 256)
        extra[..., 256:] = 56  # E4M3 scale 1
        table = torch.randn(256, 64, device="cuda")
        for rows in (24, 129):
            q = torch.randn(rows, 64, 512, device="cuda", dtype=torch.bfloat16)
            pos = torch.arange(rows, device="cuda", dtype=torch.int32)
            ids = torch.randint(256, (rows, 128), device="cuda", dtype=torch.int32)
            args = (q, cache, ids, pos, table, 512**-0.5)
            kwargs = dict(extra_kv=extra, extra_indices=ids)
            orig, scales, lse = flash_mla_mega_decode(*args, **kwargs)
            result = flash_mla_mega_decode(*args, grouped_wo_a=True, **kwargs)
            if len(result) == 3:
                # Older wheels fall back to the original layout.
                self.assertTrue(
                    torch.equal(result[0].view(torch.uint8), orig.view(torch.uint8))
                )
                self.assertTrue(torch.equal(result[1], scales))
                continue
            x, sf, actual_lse, counts = result
            ref, ref_sf, ref_counts = pack_wo_a_decode(orig, scales)
            self.assertTrue(torch.equal(x.view(torch.uint8), ref.view(torch.uint8)))
            self.assertTrue(torch.equal(counts, ref_counts))
            torch.testing.assert_close(actual_lse, lse)

            def live(s):
                # Padded rows are undefined in the direct-write kernel.
                unpacked = s.view(8, -1, 32, 32, 4).transpose(2, 4)
                return unpacked.reshape(8, -1, 32)[:, :rows]

            self.assertTrue(torch.equal(live(sf), live(ref_sf)))

    def test_decode_pack_with_partial_scale_tiles(self):
        from sglang.kernels.ops.quantization.ppu_wo_a import pack_wo_a_decode

        for rows in (2, 30, 32, 33, 127, 128, 129, 192):
            data = torch.randint(256, (rows, 8, 4096), device="cuda", dtype=torch.uint8)
            scales = torch.arange(rows * 8 * 32, device="cuda", dtype=torch.int32).view(
                rows, 8, 32
            )
            if rows in (30, 33, 129):
                # MegaAttention stores the token dimension contiguously.
                scales = (
                    torch.arange(rows * 32 * 8, device="cuda", dtype=torch.int32)
                    .view(8, 32, rows)
                    .permute(2, 0, 1)
                )
            x, sf, counts = pack_wo_a_decode(data.view(torch.float8_e4m3fn), scales)
            torch.testing.assert_close(x.view(torch.uint8), data.transpose(0, 1))
            torch.testing.assert_close(sf, _pack_wo_a_scales(scales))
            torch.testing.assert_close(counts, torch.full_like(counts, rows))

    def test_grouped_wo_b_quantization(self):
        from sglang.kernels.ops.quantization.per_token_group_quant_packed_sfa import (
            sglang_per_token_group_quant_fp8_packed_ue8m0 as quantize,
        )

        for rows in (2, 6, 24, 30, 33, 127, 128, 129, 192):
            y = torch.randn(8, rows, 1024, device="cuda", dtype=torch.bfloat16)
            y[0, 0].zero_()
            ref, ref_sf = quantize(y.transpose(0, 1).contiguous().flatten(1))
            actual, sf = quantize(y)
            self.assertTrue(
                torch.equal(actual.view(torch.uint8), ref.view(torch.uint8))
            )
            self.assertTrue(torch.equal(sf, ref_sf))

    def test_block32_query_interleave(self):
        for heads in (64, 128):
            rows = heads * 512
            scales = torch.arange(rows // 32 * 10, dtype=torch.int32).view(-1, 10)
            logical = scales.repeat_interleave(32, dim=0)
            packed = pack_ppu_gemm_scales(logical)
            actual = interleave_packed_query_scales(packed, heads)
            order = torch.arange(rows).view(heads, 32, 16).transpose(0, 1).flatten()
            torch.testing.assert_close(actual, pack_ppu_gemm_scales(logical[order]))
            q = torch.arange(rows * 2).view(2, heads, 512)
            expected = interleave_query_rows(q.flatten(1).t().contiguous(), heads)
            torch.testing.assert_close(pack_query(q, heads).flatten(1), expected.t())
            padded = pack_query(q[:, :32], heads).view(2, 32, heads, 16)
            torch.testing.assert_close(
                padded[:, :, :32], q[:, :32].view(2, 32, 32, 16).transpose(1, 2)
            )
            self.assertEqual(padded[:, :, 32:].count_nonzero().item(), 0)

    def test_grouped_scale_tail(self):
        for rows in (1, 6, 31, 32, 33, 127, 128, 129, 192):
            scales = torch.arange(rows * 8 * 32, dtype=torch.int32).view(rows, 8, 32)
            expected = torch.stack(
                [pack_ppu_gemm_scales(group) for group in scales.unbind(1)]
            )
            torch.testing.assert_close(_pack_wo_a_scales(scales), expected)

    def test_grouped_projection_layout(self):
        # Exercise a short final chunk without allocating full-size model weights.
        rows, groups, width, rank = 4096 + 1, 8, 256, 16
        data = torch.randint(256, (rows, groups, width), dtype=torch.uint8)
        scales = torch.arange(rows * groups * 2, dtype=torch.int32).view(
            rows, groups, 2
        )
        expected = torch.randn(rows, groups, rank, dtype=torch.bfloat16)
        output = torch.empty_like(expected)
        weight = torch.empty(groups, rank, width)
        start = 0

        def reference_gemm(lhs, rhs, y, counts, size, **kwargs):
            nonlocal start
            end = start + size
            self.assertEqual(lhs[0].stride(1), width)
            torch.testing.assert_close(counts, torch.full_like(counts, size))
            torch.testing.assert_close(
                lhs[0].view(torch.uint8), data[start:end].transpose(0, 1)
            )
            for group in range(groups):
                torch.testing.assert_close(
                    lhs[1][group], pack_ppu_gemm_scales(scales[start:end, group])
                )
            y.copy_(expected[start:end].transpose(0, 1))
            start = end

        actual = _project_wo_a_grouped(
            data.view(torch.float8_e4m3fn), scales, weight, None, output, reference_gemm
        )
        self.assertIs(actual, output)
        torch.testing.assert_close(actual, expected)

    def test_ppu_scale_layout_with_partial_tile(self):
        rows, width = 33, 4
        logical = torch.arange(rows * width, dtype=torch.int32).view(rows, width)
        actual = pack_ppu_gemm_scales(logical).flatten()
        expected = torch.full((128 * width,), 0x7F7F7F7F, dtype=torch.int32)
        for row in range(rows):
            for column in range(width):
                index = column * 128 + (row % 32) * 4 + row // 32
                expected[index] = logical[row, column]
        torch.testing.assert_close(actual, expected)

    def test_packed_scale_byte_order(self):
        packed = torch.tensor([0x817F7E00, 0x7F7F7FFF], dtype=torch.int64).to(
            torch.int32
        )
        expected = torch.tensor([2.0**-127, 0.5, 1.0, 4.0, float("nan"), 1.0, 1.0, 1.0])
        torch.testing.assert_close(
            unpack_output_scales(packed), expected, rtol=0, atol=0, equal_nan=True
        )

    def test_block32_query_gemm(self):
        import deep_gemm

        from sglang.kernels.ops.quantization.per_token_group_quant_packed_sfa import (
            sglang_per_token_group_quant_fp8_packed_ue8m0,
        )

        torch.manual_seed(17)
        heads, k, tokens = 64, 1280, 256
        n = heads * 512
        x = torch.randn(tokens, k, device="cuda", dtype=torch.bfloat16)
        lhs = sglang_per_token_group_quant_fp8_packed_ue8m0(x)
        weight = torch.randn(n, k, device="cuda").to(torch.float8_e4m3fn)
        scales = torch.exp2(
            torch.randint(-5, 3, (n // 32, k // 32), device="cuda").float()
        )
        packed = deep_gemm.transform_sf_into_required_layout(
            scales, n, k, (1, 32, 32), is_sfa=False
        )

        def project(w, sf):
            out = x.new_empty(tokens, n)
            deep_gemm.ppu0017_fp8_fp4_gemm_nt(
                lhs,
                (w, sf),
                out,
                recipe_a=(1, 32),
                recipe_b=(1, 32),
                disable_ue8m0_cast=True,
            )
            return out.view(tokens, heads, 512)

        expected = pack_query(project(weight, packed), heads)
        actual = project(
            interleave_query_rows(weight, heads),
            interleave_packed_query_scales(packed, heads),
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_projection(self):
        from flash_mla import flash_mla_sparse_fwd

        self.assertTrue(is_available())
        device = torch.device("cuda")
        torch.manual_seed(11)
        for rows in (33, 256, 2048, 4224, 16384):
            with self.subTest(rows=rows):
                q = torch.randn(rows, 64, 512, device=device, dtype=torch.bfloat16)
                kv = torch.randn(512, 1, 512, device=device, dtype=torch.bfloat16)
                weight = torch.randn(
                    8 * 1024, 4096, device=device, dtype=torch.bfloat16
                ) / math.sqrt(4096)
                packed_weight, weight_scale = prepare_wo_a(weight, 8)
                positions = torch.arange(rows, device=device, dtype=torch.int32)
                angles = positions.float()[:, None] * torch.linspace(
                    0.001, 1, 32, device=device
                )
                freqs = torch.polar(torch.ones_like(angles), angles)
                cos_sin = cos_sin_table(freqs)
                indices = (
                    torch.arange(128, device=device, dtype=torch.int32)[None, None, :]
                    + positions[:, None, None]
                ) % kv.shape[0]
                lengths = (positions % 128 + 1).contiguous()
                indices.masked_fill_(
                    torch.arange(128, device=device)[None, None, :]
                    >= lengths[:, None, None],
                    -1,
                )
                sink = torch.randn(64, device=device)
                scale = 512**-0.5

                def rotate(tensor, inverse=False):
                    fused_rope_inplace(
                        tensor[..., -64:],
                        None,
                        freqs,
                        positions=positions,
                        inverse=inverse,
                    )
                    return tensor

                def baseline():
                    import deep_gemm

                    rotated_q = torch.empty_like(q)
                    fused_q_norm_rope(q, rotated_q, None, freqs, positions)
                    output, _, _ = flash_mla_sparse_fwd(
                        rotated_q,
                        kv,
                        indices,
                        scale,
                        attn_sink=sink,
                        topk_length=lengths,
                    )
                    result = output.new_empty((rows, 8, 1024))
                    deep_gemm.einsum(
                        "bhr,hdr->bhd",
                        rotate(output, inverse=True).view(rows, 8, 4096),
                        weight.view(8, 1024, 4096),
                        result,
                    )
                    return result

                def candidate():
                    data, scales = mega_prefill(
                        q,
                        kv,
                        indices,
                        lengths,
                        positions,
                        cos_sin,
                        sink,
                        scale,
                        8,
                        False,
                        1e-6,
                    )
                    if os.getenv("PPU_MEGA_DEBUG") == "1":
                        for name, tensor in (
                            ("weight", packed_weight.float()),
                            ("weight_scale", weight_scale),
                            ("attention", data.float()),
                            ("attention_scale", unpack_output_scales(scales)),
                        ):
                            print(
                                name,
                                tensor.shape,
                                tensor.isfinite().float().mean().item(),
                                flush=True,
                            )
                    return project_wo_a(data, scales, packed_weight, weight_scale)

                expected = baseline().float()
                actual = candidate().float()
                error = ((actual - expected).norm() / expected.norm()).item()
                print(f"rows={rows} relative_l2={error:.5f}", flush=True)
                self.assertTrue(expected.isfinite().all(), "nonfinite BF16 baseline")
                self.assertTrue(
                    actual.isfinite().all(), "nonfinite MegaAttention projection"
                )
                self.assertLess(error, 0.06)

                if os.getenv("PPU_MEGA_RUN_BENCH") == "1":
                    for name, run in (("bf16", baseline), ("mega_fp8", candidate)):
                        for warmup in range(3):
                            run()
                        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
                        start.record()
                        for iteration in range(10):
                            run()
                        end.record()
                        end.synchronize()
                        print(
                            f"rows={rows} {name}={start.elapsed_time(end) / 10:.3f} ms"
                        )


if __name__ == "__main__":
    unittest.main()
