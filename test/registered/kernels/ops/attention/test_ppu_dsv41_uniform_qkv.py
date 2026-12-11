"""Regression for the opt-in DeepGEMM uniform-FP8 QKV handoff."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.dsv4.kv_norm_rope_store import (
    fused_k_norm_rope_uniform_fp8,
)
from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8
from sglang.srt.layers import ppu_dsv41_qkv as qkv
from sglang.srt.utils.device import is_sail
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=90, suite="extra-test-1-gpu-ppu")


class TestPPUDSV41UniformQKV(unittest.TestCase):
    @torch.inference_mode()
    def test_verify_position_cast_is_shared_and_refreshed_on_replay(self):
        if not is_sail() or torch.cuda.get_device_capability() != (8, 9):
            self.skipTest("requires PPU1.5")
        batch = object()
        positions = torch.arange(32, dtype=torch.int64, device="cuda")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph), qkv.verify_qkv_positions_scope(batch, positions):
            first = qkv._qkv_positions_i32(batch, positions)
            second = qkv._qkv_positions_i32(batch, positions)
            self.assertIs(first, second)

        for offset in (1, 7, 11):
            positions.add_(offset)
            graph.replay()
            torch.testing.assert_close(first, positions.to(torch.int32), rtol=0, atol=0)

    def test_uniform_cache_bytes_and_packet_order_after_graph_replay(self):
        self._check_replay(256, with_indexer=False)

    def test_joint_indexer_q_at_verify_sizes(self):
        for rows in (32, 256):
            with self.subTest(rows=rows):
                self._check_replay(rows, with_indexer=True)

    @torch.inference_mode()
    def _check_replay(self, rows, *, with_indexer):
        if not is_sail() or torch.cuda.get_device_capability() != (8, 9):
            self.skipTest("requires PPU1.5")
        if (
            qkv.get_uniform_qkv() is None
            or qkv.get_uniform_qkv(packet_weights=True) is None
        ):
            self.skipTest("requires DeepGEMM uniform QKV and packet Q-B")
        import deep_gemm

        device = "cuda"
        page_size = 5
        d = torch.arange(5120, device=device)
        row = torch.arange(rows, device=device)
        x = (((d[None, :] + row[:, None]) % 17 - 8) / 4).to(torch.bfloat16)
        values = x.to(torch.float8_e4m3fn)
        x_scale = torch.ones((rows, 1), device=device)
        cls = getattr(qkv.mhc, "HcTokenFP8Input", SimpleNamespace)
        x_quant = cls(values=values, scale=x_scale, output_dtype=torch.bfloat16)

        def weights(n, k):
            idx = torch.arange(n, device=device)
            mat = torch.zeros((n, k), device=device, dtype=torch.bfloat16)
            mat[idx, idx.remainder(k)] = (idx % 7 + 1).to(mat.dtype) / 8
            return mat.to(torch.float8_e4m3fn), torch.ones((n, 1), device=device)

        a, a_scale = weights(1792, 5120)
        b, b_scale = weights(32768, 1280)
        packet_b, packet_scale = deep_gemm.prepare_q_b_packet_weights(b, b_scale)
        index_b, index_scale = weights(4096, 1280)
        index_scale.mul_(0.25)
        q_norm = torch.ones(1280, device=device, dtype=torch.bfloat16)
        kv_norm = torch.ones(512, device=device, dtype=torch.bfloat16)
        freqs = torch.tensor([1, 1j, -1, -1j], device=device, dtype=torch.complex64)
        freqs = freqs[:, None].expand(-1, 32).contiguous()
        cos_sin = torch.view_as_real(freqs).transpose(1, 2).reshape(4, 64)
        positions = torch.arange(rows, device=device, dtype=torch.int64) % 4
        slots = torch.arange(1, rows + 1, device=device, dtype=torch.int32)
        slots[2::8] = 0
        slots[4::8] = -1
        cache = torch.empty(
            (rows // page_size + 2, 512 * page_size), dtype=values.dtype, device=device
        )
        ref_cache = torch.empty_like(cache)
        projected = torch.empty((rows, 1792), dtype=x.dtype, device=device)

        def linear(w, sf, **kwargs):
            return SimpleNamespace(weight=w.t(), weight_scale=sf, **kwargs)

        def projections(w, sf, **kwargs):
            if not with_indexer:
                return linear(w, sf, **kwargs), None
            combined_w = torch.cat(
                (w.view(torch.uint8), index_b.view(torch.uint8))
            ).view(w.dtype)
            combined_sf = torch.cat((sf, index_scale))
            return (
                linear(combined_w[:32768], combined_sf[:32768], **kwargs),
                SimpleNamespace(
                    use_int8=False,
                    n_local_heads=32,
                    n_heads=32,
                    index_head_dim=128,
                    wq_b=linear(combined_w[32768:], combined_sf[32768:]),
                ),
            )

        main, indexer = projections(packet_b, packet_scale, mega_q_b_project=object())
        attn = SimpleNamespace(
            fuse_wqa_wkv=True,
            mega_wq_b_permuted=True,
            q_head_norm=False,
            attn_tp_size=1,
            n_local_heads=64,
            indexer=indexer,
            compress_ratio=1,
            layer_id=0,
            eps=1e-6,
            wqkv_a=linear(a, a_scale),
            wq_b=main,
            q_norm=SimpleNamespace(weight=q_norm),
            kv_norm=SimpleNamespace(weight=kv_norm),
            mega_cos_sin_cache=cos_sin,
        )
        pool = SimpleNamespace(
            uniform_fp8=True,
            request_window=None,
            get_swa_raw_buffer=lambda _: cache,
            get_swa_key_page_size=lambda: page_size,
        )
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(
                is_decode=lambda: False, is_target_verify=lambda: True
            )
        )
        backend = SimpleNamespace(
            get_swa_out_cache_loc=lambda _: slots,
            native_q_projection_positions=lambda *_: None,
        )

        def run():
            return qkv.try_project(attn, x, x_quant, positions, batch, backend, pool)

        with (
            patch.object(qkv.mhc, "HcTokenFP8Input", cls, create=True),
            patch.object(qkv, "_is_channelwise_fp8", return_value=True),
        ):
            self.assertIsNotNone(run())
            with patch.object(
                backend, "native_q_projection_positions", return_value=positions
            ):
                self.assertIsNone(run(), "preserve native rotated-Q8 producer")
            with patch.object(attn, "indexer", object()):
                self.assertIsNone(run(), "preserve unsupported indexers")
            if with_indexer:
                with patch.object(indexer.wq_b, "weight", index_b.clone().t()):
                    self.assertIsNone(run(), "unpacked/replaced weights must fall back")
            with patch.object(qkv, "get_uniform_qkv", return_value=None):
                self.assertIsNone(run(), "missing packet Q-B API must fall back")
            with patch.object(pool, "uniform_fp8", False):
                self.assertIsNone(run(), "preserve non-uniform caches")
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph), qkv.verify_qkv_positions_scope(batch, positions):
                replayed = run()

            for changed in (False, True):
                if changed:
                    positions.add_(1).remainder_(4)
                    slots.copy_(slots.roll(1))
                    values.view(torch.uint8).copy_(values.view(torch.uint8).flip(1))
                cache.view(torch.uint8).fill_(0xA5)
                ref_cache.view(torch.uint8).fill_(0xA5)
                graph.replay()
                deep_gemm.fp8_gemm_nt((values, x_scale), (a, a_scale), projected)
                real = slots > 0
                fused_k_norm_rope_uniform_fp8(
                    projected[real, 1280:].contiguous(),
                    kv_norm,
                    attn.eps,
                    freqs,
                    positions[real],
                    slots[real],
                    ref_cache,
                )
                torch.testing.assert_close(
                    cache.view(torch.uint8), ref_cache.view(torch.uint8)
                )
                main_plain, indexer_plain = projections(b, b_scale)
                with (
                    patch.object(attn, "wq_b", main_plain),
                    patch.object(attn, "indexer", indexer_plain),
                ):
                    expected_q, expected_index = run()
                main_q, actual_index = replayed
                torch.testing.assert_close(main_q, expected_q, rtol=0, atol=0)
                if not with_indexer:
                    self.assertIsNone(actual_index)
                    continue
                self.assertTrue(actual_index.is_contiguous())
                torch.testing.assert_close(actual_index, expected_index, rtol=0, atol=0)
                q_lora = projected[:, :1280].float()
                q_lora *= torch.rsqrt(q_lora.square().mean(-1, keepdim=True) + attn.eps)
                q_lora = (q_lora * q_norm).to(torch.bfloat16).contiguous()
                separate_index = torch.empty_like(
                    actual_index, memory_format=torch.contiguous_format
                )
                deep_gemm.fp8_gemm_nt(
                    sglang_per_token_quant_fp8(q_lora),
                    (index_b, index_scale),
                    separate_index,
                )
                torch.testing.assert_close(
                    actual_index, separate_index, rtol=0.015625, atol=0.0005
                )


if __name__ == "__main__":
    unittest.main()
