"""Regression for the opt-in DeepGEMM uniform-FP8 QKV handoff."""

import unittest
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.kernels.ops.attention import flash_mla_interface
from sglang.kernels.ops.attention.dsv4.kv_norm_rope_store import (
    fused_k_norm_rope_uniform_fp8,
)
from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8
from sglang.srt.environ import envs
from sglang.srt.layers import ppu_dsv41_qkv as qkv
from sglang.srt.layers.attention.deepseek_v4_backend import DSV4AttnMetadata
from sglang.srt.layers.attention.deepseek_v4_mega_backend import (
    DeepseekV4MegaAttnBackend,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.utils.device import is_sail
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=90, suite="extra-test-1-gpu-ppu")


class TestPPUDSV41UniformQKV(unittest.TestCase):
    def test_fused_q8_dispatch_is_opt_in_and_packet_only(self):
        attn = SimpleNamespace(layer_id=3, compress_ratio=1)
        batch, positions = object(), object()
        backend = SimpleNamespace(
            native_q_projection_positions=Mock(return_value=positions)
        )
        flag = envs.SGLANG_EXPERIMENT_PPU_DSV41_FUSED_QKV_Q8
        with flag.override(False):
            self.assertIsNone(qkv._fused_q8_positions(attn, batch, backend, 256, True))
        with flag.override(True):
            self.assertIsNone(qkv._fused_q8_positions(attn, batch, backend, 256, False))
            for rows in (32, 64, 192, 1024):
                self.assertIsNone(
                    qkv._fused_q8_positions(attn, batch, backend, rows, True)
                )
            backend.native_q_projection_positions.assert_not_called()
            self.assertIs(
                qkv._fused_q8_positions(attn, batch, backend, 256, True), positions
            )
            backend.native_q_projection_positions.assert_called_once_with(
                batch, 3, 1, 256, fused_qkv=True
            )
            backend.native_q_projection_positions.return_value = None
            self.assertIsNone(qkv._fused_q8_positions(attn, batch, backend, 256, True))

    @patch.object(
        flash_mla_interface, "supports_native_fp8_rotated_query", return_value=True
    )
    def test_fused_q8_positions_require_fixed_width_native_verify(self, _):
        positions = torch.arange(256, dtype=torch.int32)
        metadata = Mock(spec=DSV4AttnMetadata)
        metadata.positions = positions
        metadata.swa_page_indices = torch.empty(256, 128, dtype=torch.int32)
        backend = SimpleNamespace(
            native_fp8=True,
            trtllm_attn=False,
            is_dspark_draft=False,
            forward_metadata=SimpleNamespace(core_attn_metadata=metadata),
            token_to_kv_pool=SimpleNamespace(
                get_swa_key_buffer_radix=lambda _: torch.empty(2, 64 * 512),
                get_swa_key_bytes_per_token=lambda: 512,
                get_swa_key_page_size=lambda: 64,
            ),
        )
        backend.q_projection_plan = partial(
            DeepseekV4MegaAttnBackend.q_projection_plan, backend
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            ragged_verify_layout=None,
        )
        select = DeepseekV4MegaAttnBackend.native_q_projection_positions
        for rows in (32, 64, 128, 192, 256, 512):
            metadata.positions = torch.arange(rows, dtype=torch.int32)
            metadata.swa_page_indices = torch.empty(rows, 128, dtype=torch.int32)
            result = select(backend, batch, 0, 0, rows, fused_qkv=True)
            self.assertIs(
                result, metadata.positions if rows in (128, 256, 512) else None
            )
        metadata.positions = positions
        metadata.swa_page_indices = torch.empty(256, 128, dtype=torch.int32)
        self.assertIsNone(select(backend, batch, 0, 0, 256))
        self.assertIsNone(select(backend, batch, 0, 0, 1024, fused_qkv=True))
        batch.ragged_verify_layout = object()
        self.assertIsNone(select(backend, batch, 0, 0, 256, fused_qkv=True))
        metadata.positions = torch.arange(1024, dtype=torch.int32)
        self.assertIs(select(backend, batch, 0, 0, 1024), metadata.positions)
        with patch.object(backend, "native_fp8", False):
            self.assertIsNone(select(backend, batch, 0, 0, 1024))
        batch.forward_mode = ForwardMode.DECODE
        self.assertIsNone(select(backend, batch, 0, 0, 1024))

    @torch.inference_mode()
    def test_verify_position_cast_is_shared_and_refreshed_on_replay(self):
        if not is_sail() or torch.cuda.get_device_capability() != (8, 9):
            self.skipTest("requires M890")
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
        for rows in (32, 128, 256, 512):
            with self.subTest(rows=rows):
                self._check_replay(rows, with_indexer=True)

    def test_rotated_packet_q8_at_verify_sizes(self):
        for rows in (128, 256, 512):
            with self.subTest(rows=rows):
                self._check_replay(rows, with_indexer=True, q8=True)

    @torch.inference_mode()
    def _check_replay(self, rows, *, with_indexer, q8=False):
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
        if with_indexer:
            attn._projected_joint_q_b = (
                torch.cat((b.view(torch.uint8), index_b.view(torch.uint8))).view(
                    b.dtype
                ),
                torch.cat((b_scale, index_scale)),
            )
        pool = SimpleNamespace(
            uniform_fp8=True,
            request_window=None,
            get_swa_raw_buffer=lambda _: cache,
            get_swa_key_page_size=lambda: page_size,
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY, ragged_verify_layout=None
        )

        def native_positions(*args, fused_qkv=False):
            return positions.int() if q8 and fused_qkv else None

        backend = SimpleNamespace(
            get_swa_out_cache_loc=lambda _: slots,
            native_q_projection_positions=native_positions,
        )

        def run():
            return qkv.try_project(attn, x, x_quant, positions, batch, backend, pool)

        with (
            envs.SGLANG_EXPERIMENT_PPU_DSV41_FUSED_QKV_Q8.override(q8),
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
            with (
                torch.cuda.graph(graph),
                qkv.verify_qkv_positions_scope(batch, positions),
            ):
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
                # Call the reference kernel directly, bypassing dispatch.
                # BF16 uses the opposite layout; Q8 always uses Packet.
                expected_q = x.new_empty(
                    (rows, 32768), dtype=torch.float8_e4m3fn if q8 else x.dtype
                )
                expected_index = x.new_empty((rows, 4096)) if with_indexer else None
                reference = qkv.get_uniform_qkv(packet_weights=with_indexer)
                reference(
                    (values, x_scale),
                    (a, a_scale),
                    qkv._combined_q_b(attn) if with_indexer else (b, b_scale),
                    q_norm,
                    kv_norm,
                    positions.int(),
                    cos_sin,
                    slots,
                    expected_q,
                    ref_cache.view(-1, page_size, 1, 512),
                    attn.eps,
                    skip_slot_zero=True,
                    index_q=expected_index,
                )
                main_q, actual_index = replayed
                self.assertEqual(main_q.dtype, expected_q.dtype)
                torch.testing.assert_close(
                    main_q.flatten(1).view(torch.uint8), expected_q.view(torch.uint8)
                )
                if not with_indexer:
                    self.assertIsNone(actual_index)
                    continue
                self.assertEqual(actual_index.is_contiguous(), q8 or rows == 256)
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
