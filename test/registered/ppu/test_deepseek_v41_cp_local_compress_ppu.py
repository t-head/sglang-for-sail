"""PPU multi-chunk C2 pair-split parity test for DSV4.1 CP local compress + fused store."""

from __future__ import annotations

from types import SimpleNamespace
import unittest

import torch
from torch import nn

from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=20, suite="extra-test-1-gpu-ppu")


def _dequant_main_kv(
    cache: torch.Tensor, slots: torch.Tensor, page_size: int, layout
) -> torch.Tensor:
    """Dequantize SAIL production KV layouts (V4 and V41_FP4_NEW) to fp32 [n, 512]."""
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.srt.layers.quantization.fp8 import DSV4_DEQUANT_FP4_TABLE

    data_stride, scale_base, scale_stride = layout.row_addressing(page_size)
    table = DSV4_DEQUANT_FP4_TABLE.to(cache.device).float()
    out = []
    for s in slots.tolist():
        page, off = divmod(int(s), page_size)
        row_bytes = cache[page]
        d_start = off * data_stride
        s_start = scale_base + off * scale_stride
        if layout is KVLayout.V4:
            # 448 fp8 e4m3 nope + 64 bf16 rope, 7 ue8m0 scales (+1 pad) per 64 nope values
            nope_fp8 = row_bytes[d_start : d_start + 448].view(torch.float8_e4m3fn).float()
            rope_bf16 = row_bytes[d_start + 448 : d_start + 576].view(torch.bfloat16).float()
            ue8m0 = row_bytes[s_start : s_start + 7].to(torch.int32) & 0xFF
            scales = torch.exp2(ue8m0.float() - 127.0).unsqueeze(-1)
            nope = (nope_fp8.view(7, 64) * scales).reshape(448)
            out.append(torch.cat((nope, rope_bf16), dim=0))
        elif layout is KVLayout.V41_FP4_NEW:
            # Interleaved 288B/token: 256B packed e2m1 (512 values) + 32B fp8 e4m3 scales (per 16 values)
            packed = row_bytes[d_start : d_start + 256].to(torch.uint8)
            codes = torch.stack([packed & 0x0F, (packed >> 4) & 0x0F], dim=-1)
            vals = table[codes.long()].flatten()
            scales = row_bytes[s_start : s_start + 32].view(torch.float8_e4m3fn).float()
            out.append((vals.view(32, 16) * scales.unsqueeze(-1)).reshape(512))
        else:
            raise ValueError(f"Unsupported test layout: {layout}")
    return torch.stack(out, dim=0)


def _dequant_fp4_index_k(
    idx_buf: torch.Tensor, slots: torch.Tensor, page_size: int
) -> torch.Tensor:
    """Dequantize packed FP4 index-K rows (64B payload + 4B ue8m0 scales) to fp32 [n, 128]."""
    from sglang.srt.layers.quantization.fp8 import DSV4_DEQUANT_FP4_TABLE

    table = DSV4_DEQUANT_FP4_TABLE.to(idx_buf.device).float()
    out = []
    for s in slots.tolist():
        page, off = divmod(int(s), page_size)
        row_bytes = idx_buf[page]
        payload = row_bytes[off * 64 : (off + 1) * 64].to(torch.uint8)
        codes = torch.stack([payload & 0x0F, (payload >> 4) & 0x0F], dim=-1)
        vals = table[codes.long()].flatten()
        exps = (
            row_bytes[page_size * 64 + off * 4 : page_size * 64 + (off + 1) * 4].to(
                torch.int32
            )
            & 0xFF
        )
        scales = torch.exp2(exps.float() - 127.0).repeat_interleave(32)
        out.append(vals * scales)
    return torch.stack(out, dim=0)


class TestDeepseekV41CPLocalCompressPPU(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        if not torch.cuda.is_available():
            raise unittest.SkipTest("PPU/CUDA device is required")
        from sglang.srt.utils.device import get_device_sm, is_sail

        if not (is_sail() and get_device_sm() == 89):
            raise unittest.SkipTest("SAIL SM89 PPU is required")

    def test_multichunk_c2_pair_split_kv_index_and_ring_parity(self):
        from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
        from sglang.kernels.ops.kvcache.dsv4_fp4_index_k_cache import (
            store_fp4_index_k_cache,
        )
        from sglang.srt.layers.attention import deepseek_v4_backend as dsv4
        from sglang.srt.layers.attention.dsv4.dsv41_sparse import (
            DeepseekV41Compressor,
            RMSNorm,
        )
        from sglang.srt.mem_cache.deepseek_v4_compress_state import CompressStatePool
        from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4SingleKVPool

        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
        torch.manual_seed(20270103)

        hidden_size = 256
        head_dim = 512
        rope_dim = 64
        index_dim = 128
        page_size = 64
        num_pages = 8
        ring_size = 4
        cp_size = 4

        compressor = DeepseekV41Compressor(
            hidden_size=hidden_size,
            head_dim=head_dim,
            compress_ratio=2,
            eps=1e-6,
            fused_compress=True,
        ).to(device=device, dtype=torch.bfloat16)
        wk = nn.Linear(head_dim, index_dim, bias=False, dtype=torch.bfloat16).to(device)
        k_norm = RMSNorm(index_dim, 1e-6).to(device=device, dtype=torch.bfloat16)

        inv = 1.0 / (
            10000 ** (torch.arange(0, rope_dim, 2, device=device).double() / rope_dim)
        )
        angles = torch.arange(256, device=device).double()[:, None] * inv[None]
        freqs_cis = (
            torch.polar(torch.ones_like(angles), angles)
            .to(torch.complex64)
            .contiguous()
        )

        def index_keys_ref(latent: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
            k = k_norm(wk(latent))
            return dsv4._rope_fq4(k, freqs, rope_dim)

        layer = SimpleNamespace(
            layer_id=0,
            compress_ratio=2,
            rope_head_dim=rope_dim,
            freqs_cis=freqs_cis,
            compressor=compressor,
            indexer=SimpleNamespace(
                owns_k=True,
                use_int8=False,
                index_head_dim=index_dim,
                rope_head_dim=rope_dim,
                forward_wk=wk,
                k_norm=k_norm,
                index_keys=index_keys_ref,
            ),
        )

        # Cover both SAIL production KV layouts: default V4 and auto C1/C2 V41_FP4_NEW
        for layout in (KVLayout.V4, KVLayout.V41_FP4_NEW):
            with self.subTest(layout=layout.name):
                torch.manual_seed(20270103)

                def make_pool_and_backend(kv_layout=layout):
                    kv_pool = DeepSeekV4SingleKVPool(
                        size=num_pages * page_size,
                        page_size=page_size,
                        dtype=torch.uint8,
                        qk_nope_head_dim=head_dim - rope_dim,
                        qk_rope_head_dim=rope_dim,
                        layer_num=1,
                        device="cuda:0",
                        enable_memory_saver=False,
                        kv_layout=kv_layout,
                    )
                    kv_cache = kv_pool.get_key_buffer(0)
                    idx_cache = torch.zeros(
                        num_pages, page_size * 68, dtype=torch.uint8, device=device
                    )
                    state_pool = CompressStatePool(
                        size=8 * ring_size,
                        ring_size=ring_size,
                        overlap=False,
                        head_dim=head_dim,
                        dtype=torch.float32,
                        device="cuda:0",
                        enable_memory_saver=False,
                        ratio=2,
                        request_scoped=True,
                    )
                    pool = SimpleNamespace(
                        uniform_fp8=False,
                        get_extra_key_buffer=lambda _lid: kv_cache,
                        get_extra_key_page_size=lambda _lid: page_size,
                        get_extra_key_layout=lambda _lid: kv_layout,
                        get_attention_compress_states=lambda _lid: state_pool,
                        low_ratio_index_k_is_split=lambda _lid: False,
                        get_index_k_with_scale_buffer=lambda _lid: idx_cache,
                        get_index_k_page_size=lambda _ratio: page_size,
                        set_extra_key_buffer_fused=lambda layer_id, loc, cache_k, freqs_cis=None: kv_pool.set_key_buffer_fused(
                            0, loc, cache_k, freqs_cis=freqs_cis
                        ),
                        set_index_k_fp4=lambda layer_id, loc, cache_k: store_fp4_index_k_cache(
                            input=cache_k,
                            cache=idx_cache,
                            loc=loc,
                            page_size=page_size,
                            rne=False,
                        ),
                    )
                    backend = SimpleNamespace(
                        token_to_kv_pool=pool,
                        forward_metadata=SimpleNamespace(core_metadata=None),
                    )
                    backend._low_ratio_pair_partners = (
                        lambda **kw: dsv4.DeepseekV4AttnBackend._low_ratio_pair_partners(
                            backend, **kw
                        )
                    )
                    backend._low_ratio_write_group = (
                        lambda *a, **kw: dsv4.DeepseekV4AttnBackend._low_ratio_write_group(
                            backend, *a, **kw
                        )
                    )
                    return backend, kv_cache, idx_cache, state_pool

                b_fused, kv_fused, idx_fused, st_fused = make_pool_and_backend()
                b_torch, kv_torch, idx_torch, st_torch = make_pool_and_backend()

                chunks = [
                    ([(2, 0), (2, 1), (2, 2)], [(5, 0), (5, 1), (5, 2), (5, 3)]),
                    ([(2, 3), (2, 4), (2, 5)], [(5, 4), (5, 5), (5, 6)]),
                ]
                slot_base = {2: 128, 5: 256}

                for chunk_idx, (r0_rows, r1_rows) in enumerate(chunks):
                    live_rows = r0_rows + r1_rows
                    n_live = len(live_rows)
                    pad = 2
                    x_live = (
                        torch.randn(
                            (n_live, hidden_size), device=device, dtype=torch.bfloat16
                        )
                        * 0.25
                    )
                    req = torch.tensor(
                        [r for r, _ in live_rows], device=device, dtype=torch.int64
                    )
                    pos = torch.tensor(
                        [p for _, p in live_rows], device=device, dtype=torch.int64
                    )
                    raw_live = [slot_base[r] + p for r, p in live_rows]
                    c2_live = [
                        loc // 2 if p % 2 == 1 else -1
                        for (_r, p), loc in zip(live_rows, raw_live)
                    ]
                    raw_loc = torch.tensor(
                        raw_live + [0] * pad, device=device, dtype=torch.int64
                    )
                    c2_loc = torch.tensor(
                        c2_live + [0] * pad, device=device, dtype=torch.int64
                    )
                    core = SimpleNamespace(
                        raw_out_loc=raw_loc, c1_out_loc=raw_loc, c2_out_loc=c2_loc
                    )
                    b_fused.forward_metadata.core_metadata = core
                    b_torch.forward_metadata.core_metadata = core

                    projected_shards = [
                        compressor.project_fused(x_live[r::cp_size].contiguous())
                        for r in range(cp_size)
                    ]
                    projected_global = torch.empty(
                        (n_live, 2 * head_dim), device=device, dtype=torch.float32
                    )
                    for r in range(cp_size):
                        projected_global[r::cp_size] = projected_shards[r]

                    starts = torch.tensor(
                        [0, len(r0_rows)], device=device, dtype=torch.int32
                    )
                    lens = torch.tensor(
                        [len(r0_rows), len(r1_rows)], device=device, dtype=torch.int32
                    )
                    dsv4.DeepseekV4AttnBackend._low_ratio_compress_fused(
                        b_fused,
                        layer,
                        None,
                        req,
                        pos,
                        extend_offsets=(starts, lens),
                        projected=projected_global,
                    )
                    dsv4.DeepseekV4AttnBackend._low_ratio_compress_torch(
                        b_torch, layer, x_live, req, pos
                    )

                    state_locs = st_fused.translate_from_req_position_to_state_loc(
                        req, pos
                    )
                    torch.testing.assert_close(
                        st_fused.kv_score_buffer.kv_score[state_locs],
                        st_torch.kv_score_buffer.kv_score[state_locs],
                        rtol=1e-2,
                        atol=1e-2,
                        msg=f"{layout.name} chunk {chunk_idx} ring state mismatch",
                    )

                completed_slots = torch.tensor(
                    [64, 65, 66, 128, 129, 130], device=device
                )
                kv_f_deq = _dequant_main_kv(kv_fused, completed_slots, page_size, layout)
                kv_t_deq = _dequant_main_kv(kv_torch, completed_slots, page_size, layout)
                min_cos = 0.999 if layout is KVLayout.V4 else 0.995
                max_rel = 0.03 if layout is KVLayout.V4 else 0.06
                for i, s in enumerate(completed_slots.tolist()):
                    cos_kv = torch.nn.functional.cosine_similarity(
                        kv_f_deq[i], kv_t_deq[i], dim=0
                    ).item()
                    rel_kv = (
                        (kv_f_deq[i] - kv_t_deq[i]).norm() / kv_t_deq[i].norm()
                    ).item()
                    self.assertGreater(
                        cos_kv, min_cos, f"{layout.name} KV slot {s} cos={cos_kv}"
                    )
                    self.assertLess(
                        rel_kv, max_rel, f"{layout.name} KV slot {s} rel_l2={rel_kv}"
                    )

                idx_f_deq = _dequant_fp4_index_k(idx_fused, completed_slots, page_size)
                idx_t_deq = _dequant_fp4_index_k(idx_torch, completed_slots, page_size)
                for i, s in enumerate(completed_slots.tolist()):
                    cos_idx = torch.nn.functional.cosine_similarity(
                        idx_f_deq[i], idx_t_deq[i], dim=0
                    ).item()
                    rel_idx = (
                        (idx_f_deq[i] - idx_t_deq[i]).norm() / idx_t_deq[i].norm()
                    ).item()
                    self.assertGreater(
                        cos_idx, 0.995, f"{layout.name} Index-K slot {s} cos={cos_idx}"
                    )
                    self.assertLess(
                        rel_idx, 0.05, f"{layout.name} Index-K slot {s} rel_l2={rel_idx}"
                    )

                untouched_slots = torch.tensor([0, 131], device=device)
                self.assertEqual(
                    float(
                        _dequant_main_kv(
                            kv_fused, untouched_slots, page_size, layout
                        ).abs().max()
                    ),
                    0.0,
                )
                self.assertEqual(
                    float(
                        _dequant_fp4_index_k(
                            idx_fused, untouched_slots, page_size
                        ).abs().max()
                    ),
                    0.0,
                )


if __name__ == "__main__":
    unittest.main()
