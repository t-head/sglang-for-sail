# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Kimi-K3.1 Mega DSA decode, adaptive FP8 w_vc, and guards."""

import math
import types
import unittest
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.attention import ppu_flash_mla
from sglang.srt.environ import envs
from sglang.srt.layers.attention import kimi_dsa_mega as km
from sglang.srt.utils import is_sail
from sglang.test.test_utils import CustomTestCase


@unittest.skipUnless(torch.cuda.is_available() and is_sail(), "requires SAIL PPU")
class TestKimiDSAMegaPPU(CustomTestCase):
    def test_w_vc_fp8_prepare_and_cuda_graph_reload_safety(self):
        """prepare_kimi_mega_w_vc_fp8 updates existing buffers in place across reloads."""
        if not km.has_kimi_mega_fp8_einsum():
            self.skipTest("deep_gemm.fp8_einsum unavailable")
        device = torch.device("cuda")
        torch.manual_seed(11)
        prev_nope = ppu_flash_mla._kimi_mega_nope_supported
        try:
            with envs.SGLANG_SAIL_KIMI_MEGA_DSA.override(True):
                owner = SimpleNamespace()
                w = torch.randn(96, 512, 128, dtype=torch.bfloat16, device=device) * 0.1
                ppu_flash_mla._kimi_mega_nope_supported = False
                self.assertFalse(km.prepare_kimi_mega_w_vc_fp8(owner, w))
                self.assertFalse(hasattr(owner, "_kimi_mega_w_vc_fp8"))
                ppu_flash_mla._kimi_mega_nope_supported = True
                self.assertTrue(km.prepare_kimi_mega_w_vc_fp8(owner, w))
                self.assertTrue(km.has_prepared_kimi_mega_w_vc_fp8(owner, w))
                fp8_ptr = owner._kimi_mega_w_vc_fp8.data_ptr()
                sf_ptr = owner._kimi_mega_w_vc_sf.data_ptr()

                a_bf16 = (
                    torch.randn(16, 96, 512, dtype=torch.bfloat16, device=device) * 0.2
                )
                a_amax = a_bf16.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-4)
                a_sf = (a_amax / 448.0).to(torch.float32).contiguous()
                a_fp8 = (
                    (a_bf16.float() / a_sf).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                )
                _ = km.project_kimi_mega_v_fp8(a_fp8, a_sf, owner)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    out_g = km.project_kimi_mega_v_fp8(a_fp8, a_sf, owner)
                g.replay()
                torch.cuda.synchronize()
                out_before = out_g.clone()

                w.mul_(2.0)
                self.assertTrue(km.prepare_kimi_mega_w_vc_fp8(owner, w))
                self.assertEqual(owner._kimi_mega_w_vc_fp8.data_ptr(), fp8_ptr)
                self.assertEqual(owner._kimi_mega_w_vc_sf.data_ptr(), sf_ptr)

                g.replay()
                torch.cuda.synchronize()
                self.assertTrue(
                    torch.allclose(out_g, out_before * 2.0, atol=5e-2, rtol=3e-2)
                )
        finally:
            ppu_flash_mla._kimi_mega_nope_supported = prev_nope

    def test_dequant_fp8_to_bf16_fallback(self):
        """dequant_kimi_mega_fp8_to_bf16 accurately recovers BF16 output."""
        device = torch.device("cuda")
        torch.manual_seed(19)
        x = torch.randn(8, 96, 512, dtype=torch.bfloat16, device=device) * 0.5
        amax = x.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-4)
        sf = (amax / 448.0).to(torch.float32)
        x_fp8 = (x.float() / sf).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        rec = km.dequant_kimi_mega_fp8_to_bf16(x_fp8, sf.squeeze(-1))
        self.assertEqual(rec.dtype, torch.bfloat16)
        cos = torch.nn.functional.cosine_similarity(
            rec.float().flatten(), x.float().flatten(), dim=0
        ).item()
        self.assertGreater(cos, 0.999)

    def test_dcp8_base2_lse_combine_and_fp8_w_vc(self):
        """Mega decode returns base-2 LSE matching float64 reference across DCP=8."""
        device = torch.device("cuda")
        torch.manual_seed(42)
        batch, heads, n_dim, rope_dim, dv_out = 32, 96, 512, 64, 128
        sm_scale = 576**-0.5

        q_bf16 = (
            torch.randn(
                batch, heads, n_dim + rope_dim, dtype=torch.bfloat16, device=device
            )
            * 0.4
        )
        q_fp8 = q_bf16.to(torch.float8_e4m3fn).contiguous()
        w_vc = (
            torch.randn(heads, n_dim, dv_out, dtype=torch.bfloat16, device=device) * 0.1
        )

        with envs.SGLANG_SAIL_KIMI_MEGA_DSA.override(True):
            if not km.is_kimi_mega_dsa_eligible(
                heads, 576, 512, is_sail=True, rows=batch, topk=256
            ):
                self.skipTest("flash_mla Mega decode unavailable")

            kv_pages, page_size = 64, 64
            kv_fp8 = (
                torch.randn(
                    kv_pages, page_size, 1, 576, dtype=torch.bfloat16, device=device
                )
                * 0.5
            ).to(torch.float8_e4m3fn)
            full_idx = torch.randint(
                0, kv_pages * page_size, (batch, 2048), dtype=torch.int32, device=device
            )
            owner = SimpleNamespace()
            km.prepare_kimi_mega_w_vc_fp8(owner, w_vc)

            kv64 = kv_fp8.to(torch.float64).reshape(-1, 576)
            q64 = q_fp8.to(torch.float64)
            wvc64 = w_vc.to(torch.float64)
            ref = torch.zeros(batch, heads, dv_out, dtype=torch.float64, device=device)
            for b in range(batch):
                ids = (
                    torch.cat(
                        [
                            full_idx[b, r * 256 : (r + 1) * 256]
                            for r in range(8)
                            if r != 3
                        ]
                    )
                    if b == 0
                    else full_idx[b]
                )
                k = kv64[ids]
                p = torch.softmax(torch.matmul(q64[b], k.T) * sm_scale, dim=-1)
                ref[b] = torch.einsum("hr,hrd->hd", torch.matmul(p, k[:, :512]), wvc64)

            for emit_fp8 in (True, False):
                if emit_fp8 and not km.has_kimi_mega_fp8_einsum():
                    continue
                shard_outs, shard_lses = [], []
                for rank in range(8):
                    s_idx = torch.full(
                        (batch, 256), -1, dtype=torch.int32, device=device
                    )
                    s_len = torch.full((batch,), 256, dtype=torch.int32, device=device)
                    s_idx[:] = full_idx[:, rank * 256 : (rank + 1) * 256]
                    if rank == 3:
                        s_idx[0] = -1
                        s_len[0] = 0
                    o, out_sf, lse_b2 = km.forward_kimi_mega_dsa_decode(
                        q_fp8=q_fp8,
                        kv_cache=kv_fp8,
                        indices_2d=s_idx,
                        kv_dim=576,
                        sm_scale=sm_scale,
                        v_head_dim=512,
                        topk_length=s_len,
                        emit_fp8=emit_fp8,
                        convert_lse_base2=True,
                    )
                    if rank == 3:
                        self.assertTrue(torch.all(torch.isneginf(lse_b2[0])))
                    if emit_fp8:
                        self.assertEqual(o.dtype, torch.float8_e4m3fn)
                        self.assertIsNotNone(out_sf)
                        proj = km.project_kimi_mega_v_fp8(o, out_sf, owner)
                    else:
                        self.assertEqual(o.dtype, torch.bfloat16)
                        proj = torch.bmm(o.transpose(0, 1), w_vc).transpose(0, 1)
                    shard_outs.append(proj.float())
                    shard_lses.append(lse_b2.float())

                stacked_lse = torch.stack(shard_lses, dim=0)
                stacked_out = torch.stack(shard_outs, dim=0)
                max_lse = stacked_lse.max(dim=0, keepdim=True).values
                w_lse = torch.exp((stacked_lse - max_lse) * math.log(2.0))
                w_lse = w_lse / w_lse.sum(dim=0, keepdim=True)
                combined = (stacked_out * w_lse.unsqueeze(-1)).sum(dim=0)
                cos = torch.nn.functional.cosine_similarity(
                    combined.to(torch.float64).flatten(), ref.flatten(), dim=0
                ).item()
                self.assertGreater(
                    cos, 0.998, f"emit_fp8={emit_fp8} base-2 LSE combine cos={cos}"
                )


def test_dcp_layout_unaffected_by_kimi_mega_env(monkeypatch):
    """is_mla_dcp_lse_base_on_e must NOT flip on SGLANG_SAIL_KIMI_MEGA_DSA."""
    from sglang.srt.layers.dcp import layout as dcp_layout

    monkeypatch.setenv("SGLANG_SAIL_KIMI_MEGA_DSA", "1")
    monkeypatch.setattr(
        dcp_layout, "get_platform", lambda: SimpleNamespace(is_sail=True)
    )
    monkeypatch.setattr(
        dcp_layout,
        "get_exec",
        lambda: SimpleNamespace(
            kernel=SimpleNamespace(dsa_decode_backend="flashmla_sparse_q8")
        ),
    )
    assert dcp_layout.is_mla_dcp_lse_base_on_e("nsa") is False


def test_env_off_isolation(monkeypatch):
    """All Mega DSA entry points stay inactive when env flag is off."""
    monkeypatch.delenv("SGLANG_SAIL_KIMI_MEGA_DSA", raising=False)
    assert not km.is_kimi_mega_dsa_enabled()
    assert not km.is_kimi_mega_dsa_eligible(96, 576, 512, is_sail=True)


def test_kimi_mega_eligibility_hardening_guards(monkeypatch):
    """Verify SM89, rows>0, 0<topk<=2176, contiguous KV, and DCP+sink guards."""
    from sglang.srt import utils as srt_utils

    monkeypatch.setenv("SGLANG_SAIL_KIMI_MEGA_DSA", "1")
    monkeypatch.setattr(km, "supports_flashmla_kimi_mega_nope", lambda: True)
    monkeypatch.setattr(srt_utils, "get_device_sm", lambda: 89)

    kv_contig = torch.empty((4, 64, 1, 576), dtype=torch.uint8)
    kv_strided = torch.empty((4, 64, 2, 576), dtype=torch.uint8)[:, :, :1, :]
    assert not kv_strided.is_contiguous()

    # Valid baseline
    assert km.is_kimi_mega_dsa_eligible(
        96, 576, 512, is_sail=True, rows=8, topk=2048, kv_cache=kv_contig
    )
    # DCP + attn_sink rejected
    assert not km.is_kimi_mega_dsa_eligible(
        96,
        576,
        512,
        is_sail=True,
        dcp_partial=True,
        has_attn_sink=True,
        rows=8,
        topk=256,
    )
    # Empty batch rejected
    assert not km.is_kimi_mega_dsa_eligible(
        96, 576, 512, is_sail=True, rows=0, topk=256, kv_cache=kv_contig
    )
    # Invalid topk rejected
    assert not km.is_kimi_mega_dsa_eligible(
        96, 576, 512, is_sail=True, rows=8, topk=0, kv_cache=kv_contig
    )
    assert not km.is_kimi_mega_dsa_eligible(
        96, 576, 512, is_sail=True, rows=8, topk=2177, kv_cache=kv_contig
    )
    # Non-contiguous KV cache rejected
    assert not km.is_kimi_mega_dsa_eligible(
        96, 576, 512, is_sail=True, rows=8, topk=256, kv_cache=kv_strided
    )
    # Non-SM89 device rejected
    monkeypatch.setattr(srt_utils, "get_device_sm", lambda: 80)
    assert not km.is_kimi_mega_dsa_eligible(
        96, 576, 512, is_sail=True, rows=8, topk=256, kv_cache=kv_contig
    )


def test_flashmla_kv_padded_heads_unchanged_by_kimi_mega(monkeypatch):
    """Legacy flashmla_kv padding helper stays on 128 even when Mega is enabled."""
    from sglang.srt.layers.attention import dsa_backend

    monkeypatch.setenv("SGLANG_SAIL_KIMI_MEGA_DSA", "1")
    monkeypatch.setattr(dsa_backend, "_is_sail", True)
    monkeypatch.setattr(km, "supports_flashmla_kimi_mega_nope", lambda: True)

    assert dsa_backend._flashmla_kv_padded_heads(96) == 128


def test_forward_kimi_mega_dsa_decode_lse_base2_dispatch(monkeypatch):
    """Pass lse_base2=True directly when FlashMLA supports it; scale fallback otherwise."""
    from sglang.kernels.ops import attention as ops_attention

    calls = []

    def _fake_fn(**kwargs):
        calls.append(kwargs)
        q = kwargs["q"]
        out = torch.zeros((q.shape[0], 96, 512), dtype=torch.bfloat16)
        lse = torch.full((q.shape[0], 96), 2.0, dtype=torch.float32)
        return out, None, lse

    monkeypatch.setattr(ppu_flash_mla, "_import_error", None)
    monkeypatch.setattr(
        ppu_flash_mla,
        "_flashmla",
        SimpleNamespace(
            fused_norm_rope_attn_rope_cast=SimpleNamespace(decode=_fake_fn)
        ),
    )
    monkeypatch.setattr(
        ops_attention,
        "flash_mla_kimi_mega_nope_decode",
        ppu_flash_mla.flash_mla_kimi_mega_nope_decode,
    )
    q = torch.zeros((4, 96, 576), dtype=torch.float8_e4m3fn)
    kv = torch.zeros((2, 64, 1, 576), dtype=torch.float8_e4m3fn)
    idx = torch.zeros((4, 128), dtype=torch.int32)

    monkeypatch.setattr(ppu_flash_mla, "_lse_base2_supported", True)
    _, _, lse1 = km.forward_kimi_mega_dsa_decode(
        q_fp8=q,
        kv_cache=kv,
        indices_2d=idx,
        kv_dim=576,
        sm_scale=0.1,
        v_head_dim=512,
        emit_fp8=False,
        convert_lse_base2=True,
    )
    assert calls[-1].get("lse_base2") is True
    assert torch.allclose(lse1, torch.full_like(lse1, 2.0))

    monkeypatch.setattr(ppu_flash_mla, "_lse_base2_supported", False)
    _, _, lse2 = km.forward_kimi_mega_dsa_decode(
        q_fp8=q,
        kv_cache=kv,
        indices_2d=idx,
        kv_dim=576,
        sm_scale=0.1,
        v_head_dim=512,
        emit_fp8=False,
        convert_lse_base2=True,
    )
    assert "lse_base2" not in calls[-1]
    assert torch.allclose(lse2, torch.full_like(lse2, 2.0 / math.log(2.0)))


def test_unified_backend_resolve_and_tbo_guard(monkeypatch):
    """_resolve_dsa_backend handles hybrid/mode wrapper and _can_consume guards TBO."""
    from sglang.srt.models.deepseek_common.attention_forward_methods import forward_mla

    leaf = SimpleNamespace(name="leaf_dsa")
    hybrid = SimpleNamespace(
        full_attn_backend=SimpleNamespace(_select_backend=lambda mode: leaf)
    )
    fb = SimpleNamespace(attn_backend=hybrid, forward_mode="decode", can_run_tbo=True)
    assert forward_mla._resolve_dsa_backend(fb) is leaf

    monkeypatch.setattr(forward_mla, "_is_sail", True)
    monkeypatch.setattr(forward_mla, "is_kimi_mega_dsa_enabled", lambda: True)
    monkeypatch.setattr(
        forward_mla, "is_in_kimi_piecewise_or_breakable_cuda_graph", lambda: False
    )
    monkeypatch.setattr(forward_mla, "get_attn_backend", lambda: leaf)
    dummy_mod = SimpleNamespace(
        w_vc=torch.empty((96, 512, 128), dtype=torch.bfloat16),
        use_deep_gemm_bmm=False,
        v_head_dim=128,
        kv_lora_rank=512,
    )
    assert not forward_mla.DeepseekMLAForwardMixin._can_consume_kimi_mega_fp8_output(
        dummy_mod, fb, is_dcp_decode=False
    )


def test_explicit_flashmla_nope_capability_attr(monkeypatch):
    """supports_flashmla_kimi_mega_nope trusts explicit module flag without probing."""
    fake_mod = types.SimpleNamespace(supports_kimi_h96_nope_decode=True)
    monkeypatch.setattr(km, "is_sail", lambda: True)
    monkeypatch.setattr(ppu_flash_mla, "_kimi_mega_nope_supported", None)
    monkeypatch.setattr(
        ppu_flash_mla,
        "_flashmla",
        types.SimpleNamespace(fused_norm_rope_attn_rope_cast=fake_mod),
    )
    assert km.supports_flashmla_kimi_mega_nope() is True
    monkeypatch.setattr(ppu_flash_mla, "_kimi_mega_nope_supported", None)
    fake_mod.supports_kimi_h96_nope_decode = False
    assert km.supports_flashmla_kimi_mega_nope() is False


def test_has_kimi_mega_fp8_einsum_honors_jit_deepgemm_switch(monkeypatch):
    """has_kimi_mega_fp8_einsum returns False when ENABLE_JIT_DEEPGEMM is disabled."""
    from sglang.srt.layers import deep_gemm_wrapper

    monkeypatch.setattr(km, "is_sail", lambda: True)
    monkeypatch.setattr(
        km, "_deep_gemm", SimpleNamespace(fp8_einsum=lambda *a, **k: None)
    )
    monkeypatch.setattr(deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", False)
    assert km.has_kimi_mega_fp8_einsum() is False
    monkeypatch.setattr(deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True)
    assert km.has_kimi_mega_fp8_einsum() is True


def test_q8_decode_allows_2176_cols_for_eligible_mega_only(monkeypatch):
    """Eligible Mega requests up to 2176 columns dispatch; ineligible >2048 raises."""
    from sglang.srt.hardware_backend.sail.attention import flash_mla as sail_fm

    calls = []

    def _fake_mega(**kwargs):
        calls.append(kwargs["indices_2d"].shape)
        rows = kwargs["q_fp8"].shape[0]
        return (
            torch.zeros((rows, 96, 512), dtype=torch.bfloat16),
            None,
            torch.zeros((rows, 96), dtype=torch.float32),
        )

    monkeypatch.setattr(sail_fm, "forward_kimi_mega_dsa_decode", _fake_mega)
    monkeypatch.setattr(
        sail_fm, "should_use_kimi_mega_fp8_epilogue", lambda *a, **k: False
    )

    q = torch.zeros((4, 96, 576), dtype=torch.bfloat16)
    kv = torch.zeros((64, 1, 576), dtype=torch.float8_e4m3fn)
    idx_2176 = torch.zeros((4, 2176), dtype=torch.int32)

    monkeypatch.setattr(sail_fm, "is_kimi_mega_dsa_eligible", lambda *a, **k: True)
    out = sail_fm.forward_sail_flashmla_sparse_q8_decode(
        q_all=q,
        kv_cache=kv,
        page_table_1=idx_2176,
        kv_dim=576,
        sm_scale=0.1,
        v_head_dim=512,
    )
    assert out.shape == (4, 96, 512)
    assert calls == [(4, 2176)]

    monkeypatch.setattr(sail_fm, "is_kimi_mega_dsa_eligible", lambda *a, **k: False)
    with pytest.raises(ValueError, match="width in \\(0, 2048\\]"):
        sail_fm.forward_sail_flashmla_sparse_q8_decode(
            q_all=q,
            kv_cache=kv,
            page_table_1=idx_2176,
            kv_dim=576,
            sm_scale=0.1,
            v_head_dim=512,
        )


def test_ppu_native_q8_routes_to_mega_and_hands_off_sf(monkeypatch):
    """_forward_ppu_native_q8 dispatches decode/verify to Mega and hands off out_sf."""
    from sglang.srt.layers.attention import dsa_backend

    b = dsa_backend.DeepseekSparseAttnBackend.__new__(
        dsa_backend.DeepseekSparseAttnBackend
    )
    b._ppu_q8_topk_capacity = 2176
    b.dsa_index_kpool = 1
    b.flashmla_padding = 64
    b.kimi_k31 = True
    b._kimi_mega_sf_out = []
    b._kimi_mega_allow_fp8_override = True

    def _fake_acquire(key, shape, dtype, device, reuse, fill=None):
        t = torch.empty(shape, dtype=dtype, device=device)
        if fill is not None:
            t.fill_(fill)
        return t

    b._acquire_ppu_q8_buffer = _fake_acquire
    monkeypatch.setattr(
        dsa_backend,
        "concat_and_cast_q_fp8_pad",
        lambda dst, q_n, q_r, h: dst[:, :h, :512].copy_(q_n.to(torch.float8_e4m3fn)),
    )

    sentinel_sf = torch.ones((4, 96, 1), dtype=torch.float32)
    calls = []

    def _fake_mega(**kwargs):
        calls.append(kwargs)
        return (
            torch.zeros((4, 96, 512), dtype=torch.float8_e4m3fn),
            sentinel_sf,
            torch.zeros((4, 96), dtype=torch.float32),
        )

    monkeypatch.setattr(km, "is_kimi_mega_dsa_eligible", lambda *a, **k: True)
    monkeypatch.setattr(km, "should_use_kimi_mega_fp8_epilogue", lambda *a, **k: True)
    monkeypatch.setattr(km, "forward_kimi_mega_dsa_decode", _fake_mega)

    q_nope = torch.zeros((4, 96, 512), dtype=torch.bfloat16)
    q_rope = torch.zeros((4, 96, 64), dtype=torch.bfloat16)
    kv = torch.zeros((64, 1, 576), dtype=torch.float8_e4m3fn)
    idx = torch.zeros((4, 2048), dtype=torch.int32)

    out = b._forward_ppu_native_q8(
        q_nope=q_nope,
        q_rope=q_rope,
        kv_cache=kv,
        page_table_1=idx,
        sm_scale=0.1,
        v_head_dim=512,
        topk_length=None,
        reuse_buffers=True,
    )
    assert out.dtype == torch.float8_e4m3fn
    assert len(calls) == 1
    assert calls[0]["emit_fp8"] is True
    assert calls[0]["convert_lse_base2"] is False
    assert b.pop_kimi_mega_out_sf() is sentinel_sf


def test_new_stub_without_mega_attrs_does_not_raise(monkeypatch):
    """DeepseekSparseAttnBackend.__new__ stubs without Mega attrs run Q8 decode safely."""
    from sglang.srt.hardware_backend.sail.attention import flash_mla as sail_fm
    from sglang.srt.layers.attention import dsa_backend

    b = dsa_backend.DeepseekSparseAttnBackend.__new__(
        dsa_backend.DeepseekSparseAttnBackend
    )
    b.kv_cache_dim = 576
    b._sail_q8_q_graph_buf = None

    captured = {}

    def _fake_decode(**kwargs):
        captured.update(kwargs)
        return torch.zeros((2, 12, 512), dtype=torch.bfloat16)

    monkeypatch.setattr(sail_fm, "forward_sail_flashmla_sparse_q8_decode", _fake_decode)
    q = torch.zeros((2, 12, 576), dtype=torch.bfloat16)
    kv = torch.zeros((64, 1, 576), dtype=torch.float8_e4m3fn)
    idx = torch.zeros((2, 256), dtype=torch.int32)
    meta = SimpleNamespace(dsa_cache_seqlens_int32=None)

    out = b._forward_sail_flashmla_sparse_q8_decode(
        q_all=q,
        kv_cache=kv,
        page_table_1=idx,
        sm_scale=0.1,
        v_head_dim=512,
        metadata=meta,
        dcp_partial=False,
    )
    assert out.shape == (2, 12, 512)
    assert captured["kimi_mega_sf_out"] is None
    assert captured["allow_kimi_mega_fp8_epilogue"] is False
