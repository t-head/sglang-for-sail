# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Sail native small-head FlashMLA sparse attention dispatch."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import sglang.srt.layers.attention.dsa_backend as dsa_backend_mod
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa_backend import (
    DeepseekSparseAttnBackend,
    _adjacent_absorbed_q,
    _can_use_sail_native_small_head_sparse_mla,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestSailSmallHeadSparseMlaDispatch(CustomTestCase):
    """CPU-safe contract and dispatch tests for native small-head sparse MLA."""

    def test_eligibility_head_counts_and_dims(self):
        with (
            patch.object(dsa_backend_mod, "_is_sail", True),
            envs.SGLANG_OPT_SAIL_FLASHMLA_SMALL_HEADS.override(True),
        ):
            for num_heads in (1, 2, 4, 8, 12, 16):
                for head_dim in (512, 576):
                    q = torch.empty((4, num_heads, head_dim), dtype=torch.bfloat16)
                    self.assertTrue(
                        _can_use_sail_native_small_head_sparse_mla(
                            q,
                            kv_dtype=torch.bfloat16,
                            v_head_dim=512,
                            device_capability=(8, 9),
                        ),
                        f"Expected eligible for H={num_heads}, head_dim={head_dim}",
                    )

            # H >= 17 switches Sail FlashMLA sparse out of its fast small-head
            # tile and must retain 64-head padding.
            for num_heads in (17, 20, 24, 32, 64):
                q = torch.empty((4, num_heads, 576), dtype=torch.bfloat16)
                self.assertFalse(
                    _can_use_sail_native_small_head_sparse_mla(
                        q,
                        kv_dtype=torch.bfloat16,
                        v_head_dim=512,
                        device_capability=(8, 9),
                    ),
                    f"Expected ineligible for H={num_heads}",
                )

            # Unsupported dims, dtypes, layouts, and empty batches must fall back.
            q_ok = torch.empty((4, 8, 576), dtype=torch.bfloat16)
            self.assertFalse(
                _can_use_sail_native_small_head_sparse_mla(
                    torch.empty((0, 8, 576), dtype=torch.bfloat16),
                    kv_dtype=torch.bfloat16,
                    v_head_dim=512,
                    device_capability=(8, 9),
                )
            )
            self.assertFalse(
                _can_use_sail_native_small_head_sparse_mla(
                    torch.empty((4, 8, 256), dtype=torch.bfloat16),
                    kv_dtype=torch.bfloat16,
                    v_head_dim=512,
                    device_capability=(8, 9),
                )
            )
            self.assertFalse(
                _can_use_sail_native_small_head_sparse_mla(
                    q_ok,
                    kv_dtype=torch.bfloat16,
                    v_head_dim=256,
                    device_capability=(8, 9),
                )
            )
            self.assertFalse(
                _can_use_sail_native_small_head_sparse_mla(
                    torch.empty((4, 8, 576), dtype=torch.float16),
                    kv_dtype=torch.bfloat16,
                    v_head_dim=512,
                    device_capability=(8, 9),
                )
            )
            self.assertFalse(
                _can_use_sail_native_small_head_sparse_mla(
                    q_ok,
                    kv_dtype=torch.float8_e4m3fn,
                    v_head_dim=512,
                    device_capability=(8, 9),
                )
            )
            self.assertFalse(
                _can_use_sail_native_small_head_sparse_mla(
                    q_ok.transpose(0, 1),
                    kv_dtype=torch.bfloat16,
                    v_head_dim=512,
                    device_capability=(8, 9),
                )
            )
            self.assertFalse(
                _can_use_sail_native_small_head_sparse_mla(
                    q_ok,
                    kv_dtype=torch.bfloat16,
                    v_head_dim=512,
                    device_capability=(8, 9),
                    kv_last_stride=2,
                )
            )

    def test_eligibility_platform_capability_and_env_gate(self):
        q = torch.empty((4, 8, 576), dtype=torch.bfloat16)

        with (
            patch.object(dsa_backend_mod, "_is_sail", False),
            envs.SGLANG_OPT_SAIL_FLASHMLA_SMALL_HEADS.override(True),
        ):
            self.assertFalse(
                _can_use_sail_native_small_head_sparse_mla(
                    q,
                    kv_dtype=torch.bfloat16,
                    v_head_dim=512,
                    device_capability=(8, 9),
                )
            )

        with (
            patch.object(dsa_backend_mod, "_is_sail", True),
            envs.SGLANG_OPT_SAIL_FLASHMLA_SMALL_HEADS.override(True),
        ):
            for cap in (None, (8, 0), (9, 0), (10, 0)):
                self.assertFalse(
                    _can_use_sail_native_small_head_sparse_mla(
                        q,
                        kv_dtype=torch.bfloat16,
                        v_head_dim=512,
                        device_capability=cap,
                    )
                )

        with (
            patch.object(dsa_backend_mod, "_is_sail", True),
            envs.SGLANG_OPT_SAIL_FLASHMLA_SMALL_HEADS.override(False),
        ):
            self.assertFalse(
                _can_use_sail_native_small_head_sparse_mla(
                    q,
                    kv_dtype=torch.bfloat16,
                    v_head_dim=512,
                    device_capability=(8, 9),
                )
            )

    def test_adjacent_absorbed_q_zero_copy_and_fallback(self):
        for num_tokens in (1, 4):
            for num_heads in (1, 8):
                base = torch.randn((num_tokens, num_heads, 576), dtype=torch.bfloat16)
                # Mirror forward_extend / forward_decode .view(...) reshaping,
                # which canonicalizes size-1 strides when num_heads == 1.
                q_nope = base[:, :, :512].view(-1, num_heads, 512)
                q_rope = base[:, :, 512:].view(num_tokens, num_heads, 64)
                view = _adjacent_absorbed_q(q_nope, q_rope)
                self.assertIsNotNone(view)
                self.assertEqual(view.data_ptr(), base.data_ptr())
                self.assertEqual(tuple(view.shape), (num_tokens, num_heads, 576))
                self.assertTrue(view.is_contiguous())
                torch.testing.assert_close(view, base, rtol=0, atol=0)

        # Non-zero storage_offset sub-slice must preserve zero-copy view.
        outer = torch.randn((6, 4, 576), dtype=torch.bfloat16)
        sub = outer[2:5]
        sub_view = _adjacent_absorbed_q(
            sub[:, :, :512].view(-1, 4, 512),
            sub[:, :, 512:].view(3, 4, 64),
        )
        self.assertIsNotNone(sub_view)
        self.assertEqual(sub_view.data_ptr(), sub.data_ptr())
        torch.testing.assert_close(sub_view, sub, rtol=0, atol=0)

        # Empty-token batch returns an empty contiguous tensor of target shape.
        empty_base = torch.empty((0, 8, 576), dtype=torch.bfloat16)
        empty_view = _adjacent_absorbed_q(
            empty_base[:, :, :512], empty_base[:, :, 512:]
        )
        self.assertIsNotNone(empty_view)
        self.assertEqual(tuple(empty_view.shape), (0, 8, 576))

        # Disjoint storages (including B=1, H=1) must return None.
        for shape_nope, shape_rope in (
            ((4, 8, 512), (4, 8, 64)),
            ((1, 1, 512), (1, 1, 64)),
        ):
            self.assertIsNone(
                _adjacent_absorbed_q(
                    torch.randn(shape_nope, dtype=torch.bfloat16),
                    torch.randn(shape_rope, dtype=torch.bfloat16),
                )
            )

        # Same storage without enough trailing room for full (T, H, D) must return None.
        short_storage = torch.randn(576, dtype=torch.bfloat16)
        bad_nope = short_storage[:512].as_strided((2, 1, 512), (0, 512, 1))
        bad_rope = short_storage[512:].as_strided((2, 1, 64), (0, 64, 1))
        self.assertIsNone(_adjacent_absorbed_q(bad_nope, bad_rope))

    def test_forward_flashmla_sparse_dispatch_skips_padding_and_falls_back(self):
        captured = {}

        def _fake_call_sparse_fwd(
            *, q, kv, indices, sm_scale, d_v, attn_sink, topk_length
        ):
            captured["q"] = q
            captured["attn_sink"] = attn_sink
            out = torch.zeros((q.shape[0], q.shape[1], d_v), dtype=q.dtype)
            return out, None, None

        def _make_backend(device_capability, *, include_capability=True):
            attrs = dict(
                sparse_prefill_small_heads=False,
                device_sm_major=device_capability[0],
                kimi_k31=False,
                _sink_pad_cache={},
                _call_flash_mla_sparse_fwd=_fake_call_sparse_fwd,
            )
            if include_capability:
                attrs["device_capability"] = device_capability
            return SimpleNamespace(**attrs)

        kv = torch.zeros((256, 1, 576), dtype=torch.bfloat16)
        page_table = torch.zeros((4, 128), dtype=torch.int32)

        # Native small-head path (H=8, cc 8.9, flag ON): zero copy, unpadded sink.
        q_h8 = torch.zeros((4, 8, 576), dtype=torch.bfloat16)
        sink_h8 = torch.arange(8, dtype=torch.float32)
        with (
            patch.object(dsa_backend_mod, "_is_sail", True),
            envs.SGLANG_OPT_SAIL_FLASHMLA_SMALL_HEADS.override(True),
        ):
            out = DeepseekSparseAttnBackend._forward_flashmla_sparse(
                _make_backend((8, 9)),
                q_all=q_h8,
                kv_cache=kv,
                v_head_dim=512,
                page_table_1=page_table,
                sm_scale=576**-0.5,
                attn_sink=sink_h8,
            )
        self.assertIs(captured["q"], q_h8)
        self.assertIs(captured["attn_sink"], sink_h8)
        self.assertEqual(tuple(out.shape), (4, 8, 512))

        # Non-power-of-two H=12 on cc 8.9 runs natively without padding.
        q_h12 = torch.zeros((4, 12, 512), dtype=torch.bfloat16)
        kv_512 = torch.zeros((256, 1, 512), dtype=torch.bfloat16)
        with (
            patch.object(dsa_backend_mod, "_is_sail", True),
            envs.SGLANG_OPT_SAIL_FLASHMLA_SMALL_HEADS.override(True),
        ):
            out_h12 = DeepseekSparseAttnBackend._forward_flashmla_sparse(
                _make_backend((8, 9)),
                q_all=q_h12,
                kv_cache=kv_512,
                v_head_dim=512,
                page_table_1=page_table,
                sm_scale=512**-0.5,
            )
        self.assertIs(captured["q"], q_h12)
        self.assertEqual(tuple(out_h12.shape), (4, 12, 512))

        # Non-divisor H=12 with flag OFF or non-unit-stride KV falls back to pad-64
        # without raising a divisibility assertion.
        with (
            patch.object(dsa_backend_mod, "_is_sail", True),
            envs.SGLANG_OPT_SAIL_FLASHMLA_SMALL_HEADS.override(False),
        ):
            out_h12_off = DeepseekSparseAttnBackend._forward_flashmla_sparse(
                _make_backend((8, 9)),
                q_all=q_h12,
                kv_cache=kv_512,
                v_head_dim=512,
                page_table_1=page_table,
                sm_scale=512**-0.5,
            )
        self.assertEqual(tuple(captured["q"].shape), (4, 64, 512))
        self.assertEqual(tuple(out_h12_off.shape), (4, 12, 512))

        kv_512_strided = torch.zeros((256, 1, 1024), dtype=torch.bfloat16)[:, :, ::2]
        with (
            patch.object(dsa_backend_mod, "_is_sail", True),
            envs.SGLANG_OPT_SAIL_FLASHMLA_SMALL_HEADS.override(True),
        ):
            out_h12_strided = DeepseekSparseAttnBackend._forward_flashmla_sparse(
                _make_backend((8, 9)),
                q_all=q_h12,
                kv_cache=kv_512_strided,
                v_head_dim=512,
                page_table_1=page_table,
                sm_scale=512**-0.5,
            )
        self.assertEqual(tuple(captured["q"].shape), (4, 64, 512))
        self.assertEqual(tuple(out_h12_strided.shape), (4, 12, 512))

        # Stub fixtures omitting device_capability (non-Sail or Sail) must not raise.
        for sail_flag in (False, True):
            with (
                patch.object(dsa_backend_mod, "_is_sail", sail_flag),
                envs.SGLANG_OPT_SAIL_FLASHMLA_SMALL_HEADS.override(True),
            ):
                out_no_cap = DeepseekSparseAttnBackend._forward_flashmla_sparse(
                    _make_backend((8, 9), include_capability=False),
                    q_all=q_h8,
                    kv_cache=kv,
                    v_head_dim=512,
                    page_table_1=page_table,
                    sm_scale=576**-0.5,
                    attn_sink=sink_h8,
                )
            self.assertEqual(tuple(captured["q"].shape), (4, 64, 576))
            self.assertEqual(tuple(captured["attn_sink"].shape), (64,))
            self.assertEqual(tuple(out_no_cap.shape), (4, 8, 512))

        # Flag OFF -> pads Q and attn_sink to 64 and trims output back to 8.
        with (
            patch.object(dsa_backend_mod, "_is_sail", True),
            envs.SGLANG_OPT_SAIL_FLASHMLA_SMALL_HEADS.override(False),
        ):
            out_off = DeepseekSparseAttnBackend._forward_flashmla_sparse(
                _make_backend((8, 9)),
                q_all=q_h8,
                kv_cache=kv,
                v_head_dim=512,
                page_table_1=page_table,
                sm_scale=576**-0.5,
                attn_sink=sink_h8,
            )
        self.assertEqual(tuple(captured["q"].shape), (4, 64, 576))
        self.assertEqual(tuple(captured["attn_sink"].shape), (64,))
        self.assertEqual(tuple(out_off.shape), (4, 8, 512))

        # H=32 (above 16-head threshold) -> retains 64-head padding.
        q_h32 = torch.zeros((4, 32, 576), dtype=torch.bfloat16)
        sink_h32 = torch.arange(32, dtype=torch.float32)
        with (
            patch.object(dsa_backend_mod, "_is_sail", True),
            envs.SGLANG_OPT_SAIL_FLASHMLA_SMALL_HEADS.override(True),
        ):
            out_h32 = DeepseekSparseAttnBackend._forward_flashmla_sparse(
                _make_backend((8, 9)),
                q_all=q_h32,
                kv_cache=kv,
                v_head_dim=512,
                page_table_1=page_table,
                sm_scale=576**-0.5,
                attn_sink=sink_h32,
            )
        self.assertEqual(tuple(captured["q"].shape), (4, 64, 576))
        self.assertEqual(tuple(captured["attn_sink"].shape), (64,))
        self.assertEqual(tuple(out_h32.shape), (4, 32, 512))

    def test_sink_pad_cache_isolates_head_counts_and_validates_shape(self):
        captured_sinks = []

        def _fake_call_sparse_fwd(
            *, q, kv, indices, sm_scale, d_v, attn_sink, topk_length
        ):
            captured_sinks.append(
                None if attn_sink is None else attn_sink.detach().clone()
            )
            return torch.zeros((q.shape[0], q.shape[1], d_v), dtype=q.dtype), None, None

        backend = SimpleNamespace(
            sparse_prefill_small_heads=False,
            device_capability=(8, 0),
            device_sm_major=8,
            kimi_k31=False,
            _sink_pad_cache={},
            _call_flash_mla_sparse_fwd=_fake_call_sparse_fwd,
        )
        kv = torch.zeros((256, 1, 576), dtype=torch.bfloat16)
        page_table = torch.zeros((2, 128), dtype=torch.int32)
        shared_sink_storage = torch.arange(1, 17, dtype=torch.float32)

        with patch.object(dsa_backend_mod, "_is_sail", True):
            DeepseekSparseAttnBackend._forward_flashmla_sparse(
                backend,
                q_all=torch.zeros((2, 16, 576), dtype=torch.bfloat16),
                kv_cache=kv,
                v_head_dim=512,
                page_table_1=page_table,
                sm_scale=576**-0.5,
                attn_sink=shared_sink_storage,
            )
            # Smaller head slice sharing the exact same base data_ptr() must not
            # leak stale tail values [4:16] from the 16-head call.
            DeepseekSparseAttnBackend._forward_flashmla_sparse(
                backend,
                q_all=torch.zeros((2, 4, 576), dtype=torch.bfloat16),
                kv_cache=kv,
                v_head_dim=512,
                page_table_1=page_table,
                sm_scale=576**-0.5,
                attn_sink=shared_sink_storage[:4],
            )
            with self.assertRaises(AssertionError):
                DeepseekSparseAttnBackend._forward_flashmla_sparse(
                    backend,
                    q_all=torch.zeros((2, 8, 576), dtype=torch.bfloat16),
                    kv_cache=kv,
                    v_head_dim=512,
                    page_table_1=page_table,
                    sm_scale=576**-0.5,
                    attn_sink=shared_sink_storage[:4],
                )

        torch.testing.assert_close(captured_sinks[0][:16], shared_sink_storage)
        self.assertEqual(torch.count_nonzero(captured_sinks[0][16:]).item(), 0)
        torch.testing.assert_close(captured_sinks[1][:4], shared_sink_storage[:4])
        self.assertEqual(torch.count_nonzero(captured_sinks[1][4:]).item(), 0)

    def test_forward_extend_and_decode_dispatch_and_sink_fallback(self):
        from sglang.srt.model_executor.forward_mode import ForwardMode

        captured = {}

        def _fake_call_sparse_fwd(
            *, q, kv, indices, sm_scale, d_v, attn_sink, topk_length
        ):
            captured["q"] = q
            captured["attn_sink"] = (
                None if attn_sink is None else attn_sink.detach().clone()
            )
            return torch.ones((q.shape[0], q.shape[1], d_v), dtype=q.dtype), None, None

        def _make_full_backend(device_capability):
            backend = DeepseekSparseAttnBackend.__new__(DeepseekSparseAttnBackend)
            backend.dsa_prefill_impl = "flashmla_sparse"
            backend.dsa_decode_impl = "flashmla_sparse"
            backend.dsa_kv_cache_store_fp8 = False
            backend.kv_cache_dim = 576
            backend.physical_page_size = 1
            backend.attn_dcp_size = 1
            backend.dsa_shards_index_k = False
            backend.dsa_index_kpool = 1
            backend.flashmla_padding = 64
            backend.kimi_k31 = False
            backend.sparse_prefill_small_heads = False
            backend.device_capability = device_capability
            backend.device_sm_major = device_capability[0]
            backend.use_mha = False
            backend.use_fused_topk = True
            backend.hisparse_coordinator = None
            backend._sink_pad_cache = {}
            backend._call_flash_mla_sparse_fwd = _fake_call_sparse_fwd
            backend._get_fused_topk_page_table = lambda topk_idx: topk_idx
            kv_pool = torch.zeros((256, 1, 576), dtype=torch.bfloat16)
            backend.token_to_kv_pool = SimpleNamespace(
                layer_router=SimpleNamespace(
                    read=lambda _layer_id: SimpleNamespace(key=lambda: kv_pool)
                )
            )
            backend.forward_metadata = SimpleNamespace(
                page_table_1=torch.zeros((4, 128), dtype=torch.int32),
                page_table_1_flattened=None,
                topk_indices_offset=torch.zeros(2, dtype=torch.int32),
                dsa_cache_seqlens_int32=torch.full((2,), 128, dtype=torch.int32),
            )
            return backend

        topk_indices = torch.zeros((2, 128), dtype=torch.int32)
        k_tok = torch.zeros((2, 1, 512), dtype=torch.bfloat16)
        k_rope = torch.zeros((2, 1, 64), dtype=torch.bfloat16)
        extend_batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            batch_size=1,
            seq_lens_cpu=torch.tensor([2]),
            extend_prefix_lens_cpu=[0],
        )
        decode_batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            batch_size=2,
            req_pool_indices=torch.tensor([0, 1], dtype=torch.int32),
            seq_lens=torch.tensor([128, 128], dtype=torch.int32),
        )

        # 1. Native SM89 small-head forward_extend & forward_decode (including H=1)
        #    use zero-copy _adjacent_absorbed_q without calling concat_mla_absorb_q_general.
        for num_heads in (1, 12):
            layer = SimpleNamespace(
                layer_id=0,
                is_cross_attention=False,
                tp_q_head_num=num_heads,
                head_dim=576,
                v_head_dim=512,
                scaling=576**-0.5,
            )
            q_buf = torch.randn((2, num_heads, 576), dtype=torch.bfloat16)
            sink = torch.arange(1, num_heads + 1, dtype=torch.float32)
            backend = _make_full_backend((8, 9))
            with (
                patch.object(dsa_backend_mod, "_is_sail", True),
                envs.SGLANG_OPT_SAIL_FLASHMLA_SMALL_HEADS.override(True),
                patch.object(
                    dsa_backend_mod,
                    "concat_mla_absorb_q_general",
                    side_effect=AssertionError(
                        "Expected zero-copy _adjacent_absorbed_q"
                    ),
                ),
            ):
                out_ext = backend.forward_extend(
                    q_buf[:, :, :512],
                    k_tok,
                    k_tok,
                    layer,
                    extend_batch,
                    save_kv_cache=False,
                    q_rope=q_buf[:, :, 512:],
                    k_rope=k_rope,
                    topk_indices=topk_indices,
                    attn_sink=sink,
                )
                self.assertEqual(captured["q"].data_ptr(), q_buf.data_ptr())
                self.assertEqual(tuple(captured["q"].shape), (2, num_heads, 576))
                torch.testing.assert_close(captured["attn_sink"], sink)
                self.assertEqual(tuple(out_ext.shape), (2, num_heads, 512))

                out_dec = backend.forward_decode(
                    q_buf[:, :, :512],
                    k_tok,
                    k_tok,
                    layer,
                    decode_batch,
                    save_kv_cache=False,
                    q_rope=q_buf[:, :, 512:],
                    k_rope=k_rope,
                    topk_indices=topk_indices,
                    attn_sink=sink,
                )
                self.assertEqual(captured["q"].data_ptr(), q_buf.data_ptr())
                self.assertEqual(tuple(captured["q"].shape), (2, num_heads, 576))
                torch.testing.assert_close(captured["attn_sink"], sink)
                self.assertEqual(tuple(out_dec.shape), (2, num_heads, 512))

        # 2. Fallback forward_extend with attn_sink (SM80, flag=False, and H=32)
        #    must zero-pad both Q and attn_sink to 64 and slice output back to H.
        for cap, flag, num_heads in (
            ((8, 0), True, 12),
            ((8, 9), False, 12),
            ((8, 9), True, 32),
        ):
            layer = SimpleNamespace(
                layer_id=0,
                is_cross_attention=False,
                tp_q_head_num=num_heads,
                head_dim=576,
                v_head_dim=512,
                scaling=576**-0.5,
            )
            q_buf = torch.ones((2, num_heads, 576), dtype=torch.bfloat16)
            sink = torch.arange(1, num_heads + 1, dtype=torch.float32)
            backend = _make_full_backend(cap)
            with (
                patch.object(dsa_backend_mod, "_is_sail", True),
                envs.SGLANG_OPT_SAIL_FLASHMLA_SMALL_HEADS.override(flag),
            ):
                out_fb = backend.forward_extend(
                    q_buf[:, :, :512],
                    k_tok,
                    k_tok,
                    layer,
                    extend_batch,
                    save_kv_cache=False,
                    q_rope=q_buf[:, :, 512:],
                    k_rope=k_rope,
                    topk_indices=topk_indices,
                    attn_sink=sink,
                )
            self.assertEqual(tuple(captured["q"].shape), (2, 64, 576))
            self.assertEqual(
                torch.count_nonzero(captured["q"][:, num_heads:, :]).item(), 0
            )
            self.assertEqual(tuple(captured["attn_sink"].shape), (64,))
            torch.testing.assert_close(captured["attn_sink"][:num_heads], sink)
            self.assertEqual(
                torch.count_nonzero(captured["attn_sink"][num_heads:]).item(), 0
            )
            self.assertEqual(tuple(out_fb.shape), (2, num_heads, 512))


if __name__ == "__main__":
    unittest.main()
