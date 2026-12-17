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
        base = torch.randn((4, 8, 576), dtype=torch.bfloat16)
        q_nope = base[:, :, :512]
        q_rope = base[:, :, 512:]
        view = _adjacent_absorbed_q(q_nope, q_rope)
        self.assertIsNotNone(view)
        self.assertEqual(view.data_ptr(), base.data_ptr())
        self.assertEqual(tuple(view.shape), (4, 8, 576))
        self.assertTrue(view.is_contiguous())

        # Disjoint buffers must return None so callers fall back to concat.
        self.assertIsNone(
            _adjacent_absorbed_q(q_nope.contiguous(), q_rope.contiguous())
        )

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


if __name__ == "__main__":
    unittest.main()
