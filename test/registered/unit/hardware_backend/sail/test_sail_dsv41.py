# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for SAIL / PPU DeepSeek-V4.1 isolated helpers and hooks."""

from __future__ import annotations

import unittest
from contextlib import ExitStack
from types import ModuleType, SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail.attention import flash_mla as sail_flash_mla
from sglang.srt.hardware_backend.sail.dsv4 import config as sail_dsv4_config
from sglang.srt.hardware_backend.sail.dsv4 import deep_select as sail_deep_select
from sglang.srt.hardware_backend.sail.dsv4 import indexer as sail_dsv4_indexer
from sglang.srt.hardware_backend.sail.dsv4 import kv_layout as sail_kv_layout
from sglang.srt.hardware_backend.sail.dsv4 import mhc as sail_dsv4_mhc
from sglang.srt.hardware_backend.sail.dsv4 import model_ops as sail_model_ops
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestSailDsv4Config(CustomTestCase):
    def setUp(self):
        super().setUp()
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(envs.SGLANG_SAIL_DSV4_USE_INT8.override(False))

    def test_int8_indexer_selection_by_sm(self):
        with (
            mock.patch.object(sail_dsv4_config, "is_sail", return_value=True),
            mock.patch.object(sail_dsv4_config, "get_device_sm", return_value=80),
        ):
            self.assertTrue(sail_dsv4_config.dsv41_requires_int8_indexer())
            self.assertTrue(sail_dsv4_config.use_dsv41_int8_indexer())

        with (
            mock.patch.object(sail_dsv4_config, "is_sail", return_value=True),
            mock.patch.object(sail_dsv4_config, "get_device_sm", return_value=89),
        ):
            self.assertFalse(sail_dsv4_config.dsv41_requires_int8_indexer())
            self.assertFalse(sail_dsv4_config.use_dsv41_int8_indexer())
            with (
                envs.SGLANG_SAIL_DSV4_USE_INT8.override(True),
                self.assertRaises(ValueError),
            ):
                sail_dsv4_config.use_dsv41_int8_indexer()

    def test_validate_sail_deepseek_v41_features_rejects_fp4_on_sm80(self):
        cfg = SimpleNamespace(enable_deepseek_v4_fp4_indexer=True)
        with (
            mock.patch.object(sail_dsv4_config, "is_sail", return_value=True),
            mock.patch.object(sail_dsv4_config, "get_device_sm", return_value=80),
            self.assertRaises(ValueError),
        ):
            sail_dsv4_config.validate_sail_deepseek_v41_features(cfg)

        cfg_ok = SimpleNamespace(enable_deepseek_v4_fp4_indexer=False)
        with (
            mock.patch.object(sail_dsv4_config, "is_sail", return_value=True),
            mock.patch.object(sail_dsv4_config, "get_device_sm", return_value=80),
        ):
            sail_dsv4_config.validate_sail_deepseek_v41_features(cfg_ok)

    def test_mega_attention_supported_only_on_sail_sm89(self):
        with (
            mock.patch.object(sail_dsv4_config, "is_sail", return_value=True),
            override_platform(is_sail=True, device_sm=89),
        ):
            self.assertTrue(sail_dsv4_config.is_sail_flashmla_mega_supported())
        with (
            mock.patch.object(sail_dsv4_config, "is_sail", return_value=True),
            override_platform(is_sail=True, device_sm=80),
        ):
            self.assertFalse(sail_dsv4_config.is_sail_flashmla_mega_supported())

    def test_sparse_prefill_cp_supported(self):
        cfg = SimpleNamespace(
            enable_prefill_cp=True,
            cp_strategy="interleave",
            dp_size=1,
            tp_size=8,
            moe_a2a_backend="deepep",
            dsv4_prefill_backend="auto",
        )
        with (
            mock.patch.object(sail_dsv4_config, "is_sail", return_value=True),
            envs.SGLANG_DSV4_Q8KV8_PREFILL.override(False),
        ):
            self.assertTrue(sail_dsv4_config.is_sail_sparse_prefill_cp_supported(cfg))
        with (
            mock.patch.object(sail_dsv4_config, "is_sail", return_value=True),
            envs.SGLANG_DSV4_Q8KV8_PREFILL.override(True),
        ):
            self.assertFalse(sail_dsv4_config.is_sail_sparse_prefill_cp_supported(cfg))

    def test_configure_sail_dsv4_defaults_preserves_topk_v2_for_non_dsv4(self):
        orig_default = envs.SGLANG_OPT_USE_TOPK_V2.default
        self.addCleanup(envs.SGLANG_OPT_USE_TOPK_V2.set_default, orig_default)
        envs.SGLANG_OPT_USE_TOPK_V2.set_default(True)
        with mock.patch.dict("os.environ", {}, clear=False) as env:
            env.pop("SGLANG_OPT_USE_TOPK_V2", None)
            sail_dsv4_config.configure_sail_dsv4_defaults()
            self.assertTrue(envs.SGLANG_OPT_USE_TOPK_V2.get())
            self.assertFalse(envs.SGLANG_OPT_USE_TOPK_V2.is_set())

            sail_dsv4_config.configure_sail_dsv4_model_defaults()
            self.assertFalse(envs.SGLANG_OPT_USE_TOPK_V2.get())
            self.assertFalse(envs.SGLANG_OPT_USE_TOPK_V2.is_set())


class TestSailDsv4KvLayoutAndFlashMla(CustomTestCase):
    def test_select_sail_kv_layout(self):
        with override_platform(is_sail=True, device_sm=80):
            self.assertEqual(
                sail_kv_layout.select_sail_dsv4_kv_layout("auto", None),
                (KVLayout.V4, None),
            )
            with self.assertRaises(AssertionError):
                sail_kv_layout.select_sail_dsv4_kv_layout("v41_new", "fp4")

        with (
            override_platform(is_sail=True, device_sm=89),
            mock.patch.object(
                sail_kv_layout, "flashmla_supports_v41_kv_layouts", return_value=True
            ),
        ):
            self.assertEqual(
                sail_kv_layout.select_sail_dsv4_kv_layout("auto", "fp4"),
                (KVLayout.V41_NEW, "fp4"),
            )
            with self.assertRaises(ValueError):
                sail_kv_layout.select_sail_dsv4_kv_layout("v41", None)

    def test_slice_attn_sink_tp(self):
        global_sink = torch.arange(128, dtype=torch.float32)
        with mock.patch.object(
            sail_kv_layout,
            "get_parallel",
            return_value=SimpleNamespace(attn_tp_size=2, attn_tp_rank=1),
        ):
            local = sail_kv_layout.sail_slice_attn_sink(global_sink, 64)
            self.assertTrue(torch.equal(local, global_sink[64:]))

    def test_flash_mla_sparse_fwd_delegates_directly(self):
        fake_mod = ModuleType("flash_mla")
        captured = {}

        def _fake_sparse_fwd(q, kv, indices, sm_scale, d_v=512, **kwargs):
            captured["indices"] = indices
            captured["sm_scale"] = sm_scale
            captured["d_v"] = d_v
            return torch.zeros(1), None, None

        fake_mod.flash_mla_sparse_fwd = _fake_sparse_fwd
        indices = torch.arange(128, dtype=torch.int32).view(1, 1, 128)
        with (
            mock.patch.object(sail_flash_mla, "_import_error", None),
            mock.patch.object(sail_flash_mla, "_flashmla", fake_mod),
        ):
            sail_flash_mla.flash_mla_sparse_fwd(
                q=torch.zeros(1, 4, 16),
                kv=torch.zeros(16, 1, 16),
                indices=indices,
                sm_scale=0.125,
                d_v=16,
            )
        self.assertIs(captured["indices"], indices)
        self.assertEqual(captured["d_v"], 16)


class TestSailDsv4DeepSelect(CustomTestCase):
    def test_deep_select_fp32_fallback_padding_and_gate(self):
        logits = torch.tensor([[1.0, 5.0, 3.0], [4.0, 0.5, 9.0]])
        padded = sail_deep_select._fallback_fp32_scores(logits)
        self.assertEqual(padded.shape, (2, 4))
        self.assertEqual(padded.dtype, torch.float32)
        self.assertTrue(torch.isneginf(padded[:, 3]).all())
        with (
            mock.patch.object(sail_deep_select, "get_device_sm", return_value=80),
            mock.patch.object(sail_deep_select, "wheel_available", return_value=True),
        ):
            self.assertFalse(sail_deep_select.is_sail_deep_select_supported())


class TestSailDsv4Indexer(CustomTestCase):
    def test_supports_sail_candidate_sparse_table_alignment(self):
        pool_ok = SimpleNamespace(
            index_pools={
                1: SimpleNamespace(page_size=128),
                2: SimpleNamespace(page_size=128),
            }
        )
        pool_bad = SimpleNamespace(index_pools={1: SimpleNamespace(page_size=64)})
        with (
            mock.patch.object(sail_dsv4_indexer, "get_device_sm", return_value=80),
            mock.patch.object(
                sail_dsv4_indexer, "use_dsv41_int8_indexer", return_value=True
            ),
        ):
            self.assertTrue(
                sail_dsv4_indexer.supports_sail_candidate_sparse_table(
                    pool_ok, index_n_heads=32, index_head_dim=128
                )
            )
            self.assertFalse(
                sail_dsv4_indexer.supports_sail_candidate_sparse_table(
                    pool_bad, index_n_heads=32, index_head_dim=128
                )
            )


class TestSailDsv4MegaCpDispatch(CustomTestCase):
    def test_sail_interleave_cp_uses_sparse_mega_prefill(self):
        from sglang.srt.hardware_backend.sail.attention import (
            dsv4_backend as sail_dsv4_backend,
        )
        from sglang.srt.layers.attention import deepseek_v4_backend as mod

        class _HarnessMegaBackend(sail_dsv4_backend.SailDeepseekV4MegaAttnBackend):
            def __init__(self, pool, core):
                self.mtp_enabled = False
                self.trtllm_attn = False
                self.is_dsv41 = True
                self.is_dspark_draft = False
                self.dsv4_prefill_backend = "auto"
                self.token_to_kv_pool = pool
                self.forward_metadata = SimpleNamespace(
                    core_attn_metadata=core, late_layer_tail=None
                )
                self._forward_prefill_sparse = mock.Mock(
                    return_value=("sparse", "scale")
                )
                self._forward_mega_decode = mock.Mock(return_value=("paged", "scale"))

        pool = mock.Mock(spec=mod.DeepSeekV4TokenToKVPool, request_window=None)
        pool.get_swa_key_buffer_radix.return_value = torch.zeros((1, 528))
        pool.get_swa_key_page_size.return_value = 1
        pool.get_swa_key_bytes_per_token.return_value = 528
        pool.get_extra_key_buffer.return_value = torch.zeros((1, 288))
        pool.get_extra_key_page_size.return_value = 1
        pool.get_extra_key_bytes_per_token.return_value = 288
        core = mock.Mock(spec=mod.DSV4AttnMetadata)
        core.swa_page_indices = torch.zeros((1, 128), dtype=torch.int32)
        core.swa_topk_lengths = torch.ones(1, dtype=torch.int32)
        core.sparse_page_indices.return_value = torch.zeros((1, 512), dtype=torch.int32)
        core.sparse_topk_lengths.return_value = torch.ones(1, dtype=torch.int32)
        core.positions = torch.tensor([17], dtype=torch.int32)
        attn = _HarnessMegaBackend(pool, core)

        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            seq_lens_cpu=torch.tensor([8192]),
            attn_cp_metadata=mod.InterleaveContextParallelMetadata(),
        )
        platform = SimpleNamespace(is_sm90=False, is_sm120=False, is_sail=True)

        from sglang.srt.runtime_context import get_parallel

        with (
            get_parallel().override(attn_tp_size=1, attn_tp_rank=0),
            mock.patch.multiple(
                mod,
                get_platform=mock.Mock(return_value=platform),
                get_parallel=mock.Mock(return_value=SimpleNamespace(attn_tp_size=1)),
                is_cp_active=lambda _: True,
            ),
            mock.patch.object(
                sail_dsv4_backend,
                "can_dsa_prefill_cp_interleave",
                return_value=True,
            ),
            envs.SGLANG_OPT_FLASHMLA_SPARSE_PREFILL.override(True),
            envs.SGLANG_DSV4_Q8KV8_PREFILL.override(False),
        ):
            q = torch.zeros((128, 64, 512), dtype=torch.bfloat16)
            res = attn.forward(
                q=q,
                k=None,
                v=None,
                layer=SimpleNamespace(layer_id=0),
                forward_batch=batch,
                compress_ratio=1,
                save_kv_cache=False,
                attn_sink=torch.zeros(64),
                cos_sin_cache=torch.zeros((1, 64)),
            )
            self.assertEqual(res, ("sparse", "scale"))

            # Short append against 32K context switches to paged MegaAttention decode.
            batch.seq_lens_cpu = torch.tensor([32768])
            res_paged = attn.forward(
                q=q,
                k=None,
                v=None,
                layer=SimpleNamespace(layer_id=0),
                forward_batch=batch,
                compress_ratio=1,
                save_kv_cache=False,
                attn_sink=torch.zeros(64),
                cos_sin_cache=torch.zeros((1, 64)),
            )
            self.assertEqual(res_paged, ("paged", "scale"))

    def test_sail_dsv4_backend_rejects_unsupported_cuda_backends(self):
        from sglang.srt.hardware_backend.sail.attention import (
            dsv4_backend as sail_dsv4_backend,
        )
        from sglang.srt.layers.attention import attention_registry

        fake_exec = SimpleNamespace(
            kernel=SimpleNamespace(
                dsv4_attn_backend="trtllm", dsv4_prefill_backend="cutedsl_h16"
            )
        )
        with (
            mock.patch.object(sail_dsv4_backend, "get_exec", return_value=fake_exec),
            self.assertRaises(ValueError),
        ):
            sail_dsv4_backend.create_sail_deepseek_v4_attn_backend(SimpleNamespace())

        with (
            mock.patch.object(attention_registry, "_is_sail", True),
            mock.patch.object(attention_registry, "_is_hip", False),
            mock.patch.object(attention_registry, "_is_npu", False),
            mock.patch.object(attention_registry, "get_exec", return_value=fake_exec),
            self.assertRaises(ValueError),
        ):
            attention_registry.create_dsv4_backend(SimpleNamespace())


class TestSailDsv4Quantization(CustomTestCase):
    def test_fp8_config_selects_mxfp4_moe_method_on_sail(self):
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.quantization import fp8 as fp8_mod
        from sglang.srt.layers.quantization import mxfp4 as mxfp4_mod

        cfg = fp8_mod.Fp8Config(is_checkpoint_fp8_serialized=True)
        cfg.is_fp4_experts = True

        class _FakeFusedMoE(FusedMoE):
            def __init__(self):
                pass

        with (
            mock.patch.object(fp8_mod, "_is_sail", True),
            mock.patch.object(fp8_mod, "Fp8MoEMethod", return_value="fp8_method"),
            mock.patch.object(
                mxfp4_mod,
                "Mxfp4MoEMethod",
                return_value="sail_mxfp4_method",
            ) as mock_ctor,
        ):
            method = cfg.get_quant_method(
                _FakeFusedMoE(), prefix="model.layers.0.mlp.experts"
            )
        self.assertEqual(method, "sail_mxfp4_method")
        mock_ctor.assert_called_once_with(prefix="model.layers.0.mlp.experts")


class TestSailDsv4Mhc(CustomTestCase):
    def test_sail_mhc_gates(self):
        with override_platform(is_sail=True, device_sm=89):
            self.assertTrue(sail_dsv4_mhc.supports_sail_decode_stats())
            self.assertTrue(sail_dsv4_mhc.sail_prenorm_supported())
        with override_platform(is_sail=True, device_sm=80):
            self.assertFalse(sail_dsv4_mhc.supports_sail_decode_stats())
            self.assertTrue(sail_dsv4_mhc.sail_prenorm_supported())
        with override_platform(is_sail=False, device_sm=90):
            self.assertFalse(sail_dsv4_mhc.supports_sail_decode_stats())
            self.assertFalse(sail_dsv4_mhc.sail_prenorm_supported())

    def test_sail_mega_mhc_mode_gates(self):
        extend_batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
        decode_batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        with (
            mock.patch.object(
                sail_dsv4_mhc, "is_sail_mega_mhc_supported", return_value=True
            ),
            envs.SGLANG_OPT_DSV41_MEGA_MHC_PREFILL.override(True),
            envs.SGLANG_OPT_DSV41_MEGA_MHC_DECODE.override(True),
        ):
            self.assertTrue(sail_dsv4_mhc.can_use_sail_mega_mhc_prefill(extend_batch))
            self.assertFalse(sail_dsv4_mhc.can_use_sail_mega_mhc_prefill(decode_batch))
            self.assertTrue(sail_dsv4_mhc.can_use_sail_mega_mhc_decode(decode_batch))
            self.assertFalse(sail_dsv4_mhc.can_use_sail_mega_mhc_decode(extend_batch))

    def test_deep_gemm_tf32_hc_prenorm_uses_single_split_on_sail(self):
        from sglang.srt.layers.deep_gemm_wrapper import entrypoint as dg_ep

        fake_dg = ModuleType("deep_gemm")
        captured = {}

        def _fake_tf32(a, b, out, sqrsum, num_splits=None):
            captured["num_splits"] = num_splits

        fake_dg.tf32_hc_prenorm_gemm = _fake_tf32
        with (
            mock.patch.object(dg_ep, "deep_gemm", fake_dg),
            mock.patch.object(dg_ep, "_is_sail", True),
        ):
            dg_ep.tf32_hc_prenorm_gemm(
                torch.zeros(4, 16),
                torch.zeros(16, 4),
                torch.zeros(4, 4),
                torch.zeros(4),
                None,
            )
            self.assertEqual(captured["num_splits"], 1)
            with self.assertRaises(ValueError):
                dg_ep.tf32_hc_prenorm_gemm(
                    torch.zeros(4, 16),
                    torch.zeros(16, 4),
                    torch.zeros(4, 4),
                    torch.zeros(4),
                    4,
                )


class TestSailDsv4ModelOps(CustomTestCase):
    def test_prepare_sail_mega_wo_a_handles_transposed_fp8(self):
        groups, rank, dim = 2, 4, 4096
        w_row = torch.ones(groups * rank, dim, dtype=torch.bfloat16).to(
            torch.float8_e4m3fn
        )
        scale = torch.arange(groups * rank, dtype=torch.float32)

        out_w, out_s = sail_model_ops.prepare_sail_mega_wo_a(w_row, scale, groups, rank)
        self.assertEqual(out_w.shape, (groups, rank, dim))
        self.assertEqual(out_s.shape, (groups, rank, 1))

        # Transposed layout [D, G*R] produced by channelwise processor.
        w_t = w_row.t().contiguous()
        out_wt, out_st = sail_model_ops.prepare_sail_mega_wo_a(w_t, scale, groups, rank)
        self.assertTrue(torch.equal(out_w.view(torch.uint8), out_wt.view(torch.uint8)))
        self.assertTrue(torch.equal(out_s, out_st))

    def test_sail_weight_name_mapping(self):
        self.assertEqual(
            sail_model_ops.map_sail_weight_name(
                "model.layers.0.self_attn.wq_b.weight_scale_inv", None
            ),
            "model.layers.0.self_attn.wq_b.weight_scale_inv",
        )
        w8_cfg = SimpleNamespace(get_name=lambda: "w8a8_fp8")
        self.assertEqual(
            sail_model_ops.map_sail_weight_name(
                "model.layers.0.self_attn.wq_b.weight_scale_inv", w8_cfg
            ),
            "model.layers.0.self_attn.wq_b.weight_scale",
        )
        self.assertEqual(
            sail_model_ops.map_sail_dspark_weight_name(
                "model.layers.0.mlp.gate_proj.weight_scale_inv", w8_cfg
            ),
            "model.layers.0.mlp.gate_proj.weight_scale",
        )

    def test_hf_to_sglang_mapper_gating_and_boundaries(self):
        from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM
        from sglang.srt.models.deepseek_v4_dspark import DeepseekV4ForCausalLMDSpark

        self.assertFalse(hasattr(DeepseekV4ForCausalLM, "hf_to_sglang_mapper"))
        self.assertFalse(hasattr(DeepseekV4ForCausalLMDSpark, "hf_to_sglang_mapper"))

        mxfp4_cfg = SimpleNamespace(quantization_config={"quant_method": "mxfp4"})
        ct_float_cfg = SimpleNamespace(
            quantization_config={
                "quant_method": "compressed-tensors",
                "format": "float-quantized",
            }
        )
        unquant_cfg = SimpleNamespace(quantization_config=None)

        with override_platform(is_sail=False, device_sm=90):
            self.assertIsNone(DeepseekV4ForCausalLM.get_hf_to_sglang_mapper(mxfp4_cfg))
            self.assertIsNone(
                DeepseekV4ForCausalLMDSpark.get_hf_to_sglang_mapper(mxfp4_cfg)
            )
            self.assertIsNone(
                DeepseekV4ForCausalLM.get_hf_to_sglang_mapper(ct_float_cfg)
            )

        with override_platform(is_sail=True, device_sm=89):
            self.assertIsNone(
                DeepseekV4ForCausalLM.get_hf_to_sglang_mapper(ct_float_cfg)
            )
            self.assertIsNone(
                DeepseekV4ForCausalLMDSpark.get_hf_to_sglang_mapper(ct_float_cfg)
            )
            self.assertIsNone(
                DeepseekV4ForCausalLM.get_hf_to_sglang_mapper(unquant_cfg)
            )
            self.assertIsNone(
                DeepseekV4ForCausalLMDSpark.get_hf_to_sglang_mapper(unquant_cfg)
            )

            main_mapper = DeepseekV4ForCausalLM.get_hf_to_sglang_mapper(mxfp4_cfg)
            self.assertIsNotNone(main_mapper)
            self.assertEqual(
                main_mapper.apply_list(
                    [
                        "layers.14.attn.wkv",
                        "layers.14.ffn.shared_experts.w1",
                        "re:.*self_attn.*",
                    ]
                ),
                [
                    "model.layers.14.self_attn.wkv",
                    "model.layers.14.mlp.shared_experts.gate_proj",
                    "re:.*self_attn.*",
                ],
            )

            dspark_mapper = DeepseekV4ForCausalLMDSpark.get_hf_to_sglang_mapper(
                mxfp4_cfg
            )
            self.assertIsNotNone(dspark_mapper)
            self.assertEqual(
                dspark_mapper.apply_list(
                    [
                        "mtp.0.attn.wkv",
                        "mtp.0.ffn.shared_experts.w1",
                        "stages.0.self_attn.wq_a",
                        "mtp.0.attn_norm",
                        "mtp.0.hc_attn_fn",
                        "mtp.0.ffn_norm",
                        "re:.*attn.*",
                    ]
                ),
                [
                    "stages.0.self_attn.wkv",
                    "stages.0.mlp.shared_experts.gate_proj",
                    "stages.0.self_attn.wq_a",
                    "stages.0.attn_norm",
                    "stages.0.hc_attn_fn",
                    "stages.0.ffn_norm",
                    "re:.*attn.*",
                ],
            )


if __name__ == "__main__":
    unittest.main()
