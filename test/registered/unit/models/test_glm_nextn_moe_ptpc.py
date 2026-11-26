"""Check GLM NextN quantization rules against runtime parameter names."""

from __future__ import annotations

import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.models.glm4_moe import GlmMoeDsaForCausalLMNextN
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class TestResolveNextnMxfp4QuantConfig(CustomTestCase):
    """Checkpoint FP8/BF16 rules must survive the MTP runtime prefix change.

    Losing that mapping allocated MXFP4 packed shared-expert parameters for
    FP8 checkpoint tensors, so the merged gate/up loader rejected their shapes.
    """

    def _config(self, layers):
        from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config

        return Mxfp4Config(
            is_checkpoint_mxfp4_serialized=True,
            fp8_channelwise_layers=[
                f"model.layers.{layer}.{name}"
                for layer in layers
                for name in (
                    "mlp.shared_experts.gate_proj",
                    "mlp.shared_experts.up_proj",
                    "self_attn.q_a_proj",
                    "self_attn.kv_a_proj_with_mqa",
                )
            ],
            ignored_layers=[
                f"model.layers.{layer}.{name}"
                for layer in layers
                for name in ("eh_proj", "mlp.gate", "self_attn.indexer.weights_proj")
            ],
            packed_modules_mapping=GlmMoeDsaForCausalLMNextN.packed_modules_mapping,
        )

    def _resolve(self, cfg, layer):
        model = SimpleNamespace(
            _map_mtp_ckpt_name=GlmMoeDsaForCausalLMNextN._map_mtp_ckpt_name
        )
        return GlmMoeDsaForCausalLMNextN._resolve_nextn_quant_config(
            model, SimpleNamespace(num_hidden_layers=layer), cfg
        )

    def test_dynamic_mtp_layer_selects_fp8_and_bf16_methods(self):
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
        from sglang.srt.layers.quantization.w8a8_fp8 import W8A8Fp8LinearMethod

        # Hardware predicates are boundaries; selection uses the real configs.
        with (
            patch("sglang.srt.layers.quantization.mxfp4._is_sail", True),
            patch(
                "sglang.srt.layers.quantization.w8a8_fp8.cutlass_fp8_supported",
                return_value=False,
            ),
        ):
            for layer in (61, 78, 80):
                cfg = self._resolve(self._config([layer]), layer)
                for prefix, expected in (
                    (
                        "model.decoder.mlp.shared_experts.gate_up_proj",
                        W8A8Fp8LinearMethod,
                    ),
                    (
                        "model.decoder.self_attn.fused_qkv_a_proj_with_mqa",
                        W8A8Fp8LinearMethod,
                    ),
                    ("model.eh_proj", UnquantizedLinearMethod),
                    ("model.decoder.mlp.gate", UnquantizedLinearMethod),
                    (
                        "model.decoder.self_attn.indexer.weights_proj",
                        UnquantizedLinearMethod,
                    ),
                ):
                    with self.subTest(layer=layer, prefix=prefix):
                        linear = LinearBase(128, 32, quant_config=cfg, prefix=prefix)
                        self.assertIsInstance(linear.quant_method, expected)

    def test_shared_gate_up_loads_fp8_weights_and_channel_scales(self):
        from sglang.srt.layers.linear import MergedColumnParallelLinear

        cfg = self._resolve(self._config([78]), 78)
        with (
            torch.device("cpu"),
            patch("sglang.srt.layers.quantization.mxfp4._is_sail", True),
            patch(
                "sglang.srt.layers.quantization.w8a8_fp8.cutlass_fp8_supported",
                return_value=False,
            ),
        ):
            linear = MergedColumnParallelLinear(
                128,
                [32, 32],
                bias=False,
                params_dtype=torch.bfloat16,
                quant_config=cfg,
                prefix="model.decoder.mlp.shared_experts.gate_up_proj",
                parallel_group="replicated",
            )
            weights, scales = [], []
            for shard in (0, 1):
                weight = torch.full((32, 128), shard + 1.0).to(torch.float8_e4m3fn)
                scale = torch.full((32, 1), (shard + 1) * 0.5)
                linear.weight_loader(linear.weight, weight, shard)
                linear.weight_loader(linear.weight_scale, scale, shard)
                weights.append(weight.float())
                scales.append(scale)
            self.assertEqual(linear.weight.dtype, torch.float8_e4m3fn)
            self.assertEqual(linear.weight.shape, (64, 128))
            self.assertEqual(linear.weight_scale.shape, (64, 1))
            torch.testing.assert_close(linear.weight.float(), torch.cat(weights))
            torch.testing.assert_close(linear.weight_scale, torch.cat(scales))

    def test_remapping_is_private_scoped_and_idempotent(self):
        cfg = self._config([77, 78, 80, 780])
        cfg.fp8_channelwise_layers.append("model.decoder.self_attn.o_proj")
        cfg.ignored_layers.append("model.layers.78")
        original = deepcopy(vars(cfg))
        first = self._resolve(cfg, 78)
        second = self._resolve(cfg, 80)
        self.assertIsNot(first, cfg)
        self.assertEqual(vars(cfg), original)
        self.assertEqual(vars(self._resolve(first, 78)), vars(first))
        self.assertIn("model.decoder", first.ignored_layers)
        self.assertIn("model.layers.78", second.ignored_layers)
        for layer in (77, 80, 780):
            self.assertIn(
                f"model.layers.{layer}.self_attn.q_a_proj", first.fp8_channelwise_layers
            )
        self.assertIn(
            "model.layers.78.self_attn.q_a_proj", second.fp8_channelwise_layers
        )
        self.assertNotIn(
            "model.layers.80.self_attn.q_a_proj", second.fp8_channelwise_layers
        )
        first.fp8_channelwise_layers.append("draft-only")
        first.ignored_layers.clear()
        self.assertEqual(vars(cfg), original)

    def test_absent_or_empty_name_lists_keep_their_meaning(self):
        for names in (None, []):
            with self.subTest(names=names):
                cfg = self._config([])
                cfg.fp8_channelwise_layers = names
                cfg.ignored_layers = names
                resolved = self._resolve(cfg, 78)
                self.assertEqual(resolved.fp8_channelwise_layers, names)
                self.assertEqual(resolved.ignored_layers, names)
                self.assertTrue(resolved.is_checkpoint_mxfp4_serialized)


class TestResolveNextnMxfp4QuantConfigBase(CustomTestCase):
    """Direct coverage for the base NextN class added by this PR.

    The GLM-subclass suite above drives _resolve_nextn_quant_config through
    the subclass override only; the DeepseekV3ForCausalLMNextN mxfp4 branch
    (layer-prefix derivation, special-name escape from the decoder block,
    caller isolation, non-mxfp4 pass-through) had no direct case.
    """

    def _base(self):
        from sglang.srt.models.deepseek_nextn import DeepseekV3ForCausalLMNextN

        return DeepseekV3ForCausalLMNextN

    def _config(self, layer):
        from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config

        return Mxfp4Config(
            is_checkpoint_mxfp4_serialized=True,
            fp8_channelwise_layers=[
                f"model.layers.{layer}.mlp.shared_experts.gate_proj",
                f"model.layers.{layer}.self_attn.q_a_proj",
            ],
            ignored_layers=[
                f"model.layers.{layer}.eh_proj",
                f"model.layers.{layer}.shared_head.norm",
                f"model.layers.{layer}.mlp.gate",
            ],
            packed_modules_mapping=self._base().packed_modules_mapping,
        )

    def _resolve(self, cfg, layers):
        return self._base()._resolve_nextn_quant_config(
            SimpleNamespace(packed_modules_mapping=self._base().packed_modules_mapping),
            SimpleNamespace(num_hidden_layers=layers),
            cfg,
        )

    def test_standalone_draft_maps_layer0_under_decoder(self):
        resolved = self._resolve(self._config(0), 1)
        self.assertEqual(
            resolved.fp8_channelwise_layers,
            [
                "model.decoder.mlp.shared_experts.gate_proj",
                "model.decoder.self_attn.q_a_proj",
            ],
        )
        # eh_proj/shared_head.norm live outside the decoder block in the
        # loader; mlp.gate keeps the decoder prefix.
        self.assertEqual(
            resolved.ignored_layers,
            [
                "model.eh_proj",
                "model.shared_head.norm",
                "model.decoder.mlp.gate",
            ],
        )

    def test_embedded_draft_maps_the_target_next_layer_id(self):
        resolved = self._resolve(self._config(61), 61)
        self.assertIn(
            "model.decoder.mlp.shared_experts.gate_proj",
            resolved.fp8_channelwise_layers,
        )
        self.assertIn("model.eh_proj", resolved.ignored_layers)
        self.assertNotIn(
            "model.layers.61.mlp.shared_experts.gate_proj",
            resolved.fp8_channelwise_layers,
        )

    def test_target_quant_config_is_not_mutated(self):
        cfg = self._config(61)
        before = deepcopy(vars(cfg))
        self._resolve(cfg, 61)
        self.assertEqual(vars(cfg), before)

    def test_non_mxfp4_configs_pass_through_untouched(self):
        class _Other:
            def get_name(self):
                return "gptq"

        marker = _Other()
        self.assertIs(self._resolve(marker, 61), marker)
        self.assertIsNone(self._resolve(None, 61))


if __name__ == "__main__":
    unittest.main()
