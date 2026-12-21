import unittest

from sglang.srt.layers.quantization.awq.awq import AWQConfig, is_layer_skipped_awq
from sglang.srt.layers.quantization.utils import is_layer_skipped
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


# Qwen3-Next FP8 actually publishes the equivalent of this in
# packed_modules_mapping (qwen3_next.py:908-911). in_proj_ba / in_proj_qkvz
# are deliberately omitted because they are real, unified tensors.
QWEN3_NEXT_FUSED_MAPPING = {
    "qkv_proj": ["q_proj", "k_proj", "v_proj"],
    "gate_up_proj": ["gate_proj", "up_proj"],
}


def _qwen3_next_ignored_layers(layer_idx: int, name: str) -> list:
    # Mirrors the normalization in Fp8Config.from_config: each entry is kept in
    # both "model.<...>" and bare "<...>" forms.
    base = f"layers.{layer_idx}.linear_attn.{name}"
    return [base, f"model.{base}"]


class TestIsLayerSkipped(CustomTestCase):
    def test_explicit_fused_module_exclusion(self):
        for name in ("qkv_proj", "gate_up_proj"):
            prefix = f"model.layers.0.{name}"
            for mapping in ({}, QWEN3_NEXT_FUSED_MAPPING):
                with self.subTest(name=name, mapping=mapping):
                    self.assertTrue(is_layer_skipped(prefix, [prefix], mapping))
                    self.assertFalse(
                        is_layer_skipped(prefix, [prefix + "_extra"], mapping)
                    )

    def test_unfused_shards_still_require_uniform_precision(self):
        for fused, shards in QWEN3_NEXT_FUSED_MAPPING.items():
            prefix = f"model.layers.0.{fused}"
            ignored = [f"model.layers.0.{name}" for name in shards]
            with self.subTest(fused=fused):
                self.assertTrue(is_layer_skipped(prefix, ignored, {}))
                with self.assertRaisesRegex(ValueError, "some but not all shards"):
                    is_layer_skipped(prefix, ignored[:1], {})
                self.assertFalse(is_layer_skipped(prefix, [], {}))

    def test_qwen3_next_in_proj_ba_is_skipped(self):
        # Regression for #23467: in_proj_ba is a unified tensor in the FP8
        # checkpoint. modules_to_not_convert lists it explicitly, so it must
        # bypass FP8 quantization (otherwise validate_block_quant_shapes raises
        # on output_partition_size=8 vs block_n=128 at tp=4).
        prefix = "model.layers.0.linear_attn.in_proj_ba"
        ignored = _qwen3_next_ignored_layers(0, "in_proj_ba")
        self.assertTrue(is_layer_skipped(prefix, ignored, QWEN3_NEXT_FUSED_MAPPING))

    def test_mlp_gate_does_not_match_gate_up_proj(self):
        # The motivation for #23467: an entry "mlp.gate" in
        # modules_to_not_convert must NOT skip a sibling "mlp.gate_up_proj".
        ignored = ["mlp.gate"]
        self.assertFalse(
            is_layer_skipped("model.layers.0.mlp.gate_up_proj", ignored, {})
        )
        self.assertTrue(is_layer_skipped("model.layers.0.mlp.gate", ignored, {}))

    def test_trailing_dot_prefix_matches_child_modules(self):
        # Mixed-precision checkpoints may use a trailing-dot layer prefix to keep
        # every module under the layer in higher precision.
        ignored = ["model.layers.34."]
        self.assertTrue(
            is_layer_skipped("model.layers.34.mlp.experts.0.down_proj", ignored, {})
        )
        self.assertFalse(
            is_layer_skipped("model.layers.340.mlp.experts.0.down_proj", ignored, {})
        )


def _fp8_ignored_layers(modules_to_not_convert: list) -> list:
    # Same normalization as Fp8Config.from_config.
    ignored = []
    for layer in modules_to_not_convert:
        base = layer.removeprefix("model.")
        ignored += [base, f"model.{base}"]
    return ignored


# Step-3.5-Flash-FP8 lists its BF16 dense layers under SGLang's fused names.
# Step3p5ForCausalLM has no packed_modules_mapping, so Fp8Config's is {}.
STEP3P5_FP8_IGNORED = _fp8_ignored_layers(
    [
        "model.layers.4.self_attn.qkv_proj",
        "model.layers.4.share_expert.gate_up_proj",
        "model.layers.4.moe.gate",
    ]
)


class TestIsLayerSkippedFusedNames(CustomTestCase):
    def test_listed_fused_name_skips_the_fused_layer(self):
        for name in ("self_attn.qkv_proj", "share_expert.gate_up_proj"):
            with self.subTest(name=name):
                self.assertTrue(
                    is_layer_skipped(f"model.layers.4.{name}", STEP3P5_FP8_IGNORED)
                )

    def test_listed_fused_name_does_not_reach_other_layers(self):
        self.assertFalse(
            is_layer_skipped("model.layers.44.self_attn.qkv_proj", STEP3P5_FP8_IGNORED)
        )
        self.assertFalse(
            is_layer_skipped("model.layers.4.moe.experts", STEP3P5_FP8_IGNORED)
        )

    def test_listed_shard_names_skip_the_fused_layer(self):
        ignored = _fp8_ignored_layers(
            [
                "model.layers.4.self_attn.q_proj",
                "model.layers.4.self_attn.k_proj",
                "model.layers.4.self_attn.v_proj",
                "model.layers.4.share_expert.gate_proj",
                "model.layers.4.share_expert.up_proj",
            ]
        )
        for mapping in ({}, QWEN3_NEXT_FUSED_MAPPING):
            for name in ("self_attn.qkv_proj", "share_expert.gate_up_proj"):
                with self.subTest(name=name, declared_mapping=bool(mapping)):
                    self.assertTrue(
                        is_layer_skipped(f"model.layers.4.{name}", ignored, mapping)
                    )

    def test_partially_listed_shards_still_raise(self):
        # "v_proj" names a shard, not the fused qkv_proj, so the check still
        # sees q/k quantized and v unquantized.
        ignored = _fp8_ignored_layers(["model.layers.4.self_attn.v_proj"])
        with self.assertRaisesRegex(ValueError, "same precision"):
            is_layer_skipped("model.layers.4.self_attn.qkv_proj", ignored)


# modules_to_not_convert from QuantTrio/Qwen3.6-27B-AWQ (and Qwen3.5-27B-AWQ),
# which stores the listed q/k/v shards as dense fp16.
QWEN3_6_AWQ_NOT_CONVERT = [
    "visual",
    "linear_attn.in_proj_b",
    "linear_attn.in_proj_a",
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "model.layers.0.",
    "mtp",
]
QWEN3_6_LAYER_PREFIX = "model.language_model.layers.3"
# Qwen3_5ForConditionalGeneration.packed_modules_mapping (qwen3_5.py).
QWEN3_5_MAPPING = {
    "qkv_proj": ["q_proj", "k_proj", "v_proj"],
    "gate_up_proj": ["gate_proj", "up_proj"],
    "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
    "in_proj_ba": ["in_proj_b", "in_proj_a"],
}


def _awq_config(modules_to_not_convert, packed_modules_mapping=None):
    config = {
        "quant_method": "awq",
        "bits": 4,
        "group_size": 128,
        "zero_point": True,
        "modules_to_not_convert": modules_to_not_convert,
    }
    if packed_modules_mapping is not None:
        config["packed_modules_mapping"] = packed_modules_mapping
    return AWQConfig.from_config(config)


def _skipped(prefix, modules_to_not_convert, packed_modules_mapping=None):
    return is_layer_skipped_awq(
        prefix,
        modules_to_not_convert=modules_to_not_convert,
        quant_config=_awq_config(modules_to_not_convert, packed_modules_mapping),
    )


class TestIsLayerSkippedAWQ(CustomTestCase):
    def test_fused_layer_follows_its_listed_shards(self):
        """A fused qkv_proj is unquantized when the list names all its shards."""
        for mapping in (QWEN3_5_MAPPING, None):
            with self.subTest(declared_mapping=mapping is not None):
                self.assertTrue(
                    _skipped(
                        f"{QWEN3_6_LAYER_PREFIX}.self_attn.qkv_proj",
                        QWEN3_6_AWQ_NOT_CONVERT,
                        mapping,
                    )
                )

    def test_layers_not_listed_stay_quantized(self):
        for name in (
            "self_attn.o_proj",
            "mlp.gate_up_proj",
            "linear_attn.in_proj_qkvz",
        ):
            with self.subTest(name=name):
                self.assertFalse(
                    _skipped(
                        f"{QWEN3_6_LAYER_PREFIX}.{name}",
                        QWEN3_6_AWQ_NOT_CONVERT,
                        QWEN3_5_MAPPING,
                    )
                )

    @staticmethod
    def _qwen2_5_vl_mapping():
        from sglang.srt.models.qwen2_5_vl import Qwen2_5_VLForConditionalGeneration

        return Qwen2_5_VLForConditionalGeneration.packed_modules_mapping

    def test_qwen2_5_vl_text_qkv_follows_its_listed_shards(self):
        """Listing the text q/k/v makes the text self_attn.qkv_proj dense."""
        not_convert = ["attn.q_proj", "attn.k_proj", "attn.v_proj"]
        self.assertTrue(
            _skipped(
                "model.layers.0.self_attn.qkv_proj",
                not_convert,
                self._qwen2_5_vl_mapping(),
            )
        )

    def test_qwen2_5_vl_vision_qkv_is_one_tensor(self):
        """The vision attn.qkv_proj is not stacked, so text shard names leave it quantized."""
        not_convert = ["attn.q_proj", "attn.k_proj", "attn.v_proj"]
        self.assertFalse(
            _skipped(
                "visual.blocks.0.attn.qkv_proj",
                not_convert,
                self._qwen2_5_vl_mapping(),
            )
        )
        self.assertTrue(
            _skipped(
                "visual.blocks.0.attn.qkv_proj", ["visual"], self._qwen2_5_vl_mapping()
            )
        )

    def test_shard_name_match_does_not_decide_for_the_other_shards(self):
        """Whisper: "v_proj" inside "kv_proj" leaves K quantized, so it is rejected."""
        mapping = {
            "qkv_proj": ["q_proj", "k_proj", "v_proj"],
            "kv_proj": ["k_proj", "v_proj"],
        }
        with self.assertRaisesRegex(ValueError, "same precision"):
            _skipped("model.decoder.layers.0.encoder_attn.kv_proj", ["v_proj"], mapping)

    def test_unlisted_v_proj_does_not_follow_k_proj(self):
        """Whisper self-attention has a real v_proj, so dense q/k alone is rejected."""
        mapping = {
            "qkv_proj": ["q_proj", "k_proj", "v_proj"],
            "kv_proj": ["k_proj", "v_proj"],
        }
        with self.assertRaisesRegex(ValueError, "same precision"):
            _skipped(
                "model.decoder.layers.0.self_attn.qkv_proj",
                ["self_attn.q_proj", "self_attn.k_proj"],
                mapping,
            )

    def test_router_entry_does_not_split_gate_up_proj(self):
        """ "mlp.gate" names the MoE router, not the gate_proj shard of a dense MLP."""
        for not_convert in (["mlp.gate"], ["gate"]):
            with self.subTest(not_convert=not_convert):
                self.assertFalse(
                    _skipped("model.layers.0.mlp.gate_up_proj", not_convert)
                )
                self.assertFalse(
                    _skipped(
                        "model.layers.3.mlp.shared_experts.gate_up_proj", not_convert
                    )
                )

    def test_layer_entry_does_not_reach_later_layers(self):
        """ "model.layers.1" names layer 1, not layers 10-19."""
        not_convert = ["model.layers.1"]
        self.assertTrue(_skipped("model.layers.1.self_attn.qkv_proj", not_convert))
        self.assertFalse(_skipped("model.layers.12.self_attn.qkv_proj", not_convert))

    def test_partially_listed_fused_layer_raises(self):
        with self.assertRaisesRegex(ValueError, "same precision"):
            _skipped(
                f"{QWEN3_6_LAYER_PREFIX}.self_attn.qkv_proj",
                ["self_attn.q_proj"],
                QWEN3_5_MAPPING,
            )

    def test_from_config_reads_the_model_packed_modules_mapping(self):
        """A fusion only the model's packed_modules_mapping knows is expanded."""
        not_convert = ["block.x_proj", "block.y_proj"]
        prefix = f"{QWEN3_6_LAYER_PREFIX}.block.xy_proj"
        self.assertTrue(
            _skipped(prefix, not_convert, {"xy_proj": ["x_proj", "y_proj"]})
        )
        self.assertFalse(_skipped(prefix, not_convert))


class TestMxfp4Attention(CustomTestCase):
    def test_sail_keeps_native_embedding_and_lm_head(self):
        from unittest.mock import Mock, patch

        from sglang.srt.layers.quantization import mxfp4
        from sglang.srt.layers.vocab_parallel_embedding import (
            ParallelLMHead,
            VocabParallelEmbedding,
        )

        config = mxfp4.Mxfp4Config(is_checkpoint_mxfp4_serialized=True)
        with patch.object(mxfp4, "_is_sail", True):
            for cls, prefix in (
                (VocabParallelEmbedding, "model.embed_tokens"),
                (ParallelLMHead, "lm_head"),
            ):
                with self.subTest(prefix=prefix):
                    self.assertIsNone(config.get_quant_method(Mock(spec=cls), prefix))

    def test_sail_keeps_radix_attention_independent_of_weight_quantization(self):
        from unittest.mock import patch

        from sglang.srt.layers.quantization import mxfp4
        from sglang.srt.layers.radix_attention import RadixAttention

        config = mxfp4.Mxfp4Config(is_checkpoint_mxfp4_serialized=True)
        layer = RadixAttention(
            num_heads=1, head_dim=64, scaling=0.125, num_kv_heads=1, layer_id=0
        )
        with patch.object(mxfp4, "_is_sail", True):
            self.assertIsNone(config.get_quant_method(layer, "self_attn.attn"))
            with self.assertRaises(NotImplementedError):
                config.get_quant_method(object(), "unsupported")
        with patch.object(mxfp4, "_is_sail", False):
            with self.assertRaises(NotImplementedError):
                config.get_quant_method(layer, "self_attn.attn")


class TestMxfp4FusedCheckpointExclusion(CustomTestCase):
    def test_sail_mtp_projections_keep_bf16_weight_shapes(self):
        from unittest.mock import Mock, patch

        import torch

        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.quantization import mxfp4
        from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod

        prefix = "mtp.layers.0.mlp.experts"
        num_experts = 512
        entries = [
            f"{prefix}.{idx}.{proj}_proj"
            for idx in range(num_experts)
            for proj in ("down", "gate", "up")
        ]
        with patch.object(mxfp4, "_is_sail", True):
            config = mxfp4.Mxfp4Config.from_config(
                {"quant_method": "mxfp4", "ignore": entries}
            )
            method = config.get_quant_method(Mock(spec=FusedMoE), prefix)
        self.assertIsInstance(method, UnquantizedFusedMoEMethod)

        # Check Qwen3.5's actual expert dimensions without allocating the weights.
        weights = torch.nn.Module()
        weights.moe_runner_config = Mock(is_gated=True)
        with torch.device("meta"):
            method.create_weights(
                weights,
                num_experts=num_experts,
                hidden_size=4096,
                intermediate_size_per_partition=1024,
                params_dtype=torch.bfloat16,
            )
        self.assertEqual(weights.w2_weight.dtype, torch.bfloat16)
        self.assertEqual(weights.w2_weight.shape, (num_experts, 4096, 1024))
        self.assertEqual(weights.w13_weight.shape, (num_experts, 2048, 4096))

    def test_sail_fused_experts_follow_module_and_child_exclusions(self):
        from unittest.mock import Mock, patch

        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.quantization import mxfp4
        from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod

        mtp = "mtp.layers.0.mlp.experts"
        target = "model.layers.0.mlp.experts"
        layer = Mock(spec=FusedMoE)
        with (
            patch.object(mxfp4, "_is_sail", True),
            patch.object(mxfp4, "Mxfp4MoEMethod") as packed,
        ):
            for prefix, other in ((mtp, target), (target, mtp)):
                for entry in (prefix, f"{prefix}.0.down_proj"):
                    with self.subTest(entry=entry):
                        config = mxfp4.Mxfp4Config.from_config(
                            {"quant_method": "mxfp4", "ignore": [entry]}
                        )
                        self.assertIsInstance(
                            config.get_quant_method(layer, prefix),
                            UnquantizedFusedMoEMethod,
                        )
                        self.assertIs(
                            config.get_quant_method(layer, other), packed.return_value
                        )

    def test_mapped_bf16_vision_qkv_loads_without_packing(self):
        import torch

        from sglang.srt.layers.linear import QKVParallelLinear
        from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
        from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration
        from sglang.srt.runtime_context import get_context

        model = Glm5NextForConditionalGeneration
        from unittest.mock import patch

        # Serialized MXFP4 checkpoint skip lists are SAIL-specific.
        with patch("sglang.srt.layers.quantization.mxfp4._is_sail", True):
            config = Mxfp4Config.from_config(
                {
                    "quant_method": "mxfp4",
                    "ignore": ["model.visual.blocks.0.attn.qkv"],
                }
            )
        config.update_packed_modules_mapping(model.packed_modules_mapping)
        config.apply_weight_name_mapper(model.hf_to_sglang_mapper)
        prefix = "visual.blocks.0.attn.qkv_proj"

        with (
            get_context().override_server_args(
                model_path="dummy", device="cpu", enable_lora=False, lora_paths=None
            ),
            torch.device("cpu"),
        ):
            layer = QKVParallelLinear(
                1024,
                64,
                16,
                bias=False,
                params_dtype=torch.bfloat16,
                quant_config=config,
                prefix=prefix,
                parallel_group="replicated",
            )
            self.assertIsInstance(layer.quant_method, UnquantizedLinearMethod)
            self.assertEqual(layer.weight.dtype, torch.bfloat16)
            self.assertEqual(layer.weight.shape, (3072, 1024))
            checkpoint_weight = (
                torch.arange(3072 * 1024).remainder(251).to(torch.bfloat16)
            ).reshape(3072, 1024)
            layer.weight.weight_loader(layer.weight, checkpoint_weight)
            torch.testing.assert_close(layer.weight, checkpoint_weight, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
