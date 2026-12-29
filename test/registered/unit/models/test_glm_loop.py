"""Unit tests for srt/models/glm_loop: the LoopLM slot sharing and schedule."""

import copy
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from sglang.srt.configs.glm_loop import (
    GLM_LOOP_ARCHITECTURE,
    GlmLoopTextConfig,
    _expand_exclusion_name,
    expand_glm_loop_config,
    resolve_glm_loop_layout,
)
from sglang.srt.layers.attention.dsa import dsa_loop
from sglang.srt.layers.attention.dsa.dsa_loop import (
    SPARSE_TOPK_GRANULARITY,
    PaddedQueryBuffer,
    _current_bank_window,
    build_window_slots,
    kv_write_loc,
    window_offsets,
)
from sglang.srt.layers.cp.interleave import (
    InterleaveContextParallelMetadata,
    InterleaveCPStrategy,
)
from sglang.srt.layers.quantization.modelopt_quant import ModelOptMixedPrecisionConfig
from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding
from sglang.srt.mem_cache.memory_pool import KVWriteLoc, unwrap_write_loc
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import deepseek_nextn
from sglang.srt.models.deepseek_common.attention_forward_methods import forward_mla
from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla import (
    DeepseekMLAForwardMixin,
)
from sglang.srt.models.deepseek_common.deepseek_weight_loader import (
    _channelwise_dequant_kv_b,
)
from sglang.srt.models.deepseek_nextn import DeepseekV3ForCausalLMNextN
from sglang.srt.models.glm5_next import (
    Glm5NextForConditionalGeneration,
    swiglu_clamped,
)
from sglang.srt.models.glm_loop import (
    GlmLoopDecoderLayer,
    GlmLoopForConditionalGeneration,
    GlmLoopModel,
    GlmLoopSharedSlots,
    GlmLoopSlot,
    GlmLoopState,
    alias_module_parameters,
    blend_cycle_output,
    damp_beta,
    expand_glm_loop_quantization,
    glm_loop_damp_gate_cycles,
    iter_glm_loop_nextn_weights,
    iter_glm_loop_weights,
    remap_glm_loop_weight_name,
)
from sglang.srt.models.glm_loop_nextn import GlmLoopForConditionalGenerationNextN
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

PRELUDE, LOOP, CYCLES, CODA = 3, 4, 2, 2
PHYSICAL = PRELUDE + LOOP + CODA


@pytest.mark.parametrize("limit", [None, 0.0, -1.0, 10.0])
def test_vision_swiglu_respects_optional_clamp(limit):
    """An absent clamp preserves large activations; an explicit limit still clips."""
    from sglang.srt.configs.glm_loop import GlmLoopVisionConfig

    config = GlmLoopVisionConfig(swiglu_limit=limit)
    limit = None if limit is None or limit <= 0 else limit
    gate_up = torch.tensor([[20.0, -20.0, 4.0, -4.0, 30.0, -30.0, 2.0, -2.0]])
    expected_gate = torch.tensor([[20.0 if limit is None else 10.0, -20.0, 4.0, -4.0]])
    expected_up = torch.tensor(
        [[30.0, -30.0, 2.0, -2.0] if limit is None else [10.0, -10.0, 2.0, -2.0]]
    )
    actual = swiglu_clamped.__wrapped__(gate_up, config.swiglu_limit)
    torch.testing.assert_close(
        actual, torch.nn.functional.silu(expected_gate) * expected_up
    )


def make_config(cycles=CYCLES, indexer_types=None, quantization_config=None):
    return GlmLoopTextConfig(
        architectures=["GlmLoopForConditionalGeneration"],
        num_hidden_layers=PHYSICAL,
        hidden_size=8,
        index_topk=2048,
        index_head_dim=128,
        index_n_heads=32,
        qk_rope_head_dim=8,
        loop_prelude_layers=PRELUDE,
        loop_layers=LOOP,
        loop_cycles=cycles,
        loop_coda_layers=CODA,
        loop_swa_window=128,
        layer_types=["indexed_attention"] * PHYSICAL,
        mlp_layer_types=["dense"] * 2 + ["sparse"] * (PHYSICAL - 2),
        indexer_types=indexer_types,
        # Three MRoPE pair counts covering qk_rope_head_dim / 2.
        rope_parameters={
            "rope_type": "default",
            "mrope_section": [1, 1, 2],
            "rope_theta": 1000000,
        },
        quantization_config=quantization_config,
    )


def make_layout():
    return resolve_glm_loop_layout(make_config())


class _TopKConfig:
    def __init__(self, correction_bias):
        self.correction_bias = correction_bias


class _Gate(nn.Module):
    def __init__(self, num_experts: int):
        super().__init__()
        self.e_score_correction_bias = nn.Parameter(torch.zeros(num_experts))


class _MoE(nn.Module):
    """The router-bias captures a real MoE block keeps outside its parameters."""

    def __init__(self, num_experts: int = 4):
        super().__init__()
        self.gate = _Gate(num_experts)
        self.topk = nn.Module()
        self.topk.topk_config = _TopKConfig(self.gate.e_score_correction_bias)
        self.correction_bias = self.gate.e_score_correction_bias.data


class _Attention(nn.Module):
    """The MLA tensors derived from kv_b_proj after loading."""

    def __init__(self):
        super().__init__()
        self.kv_b_proj = nn.Linear(4, 4, bias=False)
        self.w_kc = None
        self.w_vc = None
        self.w_scale = 1.0
        self.w_scale_k = None
        self.w_scale_v = None
        self.use_deep_gemm_bmm = False


class _QuantMethod:
    def __init__(self):
        self.weight_block_size = None


class _Dispatcher:
    def __init__(self):
        self.quant_config = {}

    def set_quant_config(self, quant_config):
        self.quant_config = quant_config


class _Experts(nn.Module):
    """A quantized module the loader's postprocess runs on."""

    def __init__(self, layer_id: int):
        super().__init__()
        self.w13_weight = nn.Parameter(torch.zeros(2, 4))
        self.quant_method = _QuantMethod()
        self.dispatcher = _Dispatcher()
        self.layer_id = layer_id


def _postprocess(experts: _Experts) -> None:
    """What an fp8 MoE postprocess leaves on the module it is handed."""
    experts._kernel_alpha = torch.ones(2)
    experts.quant_method.weight_block_size = [128, 128]
    experts.dispatcher.set_quant_config({"weight_dtype": torch.float8_e4m3fn})


class _Block(nn.Module):
    """A layer-shaped stand-in: nested parameters plus per-slot state."""

    def __init__(self, layer_id: int):
        super().__init__()
        self.inner = nn.Linear(4, 4, bias=True)
        self.scale = nn.Parameter(torch.full((2,), float(layer_id)))
        self.self_attn = _Attention()
        self.mlp = _MoE()
        self.experts = _Experts(layer_id)
        self.layer_id = layer_id


class TestLoopParameterAliasing(CustomTestCase):
    def test_new_slot_shares_weights_and_router_bias_before_loading(self):
        model = GlmLoopModel.__new__(GlmLoopModel)
        nn.Module.__init__(model)
        model.loop_layout = make_layout()
        model._loop_alias_sources = {}
        model._loop_alias_of = dict(model.loop_layout.alias_pairs)
        dst, src = model.loop_layout.alias_pairs[0]
        source, alias = _Block(src), _Block(dst)
        model._on_layer_built(src, source)
        model._on_layer_built(dst, alias)
        self.assertIs(alias.inner.weight, source.inner.weight)
        bias = source.mlp.gate.e_score_correction_bias
        self.assertIs(alias.mlp.topk.topk_config.correction_bias, bias)
        self.assertEqual(alias.layer_id, dst)

    def test_alias_shares_storage_but_not_slot_state(self):
        """A later cycle runs the cycle-0 weights with its own KV layer id."""
        source, alias = _Block(0), _Block(1)
        alias_module_parameters(alias, source)

        for name, parameter in source.named_parameters():
            self.assertIs(parameter, dict(alias.named_parameters())[name], name)
        self.assertEqual(alias.layer_id, 1)

        # A later write through the source is seen by the alias: the loader
        # fills only the cycle-0 names.
        with torch.no_grad():
            source.inner.weight.fill_(7.0)
        self.assertTrue(torch.equal(alias.inner.weight, source.inner.weight))

    def test_alias_requires_identical_parameter_trees(self):
        class Other(nn.Module):
            def __init__(self):
                super().__init__()
                self.inner = nn.Linear(4, 4, bias=False)

        with self.assertRaises(RuntimeError):
            alias_module_parameters(Other(), _Block(0))

    def test_later_cycle_omits_the_source_indexer(self):
        """A full cycle-0 slot owns an indexer; its paired slot reuses Top-K."""
        layout = make_layout()
        layers = nn.ModuleList(
            [_Block(slot) for slot in range(layout.effective_layers)]
        )
        for dst, src in layout.alias_pairs:
            layers[src].self_attn.indexer = nn.Linear(4, 4, bias=False)
            layers[dst].self_attn.indexer = None
            alias_module_parameters(layers[dst], layers[src])

        shared = GlmLoopSharedSlots(layers, layout)
        shared.snapshot_sources()
        source_slot, alias_slot = layout.alias_pairs[0][::-1]
        replacement = nn.Parameter(torch.full((4, 4), 9.0))
        layers[source_slot].self_attn.kv_b_proj.weight = replacement
        shared.rebind()

        self.assertIsNone(layers[alias_slot].self_attn.indexer)
        self.assertIs(layers[alias_slot].self_attn.kv_b_proj.weight, replacement)
        self.assertFalse(
            getattr(
                layers[source_slot].self_attn.indexer,
                "quantized_parameters_are_shared",
                False,
            )
        )

    def test_alias_modules_are_marked_for_the_loader(self):
        """The loader's module walk skips these, because running the
        quantization postprocess on an alias would transform the cycle-0
        storage a second time."""
        layout = make_layout()
        layers = nn.ModuleList(
            [_Block(slot) for slot in range(layout.effective_layers)]
        )
        GlmLoopSharedSlots(layers, layout)

        alias_slots = {dst for dst, _ in layout.alias_pairs}
        for slot, layer in enumerate(layers):
            shared = [
                getattr(module, "quantized_parameters_are_shared", False)
                for module in layer.modules()
            ]
            if slot in alias_slots:
                self.assertTrue(all(flag is True for flag in shared), slot)
            else:
                self.assertTrue(all(flag is False for flag in shared), slot)

    def test_rebind_shares_post_quantization_parameters(self):
        """The postprocess may replace a Parameter; the alias must follow it."""
        layout = make_layout()
        layers = nn.ModuleList(
            [_Block(slot) for slot in range(layout.effective_layers)]
        )
        for dst, src in layout.alias_pairs:
            alias_module_parameters(layers[dst], layers[src])
        shared = GlmLoopSharedSlots(layers, layout)
        shared.snapshot_sources()

        source_slot = layout.first_cycle_start
        repacked = nn.Parameter(torch.full((4, 4), 3.0))
        layers[source_slot].inner.weight = repacked
        derived_w_kc = torch.full((2, 2), 5.0)
        layers[source_slot].self_attn.w_kc = derived_w_kc
        layers[source_slot].self_attn.use_deep_gemm_bmm = True

        shared.rebind()

        alias_slot = layout.cycle_starts[1]
        alias = layers[alias_slot]
        self.assertIs(alias.inner.weight, repacked)
        self.assertEqual(alias.layer_id, alias_slot)
        # The derived MLA tensors are computed only for the slots that appear
        # in the checkpoint, so an alias must take the source's.
        self.assertIs(alias.self_attn.w_kc, derived_w_kc)
        self.assertTrue(alias.self_attn.use_deep_gemm_bmm)

    def test_rebind_repoints_the_router_bias_captures(self):
        """DeepseekV2MoE caches gate.e_score_correction_bias where
        named_parameters() cannot see it; an alias left pointing at its own
        uninitialized tensor would route on garbage, since the loader never
        fills a later-cycle name."""
        layout = make_layout()
        layers = nn.ModuleList(
            [_Block(slot) for slot in range(layout.effective_layers)]
        )
        for dst, src in layout.alias_pairs:
            alias_module_parameters(layers[dst], layers[src])
        source_slot, alias_slot = layout.first_cycle_start, layout.cycle_starts[1]
        with torch.no_grad():
            layers[source_slot].mlp.gate.e_score_correction_bias.fill_(2.0)

        shared = GlmLoopSharedSlots(layers, layout)
        shared.snapshot_sources()
        shared.rebind()

        shared_bias = layers[source_slot].mlp.gate.e_score_correction_bias
        alias_mlp = layers[alias_slot].mlp
        self.assertIs(alias_mlp.topk.topk_config.correction_bias, shared_bias)
        self.assertEqual(
            alias_mlp.correction_bias.data_ptr(), shared_bias.data.data_ptr()
        )

    def test_rebind_mirrors_what_the_postprocess_left_on_the_source(self):
        """A kernel backend may keep per-layer constants as plain module
        attributes (FlashInfer TRT-LLM's SwiGLU tensors); an alias the
        postprocess skips crashed on its first forward without them."""
        layout = make_layout()
        layers = nn.ModuleList(
            [_Block(slot) for slot in range(layout.effective_layers)]
        )
        for dst, src in layout.alias_pairs:
            alias_module_parameters(layers[dst], layers[src])
        shared = GlmLoopSharedSlots(layers, layout)
        shared.snapshot_sources()
        source_slot, alias_slot = layout.first_cycle_start, layout.cycle_starts[1]
        _postprocess(layers[source_slot].experts)

        shared.rebind()

        source, alias = layers[source_slot].experts, layers[alias_slot].experts
        self.assertIs(alias._kernel_alpha, source._kernel_alpha)
        self.assertEqual(alias.quant_method.weight_block_size, [128, 128])
        self.assertIsNot(alias.dispatcher, source.dispatcher)
        self.assertEqual(alias.dispatcher.quant_config, source.dispatcher.quant_config)
        # Construction-time identity is not something the postprocess touched.
        self.assertEqual(alias.layer_id, alias_slot)


class TestLoopDampBlend(CustomTestCase):
    def _wired_model(self, cycles=CYCLES, indexer_types=None):
        model = GlmLoopModel.__new__(GlmLoopModel)
        nn.Module.__init__(model)
        model.config = make_config(cycles, indexer_types)
        model.loop_layout = resolve_glm_loop_layout(model.config)
        layers = []
        for slot in range(model.loop_layout.effective_layers):
            layer = GlmLoopDecoderLayer.__new__(GlmLoopDecoderLayer)
            nn.Module.__init__(layer)
            layer.layer_id = slot
            layer.self_attn = _Attention()
            layer.self_attn.loop_force_mla = False
            layer.self_attn.attn_mqa = nn.Module()
            layer.self_attn.attn_mqa.loop_force_mla = False
            layers.append(layer)
        model.layers = nn.ModuleList(layers)
        model.loop_state = GlmLoopState(model.loop_layout)
        model.loop_damp_gates = model._build_damp_gates(model.config)

        model._configure_loop_slots()
        return model

    def test_residual_fold_and_blend_at_both_cycles_and_coda(self):
        """In-place writes must not clobber a saved input or skip the coda blend."""
        from sglang.srt.layers.layer_boundary.residual import batch as residual
        from sglang.srt.layers.layer_boundary.residual.add_norm import PLAIN_ADD

        model = self._wired_model()
        for gate, bias in zip(model.loop_damp_gates, (0.0, 1.0)):
            nn.init.zeros_(gate.weight)
            nn.init.constant_(gate.bias, bias)
        fb = SimpleNamespace()
        state = model.loop_state
        residual.start(fb)
        expected = torch.arange(16).reshape(2, 8).float()
        output = residual.set_written(expected.clone(), fb)
        for cycle, slot in enumerate((PRELUDE, PRELUDE + LOOP, PRELUDE + 2 * LOOP)):
            output.add_(2)
            delta = torch.full_like(output, 4)
            handle = residual.stream_of(fb).record(delta, PLAIN_ADD)
            output = model.layers[slot]._enter_region(handle, fb)
            if cycle == 0:
                expected = expected + 6
            else:
                expected = expected + 6 * torch.sigmoid(torch.tensor(float(cycle - 1)))
            torch.testing.assert_close(output, expected)
            self.assertIs(residual.written_residual(fb), output)
            self.assertIsNone(residual.stream_of(fb).pending)
            if cycle < 2:
                torch.testing.assert_close(state.cycle_input, expected)
        self.assertIsNone(state.cycle_input)
        self.assertIsNone(state.beta)

    def test_short_dsa_prefill_forced_mla_uses_the_platform_method(self):
        """The short-prompt MHA override must preserve the ROCm implementation."""
        from sglang.srt.model_executor.forward_context import (
            ForwardContext,
            forward_context,
        )
        from sglang.srt.models.deepseek_common import (
            attention_backend_handler as handler,
        )
        from sglang.srt.models.deepseek_common.attention_forward_methods import (
            AttnForwardMethod,
        )
        from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA
        from sglang.srt.runtime_context import get_context

        backend = SimpleNamespace(
            prefill_attention_backend_str="dsa",
            decode_attention_backend_str="dsa",
            use_mha=True,
        )
        fb = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
        attention = SimpleNamespace(loop_force_mla=True)
        with (
            get_context().override_server_args(),
            forward_context(ForwardContext(backend)),
        ):
            for hip, expected in (
                (True, AttnForwardMethod.MLA_ROCM),
                (False, AttnForwardMethod.MLA),
            ):
                with patch.object(handler, "_is_hip", hip):
                    self.assertEqual(
                        DeepseekV2AttentionMLA.dispatch_attn_forward_method(
                            attention, fb
                        ),
                        expected,
                    )

    def test_index_share_forces_mla_on_every_slot(self):
        """For prompts inside the Top-K width a slot may take the dense MHA
        path, which selects no Top-K: a loop opening on an IndexShare slot
        attended a missing Top-K, and prelude/coda slots left the reference's
        kernels, so short-prefill hidden states no longer matched it."""
        # Physical layer 3 opens the loop and shares the Top-K of layers 1-2.
        indexer_types = ["full", "full", "shared", "shared"] + ["full"] * 5
        model = self._wired_model(indexer_types=indexer_types)
        for layer in model.layers:
            self.assertTrue(layer.self_attn.loop_force_mla)
            self.assertTrue(layer.self_attn.attn_mqa.loop_force_mla)

        # Without IndexShare only the loop slots need MLA.
        full = self._wired_model(indexer_types=["full"] * PHYSICAL)
        forced = [layer.self_attn.loop_force_mla for layer in full.layers]
        start, coda = (
            full.loop_layout.first_cycle_start,
            full.loop_layout.first_coda_slot,
        )
        self.assertFalse(any(forced[:start]))
        self.assertTrue(all(forced[start:coda]))
        self.assertFalse(any(forced[coda:]))

    def test_slot_wiring_preserves_checkpoint_gate_names(self):
        """Registering the same gates on layers hides their loader names."""
        model = self._wired_model()

        parameters = dict(model.named_parameters())
        for cycle, gate in enumerate(model.loop_damp_gates):
            self.assertIs(parameters[f"loop_damp_gates.{cycle}.weight"], gate.weight)
            self.assertIs(parameters[f"loop_damp_gates.{cycle}.bias"], gate.bias)
        self.assertFalse(any(".loop_damp_gates." in name for name in parameters))

    def test_blend_interpolates_towards_the_cycle_output(self):
        """x_{k+1} = x_k + beta * (z_k - x_k), per token."""
        cycle_input = torch.tensor([[1.0, 1.0], [2.0, 2.0]])
        cycle_output = torch.tensor([[3.0, 3.0], [6.0, 6.0]])
        beta = torch.tensor([[0.5], [0.25]])

        blended = blend_cycle_output(cycle_output, cycle_input, beta)
        torch.testing.assert_close(blended, torch.tensor([[2.0, 2.0], [3.0, 3.0]]))
        # The endpoints are the two sides of the interpolation.
        torch.testing.assert_close(
            blend_cycle_output(cycle_output, cycle_input, torch.zeros(2, 1)),
            cycle_input,
        )
        torch.testing.assert_close(
            blend_cycle_output(cycle_output, cycle_input, torch.ones(2, 1)),
            cycle_output,
        )

    def test_blend_requires_the_saved_region_state(self):
        with self.assertRaises(RuntimeError):
            blend_cycle_output(torch.zeros(1, 2), None, torch.ones(1, 1))

    def test_damp_beta_normalizes_the_gate_input(self):
        """The gate reads a parameter-free RMSNorm of the cycle input, so a
        rescaled input gives the same beta."""
        gate = nn.Linear(4, 1, bias=True)
        with torch.no_grad():
            gate.weight.copy_(torch.tensor([[1.0, -1.0, 0.5, 0.0]]))
            gate.bias.fill_(0.25)
        cycle_input = torch.tensor([[1.0, 2.0, 3.0, 4.0], [0.5, 0.0, -1.0, 2.0]])

        beta = damp_beta(gate, cycle_input)
        self.assertEqual(beta.shape, (2, 1))
        self.assertTrue(((beta > 0) & (beta < 1)).all())
        torch.testing.assert_close(beta, damp_beta(gate, cycle_input * 10.0))

        expected = torch.sigmoid(gate(torch.nn.functional.rms_norm(cycle_input, (4,))))
        torch.testing.assert_close(beta, expected)


class TestGlmLoopExpertLocation(CustomTestCase):
    def test_every_later_cycle_slot_shares_its_cycle_zero_placement(self):
        """Expert placement is per effective slot, but a later-cycle slot routes
        through its cycle-0 slot's expert weights; an unlisted pair would let a
        recorded placement send its tokens to the wrong experts."""
        config = make_config()
        expand_glm_loop_config(config)
        layout = resolve_glm_loop_layout(config)
        expert_config = (
            GlmLoopForConditionalGeneration.get_model_config_for_expert_location(config)
        )
        later_cycle_slots = [
            slot
            for slot in range(layout.first_cycle_start, layout.first_coda_slot)
            if layout.cycle_index(slot) > 0
        ]
        self.assertEqual(
            sorted(expert_config.shared_layers),
            [
                (slot, layout.first_cycle_start + layout.loop_offset(slot))
                for slot in later_cycle_slots
            ],
        )
        self.assertEqual(expert_config.num_layers, layout.effective_layers)


class TestGlmLoopWeightRemap(CustomTestCase):
    def setUp(self):
        self.layout = make_layout()

    def test_prefixes_and_regions(self):
        cases = {
            "model.language_model.embed_tokens.weight": "model.embed_tokens.weight",
            "model.visual.blocks.0.norm1.weight": "visual.blocks.0.norm1.weight",
            "lm_head.weight": "lm_head.weight",
            # prelude and cycle 0 keep their checkpoint ids
            "model.language_model.layers.0.input_layernorm.weight": "model.layers.0.input_layernorm.weight",
            "model.language_model.layers.3.mlp.gate.weight": "model.layers.3.mlp.gate.weight",
            # the coda shifts by (K-1) * L
            "model.language_model.layers.7.mlp.gate.weight": "model.layers.11.mlp.gate.weight",
            "model.language_model.layers.8.mlp.gate.weight": "model.layers.12.mlp.gate.weight",
            "loop_region_gate_1_0.weight": "model.loop_damp_gates.0.weight",
            "loop_region_gate_1_1.bias": "model.loop_damp_gates.1.bias",
        }
        for name, expected in cases.items():
            self.assertEqual(
                remap_glm_loop_weight_name(name, self.layout), expected, name
            )

    def test_mtp_layer_is_dropped_before_the_coda_shift(self):
        """A physical MTP id must not be read as a later-cycle slot.

        The draft lives at physical layer P+L+C, which is below the effective
        slot count; shifting it like a coda layer would land it on a cycle-1
        slot and silently overwrite shared weights.
        """
        mtp = f"model.language_model.layers.{self.layout.physical_layers}.enorm.weight"
        self.assertIsNone(remap_glm_loop_weight_name(mtp, self.layout))

        target = list(iter_glm_loop_weights([(mtp, None)], self.layout))
        self.assertEqual(target, [])

        draft = list(iter_glm_loop_nextn_weights([(mtp, None)], self.layout))
        self.assertEqual(
            draft,
            [(f"model.layers.{self.layout.effective_layers}.enorm.weight", None)],
        )

    def test_gate_names_are_validated(self):
        for name in (
            "loop_region_gate_2_0.weight",
            f"loop_region_gate_1_{CYCLES}.weight",
        ):
            with self.assertRaises(ValueError):
                remap_glm_loop_weight_name(name, self.layout)

    def test_damp_gate_completeness(self):
        complete = [
            "model.loop_damp_gates.0.weight",
            "model.loop_damp_gates.0.bias",
            "model.loop_damp_gates.1.weight",
            "model.loop_damp_gates.1.bias",
        ]
        self.assertEqual(glm_loop_damp_gate_cycles(complete), {0, 1})
        self.assertEqual(glm_loop_damp_gate_cycles([]), set())
        with self.assertRaises(ValueError):
            glm_loop_damp_gate_cycles(["model.loop_damp_gates.0.weight"])


class TestLoopState(CustomTestCase):
    def test_reset_drops_every_cycle_snapshot(self):
        """A snapshot that outlives its forward would pin KV-sized memory and
        be reused against the next batch's cache."""
        state = GlmLoopState(make_layout())
        state.cycle0_topk[2] = torch.zeros(3, 4)
        state.cycle_input = torch.zeros(3, 4)
        state.beta = torch.zeros(3, 1)
        state.current_bank.slots = torch.zeros(3, 128)
        state.current_bank.valid_rows = torch.ones(3, dtype=torch.bool)
        state.query_buffer.take(
            num_rows=3, num_heads=64, head_dim=576, dtype=torch.bfloat16, device="cpu"
        )

        state.reset()
        self.assertEqual(state.cycle0_topk, [None] * LOOP)
        self.assertIsNone(state.cycle_input)
        self.assertIsNone(state.beta)
        # The builder slot rebuilds the window in every forward; the reset
        # only stops the last batch's slots from staying pinned.
        self.assertIsNone(state.current_bank.slots)
        self.assertIsNone(state.current_bank.valid_rows)
        # So would the padded query, which carries the last slot's real heads.
        self.assertIsNone(state.query_buffer.query)


class TestLoopMixedPrecisionSlots(CustomTestCase):
    def test_each_slot_takes_its_physical_layers_quantization_once(self):
        """Every slot quantizes and is excluded like its physical layer, whether the
        ModelOpt per-layer map comes from config.json or hf_quant_config.json;
        the MTP layer's entries reach no target slot."""
        layout = make_layout()
        algos = {p: "NVFP4" if p % 2 else "FP8_PB_WO" for p in range(PHYSICAL)}
        algos[PHYSICAL] = "MXFP8"
        quantized_layers = {
            f"model.language_model.layers.{p}.self_attn.o_proj": {
                "quant_algo": algo,
                "group_size": 16 if algo == "NVFP4" else 128,
            }
            for p, algo in algos.items()
        }
        loop_layer, first_coda = PRELUDE + 1, PRELUDE + LOOP
        ignore = [
            f"model.language_model.layers.{p}.mlp.shared_experts.down_proj"
            for p in (loop_layer, first_coda, PHYSICAL)
        ]
        whole_layers = (PRELUDE + 2, first_coda + 1, PHYSICAL)
        ignore += [f"model.language_model.layers.{p}" for p in whole_layers]
        flat = {
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": None,
            "quantized_layers": quantized_layers,
        }
        sources = {
            "config.json": make_config(
                quantization_config=dict(
                    flat, quant_method="modelopt_mixed", ignore=ignore
                )
            ).quantization_config,
            "hf_quant_config.json": {
                "quantization": dict(flat, exclude_modules=ignore),
            },
        }
        slots = range(layout.effective_layers)
        for source, raw in sources.items():
            with self.subTest(source=source):
                quant_config = ModelOptMixedPrecisionConfig.from_config(
                    copy.deepcopy(raw)
                )
                quant_config.apply_weight_name_mapper(
                    GlmLoopForConditionalGeneration.hf_to_sglang_mapper
                )
                quant_config = expand_glm_loop_quantization(quant_config, layout)
                self.assertEqual(
                    [
                        quant_config.resolve_quant_algo(
                            f"model.layers.{slot}.self_attn.o_proj"
                        )
                        for slot in slots
                    ],
                    [algos[p] for p in layout.effective_to_physical],
                )
                self.assertEqual(
                    [
                        slot
                        for slot in slots
                        if quant_config.is_layer_excluded(
                            f"model.layers.{slot}.mlp.shared_experts.down_proj"
                        )
                    ],
                    [loop_layer, loop_layer + LOOP, first_coda + LOOP],
                )
                self.assertEqual(
                    [
                        slot
                        for slot in slots
                        if f"model.layers.{slot}" in quant_config.exclude_modules
                    ],
                    [PRELUDE + 2, PRELUDE + 2 + LOOP, first_coda + 1 + LOOP],
                )


class TestLoopPrefillGraphInputs(CustomTestCase):
    def test_breakable_prefill_graph_binds_the_cp_local_embeddings(self):
        """Under prefill CP a breakable prefill graph hands the model body
        CP-local embeddings beside CP-local positions, binding them by
        parameter name. A forward that hides the parameter behind ``*args``
        embeds the whole batch's input_ids instead, which the rotary
        embedding rejects against the shard's positions."""
        from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
            _build_layer_model_forward_kwargs,
        )

        model = GlmLoopModel.__new__(GlmLoopModel)
        embeds = torch.zeros(2, 4)
        kwargs = _build_layer_model_forward_kwargs(
            model, SimpleNamespace(input_embeds=embeds), None
        )
        self.assertIs(kwargs["input_embeds"], embeds)


def _make_cpu_mrope():
    # CPU unit runners can lack both the CPU inference engine and vLLM ops.
    with patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True):
        return MRotaryEmbedding(
            head_size=64,
            rotary_dim=64,
            max_position_embeddings=256,
            base=1000000,
            is_neox_style=False,
            dtype=torch.bfloat16,
            mrope_section=[8, 12, 12],
            mrope_interleaved=True,
            mrope_interleaved_glm=True,
        )


class TestLoopPaddedQuery(CustomTestCase):
    """Which query paths may assemble into the shared head-padded buffer."""

    def _attention(self, **overrides):
        attention = SimpleNamespace(
            loop_query_buffer=PaddedQueryBuffer(),
            needs_unfused_mla_qkv=False,
            use_deep_gemm_bmm=False,
            w_kc=torch.zeros(1, dtype=torch.bfloat16),
            current_attention_backend="dsa",
            rotary_emb=_make_cpu_mrope(),
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            num_local_heads=8,
            attn_mqa=SimpleNamespace(tp_q_head_num=8),
            lora_backend=None,
            kv_b_proj=SimpleNamespace(lora_backend=None),
        )
        vars(attention).update(overrides)
        return attention

    def _take(self, attention, *, padded_heads=64, **kwargs):
        backend = SimpleNamespace(
            loop_padded_query_heads=lambda forward_batch, layer: padded_heads
        )
        with patch.multiple(
            forward_mla,
            get_attn_backend=lambda: backend,
            DeepseekSparseAttnBackend=type(backend),
            is_kv_b_lora_active=lambda module: False,
        ):
            return DeepseekMLAForwardMixin._loop_padded_query(
                attention,
                _ForwardBatch(),
                torch.zeros(3, 8, 192, dtype=torch.bfloat16),
                uses_other_query_path=kwargs.get("uses_other_query_path", False),
                llama_4_scaling=kwargs.get("llama_4_scaling"),
            )

    def test_the_serving_path_assembles_into_the_buffer(self):
        query = self._take(self._attention())
        self.assertEqual(tuple(query.shape), (3, 64, 576))
        self.assertEqual(query.count_nonzero().item(), 0)

    def test_every_other_query_path_keeps_its_own_layout(self):
        """Each of these writes or reads q_nope_out and q_pe its own way; taking
        the padded buffer would hand the kernel an unwritten query or drop the
        other path's work, so a new path must opt out here, not silently join."""
        excluded = {
            "another query path (q replicate, bmm fusion, born-fp8 q, CP)": dict(
                uses_other_query_path=True
            ),
            "llama 4 scaling, applied to q_nope_out and q_pe apart": dict(
                llama_4_scaling=torch.ones(1)
            ),
        }
        for reason, kwargs in excluded.items():
            with self.subTest(reason=reason):
                self.assertIsNone(self._take(self._attention(), **kwargs))

        attributes = {
            "custom QKV preparation must receive materialized queries": dict(
                needs_unfused_mla_qkv=True
            ),
            "DeepGEMM bmm writes its own masked layout": dict(use_deep_gemm_bmm=True),
            "an fp8 w_kc runs bmm_fp8, which cannot write in place": dict(
                w_kc=torch.zeros(1, dtype=torch.float8_e4m3fn)
            ),
            "1-D RoPE rotates q_pe in place, not into the buffer": dict(
                rotary_emb=None
            ),
        }
        for reason, overrides in attributes.items():
            with self.subTest(reason=reason):
                self.assertIsNone(self._take(self._attention(**overrides)))

        # The backend answers None for a kernel that reads the layer's own heads
        # (trtllm short of FlashMLA's fp8 decode, a KV index pool, DCP, the dense
        # MHA one-shot).
        self.assertIsNone(self._take(self._attention(), padded_heads=None))


def _build_slots(layout, state, index_topk=2048):
    """The schedule the model installs, without building real layers."""
    last_cycle = layout.cycles - 1
    slots = []
    for slot in range(layout.effective_layers):
        cycle = layout.cycle_index(slot) if layout.is_loop_slot(slot) else None
        slots.append(
            GlmLoopSlot(
                state,
                slot=slot,
                offset=layout.loop_offset(slot) if cycle is not None else 0,
                index_topk=index_topk,
                is_cycle0=cycle == 0,
                is_later_cycle=cycle is not None and cycle > 0,
                is_last_cycle=cycle == last_cycle,
            )
        )
    return slots


class _ForwardBatch:
    """Only what the schedule reads: whether the batch is idle."""

    def __init__(self, idle=False):
        self.forward_mode = SimpleNamespace(is_idle=lambda: idle)
        self.input_ids = torch.zeros(1, dtype=torch.int32)


# A slot that skips the indexer answers with the Top-K it was handed.
SHARED = object()


class TestLoopTopkSchedule(CustomTestCase):
    """Drive every slot in order, as the model's layer loop does."""

    def setUp(self):
        self.layout = make_layout()
        self.state = GlmLoopState(self.layout)
        self.slots = _build_slots(self.layout, self.state)
        self.batch = _ForwardBatch()

    def _run(self, indexer_topk):
        """Return each slot's attended Top-K.

        ``indexer_topk[slot]`` is what that slot's attention produced: a fresh
        tensor, ``SHARED`` for a layer that echoes what it was handed, or
        ``None`` for one that produced no Top-K at all.
        """
        attended = []
        chain = None
        for slot, schedule in enumerate(self.slots):
            incoming = schedule.before(chain)
            attended.append(incoming)
            produced = indexer_topk[slot]
            if produced is SHARED:
                produced = incoming
            chain = schedule.after(produced, self.batch)
        return attended

    def test_non_loop_attention_preserves_legacy_output(self):
        module = SimpleNamespace(o_proj=lambda x: (x, None), next_skip_topk=None)
        values = torch.tensor([[3.0]])
        self.assertIs(
            forward_mla._finish_absorb_output(module, values, None, None), values
        )

    def test_attention_output_preserves_paired_topk(self):
        """Cycle-0 indices must reach their paired slot independently of the next layer."""
        values = torch.tensor([[2.0, -1.0]])
        indices = torch.tensor([[4, 1]], dtype=torch.int64)
        cases = [
            (True, None, "indices"),
            (True, False, "indices"),
            (True, True, "indices"),
            (False, None, "tensor"),
            (False, False, "no_indices"),
            (False, True, "indices"),
        ]
        for loop_return_topk, next_skip_topk, expected in cases:
            with self.subTest(loop=loop_return_topk, next_skip=next_skip_topk):
                module = SimpleNamespace(
                    o_proj=lambda x: (x * 2, None),
                    loop_return_topk=loop_return_topk,
                    next_skip_topk=next_skip_topk,
                )
                result = forward_mla._finish_absorb_output(
                    module, values, None, indices
                )
                if expected == "tensor":
                    self.assertIsInstance(result, torch.Tensor)
                    torch.testing.assert_close(result, values * 2)
                else:
                    self.assertIsInstance(result, tuple)
                    torch.testing.assert_close(result[0], values * 2)
                    self.assertIs(result[1], indices if expected == "indices" else None)

    def test_each_later_cycle_attends_its_paired_cycle_zero_topk(self):
        anchors = {slot: torch.tensor([[slot]]) for slot in range(len(self.slots))}
        attended = self._run([anchors[slot] for slot in range(len(self.slots))])

        for later_slot, cycle0_slot in self.layout.alias_pairs:
            torch.testing.assert_close(
                attended[later_slot], anchors[cycle0_slot], check_stride=False
            )

    def test_index_share_anchor_is_held_by_reference(self):
        """Every slot of an anchor group, in both cycles, reads the indexer's
        own tensor; no copy of an index_topk-wide tensor is made."""
        # Only the first loop slot runs the indexer; the rest of cycle 0 share.
        produced = [SHARED] * len(self.slots)
        anchor = torch.tensor([[7, 8]])
        produced[self.layout.first_cycle_start] = anchor

        attended = self._run(produced)

        kept = anchor.clone()
        for offset in range(1, self.layout.loop_layers):
            self.assertIs(attended[self.layout.first_cycle_start + offset], anchor)
        for later_slot, _ in self.layout.alias_pairs:
            self.assertIs(attended[later_slot], anchor)
        self.assertTrue(torch.equal(anchor, kept))

    def test_snapshots_are_released_after_the_last_cycle(self):
        """Holding them would pin one index_topk-wide tensor per loop layer
        for the rest of the forward."""
        self._run([torch.tensor([[slot]]) for slot in range(len(self.slots))])
        self.assertEqual(self.state.cycle0_topk, [None] * self.layout.loop_layers)

    def test_prelude_and_coda_keep_the_adjacent_chain(self):
        produced = [SHARED] * len(self.slots)
        prelude_anchor = torch.tensor([[1]])
        coda_anchor = torch.tensor([[2]])
        produced[0] = prelude_anchor
        produced[self.layout.first_coda_slot] = coda_anchor
        produced[self.layout.first_cycle_start] = torch.tensor([[3]])

        attended = self._run(produced)

        for slot in range(1, self.layout.first_cycle_start):
            self.assertIs(attended[slot], prelude_anchor)
        for slot in range(self.layout.first_coda_slot + 1, len(self.slots)):
            self.assertIs(attended[slot], coda_anchor)

    def test_a_cycle_zero_slot_without_topk_is_an_error(self):
        """A missing Top-K means the slot took an MHA path, which cannot feed
        the paired cycle's two cache banks."""
        produced = [SHARED] * len(self.slots)
        produced[0] = torch.tensor([[0]])
        produced[self.layout.first_cycle_start] = None
        with self.assertRaises(RuntimeError):
            self._run(produced)

    def test_an_idle_rank_carries_an_empty_selection(self):
        """An idle DP rank runs every slot for the MoE collectives, so the
        paired cycles must still find a Top-K to reuse."""
        self.batch = _ForwardBatch(idle=True)
        attended = self._run([None] * len(self.slots))

        empty = attended[self.layout.cycle_starts[1]]
        self.assertEqual(empty.shape, (0, 2048))
        self.assertEqual(empty.dtype, torch.int32)


class TestLoopRopeFusion(CustomTestCase):
    def test_mrope_is_never_fused_into_the_trtllm_backend(self):
        """With an fp8 KV cache the trtllm path would fuse RoPE into its
        quantize kernel, which rotates by the 1-D positions (image tokens and
        the text after them carry 3-axis MRoPE positions) and rejects the
        MRoPE module's bf16 cos/sin cache, failing the server at startup."""
        rope = _make_cpu_mrope()
        attention = SimpleNamespace(rotary_emb=rope, current_attention_backend="dsa")
        self.assertFalse(
            DeepseekMLAForwardMixin._fuse_rope_for_trtllm_mla(
                attention, forward_batch=None
            )
        )


class TestLoopWindowSlots(CustomTestCase):
    def test_window_slot_write_carries_the_window_sub_pool_ids(self):
        """A later-cycle slot kept in the window sub-pool writes at that
        sub-pool's ids, which the hybrid SWA pool looks up by sub-pool name;
        every other slot writes at the batch's full ids."""
        full_to_window = torch.tensor([0, 7, 5, 9])
        backend = SimpleNamespace(
            runner_ids=None,
            kv_layers=SimpleNamespace(plays=lambda layer_id, kind: layer_id == 3),
            token_to_kv_pool=SimpleNamespace(
                WINDOW_SUB_POOL=SWAKVPool.WINDOW_SUB_POOL,
                translate_loc_from_full_to_swa=lambda loc: full_to_window[loc],
            ),
        )
        loc = KVWriteLoc(torch.tensor([2, 1, 3]), physical=True)

        self.assertIs(
            kv_write_loc(backend, layer=SimpleNamespace(layer_id=0), loc=loc), loc
        )
        # Even a sliding-window layer must not be remapped by this helper
        # unless the model has paired it with a prefix bank.
        self.assertIs(
            kv_write_loc(backend, layer=SimpleNamespace(layer_id=3), loc=loc), loc
        )
        layer = SimpleNamespace(layer_id=3, loop_prefix_layer_id=0)
        write_loc = kv_write_loc(backend, layer=layer, loc=loc)
        written, window_locs, _ = unwrap_write_loc(write_loc)
        self.assertTrue(write_loc.physical)
        self.assertIs(written, loc.loc)
        self.assertEqual(window_locs[SWAKVPool.WINDOW_SUB_POOL].tolist(), [5, 7, 9])

    def test_window_is_causal_and_request_local(self):
        """Each query reads its own request's last `window` KV slots."""
        window = 4
        req_to_token = torch.tensor(
            [[10, 11, 12, 13, 14], [20, 21, 22, 23, 24]], dtype=torch.int32
        )
        positions = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
        rows = torch.tensor([0, 0, 1, 1], dtype=torch.int64)

        slots = build_window_slots(
            req_to_token=req_to_token,
            rows=rows,
            positions=positions,
            valid_rows=torch.ones(4, dtype=torch.bool),
            offsets=window_offsets(window, torch.device("cpu"), leading_in_range=True),
        )

        self.assertEqual(slots.shape, (4, window))
        # The first column is the query's own slot and in-range slots lead the
        # row (the trtllm kernel reads only the leading entries); offsets
        # before the start of the sequence are masked with -1.
        expected = torch.tensor(
            [
                [10, -1, -1, -1],
                [11, 10, -1, -1],
                [22, 21, 20, -1],
                [23, 22, 21, 20],
            ],
            dtype=slots.dtype,
        )
        torch.testing.assert_close(slots, expected)

    def test_flashmla_window_ascends_like_the_reference(self):
        """FlashMLA accumulates its softmax in index order, so the window must
        reach it in the reference implementation's ascending order; reversing
        the row changed the later-cycle attention output in the last bits."""
        req_to_token = torch.tensor([[10, 11, 12, 13, 14]], dtype=torch.int32)
        slots = build_window_slots(
            req_to_token=req_to_token,
            rows=torch.zeros(3, dtype=torch.int64),
            positions=torch.tensor([0, 2, 4], dtype=torch.int64),
            valid_rows=torch.ones(3, dtype=torch.bool),
            offsets=window_offsets(3, torch.device("cpu"), leading_in_range=False),
        )
        torch.testing.assert_close(
            slots,
            torch.tensor([[-1, -1, 10], [10, 11, 12], [12, 13, 14]], dtype=slots.dtype),
        )

    def test_window_clamps_to_the_request_table(self):
        """A position past the table must not index out of bounds."""
        req_to_token = torch.tensor([[5, 6]], dtype=torch.int32)
        slots = build_window_slots(
            req_to_token=req_to_token,
            rows=torch.zeros(1, dtype=torch.int64),
            positions=torch.tensor([7], dtype=torch.int64),
            valid_rows=torch.ones(1, dtype=torch.bool),
            offsets=window_offsets(2, torch.device("cpu"), leading_in_range=True),
        )
        self.assertTrue((slots == -1).all())

    def test_padding_rows_read_slot_zero(self):
        """A graph or DP padding row must not gather another request's KV; its
        output is dropped after the merge."""
        req_to_token = torch.tensor([[10, 11], [20, 21]], dtype=torch.int32)
        slots = build_window_slots(
            req_to_token=req_to_token,
            rows=torch.tensor([1, 1], dtype=torch.int64),
            positions=torch.tensor([1, 1], dtype=torch.int64),
            valid_rows=torch.tensor([True, False]),
            offsets=window_offsets(2, torch.device("cpu"), leading_in_range=True),
        )
        torch.testing.assert_close(
            slots, torch.tensor([[21, 20], [0, 0]], dtype=slots.dtype)
        )

    def test_window_shape_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            build_window_slots(
                req_to_token=torch.zeros((1, 4), dtype=torch.int32),
                rows=torch.zeros(2, dtype=torch.int64),
                positions=torch.zeros(1, dtype=torch.int64),
                valid_rows=torch.ones(1, dtype=torch.bool),
                offsets=window_offsets(2, torch.device("cpu"), leading_in_range=True),
            )

    def test_checkpoint_window_matches_the_kernel_granularity(self):
        """loop_swa_window is also the sparse kernel's index width, which must
        be a multiple of 2 * B_TOPK."""
        self.assertEqual(128 % SPARSE_TOPK_GRANULARITY, 0)
        self.assertEqual(2048 % SPARSE_TOPK_GRANULARITY, 0)

    def test_prefill_cp_window_covers_the_local_query_rows(self):
        """Under interleave prefill CP a rank's query holds every cp_size-th
        packed row while positions, request rows and cache locations stay
        global. Built from the global rows, the window is the first rows' and
        each later cycle attends another token's keys; each rank's window must
        be its interleaved share of the unsharded window, padding read slot 0."""
        lengths, prefixes = [5, 133, 3], [0, 2000, 7]
        rows = sum(([i] * n for i, n in enumerate(lengths)), [])
        positions = torch.tensor(
            sum((list(range(p, p + n)) for p, n in zip(prefixes, lengths)), [])
        )
        total = len(rows)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            positions=positions,
            req_pool_indices=torch.arange(3),
            extend_seq_lens=torch.tensor(lengths),
            extend_seq_lens_cpu=lengths,
            out_cache_loc=torch.arange(1, total + 1),
            input_ids=torch.zeros(total, dtype=torch.int64),
            attn_cp_metadata=None,
        )
        backend = SimpleNamespace(
            runner_ids=None,
            req_to_token_pool=SimpleNamespace(
                req_to_token=torch.arange(3 * 2200).reshape(3, 2200) + 1
            ),
            loop_window_offsets=lambda window, leading_in_range: window_offsets(
                window, torch.device("cpu"), leading_in_range=leading_in_range
            ),
            kv_layers=SimpleNamespace(plays=lambda layer_id, role: False),
        )
        layer = SimpleNamespace(layer_id=1, loop_window=128, loop_current_bank=None)

        def window(num_rows):
            return _current_bank_window(
                backend,
                layer=layer,
                forward_batch=batch,
                num_rows=num_rows,
                dtype=torch.int32,
                leading_in_range=True,
            )

        full_slots, _, full_lengths = window(total)
        for cp_size in (2, 4, 8):
            strategy = InterleaveCPStrategy(cp_size)
            logical = [len(range(r, total, cp_size)) for r in range(cp_size)]
            # As pad_logical_token_to_physical aligns an interleave shard.
            padded = -(-max(logical) // cp_size) * cp_size
            batch.attn_cp_metadata = InterleaveContextParallelMetadata(
                per_rank_actual_token=[padded] * cp_size,
                per_rank_logical_token=logical,
                max_rank_len=[padded] * cp_size,
                total_seq_lens=total,
                bs=len(lengths),
            )
            for rank in range(cp_size):
                with (
                    patch.object(
                        InterleaveCPStrategy, "cp_rank", property(lambda self: rank)
                    ),
                    patch.object(dsa_loop, "is_cp_active", lambda fb: True),
                    patch.object(
                        dsa_loop,
                        "cp_shard_position_ids",
                        lambda values, fb: strategy.shard_position_ids(values, fb),
                    ),
                ):
                    slots, valid, lengths_out = window(padded)
                local = list(range(rank, total, cp_size))
                torch.testing.assert_close(slots[: len(local)], full_slots[local])
                torch.testing.assert_close(
                    lengths_out[: len(local)], full_lengths[local]
                )
                self.assertTrue(valid[: len(local)].all())
                self.assertFalse(valid[len(local) :].any())
                self.assertTrue((slots[len(local) :] == 0).all())
        batch.attn_cp_metadata = None


class TestLoopCheckpointCoverage(CustomTestCase):
    """Missing parameters must fail loading before shared slots use them."""

    def _owner(self, draft):
        cls = (
            GlmLoopForConditionalGenerationNextN
            if draft
            else GlmLoopForConditionalGeneration
        )
        model = cls.__new__(cls)
        nn.Module.__init__(model)
        model.config = make_config()
        model.config.num_nextn_predict_layers = 1
        model.loop_layout = expand_glm_loop_config(model.config)
        model.quant_config = None
        model.num_fused_shared_experts = 0
        model.fuse_qkv_a_proj = True
        model.model = nn.Module()
        layer = nn.Module()
        layer.mlp = nn.Module()
        layer.mlp.gate = nn.Linear(2, 2, bias=False)
        layer.self_attn = nn.Module()
        layer.self_attn.o_proj = nn.Linear(2, 2, bias=False)
        layer.self_attn.fused_qkv_a_proj_with_mqa = nn.Linear(2, 4, bias=False)
        layer.self_attn.fused_qkv_a_proj_with_mqa.weight_scale = nn.Parameter(
            torch.empty(4)
        )
        if draft:
            model.model.decoder = layer
            model.model.embed_tokens = nn.Embedding(2, 2)
            model.lm_head = nn.Linear(2, 2)
            model.model.eh_proj = nn.Linear(2, 2, bias=False)
        else:
            model.model.layers = nn.ModuleList([layer])
            model.model.shared_slots = GlmLoopSharedSlots(
                model.model.layers, SimpleNamespace(alias_pairs=[])
            )
        return model

    def test_missing_owner_or_physical_draft_and_fused_shards(self):
        from sglang.srt.models.deepseek_common.deepseek_weight_loader import (
            DeepseekV2WeightLoaderMixin,
        )

        for draft in (False, True):
            model = self._owner(draft)
            prefix = f"model.language_model.layers.{PHYSICAL if draft else 0}."
            tensors = {
                "mlp.gate.weight": torch.eye(2),
                "self_attn.o_proj.weight": torch.ones(2, 2),
                "self_attn.q_a_proj.weight": torch.ones(2, 2),
                "self_attn.kv_a_proj_with_mqa.weight": torch.eye(2),
                "self_attn.q_a_proj.weight_scale": torch.tensor([1.0, 2.0]),
                "self_attn.kv_a_proj_with_mqa.weight_scale": torch.tensor([3.0, 4.0]),
            }
            if draft:
                tensors["eh_proj.weight"] = torch.eye(2)
            gates = [
                (f"loop_region_gate_1_{i}.{leaf}", torch.ones(1))
                for i in range(CYCLES)
                for leaf in ("weight", "bias")
            ]
            weights = [(prefix + k, v) for k, v in tensors.items()]
            with (
                patch.object(DeepseekV2WeightLoaderMixin, "post_load_weights"),
                patch.object(
                    Glm5NextForConditionalGeneration, "_prepare_fused_decode_layers"
                ),
            ):
                model.load_weights(gates + weights)
                layer = model.model.decoder if draft else model.model.layers[0]
                torch.testing.assert_close(
                    layer.self_attn.fused_qkv_a_proj_with_mqa.weight_scale,
                    torch.arange(1, 5).float(),
                )
                with self.assertRaisesRegex(ValueError, "GLM LoopLM.*missing"):
                    model.load_weights(gates)
                for i, (name, _) in enumerate(weights):
                    with self.subTest(draft=draft, missing=name):
                        with self.assertRaisesRegex(ValueError, "GLM LoopLM.*missing"):
                            model.load_weights(gates + weights[:i] + weights[i + 1 :])


class TestLoopDraftWeights(CustomTestCase):
    def test_draft_whole_layer_exclusions_use_checkpoint_ids(self):
        draft = object.__new__(GlmLoopForConditionalGenerationNextN)
        for prefix in ("model.layers", "model.language_model.layers"):
            for layer in (PHYSICAL, PHYSICAL - LOOP):
                with self.subTest(prefix=prefix, layer=layer):
                    config = make_config(
                        quantization_config={"ignore": [f"{prefix}.{layer}.*"]}
                    )
                    expand_glm_loop_config(config)
                    config.quantization_config = (
                        config.loop_physical_quantization_config
                    )
                    quant = SimpleNamespace(ignore=[])
                    resolved = draft._resolve_nextn_quant_config(config, quant)
                    self.assertIs(resolved, None if layer == PHYSICAL else quant)

    def test_draft_cp_uses_the_same_positions_as_decode(self):
        draft = object.__new__(GlmLoopForConditionalGenerationNextN)
        nn.Module.__init__(draft)
        embeds = torch.randn(4, 8)
        draft.model = SimpleNamespace(embed_input_ids=lambda ids, batch: embeds)
        batch = SimpleNamespace(
            input_ids=torch.arange(4),
            positions=torch.arange(4),
            mrope_positions=torch.arange(12).view(3, 4),
        )
        for enabled in (True, False):
            draft.is_mrope_enabled = enabled
            inputs, positions, extra = draft.prepare_cp_inputs(batch)
            self.assertIs(inputs, embeds)
            self.assertIs(
                positions, batch.mrope_positions if enabled else batch.positions
            )
            self.assertEqual(extra, {})

    def test_draft_loader_fuses_the_query_and_kv_down_projections(self):
        """The draft's fused q_a/kv_a projection is filled only when the shared
        GLM-5-Next loader runs with that fusion on. Without it the projection
        keeps uninitialized memory: target outputs stay correct, but the draft
        attention contributes nothing and MTP acceptance collapses."""
        config = make_config()
        layout = expand_glm_loop_config(config)
        draft = object.__new__(GlmLoopForConditionalGenerationNextN)
        nn.Module.__init__(draft)
        draft.config = config
        calls = []

        def shared_loader(model, weights, is_nextn=False):
            # The shared loader reads its fusion switch off the model instance.
            fused = getattr(model, "fuse_qkv_a_proj", False)
            calls.append((fused, [name for name, _ in weights], is_nextn))

        checkpoint = f"model.language_model.layers.{layout.physical_layers}.self_attn"
        with patch.object(
            Glm5NextForConditionalGeneration, "load_weights", shared_loader
        ):
            draft.load_weights(
                [
                    (f"{checkpoint}.q_a_proj.weight", None),
                    (f"{checkpoint}.kv_a_proj_with_mqa.weight", None),
                    ("model.language_model.layers.0.self_attn.q_a_proj.weight", None),
                ]
            )

        draft_layer = f"model.layers.{layout.effective_layers}.self_attn"
        self.assertEqual(
            calls,
            [
                (
                    True,
                    [
                        f"{draft_layer}.q_a_proj.weight",
                        f"{draft_layer}.kv_a_proj_with_mqa.weight",
                    ],
                    True,
                )
            ],
        )

    def test_draft_fused_projections_resolve_through_their_checkpoint_shards(self):
        """A MIXED_PRECISION checkpoint keys its quantization map by the q_a/kv_a
        and gate/up shards. A draft that resolves its fused projections as
        unquantized loads their FP8 bytes without the block scales: the server
        answers correctly while MTP acceptance collapses to one token."""
        config = make_config()
        mtp_layer = f"model.language_model.layers.{make_layout().physical_layers}"
        shards = (
            "self_attn.q_a_proj",
            "self_attn.kv_a_proj_with_mqa",
            "mlp.shared_experts.gate_proj",
            "mlp.shared_experts.up_proj",
        )
        quant_config = ModelOptMixedPrecisionConfig.from_config(
            {
                "quantization": {
                    "quant_algo": "MIXED_PRECISION",
                    "kv_cache_quant_algo": None,
                    "quantized_layers": {
                        f"{mtp_layer}.{shard}": {
                            "quant_algo": "FP8_PB_WO",
                            "group_size": 128,
                        }
                        for shard in shards
                    },
                },
                "packed_modules_mapping": (
                    GlmLoopForConditionalGenerationNextN.packed_modules_mapping
                ),
            }
        )
        quant_config.apply_weight_name_mapper(
            GlmLoopForConditionalGenerationNextN.get_hf_to_sglang_mapper(config)
        )
        self.assertEqual(
            [
                quant_config.resolve_quant_algo(f"model.decoder.{fused}")
                for fused in (
                    "self_attn.fused_qkv_a_proj_with_mqa",
                    "mlp.shared_experts.gate_up_proj",
                )
            ],
            ["FP8_PB_WO", "FP8_PB_WO"],
        )

    def test_draft_computes_on_the_reference_kernels(self):
        """The draft must compute like the reference: enorm/hnorm on RMSNorm (the
        JIT fused_eh_norm rounds some rows 1 ulp apart) and attention on MLA (the
        dense MHA one-shot runs a short prefill on other kernels). Either slip
        moves every draft hidden state. Other NextN drafts keep both fast paths."""
        built = []

        def model_nextn(config, quant_config, prefix="", *, fuse_eh_norm=True):
            attn = SimpleNamespace(
                loop_force_mla=False, attn_mqa=SimpleNamespace(loop_force_mla=False)
            )
            model = nn.Module()
            model.decoder = nn.Module()
            model.decoder.self_attn = attn
            built.append((fuse_eh_norm, attn))
            return model

        parallel = SimpleNamespace(pp_group=None, enable_dp_lm_head=False)
        with patch.multiple(
            deepseek_nextn,
            DeepseekModelNextN=model_nextn,
            ParallelLMHead=lambda *args, **kwargs: nn.Module(),
            LogitsProcessor=lambda *args, **kwargs: nn.Module(),
            get_parallel=lambda: parallel,
            get_num_fused_shared_experts=lambda: 0,
        ):
            draft = GlmLoopForConditionalGenerationNextN(make_config())
            DeepseekV3ForCausalLMNextN(make_config())

        # Prefill CP calls the text body directly. A subsequent decode may
        # have fewer rows, even when the previous forward aborted.
        buffer = draft.model.decoder.self_attn.loop_query_buffer

        def assemble(rows, fail=False):
            q = buffer.take(
                num_rows=rows,
                num_heads=2,
                head_dim=4,
                dtype=torch.float32,
                device=torch.device("cpu"),
            )
            if fail:
                raise ValueError("aborted")
            return q

        draft.model.forward = assemble
        self.assertEqual(draft.model(5).shape, (5, 2, 4))
        with self.assertRaisesRegex(ValueError, "aborted"):
            draft.model(3, fail=True)
        self.assertEqual(draft.model(1).shape, (1, 2, 4))
        self.assertIsNone(buffer.query)

        self.assertEqual(
            [
                (fused, attn.loop_force_mla, attn.attn_mqa.loop_force_mla)
                for fused, attn in built
            ],
            [(False, True, True), (True, False, False)],
        )


class TestLoopMlaDerivationOrder(CustomTestCase):
    def test_square_checkpoint_and_repacked_projection_share_a_refresh_pass(self):
        from unittest.mock import Mock

        from sglang.srt.models.deepseek_common import deepseek_weight_loader as loader

        # Two local heads with 128 K and V channels each, KV rank 512.
        def attention(proj):
            return SimpleNamespace(
                kv_b_proj=proj,
                qk_nope_head_dim=128,
                v_head_dim=128,
                w_kc=None,
                w_vc=None,
                w_scale=None,
            )

        original = (torch.arange(512 * 512).reshape(512, 512) % 127).to(torch.int8)
        scales = torch.arange(1, 513).float() / 512
        square = SimpleNamespace(
            weight=original,
            weight_scale=scales,
            output_size_per_partition=512,
            quant_method=None,
        )
        scheme = Mock(spec=loader.CompressedTensorsWNA16)
        scheme.dequantize_weight.return_value = torch.ones(
            512, 512, dtype=torch.bfloat16
        )
        packed = SimpleNamespace(
            quant_method=Mock(spec=loader.CompressedTensorsLinearMethod),
            scheme=scheme,
            wna16_repacked=False,
        )
        first, second = attention(packed), attention(square)
        model = object.__new__(GlmLoopForConditionalGeneration)
        nn.Module.__init__(model)
        model.encoder_only = False
        model.quant_config = SimpleNamespace()
        model.model = SimpleNamespace(
            start_layer=0,
            end_layer=2,
            layers=[SimpleNamespace(self_attn=a) for a in (first, second)],
            shared_slots=SimpleNamespace(rebind=Mock()),
        )

        def check_square(weight):
            ref = (weight.bfloat16() * scales.bfloat16()[:, None]).view(2, 256, 512)
            torch.testing.assert_close(second.w_kc, ref[:, :128])
            torch.testing.assert_close(second.w_vc, ref[:, 128:].transpose(1, 2))

        with patch.object(model, "_prepare_fused_decode_layers"):
            model.post_load_weights()
            check_square(original)
            old_k, old_v = first.w_kc, first.w_vc
            packed.wna16_repacked = True
            scheme.dequantize_weight.side_effect = AssertionError("Irreversible repack")
            updated = original.flip(0)
            square.weight = updated.t().contiguous()
            model.rebind_shared_parameters()
            check_square(updated)
            self.assertIs(first.w_kc, old_k)
            self.assertIs(first.w_vc, old_v)
            scheme.dequantize_weight.assert_called_once_with(packed)
            model.model.shared_slots.rebind.assert_called_once_with()
            first.w_kc = None
            with self.assertRaisesRegex(RuntimeError, "Repacked WNA16"):
                model.rebind_shared_parameters()

    def test_live_updates_rejected_before_a_partial_bucket_writes(self):
        """In-place updates cannot restore the owner snapshot or replace all gates."""
        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            _unsupported_derived_weight_cache_error,
        )

        model = object.__new__(GlmLoopForConditionalGeneration)
        nn.Module.__init__(model)
        model.loop_layout = resolve_glm_loop_layout(make_config())
        for from_disk in (False, True):
            self.assertIn(
                "LoopLM",
                _unsupported_derived_weight_cache_error(model, from_disk=from_disk)
                or "",
            )

    def test_streaming_loader_rederives_only_checkpoint_owners(self):
        """A shifted coda and an MTP key must not make an alias derive MLA weights."""
        model = object.__new__(GlmLoopForConditionalGeneration)
        nn.Module.__init__(model)
        model.loop_layout = resolve_glm_loop_layout(make_config())
        model._mla_weight_names = None
        model.model = SimpleNamespace(
            shared_slots=SimpleNamespace(
                snapshot_sources=lambda: None, rebind=lambda: None
            )
        )
        gates = [
            (f"model.loop_damp_gates.{i}.{field}", torch.ones(1))
            for i in range(2)
            for field in ("weight", "bias")
        ]
        with patch.object(
            Glm5NextForConditionalGeneration,
            "load_weights",
            lambda self, weights, is_nextn: list(weights),
        ):
            model.load_weights(
                iter(
                    gates
                    + [
                        (f"model.layers.{i}.self_attn.kv_b_proj.weight", torch.ones(1))
                        for i in (3, 7, 9)
                    ]
                )
            )
        self.assertEqual(
            set(model._mla_weight_names or ()),
            {
                "model.layers.3.self_attn.kv_b_proj.weight",
                "model.layers.11.self_attn.kv_b_proj.weight",
            },
        )

        model.quant_config = None
        model.rebind_shared_parameters()

        # A caller outside the server update API must fail before pulling
        # even the first tensor from a second, potentially partial stream.
        def unexpected_bucket():
            self.fail("Read a live weight before rejecting an online update")
            yield

        with self.assertRaisesRegex(RuntimeError, "online weight updates"):
            model.load_weights(unexpected_bucket())

    def test_mla_tensors_are_rederived_after_the_quantization_postprocess(self):
        """The loader requantizes block-FP8 kv_b_proj to DeepGEMM's UE8M0 scales
        after load_weights, which moves the weight by about one part in forty.
        MLA tensors derived only during loading therefore absorb a weight the
        attention no longer multiplies by, and the later-cycle slots then share
        that stale pair, so the derivation must run again before the slots are
        rebound."""
        model = object.__new__(GlmLoopForConditionalGeneration)
        nn.Module.__init__(model)
        model._mla_weight_names = None
        model.quant_config = SimpleNamespace(get_name=lambda: "fp8")
        order = []

        shared_slots = SimpleNamespace(rebind=lambda: order.append("rebind"))
        model.model = SimpleNamespace(shared_slots=shared_slots)

        def record_derivation(
            self, is_nextn=False, weight_names=None, *, after_quantization=False
        ):
            order.append(("derive", tuple(weight_names or ()), after_quantization))

        with patch.object(
            Glm5NextForConditionalGeneration, "post_load_weights", record_derivation
        ):
            names = ["model.layers.0.self_attn.kv_b_proj.weight"]
            model.post_load_weights(weight_names=names)
            model.rebind_shared_parameters()

        self.assertEqual(
            order,
            [
                ("derive", tuple(names), False),
                ("derive", tuple(names), True),
                "rebind",
            ],
        )

    def test_an_unquantized_checkpoint_derives_once(self):
        """Without a quant config nothing requantizes kv_b_proj, so the extra
        derivation pass would be pure startup cost."""
        model = object.__new__(GlmLoopForConditionalGeneration)
        nn.Module.__init__(model)
        model._mla_weight_names = None
        model.quant_config = None
        order = []
        model.model = SimpleNamespace(
            shared_slots=SimpleNamespace(rebind=lambda: order.append("rebind"))
        )

        def record_derivation(self, is_nextn=False, weight_names=None):
            order.append("derive")

        with patch.object(
            Glm5NextForConditionalGeneration, "post_load_weights", record_derivation
        ):
            model.post_load_weights(weight_names=[])
            model.rebind_shared_parameters()

        self.assertEqual(order, ["derive", "rebind"])


class TestGlmLoopExclusionExpansion(CustomTestCase):
    """Guards for the physical-layer -> effective-slot rewrite.

    Two hazards a code review raised and this suite now pins: the rewrite leaves
    ``re:`` selectors untouched, and effective slot ids overlap the MTP block's
    physical id, which the draft's own quant-config mapper later rewrites.
    """

    def setUp(self):
        self.layout = resolve_glm_loop_layout(
            SimpleNamespace(
                architectures=[GLM_LOOP_ARCHITECTURE],
                loop_prelude_layers=26,
                loop_layers=28,
                loop_cycles=2,
                loop_coda_layers=24,
                num_hidden_layers=78,
            )
        )

    def test_loop_layer_expands_to_every_alias_slot(self):
        self.assertEqual(
            _expand_exclusion_name("model.layers.26.self_attn.o_proj", self.layout),
            ["model.layers.26.self_attn.o_proj", "model.layers.54.self_attn.o_proj"],
        )
        self.assertEqual(
            _expand_exclusion_name("model.layers.50.self_attn.o_proj", self.layout),
            ["model.layers.50.self_attn.o_proj", "model.layers.78.self_attn.o_proj"],
        )

    def test_prelude_coda_and_mtp_ids_keep_their_meaning(self):
        self.assertEqual(
            _expand_exclusion_name("model.layers.10.mlp.gate", self.layout),
            ["model.layers.10.mlp.gate"],
        )
        self.assertEqual(
            _expand_exclusion_name("model.layers.77.self_attn.q_a_proj", self.layout),
            ["model.layers.105.self_attn.q_a_proj"],
        )
        self.assertEqual(
            _expand_exclusion_name("model.layers.78.self_attn.q_a_proj", self.layout),
            [],
        )

    def test_target_ignores_mtp_only_selectors_at_an_alias_id(self):
        # Physical 50 and the MTP layer can carry different exclusions.
        self.assertIn(
            "model.layers.78.self_attn.kv_b_proj",
            _expand_exclusion_name("model.layers.50.self_attn.kv_b_proj", self.layout),
        )
        self.assertEqual(
            _expand_exclusion_name(
                "model.layers.78.mlp.shared_experts.up_proj", self.layout
            ),
            [],
        )

    def test_layer_id_regex_selector_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "cannot expand the pattern selector"):
            _expand_exclusion_name("re:.*model\\.layers\\.54.*", self.layout)

    def test_layer_free_regex_selector_passes_through(self):
        self.assertEqual(
            _expand_exclusion_name("re:^lm_head$", self.layout), ["re:^lm_head$"]
        )


class TestChannelwiseDequantKvBLayout(CustomTestCase):
    """The kv_b_proj dequant must orient by the module, not by the scale count."""

    def test_fp8_rebind_preserves_mla_axes_without_sail(self):
        """After quantization a local projection arrives as [input, output]."""
        from sglang.srt.models.deepseek_common import deepseek_weight_loader as loader

        for in_dim in (4, 6):
            raw = torch.arange(6 * in_dim).view(6, in_dim).to(torch.float8_e4m3fn)
            for scale in (torch.arange(1, 7).float(), torch.tensor([0.5])):
                proj = SimpleNamespace(
                    weight=raw.t().contiguous(),
                    weight_scale=scale,
                    quant_method=None,
                    output_size_per_partition=6,
                )
                attn = SimpleNamespace(
                    kv_b_proj=proj,
                    qk_nope_head_dim=2,
                    v_head_dim=1,
                    w_kc=None,
                    w_vc=None,
                    w_scale=None,
                )
                owner = SimpleNamespace(
                    quant_config=None,
                    model=SimpleNamespace(
                        layers=[SimpleNamespace(self_attn=attn)],
                        start_layer=0,
                        end_layer=1,
                    ),
                )
                with patch.object(loader, "_is_sail", False):
                    loader.DeepseekV2WeightLoaderMixin.post_load_weights(
                        owner, after_quantization=True
                    )
                expected, scale_ref = loader.channel_quant_to_tensor_quant(raw, scale)
                expected = expected.float().view(2, 3, in_dim)
                torch.testing.assert_close(attn.w_kc.float(), expected[:, :2])
                torch.testing.assert_close(
                    attn.w_vc.float(), expected[:, 2:].transpose(1, 2)
                )
                torch.testing.assert_close(attn.w_scale, scale_ref)

    def test_tp_shard_absorbs_local_channels_for_fp8_and_int8(self):
        """Only the local six output channels should be split across two heads."""
        from sglang.srt.models.deepseek_common import deepseek_weight_loader as loader

        # Use only exactly representable E4M3 and INT8 inputs.
        raw = torch.arange(-12, 12).reshape(6, 4)
        scales = torch.arange(1, 7).float()
        expected = (raw * scales[:, None]).bfloat16().reshape(2, 3, 4)
        for dtype in (torch.int8, torch.float8_e4m3fn):
            with self.subTest(dtype=dtype), patch.object(loader, "_is_sail", True):
                proj = SimpleNamespace(
                    weight=raw.to(dtype),
                    weight_scale=scales,
                    quant_method=None,
                    output_size=24,
                    output_size_per_partition=6,
                )
                attn = SimpleNamespace(
                    kv_b_proj=proj,
                    qk_nope_head_dim=2,
                    v_head_dim=1,
                    w_kc=None,
                    w_vc=None,
                    w_scale=None,
                )
                owner = SimpleNamespace(
                    quant_config=None,
                    model=SimpleNamespace(
                        layers=[SimpleNamespace(self_attn=attn)],
                        start_layer=0,
                        end_layer=1,
                    ),
                )
                loader.DeepseekV2WeightLoaderMixin.post_load_weights(owner)
                torch.testing.assert_close(attn.w_kc, expected[:, :2])
                torch.testing.assert_close(attn.w_vc, expected[:, 2:].transpose(1, 2))

    def test_checkpoint_layout_is_returned_unchanged(self):
        w = torch.arange(24, dtype=torch.float32).reshape(8, 3)
        out = _channelwise_dequant_kv_b(w, torch.ones(8, 1), "t", out_features=8)
        self.assertEqual(tuple(out.shape), (8, 3))
        self.assertTrue(torch.equal(out.to(torch.float32), w))

    def test_transposed_shard_is_rotated_back(self):
        w = torch.arange(24, dtype=torch.float32).reshape(3, 8)
        scale = torch.full((8,), 2.0)
        out = _channelwise_dequant_kv_b(w, scale, "t", out_features=8)
        self.assertEqual(tuple(out.shape), (8, 3))
        self.assertTrue(
            torch.allclose(out.to(torch.float32), (w * scale.view(1, 8)).t())
        )

    def test_scalar_scale_with_module_signal_transposes(self):
        w = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        out = _channelwise_dequant_kv_b(w, torch.tensor([0.5]), "t", out_features=4)
        self.assertEqual(tuple(out.shape), (4, 3))
        self.assertTrue(torch.allclose(out.to(torch.float32), (w * 0.5).t()))

    def test_square_shard_refuses_to_guess(self):
        w = torch.eye(4)
        with self.assertRaisesRegex(RuntimeError, "square weight"):
            _channelwise_dequant_kv_b(w, torch.ones(4), "t")
        with self.assertRaisesRegex(RuntimeError, "square weight"):
            _channelwise_dequant_kv_b(w, torch.ones(4), "t", out_features=4)

    def test_unmatched_module_signal_raises(self):
        with self.assertRaisesRegex(RuntimeError, "matches neither axis"):
            _channelwise_dequant_kv_b(
                torch.zeros(6, 3), torch.ones(6), "t", out_features=9
            )

    def test_scale_count_fallback_still_works(self):
        with self.assertRaisesRegex(RuntimeError, "no axis matching"):
            _channelwise_dequant_kv_b(torch.zeros(3, 6), torch.ones(9), "t")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
