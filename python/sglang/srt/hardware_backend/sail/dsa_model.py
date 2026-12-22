"""SAIL-specific precision handling for DSA models."""

import copy
import logging

logger = logging.getLogger(__name__)


def resolve_nextn_quant_config(config, quant_config, ignored, mapper):
    """Honor whole-block exclusions and remap the draft's per-module names."""
    if quant_config is None:
        return None
    layer_id = config.num_hidden_layers
    whole_layer_patterns = {
        f"model.layers.{layer_id}.*",
        f"model.language_model.layers.{layer_id}.*",
        "model.decoder.*",
    }
    # The loader may already have mapped the checkpoint's exclusions.
    effective_ignore = getattr(quant_config, "ignore", None) or []
    if whole_layer_patterns.intersection([*ignored, *effective_ignore]):
        logger.warning(
            "GLM5 NextN layer %s is checkpoint-declared unquantized; "
            "using BF16 draft modules",
            layer_id,
        )
        return None
    if not effective_ignore:
        return quant_config
    remapped_ignore = mapper.apply_list(effective_ignore)
    if remapped_ignore == effective_ignore:
        return quant_config
    # The target and draft can share a configuration object.
    remapped = copy.deepcopy(quant_config)
    remapped.ignore = remapped_ignore
    if hasattr(remapped, "quant_description"):
        remapped.quant_description["ignore"] = remapped_ignore
    return remapped


def shared_fp8_block_size(shared_experts):
    """Channelwise projections carry no block metadata and must agree."""
    from sglang.srt.layers.quantization.w8a8_fp8 import W8A8Fp8LinearMethod

    gate = shared_experts.gate_up_proj.quant_method
    down = shared_experts.down_proj.quant_method
    gate_channelwise = isinstance(gate, W8A8Fp8LinearMethod)
    if gate_channelwise != isinstance(down, W8A8Fp8LinearMethod):
        raise ValueError(
            "SAIL channelwise FP8 shared experts require both "
            "gate/up and down projections to use W8A8Fp8LinearMethod."
        )
    if gate_channelwise:
        return None
    assert gate.quant_config.weight_block_size == down.quant_config.weight_block_size
    return gate.quant_config.weight_block_size
