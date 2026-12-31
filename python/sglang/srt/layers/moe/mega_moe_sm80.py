# SPDX-License-Identifier: Apache-2.0
"""PPU SM80 INT8 MegaMoE forward path and expert-weight preparation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

if TYPE_CHECKING:
    from deep_gemm import SymmBuffer


SM80_INT8_MMA_TYPE = "int8xint8"


def require_sm80_int8_mega_moe_apis() -> None:
    try:
        import deep_gemm
    except ImportError as exc:
        raise ValueError(
            "--moe-a2a-backend megamoe on PPU SM80 requires the PPU DeepGEMM build"
        ) from exc

    required_apis = (
        "get_symm_buffer_for_mega_moe",
        "mega_moe_pre_dispatch",
        "int8_int8_mega_moe",
        "transform_weights_for_mega_moe",
    )
    missing = [name for name in required_apis if not hasattr(deep_gemm, name)]
    if missing:
        raise ValueError(
            "--moe-a2a-backend megamoe on PPU SM80 requires the INT8 DeepGEMM "
            "entry points; missing: " + ", ".join(missing)
        )


def run_sm80_mega_routed(
    experts,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    buf: SymmBuffer,
    num_tokens: int,
    *,
    hidden_size: int,
    activation: str,
    activation_clamp: Optional[float] = None,
    activation_alpha: Optional[float] = None,
) -> torch.Tensor:
    import deep_gemm

    deep_gemm.mega_moe_pre_dispatch(
        hidden_states.contiguous(),
        topk_ids.contiguous(),
        topk_weights.contiguous(),
        buf.x,
        buf.x_sf,
        buf.topk_idx,
        buf.topk_weights,
        num_tokens=num_tokens,
        group_size=0,
        mma_type=SM80_INT8_MMA_TYPE,
    )
    y = torch.empty(
        (num_tokens, hidden_size),
        dtype=torch.bfloat16,
        device=hidden_states.device,
    )
    activation_kwargs = (
        {} if activation_alpha is None else {"activation_alpha": activation_alpha}
    )
    deep_gemm.int8_int8_mega_moe(
        y,
        (experts.w13_weight, experts.w13_weight_scale),
        (experts.w2_weight, experts.w2_weight_scale),
        buf,
        activation=activation,
        activation_clamp=activation_clamp,
        fast_math=True,
        **activation_kwargs,
    )
    return y


def build_sm80_mega_moe_experts_weights(experts) -> None:
    if getattr(experts, "_mega_moe_weights_built", False):
        return

    from deep_gemm import transform_weights_for_mega_moe

    l1, l2 = transform_weights_for_mega_moe(
        (experts.w13_weight.data, experts.w13_weight_scale.data.squeeze(-1)),
        (experts.w2_weight.data, experts.w2_weight_scale.data.squeeze(-1)),
    )
    # Keep the packed weights and 2D kernel scales in registered parameters.
    # This in-place packing does not support online checkpoint reloads.
    experts.w13_weight.data = l1[0]
    experts.w13_weight_scale.data = l1[1]
    experts.w2_weight.data = l2[0]
    experts.w2_weight_scale.data = l2[1]
    experts._weight_export_error = (
        "PPU SM80 INT8 MegaMoE uses packed expert weights that cannot be exported."
    )
    experts._derived_weight_cache_error = (
        "Online weight updates are not supported with packed PPU SM80 INT8 "
        "MegaMoE expert weights."
    )
    experts._mega_moe_mma_type = SM80_INT8_MMA_TYPE
    experts._mega_moe_weights_built = True


class Sm80Int8ExpertCheckpointValidator:
    """Track raw checkpoint shards required by each local physical expert."""

    def __init__(self, modules):
        from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
        from sglang.srt.layers.quantization.w8a8_int8 import W8A8Int8MoEMethod
        from sglang.srt.runtime_context import get_exec

        self.layers = {}
        self.shards = {}
        self.required = {}
        self.local_ids = {}
        self.weight_shapes = {}
        leaves = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")
        seen_parameters = set()
        for prefix, layer in modules:
            method = getattr(layer, "quant_method", None)
            if (
                not isinstance(method, W8A8Int8MoEMethod)
                or not method.use_sm80_mega_moe
            ):
                continue
            if layer._mega_moe_weights_built:
                raise ValueError(
                    "Online weight updates cannot load packed INT8 MegaMoE experts."
                )
            # GLM LoopLM exposes later cycles as distinct modules over the
            # cycle-0 Parameters. Only their owner has checkpoint keys and
            # runs the quantization postprocess. Never fold a partial tie.
            parameters = tuple(id(getattr(layer, leaf)) for leaf in leaves)
            if getattr(layer, "quantized_parameters_are_shared", False) is True:
                if parameters in seen_parameters:
                    continue
                raise ValueError(
                    f"INT8 MegaMoE shared experts at {prefix} have no matching "
                    "owner for all weights and scales."
                )
            seen_parameters.add(parameters)
            self.layers[prefix] = layer
            layer.w13_weight._sm80_int8_checkpoint_validated = False
            metadata = (
                get_global_expert_location_metadata()
                if layer.uses_expert_location
                else None
            )
            for leaf in leaves:
                name = f"{prefix}.{leaf}"
                param = getattr(layer, leaf)
                require_global = getattr(param, "_sglang_require_global_experts", False)
                ids = {}
                if metadata is not None:
                    num_logical_experts = metadata.num_logical_experts
                elif layer.is_draft:
                    # A draft layer allocates EPLB redundant slots but never
                    # remaps expert locations, so the checkpoint only supplies
                    # the routed experts and the replica slots stay empty.
                    num_logical_experts = (
                        layer.num_global_routed_experts
                        - get_exec().moe.ep_num_redundant_experts
                    )
                else:
                    num_logical_experts = layer.num_global_routed_experts
                for logical in range(num_logical_experts):
                    physical_ids = (
                        metadata.logical_to_all_physical(
                            layer.layer_id, logical, require_global
                        )
                        if metadata is not None
                        else [logical]
                    )
                    local = (
                        physical_ids
                        if require_global
                        else [
                            layer._map_global_expert_id_to_local_expert_id(i)
                            for i in physical_ids
                        ]
                    )
                    ids[logical] = tuple(i for i in local if 0 <= i < param.shape[0])
                shards = ("w1", "w3") if leaf.startswith("w13_") else ("w2",)
                # Only slots a logical expert maps to can be filled from the
                # checkpoint. A draft layer allocates redundant expert slots
                # but never remaps expert locations, so those slots have no
                # checkpoint source and must not be required here.
                reachable = {i for local in ids.values() for i in local}
                self.required[name] = {
                    (i, shard) for i in reachable for shard in shards
                }
                self.shards[name] = set()
                self.local_ids[name] = ids
                weight = (
                    layer.w13_weight if leaf.startswith("w13_") else layer.w2_weight
                )
                shape = tuple(weight.shape[1:])
                self.weight_shapes[name] = (
                    (shape[0] // 2, shape[1]) if len(shards) == 2 else shape
                )

    def validate(self, name, tensor, expert_id, shard_id):
        if name not in self.shards:
            return tensor
        tensor = validate_sm80_int8_expert_tensor(
            name, tensor, self.weight_shapes[name], is_scale=name.endswith("_scale")
        )
        for local in self.local_ids[name].get(expert_id, ()):
            self.shards[name].add((local, shard_id))
        return tensor

    def finish(self):
        """Called only after every asynchronous expert loader has succeeded."""
        for name, required in self.required.items():
            missing = required - self.shards[name]
            if missing:
                raise ValueError(
                    f"PPU SM80 INT8 MegaMoE checkpoint is missing expert shards "
                    f"for {name}: loaded {len(required) - len(missing)} of {len(required)}."
                )
        for layer in self.layers.values():
            layer.w13_weight._sm80_int8_checkpoint_validated = True


def validate_sm80_int8_expert_tensor(
    name: str, tensor: torch.Tensor, weight_shape: tuple[int, int], *, is_scale: bool
) -> torch.Tensor:
    """Validate a checkpoint shard before the fused loader can cast or slice it."""
    if is_scale:
        channels = weight_shape[0]
        if tensor.is_floating_point():
            if tensor.shape == (channels,):
                return tensor.unsqueeze(-1)
            if tensor.shape == (channels, 1):
                return tensor
        expected = f"a floating-point channel scale of shape ({channels}, 1)"
    else:
        if tensor.dtype == torch.int8 and tensor.shape == weight_shape:
            return tensor
        expected = f"an INT8 weight of shape {weight_shape}"
    raise ValueError(
        f"PPU SM80 INT8 MegaMoE expected {name} to be {expected}, "
        f"got {tensor.dtype} with shape {tuple(tensor.shape)}."
    )
