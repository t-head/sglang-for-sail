"""MXFP4 knowledge that only SAIL needs.

``layers/quantization/mxfp4.py`` describes the checkpoint format and is shared
with the NVIDIA backends. The pieces that depend on SAIL's DeepGEMM build live
here instead: the dense FP4xFF4 linear method, the MoE precision guards and the
E8M0 scale preprocessing. The shared module imports them on the SAIL path only,
so neither the vendor entrypoint nor the platform guards have to appear in a
file every platform loads.

The MXFP4 precision guards are shared with ``arg_groups/platform_hook``: the hook checks
the argument combination before the runtime flags exist, while
``Mxfp4MoEMethod`` reads the precision opt-ins and applies that same check plus the
hardware requirements, because the quant method can also be built on its own.
"""

from typing import List, Optional, Tuple

import torch
from torch.nn.parameter import Parameter

from sglang.srt.environ import envs
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.moe.utils import (
    MoeA2ABackend,
    MoeRunnerBackend,
    get_moe_a2a_backend,
    get_moe_runner_backend,
)
from sglang.srt.layers.parameter import GroupQuantScaleParameter, ModelWeightParameter
from sglang.srt.layers.quantization.base_config import LinearMethodBase
from sglang.srt.runtime_context import get_exec
from sglang.srt.utils import get_device_sm, is_sail

_is_sail = is_sail()


def preprocess_sail_mxfp4_scales(scales: torch.Tensor) -> torch.Tensor:
    from deep_gemm import preprocess_mxfp4_scales

    return preprocess_mxfp4_scales(scales)


def process_mxfp4_w4a8_weights(layer, *, with_bias: bool) -> None:
    from deep_gemm import PreprocessMode, preprocess_weights_and_scales

    if with_bias:
        raise ValueError("SAIL MXFP4 W4A8 requires bias-free experts.")
    down_k_pad = -(layer.w2_weight.shape[-1] * 2) % 128
    if down_k_pad:
        layer.w2_weight.data = torch.nn.functional.pad(
            layer.w2_weight.data, (0, down_k_pad // 2)
        )
        layer.w2_weight_scale.data = torch.nn.functional.pad(
            layer.w2_weight_scale.data, (0, down_k_pad // 32), value=127
        )

    inv_scales = []
    for name in ("w13_weight", "w2_weight"):
        weight = getattr(layer, name)
        scale = getattr(layer, f"{name}_scale")
        weight.data, scale.data, inv_scale = preprocess_weights_and_scales(
            PreprocessMode.W4A8_MXFP4_MMA, False, weight.data, scale.data
        )
        inv_scales.append(inv_scale)
    layer.w4a8_inv_scales = tuple(inv_scales)


def mega_moe_precision() -> str:
    """Select SAIL MegaMoE precision using the framework's internal labels."""
    w4a8 = envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A8.get()
    w4a16 = (
        envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16.get()
        or envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16_MMA.get()
    )
    if w4a8 and w4a16:
        raise ValueError("SAIL MegaMoE W4A8 and W4A16 are mutually exclusive.")
    return "fp8xmxfp4" if w4a8 else "bf16xmxfp4" if w4a16 else "mxf4xmxf4"


def validate_mega_moe_eplb(mma_type: str, enable_eplb: bool) -> None:
    if mma_type == "fp8xmxfp4" and enable_eplb:
        raise ValueError(
            "SAIL W4A8 MegaMoE does not support --enable-eplb: inverse scales "
            "are bank-local and cannot follow mixed-source expert migration."
        )


def _raw_mxfp4_scales(scales: torch.Tensor) -> torch.Tensor:
    """Normalize raw E8M0 bytes or FP32 multipliers from mixed FP8 checkpoints."""
    if scales.dtype == torch.uint8:
        return scales.contiguous()
    if scales.dtype == getattr(torch, "float8_e8m0fnu", None):
        return scales.view(torch.uint8).contiguous()
    if scales.dtype != torch.float32:
        raise ValueError("SAIL MegaMoE requires raw E8M0 or FP32 MXFP4 scales.")
    exponents = scales.contiguous().view(torch.int32).bitwise_right_shift(23)
    restored = torch.ldexp(torch.ones_like(scales), exponents - 127)
    if not torch.equal(scales, restored) or not bool((exponents < 255).all()):
        raise ValueError("SAIL MegaMoE MXFP4 scales must be finite E8M0 powers of two.")
    return exponents.to(torch.uint8)


def process_mega_moe_weights(
    layer,
    *,
    mma_type: str,
    with_bias: bool,
    scale_names: Tuple[str, str] = ("w13_weight_scale", "w2_weight_scale"),
) -> None:
    """Build SAIL MegaMoE weights before regular scale preprocessing."""
    if mma_type == "fp8xmxfp4":
        validate_mega_moe_eplb(mma_type, get_exec().moe.enable_eplb)
    if getattr(layer, "_mega_moe_weights_built", False):
        return
    if with_bias:
        raise ValueError("SAIL MegaMoE does not support expert bias")
    import deep_gemm

    transform = getattr(
        deep_gemm,
        {
            "mxf4xmxf4": "transform_weights_for_mega_moe",
            "fp8xmxfp4": "transform_weights_for_w4a8_mega_moe",
            "bf16xmxfp4": "transform_weights_for_w4a16_mega_moe",
        }[mma_type],
    )
    w13_scale, w2_scale = (getattr(layer, name) for name in scale_names)
    l1_pair, l2_pair = transform(
        (layer.w13_weight.data.view(torch.uint8), _raw_mxfp4_scales(w13_scale.data)),
        (layer.w2_weight.data.view(torch.uint8), _raw_mxfp4_scales(w2_scale.data)),
    )
    layer.mega_l1_weights = l1_pair
    layer.mega_l2_weights = l2_pair
    layer.w13_weight.data = l1_pair[0]
    w13_scale.data = l1_pair[1]
    layer.w2_weight.data = l2_pair[0]
    w2_scale.data = l2_pair[1]
    layer._mega_moe_mma_type = mma_type
    layer._mega_moe_weights_localized = True
    layer._mega_moe_weights_built = True
    layer._mxfp4_backend = "deep_gemm"
    torch.cuda.empty_cache()


def _uses_deepgemm(backend) -> bool:
    """Accept either the resolved enum or the raw server argument."""
    if isinstance(backend, str):
        return backend == "deep_gemm"
    return backend is not None and backend.is_deep_gemm()


def _is_none_or_deepep(backend) -> bool:
    if isinstance(backend, str):
        return backend in ("none", "deepep")
    return backend is None or backend.is_none() or backend.is_deepep()


def validate_mxfp4_modes(
    valu_enabled: bool,
    mma_enabled: bool,
    *,
    w4a8_enabled: bool = False,
    runner_backend=None,
    a2a_backend=None,
    check_hardware: bool = True,
) -> None:
    """Validate optional W4A8 and W4A16 MoE modes on SAIL.

    The platform hook supplies startup arguments and skips hardware checks.
    A standalone quant method uses the resolved backends and checks hardware.
    """
    if not (w4a8_enabled or valu_enabled or mma_enabled):
        return
    if w4a8_enabled and (valu_enabled or mma_enabled):
        raise ValueError("SAIL MXFP4 W4A8 and W4A16 modes are mutually exclusive.")

    backend = get_moe_a2a_backend() if a2a_backend is None else a2a_backend
    if backend in ("megamoe", MoeA2ABackend.MEGAMOE):
        return
    if valu_enabled and mma_enabled:
        raise ValueError("SAIL MXFP4 W4A16 VALU and MMA modes are mutually exclusive.")
    mode = "W4A8" if w4a8_enabled else "W4A16"
    if check_hardware and (w4a8_enabled or mma_enabled) and get_device_sm() < 89:
        hardware_mode = mode if w4a8_enabled else "W4A16 MMA"
        raise ValueError(f"SAIL MXFP4 {hardware_mode} requires SM89+.")

    runner = get_moe_runner_backend() if runner_backend is None else runner_backend
    uses_deepgemm = _uses_deepgemm(runner)
    if w4a8_enabled and runner in ("auto", MoeRunnerBackend.AUTO):
        uses_deepgemm = (
            backend in ("deepep", MoeA2ABackend.DEEPEP)
            or envs.SGLANG_SAIL_DEEPGEMM_MOE.get()
        )
    if not uses_deepgemm:
        raise ValueError(f"SAIL MXFP4 {mode} requires --moe-runner-backend deep_gemm.")
    if not _is_none_or_deepep(backend):
        raise ValueError(
            f"SAIL MXFP4 {mode} only supports --moe-a2a-backend none or deepep."
        )
    if check_hardware and not deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM:
        raise RuntimeError(
            f"SAIL MXFP4 {mode} requires an available DeepGEMM; check the "
            "dependencies and SGLANG_ENABLE_JIT_DEEPGEMM."
        )


def resolved_mxfp4_modes(
    *, runner_backend=None, a2a_backend=None, check_hardware: bool = True
) -> Tuple[bool, bool, bool]:
    w4a8_enabled = envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A8.get()
    valu_enabled = envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16.get()
    mma_enabled = envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16_MMA.get()
    validate_mxfp4_modes(
        valu_enabled,
        mma_enabled,
        w4a8_enabled=w4a8_enabled,
        runner_backend=runner_backend,
        a2a_backend=a2a_backend,
        check_hardware=check_hardware,
    )
    return w4a8_enabled, valu_enabled, mma_enabled


def deepgemm_moe_runner_backend_enabled() -> bool:
    """Only select SAIL FP4xFP4; the NVIDIA W4A8 backend is left unchanged."""
    moe_runner_backend = get_moe_runner_backend()
    sm_supported = get_device_sm() >= 89
    if moe_runner_backend.is_deep_gemm():
        if not (sm_supported and deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM):
            raise RuntimeError(
                "SAIL MXFP4 MoE requires SM89+ and an available DeepGEMM."
            )
        return True
    if not (moe_runner_backend.is_auto() and sm_supported):
        return False

    # Which layers the DeepGEMM engines take -- the DeepEP-family rule and the
    # opt-in one -- is their own knowledge. Imported here rather than at module
    # scope so the argument hook, which imports this module to validate the
    # MXFP4 flags, stays off the engine path.
    from sglang.srt.hardware_backend.sail.moe.deepgemm_moe import (
        deepgemm_moe_selected_for_a2a,
        deepgemm_moe_selected_for_auto,
    )

    return deepgemm_moe_selected_for_a2a() or deepgemm_moe_selected_for_auto()


class Mxfp4LinearMethod(LinearMethodBase):
    def __init__(
        self,
        prefix: str,
    ):
        if not (
            _is_sail and get_device_sm() >= 89 and deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
        ):
            raise RuntimeError(
                "SAIL MXFP4 dense requires SM89+ and an available DeepGEMM."
            )
        self.prefix = prefix

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        weight_loader = extra_weight_attrs.get("weight_loader")
        self.logical_widths = output_partition_sizes
        weight_dtype = torch.uint8
        scale_dtype = torch.uint8
        mxfp4_block = 32
        extra_weight_attrs.update({"quant_method": "group"})

        if input_size_per_partition % mxfp4_block != 0:
            raise ValueError(
                f"Weight input_size_per_partition = {input_size_per_partition} is not divisible by {mxfp4_block}."
            )

        weight = ModelWeightParameter(
            data=torch.empty(
                sum(output_partition_sizes),
                input_size_per_partition // 2,
                dtype=weight_dtype,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight", weight)

        weight_scale = GroupQuantScaleParameter(
            data=torch.empty(
                sum(output_partition_sizes),
                input_size_per_partition // mxfp4_block,
                dtype=scale_dtype,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight_scale", weight_scale)

    def process_weights_after_loading(self, layer):
        layer.weight = Parameter(layer.weight.t(), requires_grad=False)

        weight_scale = layer.weight_scale
        processed_scale = preprocess_sail_mxfp4_scales(weight_scale)
        layer.weight_scale = Parameter(processed_scale, requires_grad=False)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ):
        from sglang.kernels.ops.quantization.sail_mxfp4 import downcast_to_mxfp4
        from sglang.srt.hardware_backend.sail.deep_gemm.sail_fused_deepgemm_ops import (
            gemm_nt_f4f4bf16,
        )

        output_shape = (*x.shape[:-1], layer.weight.shape[1])
        x_flat = x.reshape(-1, x.shape[-1])
        if x_flat.shape[0] == 0:
            return torch.empty(output_shape, dtype=x.dtype, device=x.device)
        if bias is not None:
            bias = bias.to(torch.float32)
        x_q, x_scale = downcast_to_mxfp4(x_flat, axis=1)
        out = torch.empty(
            (x_q.shape[0], layer.weight.shape[1]),
            dtype=torch.bfloat16,
            device=x_q.device,
        )
        gemm_nt_f4f4bf16(x_q, x_scale, layer.weight.t(), layer.weight_scale, bias, out)
        return out.to(x.dtype).reshape(output_shape)
