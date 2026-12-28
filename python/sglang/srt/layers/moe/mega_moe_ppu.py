# SPDX-License-Identifier: Apache-2.0
"""PPU Mega-MoE backend built on DeepGEMM PPU1.7 kernels.

Blockwise FP8 x FP8 (K128), native MXFP4 x MXFP4 (``fp4xfp4``, W4A4) and MXFP8 x MXFP4
(``fp8xfp4``, W4A8) are supported. The quant layer picks the family and packs
the expert weights accordingly; ``SGLANG_SAIL_DEEPGEMM_MXFP4_W4A8`` selects
W4A8, and unset selects the native W4A4 kernel. The workspace's ``mma_type``
always mirrors the packed weights.
"""

from __future__ import annotations

import inspect
import os
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from typing import Optional

import torch

_EP16_LIVE = os.getenv("DG_EP16_LIVE") == "1"
_EP32_LIVE = os.getenv("DG_EP32_LIVE") == "1"
_EP64_LIVE = os.getenv("DG_EP64_LIVE") == "1"
_warmup_barrier = ContextVar("ppu_mega_moe_warmup_barrier", default=None)

_DEFAULT_MMA_TYPE = "fp8xfp4"

# mega_moe.py enters this backend only on SAIL SM90. Never mix the two ABIs.
_PPU_MEGA_MOE_KERNELS = {
    "fp8xfp8": "ppu0017_fp8_fp8_mega_moe",
    "fp4xfp4": "ppu0017_fp4_fp4_mega_moe",
    "fp8xfp4": "ppu0017_fp8_fp4_mega_moe",
}


# ---------------------------------------------------------------------------
# SGLang glue.
# ---------------------------------------------------------------------------


@contextmanager
def synchronized_warmup(device, group):
    """Keep first-use JIT skew outside the communication barrier."""

    def barrier():
        device.synchronize()
        group.barrier()

    token = _warmup_barrier.set(barrier)
    try:
        yield
    finally:
        _warmup_barrier.reset(token)


def _ppu_mega_moe_mma_type(experts) -> Optional[str]:
    mma_type = getattr(experts, "_mega_moe_mma_type", None)
    if mma_type is None:
        mma_type = getattr(experts, "mega_moe_mma_type", None)
    return mma_type


def _supports_shared_api(deep_gemm, mma_type):
    # The unprefixed functions in multi-arch wheels have different ABIs.
    if mma_type not in ("fp4xfp4", "fp8xfp4"):
        return False
    if mma_type == "fp4xfp4":
        ext = getattr(deep_gemm, "_C", None)
        if not (
            callable(getattr(ext, "ppu0017_mega_moe_pre_dispatch", None))
            and hasattr(getattr(ext, "QuantMode", None), "MXFP8")
        ):
            return False
    kernel = _ppu_mega_moe_kernel(deep_gemm, mma_type)
    transform = getattr(deep_gemm, "ppu0017_transform_weights_for_mega_moe", None)
    try:
        params = inspect.signature(kernel).parameters
        return (
            "sym_buffer" in inspect.signature(transform).parameters
            and "shared_l1_weights" in params
            and "shared_l2_weights" in params
            and (mma_type != "fp4xfp4" or "shared_input" in params)
            and callable(getattr(deep_gemm, "ppu0017_mega_moe_pre_dispatch", None))
        )
    except (TypeError, ValueError):
        return False


def _shared_pair(linear, n, k):
    # Preserve the original dense parameters for above-cap fallback.
    if getattr(linear, "weight", None) is None:
        return None
    w = linear.weight.detach()
    sf = getattr(linear, "weight_scale_inv", None)
    if (
        w.shape != (n, k)
        or w.dtype != torch.float8_e4m3fn
        or sf is None
        or sf.device != w.device
        or sf.dtype != torch.float32
        or sf.shape != (n // 32, k // 32)
        or getattr(linear, "bias", None) is not None
    ):
        return None
    sf = sf.detach()
    bits = sf.contiguous().view(torch.int32)
    normal = (bits >= 0x00800000) & (bits <= 0x7F000000) & ((bits & 0x007FFFFF) == 0)
    if not (normal | (bits == 0x00400000)).all().item():
        return None
    return w.contiguous(), sf.repeat_interleave(32, dim=0).contiguous()


def prepare_ppu_shared_experts(moe, get_buffer):
    """Pack one replicated Block32 expert before graph capture."""
    import deep_gemm

    mma = _ppu_mega_moe_mma_type(moe.experts)
    shared = getattr(moe, "shared_experts", None)
    h, i = moe.config.hidden_size, moe.config.moe_intermediate_size
    if (
        shared is None
        or moe.n_shared_experts != 1
        or moe.num_fused_shared_experts != 0
        or not moe.shared_experts_is_fp8
        or (h, i) != (5120, 2304)
        or shared.swiglu_limit != moe.experts.moe_runner_config.swiglu_limit
        or not _supports_shared_api(deep_gemm, mma)
    ):
        return False
    first = _shared_pair(shared.gate_up_proj, 2 * i, h)
    second = _shared_pair(shared.down_proj, h, i)
    if first is None or second is None:
        return False
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import get_exec, get_parallel

    # Keep the generic shared-expert switch independent of the PPU-specific
    # packer. These CP8 experiments are opt-in, before any graph is captured.
    policy = os.getenv("DG_EP8_CP8_PREPARE")
    cp8 = (
        policy in ("separate", "panels")
        and mma == "fp8xfp4"
        and moe.experts.num_experts == 384
        and moe.config.num_experts_per_tok == 6
        and get_parallel().tp_size == 8
        and get_parallel().ep_size == 8
        and get_parallel().attn_cp_size == 8
        and get_parallel().attn_dp_size == 1
        and get_parallel().enable_prefill_cp
        and get_parallel().cp_strategy == "interleave"
        and not get_exec().moe.enable_eplb
    )
    if cp8 and policy == "separate":
        # Leave the original replicated dense MLP live. Its forward path
        # always asks for a zero-shared-expert routed workspace.
        return False

    buf = get_buffer(moe, num_shared_experts=1)
    experts = moe.experts
    if (
        envs.SGLANG_SAIL_MEGAMOE_ROUTED_PANELS.get()
        and mma == "fp8xfp4"
        and buf.group.size() in (8, 16, 32, 64)
        and (
            (buf.num_topk == 6 and 384 <= buf.num_experts <= 448)
            or (
                buf.group.size() == 16
                and buf.num_topk == 3
                and buf.num_experts == 128
                and getattr(buf, "_flash_shared", False)
            )
        )
        and (
            buf.num_max_tokens_per_rank == 16384
            or (
                cp8
                and policy == "panels"
                and buf.num_max_tokens_per_rank == 4096
                and buf.group.size() == 8
                and getattr(buf, "_flash_shared", False)
            )
        )
        and not get_exec().moe.enable_eplb
        and experts.w13_weight.ndim == 3
    ):
        # The paired weights are already prepared. Repack once before capture.
        first_panel, second_panel = deep_gemm.ppu0017_transform_weights_for_mega_moe(
            experts.mega_l1_weights,
            experts.mega_l2_weights,
            sym_buffer=buf,
            tiled_routed_weights=True,
        )
        experts.mega_l1_weights, experts.mega_l2_weights = first_panel, second_panel
        experts.w13_weight.data = first_panel.weight
        experts.w2_weight.data = second_panel.weight
        experts._ppu_mega_panels = True
        # Prepare the smaller EP8 scheduler workspace before graph capture.
        # The original buffer remains available for prefill and larger graphs.
        if (
            buf.group.size() == 8
            and buf.num_experts == 448
            and getattr(buf, "_flash_shared", False)
            and not hasattr(buf, "_ep8_decode")
        ):
            compact = get_buffer(moe, num_shared_experts=1, capacity=4096)
            if getattr(compact, "_flash_shared", False):
                buf._ep8_decode = compact
    moe.mega_shared_l1_weights, moe.mega_shared_l2_weights = (
        deep_gemm.ppu0017_transform_weights_for_mega_moe(first, second, sym_buffer=buf)
    )
    return True


def _shared_fp8_input(deep_gemm, rows, buf):
    # Pre-dispatch must not overwrite MegaGate routes. Give its unused route
    # outputs private storage, and use exactly the MXFP8 workspace scale order.
    n, h = rows.shape
    x = rows.new_empty((n, h), dtype=torch.float8_e4m3fn)
    sf = rows.new_empty((n, h // 128), dtype=torch.int32)
    if n:
        ids, weights = buf.topk_idx[:n], buf.topk_weights[:n]
        deep_gemm._C.ppu0017_mega_moe_pre_dispatch(
            rows.contiguous(),
            ids,
            weights,
            x,
            sf,
            torch.empty_like(ids),
            torch.empty_like(weights),
            deep_gemm._C.QuantMode.MXFP8,
        )
    return x, sf


def _ppu_mega_moe_kernel(deep_gemm, mma_type: str):
    name = _PPU_MEGA_MOE_KERNELS.get(mma_type)
    return getattr(deep_gemm, name, None) if name else None


def build_ppu_block_fp8_mega_weights(experts):
    """Keep DeepGEMM's tagged pairs and release the original gate/up storage."""
    if getattr(experts, "_mega_moe_weights_built", False):
        return
    import deep_gemm

    if not _has_ppu_mega_moe_api(deep_gemm, "fp8xfp8") or not callable(
        getattr(deep_gemm, "ppu0017_transform_weights_for_fp8_mega_moe", None)
    ):
        raise RuntimeError(
            "PPU1.7 FP8 MegaMoE requires K128 pre-dispatch, weight transform and FP8 forward"
        )
    l1, l2 = deep_gemm.ppu0017_transform_weights_for_fp8_mega_moe(
        (experts.w13_weight.data, experts.w13_weight_scale_inv.data),
        (experts.w2_weight.data, experts.w2_weight_scale_inv.data),
        recipe=(128, 128, 128),
    )
    experts.w13_weight.data = l1.weight
    experts.mega_l1_weights, experts.mega_l2_weights = l1, l2
    experts._mega_moe_mma_type = experts.mega_moe_mma_type = "fp8xfp8"
    experts._mega_moe_weights_built = True


def is_ppu_mega_moe_available(experts) -> bool:
    mma_type = _ppu_mega_moe_mma_type(experts)
    if _PPU_MEGA_MOE_KERNELS.get(mma_type) is None:
        return False
    try:
        import deep_gemm
    except ImportError:
        return False
    return _has_ppu_mega_moe_api(deep_gemm, mma_type)


def _has_ppu_mega_moe_api(deep_gemm, mma_type):
    return callable(_ppu_mega_moe_kernel(deep_gemm, mma_type)) and callable(
        getattr(deep_gemm, "ppu0017_mega_moe_pre_dispatch", None)
    )


def build_ppu_mega_moe_experts_weights(experts) -> None:
    """Repack this rank's FP4 experts into DeepGEMM's paired PPU1.7 layout.

    The paired gate/up row order is a real copy, so it takes over
    ``w13_weight``: keeping the pre-interleave storage would cost another
    ``2*I*H/2`` bytes per layer (~1.1 GiB for V4.1 Flash).
    """
    import deep_gemm

    if getattr(experts, "_mega_moe_weights_built", False):
        return

    mma_type = _ppu_mega_moe_mma_type(experts) or _DEFAULT_MMA_TYPE
    w13 = experts.w13_weight.data
    w13_sf = experts.w13_weight_scale_inv.data
    w2 = experts.w2_weight.data
    w2_sf = experts.w2_weight_scale_inv.data
    if w13.dtype != torch.int8:
        w13 = w13.view(torch.int8)
    if w2.dtype != torch.int8:
        w2 = w2.view(torch.int8)
    if w13_sf.dtype != torch.float32:
        if w13_sf.dtype == torch.uint8:
            w13_sf = w13_sf.view(torch.float8_e8m0fnu)
        w13_sf = w13_sf.float()
    if w2_sf.dtype != torch.float32:
        if w2_sf.dtype == torch.uint8:
            w2_sf = w2_sf.view(torch.float8_e8m0fnu)
        w2_sf = w2_sf.float()

    experts.mega_l1_weights, experts.mega_l2_weights = (
        deep_gemm.ppu0017_transform_weights_for_mega_moe(
            (w13, w13_sf), (w2, w2_sf), activation="swiglu", mma_type=mma_type
        )
    )
    experts.w13_weight.data = experts.mega_l1_weights.weight
    experts._mega_moe_mma_type = mma_type
    experts.mega_moe_mma_type = mma_type
    experts._mega_moe_weights_built = True


def run_ppu_mega_routed(
    experts,
    hidden_states: torch.Tensor,
    topk_ids: Optional[torch.Tensor],
    topk_weights: Optional[torch.Tensor],
    buf,
    num_tokens: int,
    *,
    hidden_size: int,
    input_in_buffer: bool = False,
    routing_in_buffer: bool = False,
    activation_clamp: Optional[float] = None,
    routed_scaling_factor: float = 1.0,
    shared_l1_weights=None,
    shared_l2_weights=None,
    shared_input=None,
) -> torch.Tensor:
    import deep_gemm

    mma_type = _ppu_mega_moe_mma_type(experts)
    assert mma_type in _PPU_MEGA_MOE_KERNELS, mma_type
    assert buf.mma_type == mma_type, (buf.mma_type, mma_type)
    shared = shared_l1_weights is not None
    if (
        shared != (shared_l2_weights is not None)
        or getattr(buf, "num_shared_experts", 0) != int(shared)
        or (shared_input is not None and (not shared or mma_type != "fp4xfp4"))
    ):
        raise ValueError("PPU shared weights and workspace must agree")
    kernel = _ppu_mega_moe_kernel(deep_gemm, mma_type)
    assert kernel is not None, mma_type

    if routing_in_buffer:
        assert input_in_buffer and routed_scaling_factor == 1.0
    else:
        assert topk_ids is not None and topk_weights is not None
        if routed_scaling_factor != 1.0:
            topk_weights = topk_weights * routed_scaling_factor
        if input_in_buffer:
            # The regular router can still supply top-k after a MegaGate fallback.
            buf.topk_idx[:num_tokens].copy_(topk_ids)
            buf.topk_weights[:num_tokens].copy_(topk_weights)
        else:
            deep_gemm.ppu0017_mega_moe_pre_dispatch(
                hidden_states.contiguous(),
                topk_ids.contiguous(),
                topk_weights.contiguous(),
                buf.x,
                buf.x_sf,
                buf.topk_idx,
                buf.topk_weights,
                num_tokens,
                group_size=128 if mma_type == "fp8xfp8" else 32,
                mma_type=mma_type,
            )
    output_rows = num_tokens if shared or mma_type == "fp8xfp8" else max(num_tokens, 1)
    y = torch.empty(
        (output_rows, hidden_size),
        dtype=torch.bfloat16,
        device=hidden_states.device,
    )
    kernel_kwargs = {
        "activation": "swiglu",
        "activation_clamp": activation_clamp,
    }
    if mma_type != "fp4xfp4":
        # The native MXFP4 kernel takes no recipe/fast_math knobs.
        kernel_kwargs["recipe"] = (
            (128, 128, 128) if mma_type == "fp8xfp8" else (1, 1, 32)
        )
        kernel_kwargs["fast_math"] = True
    if shared:
        kernel_kwargs.update(
            shared_l1_weights=shared_l1_weights, shared_l2_weights=shared_l2_weights
        )
        if mma_type == "fp4xfp4":
            if shared_input is None:
                shared_input = _shared_fp8_input(deep_gemm, hidden_states, buf)
            kernel_kwargs["shared_input"] = shared_input
    if _EP64_LIVE:
        if buf.group.size() != 64 or y.shape[0] != num_tokens or not shared:
            raise RuntimeError(
                "EP64 requires fused shared, exact output rows and 64 ranks"
            )
        from sglang.srt.layers.moe import ep64_live

        ep64_live.observe(
            experts,
            buf,
            num_tokens,
            kernel,
            deep_gemm.ppu0017_mega_moe_pre_dispatch,
            kernel_kwargs,
        )
    if _EP32_LIVE and buf.group.size() == 32:
        from sglang.srt.layers.moe import ep32_live

        ep32_live.observe(
            experts,
            buf,
            num_tokens,
            kernel,
            deep_gemm.ppu0017_mega_moe_pre_dispatch,
            kernel_kwargs,
        )
    if _EP16_LIVE and buf.group.size() == 16:
        from sglang.srt.layers.moe import ep16_live

        ep16_live.observe(
            experts,
            buf,
            num_tokens,
            kernel,
            deep_gemm.ppu0017_mega_moe_pre_dispatch,
            kernel_kwargs,
        )
    barrier = _warmup_barrier.get()
    if barrier is not None:
        barrier()
    # PPU17 returns before the common launch scope. Keep blockwise FP8
    # under the same SM budget as its symmetric workspace allocation.
    budget = nullcontext()
    if mma_type == "fp8xfp8":
        from sglang.srt.layers.moe.mega_moe import _fp8_block_sm_budget

        budget = _fp8_block_sm_budget(deep_gemm)
    with budget:
        kernel(
            y,
            experts.mega_l1_weights,
            experts.mega_l2_weights,
            buf,
            **kernel_kwargs,
        )
    return y[:num_tokens]
