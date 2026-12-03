# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Mega-MoE forward path and expert-weight prep shared by Deepseek V2/V4."""

from __future__ import annotations

import functools
import logging
from contextlib import contextmanager, nullcontext
from typing import TYPE_CHECKING, NamedTuple, Optional

import torch

from sglang.kernels.ops.moe.dsv4 import mega_moe_pre_dispatch
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.layers.attention.dsa.utils import is_dsa_enable_prefill_cp
from sglang.srt.layers.dp_attention import get_dp_global_num_tokens
from sglang.srt.layers.moe.mega_gate import run_mega_gate, should_use_mega_gate
from sglang.srt.layers.moe.mega_moe_sm80 import (
    SM80_INT8_MMA_TYPE,
    run_sm80_mega_routed,
)
from sglang.srt.layers.moe.mega_moe_sm90 import (
    is_sm90_fp8_mega_moe_available,
    run_sm90_mega_routed,
)
from sglang.srt.layers.moe.utils import get_moe_a2a_backend
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.models.deepseek_common.utils import _device_sm
from sglang.srt.multimodal.dsv41.vl_routing import vision_topk
from sglang.srt.runtime_context import get_forward, get_parallel
from sglang.srt.utils import is_hip, is_sail, is_sm100_supported
from sglang.srt.utils.common import ceil_div

if TYPE_CHECKING:
    from deep_gemm import SymmBuffer

    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE


logger = logging.getLogger(__name__)

_MEGA_MOE_SYMM_BUFFER: dict = {}
_is_hip = is_hip()
_is_sail = is_sail()


def _use_amd_flydsl_mega_moe() -> bool:
    # DeepGEMM MegaMoE has no ROCm kernels: megamoe on ROCm is aiter MegaMoEv2.
    return _is_hip and get_moe_a2a_backend().is_megamoe()


def _ppu_mega_moe_mma_type(mma_type: str) -> str:
    """Translate per-layer precision labels to the PPU DeepGEMM API."""
    return {
        "fp8xfp8_channelwise": "fp8xfp8",
        "mxf4xmxf4": "fp4xfp4",
        "fp8xmxfp4": "fp8xfp4",
        "bf16xmxfp4": "bf16xfp4",
    }.get(mma_type, mma_type)


def _mega_moe_mma_type(experts) -> str:
    if experts._mega_moe_nvfp4:
        return "nvfp4xnvfp4"
    if _is_sail and experts is not None:
        mma_type = getattr(experts, "_mega_moe_mma_type", None)
        if mma_type is not None:
            return mma_type
    # Per layer: a draft may differ from the target (draft_model_build_scope).
    if experts._mega_moe_w4a4:
        return "mxf4xmxf4"
    # The kernel dispatches on the weight dtype: E4M3 weights are the W8A8
    # (fp8xfp8) kind, packed E2M1 weights (int8/uint8) are W4A8.
    return "fp8xfp8" if experts.w13_weight.dtype == torch.float8_e4m3fn else "fp8xfp4"


@functools.lru_cache(maxsize=4)
def _mega_moe_max_num_sms(reserved_num_sms: int = 0) -> Optional[int]:
    if _is_sail and _device_sm == 80:
        return None
    if not _is_sail and _device_sm < 100:
        # The SM90 MegaMoE implementation does not use the whole-grid clustered
        # launch that needs a residency margin.
        return None

    # Physical count, not deep_gemm.get_num_sms(): two-batch overlap and the DSA
    # indexer reconfigure that process-wide, so reserving on top would compound.
    num_sms = torch.cuda.get_device_properties(device="cuda").multi_processor_count
    reserved_num_sms = max(
        envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS.get(), reserved_num_sms, 0
    )
    return max(2, num_sms - reserved_num_sms)


@contextmanager
def _deep_gemm_num_sms(num_sms: int):
    """DeepGEMM launches inside use at most ``num_sms`` SMs (rounded down to even)."""
    import deep_gemm

    current = deep_gemm.get_num_sms()
    deep_gemm.set_num_sms(max(2, min(num_sms - num_sms % 2, current)))
    try:
        yield
    finally:
        deep_gemm.set_num_sms(current)


@contextmanager
def _configure_mega_moe_deep_gemm_num_sms(deep_gemm, reserved_num_sms: int = 0):
    max_num_sms = _mega_moe_max_num_sms(reserved_num_sms)
    if max_num_sms is None:
        yield
        return

    current_num_sms = deep_gemm.get_num_sms()
    # Stay under an outer context's budget instead of claiming SMs back from it.
    target_num_sms = min(max_num_sms, current_num_sms)
    # Round down: the clustered launch needs an even CTA count.
    if not (_is_sail and _device_sm == 89):
        target_num_sms -= target_num_sms % 2
    if target_num_sms == current_num_sms:
        yield
        return

    deep_gemm.set_num_sms(target_num_sms)
    try:
        yield
    finally:
        deep_gemm.set_num_sms(current_num_sms)


def check_mega_moe_shapes(hidden: int, intermediate: int, mma_type: str) -> None:
    # SGLang's pre-dispatch requires 16-byte input SF rows (hidden % 512).
    # The pinned DeepGEMM FP8/FP4 path copies intermediate scales separately
    # from token TMA loads, so intermediate % 128 suffices, including V4.1
    # Flash's 2304-wide intermediate dimension. The MXFP4 path writes and loads
    # the intermediate SFs MN-major (token-contiguous) as well, so it needs the
    # same 128 only.
    # Keep the existing restrictions on the other MMA paths.
    scale_group = 16 if mma_type == "nvfp4xnvfp4" else 32
    align = 128 if mma_type in ("fp8xfp4", "fp8xfp8", "mxf4xmxf4") else 16 * scale_group
    hidden_align = 16 * scale_group
    if mma_type == "fp8xfp8_channelwise":
        # PPU channelwise FP8 uses one FP32 scale per token.
        hidden_align, align = 256, 128
    if hidden % hidden_align != 0 or intermediate % align != 0:
        raise ValueError(
            f"DeepGEMM MegaMoE ({mma_type}) needs hidden_size to be a multiple "
            f"of {hidden_align} and moe_intermediate_size to be a multiple of "
            f"{align}; got "
            f"hidden_size={hidden}, moe_intermediate_size={intermediate}. "
            "Use another --moe-a2a-backend for this model."
        )


def _get_mega_moe_symm_buffer(
    group,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    num_shared_experts: int = 0,
    *,
    mma_type: str,
    activation: str = "swiglu",
    sf_gran_k: Optional[int] = None,
) -> SymmBuffer:
    import deep_gemm

    channelwise = _is_sail and mma_type == "fp8xfp8_channelwise"
    if _is_sail:
        mma_type = _ppu_mega_moe_mma_type(mma_type)

    with _configure_mega_moe_deep_gemm_num_sms(deep_gemm):
        key = (
            id(group),
            num_max_tokens_per_rank,
            num_experts,
            num_topk,
            hidden,
            intermediate_hidden,
            mma_type,
            channelwise,
            activation,
            num_shared_experts,
            sf_gran_k,
            deep_gemm.get_num_sms(),
        )
        buf = _MEGA_MOE_SYMM_BUFFER.get(key)
        if buf is None:
            # DeepGEMM shares the MMA name, but the scale layouts need distinct buffers.
            buffer_kwargs = {"quantization": "channelwise"} if channelwise else {}
            # only DeepGEMM builds with blockwise-128 take a recipe here
            if sf_gran_k is not None:
                buffer_kwargs["recipe"] = (1, 1, sf_gran_k)
            buf = deep_gemm.get_symm_buffer_for_mega_moe(
                group,
                num_experts,
                num_max_tokens_per_rank,
                num_topk,
                hidden,
                intermediate_hidden,
                num_shared_experts=num_shared_experts,
                mma_type=mma_type,
                activation=activation,
                **buffer_kwargs,
            )
            _MEGA_MOE_SYMM_BUFFER[key] = buf
            # Only the SM100 kernels read the SM locality map.
            # Cache it and stop the MLOPart MPS helper, which blocks cuda-checkpoint.
            if is_sm100_supported():
                _destroy_mega_moe_localizer()
    return buf


def _destroy_mega_moe_localizer() -> None:
    """Stop DeepGEMM's MLOPart helper and wait for its MPS daemon and server to exit;
    `deep_gemm.destroy_localizer` returns before the server frees its device memory."""
    import deep_gemm
    import psutil

    mps = []
    try:
        from deep_gemm.utils import mlopart

        helper = mlopart._mlopart
        if helper is not None:
            mps = psutil.Process(helper.client.pid).children(recursive=True)
    except (ImportError, AttributeError, psutil.Error):
        pass
    deep_gemm.destroy_localizer()
    # On B300 a 5 s pause was enough for the MPS server to free its memory;
    # not tuned further.
    _, alive = psutil.wait_procs(mps, timeout=5)
    if alive:
        logger.warning(
            f"MLOPart MPS processes still running after 5 s: {[p.pid for p in alive]}"
        )


def is_mega_moe_experts_ready(experts) -> bool:
    if not experts._mega_moe_weights_built:
        return False
    if _is_sail:
        if getattr(experts, "_mega_moe_mma_type", None) == SM80_INT8_MMA_TYPE:
            return _device_sm == 80
        return _device_sm >= 89 and _mega_moe_mma_type(experts) in (
            "mxf4xmxf4",
            "fp8xfp8_channelwise",
        )
    if _device_sm == 90:
        return is_sm90_fp8_mega_moe_available(experts)
    # The SM100 mega kernels exist for compute capability 10.x only.
    return _device_sm // 10 == 10


_MEGA_HIT_LOGGER = logging.getLogger("mega_moe")


# One-shot feature marker: the first batch the MegaMoE gate admits is the startup
# warmup batch, so a single line proves the accelerated path is actually live.
def _mega_moe_hit_state():
    from sglang.srt.runtime_context import get_buffer

    return get_buffer("mega_moe.hit_marker", lambda: {"logged": False})


def _log_mega_moe_hit(moe) -> None:
    # Only the summary of what is already on the object is reported (no extra
    # lookups), and after the first hit the cost is a module-flag read.
    state = _mega_moe_hit_state()
    if state["logged"]:
        return
    state["logged"] = True
    experts = moe.experts
    _MEGA_HIT_LOGGER.warning(
        "MEGA_MOE_HIT MegaMoE path is live (one-shot marker, per rank): "
        "first_hit_layer=%s experts=%s mma=%s n_shared_experts=%s",
        getattr(moe, "prefix", "?"),
        getattr(experts, "num_experts", "?"),
        _mega_moe_mma_type(experts),
        getattr(moe, "n_shared_experts", "?"),
    )


def should_use_mega_moe(moe: DeepseekV2MoE, hidden_states: torch.Tensor) -> bool:
    if _use_amd_flydsl_mega_moe():
        from sglang.srt.layers.moe.mega_moe_flydsl import (
            should_use_mega_moe as should_use_flydsl_mega_moe,
        )

        return should_use_flydsl_mega_moe(moe, hidden_states)

    if not get_moe_a2a_backend().is_megamoe():
        return False
    if not is_mega_moe_experts_ready(moe.experts):
        return False
    if get_is_capture_mode():
        return True

    global_num_tokens = get_dp_global_num_tokens()
    if global_num_tokens and not is_dsa_enable_prefill_cp():
        max_tokens_per_rank = max(global_num_tokens)
        if len(global_num_tokens) > 1:
            parallel = get_parallel()
            if parallel.attn_dp_size > 1 and parallel.attn_cp_size == 1:
                max_tokens_per_rank = ceil_div(
                    max_tokens_per_rank, parallel.attn_tp_size
                )
    else:
        max_tokens_per_rank = hidden_states.shape[0]
    cap = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
    if max_tokens_per_rank <= cap:
        _log_mega_moe_hit(moe)
        return True
    if getattr(moe.experts, "_mega_moe_mma_type", None) == SM80_INT8_MMA_TYPE:
        raise ValueError(
            f"INT8 MegaMoE needs {max_tokens_per_rank} tokens per rank, but "
            f"SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK is {cap}."
        )
    assert not getattr(moe.experts, "_mega_moe_no_fallback", False), (
        f"mega MoE: {max_tokens_per_rank} tokens per rank exceed "
        f"SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK={cap}; these "
        f"weights have no non-mega fallback — raise the env var to cover the "
        f"per-rank rows"
    )
    return False


def should_fuse_mega_moe_shared_experts(moe: DeepseekV2MoE) -> bool:
    # DeepGEMM's in-kernel shared expert takes FP8 weights on SM100 fp8xfp4 only.
    return (
        get_moe_a2a_backend().is_megamoe()
        and getattr(moe.experts, "_mega_moe_weights_built", False)
        and is_sm100_supported()
        and _mega_moe_mma_type(moe.experts) == "fp8xfp4"
        and moe.shared_experts_is_fp8
        and moe.shared_experts_weight_block_size is not None
        and moe.shared_experts_weight_block_size[1] % 32 == 0
    )


def forward_mega_moe(
    moe: DeepseekV2MoE,
    hidden_states: torch.Tensor,
    forward_batch: Optional[ForwardBatch] = None,
    input_ids_global: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if _use_amd_flydsl_mega_moe():
        from sglang.srt.layers.moe.mega_moe_flydsl import (
            forward_mega_moe as forward_flydsl_mega_moe,
        )

        return forward_flydsl_mega_moe(
            moe, hidden_states, forward_batch, input_ids_global
        )

    num_tokens = hidden_states.shape[0]
    # MegaMoE runs the shared expert in-kernel; the EP decode MoE leaves it to the layer's own shared expert
    fused_shared = moe.mega_shared_l1_weights is not None and not (
        num_tokens > 0 and _use_ep_fp8_block(moe, num_tokens)
    )
    is_capture = get_is_capture_mode()
    eager_fork = (
        not is_capture
        and not fused_shared
        and moe.num_fused_shared_experts == 0
        and not is_in_breakable_cuda_graph()
        and not is_in_tc_piecewise_cuda_graph()
    )
    fork_mega_moe = (
        moe.alt_stream is not None
        and num_tokens > 0
        and (
            (is_capture and (fused_shared or moe.num_fused_shared_experts == 0))
            or eager_fork
        )
    )

    if fork_mega_moe:
        current_stream = torch.cuda.current_stream()
        moe.alt_stream.wait_stream(current_stream)
        if not is_capture:
            hidden_states.record_stream(moe.alt_stream)
            if input_ids_global is not None:
                input_ids_global.record_stream(moe.alt_stream)
        mega_stream_ctx = torch.cuda.stream(moe.alt_stream)
    else:
        mega_stream_ctx = nullcontext()

    # A shared expert running beside MegaMoE holds SMs its persistent grid waits
    # for; at decode the layer may split them (DeepseekV2MoE.mega_moe_decode_reserved_sms).
    reserved_num_sms = 0
    if (
        fork_mega_moe
        and not fused_shared
        and forward_batch is not None
        and (
            forward_batch.forward_mode.is_decode()
            or forward_batch.forward_mode.is_target_verify()
        )
    ):
        reserved_num_sms = moe.mega_moe_decode_reserved_sms
    with _deep_gemm_num_sms(reserved_num_sms) if reserved_num_sms else nullcontext():
        shared_output = (
            None if fused_shared else moe._forward_shared_experts(hidden_states)
        )

    # MegaMoE counts the layer's EPLB load in-kernel; the router must not count it too.
    eplb_load_row = _local_eplb_load_row(moe)
    with (
        mega_stream_ctx,
        (
            get_global_expert_distribution_recorder().disable_this_region()
            if eplb_load_row is not None
            else nullcontext()
        ),
    ):
        y = _run_mega_routed(
            moe,
            hidden_states,
            forward_batch,
            input_ids_global,
            num_tokens,
            eplb_load_row=eplb_load_row,
            reserved_num_sms=reserved_num_sms,
        )

    if fork_mega_moe:
        if not is_capture:
            y.record_stream(current_stream)
        current_stream.wait_stream(moe.alt_stream)

    if shared_output is not None:
        if get_forward().defer_moe_finalize:
            from sglang.srt.layers.layer_boundary.fusions.moe_finalize import (
                SharedExpertAdd,
            )

            return SharedExpertAdd(routed_output=y, shared_output=shared_output)
        y.add_(shared_output)
    return y


def _mega_moe_buffer(moe: DeepseekV2MoE):
    from sglang.srt.runtime_context import get_parallel

    return _get_mega_moe_symm_buffer(
        get_parallel().moe_ep_group.device_group,
        num_experts=moe.experts.num_experts,
        num_max_tokens_per_rank=(
            envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
        ),
        num_topk=moe.config.num_experts_per_tok + moe.num_fused_shared_experts,
        hidden=moe.config.hidden_size,
        intermediate_hidden=moe.config.moe_intermediate_size,
        num_shared_experts=(
            0 if moe.mega_shared_l1_weights is None else moe.n_shared_experts
        ),
        mma_type=_mega_moe_mma_type(moe.experts),
        sf_gran_k=_mega_moe_blockwise_gran_k(moe.experts),
    )


def _mega_moe_blockwise_gran_k(experts) -> Optional[int]:
    """128 for block-FP8 experts on the blockwise-128 recipe; None keeps the MMA type's MX scale group."""
    return 128 if experts._mega_moe_blockwise_128 else None


_EP_FP8_BLOCK_TOKENS_PER_RANK = 32
_EP_FP8_BLOCK_BUFFERS = {}


def _ep_fp8_block_experts(experts) -> bool:
    # the EP decode kernel reads MegaMoE's copy: the trtllm-gen MXFP8 one, or the checkpoint layout with its
    # 128 x 128 block scales (blockwise-128)
    return (
        envs.SGLANG_USE_EP_FP8_BLOCK_DECODE_MOE.get()
        and is_sm100_supported()
        and _mega_moe_mma_type(experts) == "fp8xfp8"
        and (
            getattr(experts, "_mega_moe_weight_layout", None) == "row_shuffled"
            or _ep_fp8_block_ckpt(experts)
        )
        and experts.moe_runner_config.swiglu_limit is None
    )


def _ep_fp8_block_ckpt(experts) -> bool:
    return experts._mega_moe_blockwise_128 and not _is_mega_moe_localization_enabled()


def _attach_ep_fp8_block(module) -> None:
    """One EP buffer set per (group, expert shape), allocated with the MegaMoE buffers; the layers' calls take turns."""
    from sglang.kernels.arch import current_arch
    from sglang.kernels.ops.moe.ep_fp8_block_decode_moe import EPBuffers
    from sglang.srt.runtime_context import get_parallel

    experts = module.experts
    group = get_parallel().moe_ep_group.device_group
    num_experts, n2, hidden = experts.w13_weight.shape
    top_k = module.config.num_experts_per_tok
    ckpt = _ep_fp8_block_ckpt(experts)
    key = (id(group), num_experts, n2, hidden, top_k, ckpt)
    bufs = _EP_FP8_BLOCK_BUFFERS.get(key)
    if bufs is None:
        device = experts.w13_weight.device
        sm_domain = None
        if _is_mega_moe_localization_enabled():
            from deep_gemm import locality_domain

            sm_domain = locality_domain.get_sm_locality_domains().to(
                device=device, dtype=torch.uint8
            )
        bufs = EPBuffers(
            group,
            device,
            num_experts=num_experts,
            top_k=top_k,
            hidden=hidden,
            inter=n2 // 2,
            tokens_per_rank=_EP_FP8_BLOCK_TOKENS_PER_RANK,
            sm_domain=sm_domain,
            oversized=current_arch().is_sm(10, 7),
            ckpt=ckpt,
        )
        _EP_FP8_BLOCK_BUFFERS[key] = bufs
    experts._ep_fp8_block_bufs = bufs


def _use_ep_fp8_block(moe: DeepseekV2MoE, num_tokens: int) -> bool:
    # Every CUDA graph takes it and every eager forward keeps MegaMoE: graph vs eager is agreed across DP ranks, but
    # the replayed graph size is agreed only when require_mlp_tp_gather() pads every rank to the max DP batch (not
    # under --moe-dense-tp-size 1 --enable-dp-lm-head), so the choice must not depend on it
    bufs = getattr(moe.experts, "_ep_fp8_block_bufs", None)
    if bufs is None or not get_is_capture_mode():
        return False
    if num_tokens > bufs.tokens_per_rank:
        raise RuntimeError(
            f"SGLANG_USE_EP_FP8_BLOCK_DECODE_MOE: a CUDA graph with {num_tokens} tokens per rank exceeds "
            f"{bufs.tokens_per_rank}; capture smaller decode batch sizes or unset it"
        )
    return True


def _run_ep_fp8_block(
    experts, hidden_states, topk_ids, topk_weights, routed_scaling_factor
) -> torch.Tensor:
    from sglang.kernels.ops.moe.ep_fp8_block_decode_moe import ep_fp8_block_decode_moe

    bufs = experts._ep_fp8_block_bufs
    num_tokens = hidden_states.shape[0]
    if num_tokens == 0:
        topk_ids = hidden_states.new_empty((num_tokens, bufs.top_k), dtype=torch.int32)
        topk_weights = hidden_states.new_empty(
            (num_tokens, bufs.top_k), dtype=torch.float32
        )
    return ep_fp8_block_decode_moe(
        hidden_states,
        topk_ids.to(torch.int32),
        topk_weights.to(torch.float32),
        experts.w13_weight.data,
        experts.w13_weight_scale_inv.data,
        experts.w2_weight.data,
        experts.w2_weight_scale_inv.data,
        bufs,
        weight_scale=routed_scaling_factor,
    )


def _blockwise_shared_weights(module):
    # The shared expert's own e4m3 tensors ([gate; up] W13, plain W2) with SFs in the routed experts' layout:
    # ((w13 [2 I, H], sf int32 [2 I, H / 512]), (w2 [H, I], sf int32 [H, I / 512]))
    from deep_gemm import transform_sf_into_required_layout

    from sglang.srt.layers.quantization.fp8_utils import (
        block_fp8_scale_to_e8m0_128,
        inverse_transform_scale_ue8m0,
    )

    shared, experts = module.shared_experts, module.experts
    if (
        shared is None
        or module.num_fused_shared_experts > 0
        or not experts._mega_moe_blockwise_128
        or _is_mega_moe_localization_enabled()
        or list(module.shared_experts_weight_block_size or []) != [128, 128]
    ):
        return None

    def with_sf(linear):
        w = linear.weight.data
        n, k = w.shape
        sf = linear.weight_scale_inv.data
        if sf.dtype == torch.int32:  # requantized for the DeepGEMM linear runner
            sf = inverse_transform_scale_ue8m0(sf, mn=n)[:, : k // 128]
        sf = sf.float().contiguous()
        # MegaMoE takes UE8M0 SFs: the decode-side linears must use the same power-of-two block scales
        if w.dtype != torch.float8_e4m3fn or block_fp8_scale_to_e8m0_128(sf) is None:
            return None
        sf = transform_sf_into_required_layout(
            sf.unsqueeze(0),
            mn=n,
            k=k,
            recipe=(128, 128),
            num_groups=1,
            disable_ue8m0_cast=False,
        )
        return w, sf

    l1, l2 = with_sf(shared.gate_up_proj), with_sf(shared.down_proj)
    _, n2, k = experts.w13_weight.shape
    if (
        l1 is None
        or l2 is None
        or l1[0].shape[1] != k
        or l1[0].shape[0] % n2 != 0
        or l2[0].shape != (k, l1[0].shape[0] // 2)
    ):
        return None
    return (
        (
            l1[0],
            _transpose_mega_moe_sf_for_utccp(_interleave_mega_moe_gate_up(l1[1]))[0],
        ),
        (l2[0], _transpose_mega_moe_sf_for_utccp(l2[1])[0]),
    )


def allocate_mega_moe_buffers(model: torch.nn.Module) -> None:
    """Allocate the MegaMoE symmetric buffers before the KV cache is sized, so the
    KV budget charges them like the weights rather than the runtime slack."""
    if not get_moe_a2a_backend().is_megamoe() or _use_amd_flydsl_mega_moe():
        return
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

    buffers = {}
    for module in model.modules():
        if isinstance(module, DeepseekV2MoE) and is_mega_moe_experts_ready(
            module.experts
        ):
            if _ep_fp8_block_experts(module.experts):
                _attach_ep_fp8_block(module)
            if (
                envs.SGLANG_OPT_MEGA_MOE_FUSED_SHARED_EXPERT.get()
                and module.mega_shared_l1_weights is None
            ):
                shared = _blockwise_shared_weights(module)
                if shared is not None:
                    module.mega_shared_l1_weights, module.mega_shared_l2_weights = (
                        shared
                    )
            buf = _mega_moe_buffer(module)
            buffers[id(buf)] = buf
    if envs.SGLANG_OPT_MEGA_MOE_FUSED_SHARED_EXPERT.get():
        num_fused = sum(
            isinstance(m, DeepseekV2MoE) and m.mega_shared_l1_weights is not None
            for m in model.modules()
        )
        logger.info(f"MegaMoE runs the shared expert in-kernel in {num_fused} layers")
    if buffers:
        logger.info(
            "MegaMoE symmetric buffers resident before KV cache sizing: "
            f"{len(buffers)}, "
            f"{sum(b.buffer.nbytes for b in buffers.values()) / (1 << 30):.2f} GB"
        )
    if _is_mega_moe_localization_enabled():
        # Localization (re)started the MLOPart helper. The stop on buffer creation
        # misses a reused buffer (MTP draft) and one created at the first forward.
        _destroy_mega_moe_localizer()


MEGA_MOE_INPUT_TAG = "_mega_moe_input_in_buffer"


class MegaMoeInput(NamedTuple):
    buf: SymmBuffer
    num_tokens: int
    x: torch.Tensor
    routed_sf: torch.Tensor
    shared_sf: torch.Tensor
    shared_block_m: int

    def views(self):
        return (self.x, self.routed_sf, self.shared_sf, self.shared_block_m)

    def mark(self, rows: torch.Tensor) -> None:
        setattr(rows, MEGA_MOE_INPUT_TAG, (self.buf, self.num_tokens))


def _mega_moe_input_in_buffer(rows: torch.Tensor, buf, num_tokens: int) -> bool:
    tag = getattr(rows, MEGA_MOE_INPUT_TAG, None)
    return tag is not None and tag[0] is buf and tag[1] == num_tokens


def mega_moe_input_target(
    moe: DeepseekV2MoE, hidden_states: torch.Tensor, forward_batch
) -> Optional[MegaMoeInput]:
    if not (
        should_use_mega_gate(moe, hidden_states, forward_batch)
        and get_moe_a2a_backend().is_megamoe()
        and is_mega_moe_experts_ready(moe.experts)
        and moe.mega_shared_l1_weights is not None
        and _mega_moe_mma_type(moe.experts) == "fp8xfp4"
    ):
        return None
    import deep_gemm

    buf = _mega_moe_buffer(moe)
    num_tokens = hidden_states.shape[0]
    x = buf.x[:num_tokens]
    if x.dtype != torch.float8_e4m3fn:
        x = x.view(torch.float8_e4m3fn)
    routed_sf = buf.x_sf[:num_tokens]
    if not routed_sf.is_contiguous():
        return None
    shared_block_m = deep_gemm.get_block_m_for_mega_moe(
        num_ranks=buf.group.size(),
        num_experts=buf.num_experts,
        num_max_tokens_per_rank=buf.num_max_tokens_per_rank,
        num_tokens=num_tokens,
        num_topk=buf.num_topk,
        mma_type=buf.mma_type,
        global_num_tokens=_mega_moe_global_tokens_hint(buf),
    )
    return MegaMoeInput(
        buf,
        num_tokens,
        x,
        routed_sf,
        buf.shared_l1_acts_sf[:num_tokens],
        shared_block_m,
    )


def _run_mega_routed(
    moe: DeepseekV2MoE,
    hidden_states: torch.Tensor,
    forward_batch: Optional[ForwardBatch],
    input_ids_global: Optional[torch.Tensor],
    num_tokens: int,
    eplb_load_row: Optional[torch.Tensor] = None,
    reserved_num_sms: int = 0,
) -> torch.Tensor:
    hidden_size = moe.config.hidden_size
    buf = _mega_moe_buffer(moe)

    routing = None
    if should_use_mega_gate(moe, hidden_states, forward_batch):
        import deep_gemm

        with _configure_mega_moe_deep_gemm_num_sms(deep_gemm, reserved_num_sms):
            routing = run_mega_gate(
                moe,
                hidden_states,
                input_ids_global,
                # Only the fp8xfp4 pre-dispatch can skip its top-k copy (kCopyTopk).
                buf if _mega_moe_mma_type(moe.experts) == "fp8xfp4" else None,
                forward_batch,
            )

    use_ep = _use_ep_fp8_block(moe, num_tokens)
    pre_dispatched = False
    if routing is not None:
        topk_ids = routing.topk_ids
        topk_weights = routing.topk_weights
        routed_scaling_factor = routing.routed_scaling_factor
    elif num_tokens > 0:
        router_logits = moe.gate(hidden_states, forward_batch=forward_batch)
        topk_kwargs = {"input_ids": input_ids_global} if moe.is_hash else {}
        if (
            not moe.is_hash
            and getattr(moe.gate, "e_score_correction_bias_vl", None) is not None
        ):
            topk_output = vision_topk(
                moe,
                router_logits,
                input_ids_global,
            )
        elif not use_ep and _fused_route_pre_dispatch(
            moe, hidden_states, router_logits, buf
        ):
            pre_dispatched = True
            topk_output = None
        else:
            topk_output = moe.topk(
                hidden_states,
                router_logits,
                **topk_kwargs,
            )
        topk_ids = None if pre_dispatched else topk_output.topk_ids
        topk_weights = None if pre_dispatched else topk_output.topk_weights
    else:
        topk_ids = None
        topk_weights = None
    if routing is None:
        routed_scaling_factor = (
            1.0
            if moe.routed_scaling_factor_fused_in_topk
            else float(moe.routed_scaling_factor)
        )

    if use_ep:
        return _run_ep_fp8_block(
            moe.experts, hidden_states, topk_ids, topk_weights, routed_scaling_factor
        )

    return run_mega_routed_experts(
        moe.experts,
        hidden_states,
        topk_ids,
        topk_weights,
        hidden_size=hidden_size,
        intermediate_size=moe.config.moe_intermediate_size,
        top_k=moe.config.num_experts_per_tok + moe.num_fused_shared_experts,
        num_tokens=num_tokens,
        activation_clamp=moe.experts.moe_runner_config.swiglu_limit,
        routed_scaling_factor=routed_scaling_factor,
        num_shared_experts=(
            0 if moe.mega_shared_l1_weights is None else moe.n_shared_experts
        ),
        shared_l1_weights=moe.mega_shared_l1_weights,
        shared_l2_weights=moe.mega_shared_l2_weights,
        routing_in_buffer=routing is not None and routing.in_buffer,
        buf=buf,
        eplb_load_row=eplb_load_row,
        pre_dispatched=pre_dispatched,
        reserved_num_sms=reserved_num_sms,
    )


def _fused_route_bias(moe: DeepseekV2MoE) -> Optional[torch.Tensor]:
    """The fp32 correction bias when the layer's static config is one the fused
    MegaMoE front reproduces, else None; decided once per layer."""
    cache = moe.__dict__
    if "_fused_route_bias" in cache:
        return cache["_fused_route_bias"]
    topk = moe.topk
    config = getattr(topk, "topk_config", None)
    bias = None if config is None else config.correction_bias
    eligible = (
        bias is not None
        and bias.dtype == torch.float32
        and bias.ndim == 1
        and _device_sm // 10 == 10
        and not moe.is_hash
        and moe.mega_shared_l1_weights is None
        and _mega_moe_mma_type(moe.experts) == "fp8xfp8"
        # the fused front quantizes in 32-element groups only
        and not moe.experts._mega_moe_blockwise_128
        and config.aot_gate_numerics
        and config.use_grouped_topk
        and config.num_expert_group == 1
        and config.scoring_func == "sigmoid"
        and config.num_shared_topk_slots == 0
        and config.custom_routing_function is None
        and not topk.enable_waterfill
        and topk.waterfill_balancer is None
        and not topk.is_torch_compile
    )
    cache["_fused_route_bias"] = bias if eligible else None
    return cache["_fused_route_bias"]


def _fused_route_pre_dispatch(
    moe: DeepseekV2MoE,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    buf,
) -> bool:
    """Route + mask + pre-dispatch straight into ``buf`` in one launch (GLM-5).

    Returns False, having written nothing, unless the result is bitwise what
    moe.topk followed by mega_moe_pre_dispatch would leave in the buffer."""
    from sglang.kernels.ops.moe import sigmoid_topk_mega_pre_dispatch as fused
    from sglang.srt.layers.moe.topk import routing_simulation_enabled
    from sglang.srt.runtime_context import get_exec
    from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer

    bias = _fused_route_bias(moe)
    if bias is None:
        return False
    topk = moe.topk
    config = topk.topk_config
    if (
        routing_simulation_enabled()
        or (
            config.allow_routed_experts_capture
            and get_global_experts_capturer() is not None
        )
        or get_exec().moe.expert_distribution_recorder_mode is not None
    ):
        return False
    num_token_non_padded, dispatch_info = topk.routing_inputs()
    if dispatch_info is not None:
        return False
    if not (
        fused.covered(
            router_logits, bias, config.top_k, hidden_states, num_token_non_padded
        )
        and fused.available()
    ):
        return False
    fused.sigmoid_topk_mega_pre_dispatch(
        router_logits,
        bias,
        hidden_states,
        buf.x,
        buf.x_sf,
        buf.topk_idx,
        buf.topk_weights,
        renormalize=config.renormalize,
        routed_scaling_factor=(
            1.0
            if config.routed_scaling_factor is None
            else config.routed_scaling_factor
        ),
        apply_scale=bool(config.apply_routed_scaling_factor_on_output),
        topk_weight_scale=(
            1.0
            if moe.routed_scaling_factor_fused_in_topk
            else float(moe.routed_scaling_factor)
        ),
        num_token_non_padded=num_token_non_padded,
    )
    return True


def _local_eplb_load_row(moe: DeepseekV2MoE) -> Optional[torch.Tensor]:
    # MegaMoE adds the rows each local expert receives to this rank's slice of the
    # physical count row; the cross-rank sum at dump time gives the global counts.
    if (
        _device_sm == 90
        or _mega_moe_mma_type(moe.experts) != "fp8xfp4"
        # Per-rank shared slots are physical experts EPLB does not know about.
        or moe.num_fused_shared_experts > 0
    ):
        return None
    from sglang.srt.runtime_context import get_parallel

    group = get_parallel().moe_ep_group.device_group
    return (
        get_global_expert_distribution_recorder().get_current_pass_local_count_buffer(
            num_experts=moe.experts.num_experts,
            ep_rank=group.rank(),
            ep_size=group.size(),
        )
    )


def run_mega_routed_experts(
    experts,
    hidden_states: torch.Tensor,
    topk_ids: Optional[torch.Tensor],
    topk_weights: Optional[torch.Tensor],
    *,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    num_tokens: int,
    activation_clamp: Optional[float] = None,
    routed_scaling_factor: float = 1.0,
    activation: str = "swiglu",
    activation_alpha: Optional[float] = None,
    num_shared_experts: int = 0,
    shared_l1_weights=None,
    shared_l2_weights=None,
    routing_in_buffer: bool = False,
    buf: Optional[SymmBuffer] = None,
    eplb_load_row: Optional[torch.Tensor] = None,
    pre_dispatched: bool = False,
    reserved_num_sms: int = 0,
) -> torch.Tensor:
    # Rows are this rank's tokens; the returned rows are fully combined.
    import deep_gemm

    from sglang.srt.runtime_context import get_parallel

    num_max_tokens_per_rank = (
        envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
    )
    assert num_tokens <= num_max_tokens_per_rank, (
        f"mega MoE: num_tokens={num_tokens} exceeds cap "
        f"SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK="
        f"{num_max_tokens_per_rank}; raise the env var or lower "
        f"--cuda-graph-max-bs-decode / --chunked-prefill-size accordingly"
    )

    mma_type = _mega_moe_mma_type(experts)
    if _is_sail and activation == "swigluoai":
        activation = "swiglu_oai"
    if buf is None:
        buf = _get_mega_moe_symm_buffer(
            get_parallel().moe_ep_group.device_group,
            num_experts=experts.num_experts,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            num_topk=top_k,
            hidden=hidden_size,
            intermediate_hidden=intermediate_size,
            num_shared_experts=num_shared_experts,
            mma_type=mma_type,
            activation=activation,
            sf_gran_k=_mega_moe_blockwise_gran_k(experts),
        )

    topk_ids_dtype = torch.int64 if _is_sail else torch.int32
    if pre_dispatched:
        assert num_tokens > 0 and _device_sm != 90 and mma_type == "fp8xfp8"
        assert shared_l1_weights is None
        topk_ids_in = topk_weights_in = None
    elif routing_in_buffer:
        assert num_tokens > 0 and _device_sm != 90 and mma_type == "fp8xfp4"
        topk_ids_in = topk_weights_in = None
    elif num_tokens > 0:
        topk_ids_in = topk_ids.to(topk_ids_dtype)
        topk_weights_in = topk_weights.to(torch.float32)
    else:
        topk_ids_in = hidden_states.new_empty((0, top_k), dtype=topk_ids_dtype)
        topk_weights_in = hidden_states.new_empty((0, top_k), dtype=torch.float32)

    if _device_sm == 90 and not _is_sail:
        return run_sm90_mega_routed(
            experts,
            hidden_states,
            topk_ids_in,
            topk_weights_in,
            buf,
            num_tokens,
            hidden_size=hidden_size,
            activation_clamp=activation_clamp,
            routed_scaling_factor=routed_scaling_factor,
        )

    # Both FP8 types go through the JIT pre-dispatch below, which folds the scale
    # in-kernel; scaling here as well would apply it twice.
    jit_pre_dispatch = not _is_sail and mma_type in ("fp8xfp4", "fp8xfp8")
    if routed_scaling_factor != 1.0:
        assert not routing_in_buffer
        if not jit_pre_dispatch:
            topk_weights_in = topk_weights_in * routed_scaling_factor

    if mma_type == SM80_INT8_MMA_TYPE:
        return run_sm80_mega_routed(
            experts,
            hidden_states,
            topk_ids_in,
            topk_weights_in,
            buf,
            num_tokens,
            hidden_size=hidden_size,
            activation=activation,
            activation_clamp=activation_clamp,
        )

    global_num_tokens = _mega_moe_global_tokens_hint(buf)
    fp8_gran_k = _mega_moe_blockwise_gran_k(experts) or 32
    mega_kwargs = {"recipe": (1, 1, fp8_gran_k)}
    if _is_sail:
        deep_gemm.mega_moe_pre_dispatch(
            hidden_states.contiguous(),
            topk_ids_in.contiguous(),
            topk_weights_in.contiguous(),
            buf.x,
            buf.x_sf,
            buf.topk_idx,
            buf.topk_weights,
            num_tokens=num_tokens,
            group_size=0 if mma_type == "fp8xfp8_channelwise" else 32,
            mma_type=_ppu_mega_moe_mma_type(mma_type),
        )
        if mma_type != "mxf4xmxf4":
            mega_kwargs = {}
    elif mma_type == "nvfp4xnvfp4":
        # Per-token outer scales go to buf.x_scales; the kernel folds them with
        # the per-expert alphas in the L1 / L2 epilogues.
        deep_gemm.mega_moe_pre_dispatch(
            hidden_states,
            topk_ids_in,
            topk_weights_in,
            buf.x,
            buf.x_sf,
            buf.topk_idx,
            buf.topk_weights,
            num_tokens=num_tokens,
            group_size=16,
            mma_type=mma_type,
            buf_x_scales=buf.x_scales,
        )
        mega_kwargs = {
            "recipe": (1, 1, 16),
            "use_x_scales": True,
            "l1_alphas": experts.mega_l1_alphas,
            "l2_alphas": experts.mega_l2_alphas,
            "l2_act_scales": experts.mega_l2_act_scales,
        }
    elif mma_type == "mxf4xmxf4":
        # FP4 path goes through DeepGEMM's mega_moe_pre_dispatch which
        # handles the E2M1 packing variant. The jit implementation
        # only emits FP8.
        deep_gemm.mega_moe_pre_dispatch(
            hidden_states,
            topk_ids_in,
            topk_weights_in,
            buf.x,
            buf.x_sf,
            buf.topk_idx,
            buf.topk_weights,
            num_tokens=num_tokens,
            group_size=32,
            mma_type=_ppu_mega_moe_mma_type(mma_type) if _is_sail else mma_type,
        )
    else:
        shared_block_m = 0
        if shared_l1_weights is not None:
            shared_block_m = deep_gemm.get_block_m_for_mega_moe(
                num_ranks=buf.group.size(),
                num_experts=buf.num_experts,
                # DeepGEMM rounds the requested capacity up for its buffer.
                num_max_tokens_per_rank=buf.num_max_tokens_per_rank,
                # Match the non-null output allocation passed to DeepGEMM.
                num_tokens=max(num_tokens, 1),
                num_topk=buf.num_topk,
                mma_type=buf.mma_type,
                global_num_tokens=global_num_tokens,
            )
        if not pre_dispatched and not (
            routing_in_buffer
            and _mega_moe_input_in_buffer(hidden_states, buf, num_tokens)
        ):
            mega_moe_pre_dispatch(
                hidden_states,
                buf.topk_idx if routing_in_buffer else topk_ids_in,
                buf.topk_weights if routing_in_buffer else topk_weights_in,
                buf.x,
                buf.x_sf,
                buf.topk_idx,
                buf.topk_weights,
                quant_group_size=fp8_gran_k,
                shared_x_sf=(
                    buf.shared_l1_acts_sf if shared_l1_weights is not None else None
                ),
                shared_block_m=shared_block_m,
                copy_topk=not routing_in_buffer,
                topk_weight_scale=routed_scaling_factor,
            )

    weight_layout = getattr(experts, "_mega_moe_weight_layout", None)
    if weight_layout is None and experts._mega_moe_trtllm_layout:
        weight_layout = "trtllm"
    if weight_layout is not None:
        mega_kwargs["weight_layout"] = weight_layout
    if global_num_tokens is not None and not _is_sail:
        mega_kwargs["global_num_tokens"] = global_num_tokens
    if eplb_load_row is not None:
        mega_kwargs["cumulative_local_expert_recv_stats"] = eplb_load_row

    # Allocate at least one row so y has a non-null CUDA data_ptr;
    # the DeepGEMM tvm-ffi binding rejects nullptr in convert_to_torch_tensor().
    y = torch.empty(
        (num_tokens if _is_sail else max(num_tokens, 1), hidden_size),
        dtype=torch.bfloat16,
        device=hidden_states.device,
    )
    kernel_kwargs = {
        "activation": activation,
        "activation_clamp": activation_clamp,
        "fast_math": True,
        **mega_kwargs,
    }
    if _is_sail and activation_alpha is not None:
        kernel_kwargs["activation_alpha"] = activation_alpha
    if not _is_sail:
        # PPU's fp4_fp4_mega_moe takes the shared experts outside the kernel.
        kernel_kwargs["shared_l1_weights"] = shared_l1_weights
        kernel_kwargs["shared_l2_weights"] = shared_l2_weights
    with _configure_mega_moe_deep_gemm_num_sms(deep_gemm):
        if _is_sail:
            kernel_name = {
                "mxf4xmxf4": "fp4_fp4_mega_moe",
                "fp8xmxfp4": "fp8_fp4_mega_moe",
                "bf16xmxfp4": "bf16_fp4_mega_moe",
                "fp8xfp8_channelwise": "fp8_fp8_mega_moe",
            }[mma_type]
            mega_moe_kernel = getattr(deep_gemm, kernel_name)
        else:
            mega_moe_kernel = deep_gemm.fp8_fp4_mega_moe
        mega_moe_kernel(
            y,
            experts.mega_l1_weights,
            experts.mega_l2_weights,
            buf,
            **kernel_kwargs,
        )
    return y[:num_tokens]


def _mega_moe_global_tokens_hint(buf) -> Optional[int]:
    counts = get_dp_global_num_tokens()
    if not counts or buf.group.size() % len(counts) != 0:
        return None
    if get_is_capture_mode() or is_dsa_enable_prefill_cp():
        return None
    return min(int(sum(counts)), buf.group.size() * buf.num_max_tokens_per_rank)


def _interleave_mega_moe_gate_up(t: torch.Tensor, gran: int = 8) -> torch.Tensor:
    # Match DeepGEMM's L1 gate/up layouts. FP8 activations use contiguous
    # gran-8 chunks; packed MXFP4 activations use even/odd gran-16 chunks.
    num_groups, n, *rest = t.shape
    half = n // 2
    gate = t[:, :half].reshape(num_groups, half // gran, gran, *rest)
    up = t[:, half:].reshape(num_groups, half // gran, gran, *rest)
    if gran == 16:
        result = torch.cat(
            [gate[:, :, 0::2], up[:, :, 0::2], gate[:, :, 1::2], up[:, :, 1::2]],
            dim=2,
        ).reshape(num_groups, n, *rest)
    else:
        result = torch.stack([gate, up], dim=2).reshape(num_groups, n, *rest)
    return torch.empty_like(t).copy_(result)


def _transpose_mega_moe_sf_for_utccp(sf: torch.Tensor) -> torch.Tensor:
    num_groups, mn, packed_sf_k = sf.shape
    assert sf.dtype == torch.int and mn % 128 == 0
    result = (
        sf.reshape(num_groups, -1, 4, 32, packed_sf_k)
        .transpose(2, 3)
        .reshape(num_groups, mn, packed_sf_k)
    )
    return torch.empty_like(sf).copy_(result)


def _mega_moe_sf_as_fp32(sf: torch.Tensor) -> torch.Tensor:
    """Scale factor as fp32 multipliers, whatever form the quantizer left it in.

    MXFP4 experts carry fp32 per-32 scales; MXFP8 experts carry UE8M0 exponent
    bytes (``format_ue8m0``), which `transform_sf_into_required_layout` takes as
    fp32 powers of two.
    """
    if sf.dtype == torch.uint8:
        return (sf.to(torch.int32) << 23).view(torch.float32)
    return sf


def build_mega_moe_experts_weights(experts) -> None:
    if _use_amd_flydsl_mega_moe():
        from sglang.srt.layers.moe.mega_moe_flydsl import (
            build_mega_moe_experts_weights as build_flydsl_mega_moe_weights,
        )

        build_flydsl_mega_moe_weights(experts)
        return

    from deep_gemm import (
        transform_sf_into_required_layout,
    )

    if getattr(experts, "_mega_moe_weights_built", False):
        return

    mma_type = _mega_moe_mma_type(experts)
    w13 = experts.w13_weight.data
    w13_sf_fp32 = _mega_moe_sf_as_fp32(experts.w13_weight_scale_inv.data)
    w2 = experts.w2_weight.data
    w2_sf_fp32 = _mega_moe_sf_as_fp32(experts.w2_weight_scale_inv.data)

    num_groups, n1, packed_k1 = w13.shape
    # Packed E2M1 weights hold two K elements per byte; E4M3 holds one.
    k1 = packed_k1 * (1 if mma_type == "fp8xfp8" else 2)
    check_mega_moe_shapes(hidden=k1, intermediate=n1 // 2, mma_type=mma_type)
    _, n2, packed_k2 = w2.shape
    k2 = packed_k2 * (1 if mma_type == "fp8xfp8" else 2)

    w13_sf = transform_sf_into_required_layout(
        w13_sf_fp32,
        mn=n1,
        k=k1,
        recipe=(1, 32),
        num_groups=num_groups,
        disable_ue8m0_cast=False,
    )
    w2_sf = transform_sf_into_required_layout(
        w2_sf_fp32,
        mn=n2,
        k=k2,
        recipe=(1, 32),
        num_groups=num_groups,
        disable_ue8m0_cast=False,
    )

    # Build the interleaved L1 weight + scale once; share the weight buffer
    # between `w13_weight.data` (normal deep-ep path) and `mega_l1_weights[0]`
    # (mega moe path). Mega moe additionally needs a UTCCP-transposed scale;
    # the deep-ep path consumes the non-transposed interleaved scale and a
    # swizzle-aware activation kernel. L2 weight is untouched by the mega
    # transform, so the existing `w2_weight.data` is shared directly.
    gran = 16 if mma_type == "mxf4xmxf4" else 8
    w13_sf_interleaved = _interleave_mega_moe_gate_up(w13_sf, gran=gran)
    w13_sf_utccp = _transpose_mega_moe_sf_for_utccp(w13_sf_interleaved)
    w2_sf_utccp = _transpose_mega_moe_sf_for_utccp(w2_sf)
    w13_interleaved = _interleave_mega_moe_gate_up(w13, gran=gran)

    localize = _is_mega_moe_localization_enabled()
    mega_l1, mega_l2 = w13_interleaved, w2
    if localize:
        import deep_gemm

        # (domains, experts, N / domains, K) for the kernel; the parameters get the
        # expert-major view of the same memory.
        mega_l1, mega_l2 = deep_gemm.localize(mega_l1), deep_gemm.localize(mega_l2)
        w13_interleaved, w2 = mega_l1.transpose(0, 1), mega_l2.transpose(0, 1)
        experts._mega_moe_no_fallback = True

    experts.w13_weight.data = w13_interleaved
    experts.w2_weight.data = w2
    experts.w13_weight_scale_inv.data = w13_sf_interleaved
    experts.w2_weight_scale_inv.data = w2_sf
    experts.w13_weight_scale_inv.format_ue8m0 = True
    experts.w2_weight_scale_inv.format_ue8m0 = True

    _set_mega_moe_weights(experts, mega_l1, w13_sf_utccp, mega_l2, w2_sf_utccp)
    if localize:
        del w13, w13_sf, w13_sf_fp32, w2_sf_fp32
        torch.cuda.empty_cache()


def _set_mega_moe_weights(experts, l1, l1_sf, l2, l2_sf) -> None:
    experts.mega_l1_weights = (l1, l1_sf)
    experts.mega_l2_weights = (l2, l2_sf)
    # EPLB moves each expert's slice of every parameter, so the UTCCP copies
    # move with the scales they are transposed from.
    experts.register_parameter(
        "mega_w13_weight_scale_utccp", torch.nn.Parameter(l1_sf, requires_grad=False)
    )
    experts.register_parameter(
        "mega_w2_weight_scale_utccp", torch.nn.Parameter(l2_sf, requires_grad=False)
    )
    experts._mega_moe_weights_built = True


def build_mega_moe_block_fp8_experts_weights(experts, weight_block_size) -> None:
    """Block-128 FP8 experts on the fp8xfp8 MegaMoE kernel, reading the
    checkpoint (TRT-LLM DeepSeekFp8) weight tensors in place.

    The MX MMA multiplies UE8M0 scales, so non-power-of-two block scales are
    first requantized to power-of-two ones (still fp32, block-128). Only the
    kernel's per-(row, 32-K) scale tensors are new. With
    SGLANG_OPT_DEEPGEMM_MEGA_MOE_MXFP8_LAYOUT the same weights are rewritten
    into the FlashInfer trtllm-gen MXFP8 layout instead, which FlashInfer's
    MXFP8 MoE can read too.
    """
    from deep_gemm import transform_sf_into_required_layout

    from sglang.srt.layers.quantization.fp8_utils import (
        block_fp8_scale_to_e8m0_128,
        block_quant_dequant,
        quant_weight_ue8m0,
    )

    assert list(weight_block_size) == [128, 128], weight_block_size
    use_mxfp8_layout = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_MXFP8_LAYOUT.get()
    blockwise_128 = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_BLOCKWISE_128.get()
    if blockwise_128:
        import inspect

        import deep_gemm

        if (
            "recipe"
            not in inspect.signature(deep_gemm.get_symm_buffer_for_mega_moe).parameters
        ):
            raise RuntimeError(
                "SGLANG_OPT_DEEPGEMM_MEGA_MOE_BLOCKWISE_128 needs a DeepGEMM with MegaMoE blockwise-128 "
                "(sgl-project/DeepGEMM#150, on its dev branch after 0.2.9)"
            )
    assert not (use_mxfp8_layout and blockwise_128), (
        "SGLANG_OPT_DEEPGEMM_MEGA_MOE_MXFP8_LAYOUT and SGLANG_OPT_DEEPGEMM_MEGA_MOE_BLOCKWISE_128 are exclusive"
    )
    sfs = []
    for weight, scale in (
        (experts.w13_weight, experts.w13_weight_scale_inv),
        (experts.w2_weight, experts.w2_weight_scale_inv),
    ):
        assert scale.dtype == torch.float32, scale.dtype
        num_groups, n, k = weight.shape
        if block_fp8_scale_to_e8m0_128(scale.data) is None:
            for e in range(0, num_groups, 8):
                w, s = quant_weight_ue8m0(
                    block_quant_dequant(
                        weight.data[e : e + 8],
                        scale.data[e : e + 8],
                        [128, 128],
                        torch.bfloat16,
                    ),
                    [128, 128],
                )
                weight.data[e : e + 8].copy_(w)
                scale.data[e : e + 8].copy_(s)
        if use_mxfp8_layout:
            e8m0 = block_fp8_scale_to_e8m0_128(scale.data).view(torch.uint8)
            sfs.append(
                e8m0.repeat_interleave(128, dim=-2)[..., :n, :]
                .repeat_interleave(4, dim=-1)[..., : k // 32]
                .contiguous()
            )
            continue
        if blockwise_128:
            sfs.append(
                transform_sf_into_required_layout(
                    scale.data,
                    mn=n,
                    k=k,
                    recipe=(128, 128),
                    num_groups=num_groups,
                    disable_ue8m0_cast=False,
                )
            )
            continue
        sfs.append(
            transform_sf_into_required_layout(
                scale.data.repeat_interleave(4, dim=-1)[..., : k // 32],
                mn=n,
                k=k,
                recipe=(128, 32),
                num_groups=num_groups,
                disable_ue8m0_cast=False,
            )
        )
    _, n2, k = experts.w13_weight.shape
    check_mega_moe_shapes(hidden=k, intermediate=n2 // 2, mma_type="fp8xfp8")
    # DeepGEMM's blockwise-128 L2 quantizes 128-column groups across a 2-CTA cluster
    assert not blockwise_128 or (k % 512 == 0 and (n2 // 2) % 512 == 0), (
        f"MegaMoE blockwise-128 needs hidden ({k}) and intermediate ({n2 // 2}) multiples of 512"
    )
    experts._mega_moe_blockwise_128 = blockwise_128
    if use_mxfp8_layout:
        _build_mega_moe_mxfp8_layout_experts(experts, *sfs)
        return
    if _is_mega_moe_localization_enabled():
        _localize_trtllm_fp8_experts(experts)
    experts._mega_moe_weight_layout = "gate_up_concat"
    _set_mega_moe_weights(
        experts,
        experts.w13_weight.data,
        _transpose_mega_moe_sf_for_utccp(_interleave_mega_moe_gate_up(sfs[0])),
        experts.w2_weight.data,
        _transpose_mega_moe_sf_for_utccp(sfs[1]),
    )
    experts._mega_moe_trtllm_layout = True
    experts._mega_moe_no_fallback = True


def build_mega_moe_mxfp8_checkpoint_experts(experts) -> None:
    """MXFP8 checkpoint experts under SGLANG_OPT_DEEPGEMM_MEGA_MOE_MXFP8_LAYOUT: their per-32 UE8M0 scales already
    are the layout's, so they are rewritten in place like the block-FP8 experts' expanded ones."""
    _, n2, k = experts.w13_weight.shape
    check_mega_moe_shapes(hidden=k, intermediate=n2 // 2, mma_type="fp8xfp8")
    _build_mega_moe_mxfp8_layout_experts(
        experts,
        w13_sf=experts.w13_weight_scale_inv.data,
        w2_sf=experts.w2_weight_scale_inv.data,
    )


def _build_mega_moe_mxfp8_layout_experts(experts, w13_sf, w2_sf) -> None:
    """Rewrite the experts in place into the FlashInfer trtllm-gen MXFP8 layout
    (up/gate interleaved and 32-row shuffled, UE8M0 scales in 128x4 atoms) and
    point MegaMoE at those tensors: no MegaMoE-only copy is kept."""
    from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
        align_mxfp8_moe_weights_for_flashinfer_trtllm,
    )

    # The loader puts W13 as [gate; up] here and as [up; gate] under the trtllm
    # runner, which is what the trtllm-gen layout is built from.
    num_experts, n2, k = experts.w13_weight.shape
    experts.w13_weight.data = (
        experts.w13_weight.data.view(num_experts, 2, n2 // 2, k)
        .flip(1)
        .reshape(num_experts, n2, k)
    )
    experts.w13_weight_scale_inv.data = (
        w13_sf.view(num_experts, 2, n2 // 2, -1).flip(1).reshape(num_experts, n2, -1)
    )
    experts.w2_weight_scale_inv.data = w2_sf
    torch.cuda.empty_cache()
    align_mxfp8_moe_weights_for_flashinfer_trtllm(experts)
    if _is_mega_moe_localization_enabled():
        import deep_gemm

        experts.w13_weight.data = deep_gemm.localize_rows(experts.w13_weight.data)
        experts.w2_weight.data = deep_gemm.localize_rows(experts.w2_weight.data)
        torch.cuda.empty_cache()
    # The scale bytes are already 128x4 atoms; DeepGEMM takes them as int32 words.
    experts.mega_l1_weights = (
        experts.w13_weight.data,
        experts.w13_weight_scale_inv.data.view(torch.int32),
    )
    experts.mega_l2_weights = (
        experts.w2_weight.data,
        experts.w2_weight_scale_inv.data.view(torch.int32),
    )
    experts._mega_moe_weights_built = True
    experts._mega_moe_weight_layout = "row_shuffled"
    experts._mega_moe_no_fallback = True


def _localize_trtllm_fp8_experts(experts) -> None:
    """Mega MoE gives domain d the L1 columns [d * I / 2, (d + 1) * I / 2), whose gate
    and up rows sit in both halves of `[gate; up]`, so each half is split on its own."""
    import deep_gemm

    w13 = experts.w13_weight.data
    num_experts, n2, k = w13.shape
    experts.w13_weight.data = deep_gemm.localize_rows(
        w13.view(num_experts, 2, n2 // 2, k)
    ).view(num_experts, n2, k)
    experts.w2_weight.data = deep_gemm.localize_rows(experts.w2_weight.data)
    del w13
    torch.cuda.empty_cache()


def build_mega_moe_shared_weights(
    shared_experts,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    from deep_gemm import transform_weights_for_mega_moe

    gate_up_proj, down_proj = shared_experts.gate_up_proj, shared_experts.down_proj
    # L1 is copied interleaved (2*moe_intermediate*hidden FP8 bytes per layer).
    # Without localization the original stays for the forward_normal fallback
    # above the token cap; with it, both originals are freed below.
    l1, l2 = transform_weights_for_mega_moe(
        (gate_up_proj.weight.data, _transform_mega_moe_shared_sf(gate_up_proj)),
        (down_proj.weight.data, _transform_mega_moe_shared_sf(down_proj)),
    )
    if _is_mega_moe_localization_enabled():
        import deep_gemm

        l1 = (deep_gemm.localize(l1[0]), l1[1])
        l2 = (deep_gemm.localize(l2[0]), l2[1])
        gate_up_proj.weight.data = gate_up_proj.weight.data.new_empty(0)
        down_proj.weight.data = down_proj.weight.data.new_empty(0)
        torch.cuda.empty_cache()
    return l1, l2


def _is_mega_moe_localization_enabled() -> bool:
    return (
        envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_LOCALIZE.get()
        and _device_sm in [100, 103, 107]
        and _is_deep_gemm_localization_available()
    )


@functools.cache
def _is_deep_gemm_localization_available() -> bool:
    import deep_gemm

    available = deep_gemm.is_localization_available()
    if not available:
        logger.warning(
            "SGLANG_OPT_DEEPGEMM_MEGA_MOE_LOCALIZE is set, but DeepGEMM has no "
            "locality domains on this GPU (no CUDA 13.4 support or MLOPart helper); "
            "Mega MoE weights are not localized."
        )
    return available


def _transform_mega_moe_shared_sf(linear) -> torch.Tensor:
    from deep_gemm import transform_sf_into_required_layout

    from sglang.srt.layers.quantization.fp8_utils import inverse_transform_scale_ue8m0

    n, k = linear.weight.shape
    sf = linear.weight_scale_inv.data
    if sf.dtype == torch.int32:
        # Requantized for the DeepGEMM linear runner.
        sf = inverse_transform_scale_ue8m0(sf, mn=n)[:, : k // 128]
        block_m, block_k = 128, 128
    else:
        block_m, block_k = linear.quant_method.quant_config.weight_block_size
    sf = sf.repeat_interleave(block_k // 32, dim=-1)
    if block_m == 128:
        return transform_sf_into_required_layout(
            sf, mn=n, k=k, recipe=(128, 32), disable_ue8m0_cast=False
        )
    if block_m != 1:
        sf = sf.repeat_interleave(block_m, dim=0)
    return transform_sf_into_required_layout(
        sf.unsqueeze(0).contiguous(),
        mn=n,
        k=k,
        recipe=(1, 32),
        num_groups=1,
        disable_ue8m0_cast=False,
    ).squeeze(0)


def build_mega_moe_fp8_block_experts_weights(experts, chunk: int = 16) -> None:
    from deep_gemm import transform_sf_into_required_layout
    from deep_gemm.utils import per_token_cast_to_fp8

    if getattr(experts, "_mega_moe_weights_built", False):
        return
    if chunk <= 0:
        raise ValueError("MegaMoE FP8 weight conversion requires a positive chunk")
    check_mega_moe_shapes(
        hidden=experts.w13_weight.shape[-1],
        intermediate=experts.w13_weight.shape[1] // 2,
        mma_type="fp8xfp8",
    )

    def to_mxfp8(weight, scale_inv, block):
        num_groups, n, k = weight.shape
        out = torch.empty_like(weight)
        sf = torch.empty(
            (num_groups, n, k // 32), dtype=torch.float32, device=weight.device
        )
        for start in range(0, num_groups, chunk):
            end = min(start + chunk, num_groups)
            scale = scale_inv[start:end].repeat_interleave(block[0], dim=1)[:, :n]
            scale = scale.repeat_interleave(block[1], dim=2)[:, :, :k]
            dequant = weight[start:end].float() * scale
            for g in range(end - start):
                out[start + g], sf[start + g] = per_token_cast_to_fp8(
                    dequant[g], use_ue8m0=True, gran_k=32
                )
            del dequant, scale
        packed = transform_sf_into_required_layout(
            sf,
            mn=n,
            k=k,
            recipe=(1, 32),
            num_groups=num_groups,
            disable_ue8m0_cast=False,
        )
        return out, packed

    block = experts.quant_method.quant_config.weight_block_size
    w13, w13_sf = to_mxfp8(
        experts.w13_weight.data, experts.w13_weight_scale_inv.data, block
    )
    w2, w2_sf = to_mxfp8(
        experts.w2_weight.data, experts.w2_weight_scale_inv.data, block
    )
    w13_interleaved = _interleave_mega_moe_gate_up(w13, gran=8)
    w13_sf_interleaved = _interleave_mega_moe_gate_up(w13_sf, gran=8)
    w13_sf_utccp = _transpose_mega_moe_sf_for_utccp(w13_sf_interleaved)
    w2_sf_utccp = _transpose_mega_moe_sf_for_utccp(w2_sf)
    localize = _is_mega_moe_localization_enabled()
    mega_l1, mega_l2 = w13_interleaved, w2
    if localize:
        import deep_gemm

        mega_l1, mega_l2 = deep_gemm.localize(mega_l1), deep_gemm.localize(mega_l2)
        w13_interleaved, w2 = mega_l1.transpose(0, 1), mega_l2.transpose(0, 1)
        experts._mega_moe_weights_localized = True
        experts._mega_moe_no_fallback = True

    experts.w13_weight.data = w13_interleaved
    experts.w2_weight.data = w2
    experts.w13_weight_scale_inv.data = w13_sf_interleaved
    experts.w2_weight_scale_inv.data = w2_sf
    experts.w13_weight_scale_inv.format_ue8m0 = True
    experts.w2_weight_scale_inv.format_ue8m0 = True
    experts.mega_l1_weights = (mega_l1, w13_sf_utccp)
    experts.mega_l2_weights = (mega_l2, w2_sf_utccp)
    # Register the UTCCP copy so EPLB moves it with the untransposed scales.
    experts.register_parameter(
        "mega_w13_weight_scale_utccp",
        torch.nn.Parameter(w13_sf_utccp, requires_grad=False),
    )
    experts.register_parameter(
        "mega_w2_weight_scale_utccp",
        torch.nn.Parameter(w2_sf_utccp, requires_grad=False),
    )
    experts.mega_moe_mma_type = "fp8xfp8"
    experts._mega_moe_weights_built = True
    if localize:
        del w13, w13_sf, w13_sf_interleaved
        torch.cuda.empty_cache()


def forward_mega_moe_local_experts(
    experts,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    group,
    activation_clamp: Optional[float],
    reserved_num_sms: int = 0,
) -> torch.Tensor:
    import deep_gemm

    if not is_mega_moe_experts_ready(experts):
        raise ValueError("Step5 local MegaMoE weights are not supported on this device")
    if group.size() != 1 or experts.num_fused_shared_experts != 0:
        raise ValueError(
            "Step5 local MegaMoE requires a singleton MoE TP group and separate shared experts"
        )
    num_tokens, hidden_size = hidden_states.shape
    num_local = experts._num_local_routed
    expert_offset = experts._expert_storage_rank * num_local
    mma_type = _mega_moe_mma_type(experts)
    activation = (
        "swiglu_step"
        if _is_sail
        and mma_type == "mxf4xmxf4"
        and experts.moe_runner_config.silu_clamp_mode == "post"
        else "swiglu"
    )
    cap = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
    if cap <= 0:
        raise ValueError("MegaMoE local experts require a positive token capacity")
    if num_tokens > cap:
        return torch.cat(
            [
                forward_mega_moe_local_experts(
                    experts,
                    hidden_states[start : start + cap],
                    topk_ids[start : start + cap],
                    topk_weights[start : start + cap],
                    group=group,
                    activation_clamp=activation_clamp,
                )
                for start in range(0, num_tokens, cap)
            ]
        )
    buf = _get_mega_moe_symm_buffer(
        group,
        num_experts=num_local,
        num_max_tokens_per_rank=cap,
        num_topk=topk_ids.shape[1],
        hidden=hidden_size,
        intermediate_hidden=experts.intermediate_size_per_partition,
        mma_type=mma_type,
        activation=activation,
    )
    if is_sail() or _device_sm == 90:
        # Use the PPU/SM90 dispatch ABI and filter IDs by the actual storage shard.
        local_ids = topk_ids.to(torch.int64) - expert_offset
        local_ids = torch.where(
            (local_ids >= 0) & (local_ids < num_local), local_ids, -1
        )
        return run_mega_routed_experts(
            experts,
            hidden_states,
            local_ids,
            topk_weights,
            hidden_size=hidden_size,
            intermediate_size=experts.intermediate_size_per_partition,
            top_k=topk_ids.shape[1],
            num_tokens=num_tokens,
            activation_clamp=activation_clamp,
            activation=activation,
            buf=buf,
        )
    mega_moe_pre_dispatch(
        hidden_states,
        topk_ids.to(torch.int32),
        topk_weights.to(torch.float32),
        buf.x,
        buf.x_sf,
        buf.topk_idx,
        buf.topk_weights,
        quant_group_size=32,
        expert_offset=expert_offset,
        num_local_experts=num_local,
    )
    y = torch.empty(
        (max(num_tokens, 1), hidden_size),
        dtype=torch.bfloat16,
        device=hidden_states.device,
    )
    with _configure_mega_moe_deep_gemm_num_sms(deep_gemm, reserved_num_sms):
        deep_gemm.fp8_fp4_mega_moe(
            y,
            experts.mega_l1_weights,
            experts.mega_l2_weights,
            buf,
            recipe=(1, 1, 32),
            activation="swiglu",
            activation_clamp=activation_clamp,
            fast_math=True,
        )
    return y[:num_tokens]
