"""Opt-in PPU K3.1 VERIFY o_proj GEMM + attention-TP reduce-scatter.

The model owns the sharded-output contract. General RowParallelLinear calls
continue to return their usual shape, including draft, prefill and idle calls.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.communication import k3_sp_collective
from sglang.srt.runtime_context import (
    get_buffer,
    get_exec,
    get_flags,
    get_forward,
    get_parallel,
    get_schedule,
    get_spec,
)
from sglang.srt.utils.device import is_sail

logger = logging.getLogger(__name__)


def _parse_reserve_sm_min_m(default: int | None = None) -> int:
    if default is None:
        return max(0, int(envs.SGLANG_SAIL_K31_O_PROJ_RS_RESERVE_SM_MIN_M.get()))
    raw = os.environ.get("SGLANG_SAIL_K31_O_PROJ_RS_RESERVE_SM_MIN_M", "").strip()
    if not raw:
        return default
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning(
            "Ignoring invalid SGLANG_SAIL_K31_O_PROJ_RS_RESERVE_SM_MIN_M=%r; "
            "using default %d",
            raw,
            default,
        )
        return default


def _parse_small_m_reserved_sms(default: int | None = None) -> int:
    if default is None:
        return max(0, int(envs.SGLANG_SAIL_K31_O_PROJ_RS_SMALL_M_RESERVED_SMS.get()))
    raw = os.environ.get("SGLANG_SAIL_K31_O_PROJ_RS_SMALL_M_RESERVED_SMS", "").strip()
    if not raw:
        return default
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning(
            "Ignoring invalid SGLANG_SAIL_K31_O_PROJ_RS_SMALL_M_RESERVED_SMS=%r; "
            "using default %d",
            raw,
            default,
        )
        return default


def _resolve_eplb_sm_budget(
    num_rows: int,
    *,
    eplb_active: bool,
    phys_sms: int,
    reserved_sms: int,
    min_m: int,
    small_m_reserved_sms: int,
) -> int | None:
    if not eplb_active:
        return None
    if num_rows >= min_m:
        return max(1, phys_sms - reserved_sms)
    if small_m_reserved_sms > 0:
        return max(1, phys_sms - small_m_reserved_sms)
    return None


def _is_eplb_active() -> bool:
    try:
        moe = get_exec().moe
    except Exception:
        return False
    if not (
        getattr(moe, "enable_eplb", False) or getattr(moe, "enable_eplb_async", False)
    ):
        return False
    algo = getattr(moe, "eplb_algorithm", None)
    if algo is not None and not getattr(moe, "enable_eplb_async", False):
        return str(algo).strip().lower() == "incremental"
    return True


def _should_reserve_sms_for_eplb(
    num_rows: int, *, eplb_active: bool, min_m: int
) -> bool:
    return eplb_active and num_rows >= min_m


@dataclass
class _ProjectionCall:
    projection: FusedOProjReduceScatter
    full_rows: int
    shard_lo: int = -1


class _SharedWorkspace:
    def __init__(self, group, max_rows: int, width: int):
        from deep_gemm import (
            fp8_gemm_nt_reduce_scatter,
            get_workspace_for_gemm_reduce_scatter,
        )

        # Collective initialization is deliberately in model construction,
        # before any graph capture. Keep one allocation for all o_proj layers.
        self.workspace = get_workspace_for_gemm_reduce_scatter(
            group.device_group, max_rows, width
        )
        self.gemm = fp8_gemm_nt_reduce_scatter
        self.group = group
        self.max_rows = max_rows
        self.last_stream = None
        self.logged_shapes = set()
        phys_sms = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count
        reserved_sms = max(envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS.get(), 1)
        self.phys_sms = phys_sms
        self.reserved_sms = reserved_sms
        self.max_num_sms = max(1, phys_sms - reserved_sms)
        self.eplb_active = _is_eplb_active()
        self.reserve_sm_min_m = _parse_reserve_sm_min_m()
        self.small_m_reserved_sms = _parse_small_m_reserved_sms()

    def apply(self, x_q, x_scale, weight, weight_scale):
        stream = torch.cuda.current_stream()
        in_capture = torch.cuda.is_current_stream_capturing()
        # The workspace's packet epochs are shared across layers. Preserve
        # their order when switching streams in eager execution; during CUDA
        # graph capture, skip cross-stream wait_stream (which fails with
        # cudaErrorStreamCaptureIsolation if last_stream is outside capture).
        if in_capture:
            self.last_stream = None
        elif self.last_stream is not None and self.last_stream != stream:
            stream.wait_stream(self.last_stream)
        out = torch.empty(
            (x_q.shape[0] // self.group.world_size, weight.shape[0]),
            dtype=torch.bfloat16,
            device=x_q.device,
        )
        # Keep at least one SM free for background IncrementalEPLB sync kernels
        # across all batch shapes when IncrementalEPLB is active; large M shapes
        # reserve the full MegaMoE SM margin to prevent persistent spin-barrier
        # co-residency deadlocks.
        sm_budget = _resolve_eplb_sm_budget(
            x_q.shape[0],
            eplb_active=self.eplb_active,
            phys_sms=self.phys_sms,
            reserved_sms=self.reserved_sms,
            min_m=self.reserve_sm_min_m,
            small_m_reserved_sms=self.small_m_reserved_sms,
        )
        cap_sms = sm_budget is not None
        if cap_sms:
            import deep_gemm

            from sglang.srt.layers.deep_gemm_wrapper.entrypoint import (
                configure_deep_gemm_num_sms,
            )

            target_sms = min(sm_budget, deep_gemm.get_num_sms())
            with configure_deep_gemm_num_sms(target_sms):
                self.gemm(
                    (x_q, x_scale),
                    (weight, weight_scale),
                    out,
                    workspace=self.workspace,
                )
        else:
            self.gemm(
                (x_q, x_scale),
                (weight, weight_scale),
                out,
                workspace=self.workspace,
            )
        if not in_capture:
            self.last_stream = stream
        shape = (x_q.shape[0], weight.shape[0], weight.shape[1])
        if shape not in self.logged_shapes:
            logger.info(
                "PPU K31 fused o_proj GEMM+RS runtime hit M=%d N=%d K=%d TP=%d "
                "attn_tp_rank=%d eplb_sm_cap=%s (eplb=%s min_m=%d cap_sms=%s)",
                *shape,
                self.group.world_size,
                self.group.rank_in_group,
                cap_sms,
                self.eplb_active,
                self.reserve_sm_min_m,
                sm_budget,
            )
            self.logged_shapes.add(shape)
        return out


class FusedOProjReduceScatter:
    def __init__(self, resource: _SharedWorkspace):
        self.resource = resource

    @contextmanager
    def scope(self, forward_batch, full_rows: int):
        mode = forward_batch.forward_mode
        original_mode = getattr(forward_batch, "_original_forward_mode", None)
        call = None
        if (
            mode.is_target_verify()
            and not (original_mode is not None and original_mode.is_idle())
            and 0 < full_rows <= self.resource.max_rows
            and full_rows % self.resource.group.world_size == 0
            and not get_forward().sp_active
        ):
            call = _ProjectionCall(self, full_rows)
        with get_forward().scoped(k31_o_proj_rs_call=call):
            yield call

    def try_apply(self, layer, x_q, x_scale, weight, weight_scale):
        call = get_forward().k31_o_proj_rs_call
        if (
            call is None
            or call.projection is not self
            or call.shard_lo >= 0
            or layer.reduce_results
            or layer.use_decode_attn_tp
            or x_q.ndim != 2
            or x_q.shape[0] != call.full_rows
            or tuple(weight.shape) != (7168, 1536)
            or x_q.shape[1] != weight.shape[1]
            or x_q.dtype != torch.float8_e4m3fn
            or weight.dtype != torch.float8_e4m3fn
            or x_scale.dtype != torch.float32
            or weight_scale.dtype != torch.float32
            or tuple(x_scale.shape) != (call.full_rows, 1)
            or tuple(weight_scale.shape) != (weight.shape[0], 1)
            or not all(t.is_contiguous() for t in (x_q, x_scale, weight, weight_scale))
        ):
            return None
        out = self.resource.apply(x_q, x_scale, weight, weight_scale)
        call.shard_lo = self.resource.group.rank_in_group * out.shape[0]
        return out


def initialize_model(model) -> None:
    """Attach explicit sharded-output capabilities only to eligible main layers."""
    if not envs.SGLANG_SAIL_K31_FUSE_O_PROJ_RS.get() or not is_sail():
        return
    # The loader uses this same scope to stamp FusedMoE.is_draft. DFlash uses
    # its own model class, but other draft architectures may reuse K3's model.
    if get_flags().moe.in_speculative_scope:
        return
    if k3_sp_collective.enabled():
        raise RuntimeError(
            "PPU K31 fused o_proj GEMM+RS cannot use the K3 symmetric-output "
            "wrapper; disable SGLANG_K3_SP_COLLECTIVE"
        )
    config = model.config
    parallel = get_parallel()
    group = parallel.attn_tp_group
    if (
        getattr(config, "dsa_config", None) is None
        or config.attn_res_block_size is None
        or config.hidden_size != 7168
        or model.pp_group.world_size != 1
        or parallel.attn_cp_size != 1
        or parallel.attn_dcp_size != 1
        or group.world_size != 8
    ):
        logger.info(
            "PPU K31 fused o_proj GEMM+RS: unsupported model/topology; fallback"
        )
        return

    from sglang.srt.layers.quantization.online_channelwise_fp8 import (
        OnlineChannelwiseFp8LinearMethod,
    )

    candidates = []
    for layer in model.layers:
        if not getattr(layer, "_sp_moe", False):
            continue
        proj = layer.self_attn.o_proj
        if (
            isinstance(proj.quant_method, OnlineChannelwiseFp8LinearMethod)
            and proj.bias is None
            and not proj.reduce_results
            and tuple(proj.weight.shape) == (7168, 1536)
        ):
            candidates.append((layer, proj))
    if not candidates:
        logger.info("PPU K31 fused o_proj GEMM+RS: no eligible MoE o_proj; fallback")
        return

    graph = get_exec().graph.cuda_graph_config
    graph_bs = (
        max([graph.decode.max_bs or 0, *(graph.decode.bs or [])])
        if graph is not None
        else 0
    )
    if graph_bs <= 0:
        graph_bs = max(
            1, (get_schedule().max_running_requests or 1) // parallel.attn_dp_size
        )
    max_rows = graph_bs * (get_spec().speculative_num_draft_tokens or 1)
    name = (
        f"k31_ppu_o_proj_rs:{group.device_group.group_name}:"
        f"{torch.cuda.current_device()}:{max_rows}:{config.hidden_size}"
    )
    resource = get_buffer(
        name, lambda: _SharedWorkspace(group, max_rows, config.hidden_size)
    )
    for layer, proj in candidates:
        handle = FusedOProjReduceScatter(resource)
        layer._ppu_o_proj_rs = handle
        proj._ppu_o_proj_rs = handle
    logger.info(
        "PPU K31 fused o_proj GEMM+RS initialized layers=%d max_rows=%d TP=%d "
        "attn_tp_rank=%d; graph warmup primes each captured VERIFY shape",
        len(candidates),
        max_rows,
        group.world_size,
        group.rank_in_group,
    )
