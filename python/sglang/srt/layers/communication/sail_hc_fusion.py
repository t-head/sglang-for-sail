"""SAIL SM89 HyperConnection + hierarchical reduce-scatter fusion glue.

Mirror of ``gemma4_ar_fusion.py`` / ``k3_ar_fusion.py``: bridges
``models/qwen4_exp.py`` + ``layers/hyperconnection.py`` to
``kernels/ops/communication/sail_p2p_hc.py`` on top of
``device_communicators/sail_symm_workspace.py``.
"""

from __future__ import annotations

import logging
from functools import partial
from typing import Optional, Tuple

import torch
import torch.distributed as dist

from sglang.kernels.ops.communication.sail_p2p_hc import SailP2PHcOps
from sglang.srt.distributed.device_communicators.sail_symm_workspace import (
    get_sail_symm_workspace,
    is_sail_p2p_supported,
)
from sglang.srt.environ import envs
from sglang.srt.layers.layer_boundary.contracts import ReadoutFusion
from sglang.srt.layers.layer_boundary.layout import SumGroup
from sglang.srt.layers.linear import RowParallelLinear
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
from sglang.srt.runtime_context import get_resources

logger = logging.getLogger(__name__)

_OPS_KEY = "_sail_hc_fusion_ops"
_OPS_DISABLED_KEY = "_sail_hc_fusion_disabled"
_ONLINE_WEIGHT_UPDATE_ERROR = (
    "SAIL P2P HC caches sharded input_mix weight slices across CUDA graphs; "
    "online weight updates are unsupported."
)


def enabled() -> bool:
    return bool(envs.SGLANG_ENABLE_SAIL_P2P_HC_FUSION.get() and is_sail_p2p_supported())


def _in_full_capture_mode() -> bool:
    return bool(get_is_capture_mode() and not is_in_breakable_cuda_graph())


def _bf16_cap(
    t: torch.Tensor,
    tail_shape: Tuple[int, ...],
    valid_m: Tuple[int, ...],
    *,
    contig: bool = True,
) -> bool:
    return (
        t.is_cuda
        and t.dtype == torch.bfloat16
        and t.ndim == 1 + len(tail_shape)
        and t.shape[0] in valid_m
        and t.shape[1:] == tail_shape
        and (not contig or t.is_contiguous())
        and _in_full_capture_mode()
    )


def _disable_with_reason(reason: str) -> None:
    get_resources().buffers[_OPS_DISABLED_KEY] = True
    try:
        if dist.is_initialized() and dist.get_rank() == 0:
            logger.info("sail_hc_fusion disabled: %s", reason)
    except Exception:
        pass


def _get_or_init_ops(
    hidden_size: int, hc_count: int, hc_lowrank: int
) -> Optional[SailP2PHcOps]:
    buffers = get_resources().buffers
    ops = buffers.get(_OPS_KEY)
    if ops is not None:
        if (
            ops.hidden_size == hidden_size
            and ops.hc_count == hc_count
            and ops.hc_lowrank == hc_lowrank
        ):
            return ops
        return None
    if buffers.get(_OPS_DISABLED_KEY, False) or not enabled():
        return None
    if hidden_size % 2048 != 0 or hc_count < 2 or hc_lowrank % 4 != 0:
        _disable_with_reason(
            f"unsupported HC dims (H={hidden_size}, HC={hc_count}, R={hc_lowrank})"
        )
        return None
    ws = get_sail_symm_workspace()
    if ws is None:
        buffers[_OPS_DISABLED_KEY] = True
        return None
    if (hidden_size // 8) % ws.n_local != 0 or (hidden_size // ws.n_local) % 4 != 0:
        _disable_with_reason(f"H={hidden_size} not aligned with n_local={ws.n_local}")
        return None
    init_err: Optional[str] = None
    try:
        ops = SailP2PHcOps(
            ws,
            hidden_size,
            hc_count,
            hc_lowrank,
            enable_deep_gemm=envs.SGLANG_ENABLE_JIT_DEEPGEMM.get(),
        )
    except Exception as err:
        ops = None
        init_err = str(err)
    if not ws.all_agree(ops is not None):
        _disable_with_reason(f"init failed, falling back to stock path ({init_err})")
        return None
    buffers[_OPS_KEY] = ops
    return ops


class _ScatteredHcComm:
    """Hardware-agnostic scattered HC strategy consumed by GatedResidual."""

    def __init__(
        self,
        ops: SailP2PHcOps,
        *,
        enable_mix: bool,
        enable_combine: bool,
    ) -> None:
        self._ops = ops
        self._enable_mix = enable_mix
        self._enable_combine = enable_combine

    @property
    def combine_enabled(self) -> bool:
        return self._enable_combine

    def norm_output_buffer(self, hyper_input: torch.Tensor) -> Optional[torch.Tensor]:
        if not self._enable_mix:
            return None
        ops = self._ops
        if not _bf16_cap(hyper_input, (ops.hc_dim,), ops.valid_m_local, contig=False):
            return None
        return ops.hc_norm_output_buffer(int(hyper_input.shape[0]))

    def try_mix(
        self,
        hyper_input_normed: torch.Tensor,
        w_down: torch.Tensor,
        w_up: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        if not self._enable_mix:
            return None
        ops = self._ops
        if not (
            _bf16_cap(hyper_input_normed, (ops.hc_dim,), ops.valid_m_local)
            and (w_down.shape, w_up.shape)
            == ((ops.hc_lowrank, ops.hc_dim), (ops.hc_dim, ops.hc_lowrank))
            and w_down.dtype == w_up.dtype == torch.bfloat16
            and w_down.is_contiguous()
            and w_up.is_contiguous()
        ):
            return None
        if torch.cuda.is_current_stream_capturing() and not ops.weights_cached(
            w_down, w_up
        ):
            return None
        return ops.hc_mix(hyper_input_normed, w_down, w_up)

    def try_combine_and_normalize(
        self,
        block_output: torch.Tensor,
        hyper_input: torch.Tensor,
        hyper_input_normed: Optional[torch.Tensor],
        inject_weight: torch.Tensor,
        next_norm,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        if not self._enable_combine or hyper_input_normed is None:
            return None
        ops = self._ops
        if not (
            next_norm.group_size == ops.hidden_size
            and next_norm.weight.dtype == torch.bfloat16
            and next_norm.weight.is_contiguous()
            and _bf16_cap(block_output, (ops.hidden_size,), ops.valid_m_local)
            and hyper_input.shape == (block_output.shape[0], ops.hc_dim)
            and hyper_input.is_contiguous()
            and hyper_input_normed.shape == hyper_input.shape
            and hyper_input_normed.dtype == torch.bfloat16
            and hyper_input_normed.is_contiguous()
            and inject_weight.shape == (ops.hc_count, ops.hc_dim)
            and inject_weight.dtype == torch.bfloat16
            and inject_weight.is_contiguous()
        ):
            return None
        return ops.hc_combine_apply_norm(
            block_output,
            hyper_input,
            hyper_input_normed,
            inject_weight,
            next_norm.weight,
            next_norm.variance_epsilon,
        )


def _fused_rs_attn_combine_ffn_read(
    layer,
    state,
    hidden_states: torch.Tensor,
    residual: Optional[torch.Tensor],
    forward_batch,
    norm,
    *,
    update,
):
    ops = get_resources().buffers.get(_OPS_KEY)
    if (
        ops is None
        or not ops.has_rs_fusion
        or norm is not None
        or layer._hc_norms is None
        or residual is None
    ):
        return None
    comm_cfg = layer.attn_hyper_connection.scattered_comm
    if comm_cfg is None or not comm_cfg.combine_enabled:
        return None
    next_norm = layer.mlp_hyper_connection.hc_norm
    if (
        next_norm.group_size != ops.hidden_size
        or next_norm.weight.dtype != torch.bfloat16
        or not next_norm.weight.is_contiguous()
    ):
        return None
    if state.normed is None:
        return None
    inject_weight = layer.attn_hyper_connection.block_inject_weight.weight
    if not (
        _bf16_cap(hidden_states, (ops.hidden_size,), ops.valid_m)
        and inject_weight.shape == (ops.hc_count, ops.hc_dim)
        and inject_weight.dtype == torch.bfloat16
        and inject_weight.is_contiguous()
    ):
        return None
    m_total = int(hidden_states.shape[0])
    m_local = m_total // ops.tp_size
    if (
        residual.shape[0] not in (m_local, m_total)
        or residual.shape[1:] != (ops.hc_dim,)
        or not residual.is_contiguous()
        or state.normed.shape != residual.shape
        or state.normed.dtype != torch.bfloat16
        or not state.normed.is_contiguous()
    ):
        return None

    if residual.shape[0] == m_total:
        residual = update.slice_residual_attn_tp(residual)

    combined, ffn_input_normed = ops.reduce_scatter_hc_combine_apply_norm(
        hidden_states,
        residual,
        state.normed,
        inject_weight,
        next_norm.weight,
        next_norm.variance_epsilon,
    )
    layer._hc_norms.ffn_input = ffn_input_normed
    return state._read(layer._ffn_mix, combined, None)


def ffn_input_fusions(layer, state) -> Tuple[ReadoutFusion, ...]:
    if not enabled():
        return ()
    return (
        ReadoutFusion(
            SumGroup.ATTN_TP,
            partial(_fused_rs_attn_combine_ffn_read, layer, state),
            scatters=True,
            reads=True,
            accepts_update=state.accepts_attn_update,
        ),
    )


def attach_model(model, config, *, is_nextn: bool) -> None:
    if is_nextn or not enabled():
        return
    ops = _get_or_init_ops(
        hidden_size=config.hidden_size,
        hc_count=config.hc_count,
        hc_lowrank=config.hc_lowrank,
    )
    if ops is None:
        return
    for layer_id in range(model.start_layer, model.end_layer):
        layer = model.layers[layer_id]
        attn_mix = layer_id > 0 and layer.ple is None
        layer.attn_hyper_connection.set_scattered_comm(
            _ScatteredHcComm(
                ops,
                enable_mix=attn_mix,
                enable_combine=ops.has_rs_fusion,
            )
        )
        if attn_mix:
            layer.attn_hyper_connection._derived_weight_cache_error = (
                _ONLINE_WEIGHT_UPDATE_ERROR
            )
        layer.mlp_hyper_connection.set_scattered_comm(
            _ScatteredHcComm(
                ops,
                enable_mix=True,
                enable_combine=(layer_id + 1 < model.end_layer),
            )
        )
        layer.mlp_hyper_connection._derived_weight_cache_error = (
            _ONLINE_WEIGHT_UPDATE_ERROR
        )


def try_o_proj(attn_output: torch.Tensor, o_proj: object) -> Optional[torch.Tensor]:
    ops = get_resources().buffers.get(_OPS_KEY)
    if ops is None or not ops.has_rs_fusion:
        return None
    if not (
        attn_output.ndim == 2
        and _bf16_cap(attn_output, (attn_output.shape[1],), ops.valid_m, contig=False)
        and isinstance(o_proj, RowParallelLinear)
        and isinstance(o_proj.quant_method, UnquantizedLinearMethod)
        and o_proj.bias is None
        and not o_proj.reduce_results
        and o_proj.weight.shape == (ops.hidden_size, attn_output.shape[1])
        and o_proj.weight.dtype == torch.bfloat16
    ):
        return None
    return ops.linear_into_rs_buffer(attn_output, o_proj.weight)
