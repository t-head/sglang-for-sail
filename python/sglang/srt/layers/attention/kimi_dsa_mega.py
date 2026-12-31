# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3.1 Mega DSA fused decode/verify helpers for SAIL PPU SM89.

Combines:
- Runtime eligibility checks and buffer ownership for FlashMLA H=96 D=576 NoPE
  Mega DSA decode (dispatched via ``sglang.kernels.ops.attention``).
- Reload-safe, CUDA-Graph-safe pre-quantized ``w_vc`` FP8 projection via
  ``deep_gemm.fp8_einsum("bhr,hdr->bhd", ..., recipe=(1, 1, 512))`` with
  explicit producer/consumer agreement and BF16 dequant fallback.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.utils.device import is_sail

logger = logging.getLogger(__name__)

_deep_gemm = None
if is_sail():
    try:
        import deep_gemm as _deep_gemm
    except Exception:
        _deep_gemm = None

_GRAPH_CHECK_HELPERS: Optional[Tuple[Any, Any]] = None
_LOGGED_PATHS: set[str] = set()


def supports_flashmla_kimi_mega_nope() -> bool:
    """Whether installed flash_mla supports H=96 D=576 NoPE Mega decode."""
    if not is_sail():
        return False
    from sglang.kernels.ops.attention.ppu_flash_mla import (
        supports_flashmla_kimi_mega_nope as _supports_kimi_mega_nope,
    )

    return _supports_kimi_mega_nope()


def log_kimi_dsa_path_once(tag: str, message: str) -> None:
    if tag not in _LOGGED_PATHS:
        _LOGGED_PATHS.add(tag)
        logger.info("[KimiDSA] %s", message)


def is_kimi_mega_dsa_enabled() -> bool:
    return bool(envs.SGLANG_SAIL_KIMI_MEGA_DSA.get())


def has_kimi_mega_fp8_einsum() -> bool:
    if not is_sail():
        return False
    from sglang.srt.layers import deep_gemm_wrapper

    return (
        deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
        and _deep_gemm is not None
        and callable(getattr(_deep_gemm, "fp8_einsum", None))
    )


def is_in_kimi_piecewise_or_breakable_cuda_graph() -> bool:
    """Return True when tracing/replaying a piecewise or breakable CUDA graph."""
    global _GRAPH_CHECK_HELPERS
    if _GRAPH_CHECK_HELPERS is None:
        try:
            from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
                is_in_breakable_cuda_graph,
            )
            from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
                is_in_tc_piecewise_cuda_graph,
            )

            _GRAPH_CHECK_HELPERS = (
                is_in_tc_piecewise_cuda_graph,
                is_in_breakable_cuda_graph,
            )
        except Exception:
            return False
    is_tc_pcg, is_bcg = _GRAPH_CHECK_HELPERS
    return bool(is_tc_pcg() or is_bcg())


def is_kimi_mega_dsa_eligible(
    num_heads: int,
    kv_dim: int,
    v_head_dim: int,
    *,
    is_sail: bool,
    dcp_partial: bool = False,
    has_attn_sink: bool = False,
    rows: Optional[int] = None,
    topk: Optional[int] = None,
    kv_cache: Optional[torch.Tensor] = None,
) -> bool:
    if not (
        is_sail
        and is_kimi_mega_dsa_enabled()
        and not (dcp_partial and has_attn_sink)
        and num_heads == 96
        and kv_dim == 576
        and v_head_dim == 512
        and (rows is None or rows > 0)
        and (topk is None or (0 < topk <= 2176))
        and (kv_cache is None or kv_cache.is_contiguous())
        and supports_flashmla_kimi_mega_nope()
    ):
        return False
    from sglang.srt.utils import get_device_sm

    return get_device_sm() == 89


def should_use_kimi_mega_fp8_epilogue(
    num_tokens: int,
    *,
    allow_fp8_epilogue: bool,
) -> bool:
    if not allow_fp8_epilogue or not has_kimi_mega_fp8_einsum():
        return False
    return num_tokens <= int(envs.SGLANG_SAIL_KIMI_MEGA_WVC_FP8_MAX_T.get())


def quantize_w_vc_channel512_fp8(
    w_vc: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize BF16 ``w_vc [H, 512, D_v]`` into per-(head, d_v) channel512 E4M3.

    Returns ``(w_vc_fp8 [H, D_v, 512], w_vc_sf [H, D_v, 1])`` matching
    ``deep_gemm.fp8_einsum("bhr,hdr->bhd", (out_fp8, out_sf), (w_fp8, w_sf), d, recipe=(1, 1, 512))``.
    """
    assert w_vc.ndim == 3 and w_vc.shape[1] == 512, (
        f"unexpected w_vc shape {w_vc.shape}"
    )
    w_t = w_vc.transpose(1, 2).contiguous().float()  # [H, D_v, 512]
    amax = w_t.abs().amax(dim=-1, keepdim=True).clamp(min=1e-4)  # [H, D_v, 1]
    sf = (amax / 448.0).to(torch.float32).contiguous()
    w_fp8 = (w_t / sf).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return w_fp8, sf


def prepare_kimi_mega_w_vc_fp8(
    owner: Any,
    w_vc: Optional[torch.Tensor],
    fp8_attr: str = "_kimi_mega_w_vc_fp8",
    sf_attr: str = "_kimi_mega_w_vc_sf",
) -> bool:
    """Precompute or in-place refresh channel512 FP8 ``w_vc`` buffers on ``owner``.

    Reuses existing buffer storage via in-place ``copy_`` when shapes match so
    captured CUDA graphs remain coherent across weight reloads.
    """
    if (
        not is_kimi_mega_dsa_enabled()
        or not supports_flashmla_kimi_mega_nope()
        or not has_kimi_mega_fp8_einsum()
        or w_vc is None
        or not isinstance(w_vc, torch.Tensor)
        or w_vc.ndim != 3
        or w_vc.shape[1] != 512
        or w_vc.dtype != torch.bfloat16
    ):
        return False
    w_fp8, w_sf = quantize_w_vc_channel512_fp8(w_vc)
    old_fp8 = getattr(owner, fp8_attr, None)
    old_sf = getattr(owner, sf_attr, None)
    if (
        isinstance(old_fp8, torch.Tensor)
        and isinstance(old_sf, torch.Tensor)
        and old_fp8.shape == w_fp8.shape
        and old_fp8.dtype == w_fp8.dtype
        and old_fp8.device == w_fp8.device
        and old_sf.shape == w_sf.shape
        and old_sf.dtype == w_sf.dtype
        and old_sf.device == w_sf.device
    ):
        old_fp8.copy_(w_fp8)
        old_sf.copy_(w_sf)
    else:
        setattr(owner, fp8_attr, w_fp8)
        setattr(owner, sf_attr, w_sf)
    return True


def has_prepared_kimi_mega_w_vc_fp8(
    owner: Any,
    w_vc: Optional[torch.Tensor],
    fp8_attr: str = "_kimi_mega_w_vc_fp8",
    sf_attr: str = "_kimi_mega_w_vc_sf",
) -> bool:
    if not has_kimi_mega_fp8_einsum() or w_vc is None or w_vc.ndim != 3:
        return False
    w_fp8 = getattr(owner, fp8_attr, None)
    w_sf = getattr(owner, sf_attr, None)
    return (
        isinstance(w_fp8, torch.Tensor)
        and isinstance(w_sf, torch.Tensor)
        and w_fp8.shape == (w_vc.shape[0], w_vc.shape[2], 512)
        and w_sf.shape == (w_vc.shape[0], w_vc.shape[2], 1)
        and w_fp8.device == w_vc.device
        and w_sf.device == w_vc.device
    )


def dequant_kimi_mega_fp8_to_bf16(
    attn_out_fp8: torch.Tensor,
    attn_out_sf: torch.Tensor,
) -> torch.Tensor:
    """Fallback dequantization from channel512 E4M3 attention output to BF16."""
    sf = attn_out_sf if attn_out_sf.ndim == 3 else attn_out_sf.unsqueeze(-1)
    return (attn_out_fp8.to(torch.float32) * sf).to(torch.bfloat16)


def project_kimi_mega_v_fp8(
    attn_out_fp8: torch.Tensor,
    attn_out_sf: torch.Tensor,
    owner: Any,
    fp8_attr: str = "_kimi_mega_w_vc_fp8",
    sf_attr: str = "_kimi_mega_w_vc_sf",
) -> torch.Tensor:
    """Project head-major channel512 FP8 attention output ``[T, H, 512]`` via prebuilt FP8 w_vc."""
    w_fp8 = getattr(owner, fp8_attr, None)
    w_sf = getattr(owner, sf_attr, None)
    assert isinstance(w_fp8, torch.Tensor) and isinstance(w_sf, torch.Tensor), (
        f"missing prebuilt FP8 w_vc buffers ({fp8_attr}, {sf_attr}); "
        "call prepare_kimi_mega_w_vc_fp8() during weight load"
    )
    a_sf = attn_out_sf if attn_out_sf.ndim == 3 else attn_out_sf.unsqueeze(-1)
    d = torch.empty(
        (attn_out_fp8.shape[0], attn_out_fp8.shape[1], w_fp8.shape[1]),
        dtype=torch.bfloat16,
        device=attn_out_fp8.device,
    )
    _deep_gemm.fp8_einsum(
        "bhr,hdr->bhd",
        (attn_out_fp8, a_sf),
        (w_fp8, w_sf),
        d,
        recipe=(1, 1, 512),
    )
    return d


def forward_kimi_mega_dsa_decode(
    *,
    q_fp8: torch.Tensor,
    kv_cache: torch.Tensor,
    indices_2d: torch.Tensor,
    kv_dim: int,
    sm_scale: float,
    v_head_dim: int,
    topk_length: Optional[torch.Tensor] = None,
    attn_sink: Optional[torch.Tensor] = None,
    emit_fp8: bool = False,
    convert_lse_base2: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """Run Kimi-K3.1 H=96 D=576 NoPE Mega DSA decode on SAIL PPU SM89."""
    from sglang.kernels.ops.attention import flash_mla_kimi_mega_nope_decode

    if kv_cache.ndim == 4:
        k_cache_4d = kv_cache
    else:
        k_cache_4d = kv_cache.view(-1, 1, 1, kv_dim)
    idx_2d = indices_2d.contiguous()
    h_q = q_fp8.shape[1]
    log_kimi_dsa_path_once(
        f"mega_decode:fp8={emit_fp8}:lse_b2={convert_lse_base2}",
        f"MegaDSA decode active (H={h_q}, emit_fp8={emit_fp8}, convert_lse_base2={convert_lse_base2})",
    )
    return flash_mla_kimi_mega_nope_decode(
        q=q_fp8,
        k_cache=k_cache_4d,
        indices=idx_2d,
        sm_scale=sm_scale,
        d_v=v_head_dim,
        topk_length=topk_length,
        attn_sink=attn_sink,
        emit_fp8=emit_fp8,
        convert_lse_base2=convert_lse_base2,
    )
