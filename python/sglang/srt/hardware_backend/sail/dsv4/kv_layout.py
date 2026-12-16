# SPDX-License-Identifier: Apache-2.0
"""SAIL DeepSeek-V4.1 KV cache layout selection, attn_sink slicing, and Q8KV8 prefill."""

from __future__ import annotations

import functools
import logging
from typing import Optional, Tuple

import torch

from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.srt.runtime_context import get_parallel, get_platform

logger = logging.getLogger(__name__)


def flashmla_supports_v41_kv_layouts() -> bool:
    """Whether the installed SAIL FlashMLA advertises the V4.1 packed KV formats.

    Both 528 B (fp8) and 288 B (fp4) decode formats are documented in the
    standalone ``flash_mla.flash_mla_with_kvcache`` docstring.
    """
    try:
        import flash_mla
    except Exception:
        return False
    entry = getattr(flash_mla, "flash_mla_with_kvcache", None)
    doc = getattr(entry, "__doc__", None) or ""
    return "528" in doc and "288" in doc


def select_sail_dsv4_kv_layout(
    mode: str, option: Optional[str]
) -> Tuple[KVLayout, Optional[str]]:
    """Select the DeepSeek-V4 / V4.1 KV cache layout on SAIL.

    SAIL sm89+ boards (e.g. 890) read token-interleaved V4.1 caches
    (``KVLayout.V41_NEW``) through the standalone FlashMLA wheel. Older SAIL
    boards (e.g. sm80 / 810E) stay on ``KVLayout.V4``.
    """
    is_sail_sm89 = get_platform().device_sm >= 89
    if mode == "auto" and not is_sail_sm89:
        return KVLayout.V4, None
    assert is_sail_sm89, (
        "the V4.1 KV cache layouts need an SM100 / SM103 GPU, or SAIL (PPU) sm89+"
    )
    assert flashmla_supports_v41_kv_layouts(), (
        "SGLANG_DSV4_KV_LAYOUT selects a V4.1 layout but the installed FlashMLA "
        "does not advertise the 528 B / 288 B KV formats; upgrade flash_mla or "
        "unset SGLANG_DSV4_KV_LAYOUT"
    )
    if mode == "v41":
        raise ValueError(
            "SAIL FlashMLA requires token-interleaved V4.1 caches; use auto or v41_new"
        )
    return KVLayout.V41_NEW, option


def sail_slice_attn_sink(
    attn_sink: Optional[torch.Tensor], q_num_heads: int
) -> torch.Tensor:
    """Slice global attn_sink to TP-local heads on SAIL (where q is unpadded)."""
    assert attn_sink is not None
    attn_tp_size = get_parallel().attn_tp_size
    # The main model passes the global sink; DSpark already passes a local sink.
    if attn_sink.shape[0] != q_num_heads and attn_tp_size > 1:
        attn_tp_rank = get_parallel().attn_tp_rank
        assert attn_sink.shape[0] % attn_tp_size == 0
        n_local_heads = attn_sink.shape[0] // attn_tp_size
        attn_sink = attn_sink[
            attn_tp_rank * n_local_heads : (attn_tp_rank + 1) * n_local_heads
        ]
    assert attn_sink.shape[0] == q_num_heads, (
        f"attn_sink head count ({attn_sink.shape[0]}) must match "
        f"q head count ({q_num_heads})"
    )
    return attn_sink


@functools.cache
def _get_flash_mla_sparse_quantized_fwd():
    from sglang.srt.hardware_backend.sail.attention.flash_mla import (
        flash_mla_sparse_quantized_fwd,
    )

    return flash_mla_sparse_quantized_fwd


def sail_forward_prefill_sparse_q8kv8(
    backend,
    *,
    q_flat: torch.Tensor,
    kv: torch.Tensor,
    combined_indices: torch.Tensor,
    combined_lens: torch.Tensor,
    attn_sink: Optional[torch.Tensor],
    layer_id: int,
    compress_ratio: int,
) -> torch.Tensor:
    """Run SAIL SM89 quantized sparse prefill over BF16-gathered KV."""
    flash_mla_sparse_quantized_fwd = _get_flash_mla_sparse_quantized_fwd()

    if not getattr(backend, "_q8kv8_sparse_prefill_log_emitted", False):
        logger.info(
            "DSV4_Q8KV8_SPARSE_PREFILL_HIT backend=flashmla_quantized "
            "layer_id=%s compress_ratio=%s q_shape=%s d_v=%s",
            layer_id,
            compress_ratio,
            tuple(q_flat.shape),
            backend.head_dim_v,
        )
        backend._q8kv8_sparse_prefill_log_emitted = True

    o, _, _ = flash_mla_sparse_quantized_fwd(
        q=q_flat,
        kv=kv,
        indices=combined_indices.unsqueeze(1),
        sm_scale=backend.softmax_scale,
        d_v=backend.head_dim_v,
        attn_sink=attn_sink,
        topk_length=combined_lens,
        compute_aux=False,
        quantization=None,
    )
    return o
