"""Native PPU FlashMLA sparse attention over raw E4M3 tensors."""

from __future__ import annotations

import inspect
from typing import Optional

import torch

try:
    import flash_mla as _flashmla

    _import_error = None
except Exception as _e:
    _flashmla = None
    _import_error = _e

_IMPORT_ERROR = ImportError(
    "Failed to import flash_mla for PPU. "
    "Ensure the flash_mla package is installed in your PPU environment."
)
_validated = False


def require_sparse_fp8_attention() -> None:
    """Validate the FlashMLA-for-sail dependency and PPU0015 runtime."""
    global _validated
    if _validated:
        return
    if _import_error is not None:
        raise _IMPORT_ERROR from _import_error
    # SAIL Torch builds are marked by torch.version.sail on the v1.0.0 line
    # (scripts/ci/ppu/build_and_test.sh asserts it) and by torch.version.ppu
    # on the 0.5.23 line; accept either marker, reject everything else.
    if not (
        getattr(torch.version, "ppu", None) or getattr(torch.version, "sail", None)
    ):
        raise RuntimeError("PPU flashmla_sparse_q8 requires a SAIL Torch build.")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        raise RuntimeError("PPU flashmla_sparse_q8 requires PPU0015 (SM89).")
    forward = getattr(_flashmla, "flash_mla_sparse_quantized_fwd", None)
    config = getattr(_flashmla, "QuantizedAttentionConfig", None)
    if not callable(forward) or not callable(config):
        raise RuntimeError(
            "PPU flashmla_sparse_q8 requires a FlashMLA wheel with "
            "flash_mla_sparse_quantized_fwd and QuantizedAttentionConfig."
        )
    try:
        parameters = inspect.signature(forward).parameters
    except (TypeError, ValueError) as error:
        raise RuntimeError(
            "PPU flashmla_sparse_q8 requires an inspectable "
            "flash_mla_sparse_quantized_fwd signature."
        ) from error
    required_keywords = (
        "quantization",
        "d_v",
        "attn_sink",
        "topk_length",
        "out",
        "compute_aux",
    )
    missing = tuple(
        name
        for name in required_keywords
        if name not in parameters
        or parameters[name].kind == inspect.Parameter.POSITIONAL_ONLY
    )
    if missing:
        raise RuntimeError(
            "PPU flashmla_sparse_q8 requires a newer FlashMLA wheel; "
            "flash_mla_sparse_quantized_fwd lacks keyword parameters: "
            + ", ".join(missing)
        )
    # Bind the complete native call shape (four positional arguments plus the
    # six keywords) so a build that, e.g., makes sm_scale keyword-only fails
    # here at startup instead of on the first forward.
    try:
        inspect.signature(forward).bind(
            object(),
            object(),
            object(),
            object(),
            quantization=object(),
            d_v=object(),
            attn_sink=object(),
            topk_length=object(),
            out=object(),
            compute_aux=object(),
        )
    except TypeError as error:
        raise RuntimeError(
            "PPU flashmla_sparse_q8 requires a newer FlashMLA wheel; "
            "flash_mla_sparse_quantized_fwd cannot bind the native call "
            "signature (q, kv, indices, sm_scale positionally plus "
            "quantization/d_v/attn_sink/topk_length/out/compute_aux keywords): "
            + str(error)
        ) from error
    try:
        config(q_scale=1.0, kv_scale=1.0)
    except Exception as error:
        raise RuntimeError(
            "PPU flashmla_sparse_q8 requires QuantizedAttentionConfig to accept "
            "q_scale and kv_scale keyword arguments."
        ) from error
    _validated = True


def flash_mla_sparse_quantized_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int = 512,
    topk_length: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run native PPU sparse attention over raw E4M3 Q and KV."""
    require_sparse_fp8_attention()
    out, _, _ = _flashmla.flash_mla_sparse_quantized_fwd(
        q,
        kv,
        indices,
        sm_scale,
        quantization=_flashmla.QuantizedAttentionConfig(q_scale=1.0, kv_scale=1.0),
        d_v=d_v,
        attn_sink=None,
        topk_length=topk_length,
        out=None,
        compute_aux=False,
    )
    return out
