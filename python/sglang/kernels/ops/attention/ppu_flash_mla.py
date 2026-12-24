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
_validated_decode = False


def _is_sail_runtime() -> bool:
    try:
        from sglang.srt.utils.device import is_sail

        if is_sail():
            return True
    except Exception:
        pass
    return bool(
        getattr(torch.version, "sail", None) or getattr(torch.version, "ppu", None)
    )


def _bind_signature(fn, name: str, *args, **kwargs) -> None:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"PPU flashmla_sparse_q8 requires an inspectable {name} signature: {exc}"
        ) from exc
    try:
        sig.bind(*args, **kwargs)
    except TypeError as exc:
        raise RuntimeError(
            f"PPU flashmla_sparse_q8 requires a compatible {name} signature: {exc}"
        ) from exc


def require_sparse_fp8_attention(*, require_decode: bool = False) -> None:
    """Validate the FlashMLA-for-sail dependency and PPU0015 runtime."""
    global _validated, _validated_decode
    if _validated and (not require_decode or _validated_decode):
        return
    if _import_error is not None:
        raise _IMPORT_ERROR from _import_error
    if not _is_sail_runtime():
        raise RuntimeError("PPU flashmla_sparse_q8 requires a SAIL Torch build.")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        raise RuntimeError("PPU flashmla_sparse_q8 requires PPU0015 (SM89).")

    fwd = getattr(_flashmla, "flash_mla_sparse_quantized_fwd", None)
    cfg_cls = getattr(_flashmla, "QuantizedAttentionConfig", None)
    if not callable(fwd) or not callable(cfg_cls):
        raise RuntimeError(
            "PPU flashmla_sparse_q8 requires a FlashMLA wheel with "
            "flash_mla_sparse_quantized_fwd and QuantizedAttentionConfig."
        )
    try:
        quant_cfg = cfg_cls(q_scale=1.0, kv_scale=1.0)
    except Exception as exc:
        raise RuntimeError(
            "PPU flashmla_sparse_q8 requires QuantizedAttentionConfig(q_scale=1.0, kv_scale=1.0)."
        ) from exc
    _bind_signature(
        fwd,
        "flash_mla_sparse_quantized_fwd",
        None,
        None,
        None,
        1.0,
        quantization=quant_cfg,
        d_v=512,
        attn_sink=None,
        topk_length=None,
        out=None,
        compute_aux=False,
    )
    _validated = True

    if require_decode and not _validated_decode:
        decode_fwd = getattr(_flashmla, "flash_mla_sparse_quantized_decode_fwd", None)
        if not callable(decode_fwd):
            raise RuntimeError(
                "PPU RoPE FP8 decode requires flash_mla_sparse_quantized_decode_fwd."
            )
        _bind_signature(
            decode_fwd,
            "flash_mla_sparse_quantized_decode_fwd",
            None,
            None,
            None,
            1.0,
            quantization=quant_cfg,
            d_v=512,
            attn_sink=None,
            topk_length=None,
            out=None,
        )
        _validated_decode = True


def flash_mla_sparse_quantized_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int = 512,
    attn_sink: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
    *,
    compute_aux: bool = False,
):
    """Run native PPU sparse attention over raw E4M3 Q and KV."""
    require_sparse_fp8_attention()
    return _flashmla.flash_mla_sparse_quantized_fwd(
        q,
        kv,
        indices,
        sm_scale,
        quantization=_flashmla.QuantizedAttentionConfig(q_scale=1.0, kv_scale=1.0),
        d_v=d_v,
        attn_sink=attn_sink,
        topk_length=topk_length,
        out=None,
        compute_aux=compute_aux,
    )


def flash_mla_sparse_quantized_decode_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int = 512,
    attn_sink: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
):
    """Run native PPU split-KV quantized sparse decode over raw E4M3 Q and KV."""
    require_sparse_fp8_attention(require_decode=True)
    return _flashmla.flash_mla_sparse_quantized_decode_fwd(
        q,
        kv,
        indices,
        sm_scale,
        quantization=_flashmla.QuantizedAttentionConfig(q_scale=1.0, kv_scale=1.0),
        d_v=d_v,
        attn_sink=attn_sink,
        topk_length=topk_length,
        out=None,
    )
