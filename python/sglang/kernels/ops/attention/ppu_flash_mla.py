"""Native PPU FlashMLA sparse attention over raw E4M3 tensors."""

from __future__ import annotations

import inspect
from typing import Any, Optional, Tuple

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
_LOG2E = 1.4426950408889634
_validated = False
_validated_decode = False
_lse_base2_supported: Optional[bool] = None
_kimi_mega_nope_supported: Optional[bool] = None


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


def supports_flashmla_lse_base2() -> bool:
    """Whether installed flash_mla natively emits base-2 LSE for Mega decode."""
    global _lse_base2_supported
    if _lse_base2_supported is None:
        mod = getattr(_flashmla, "fused_norm_rope_attn_rope_cast", None)
        backend = getattr(mod, "_backend", None)
        _lse_base2_supported = bool(
            backend is not None
            and getattr(backend, "supports_native_fp8_lse_base2", False)
            and hasattr(backend, "fused_norm_rope_attn_rope_cast_decode_fp8_base2")
        )
    return _lse_base2_supported


def supports_flashmla_kimi_mega_nope() -> bool:
    """Whether installed flash_mla supports H=96 D=576 NoPE Mega decode."""
    global _kimi_mega_nope_supported
    if _kimi_mega_nope_supported is None:
        mod = getattr(_flashmla, "fused_norm_rope_attn_rope_cast", None)
        decode_fn = getattr(mod, "decode", None)
        backend = getattr(mod, "_backend", None)
        supported = False
        if backend is not None and hasattr(backend, "supports_kimi_h96_nope_decode"):
            supported = bool(getattr(backend, "supports_kimi_h96_nope_decode"))
        elif mod is not None and hasattr(mod, "supports_kimi_h96_nope_decode"):
            supported = bool(getattr(mod, "supports_kimi_h96_nope_decode"))
        elif callable(decode_fn):
            try:
                sig = inspect.signature(decode_fn)
                tp = sig.parameters.get("token_positions")
                supported = tp is not None and tp.default is None
            except Exception:
                supported = False
        _kimi_mega_nope_supported = supported
    return _kimi_mega_nope_supported


def flash_mla_kimi_mega_nope_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int = 512,
    topk_length: Optional[torch.Tensor] = None,
    attn_sink: Optional[torch.Tensor] = None,
    *,
    emit_fp8: bool = False,
    convert_lse_base2: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """Run PPU SM89 H=96 D=576 NoPE FlashMLA Mega DSA decode."""
    if _import_error is not None or _flashmla is None:
        raise _IMPORT_ERROR from _import_error
    h_q = q.shape[1]
    native_lse_base2 = convert_lse_base2 and supports_flashmla_lse_base2()
    decode_kwargs: dict[str, Any] = {}
    if native_lse_base2:
        decode_kwargs["lse_base2"] = True
    out, out_sf, lse = _flashmla.fused_norm_rope_attn_rope_cast.decode(
        enable_q_norm=False,
        rms_norm_eps=1e-6,
        token_positions=None,
        is_rope_neox_style=False,
        rope_dim=0,
        cos_sin_cache=None,
        n_wv_group=h_q,
        num_per_channels=512 if emit_fp8 else 0,
        use_tma_aligned_col_major_sf=False,
        round_sf=False,
        use_packed_ue8m0=False,
        q=q,
        k_cache=k_cache,
        indices_in_kvcache=indices,
        sm_scale=sm_scale,
        d_v=d_v,
        attn_sink=attn_sink,
        topk_length=topk_length,
        use_fp8_compute=True,
        **decode_kwargs,
    )
    if convert_lse_base2 and not native_lse_base2:
        lse = lse * _LOG2E
    return out, out_sf, lse
