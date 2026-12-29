"""Thin SGLang SRT integration adapter for ``sinian_ops`` BF16 12-bit dense GEMM.

Connects SGLang's runtime switch (``SGLANG_SAIL_12BIT_BF16_WEIGHTS``),
cached hardware detection (``is_sail()`` / SM89+), batch-invariant guard,
``weakref`` weight cache (safe for inference tensors and in-place weight
reloads), and free-VRAM OOM guard to the standalone ``sinian_ops`` library.
"""

from __future__ import annotations

import logging
import weakref
from typing import Optional

import torch

try:
    # Prefer external standalone `sinian-ops` wheel when installed
    # (https://github.com/sinian-infra/SinianOps), requiring the 0.2+/MoE
    # contract so stale pre-MoE wheels fall back atomically to the in-tree copy.
    import sinian_ops.moe as _sinian_ops_moe  # noqa: F401
    from sinian_ops.gemm import (
        PackedBF16_12Bit,
        gemm_bf16_w12bit,
        max_dense_batch,
        pack_dense,
        supports_dense_shape,
        unpack_dense,
        verify_12bit_accuracy,
    )
except ImportError:
    from sglang.kernels.plugin_kernels.sinian_ops.gemm import (
        PackedBF16_12Bit,
        gemm_bf16_w12bit,
        max_dense_batch,
        pack_dense,
        supports_dense_shape,
        unpack_dense,
        verify_12bit_accuracy,
    )
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.environ import envs
from sglang.srt.utils import get_device_sm, is_sail

logger = logging.getLogger(__name__)

_DENSE_12BIT_CACHE: dict = {}
_SM89_ELIGIBLE_CACHE: dict[int, bool] = {}

# Keep at least 2 GiB VRAM headroom before caching extra 12-bit dense copies
# alongside native BF16 weights (prevents OOM on tight dense deployments).
_MIN_FREE_VRAM_RESERVE_BYTES = 2 * (1024**3)


def _is_sail_sm89_device(device: Optional[torch.device] = None) -> bool:
    if not is_sail() or not torch.cuda.is_available():
        return False
    dev_idx = (
        torch.cuda.current_device()
        if (device is None or device.index is None)
        else int(device.index)
    )
    cached = _SM89_ELIGIBLE_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    try:
        major, minor = torch.cuda.get_device_capability(dev_idx)
        ok = (major * 10 + minor) >= 89
    except Exception:
        ok = get_device_sm() >= 89
    _SM89_ELIGIBLE_CACHE[dev_idx] = ok
    return ok


def _is_deterministic_inference_active() -> bool:
    if is_batch_invariant_mode_enabled():
        return True
    try:
        from sglang.srt.runtime_context import get_exec

        return bool(get_exec().deterministic.enable_deterministic_inference)
    except Exception:
        return False


def _is_cpu_offload_active() -> bool:
    try:
        from sglang.srt.runtime_context import get_exec

        offload = get_exec().offload
        return (getattr(offload, "cpu_offload_gb", 0) or 0) > 0 or (
            getattr(offload, "offload_group_size", 0) or 0
        ) > 0
    except Exception:
        return False


def is_sail_12bit_bf16_configured() -> bool:
    """Rank-uniform check for whether SAIL 12-bit BF16 weight caching is active.

    Accounts for the opt-in env flag and rank-uniform settings that disable
    both prepacking and dispatch (deterministic / batch-invariant inference and
    CPU / layer-group offloading). Per-device SM capability is intentionally
    excluded so multi-rank guards stay uniform across mixed devices.
    """
    return (
        is_sail()
        and envs.SGLANG_SAIL_12BIT_BF16_WEIGHTS.get()
        and not _is_deterministic_inference_active()
        and not _is_cpu_offload_active()
    )


def is_sail_12bit_bf16_enabled(device: Optional[torch.device] = None) -> bool:
    """Return True when 12-bit BF16 weight compression is opted in on PPU SM89+."""
    return is_sail_12bit_bf16_configured() and _is_sail_sm89_device(device)


def clear_sail_12bit_dense_cache() -> None:
    """Clear cached packed 12-bit dense weights (e.g., on memory release or reload)."""
    _DENSE_12BIT_CACHE.clear()


def is_sail_12bit_dense_shape(n: int, k: int) -> bool:
    """Return True if ``(N, K)`` is eligible for 12-bit BF16 dense GEMM."""
    return supports_dense_shape(n, k)


def _tensor_version(weight: torch.Tensor) -> int:
    # Return -1 for `torch.inference_mode()` tensors where `._version` raises.
    if weight.is_inference():
        return -1
    return int(weight._version)


def _evict_tensor_cache(weight: torch.Tensor) -> None:
    """Evict cached 12-bit dense entries for this specific tensor object only."""
    wid = id(weight)
    stale_keys = [k for k in _DENSE_12BIT_CACHE if k[0] == wid]
    for k in stale_keys:
        _DENSE_12BIT_CACHE.pop(k, None)


def invalidate_sail_12bit_dense(weight: torch.Tensor) -> None:
    """Evict any cached 12-bit dense entry associated with ``weight``."""
    wid = id(weight)
    ptr = weight.data_ptr()
    stale_keys = [k for k in _DENSE_12BIT_CACHE if k[0] == wid or k[1] == ptr]
    for k in stale_keys:
        _DENSE_12BIT_CACHE.pop(k, None)


def _store_cache(
    weight: torch.Tensor, key: tuple, value: PackedBF16_12Bit | bool
) -> None:
    """Evict prior versions of ``weight``, store ``value``, and attach a finalizer."""
    _evict_tensor_cache(weight)
    _DENSE_12BIT_CACHE[key] = value
    try:
        weakref.finalize(weight, _DENSE_12BIT_CACHE.pop, key, None)
    except TypeError:
        pass


def _tensor_byte_span(t: torch.Tensor) -> tuple[int, int]:
    if t.numel() == 0:
        ptr = t.data_ptr()
        return (ptr, ptr)
    elem = t.element_size()
    min_off = 0
    max_off = 0
    for size, stride in zip(t.shape, t.stride()):
        if size <= 1:
            continue
        delta = (size - 1) * stride
        if delta < 0:
            min_off += delta
        else:
            max_off += delta
    base = t.data_ptr()
    return (base + min_off * elem, base + (max_off + 1) * elem)


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.device != b.device or a.numel() == 0 or b.numel() == 0:
        return False
    a_lo, a_hi = _tensor_byte_span(a)
    b_lo, b_hi = _tensor_byte_span(b)
    return a_lo < b_hi and b_lo < a_hi


def _pack_dense_cached(
    weight: torch.Tensor, n: int, k: int, *, allow_small_shape: bool = False
) -> Optional[PackedBF16_12Bit | bool]:
    # Never cache inference tensors (no version tracking for in-place mutations),
    # explicitly excluded tensors (e.g. post-KV-sizing speculative hot-token heads),
    # or transient sliced views (e.g. `weight[:num_org]` rebuilt every decode step).
    if (
        weight.is_inference()
        or getattr(weight, "_sail_12bit_skip_pack", False)
        or (
            not isinstance(weight, torch.nn.Parameter)
            and getattr(weight, "_base", None) is not None
        )
    ):
        return None
    ver = _tensor_version(weight)
    key = (id(weight), weight.data_ptr(), ver, n, k, tuple(weight.stride()))
    entry = _DENSE_12BIT_CACHE.get(key)
    if entry is not None:
        return entry
    if torch.cuda.is_current_stream_capturing():
        return None
    # Guard VRAM headroom before caching packed copy alongside raw BF16 weight.
    # Include PyTorch caching-allocator free blocks (e.g., staging buffers just
    # released by weight loading) alongside driver-reported free memory.
    free_b, _ = torch.cuda.mem_get_info(weight.device)
    allocator_free_b = max(
        0,
        torch.cuda.memory_reserved(weight.device)
        - torch.cuda.memory_allocated(weight.device),
    )
    need_b = int(weight.numel() * 1.5)
    if (free_b + allocator_free_b) < need_b + _MIN_FREE_VRAM_RESERVE_BYTES:
        _store_cache(weight, key, False)
        return False

    try:
        packed = pack_dense(
            weight, check_accuracy=True, allow_small_shape=allow_small_shape
        )
    except torch.OutOfMemoryError:
        logger.warning(
            "sinian_ops: OOM while packing dense BF16 weight (%d, %d); falling back to BF16",
            n,
            k,
        )
        _store_cache(weight, key, False)
        return False

    if packed is None:
        _store_cache(weight, key, False)
        return False
    # Ensure async packing kernels complete before publishing to the cross-stream cache.
    torch.cuda.current_stream(weight.device).synchronize()
    _store_cache(weight, key, packed)
    return packed


def prepack_sail_12bit_dense(weight: torch.Tensor) -> bool:
    """Pre-pack an eligible BF16 linear weight into 12-bit PRMT-LUT8 before CG capture.

    Always invalidates any prior cache entry for ``weight`` so loaders that
    overwrite storage via ``param.data.copy_()`` before calling
    ``process_weights_after_loading`` never serve stale packed weights.
    """
    if (
        weight is None
        or not weight.is_cuda
        or weight.ndim != 2
        or weight.dtype != torch.bfloat16
        or getattr(weight, "_sail_12bit_skip_pack", False)
    ):
        return False
    _evict_tensor_cache(weight)
    if not is_sail_12bit_bf16_enabled(weight.device):
        return False
    n, k = int(weight.shape[0]), int(weight.shape[1])
    if not supports_dense_shape(n, k):
        return False
    packed = _pack_dense_cached(weight, n, k)
    return isinstance(packed, PackedBF16_12Bit)


def unpack_sail_12bit_dense(packed: PackedBF16_12Bit) -> torch.Tensor:
    """Unpack ``PackedBF16_12Bit`` back to BF16."""
    return unpack_dense(packed)


def try_sail_12bit_dense_alloc(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    bias: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Execute 12-bit PRMT-LUT8 BF16 dense GEMM if eligible, else return None."""
    if (
        x.ndim < 1
        or weight.ndim != 2
        or type(weight.data) is not torch.Tensor
        or not x.is_cuda
        or not weight.is_cuda
        or x.device != weight.device
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or x.requires_grad
        or weight.requires_grad
        or (bias is not None and bias.requires_grad)
    ):
        return None
    if not is_sail_12bit_bf16_enabled(weight.device):
        return None
    if out is not None and _tensors_overlap(out, weight):
        raise ValueError("try_sail_12bit_dense_alloc: `out` must not overlap `weight`")
    n, k = int(weight.shape[0]), int(weight.shape[1])
    if k <= 0 or x.shape[-1] != k:
        return None
    m = x.numel() // k
    if (
        m < 1
        or not supports_dense_shape(n, k)
        or m > max_dense_batch(n, k, has_bias=(bias is not None))
    ):
        return None
    if bias is not None and (
        bias.ndim != 1 or bias.shape[0] != n or bias.device != x.device
    ):
        return None
    packed = _pack_dense_cached(weight, n, k)
    if not isinstance(packed, PackedBF16_12Bit):
        return None
    res = gemm_bf16_w12bit(x, packed, bias=bias, out=out)
    # Only record consuming streams on eager launches (never attach capture
    # streams to persistent cached weights, which could fault on later eviction).
    if res is not None and not torch.cuda.is_current_stream_capturing():
        stream = torch.cuda.current_stream(x.device)
        for tensor in (packed.lo, packed.hi, packed.luts):
            tensor.record_stream(stream)
    return res


def try_sail_12bit_dense(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    *,
    bias: Optional[torch.Tensor] = None,
) -> bool:
    """Execute 12-bit PRMT-LUT8 TensorCore BF16 dense GEMM into ``out`` if eligible."""
    if out.ndim != 2:
        return False
    res = try_sail_12bit_dense_alloc(x, weight, bias=bias, out=out)
    return res is not None


__all__ = [
    "PackedBF16_12Bit",
    "clear_sail_12bit_dense_cache",
    "invalidate_sail_12bit_dense",
    "is_sail_12bit_bf16_configured",
    "is_sail_12bit_bf16_enabled",
    "is_sail_12bit_dense_shape",
    "prepack_sail_12bit_dense",
    "try_sail_12bit_dense",
    "try_sail_12bit_dense_alloc",
    "unpack_sail_12bit_dense",
    "verify_12bit_accuracy",
]
