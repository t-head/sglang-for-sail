"""Persistent native PLA gate casts for fixed inference parameters."""

import torch

_CACHE_ATTR = "_sglang_pla_gate_cast_cache"


def _signature(weight: torch.Tensor) -> tuple:
    try:
        version = weight._version
    except RuntimeError:
        # Inference tensors have no version counter. Weight loaders explicitly
        # refresh their cached copies, including writes through ``.data``.
        version = None
    return (weight.data_ptr(), tuple(weight.shape), tuple(weight.stride()), version)


def get_pla_gate_weight(weight: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Reuse a cast of a persistent Parameter; leave arbitrary tensors uncached.

    Warmup populates the cache before graph capture. Never publish a cast first
    created inside capture: that buffer would not be initialized for another
    graph until the original graph had replayed.
    """
    if weight.dtype == dtype:
        return weight
    if not isinstance(weight, torch.nn.Parameter):
        return weight.to(dtype)
    cache = getattr(weight, _CACHE_ATTR, None)
    key = (weight.device, dtype)
    entry = cache.get(key) if cache is not None else None
    signature = _signature(weight)
    if entry is not None and entry[0] == signature:
        return entry[1]
    if weight.is_cuda and torch.cuda.is_current_stream_capturing():
        return weight.to(dtype)

    # Weight updates can run outside inference_mode after inference warmup.
    # Keep persistent copies writable in that context as well.
    with torch.inference_mode(False), torch.no_grad():
        if entry is not None and entry[1].shape == weight.shape:
            converted = entry[1]
            converted.copy_(weight)
        else:
            converted = weight.detach().to(dtype)
    if cache is None:
        cache = {}
        setattr(weight, _CACHE_ATTR, cache)
    cache[key] = (signature, converted)
    return converted


def refresh_pla_gate_weights(weight: torch.Tensor) -> None:
    """Refresh derived copies after weight updates, preserving graph pointers.

    Writes through ``weight.data`` do not advance the Parameter's own
    version counter. Refresh explicitly rather than relying on version checks.
    The cache belongs to its source Parameter and cannot retain unloaded models.
    """
    cache = getattr(weight, _CACHE_ATTR, None)
    if not cache:
        return
    signature = _signature(weight)
    with torch.no_grad():
        for key, (_, converted) in list(cache.items()):
            if converted.shape != weight.shape:
                del cache[key]
                continue
            converted.copy_(weight)
            cache[key] = (signature, converted)
