"""Optional PPU FP8 sparse prefill using the installed FlashMLA runtime."""

import importlib
import logging
from functools import lru_cache

_logger = logging.getLogger(__name__)
_logged = set()
# The qualified 8K TP2 deployment uses 1,448,256 physical KV slots.
# Bound the temporary 576-byte-per-slot canvas to 864 MB.
_MAX_CONVERTED_KV_ROWS = 1_500_000


def _log_once(route, **fields):
    if route not in _logged:
        from sglang.srt.runtime_context import get_parallel

        _logged.add(route)
        _logger.info(
            "PPU native FlashMLA %s returned: TP rank=%d %s",
            route,
            get_parallel().attn_tp_rank,
            " ".join(f"{key}={value}" for key, value in fields.items()),
        )


def supports_backend(backend):
    """Only the qualified physical D576/packed656, single-pool PPU layout."""
    if not (
        backend.dsa_kv_cache_store_fp8
        and backend.dsa_prefill_impl == backend.dsa_decode_impl == "flashmla_kv"
        and backend.device_capability == (8, 9)
        and backend.physical_page_size == 64
        and backend.attn_dcp_size == 1
        and backend.dsa_index_kpool == 1
        and backend.dsa_index_topk == 2048
        and backend.kv_cache_dim == 656
        and backend.kv_lora_rank == 512
        and backend.qk_rope_head_dim == 64
        and backend.num_q_heads == 64
        and backend.hisparse_coordinator is None
    ):
        return False
    from sglang.srt.runtime_context import get_parallel

    return get_parallel().attn_cp_size == 1


@lru_cache(maxsize=1)
def get_api():
    """Use the image wheel to share its native type registrations with decode."""
    try:
        api = importlib.import_module("flash_mla")
    except ModuleNotFoundError as error:
        if error.name != "flash_mla":
            raise
        _logger.warning(
            "FlashMLA FP8 prefill unavailable because flash_mla is not installed"
        )
        return None
    required = (
        "flash_mla_sparse_quantized_fwd",
        "QuantizedAttentionConfig",
    )
    if any(not hasattr(api, name) for name in required):
        raise ImportError("Installed FlashMLA lacks the PPU FP8 prefill API")
    return api


def get_prefill_api(backend):
    from sglang.srt.environ import envs

    if envs.SGLANG_SAIL_ENABLE_FLASHMLA_NATIVE_PREFILL.get() and supports_backend(
        backend
    ):
        return get_api()
    return None


def try_prefill(
    api,
    backend,
    forward_batch,
    q_all,
    kv_cache,
    indices,
    sm_scale,
    d_v,
    *,
    layer_id=None,
):
    """Return None outside ordinary large main-prefill; do not alter fallback."""
    import torch
    from sglang.srt.environ import envs
    from sglang.srt.layers.attention.dsa.dsa_prefill_cuda_graph import (
        _is_in_piecewise_or_breakable_cuda_graph,
    )
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.model_executor.runner import get_is_capture_mode
    from sglang.srt.model_executor.runner_utils.prefill_graph import (
        is_in_prefill_graph_scope,
    )
    from sglang.srt.runtime_context import get_parallel

    if (
        not (
            forward_batch.forward_mode == ForwardMode.EXTEND
            and backend._indexer_is_draft_worker is False
            and not get_is_capture_mode()
            and not is_in_prefill_graph_scope()
            and not _is_in_piecewise_or_breakable_cuda_graph()
            and get_parallel().attn_cp_size == 1
            and q_all.dtype == torch.bfloat16
            and q_all.ndim == 3
            and q_all.shape[0] >= 1024
            and tuple(q_all.shape[1:]) == (64, 576)
            and kv_cache.dtype == torch.float8_e4m3fn
            and kv_cache.ndim == 3
            and tuple(kv_cache.shape[1:]) == (1, 656)
            and 0 < kv_cache.shape[0] <= _MAX_CONVERTED_KV_ROWS
            and kv_cache.shape[0] % 64 == 0
            and kv_cache.stride(0) == 656
            and kv_cache.stride(-1) == 1
            and indices.dtype == torch.int32
            and tuple(indices.shape) == (q_all.shape[0], 2048)
            and d_v == 512
        )
        or torch.cuda.is_current_stream_capturing()
    ):
        return None

    from sglang.kernels.ops.kvcache.ppu_mla_fp8 import convert_pool
    from sglang.kernels.ops.quantization.ppu_mla_q_fp8 import prepare_q

    table = None
    if envs.SGLANG_SAIL_ENABLE_FLASHMLA_PREFILL_REQUEST_PAGES.get():
        from sglang.srt.hardware_backend.ppu.attention.flashmla_request_pages import (
            select_request_table,
        )

        table = select_request_table(
            api, backend, forward_batch, q_all, kv_cache, indices, d_v, layer_id
        )
    if table is None:
        flat = convert_pool(kv_cache)
    else:
        from sglang.kernels.ops.attention.dsa.ppu_mla_request_pages import (
            mark_request_pages,
        )
        from sglang.kernels.ops.kvcache.ppu_mla_request_pages import (
            convert_request_pages,
        )

        flags = mark_request_pages(table, kv_cache.shape[0])
        flat = convert_request_pages(kv_cache, flags)

    q = prepare_q(q_all)
    output, _, _ = api.flash_mla_sparse_quantized_fwd(
        q=q,
        kv=flat,
        indices=indices.unsqueeze(1),
        sm_scale=sm_scale,
        d_v=d_v,
        quantization=api.QuantizedAttentionConfig(q_scale=1.0, kv_scale=1.0),
        attn_sink=None,
        topk_length=None,
        compute_aux=False,
        trusted_full_topk=False,
    )
    _log_once(
        "FP8 sparse prefill request pages"
        if table is not None
        else "FP8 sparse prefill",
        runtime=api.__name__,
        rows=q.shape[0],
        physical_rows=kv_cache.shape[0],
    )
    return output.unsqueeze(1)
