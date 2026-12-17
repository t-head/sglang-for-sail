"""PPU QKV LoRA projection with a direct uniform-FP8 SWA store."""

import logging
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch

from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8
from sglang.srt.environ import envs
from sglang.srt.models import deepseek_v4_mhc as mhc


_MAIN_Q = 32768
_INDEX_Q = 4096
_LORA = 1280
logger = logging.getLogger(__name__)


def _fused_q8_positions(attn, batch, backend, rows, packet_weights):
    if (
        not packet_weights
        or rows not in (128, 256, 512)
        or not envs.SGLANG_EXPERIMENT_PPU_DSV41_FUSED_QKV_Q8.get()
    ):
        return None
    return backend.native_q_projection_positions(
        batch, attn.layer_id, attn.compress_ratio, rows, fused_qkv=True
    )


@dataclass
class _VerifyPositions:
    batch: object
    source: torch.Tensor
    stream: int
    i32: torch.Tensor | None = None


_VERIFY_POSITIONS: ContextVar[_VerifyPositions | None] = ContextVar(
    "ppu_dsv41_verify_positions", default=None
)


@contextmanager
def verify_qkv_positions_scope(batch, positions):
    """Share the position conversion inside one captured Verify forward."""
    if (
        positions.dtype != torch.int64
        or not positions.is_cuda
        or torch.compiler.is_compiling()
        or not torch.cuda.is_current_stream_capturing()
    ):
        yield
        return
    scope = _VerifyPositions(
        batch, positions, torch.cuda.current_stream(positions.device).cuda_stream
    )
    token = _VERIFY_POSITIONS.set(scope)
    try:
        yield
    finally:
        _VERIFY_POSITIONS.reset(token)


def _qkv_positions_i32(batch, positions):
    scope = _VERIFY_POSITIONS.get()
    if (
        scope is None
        or scope.batch is not batch
        or scope.source is not positions
        or torch.cuda.current_stream(positions.device).cuda_stream != scope.stream
    ):
        return positions.to(torch.int32)
    if scope.i32 is None:
        # Capture the cast once so replay still reads the current graph input.
        scope.i32 = positions.to(torch.int32)
    return scope.i32


def _is_channelwise_fp8(layer):
    from sglang.srt.layers.quantization.w8a8_fp8 import W8A8Fp8LinearMethod

    return isinstance(getattr(layer, "quant_method", None), W8A8Fp8LinearMethod)


def _channel_weight(layer, rows, cols):
    if (
        not _is_channelwise_fp8(layer)
        or getattr(layer, "bias", None) is not None
        or getattr(layer, "input_scale", None) is not None
        or getattr(layer, "weight_scale", None) is None
        or layer.weight.dtype != torch.float8_e4m3fn
        or layer.weight_scale.dtype != torch.float32
    ):
        return None
    # The channelwise quant-method stores a K,N transpose view.
    w, sf = layer.weight.t(), layer.weight_scale
    if (
        w.shape != (rows, cols)
        or sf.numel() != rows
        or not w.is_contiguous()
        or not sf.is_contiguous()
    ):
        return None
    return w, sf.view(rows, 1)


def _indexer_q_b(attn):
    indexer = attn.indexer
    if (
        indexer is None
        or attn.compress_ratio not in (1, 2)
        or getattr(indexer, "use_int8", True)
        or indexer.n_local_heads != 32
        or indexer.n_heads != 32
        or indexer.index_head_dim != 128
    ):
        return None
    return indexer.wq_b


def _adjacent(main, index):
    # Do not infer a spanning view from two unrelated allocations even if the
    # allocator happened to put them at adjacent addresses.
    return (
        main.device == index.device
        and main.untyped_storage().data_ptr() == index.untyped_storage().data_ptr()
        and index.storage_offset() == main.storage_offset() + main.numel()
    )


def pack_indexer_q_b(attn):
    """Co-locate offline per-channel weights before linear postprocessing.

    The ordinary paths still see their own original weights and scales. A
    single backing allocation avoids an extra weight copy for the opt-in.
    """
    from sglang.srt.layers.quantization.w8a8_fp8 import W8A8Fp8LinearMethod

    main, index = attn.wq_b, _indexer_q_b(attn)
    if index is None:
        return
    for layer, rows in ((main, _MAIN_Q), (index, _INDEX_Q)):
        if (
            not isinstance(layer.quant_method, W8A8Fp8LinearMethod)
            or layer.bias is not None
            or getattr(layer, "input_scale", None) is not None
            or layer.weight.shape != (rows, _LORA)
            or layer.weight.dtype != torch.float8_e4m3fn
            or layer.weight_scale is None
            or layer.weight_scale.shape != (rows, 1)
            or layer.weight_scale.dtype != torch.float32
            or any(
                not t.is_contiguous() or t.device != main.weight.device
                for t in (layer.weight, layer.weight_scale)
            )
        ):
            return
    for attr in ("weight", "weight_scale"):
        a, b = getattr(main, attr), getattr(index, attr)
        if not _adjacent(a, b):
            if attr == "weight":
                joined = torch.cat(
                    (a.data.view(torch.uint8), b.data.view(torch.uint8))
                ).view(a.dtype)
            else:
                joined = torch.cat((a.data, b.data))
            a.data, b.data = joined[:_MAIN_Q], joined[_MAIN_Q:]


def _combined_q_b(attn):
    index = _indexer_q_b(attn)
    if index is None:
        return None
    main = _channel_weight(attn.wq_b, _MAIN_Q, _LORA)
    tail = _channel_weight(index, _INDEX_Q, _LORA)
    if main is None or tail is None:
        return None
    if not all(_adjacent(a, b) for a, b in zip(main, tail)):
        return None
    n = _MAIN_Q + _INDEX_Q
    w, sf = main
    return w.as_strided((n, _LORA), w.stride()), sf.as_strided((n, 1), sf.stride())


def get_uniform_qkv(*, packet_weights=False):
    try:
        import deep_gemm
    except ImportError:
        return None

    name = "v41f_qkv_lora_uniform_fp8"
    if packet_weights:
        name += "_packet_q_b"
    api = getattr(getattr(deep_gemm, "experimental", None), name, None)
    return api if callable(api) else None


def try_project(attn, x, x_quant, positions, batch, attn_backend, pool):
    if (
        not attn.fuse_wqa_wkv
        or not attn.mega_wq_b_permuted
        or attn.q_head_norm
        or attn.attn_tp_size != 1
        or attn.n_local_heads != 64
        or attn.compress_ratio not in (0, 1, 2)
        or not pool.uniform_fp8
        or pool.request_window is not None
        or getattr(attn_backend, "pre_kv_store_hook", None) is not None
        or x.dtype != torch.bfloat16
        or x.ndim != 2
        or x.shape[1] != 5120
        or not x.is_contiguous()
        or x.shape[0] == 0
        or not (batch.forward_mode.is_decode() or batch.forward_mode.is_target_verify())
    ):
        return None

    rows = x.shape[0]
    packet_weights = getattr(attn.wq_b, "mega_q_b_project", None) is not None
    # Keep the existing pre-rotated Q8 path when the backend can use it.
    native_q_positions = getattr(attn_backend, "native_q_projection_positions", None)
    if packet_weights and (
        native_q_positions is None
        or native_q_positions(batch, attn.layer_id, attn.compress_ratio, rows)
        is not None
    ):
        return None

    api = get_uniform_qkv(packet_weights=packet_weights)
    if api is None:
        return None
    a = _channel_weight(attn.wqkv_a, 1792, 5120)
    if attn.indexer is not None:
        b = _combined_q_b(attn)
    else:
        b = _channel_weight(attn.wq_b, _MAIN_Q, _LORA)
    cos_sin = attn.mega_cos_sin_cache
    q_norm, kv_norm = attn.q_norm.weight, attn.kv_norm.weight
    if (
        a is None
        or b is None
        or cos_sin is None
        or cos_sin.ndim != 2
        or cos_sin.shape[1] != 64
        or cos_sin.dtype != torch.float32
        or q_norm.shape != (1280,)
        or kv_norm.shape != (512,)
        or q_norm.dtype != torch.bfloat16
        or kv_norm.dtype != torch.bfloat16
        or positions.shape != (rows,)
        or positions.dtype not in (torch.int32, torch.int64)
        or not positions.is_contiguous()
        or positions.device != x.device
        or any(
            t.device != x.device or not t.is_contiguous() or t.data_ptr() % 16
            for t in (*a, *b, q_norm, kv_norm, cos_sin)
        )
    ):
        return None

    cache = pool.get_swa_raw_buffer(attn.layer_id)
    page_size = pool.get_swa_key_page_size()
    if (
        cache.ndim != 2
        or cache.dtype != torch.float8_e4m3fn
        or cache.shape[1] != page_size * 512
        or not cache.is_contiguous()
        or cache.device != x.device
    ):
        return None
    if (
        isinstance(x_quant, getattr(mhc, "HcTokenFP8Input", ()))
        and x_quant.output_dtype == torch.bfloat16
        and x_quant.values.shape == x.shape
        and x_quant.values.dtype == torch.float8_e4m3fn
        and x_quant.scale.shape == (rows, 1)
        and x_quant.scale.dtype == torch.float32
        and all(
            t.device == x.device and t.is_contiguous() and t.data_ptr() % 16 == 0
            for t in (x_quant.values, x_quant.scale)
        )
    ):
        inputs = x_quant.values, x_quant.scale
    elif x_quant is not None:
        return None
    else:
        inputs = None

    slots = attn_backend.get_swa_out_cache_loc(batch)
    if (
        slots.shape != (rows,)
        or slots.dtype not in (torch.int32, torch.int64)
        or not slots.is_contiguous()
        or slots.device != x.device
    ):
        return None
    if inputs is None:
        inputs = sglang_per_token_quant_fp8(x)

    q8_positions = _fused_q8_positions(attn, batch, attn_backend, rows, packet_weights)
    q = x.new_empty(
        (rows, _MAIN_Q if packet_weights else b[0].shape[0]),
        dtype=x.dtype if q8_positions is None else torch.float8_e4m3fn,
    )
    index_q = None
    output_kwargs = {}
    if packet_weights and attn.indexer is not None:
        index_q = x.new_empty((rows, _INDEX_Q))
        output_kwargs["index_q"] = index_q
    api(
        inputs,
        a,
        b,
        q_norm,
        kv_norm,
        _qkv_positions_i32(batch, positions) if q8_positions is None else q8_positions,
        cos_sin,
        slots.to(torch.int32),
        q,
        cache.view(-1, page_size, 1, 512),
        attn.eps,
        skip_slot_zero=True,
        **output_kwargs,
    )
    if q8_positions is not None and not getattr(
        attn_backend, "_fused_qkv_q8_logged", False
    ):
        logger.info("DSV41_FUSED_QKV_Q8_HIT rows=%d layer=%d", rows, attn.layer_id)
        attn_backend._fused_qkv_q8_logged = True
    main_q = q
    if not packet_weights and attn.indexer is not None:
        index_q = q[:, _MAIN_Q:]
        main_q = q[:, :_MAIN_Q].contiguous()
    return main_q.view(rows, 64, 512), index_q
