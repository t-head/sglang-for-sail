"""Top-level TileLang multi-query sparse QSA operator entry point (PPU1.5)."""

from __future__ import annotations

import math

import torch

from sglang.kernels.ops.attention.qsa.tilelang.common import (
    MAX_Q_PER_KV,
    MAX_SLOTS,
    MAX_SMEM_BYTES,
    MAX_TOPK,
    TileLangQSACompileError,
    _get_ppu_backend,
    cdiv,
    is_available,
)
from sglang.kernels.ops.attention.qsa.tilelang.heuristics import (
    SparseQSAAttentionConfigs,
    can_fit_attention_smem,
    get_optimal_configs,
)


def split_buffer_shapes(
    num_queries: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    block_q: int,
    num_splits: int,
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int, int], tuple[int, int]]:
    """Return ``(stat_shape, acc_shape, cnt_shape)`` for Split-K partial buffers."""
    if num_splits not in (2, 4, 8, 16, 32):
        raise ValueError(
            f"num_splits must be one of 1, 2, 4, 8, 16, 32, got {num_splits}"
        )
    groups = cdiv(num_queries, block_q)
    rows = block_q * (num_q_heads // num_kv_heads)
    stat_shape = (groups, num_kv_heads, num_splits, rows)
    acc_shape = (*stat_shape, head_dim)
    cnt_shape = (groups, num_kv_heads)
    return stat_shape, acc_shape, cnt_shape


def split_buffers(
    num_queries: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    block_q: int,
    num_splits: int,
    device: torch.device,
) -> tuple:
    """Return freshly allocated ``(PartialMax, PartialSum, PartialAcc, Counters)``."""
    if num_splits == 1:
        return None, None, None, None
    stat_shape, acc_shape, cnt_shape = split_buffer_shapes(
        num_queries, num_q_heads, num_kv_heads, head_dim, block_q, num_splits
    )
    return (
        torch.empty(stat_shape, dtype=torch.float32, device=device),
        torch.empty(stat_shape, dtype=torch.float32, device=device),
        torch.empty(acc_shape, dtype=torch.float32, device=device),
        torch.zeros(cnt_shape, dtype=torch.int32, device=device),
    )


def check_tilelang_qsa_support(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    check_backend: bool = True,
) -> tuple[bool, str | None]:
    """Validate tensor contract and (optionally) PPU1.5 TileLang availability."""
    if not q.is_cuda:
        return False, "requires CUDA/PPU tensors"
    if q.ndim != 3:
        return (
            False,
            f"requires Q shaped [queries, q_heads, dim], got {tuple(q.shape)}",
        )
    if k.ndim != 3 or v.shape != k.shape:
        return False, "requires K/V shaped [slots, kv_heads, dim]"
    if k.device != q.device or v.device != q.device:
        return False, "requires Q/K/V on the same device"
    if not k.is_contiguous() or not v.is_contiguous():
        return False, "requires contiguous K/V"

    fp8 = k.dtype == v.dtype == torch.float8_e4m3fn and q.dtype in (
        torch.bfloat16,
        torch.float8_e4m3fn,
    )
    bf16 = q.dtype == torch.bfloat16 and k.dtype == v.dtype == torch.bfloat16
    if not (fp8 or bf16):
        return False, "supports BF16 Q/K/V, or BF16/FP8 Q with FP8 E4M3 K/V"

    head_align = 128 if fp8 else 64
    head_dim = q.shape[-1]
    if (
        head_dim <= 0
        or head_dim % head_align != 0
        or k.shape[-1] != head_dim
        or v.shape[-1] != head_dim
    ):
        return (
            False,
            f"requires head dim aligned to {head_align}, got "
            f"head_dim={head_dim}, k={k.shape[-1]}, v={v.shape[-1]}",
        )

    num_q_heads = q.shape[1]
    num_kv_heads = k.shape[1]
    if num_kv_heads <= 0 or num_q_heads <= 0 or num_q_heads % num_kv_heads != 0:
        return (
            False,
            f"requires query heads to divide KV heads, got {num_q_heads}/{num_kv_heads}",
        )
    q_per_kv = num_q_heads // num_kv_heads
    if q_per_kv > MAX_Q_PER_KV:
        return (
            False,
            f"supports at most {MAX_Q_PER_KV} query heads per KV head, got {q_per_kv}",
        )
    if not can_fit_attention_smem(num_q_heads, num_kv_heads, head_dim, k.dtype):
        return (
            False,
            f"exceeds {MAX_SMEM_BYTES}-byte PPU shared memory limit for "
            f"head_dim={head_dim}, q_per_kv={q_per_kv}, kv_dtype={k.dtype}",
        )
    if not 0 < k.shape[0] <= MAX_SLOTS:
        return (
            False,
            f"requires KV pool slots in [1, {MAX_SLOTS}], got {k.shape[0]}",
        )
    if check_backend and not is_available():
        return False, "requires PPU1.5 TileLang"
    return True, None


def _infer_queries_per_req(
    queries: int,
    batches: int,
    queries_per_req: int | None,
) -> int | None:
    if queries_per_req is not None or queries > 512:
        return queries_per_req
    if batches > 0 and queries > batches:
        return max(1, queries // batches)
    return 1


def resolve_tilelang_qsa_configs(
    num_q_heads: int,
    num_kv_heads: int,
    queries: int,
    kv_dtype: torch.dtype,
    *,
    batches: int,
    head_dim: int,
    queries_per_req: int | None = None,
) -> SparseQSAAttentionConfigs:
    """Resolve launch configuration after inferring ``queries_per_req``."""
    inferred_qpr = _infer_queries_per_req(queries, batches, queries_per_req)
    return get_optimal_configs(
        num_q_heads,
        num_kv_heads,
        queries,
        kv_dtype,
        queries_per_req=inferred_qpr,
        head_dim=head_dim,
    )


def _validate_split_partials(
    partials: tuple,
    *,
    queries: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    block_q: int,
    num_splits: int,
    device: torch.device,
) -> None:
    if len(partials) != 4:
        raise ValueError(f"partials must be a 4-tuple, got length {len(partials)}")
    p_max, p_sum, p_acc, counters = partials
    stat_shape, acc_shape, cnt_shape = split_buffer_shapes(
        queries, num_q_heads, num_kv_heads, head_dim, block_q, num_splits
    )
    for name, tensor, expected_shape, expected_dtype in (
        ("PartialMax", p_max, stat_shape, torch.float32),
        ("PartialSum", p_sum, stat_shape, torch.float32),
        ("PartialAcc", p_acc, acc_shape, torch.float32),
        ("Counters", counters, cnt_shape, torch.int32),
    ):
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.device != device
            or tensor.dtype != expected_dtype
            or tuple(tensor.shape) != expected_shape
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                f"Invalid split-K {name} buffer: expected contiguous "
                f"{expected_dtype} tensor of shape {expected_shape} on {device}"
            )


def _validate_sparse_qsa_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    topk_indices: torch.Tensor,
    token_to_batch_idx: torch.Tensor,
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    seq_lens: torch.Tensor | None = None,
    *,
    sm_scale: float = 1.0,
) -> None:
    if not (math.isfinite(sm_scale) and sm_scale > 0):
        raise ValueError(
            f"TileLang QSA requires a finite positive sm_scale, got {sm_scale}"
        )
    supported, reason = check_tilelang_qsa_support(q, k, v, check_backend=False)
    if not supported:
        raise ValueError(f"Unsupported TileLang QSA inputs: {reason}")
    if topk_indices.device != q.device:
        raise ValueError("requires topk_indices on the same device as Q")
    queries, topk = topk_indices.shape
    if topk > MAX_TOPK:
        raise ValueError(f"topk ({topk}) exceeds MAX_TOPK ({MAX_TOPK})")
    if token_to_batch_idx.ndim != 1 or token_to_batch_idx.device != q.device:
        raise ValueError("requires 1D token_to_batch_idx on the same device as Q")
    if token_to_batch_idx.shape[0] < queries:
        raise ValueError(
            f"token_to_batch_idx length ({token_to_batch_idx.shape[0]}) < queries ({queries})"
        )
    if (
        req_pool_indices.ndim != 1
        or req_pool_indices.device != q.device
        or req_pool_indices.shape[0] <= 0
    ):
        raise ValueError(
            "requires non-empty 1D req_pool_indices on the same device as Q"
        )
    if (
        req_to_token.ndim != 2
        or req_to_token.device != q.device
        or req_to_token.shape[0] <= 0
        or req_to_token.shape[1] <= 0
    ):
        raise ValueError("requires non-empty 2D req_to_token on the same device as Q")
    if seq_lens is not None:
        if (
            seq_lens.ndim != 1
            or seq_lens.device != q.device
            or seq_lens.shape[0] < req_pool_indices.shape[0]
        ):
            raise ValueError(
                "requires 1D seq_lens on the same device as Q with length >= batches"
            )
    if topk > 0:
        _, num_q_heads, head_dim = q.shape
        max_queries = min(
            (2**31 - 1) // (num_q_heads * head_dim),
            (2**31 - 1) // topk,
        )
        if queries > max_queries:
            raise ValueError(
                f"queries ({queries}) exceeds int32 indexing limit ({max_queries})"
            )


def sparse_qsa_tilelang(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    topk_indices: torch.Tensor,
    token_to_batch_idx: torch.Tensor,
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    sm_scale: float,
    queries_per_req: int | None = None,
    *,
    seq_lens: torch.Tensor | None = None,
    partials: tuple | None = None,
) -> torch.Tensor:
    """Run PPU1.5 TileLang multi-query QSA (validate + compile before GPU launch)."""
    if topk_indices.ndim != 2:
        raise TileLangQSACompileError(
            f"requires 2D topk_indices [queries, topk], got {tuple(topk_indices.shape)}"
        )
    if q.ndim != 3:
        raise TileLangQSACompileError(
            f"requires Q shaped [queries, q_heads, dim], got {tuple(q.shape)}"
        )
    queries, topk = topk_indices.shape
    _, num_q_heads, head_dim = q.shape
    if q.shape[0] != queries:
        raise TileLangQSACompileError(
            f"Q rows ({q.shape[0]}) must match topk_indices rows ({queries})"
        )
    if queries == 0 or topk == 0:
        return torch.zeros(
            (queries, num_q_heads, head_dim), dtype=torch.bfloat16, device=q.device
        )

    try:
        target, _ = _get_ppu_backend()
        if target.get("kind") != "ppu" or target.get("arch") != "ppu_15":
            raise RuntimeError(
                "sparse_qsa_tilelang only supports PPU1.5 (ZW-M890P, "
                f"target=ppu_15), got {target}"
            )
        _validate_sparse_qsa_inputs(
            q,
            k,
            v,
            topk_indices,
            token_to_batch_idx,
            req_pool_indices,
            req_to_token,
            seq_lens=seq_lens,
            sm_scale=sm_scale,
        )

        num_slots, num_kv_heads, _ = k.shape
        batches = int(req_pool_indices.shape[0])
        kv_dtype = k.dtype
        configs = resolve_tilelang_qsa_configs(
            num_q_heads,
            num_kv_heads,
            queries,
            kv_dtype,
            batches=batches,
            head_dim=head_dim,
            queries_per_req=queries_per_req,
        )
        if configs.num_splits > 1 and partials is not None and partials[0] is not None:
            _validate_split_partials(
                partials,
                queries=queries,
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                block_q=configs.block_q,
                num_splits=configs.num_splits,
                device=q.device,
            )
        from sglang.kernels.ops.attention.qsa.tilelang.attention_kernel import (
            sparse_qsa_attention,
        )
        from sglang.kernels.ops.attention.qsa.tilelang.prepare_kernel import (
            prepare_indices,
        )

        address_limit = (2**31 - 1) // (num_kv_heads * head_dim)
        int64_kv_addr = num_slots > address_limit
        attn_kernel = sparse_qsa_attention(
            num_q_heads,
            num_kv_heads,
            head_dim,
            topk,
            sm_scale,
            q.dtype,
            kv_dtype,
            block_q=configs.block_q,
            stages=configs.stages,
            block_n=configs.block_n,
            threads=configs.threads,
            num_splits=configs.num_splits,
            int64_kv_addr=int64_kv_addr,
        )
    except torch.cuda.OutOfMemoryError:
        raise
    except TileLangQSACompileError:
        raise
    except (
        AssertionError,
        ValueError,
        RuntimeError,
        ImportError,
        AttributeError,
    ) as exc:
        raise TileLangQSACompileError(str(exc)) from exc

    unioned_slots, unioned_masks, valid_counts = prepare_indices(
        topk_indices,
        token_to_batch_idx[:queries],
        req_pool_indices,
        req_to_token,
        num_slots,
        configs.block_q,
        seq_lens=seq_lens,
    )
    # BF16 -> FP8 conversion is fused into sparse_qsa_attention's Q load.
    q = q.contiguous()
    output = torch.empty(
        (queries, num_q_heads, head_dim), dtype=torch.bfloat16, device=q.device
    )
    if configs.num_splits == 1:
        launch_partials = (None, None, None, None)
    elif partials is not None and partials[0] is not None:
        launch_partials = partials
    else:
        launch_partials = split_buffers(
            queries,
            num_q_heads,
            num_kv_heads,
            head_dim,
            configs.block_q,
            configs.num_splits,
            q.device,
        )
    attn_kernel(
        q,
        k,
        v,
        unioned_slots,
        unioned_masks,
        valid_counts,
        *launch_partials,
        output,
    )
    return output
