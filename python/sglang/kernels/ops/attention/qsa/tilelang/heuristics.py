"""Launch-config heuristics for PPU1.5 (ZW-M890P) TileLang QSA kernels."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from sglang.kernels.ops.attention.qsa.tilelang.common import (
    _SMEM_ALIGN,
    MAX_SMEM_BYTES,
    cdiv,
)

_SMEM_TILE_ALIGN = 1024
# Conservative 128B-aligned overhead for scalar/metadata shared buffers in
# _prepare_indices_kernel (scratch[32], req_smem[16], bound_smem[16]) and
# _map_slots_kernel (flags[2], scratch[32]).
_PREPARE_FIXED_SMEM_BYTES = 3 * _SMEM_ALIGN
_MAP_SLOTS_FIXED_SMEM_BYTES = 2 * _SMEM_ALIGN


def prepare_uses_mask_scratch(
    topk: int,
    block_q: int,
    threads: int,
    num_union_buckets: int,
    pack_mask: bool,
) -> bool:
    """Whether ``_prepare_indices_kernel`` stores ``mask_scratch`` in global memory."""
    pack = bool(pack_mask) and block_q > 1
    side_mask = block_q > 1 and not pack
    if not side_mask:
        return False
    capacity = cdiv(block_q * topk * 4, _SMEM_ALIGN) * _SMEM_ALIGN // 4
    union_bytes = capacity * 4 + num_union_buckets * 8 + _PREPARE_FIXED_SMEM_BYTES
    mask_bytes = cdiv(capacity * 2, _SMEM_ALIGN) * _SMEM_ALIGN
    if union_bytes + mask_bytes > MAX_SMEM_BYTES:
        return True
    shared_mask = min(2048 // threads, MAX_SMEM_BYTES // union_bytes) == min(
        2048 // threads, MAX_SMEM_BYTES // (union_bytes + mask_bytes)
    )
    return not shared_mask


def estimate_prepare_smem_bytes(
    topk: int,
    block_q: int,
    threads: int,
    num_union_buckets: int,
    *,
    pack_mask: bool = True,
) -> int:
    """Conservative upper bound on dynamic shared memory used by prepare kernels."""
    capacity = cdiv(block_q * topk * 4, _SMEM_ALIGN) * _SMEM_ALIGN // 4
    if block_q == 1:
        return capacity * 4 + _MAP_SLOTS_FIXED_SMEM_BYTES
    total = capacity * 4 + num_union_buckets * 8 + _PREPARE_FIXED_SMEM_BYTES
    if not bool(pack_mask) and not prepare_uses_mask_scratch(
        topk, block_q, threads, num_union_buckets, pack_mask
    ):
        total += cdiv(capacity * 2, _SMEM_ALIGN) * _SMEM_ALIGN
    return total


def get_prepare_configs(
    batches: int, block_q: int, num_queries: int
) -> tuple[int, int]:
    """Return ``(threads, num_union_buckets)`` tuned for ZW-M890P (39 SMs)."""
    if block_q == 1:
        return (1024, 1024) if num_queries <= 128 else (256, 256)
    if block_q >= 4 and num_queries >= 8192:
        return 1024, 4096
    if block_q >= 7:
        return 1024, 2048
    if num_queries >= 8192:
        return 512, 2048
    if batches == 1 and num_queries >= 512:
        return 512, 512
    groups = cdiv(num_queries, block_q)
    # 1024 threads fits 2 CTAs/SM = 78 CTAs/wave on 39 SMs; switch to 512
    # threads (4 CTAs/SM = 156 CTAs/wave) once groups exceed 1 wave.
    if groups > 78 and num_queries < 512:
        return 512, 2048
    return 1024, 4096


@dataclass(frozen=True)
class SparseQSAAttentionConfigs:
    block_q: int
    block_n: int
    threads: int
    stages: int
    num_splits: int = 1


def _decode_num_splits(
    base_grid: int,
    *,
    target_grid: int = 32,
    max_splits: int = 8,
) -> int:
    """Largest power-of-two split count in ``[1, max_splits]`` keeping ``base_grid * s <= target_grid``."""
    splits = 1
    while splits < max_splits and base_grid * (splits * 2) <= target_grid:
        splits *= 2
    return splits


def _select_pv_warp_split(
    qk_m_warps: int,
    block_m: int,
    block_n: int,
    num_warps: int,
    head_dim: int,
    mma_n_pv: int,
) -> tuple[int, int, int] | None:
    if num_warps == qk_m_warps:
        return (num_warps, 1, head_dim) if head_dim % mma_n_pv == 0 else None
    best = None
    best_load = None
    for n_pv in range(num_warps, 0, -1):
        if num_warps % n_pv != 0 or head_dim % n_pv != 0:
            continue
        m_pv = num_warps // n_pv
        n_cols = head_dim // n_pv
        if qk_m_warps % m_pv != 0 or n_cols % mma_n_pv != 0:
            continue
        load = block_n * (m_pv * head_dim + n_pv * block_m)
        if best_load is None or load < best_load:
            best = (m_pv, n_pv, n_cols)
            best_load = load
    return best


def _has_valid_pv_split(
    qk_m_warps: int, num_warps: int, head_dim: int, mma_n_pv: int
) -> bool:
    return (
        _select_pv_warp_split(
            qk_m_warps, qk_m_warps * 16, 16, num_warps, head_dim, mma_n_pv
        )
        is not None
    )


def estimate_attention_smem_bytes(
    q_per_kv: int,
    head_dim: int,
    kv_dtype: torch.dtype,
    *,
    block_q: int,
    block_n: int,
    threads: int,
    stages: int,
    num_splits: int = 1,
) -> int:
    """Conservative upper bound on dynamic shared memory used by ``sparse_qsa_attention``.

    Each shared allocation is rounded up to ``_SMEM_TILE_ALIGN`` (1024 bytes)
    without assuming lifetime reuse across buffers, bounding TileLang's
    ``MergeSharedMemoryAllocations`` layout for swizzled tiles.
    """
    fp8 = kv_dtype == torch.float8_e4m3fn
    elem_bytes = 1 if fp8 else 2
    mma_n_pv = 32 // elem_bytes
    qk_m_warps = cdiv(block_q * q_per_kv, 16)
    block_m = qk_m_warps * 16
    if threads <= 0 or threads % (qk_m_warps * 32) != 0:
        raise ValueError(
            f"threads ({threads}) must be a positive multiple of "
            f"qk_m_warps * 32 ({qk_m_warps * 32})"
        )
    num_warps = threads // 32
    qk_n_warps = num_warps // qk_m_warps
    use_shortcut = qk_n_warps == 1
    pv_split = _select_pv_warp_split(
        qk_m_warps, block_m, block_n, num_warps, head_dim, mma_n_pv
    )
    direct_rescale = True if pv_split is None else (pv_split[0] == qk_m_warps)

    ring_size = 1 << stages.bit_length()
    slots_col_align = max(1, 256 // ring_size)
    union_slots_cols = cdiv(block_n, slots_col_align) * slots_col_align
    mask_pad = cdiv(block_n * 2, _SMEM_TILE_ALIGN) * (_SMEM_TILE_ALIGN // 2)
    stat_len = cdiv(block_m * 4, _SMEM_ALIGN) * _SMEM_ALIGN // 4

    def _align(size: int) -> int:
        return cdiv(size, _SMEM_TILE_ALIGN) * _SMEM_TILE_ALIGN

    total = _align(stages * block_n * head_dim * elem_bytes)  # kv_shared
    if use_shortcut:
        total += _align(block_m * head_dim * elem_bytes)  # q_shared
    else:
        total += _align(block_m * block_n * elem_bytes)  # p_shared
    if qk_n_warps > 1:
        total += _align(qk_n_warps * block_m * 4 * 4)  # reduce_smem
    if not direct_rescale:
        total += _align(block_m * 4 * 4)  # row_scale
    total += _align(stat_len * 4)  # inv_sum
    total += _align(ring_size * union_slots_cols * 4)  # union_slots
    if block_q > 1:
        total += _align(mask_pad * 2)  # mask_block
    if num_splits > 1:
        total += _align(4)  # last_arrival
        total += _align(num_splits * block_m * 4)  # split_weights
    return total


def _is_valid_attention_config(
    q_per_kv: int,
    head_dim: int,
    kv_dtype: torch.dtype,
    cfg: SparseQSAAttentionConfigs,
) -> bool:
    fp8 = kv_dtype == torch.float8_e4m3fn
    elem_bytes = 1 if fp8 else 2
    mma_k = 32 // elem_bytes
    mma_n_pv = 32 // elem_bytes
    if not (1 <= cfg.block_q <= 16 and 1 <= cfg.stages <= 4):
        return False
    if cfg.num_splits not in (1, 2, 4, 8, 16, 32):
        return False
    if cfg.block_n <= 0 or cfg.block_n % 16 != 0 or cfg.block_n % mma_k != 0:
        return False
    qk_m_warps = cdiv(cfg.block_q * q_per_kv, 16)
    block_m = qk_m_warps * 16
    if cfg.block_q == 16 and block_m != cfg.block_q * q_per_kv:
        return False
    if cfg.threads <= 0 or cfg.threads > 1024 or cfg.threads % (qk_m_warps * 32) != 0:
        return False
    num_warps = cfg.threads // 32
    qk_n_warps = num_warps // qk_m_warps
    if cfg.block_n % (qk_n_warps * 16) != 0:
        return False
    if qk_n_warps > 1 and (
        (cfg.block_n * elem_bytes) % 64 != 0 or (cfg.block_n // mma_k) % 2 != 0
    ):
        return False
    if (
        _select_pv_warp_split(
            qk_m_warps, block_m, cfg.block_n, num_warps, head_dim, mma_n_pv
        )
        is None
    ):
        return False
    return (
        estimate_attention_smem_bytes(
            q_per_kv,
            head_dim,
            kv_dtype,
            block_q=cfg.block_q,
            block_n=cfg.block_n,
            threads=cfg.threads,
            stages=cfg.stages,
            num_splits=cfg.num_splits,
        )
        <= MAX_SMEM_BYTES
    )


def _fit_smem_budget(
    q_per_kv: int,
    head_dim: int,
    kv_dtype: torch.dtype,
    cfg: SparseQSAAttentionConfigs,
) -> SparseQSAAttentionConfigs | None:
    """Return ``cfg`` unchanged if it fits ``MAX_SMEM_BYTES``, else retile to fit."""
    if (
        estimate_attention_smem_bytes(
            q_per_kv,
            head_dim,
            kv_dtype,
            block_q=cfg.block_q,
            block_n=cfg.block_n,
            threads=cfg.threads,
            stages=cfg.stages,
            num_splits=cfg.num_splits,
        )
        <= MAX_SMEM_BYTES
    ):
        return cfg

    fp8 = kv_dtype == torch.float8_e4m3fn
    elem_bytes = 1 if fp8 else 2
    mma_k = 32 // elem_bytes
    min_split_bn = 64 // elem_bytes
    orig_m_warps = cdiv(cfg.block_q * q_per_kv, 16)
    orig_n_warps = cfg.threads // (orig_m_warps * 32)

    bn_set = {
        bn
        for bn in (cfg.block_n, 192, 128, 96, 64, 32, 16)
        if bn <= cfg.block_n and bn % mma_k == 0
    }
    bn_set.add(min_split_bn)
    block_n_candidates = sorted(
        (bn for bn in bn_set if bn <= cfg.block_n), reverse=True
    ) + sorted((bn for bn in bn_set if bn > cfg.block_n))

    split_candidates = (cfg.num_splits,) if cfg.num_splits == 1 else (cfg.num_splits, 1)
    stage_groups = (tuple(range(cfg.stages, 1, -1)), (1,))

    for num_splits in split_candidates:
        for stage_group in stage_groups:
            if not stage_group:
                continue
            for block_q in range(cfg.block_q, 0, -1):
                qk_m_warps = cdiv(block_q * q_per_kv, 16)
                max_n_warps = 32 // qk_m_warps
                if max_n_warps < 1:
                    continue
                for block_n in block_n_candidates:
                    n_warps_limit = min(max_n_warps, block_n // 16)
                    if orig_n_warps == 1:
                        n_warps_candidates = [w for w in (1, 2) if w <= n_warps_limit]
                    else:
                        n_warps_candidates = []
                        w = min(orig_n_warps, n_warps_limit)
                        p = 1
                        while p * 2 <= w:
                            p *= 2
                        while p >= 1:
                            n_warps_candidates.append(p)
                            p //= 2
                    for stages in stage_group:
                        for qk_n_warps in n_warps_candidates:
                            cand = SparseQSAAttentionConfigs(
                                block_q=block_q,
                                block_n=block_n,
                                threads=qk_m_warps * 32 * qk_n_warps,
                                stages=stages,
                                num_splits=num_splits,
                            )
                            if _is_valid_attention_config(
                                q_per_kv, head_dim, kv_dtype, cand
                            ):
                                return cand
    return None


def can_fit_attention_smem(
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    kv_dtype: torch.dtype,
) -> bool:
    """Whether at least one valid ``sparse_qsa_attention`` tile fits ``MAX_SMEM_BYTES``."""
    if (
        kv_dtype not in (torch.bfloat16, torch.float8_e4m3fn)
        or num_q_heads <= 0
        or num_kv_heads <= 0
        or num_q_heads % num_kv_heads != 0
        or head_dim <= 0
    ):
        return False
    q_per_kv = num_q_heads // num_kv_heads
    qk_m_warps = cdiv(q_per_kv, 16)
    if qk_m_warps * 32 > 1024:
        return False
    elem_bytes = 1 if kv_dtype == torch.float8_e4m3fn else 2
    mma_k = 32 // elem_bytes
    min_split_bn = 64 // elem_bytes
    candidates = (
        SparseQSAAttentionConfigs(1, mma_k, qk_m_warps * 32, 1, 1),
        SparseQSAAttentionConfigs(1, min_split_bn, qk_m_warps * 64, 1, 1),
    )
    return any(
        _is_valid_attention_config(q_per_kv, head_dim, kv_dtype, cand)
        for cand in candidates
    )


def _align_pv_threads(
    qk_m_warps: int, threads: int, head_dim: int, mma_n_pv: int
) -> int:
    qk_n_warps = threads // (qk_m_warps * 32)
    while qk_n_warps > 1 and not _has_valid_pv_split(
        qk_m_warps, qk_m_warps * qk_n_warps, head_dim, mma_n_pv
    ):
        qk_n_warps //= 2
    return qk_m_warps * 32 * qk_n_warps


def get_optimal_configs(
    num_q_heads: int,
    num_kv_heads: int,
    num_queries: int,
    kv_dtype: torch.dtype,
    *,
    queries_per_req: int | None = None,
    head_dim: int = 256,
) -> SparseQSAAttentionConfigs:
    """Select QSA launch config for ZW-M890P (39 SMs) across prefill, decode, and verify."""
    if kv_dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        raise ValueError(f"kv dtype must be bfloat16 or float8_e4m3fn, got {kv_dtype}")
    if queries_per_req is not None and queries_per_req < 1:
        raise ValueError(f"queries_per_req must be >= 1, got {queries_per_req}")
    if num_q_heads <= 0 or num_kv_heads <= 0 or num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_q_heads ({num_q_heads}) must be a positive multiple of "
            f"num_kv_heads ({num_kv_heads})"
        )
    if head_dim <= 0:
        raise ValueError(f"head_dim must be positive, got {head_dim}")

    cfg = _get_optimal_configs_impl(
        num_q_heads,
        num_kv_heads,
        num_queries,
        kv_dtype,
        queries_per_req=queries_per_req,
    )
    q_per_kv = num_q_heads // num_kv_heads
    qk_m_warps = (cfg.block_q * q_per_kv + 15) // 16
    mma_n_pv = 32 if kv_dtype == torch.float8_e4m3fn else 16
    threads = _align_pv_threads(qk_m_warps, cfg.threads, head_dim, mma_n_pv)
    if threads != cfg.threads:
        cfg = SparseQSAAttentionConfigs(
            block_q=cfg.block_q,
            block_n=cfg.block_n,
            threads=threads,
            stages=cfg.stages,
            num_splits=cfg.num_splits,
        )
    fitted = _fit_smem_budget(q_per_kv, head_dim, kv_dtype, cfg)
    if fitted is None:
        raise ValueError(
            f"TileLang QSA exceeds {MAX_SMEM_BYTES}-byte shared memory limit "
            f"for head_dim={head_dim}, q_per_kv={q_per_kv}, kv_dtype={kv_dtype}"
        )
    return fitted


def _get_optimal_configs_impl(
    num_q_heads: int,
    num_kv_heads: int,
    num_queries: int,
    kv_dtype: torch.dtype,
    *,
    queries_per_req: int | None = None,
) -> SparseQSAAttentionConfigs:

    q_per_kv = num_q_heads // num_kv_heads
    fp8 = kv_dtype == torch.float8_e4m3fn
    kv_queries = num_queries * num_kv_heads

    if q_per_kv not in (6, 8, 12):
        # Fallback for untuned GQA ratios using the shortcut path (qk_n_warps == 1),
        # which accepts any qk_m_warps for both BF16 and FP8.
        if queries_per_req == 1:
            block_q = 1
            qk_m_warps = (block_q * q_per_kv + 15) // 16
            base_grid = num_kv_heads * cdiv(num_queries, block_q)
            splits = (
                _decode_num_splits(base_grid, max_splits=8) if kv_queries <= 64 else 1
            )
        elif num_queries <= 512:
            block_q = 1 if q_per_kv > 32 else max(1, min(2, num_queries))
            qk_m_warps = (block_q * q_per_kv + 15) // 16
            base_grid = num_kv_heads * cdiv(num_queries, block_q)
            splits = (
                _decode_num_splits(base_grid, max_splits=8) if kv_queries <= 64 else 1
            )
        else:
            block_q = max(1, min(8, 64 // q_per_kv))
            qk_m_warps = (block_q * q_per_kv + 15) // 16
            splits = 1
        threads = qk_m_warps * 32
        if threads > 1024:
            raise ValueError(f"q_per_kv={q_per_kv} requires threads={threads} > 1024")
        return SparseQSAAttentionConfigs(
            block_q=block_q,
            block_n=64,
            threads=threads,
            stages=1 if qk_m_warps > 8 else 2,
            num_splits=splits,
        )

    is_single_query_decode = (queries_per_req == 1) or (
        queries_per_req is None and num_queries <= 512
    )
    is_verify = (
        num_queries <= 512 and queries_per_req is not None and 2 <= queries_per_req <= 4
    )

    # Pure decode / MTP draft_decode (explicit queries_per_req == 1 at any batch
    # size, or implicit single-query decode with num_queries <= 512): adjacent
    # queries belong to unrelated requests (0% KV overlap), so block_q=1 avoids
    # union inflation and uses the parallel _map_slots_kernel.
    if is_single_query_decode:
        block_q = 1
        qk_m_warps = (q_per_kv + 15) // 16  # 1 for q_per_kv in (6, 8, 12)
        base_grid = kv_queries

        if fp8:
            if kv_queries <= 32:
                max_splits = 8 if base_grid <= 4 else 4
                splits = _decode_num_splits(base_grid, max_splits=max_splits)
                return SparseQSAAttentionConfigs(
                    block_q, 128, qk_m_warps * 256, 3, splits
                )
            if kv_queries <= 96:
                stages = 3 if kv_queries <= 64 else 2
                return SparseQSAAttentionConfigs(
                    block_q, 64, qk_m_warps * 128, stages, 1
                )
            if kv_queries <= 256:
                stages = 1 if kv_queries > 192 else 2
                return SparseQSAAttentionConfigs(
                    block_q, 64, qk_m_warps * 64, stages, 1
                )
            if kv_queries <= 512:
                return SparseQSAAttentionConfigs(block_q, 32, qk_m_warps * 32, 1, 1)
            return SparseQSAAttentionConfigs(block_q, 64, qk_m_warps * 128, 2, 1)

        # BF16 single-query decode.
        if kv_queries <= 32:
            max_splits = 4 if q_per_kv == 12 else 8
            splits = _decode_num_splits(base_grid, max_splits=max_splits)
            return SparseQSAAttentionConfigs(block_q, 64, qk_m_warps * 128, 3, splits)
        if kv_queries <= 64:
            return SparseQSAAttentionConfigs(block_q, 64, qk_m_warps * 64, 3, 1)
        if kv_queries <= 256:
            stages = 2 if kv_queries <= 128 else 1
            return SparseQSAAttentionConfigs(block_q, 32, qk_m_warps * 32, stages, 1)
        return SparseQSAAttentionConfigs(block_q, 32, qk_m_warps * 64, 2, 1)

    # Multi-query MTP TARGET_VERIFY / DRAFT_EXTEND (num_queries <= 512, qpr >= 2).
    if num_queries <= 512:
        if is_verify and not fp8 and kv_queries >= (512 if q_per_kv == 12 else 256):
            block_q = min(queries_per_req, num_queries)
            qk_m_warps = (block_q * q_per_kv + 15) // 16
            if q_per_kv == 12:
                return SparseQSAAttentionConfigs(block_q, 32, qk_m_warps * 32, 2, 1)
            pow2_m = (qk_m_warps & (qk_m_warps - 1)) == 0
            qk_n_warps = 4 if (kv_queries >= 512 and pow2_m) else (2 if pow2_m else 1)
            return SparseQSAAttentionConfigs(
                block_q, 64, qk_m_warps * 32 * qk_n_warps, 2, 1
            )

        if fp8:
            # Low concurrency (kv_queries <= 64): block_q=1 avoids union prepare
            # overhead and union mask inflation, beating block_q=2 end-to-end.
            if kv_queries <= 32:
                qk_m_warps = (q_per_kv + 15) // 16
                max_splits = 8 if kv_queries <= 4 else 4
                splits = _decode_num_splits(kv_queries, max_splits=max_splits)
                return SparseQSAAttentionConfigs(1, 128, qk_m_warps * 256, 3, splits)
            if kv_queries <= 64:
                qk_m_warps = (q_per_kv + 15) // 16
                return SparseQSAAttentionConfigs(1, 64, qk_m_warps * 128, 3, 1)

            block_q = min(2, num_queries)
            qk_m_warps = (block_q * q_per_kv + 15) // 16
            base_grid = num_kv_heads * cdiv(num_queries, block_q)

            if kv_queries <= 128:
                if q_per_kv in (6, 8) and 24 <= base_grid <= 32:
                    return SparseQSAAttentionConfigs(
                        block_q, 128, qk_m_warps * 128, 2, 2
                    )
                if q_per_kv == 12 and base_grid <= 32:
                    return SparseQSAAttentionConfigs(
                        block_q, 192, qk_m_warps * 128, 2, 1
                    )
                return SparseQSAAttentionConfigs(block_q, 128, qk_m_warps * 128, 2, 1)
            if kv_queries <= 256:
                threads = qk_m_warps * (64 if q_per_kv == 12 else 128)
                return SparseQSAAttentionConfigs(block_q, 64, threads, 2, 1)
            if kv_queries <= 384:
                return SparseQSAAttentionConfigs(block_q, 64, qk_m_warps * 128, 2, 1)
            if kv_queries <= 512:
                threads = qk_m_warps * (64 if q_per_kv == 12 else 128)
                return SparseQSAAttentionConfigs(block_q, 64, threads, 2, 1)
            if is_verify and q_per_kv in (6, 8):
                bq = min(queries_per_req, num_queries)
                mt = (bq * q_per_kv + 15) // 16
                return SparseQSAAttentionConfigs(bq, 64, mt * 32, 1, 1)
            threads = qk_m_warps * (128 if q_per_kv == 12 else 64)
            return SparseQSAAttentionConfigs(block_q, 128, threads, 2, 1)

        block_q = min(2, num_queries)
        qk_m_warps = (block_q * q_per_kv + 15) // 16
        base_grid = num_kv_heads * cdiv(num_queries, block_q)

        # BF16 low/medium-batch MTP verify.
        if kv_queries <= 32:
            max_splits = 4 if q_per_kv == 6 else 8
            splits = _decode_num_splits(base_grid, max_splits=max_splits)
            block_n = 64 if q_per_kv == 12 else 128
            return SparseQSAAttentionConfigs(
                block_q, block_n, qk_m_warps * 128, 2, splits
            )
        if kv_queries <= 128:
            if base_grid <= 24:
                if q_per_kv == 6:
                    return SparseQSAAttentionConfigs(
                        block_q, 64, qk_m_warps * 128, 2, 2
                    )
                return SparseQSAAttentionConfigs(block_q, 64, qk_m_warps * 64, 1, 4)
            if base_grid <= 32:
                return SparseQSAAttentionConfigs(block_q, 64, qk_m_warps * 64, 2, 2)
            if base_grid <= 52:
                return SparseQSAAttentionConfigs(block_q, 32, qk_m_warps * 64, 2, 2)
            return SparseQSAAttentionConfigs(block_q, 64, qk_m_warps * 64, 2, 1)
        return SparseQSAAttentionConfigs(block_q, 96, qk_m_warps * 64, 2, 1)

    # Prefill (num_queries > 512).
    if not fp8:
        return SparseQSAAttentionConfigs(64 // q_per_kv, 96, 256, 2, 1)

    if q_per_kv == 12:
        return SparseQSAAttentionConfigs(5, 192, 256, 2, 1)
    if q_per_kv == 8:
        if num_kv_heads >= 2:
            return SparseQSAAttentionConfigs(8, 192, 256, 2, 1)
        return SparseQSAAttentionConfigs(2, 32, 32, 1, 1)
    if num_queries >= 16384:
        return SparseQSAAttentionConfigs(5, 64, 64, 1, 1)
    return SparseQSAAttentionConfigs(2, 32, 32, 1, 1)
