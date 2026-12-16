"""Launch-config heuristics for PPU1.5 (ZW-M890P) TileLang QSA kernels."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from sglang.kernels.ops.attention.qsa.tilelang.common import cdiv


def get_prepare_configs(batches: int, block_q: int, num_queries: int) -> tuple[int, int]:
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


def _has_valid_pv_split(
    qk_m_warps: int, num_warps: int, head_dim: int, mma_n_pv: int
) -> bool:
    if num_warps == qk_m_warps:
        return head_dim % mma_n_pv == 0
    for n_pv in range(num_warps, 0, -1):
        if num_warps % n_pv != 0 or head_dim % n_pv != 0:
            continue
        m_pv = num_warps // n_pv
        if qk_m_warps % m_pv == 0 and (head_dim // n_pv) % mma_n_pv == 0:
            return True
    return False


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
    return cfg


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
                _decode_num_splits(base_grid, max_splits=8)
                if kv_queries <= 64
                else 1
            )
        elif num_queries <= 512:
            block_q = 1 if q_per_kv > 32 else max(1, min(2, num_queries))
            qk_m_warps = (block_q * q_per_kv + 15) // 16
            base_grid = num_kv_heads * cdiv(num_queries, block_q)
            splits = (
                _decode_num_splits(base_grid, max_splits=8)
                if kv_queries <= 64
                else 1
            )
        else:
            block_q = max(1, min(8, 64 // q_per_kv))
            qk_m_warps = (block_q * q_per_kv + 15) // 16
            splits = 1
        threads = qk_m_warps * 32
        if threads > 1024:
            raise ValueError(
                f"q_per_kv={q_per_kv} requires threads={threads} > 1024"
            )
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
        num_queries <= 512
        and queries_per_req is not None
        and 2 <= queries_per_req <= 4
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
                return SparseQSAAttentionConfigs(block_q, 64, qk_m_warps * 128, stages, 1)
            if kv_queries <= 256:
                stages = 1 if kv_queries > 192 else 2
                return SparseQSAAttentionConfigs(block_q, 64, qk_m_warps * 64, stages, 1)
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
                    return SparseQSAAttentionConfigs(block_q, 64, qk_m_warps * 128, 2, 2)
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
