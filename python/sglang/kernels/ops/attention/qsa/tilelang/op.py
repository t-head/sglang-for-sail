"""Top-level TileLang multi-query sparse QSA operator entry point (PPU1.5)."""

from __future__ import annotations

import torch

from sglang.kernels.ops.attention.qsa.tilelang.common import (
    MAX_Q_PER_KV,
    MAX_SLOTS,
    TileLangQSACompileError,
    _get_ppu_backend,
    cdiv,
    is_available,
)
from sglang.kernels.ops.attention.qsa.tilelang.heuristics import get_optimal_configs

# Per-(device_index, cuda_stream) growable split-K workspace cache.
# Counters is zero-initialized on allocation/growth and reset back to 0 by the
# last arriving split in _sparse_qsa_fwd, avoiding a per-step torch.zeros launch.
_SPLIT_WORKSPACES: dict[
    tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
] = {}


def clear_split_workspaces() -> None:
    """Release cached split-K workspaces (useful in tests)."""
    _SPLIT_WORKSPACES.clear()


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
    if num_splits not in (2, 4, 8, 16, 32):
        raise ValueError(
            f"num_splits must be one of 1, 2, 4, 8, 16, 32, got {num_splits}"
        )
    groups = cdiv(num_queries, block_q)
    rows = block_q * (num_q_heads // num_kv_heads)
    shape = (groups, num_kv_heads, num_splits, rows)
    return (
        torch.empty(shape, dtype=torch.float32, device=device),
        torch.empty(shape, dtype=torch.float32, device=device),
        torch.empty((*shape, head_dim), dtype=torch.float32, device=device),
        torch.zeros((groups, num_kv_heads), dtype=torch.int32, device=device),
    )


def _device_matches(buf_device: torch.device, target: torch.device) -> bool:
    if buf_device.type != target.type:
        return False
    if target.index is None or buf_device.index is None:
        return True
    return buf_device.index == target.index


class SplitWorkspace:
    """Caller-owned reusable split-K workspace that retains superseded buffers.

    Intended for CUDA-Graph owners (such as an attention backend) whose captured
    graphs share one serial replay timeline and must neither alias the global
    eager cache nor lose backing storage on resize or ``clear_split_workspaces()``.
    """

    def __init__(self, *, min_stat_elems: int = 4096, min_cnt_elems: int = 128) -> None:
        self._min_stat_elems = min_stat_elems
        self._min_cnt_elems = min_cnt_elems
        self._current: (
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None
        ) = None
        self._retained: list[
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ] = []

    def get(
        self,
        num_queries: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        block_q: int,
        num_splits: int,
        device: torch.device,
    ) -> tuple:
        if num_splits == 1:
            return None, None, None, None
        if num_splits not in (2, 4, 8, 16, 32):
            raise ValueError(
                f"num_splits must be one of 1, 2, 4, 8, 16, 32, got {num_splits}"
            )
        groups = cdiv(num_queries, block_q)
        rows = block_q * (num_q_heads // num_kv_heads)
        stat_shape = (groups, num_kv_heads, num_splits, rows)
        acc_shape = (*stat_shape, head_dim)
        cnt_shape = (groups, num_kv_heads)
        stat_elems = groups * num_kv_heads * num_splits * rows
        acc_elems = stat_elems * head_dim
        cnt_elems = groups * num_kv_heads

        cached = self._current
        fits = (
            cached is not None
            and _device_matches(cached[0].device, device)
            and cached[0].numel() >= stat_elems
            and cached[2].numel() >= acc_elems
            and cached[3].numel() >= cnt_elems
        )
        if not fits:
            if torch.cuda.is_current_stream_capturing():
                return split_buffers(
                    num_queries,
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    block_q,
                    num_splits,
                    device,
                )
            if cached is not None:
                # Retain previously allocated buffers so any graph captured
                # against them stays valid for the lifetime of this workspace.
                self._retained.append(cached)
            prev_stat = cached[0].numel() if cached is not None else 0
            prev_acc = cached[2].numel() if cached is not None else 0
            prev_cnt = cached[3].numel() if cached is not None else 0
            new_stat = max(stat_elems, self._min_stat_elems, prev_stat)
            new_acc = max(acc_elems, new_stat * head_dim, prev_acc)
            new_cnt = max(cnt_elems, self._min_cnt_elems, prev_cnt)
            cached = (
                torch.empty((new_stat,), dtype=torch.float32, device=device),
                torch.empty((new_stat,), dtype=torch.float32, device=device),
                torch.empty((new_acc,), dtype=torch.float32, device=device),
                torch.zeros((new_cnt,), dtype=torch.int32, device=device),
            )
            self._current = cached

        p_max, p_sum, p_acc, counters = cached
        return (
            p_max[:stat_elems].view(stat_shape),
            p_sum[:stat_elems].view(stat_shape),
            p_acc[:acc_elems].view(acc_shape),
            counters[:cnt_elems].view(cnt_shape),
        )


def get_split_workspace(
    num_queries: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    block_q: int,
    num_splits: int,
    device: torch.device,
) -> tuple:
    """Return reusable ``(PartialMax, PartialSum, PartialAcc, Counters)`` views.

    Avoids per-call allocations and the ``Counters`` zero-fill kernel because
    ``_sparse_qsa_fwd`` atomically resets ``Counters`` to 0 upon completion.
    CUDA-Graph safe: allocates graph-private buffers during stream capture so
    captured graphs never alias the mutable eager cache across resizes,
    ``clear_split_workspaces()``, or cross-stream replays.
    """
    if num_splits == 1:
        return None, None, None, None
    if num_splits not in (2, 4, 8, 16, 32):
        raise ValueError(
            f"num_splits must be one of 1, 2, 4, 8, 16, 32, got {num_splits}"
        )
    if torch.cuda.is_current_stream_capturing():
        return split_buffers(
            num_queries,
            num_q_heads,
            num_kv_heads,
            head_dim,
            block_q,
            num_splits,
            device,
        )
    groups = cdiv(num_queries, block_q)
    rows = block_q * (num_q_heads // num_kv_heads)
    stat_shape = (groups, num_kv_heads, num_splits, rows)
    acc_shape = (*stat_shape, head_dim)
    cnt_shape = (groups, num_kv_heads)
    stat_elems = groups * num_kv_heads * num_splits * rows
    acc_elems = stat_elems * head_dim
    cnt_elems = groups * num_kv_heads

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    stream_id = int(torch.cuda.current_stream(device).cuda_stream)
    key = (dev_idx, stream_id)
    cached = _SPLIT_WORKSPACES.get(key)
    fits = (
        cached is not None
        and cached[0].numel() >= stat_elems
        and cached[2].numel() >= acc_elems
        and cached[3].numel() >= cnt_elems
    )
    if not fits:
        new_stat = max(stat_elems, cached[0].numel() if cached is not None else 0)
        new_acc = max(acc_elems, cached[2].numel() if cached is not None else 0)
        new_cnt = max(cnt_elems, cached[3].numel() if cached is not None else 0)
        cached = (
            torch.empty((new_stat,), dtype=torch.float32, device=device),
            torch.empty((new_stat,), dtype=torch.float32, device=device),
            torch.empty((new_acc,), dtype=torch.float32, device=device),
            torch.zeros((new_cnt,), dtype=torch.int32, device=device),
        )
        _SPLIT_WORKSPACES[key] = cached

    p_max, p_sum, p_acc, counters = cached
    return (
        p_max[:stat_elems].view(stat_shape),
        p_sum[:stat_elems].view(stat_shape),
        p_acc[:acc_elems].view(acc_shape),
        counters[:cnt_elems].view(cnt_shape),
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


def _validate_sparse_qsa_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    topk_indices: torch.Tensor,
    token_to_batch_idx: torch.Tensor,
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    seq_lens: torch.Tensor | None = None,
) -> None:
    supported, reason = check_tilelang_qsa_support(q, k, v, check_backend=False)
    if not supported:
        raise ValueError(f"Unsupported TileLang QSA inputs: {reason}")
    if topk_indices.device != q.device:
        raise ValueError("requires topk_indices on the same device as Q")
    queries, topk = topk_indices.shape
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
    split_workspace: SplitWorkspace | None = None,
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

    from sglang.kernels.ops.attention.qsa.tilelang.attention_kernel import (
        sparse_qsa_attention,
    )
    from sglang.kernels.ops.attention.qsa.tilelang.prepare_indices import (
        prepare_indices,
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
        )

        num_slots, num_kv_heads, _ = k.shape
        batches = int(req_pool_indices.shape[0])
        kv_dtype = k.dtype
        inferred_qpr = _infer_queries_per_req(queries, batches, queries_per_req)

        configs = get_optimal_configs(
            num_q_heads,
            num_kv_heads,
            queries,
            kv_dtype,
            queries_per_req=inferred_qpr,
            head_dim=head_dim,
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
    except (AssertionError, ValueError, RuntimeError) as exc:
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
    workspace_fn = (
        split_workspace.get if split_workspace is not None else get_split_workspace
    )
    partials = workspace_fn(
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
        *partials,
        output,
    )
    return output
