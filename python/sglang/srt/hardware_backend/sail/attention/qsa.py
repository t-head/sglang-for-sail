"""SAIL FA3 sparse attention using one physical token-slot list per query."""

import importlib
import inspect
import logging
from functools import lru_cache

import torch

from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.layers.attention.qsa.sparse_attn import (
    qwen_sparse_fa3_page_table_triton,
)

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _resolve_fa3_qsa():
    # Only try the alternate import if the first import fails. Both wrappers
    # register the same custom ops, even when the installed build lacks QSA.
    for name in ("flash_attn_interface", "hopper.flash_attn_interface"):
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue
        fn = getattr(module, "flash_attn_with_kvcache", None)
        try:
            if "qsa_allow_aiu" not in inspect.signature(fn).parameters:
                break
            # A newer Python wrapper can be installed over an older extension.
            schemas = torch.ops.flash_attn_3.fwd._schemas
        except (AttributeError, RuntimeError, TypeError, ValueError):
            break
        if any("qsa_allow_aiu" in str(schema) for schema in schemas.values()):
            return fn
        break
    logger.warning_once("SAIL FA3 lacks the QSA interface. Using the QSA fallback.")
    return None


class SailFA3QSA:
    def __init__(self):
        self._fa3 = _resolve_fa3_qsa()

    def __call__(
        self,
        q,
        k,
        v,
        scaling,
        metadata,
        topk_indices,
        *,
        prefill=False,
    ):
        if self._fa3 is None:
            return None
        rows, heads, dim = q.shape
        if (
            dim != 256
            or q.dtype not in (torch.bfloat16, torch.float16)
            or k.dtype != q.dtype
            or v.dtype != q.dtype
            or k.ndim != 3
            or k.shape != v.shape
            or k.shape[-1] != dim
            or k.shape[1] == 0
            or heads % k.shape[1]
            or not 1 <= heads // k.shape[1] <= 32
            or k.stride(-1) != 1
            or v.stride(-1) != 1
        ):
            logger.warning_once(
                "SAIL FA3 QSA requires matching BF16/FP16 Q/K/V, D256 and "
                "1-32 query heads per KV head. Using the QSA fallback."
            )
            return None
        if rows == 0 or topk_indices.shape[1] == 0:
            return q.new_zeros((rows, heads * dim))

        # FA3 masks columns by length. A -1 inside that bound can still
        # contribute to softmax. Compact the causal selections and represent
        # each query as a separate one-token sequence, including in prefill.
        row_ids = metadata.token_to_batch_idx.long()
        if metadata.is_cuda_graph:
            # The captured slot table is a placeholder. Replay updates request
            # IDs and the request pool in place.
            table = metadata.req_to_token
            requests = metadata.row_req_pool_indices
            cu_seqlens_q = metadata.fa2_cu_seqlens_q
            if table is None or requests is None or cu_seqlens_q is None:
                raise RuntimeError("QSA CUDA graph FA3 metadata is incomplete")
            requests = requests.index_select(0, row_ids)
        else:
            table = metadata.token_slot_table
            requests = row_ids
            cu_seqlens_q = torch.arange(rows + 1, dtype=torch.int32, device=q.device)
        slots = torch.empty_like(topk_indices, dtype=torch.int32)
        counts = torch.empty(rows, dtype=torch.int32, device=q.device)
        qwen_sparse_fa3_page_table_triton(
            req_to_token=table,
            req_indices=requests,
            indices=topk_indices,
            seq_lens=metadata.sequence_lengths.index_select(0, row_ids),
            page_table=slots,
            cache_seqlens=counts,
        )
        try:
            out = self._fa3(
                q=q.contiguous(),
                k_cache=k.unsqueeze(1),
                v_cache=v.unsqueeze(1),
                cache_seqlens=counts,
                page_table=slots.unsqueeze(1),
                cu_seqlens_q=cu_seqlens_q,
                max_seqlen_q=1,
                softmax_scale=scaling,
                causal=True,
                num_splits=1 if is_batch_invariant_mode_enabled() else 0,
                pack_gqa=True,
                # Top-k does not guarantee contiguous runs of 16 tokens.
                qsa_allow_aiu=False,
            )
        except RuntimeError as exc:
            # The schema can include the argument even in a build without QSA.
            if "QSA is not compiled in" not in str(exc):
                raise
            self._fa3 = None
            logger.warning_once(
                "SAIL FA3 was built without QSA. Using the QSA fallback."
            )
            return None
        if prefill:
            logger.info_once("QSA prefill runs on SAIL FA3")
        else:
            logger.info_once("QSA paged attention runs on SAIL FA3")
        return out.reshape(rows, -1)
