"""SAIL QSA indexer with opt-in FP8 prefill scoring."""

import logging

from sglang.kernels.ops.attention.sail_qsa import (
    can_use_fp8_avg_mqa,
    qsa_fp8_avg_mqa_prefill,
)
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.environ import envs
from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer

logger = logging.getLogger(__name__)


class SailQSAIndexer(QSAIndexer):
    """Keep the shared top-k, block expansion, cache and decode paths."""

    def select_prefill_tokens(
        self,
        q,
        compressed_keys,
        row_starts,
        row_ends,
        query_positions,
        sequence_lengths_for_rows,
        max_row_keys=None,
        *,
        defer_expansion=False,
        relative_scorer=None,
    ):
        if (
            relative_scorer is None
            and envs.SGLANG_SAIL_QSA_INDEXER_FP8_AVG_LOGITS.get()
            and q.shape[0] > 0
            and compressed_keys.shape[0] > 0
            and (max_row_keys is None or max_row_keys > 0)
            and self.block_topk == 512
            and not is_batch_invariant_mode_enabled()
        ):
            if can_use_fp8_avg_mqa(q, compressed_keys):
                # With no host lengths the packed K size is a safe bound.
                # Budget for DeepGEMM's 1024-byte row stride. The shared top-k
                # reads only row_ends - row_starts scores, never the padding.
                capacity = (
                    compressed_keys.shape[0] if max_row_keys is None else max_row_keys
                )
                max_row_keys = (capacity + 255) // 256 * 256
                relative_scorer = qsa_fp8_avg_mqa_prefill
            else:
                logger.warning_once(
                    "SAIL FP8 AVG requires M890, BF16 H4 D64/128 inputs and "
                    "compressed-output DeepGEMM. Using the default QSA scorer."
                )
        return super().select_prefill_tokens(
            q,
            compressed_keys,
            row_starts,
            row_ends,
            query_positions,
            sequence_lengths_for_rows,
            max_row_keys,
            defer_expansion=defer_expansion,
            relative_scorer=relative_scorer,
        )
