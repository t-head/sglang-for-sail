"""Contract tests for the MQA-logits chunk decision shared by the DSA and DSV4
indexers.

On ROCm the `[num_q x num_k]` fp32 logits tensor goes to aiter's
`fp8_mqa_logits`, which only compiles below 2 GiB, so the budget that decides
chunking is a correctness bound there and not only an out-of-memory guard.

`Indexer` decides that with a budget; `IndexerKPool` splits the query rows
around its aiter call. Both are stubbed down to CPU-sized inputs.
"""

import sys
import types
from unittest import mock

import pytest

torch = pytest.importorskip("torch")

from sglang.srt.layers.attention.dsa import dsa_indexer_kpool  # noqa: E402
from sglang.srt.layers.attention.mqa_logits_utils import (  # noqa: E402
    MQA_LOGITS_BF16_BYTES_PER_ELEM,
    MQA_LOGITS_BYTES_PER_ELEM,
    MQA_LOGITS_MAX_BYTES_ROCM,
    MQA_LOGITS_SCRATCH_MAX_BYTES,
    mqa_logits_aligned_rows_per_chunk,
    mqa_logits_alloc_bytes,
    mqa_logits_row_bytes,
    mqa_logits_scratch_pool_ctx,
    mqa_logits_should_chunk,
    reset_mqa_logits_scratch_pools,
)
from sglang.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

CEILING = MQA_LOGITS_MAX_BYTES_ROCM
# More than any single logits tensor here needs, so it never decides a case.
HUGE_MEM_BUDGET = 64 * 2**30


def _decide(num_q, num_k, mem_budget=HUGE_MEM_BUDGET, is_hip=True):
    return mqa_logits_should_chunk(
        num_rows=num_q,
        num_cols=num_k,
        get_budget_bytes=lambda: mem_budget,
        rocm=is_hip,
    )


def test_the_ceiling_is_the_largest_logits_aiter_still_takes():
    # 16384 x 32768 x 4 bytes is exactly 2 GiB, and aiter compares `bytes <
    # 2 GiB`, so that shape has to chunk and one KV token less must not.
    assert _decide(16_384, 32_768) == (True, CEILING)
    assert _decide(16_384, 32_767) == (False, CEILING)


def test_a_smaller_memory_budget_still_wins():
    one_gib = 2**30
    assert _decide(16_384, 32_767, mem_budget=one_gib) == (True, one_gib)


def test_off_rocm_the_budget_is_untouched():
    # Elsewhere the logits go to DeepGEMM, which has no such limit.
    assert _decide(16_384, 32_768, is_hip=False) == (False, HUGE_MEM_BUDGET)


def _kpool_mqa_logits(num_q, num_k, cap_bytes):
    """Run `IndexerKPool._fp8_mqa_logits` over a stub that returns each row's
    index plus its `starts`, so a misordered reassembly or an unsliced per-row
    argument shows up in the logits."""
    rows_per_call = []

    def _kernel(q_fp8, k_fp8, k_scale, weights, starts, ends, *, clean_logits):
        rows = q_fp8.shape[0]
        assert weights.shape[0] == rows
        assert starts.shape[0] == rows
        assert ends.shape[0] == rows
        rows_per_call.append(rows)
        row_value = q_fp8[:, 0, 0] + starts
        return row_value.unsqueeze(1).expand(-1, k_fp8.shape[0]).contiguous()

    aiter_kernel_module = types.ModuleType("aiter.ops.triton.fp8_mqa_logits")
    aiter_kernel_module.fp8_mqa_logits = _kernel
    stub_modules = {
        name: types.ModuleType(name)
        for name in ("aiter", "aiter.ops", "aiter.ops.triton")
    }
    stub_modules["aiter.ops.triton.fp8_mqa_logits"] = aiter_kernel_module

    q_fp8 = torch.arange(num_q, dtype=torch.float32).view(num_q, 1, 1).expand(-1, 4, 8)
    k_fp8 = torch.zeros(num_k, 8, dtype=torch.float32)
    with (
        mock.patch.dict(sys.modules, stub_modules),
        mock.patch.object(dsa_indexer_kpool, "is_hip", lambda: True),
        mock.patch.object(dsa_indexer_kpool, "MQA_LOGITS_MAX_BYTES_ROCM", cap_bytes),
    ):
        logits = dsa_indexer_kpool.IndexerKPool._fp8_mqa_logits(
            q_fp8,
            k_fp8,
            torch.ones(num_k),
            torch.ones(num_q, 4),
            torch.arange(num_q, dtype=torch.float32) * 10,
            torch.full((num_q,), num_k, dtype=torch.int32),
            clean_logits=True,
        )
    return logits, rows_per_call


def test_kpool_splits_the_query_rows_to_stay_under_the_aiter_cap():
    """Above 2 GiB of logits the aiter kernel abort()s the process instead of
    raising, so the k-pool wrapper must never hand it a larger tensor. aiter
    pads each row to 256 columns, so the cap counts padded rows."""
    num_q, num_k = 8, 4
    row_bytes = mqa_logits_row_bytes(num_k)
    logits, rows_per_call = _kpool_mqa_logits(num_q, num_k, 3 * row_bytes + 1)

    assert rows_per_call == [3, 3, 2]
    rows = torch.arange(num_q, dtype=torch.float32)
    assert torch.equal(logits, (rows + rows * 10).unsqueeze(1).expand(-1, num_k))


def test_aligned_chunk_sizing_fits_within_budget_for_fp32_and_bf16():
    budget = MQA_LOGITS_SCRATCH_MAX_BYTES
    for num_cols in (32_768, 524_288, 983_040, 1_048_576):
        for elem_bytes in (MQA_LOGITS_BYTES_PER_ELEM, MQA_LOGITS_BF16_BYTES_PER_ELEM):
            rows = mqa_logits_aligned_rows_per_chunk(
                num_rows=4096,
                num_cols=num_cols,
                budget_bytes=budget,
                elem_bytes=elem_bytes,
            )
            assert rows >= 1
            assert (
                mqa_logits_alloc_bytes(
                    num_rows=rows, num_cols=num_cols, elem_bytes=elem_bytes
                )
                <= budget
            )
            # Tail chunks smaller than max_rows also stay strictly inside budget.
            tail = max(1, rows - 3)
            assert (
                mqa_logits_alloc_bytes(
                    num_rows=tail, num_cols=num_cols, elem_bytes=elem_bytes
                )
                <= budget
            )
    # BF16 halves per-row bytes, so it fits more rows and fewer chunks at 1M context.
    rows_fp32 = mqa_logits_aligned_rows_per_chunk(
        num_rows=8192,
        num_cols=1_048_576,
        budget_bytes=budget,
        elem_bytes=MQA_LOGITS_BYTES_PER_ELEM,
    )
    rows_bf16 = mqa_logits_aligned_rows_per_chunk(
        num_rows=8192,
        num_cols=1_048_576,
        budget_bytes=budget,
        elem_bytes=MQA_LOGITS_BF16_BYTES_PER_ELEM,
    )
    assert rows_bf16 > rows_fp32
    # Balanced chunking eliminates tiny tail waves (8192 / 5 -> 1640, last chunk 1632).
    rows_dep8_512k = mqa_logits_aligned_rows_per_chunk(
        num_rows=8192,
        num_cols=524_288,
        budget_bytes=budget,
        elem_bytes=MQA_LOGITS_BYTES_PER_ELEM,
    )
    assert 8192 % rows_dep8_512k >= rows_dep8_512k - 64


def test_scratch_pool_ctx_reuses_pool_and_respects_cap_and_capture():
    reset_mqa_logits_scratch_pools()
    created_pools = []
    used_pools = []

    class _FakePool:
        def __init__(self):
            created_pools.append(self)

    class _UsePool:
        def __init__(self, pool):
            self.pool = pool

        def __enter__(self):
            used_pools.append(self.pool)
            return self.pool

        def __exit__(self, *exc):
            return False

    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=False
        ),
        mock.patch.object(torch.cuda, "MemPool", _FakePool, create=True),
        mock.patch.object(torch.cuda, "use_mem_pool", _UsePool, create=True),
        mock.patch.object(torch, "empty", return_value=torch.empty(0)),
    ):
        cap = 512 * (1 << 20)
        # Below min_bytes before creation: stays on default allocator.
        with mqa_logits_scratch_pool_ctx(0, alloc_bytes=1 << 20, cap_bytes=cap):
            pass
        assert len(created_pools) == 0

        # First large call creates and pre-warms one pool; second reuses it.
        with mqa_logits_scratch_pool_ctx(0, alloc_bytes=300 * (1 << 20), cap_bytes=cap):
            pass
        with mqa_logits_scratch_pool_ctx(0, alloc_bytes=128 * (1 << 20), cap_bytes=cap):
            pass
        assert len(created_pools) == 1
        # 1 pre-warm + 2 live uses = 3 enters on the same pool.
        assert len(used_pools) == 3
        assert all(p is created_pools[0] for p in used_pools)

        # Exceeding cap falls back to default allocator without growing pool.
        with mqa_logits_scratch_pool_ctx(0, alloc_bytes=cap + 1, cap_bytes=cap):
            pass
        assert len(used_pools) == 3

        # Capture mode bypasses the scratch pool.
        with mqa_logits_scratch_pool_ctx(
            0, alloc_bytes=300 * (1 << 20), cap_bytes=cap, is_capture_mode=True
        ):
            pass
        assert len(used_pools) == 3

        with mock.patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=True
        ):
            with mqa_logits_scratch_pool_ctx(
                0, alloc_bytes=300 * (1 << 20), cap_bytes=cap
            ):
                pass
        assert len(used_pools) == 3
    reset_mqa_logits_scratch_pools()


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
