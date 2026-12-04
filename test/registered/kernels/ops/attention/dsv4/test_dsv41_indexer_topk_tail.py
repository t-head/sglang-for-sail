"""Single-card correctness tests for the v4.1 indexer block selection (L20) and
the sparse consumer top-k (L24-36) after the bf16 / DeepSelect change.

L20 (:func:`amax_topk_blocks` + :func:`sort_candidate_blocks`): the presorted bf16
path (PPU DeepSelect wheel) must pick the same blocks as the fp32 V1 path and a
torch oracle (block maxima with the newest block forced +inf), return strictly
ascending ids with ``INT32_MAX`` past each row's count, keep every block when
``nblocks <= topk_blocks``, and stay exact on all ``-inf`` rows / 128K lengths.

L24-36 (:func:`topk_transform_bf16_small` / :func:`topk_transform_sparse`): the
page-transformed bf16 top-k over 16384-wide rows must select the same value
multiset as a torch oracle and the JIT kernel, page-map through ``page_size=8``,
handle short rows / duplicates / all ``-inf``, and replay under a CUDA graph.

The ACU-tuned kernels (zero-smem ``sort_blocks_presorted`` and the Pass-2
sink-bin removal) are validated only on the SAIL PPU (sm89): their sources are
gated by ``defined(SGL_DSV4_INDEXER_TOPK_TAIL_SAIL) && SGL_CUDA_ARCH >= 890``,
and the JIT injects that macro only when ``get_platform().is_sail``. NVIDIA
SM90/SM100 and every other target therefore keep the original counting sort and
sink-bin formulation unchanged. The contract tests below pin the macro gate,
the loader flag injection and the runtime dispatch.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import torch

import sglang
from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
    amax_topk_blocks,
    candidate_blocks_presorted,
)
from sglang.kernels.ops.attention.dsv4.candidate_table import sort_candidate_blocks
from sglang.kernels.ops.attention.dsv4.topk import (
    _jit_topk_bf16_small_module,
    topk_transform_bf16_small,
)
from sglang.test.ci.ci_register import register_cuda_ci, register_ppu_ci

# The isolation contract (non-SAIL dispatch assertions and the JIT comparisons)
# must run on NVIDIA too, so register the H100 and B200 kernel-unit suites
# alongside the PPU suite.
register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")
register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="4-gpu-b200")
register_ppu_ci(est_time=60, suite="extra-test-1-gpu-ppu")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="device kernels need a GPU/PPU"
)

INT32_MAX = 2**31 - 1
BLOCK = 8
TOP_K_BLOCKS = 2048
K = 512


def _block_max_with_newest_inf(
    logits: torch.Tensor, lens: torch.Tensor
) -> torch.Tensor:
    """Per-row block maxima over the first ``lens`` columns, newest block +inf,
    -inf past the row's block count. ``[rows, ceil(width/8)]`` float32."""
    rows, width = logits.shape
    nb = (lens + BLOCK - 1) // BLOCK
    ncols = (width + BLOCK - 1) // BLOCK
    out = torch.full((rows, ncols), float("-inf"), device=logits.device)
    for r in range(rows):
        L = int(lens[r])
        n = int(nb[r])
        if n:
            row = logits[r, :L].float()
            pad = (-L) % BLOCK
            if pad:
                row = torch.cat(
                    [row, torch.full((pad,), float("-inf"), device=logits.device)]
                )
            out[r, :n] = row.view(n, BLOCK).amax(-1)
            out[r, n - 1] = float("inf")
    return out


def _values_at(scores: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    # the fp32 fallback pads with -1, the presorted wheel path with INT32_MAX
    valid = ids[(ids >= 0) & (ids != INT32_MAX)]
    return scores[valid.long()].float()


def _multiset_eq(a: torch.Tensor, b: torch.Tensor) -> bool:
    a = a.float().sort().values
    b = b.float().sort().values
    return a.numel() == b.numel() and (
        a.numel() == 0 or torch.allclose(a, b, equal_nan=True)
    )


def _nonidentity_pages(rows: int, num_pages: int, page_size: int) -> torch.Tensor:
    """Distinct physical pages per row, so a fused kernel that returns logical
    positions instead of physical slots cannot pass the checks below."""
    step = torch.arange(num_pages, dtype=torch.int32, device="cuda") * 3
    offsets = (torch.arange(rows, dtype=torch.int32, device="cuda") * 2 + 1)[:, None]
    return step[None, :] + offsets


def _page_slots(page_row: torch.Tensor, page_size: int) -> torch.Tensor:
    """``[width]`` physical slot of every logical position of one row."""
    offsets = torch.arange(page_size, dtype=torch.int64, device=page_row.device)
    return (page_row.to(torch.int64)[:, None] * page_size + offsets).reshape(-1)


def _slots_to_positions(
    slots: torch.Tensor, page_row: torch.Tensor, page_size: int
) -> torch.Tensor:
    """Invert the page mapping: physical slots -> logical positions."""
    page_slots = _page_slots(page_row, page_size)
    order = torch.argsort(page_slots)
    sorted_slots = page_slots[order]
    picked = order[torch.searchsorted(sorted_slots, slots.to(torch.int64))]
    assert torch.equal(page_slots[picked], slots.to(torch.int64)), "unknown slot"
    return picked


def _normalize_presorted(
    blocks: torch.Tensor, seq_lens: torch.Tensor, topk_blocks: int
) -> torch.Tensor:
    """Turn the fp32 fallback ids (any order, ``-1`` padded) into the
    DeepSelect presorted contract: ascending ids, ``INT32_MAX`` past the row's
    count, so the presorted mapper can be exercised without the wheel."""
    nblocks = (seq_lens + BLOCK - 1) // BLOCK
    out = torch.full_like(blocks, INT32_MAX)
    for r in range(blocks.shape[0]):
        ids = blocks[r][blocks[r] >= 0].sort().values
        count = min(topk_blocks, int(nblocks[r]))
        out[r, :count] = ids[:count]
    return out


class TestBlockSelection:
    def _check_row_set(self, logits, lens, blocks, topk_blocks):
        rows = logits.shape[0]
        bm = _block_max_with_newest_inf(logits, lens)
        nb = (lens + BLOCK - 1) // BLOCK
        for r in range(rows):
            count = min(topk_blocks, int(nb[r]))
            got = _values_at(bm[r], blocks[r])
            exp = torch.topk(bm[r], count).values if count else bm.new_empty(0)
            assert _multiset_eq(got, exp), (r, got.tolist()[:8], exp.tolist()[:8])
            # newest block always present when the row has any block
            if nb[r] > 0:
                assert int(nb[r]) - 1 in blocks[r].tolist(), (r, "newest missing")

    def test_presorted_matches_fp32_and_oracle(self):
        torch.manual_seed(0)
        cases = [
            ("normal", 16, 4096, [4096] * 16),
            ("short_nblocks_lt_topk", 8, 4096, [8, 64, 512, 1024, 2048, 3000, 4096, 7]),
            ("128k_varlen", 6, 131072, [1, 4096, 16384, 65536, 131072, 100000]),
        ]
        for label, rows, width, lens in cases:
            logits = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
            seq = torch.tensor(lens, dtype=torch.int32, device="cuda")
            nblocks = (seq + BLOCK - 1) // BLOCK
            presorted = candidate_blocks_presorted(logits)
            new = amax_topk_blocks(
                logits, seq, nblocks, TOP_K_BLOCKS, presorted=presorted
            )
            old = amax_topk_blocks(logits, seq, nblocks, TOP_K_BLOCKS, presorted=False)
            # structure of the presorted output
            if presorted:
                for r in range(rows):
                    valid = new[r][new[r] != INT32_MAX]
                    assert (valid[1:] > valid[:-1]).all(), (label, r, "not ascending")
                    n = min(TOP_K_BLOCKS, int(nblocks[r]))
                    assert int((new[r] != INT32_MAX).sum()) == n, (label, r)
            self._check_row_set(logits, seq, new, TOP_K_BLOCKS)
            self._check_row_set(logits, seq, old, TOP_K_BLOCKS)

    def test_all_neg_inf_newest_kept(self):
        rows, width = 6, 4096
        logits = torch.full(
            (rows, width), float("-inf"), device="cuda", dtype=torch.bfloat16
        )
        seq = torch.full((rows,), width, dtype=torch.int32, device="cuda")
        nblocks = (seq + BLOCK - 1) // BLOCK
        presorted = candidate_blocks_presorted(logits)
        blocks = amax_topk_blocks(
            logits, seq, nblocks, TOP_K_BLOCKS, presorted=presorted
        )
        for r in range(rows):
            assert (width // BLOCK) - 1 in blocks[r].tolist()
        self._check_row_set(logits, seq, blocks, TOP_K_BLOCKS)

    def test_sort_presorted_equals_full_sort(self):
        torch.manual_seed(1)
        rows, width, topk = 8, 131072, TOP_K_BLOCKS
        logits = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
        seq = torch.tensor(
            [1, 4096, 16384, 65536, 131072, 100000, 50000, 9],
            dtype=torch.int32,
            device="cuda",
        )
        nblocks = (seq + BLOCK - 1) // BLOCK
        presorted = candidate_blocks_presorted(logits)
        # page_size 8 keeps page_bits 0; 128 exercises the production shift/mask
        # mapping of the sparse DeepGEMM index pool.
        for page_size in (8, 128):
            with self.subTest(page_size=page_size):
                pages = torch.randint(
                    0,
                    1 << 18,
                    (rows, 2 * 1024 * 1024 // page_size),
                    dtype=torch.int32,
                    device="cuda",
                )
                pre = amax_topk_blocks(logits, seq, nblocks, topk, presorted=presorted)
                if not presorted:
                    # Without the wheel the ids are unordered and -1 padded; give
                    # the presorted mapper the contract it reads.
                    pre = _normalize_presorted(pre, seq, topk)
                full = pre.clone()
                # pre_sorted path vs the general counting sort on the same block ids
                pages_pre = torch.empty_like(pre)
                pages_full = torch.empty_like(full)
                sort_candidate_blocks(
                    pre, seq, pages, page_size, out_pages=pages_pre, pre_sorted=True
                )
                sort_candidate_blocks(
                    full, seq, pages, page_size, out_pages=pages_full, pre_sorted=False
                )
                torch.testing.assert_close(pre, full)
                torch.testing.assert_close(pages_pre, pages_full)


def _consumer_oracle(scores, valid_lens, page_table, page_size, k):
    rows = scores.shape[0]
    out = []
    for r in range(rows):
        L = int(valid_lens[r])
        n = min(k, L)
        if n == 0:
            out.append(torch.empty(0, device=scores.device))
            continue
        pos = torch.topk(scores[r, :L].float(), n).indices.long()
        out.append(scores[r, pos].float())
    return out


class TestSparseConsumer:
    def test_page_transform_matches_oracle(self):
        torch.manual_seed(2)
        for rows in (32, 64, 128, 256, 512, 1024):
            width, page_size = 16384, 8
            scores = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
            valid = torch.full((rows,), width, dtype=torch.int32, device="cuda")
            pages = _nonidentity_pages(rows, width // page_size, page_size)
            out = torch.full((rows, K), -1, dtype=torch.int32, device="cuda")
            topk_transform_bf16_small(scores, valid, pages, out, page_size)
            for r in range(rows):
                slots = out[r][out[r] >= 0].long()
                assert slots.numel() == K
                # the kernel returns physical slots: invert the page table back
                pos = _slots_to_positions(slots, pages[r], page_size)
                assert _multiset_eq(
                    scores[r, pos],
                    _consumer_oracle(
                        scores[r : r + 1],
                        valid[r : r + 1],
                        pages[r : r + 1],
                        page_size,
                        K,
                    )[0],
                )

    def test_short_duplicates_and_neg_inf(self):
        rows, width, page_size = 16, 16384, 8
        scores = torch.randint(0, 3, (rows, width), device="cuda").to(torch.bfloat16)
        scores[0].fill_(float("-inf"))
        valid = torch.tensor(
            [1, 7, 8, 511, 512, 513, 4096, 16384] * 2, dtype=torch.int32, device="cuda"
        )
        pages = _nonidentity_pages(rows, width // page_size, page_size)
        out = torch.full((rows, K), -1, dtype=torch.int32, device="cuda")
        topk_transform_bf16_small(scores, valid, pages, out, page_size)
        for r in range(rows):
            n = min(K, int(valid[r]))
            slots = out[r][out[r] >= 0].long()
            assert slots.numel() == n, (r, slots.numel(), n)
            pos = _slots_to_positions(slots, pages[r], page_size)
            assert (pos < int(valid[r])).all()
            assert _multiset_eq(
                scores[r, pos],
                _consumer_oracle(
                    scores[r : r + 1], valid[r : r + 1], pages[r : r + 1], page_size, K
                )[0],
            )

    def test_jit_kernel_matches_oracle(self):
        # The (Pass-2 fixed) JIT fallback must remain exact vs the oracle.
        torch.manual_seed(3)
        rows, width, page_size = 64, 16384, 8
        scores = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
        valid = torch.tensor(
            [1, 512, 4096, 16384] * (rows // 4), dtype=torch.int32, device="cuda"
        )
        pages = _nonidentity_pages(rows, width // page_size, page_size)
        out = torch.full((rows, K), -1, dtype=torch.int32, device="cuda")
        _jit_topk_bf16_small_module().topk_transform(
            scores, valid, pages, out, page_size
        )
        for r in range(rows):
            slots = out[r][out[r] >= 0].long()
            pos = _slots_to_positions(slots, pages[r], page_size)
            assert _multiset_eq(
                scores[r, pos],
                _consumer_oracle(
                    scores[r : r + 1], valid[r : r + 1], pages[r : r + 1], page_size, K
                )[0],
            )

    def test_cuda_graph_replay(self):
        rows, width, page_size = 64, 16384, 8
        valid = torch.full((rows,), width, dtype=torch.int32, device="cuda")
        pages = _nonidentity_pages(rows, width // page_size, page_size)
        scores = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
        out = torch.full((rows, K), -1, dtype=torch.int32, device="cuda")
        for _ in range(3):
            topk_transform_bf16_small(scores, valid, pages, out, page_size)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            topk_transform_bf16_small(scores, valid, pages, out, page_size)
        replay = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
        scores.copy_(replay)
        graph.replay()
        torch.cuda.synchronize()
        for r in range(rows):
            slots = out[r][out[r] >= 0].long()
            pos = _slots_to_positions(slots, pages[r], page_size)
            exp = _consumer_oracle(
                replay[r : r + 1], valid[r : r + 1], pages[r : r + 1], page_size, K
            )[0]
            assert _multiset_eq(replay[r, pos], exp)


CSRC = Path(sglang.__file__).parent / "kernels/jit/csrc/deepseek_v4"
OPS = Path(sglang.__file__).parent / "kernels/ops/attention"


def test_sail_sm89_macro_gate_contract():
    """The ACU-tuned kernels compile only for SAIL PPU (sm89).

    Pins all three layers: the C++ double gate (SAIL flag && arch), the JIT
    loader injecting the SAIL flag only under ``get_platform().is_sail``, and
    the original formulations surviving in the ``#else`` branches.
    """
    candidate = (CSRC / "candidate_block_table.cuh").read_text()
    topk = (CSRC / "topk_bf16_small.cuh").read_text()
    candidate_py = (OPS / "dsv4/candidate_table.py").read_text()
    topk_py = (OPS / "dsv4/topk.py").read_text()
    blocks_py = (OPS / "dsv4/candidate_blocks.py").read_text()

    gate = "defined(SGL_DSV4_INDEXER_TOPK_TAIL_SAIL) && SGL_CUDA_ARCH >= 890"
    assert gate in candidate and gate in topk
    assert re.search(
        r"#ifdef SGL_DSV4_INDEXER_SAIL_FAST_PATH\s*\n"
        r"template <bool kUsePDL>\s*\n"
        r"__global__\s+__launch_bounds__\(256, 8\) void sort_blocks_presorted",
        candidate,
    ), "sort_blocks_presorted must sit inside the SAIL sm89 gate"
    # The presorted ids are only ever mapped by sort_blocks_presorted: the host
    # dispatch returns before the counting sort, so the kernel has no presorted
    # branch or parameter field left.
    assert "if (pre_sorted)" in candidate, "host dispatch must route presorted ids"
    assert "params.pre_sorted" not in candidate, (
        "the unreachable in-kernel presorted branch must be gone"
    )
    assert "uint32_t pre_sorted;" not in candidate, (
        "CandidateBlockTableParams must not carry a dead pre_sorted field"
    )
    if_guard = topk.index("#ifdef SGL_DSV4_INDEXER_SAIL_FAST_PATH")
    sink_bin = topk.index("kSinkBinX2")
    assert if_guard < sink_bin and "#else" in topk[if_guard:sink_bin], (
        "Pass-2 must keep the original sink-bin branch outside SAIL"
    )

    for source in (candidate_py, topk_py):
        assert "if get_platform().is_sail else []" in source
        assert "-DSGL_DSV4_INDEXER_TOPK_TAIL_SAIL" in source
    for source in (blocks_py, topk_py):
        assert "get_platform().is_sail" in source
        assert "get_device_sm() >= 89" in source, (
            "the wheel backend must require SM89+, as its support hook does"
        )
    # The sparse consumer needs the separate fused page-transform export, not
    # only the general wheel top-k.
    assert "deep_select._wheel_page_transform_available()" in topk_py
    assert "deep_select._wheel_available()" in blocks_py


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="device kernels need a GPU/PPU"
)
def test_sail_platform_gate_and_dispatch():
    """Only the SAIL PPU requests the presorted/wheel path. On every other
    platform (NVIDIA SM90/SM100 included) both backends report False, so the
    original kernels run even if a wheel happens to be present."""
    from sglang.kernels.ops.attention import deep_select
    from sglang.kernels.ops.attention.dsv4.topk import _bf16_sparse_page_topk_backend
    from sglang.srt.runtime_context import get_platform

    logits = torch.randn(8, 4096, device="cuda", dtype=torch.bfloat16)
    if not get_platform().is_sail:
        assert candidate_blocks_presorted(logits) is False
        assert _bf16_sparse_page_topk_backend() is False
        return
    if torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("the SAIL optimization targets sm89+")
    if not deep_select._wheel_available():
        pytest.skip("DeepSelect wheel unavailable; the presorted path is off")
    assert candidate_blocks_presorted(logits) is True
    assert candidate_blocks_presorted(logits.float()) is False
    # The sparse consumer additionally needs the fused page-transform export; a
    # wheel that only ships topk keeps it on the JIT kernel.
    assert (
        _bf16_sparse_page_topk_backend()
        is deep_select._wheel_page_transform_available()
    )


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
