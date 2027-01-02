"""PPU kernel and v41_indexer integration tests for fused BF16 candidate-block top-k."""

from __future__ import annotations

import sys
import unittest

from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=35, suite="extra-test-1-gpu-ppu")


def _assert_topk_values_match(
    scores,
    seq_lens,
    ref_idx,
    got_idx,
    offsets=None,
    msg: str = "",
) -> None:
    """Compare unordered top-k index sets by their multiset of selected BF16 scores."""
    import torch

    bs, k = got_idx.shape
    assert ref_idx.shape == (bs, k), (ref_idx.shape, got_idx.shape)
    for b in range(bs):
        bias = int(offsets[b].item()) if offsets is not None else 0
        slen = min(max(int(seq_lens[b].item()), 0), scores.shape[1])
        r_row = ref_idx[b]
        g_row = got_idx[b]
        r_valid = r_row[r_row >= 0] - bias
        g_valid = g_row[g_row >= 0] - bias
        assert int(r_valid.numel()) == int(g_valid.numel()), (
            f"row {b} valid count mismatch ({msg}): ref={r_valid.numel()} got={g_valid.numel()}"
        )
        if g_valid.numel() == 0:
            continue
        assert int(g_valid.min().item()) >= 0 and int(g_valid.max().item()) < slen, (
            f"row {b} out-of-range index ({msg}): min={g_valid.min()} max={g_valid.max()} slen={slen}"
        )
        assert int(torch.unique(g_valid).numel()) == int(g_valid.numel()), (
            f"row {b} duplicate indices ({msg})"
        )
        r_vals = scores[b, r_valid.long()].float().sort().values
        g_vals = scores[b, g_valid.long()].float().sort().values
        assert torch.equal(r_vals, g_vals), (
            f"row {b} selected value multiset mismatch ({msg}): "
            f"max_diff={(r_vals - g_vals).abs().max().item()}"
        )


def run_memcheck_kernel_branches(device_str: str = "cuda:0") -> None:
    """Exercise every control-flow branch of topk_bf16_candidate_blocks_kernel."""
    import torch

    from sglang.kernels.ops.attention.dsv4.candidate_blocks import topk_among_blocks
    from sglang.kernels.ops.attention.dsv4.topk import topk_transform_bf16_candidates

    device = torch.device(device_str)
    torch.cuda.set_device(device)
    torch.manual_seed(20261220)

    # 1. Empty candidate blocks & empty width (L == 0 exemption)
    empty_scores = torch.empty((4, 0), dtype=torch.bfloat16, device=device)
    zero_lens = torch.zeros(4, dtype=torch.int32, device=device)
    empty_blocks = torch.empty((4, 0), dtype=torch.int32, device=device)
    out_zero = torch.zeros((4, 16), dtype=torch.int32, device=device)
    topk_transform_bf16_candidates(
        empty_scores, zero_lens, empty_blocks, out_indices=out_zero, drop_neg_inf=True
    )
    assert (out_zero == -1).all()

    scores = torch.randn((4, 64), dtype=torch.bfloat16, device=device)
    seq_lens = torch.tensor([0, -5, 32, 0], dtype=torch.int32, device=device)
    offsets = torch.tensor([10, 20, 30, 40], dtype=torch.int32, device=device)
    out = torch.zeros((4, 16), dtype=torch.int32, device=device)
    topk_transform_bf16_candidates(
        scores,
        seq_lens,
        empty_blocks,
        out_offsets=offsets,
        out_indices=out,
        drop_neg_inf=True,
    )
    assert (out == -1).all()

    # 2. All-invalid / OOB blocks -> total_valid == 0 branch
    blocks = torch.tensor(
        [[0, 1, 2, -1], [0, 1, -1, -1], [-1, -1, -1, -1], [10, -1, -1, -1]],
        dtype=torch.int32,
        device=device,
    )
    topk_transform_bf16_candidates(
        scores,
        seq_lens,
        blocks,
        out_offsets=offsets,
        out_indices=out,
        drop_neg_inf=True,
    )
    assert (out == -1).all()

    # 3. Exact-k fast-copy boundary WITHOUT out_offsets (out_offsets=None)
    s_exact = torch.randn((2, 128), dtype=torch.bfloat16, device=device)
    lens_exact = torch.tensor([128, 60], dtype=torch.int32, device=device)
    # Row 0: 4 blocks * 8 = 32 == k candidates; Row 1: blocks [0, 1, 2, 7] -> 8+8+8+4 = 28 < k
    blk_exact = torch.tensor([[5, 1, 9, 3], [0, 1, 2, 7]], dtype=torch.int32, device=device)
    out_exact = torch.full((2, 32), -99, dtype=torch.int32, device=device)
    topk_transform_bf16_candidates(
        s_exact, lens_exact, blk_exact, out_indices=out_exact, drop_neg_inf=True
    )
    expected_row0 = {b * 8 + j for b in (5, 1, 9, 3) for j in range(8)}
    got_row0 = out_exact[0][out_exact[0] >= 0].tolist()
    assert len(got_row0) == 32 and set(got_row0) == expected_row0
    expected_row1 = {b * 8 + j for b in (0, 1, 2) for j in range(8)} | {56, 57, 58, 59}
    got_row1 = out_exact[1][out_exact[1] >= 0].tolist()
    assert len(got_row1) == 28 and set(got_row1) == expected_row1

    # 4. Sparse < topk branch on a properly ordered non-default CUDA stream
    s2 = torch.randn((6, 256), dtype=torch.bfloat16, device=device)
    lens2 = torch.tensor([1, 7, 8, 13, 64, 199], dtype=torch.int32, device=device)
    blk2 = torch.full((6, 64), -1, dtype=torch.int32, device=device)
    blk2[0, 0] = 0
    blk2[1, :2] = torch.tensor([0, 5], device=device)
    blk2[2, 0] = 0
    blk2[3, :3] = torch.tensor([1, 0, -1], device=device)
    blk2[4, :4] = torch.tensor([7, 2, 0, 5], device=device)
    blk2[5, :10] = torch.tensor([24, 0, 3, 7, 11, 15, 19, 2, 5, 9], device=device)
    off2 = torch.arange(6, dtype=torch.int32, device=device) * 100
    out2 = torch.empty((6, 128), dtype=torch.int32, device=device)
    cur_stream = torch.cuda.current_stream(device)
    alt_stream = torch.cuda.Stream(device=device)
    alt_stream.wait_stream(cur_stream)
    with torch.cuda.stream(alt_stream):
        topk_transform_bf16_candidates(
            s2, lens2, blk2, out_offsets=off2, out_indices=out2, drop_neg_inf=True
        )
    cur_stream.wait_stream(alt_stream)
    ref2 = topk_among_blocks(s2, lens2, blk2, 128, block_size=8)
    ref2 = torch.where(ref2 >= 0, ref2 + off2[:, None], -1).to(torch.int32)
    _assert_topk_values_match(s2, lens2, ref2, out2, off2, msg="sparse_lt_topk")

    # 5. > topk radix pass with NaN / +inf / -inf / -0.0 / +0.0 / subnormals
    s3 = torch.randn((8, 16400), dtype=torch.bfloat16, device=device)
    s3[1].zero_()
    neg_zero = torch.tensor([-0.0], dtype=torch.bfloat16, device=device)
    s3[1, ::2] = neg_zero
    s3[1, :10] = 1.0
    s3[2].fill_(-3.0e38)
    s3[2, :100] = -1.5e38
    s3[2, 100:120] = float("inf")
    s3[2, 120:200] = float("-inf")
    s3[2, 200:250] = float("nan")
    s3[2, 250:300] = torch.tensor(1e-40, dtype=torch.bfloat16, device=device)
    s3[3].fill_(float("-inf"))
    s3[3, 16:40] = torch.linspace(-5.0, 5.0, 24, dtype=torch.bfloat16, device=device)
    s3[3, 40:80] = float("nan")

    lens3 = torch.tensor(
        [16384, 10000, 16389, 12000, 4099, 8192, 16383, 513],
        dtype=torch.int32,
        device=device,
    )
    blk3 = (
        torch.arange(2048, dtype=torch.int32, device=device).unsqueeze(0).repeat(8, 1)
    )
    blk3[2, -1] = 2048
    blk3[4, 600:] = -1
    off3 = torch.arange(8, dtype=torch.int32, device=device) * 1000
    out3 = torch.empty((8, 512), dtype=torch.int32, device=device)
    topk_transform_bf16_candidates(
        s3, lens3, blk3, out_offsets=off3, out_indices=out3, drop_neg_inf=True
    )
    non_nan_rows = [0, 1, 4, 5, 6, 7]
    ref3 = topk_among_blocks(
        s3[non_nan_rows], lens3[non_nan_rows], blk3[non_nan_rows], 512, block_size=8
    )
    ref3 = torch.where(ref3 >= 0, ref3 + off3[non_nan_rows, None], -1).to(torch.int32)
    _assert_topk_values_match(
        s3[non_nan_rows],
        lens3[non_nan_rows],
        ref3,
        out3[non_nan_rows],
        off3[non_nan_rows],
        msg="gt_topk",
    )
    row2_valid = out3[2][out3[2] >= 0] - int(off3[2].item())
    assert row2_valid.numel() == 512
    assert not torch.isnan(s3[2, row2_valid.long()]).any()
    assert not torch.isneginf(s3[2, row2_valid.long()]).any()
    assert int(torch.isposinf(s3[2, row2_valid.long()]).sum().item()) == 20

    row3_valid = out3[3][out3[3] >= 0] - int(off3[3].item())
    assert row3_valid.numel() == 24
    assert set(row3_valid.tolist()) == set(range(16, 40))

    # 6. drop_neg_inf=False: retain all 24 finite positions, fill remainder with distinct
    #    in-range -inf positions, and never select any NaN position.
    out3_keep = torch.empty((8, 512), dtype=torch.int32, device=device)
    topk_transform_bf16_candidates(
        s3, lens3, blk3, out_offsets=off3, out_indices=out3_keep, drop_neg_inf=False
    )
    row3_keep_valid = out3_keep[3][out3_keep[3] >= 0] - int(off3[3].item())
    assert row3_keep_valid.numel() == 512
    assert int(torch.unique(row3_keep_valid).numel()) == 512
    assert int(row3_keep_valid.min().item()) >= 0
    assert int(row3_keep_valid.max().item()) < int(lens3[3].item())
    assert not torch.isnan(s3[3, row3_keep_valid.long()]).any()
    assert set(range(16, 40)).issubset(set(row3_keep_valid.tolist()))
    torch.cuda.synchronize(device)


class TestTopkBf16CandidatesPPU(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest("torch is not installed")
        if not torch.cuda.is_available():
            raise unittest.SkipTest("PPU is required")
        from sglang.srt.utils.device import is_sail

        if not is_sail():
            raise unittest.SkipTest("SAIL PPU is required")
        cls.torch = torch

    def test_kernel_registry_and_unaligned_pointer_rejection(self):
        import sglang.kernels as K
        from sglang.kernels.ops.attention.dsv4.topk import (
            topk_transform_bf16_candidates,
        )

        specs = [
            s
            for s in K.registry.all_specs()
            if s.op == "attention.topk_transform_bf16_candidates"
        ]
        self.assertEqual(len(specs), 1)
        self.assertEqual(
            specs[0].target,
            "sglang.kernels.ops.attention.dsv4.topk:topk_transform_bf16_candidates",
        )

        torch = self.torch
        device = torch.device("cuda:0")
        # Row stride 72 is a multiple of 8, but slicing [:, 1:65] shifts base pointer by 2 bytes.
        padded = torch.randn((4, 72), dtype=torch.bfloat16, device=device)
        unaligned_view = padded[:, 1:65]
        lens = torch.full((4,), 64, dtype=torch.int32, device=device)
        blocks = torch.arange(8, dtype=torch.int32, device=device).repeat(4, 1)
        out = torch.empty((4, 16), dtype=torch.int32, device=device)
        with self.assertRaises(Exception):
            topk_transform_bf16_candidates(
                unaligned_view, lens, blocks, out_indices=out
            )

    def test_bf16_candidate_blocks_branches_and_two_level_49k(self):
        from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
            candidate_block_ids,
        )
        from sglang.kernels.ops.attention.dsv4.topk import (
            top_k_per_row_prefill_bf16,
            topk_transform_bf16_candidates,
        )

        torch = self.torch
        run_memcheck_kernel_branches("cuda:0")
        if torch.cuda.device_count() > 1:
            run_memcheck_kernel_branches("cuda:1")

        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
        torch.manual_seed(42)
        m, width, k = 256, 49152, 512
        logits = torch.randn((m, width), dtype=torch.bfloat16, device=device)
        lens = torch.linspace(1024, width, m, device=device).to(torch.int32)
        zeros = torch.zeros(m, dtype=torch.int32, device=device)

        nblocks = (lens + 7) // 8
        blocks = candidate_block_ids(logits, lens, nblocks, k + 1)
        out_two_level = torch.empty((m, k), dtype=torch.int32, device=device)
        topk_transform_bf16_candidates(
            logits, lens, blocks, out_offsets=zeros, out_indices=out_two_level
        )

        page_table = (
            torch.arange(width, dtype=torch.int32, device=device)
            .unsqueeze(0)
            .expand(m, -1)
        )
        out_ref = torch.empty((m, k), dtype=torch.int32, device=device)
        top_k_per_row_prefill_bf16(logits, zeros, lens, page_table, out_ref, 1)
        _assert_topk_values_match(
            logits, lens, out_ref, out_two_level, msg="two_level_49k"
        )

    def test_v41_indexer_publish_consume_and_two_level_prefill_parity(self):
        from types import SimpleNamespace
        from unittest import mock

        from sglang.srt.environ import envs
        from sglang.srt.layers.attention.dsv4.v41_indexer import dense_blocks, scoring

        torch = self.torch
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
        torch.manual_seed(20270103)

        # Multi-request batch (rows_per_request=[5, 7], total=12) with BF16 logits > 16K (20480 cols)
        # and topk_blocks (256) > topk (128).
        rows_per_req = [5, 7]
        lens_per_req = [18000, 20480]
        total_rows = sum(rows_per_req)
        width = 20480
        topk = 128
        topk_blocks = 256

        logits_full = torch.randn((total_rows, width), dtype=torch.bfloat16, device=device)
        # Row 0: short causal length (16 cols = 2 blocks) with block 0 all -inf -> must publish only block 1!
        # Row 1: short causal length (24 cols = 3 blocks) with block 0 containing a NaN -> must exclude block 0!
        logits_full[0, :8] = float("-inf")
        logits_full[1, 3] = float("nan")

        compress_lens = torch.tensor(
            [16, 24, 4096, 17500, 18000, 64, 512, 8192, 16385, 19000, 20000, 20480],
            dtype=torch.int32,
            device=device,
        )
        request_starts = torch.tensor(
            [0] * 5 + [30000] * 7, dtype=torch.int32, device=device
        )

        def make_data():
            return SimpleNamespace(
                num_rows=total_rows,
                rows_per_request=rows_per_req,
                lens_per_request=lens_per_req,
                compress_lens=compress_lens,
                request_starts=request_starts,
                empty_selection=lambda k: torch.empty(
                    (total_rows, k), dtype=torch.int32, device=device
                ),
            )

        def fake_score_tiles(_data, _kv):
            yield slice(0, total_rows), logits_full.clone()

        with (
            mock.patch.object(dense_blocks, "score_tiles", side_effect=fake_score_tiles),
            mock.patch.object(scoring, "score_tiles", side_effect=fake_score_tiles),
        ):
            # 1. Publisher parity: fast_block_topk=True, sort_blocks=False vs reference PyTorch publisher
            with envs.SGLANG_OPT_DSV41_SAIL_FAST_CANDIDATE_TOPK.override(True):
                sel_fast, blk_fast = dense_blocks._publish_prefill_blocks(
                    data=make_data(),
                    kv=(None, None),
                    topk=topk,
                    topk_blocks=topk_blocks,
                    block_size=8,
                    fast_block_topk=True,
                    sort_blocks=False,
                )
            with envs.SGLANG_OPT_DSV41_SAIL_FAST_CANDIDATE_TOPK.override(False):
                sel_ref, blk_ref = dense_blocks._publish_prefill_blocks(
                    data=make_data(),
                    kv=(None, None),
                    topk=topk,
                    topk_blocks=topk_blocks,
                    block_size=8,
                    fast_block_topk=False,
                    sort_blocks=False,
                )

            # Row 0 (len=16, block 0 all -inf) must publish ONLY block 1 on both paths!
            b0_fast = blk_fast[0][blk_fast[0] >= 0].tolist()
            b0_ref = blk_ref[0][blk_ref[0] >= 0].tolist()
            self.assertEqual(b0_fast, [1])
            self.assertEqual(b0_ref, [1])

            # Row 1 (len=24, block 0 contains NaN) must exclude block 0 on both paths!
            b1_fast = set(blk_fast[1][blk_fast[1] >= 0].tolist())
            b1_ref = set(blk_ref[1][blk_ref[1] >= 0].tolist())
            self.assertEqual(b1_fast, {1, 2})
            self.assertEqual(b1_ref, {1, 2})

            # Non-NaN rows selected token score multisets match reference
            clean_rows = [0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
            _assert_topk_values_match(
                logits_full[clean_rows],
                compress_lens[clean_rows],
                sel_ref[clean_rows],
                sel_fast[clean_rows],
                request_starts[clean_rows],
                msg="publish_selected_tokens",
            )

            # 2. Unsupported candidate_topk_blocks > 2048 stays on fallback publisher without raising
            backend_over_2048 = dense_blocks.DenseBlocksBackend(
                token_to_kv_pool=None,
                req_to_token=None,
                candidate_topk_blocks=2050,
                candidate_block_size=8,
                use_deep_gemm_publish=True,
                use_deep_gemm_consume=False,
                use_sm90_deep_gemm_consume=False,
            )
            written = {}
            fake_inputs = SimpleNamespace(
                indexer=SimpleNamespace(index_topk=topk),
                reset_outputs=lambda: None,
            )
            data_over = make_data()
            data_over.k_slots = None
            data_over.write_selection = lambda s, _inp: written.setdefault("sel", s)
            with (
                envs.SGLANG_OPT_DSV41_SAIL_FAST_CANDIDATE_TOPK.override(True),
                mock.patch.object(
                    dense_blocks, "get_deep_gemm_prefill_data", return_value=data_over
                ),
                mock.patch.object(
                    dense_blocks, "get_low_ratio_index_k", return_value=(None, None)
                ),
            ):
                pub_over = backend_over_2048.publish_prefill(fake_inputs)
            self.assertEqual(pub_over.blocks.shape[1], 2050)

            # 3. Consumer parity (multi-request tile + feature-flag fallback)
            logits_cons = torch.randn(
                (total_rows, width), dtype=torch.bfloat16, device=device
            )
            out_cons_fast = torch.empty(
                (total_rows, topk), dtype=torch.int32, device=device
            )
            out_cons_ref = torch.empty(
                (total_rows, topk), dtype=torch.int32, device=device
            )
            with envs.SGLANG_OPT_DSV41_SAIL_FAST_CANDIDATE_TOPK.override(True):
                dense_blocks._consume_tile_blocks(
                    data=make_data(),
                    tile=slice(0, total_rows),
                    logits=logits_cons,
                    blocks=blk_fast,
                    block_size=8,
                    out=out_cons_fast,
                )
            with envs.SGLANG_OPT_DSV41_SAIL_FAST_CANDIDATE_TOPK.override(False):
                dense_blocks._consume_tile_blocks(
                    data=make_data(),
                    tile=slice(0, total_rows),
                    logits=logits_cons,
                    blocks=blk_fast,
                    block_size=8,
                    out=out_cons_ref,
                )
            _assert_topk_values_match(
                logits_cons,
                compress_lens,
                out_cons_ref,
                out_cons_fast,
                request_starts,
                msg="consume_multirequest",
            )

            # 4. dense_prefill_topk two_level=True (>16K BF16) vs fallback
            out_dp_fast = torch.empty(
                (total_rows, topk), dtype=torch.int32, device=device
            )
            out_dp_ref = torch.empty(
                (total_rows, topk), dtype=torch.int32, device=device
            )

            def clean_score_tiles(_data, _kv):
                yield slice(0, total_rows), logits_cons.clone()

            with mock.patch.object(
                scoring, "score_tiles", side_effect=clean_score_tiles
            ):
                with envs.SGLANG_OPT_DSV41_SAIL_FAST_CANDIDATE_TOPK.override(True):
                    scoring.dense_prefill_topk(
                        make_data(), (None, None), out=out_dp_fast, two_level=True
                    )
                with envs.SGLANG_OPT_DSV41_SAIL_FAST_CANDIDATE_TOPK.override(False):
                    scoring.dense_prefill_topk(
                        make_data(), (None, None), out=out_dp_ref, two_level=True
                    )
            _assert_topk_values_match(
                logits_cons,
                compress_lens,
                out_dp_ref,
                out_dp_fast,
                msg="dense_prefill_topk_two_level",
            )


if __name__ == "__main__":
    if "--only-memcheck-kernel" in sys.argv:
        dev = "cuda:0"
        for arg in sys.argv[1:]:
            if arg.startswith("--device="):
                dev = arg.split("=", 1)[1]
        run_memcheck_kernel_branches(dev)
        print(f"MEMCHECK_KERNEL_OK ({dev})")
        sys.exit(0)
    unittest.main()
