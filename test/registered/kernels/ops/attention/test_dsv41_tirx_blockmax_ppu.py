import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.dsv4 import tirx_blockmax_sail as blockmax
from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
    amax8_varlen,
    amax_topk_blocks,
    topk_blocks_from_maxima,
)
from sglang.kernels.ops.attention.dsv4.candidate_table import sort_candidate_blocks
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=100, suite="extra-test-1-gpu-ppu")


class TestTirxBlockMax(unittest.TestCase):
    def test_disabled_does_not_import_provider(self):
        with (
            patch.object(blockmax, "_provider") as provider,
            envs.SGLANG_OPT_DSV41_TIRX_INDEXER_BLOCKMAX.override(False),
        ):
            self.assertIsNone(
                blockmax.TirxBlockMaxScorer()(None, None, None, None, None, None, 0)
            )
        provider.assert_not_called()

    def test_missing_provider_falls_back(self):
        with patch.dict(
            "sys.modules", {"tirx_flash_mla.kernels.paged_mqa_logits_fp4_890p": None}
        ):
            self.assertIsNone(blockmax._provider.__wrapped__())

    def test_score_and_select_after_graph_replay(self):
        if not torch.cuda.is_available() or not blockmax.is_sail():
            self.skipTest("requires M890P")
        if blockmax.get_device_sm() != 89:
            self.skipTest("requires M890P")
        run = blockmax._provider()
        if run is None:
            self.skipTest("requires the optional TIRx MXFP4 BlockMax provider")
        for page_size in (64, 128):
            with self.subTest(page_size=page_size):
                _check_score_and_select_after_graph_replay(run, page_size)


def _check_score_and_select_after_graph_replay(run, page_size):
    rows, width = 8, 32768
    pages = width // page_size
    generator = torch.Generator(device="cuda").manual_seed(28481)

    def rand(low, high, shape):
        return torch.randint(
            low, high, shape, dtype=torch.uint8, device="cuda", generator=generator
        )

    q = (
        rand(0, 256, (rows, 1, 32, 64)),
        rand(124, 130, (rows, 1, 32, 4)).view(torch.int32).squeeze(-1),
    )
    kv = rand(0, 256, (pages, page_size, 1, 68))
    kv.view(pages, -1)[:, page_size * 64 :] = rand(124, 130, (pages, page_size * 4))
    weights = torch.randn(
        (rows, 32), dtype=torch.bfloat16, device="cuda", generator=generator
    )
    lengths = torch.tensor(
        [width - 2, width - 1, width, width, 1001, 1002, 0, 0],
        dtype=torch.int32,
        device="cuda",
    )
    owners = torch.tensor([3, 3, 3, 3, 7, 7, -1, -1], dtype=torch.int32, device="cuda")
    table = torch.arange(pages, dtype=torch.int32, device="cuda").repeat(rows, 1)
    args = q, kv, weights, lengths, table, owners, width
    scorer = blockmax.TirxBlockMaxScorer()

    def fused():
        scores, keys, counts = scorer(*args)
        blocks = topk_blocks_from_maxima(keys, counts, 2048)
        physical = sort_candidate_blocks(blocks, lengths, table, page_size)
        return scores, keys, counts, blocks, physical

    def check(scores, keys, counts, blocks, physical):
        reference = run(*args)
        expected_counts = (lengths + 7) // 8
        expected = amax_topk_blocks(reference, lengths, expected_counts, 2048)
        expected_keys = amax8_varlen(reference, lengths)
        valid = torch.arange(width, device="cuda")[None, :] < lengths[:, None]
        valid_key = torch.arange(width // 8, device="cuda")[None, :] < counts[:, None]
        assert torch.equal(scores[valid], reference[valid])
        assert torch.equal(counts, expected_counts)
        assert torch.equal(keys[valid_key].float(), expected_keys[valid_key])
        # The radix selector need not choose the same indices at a score tie.
        for row, count in enumerate(counts.tolist()):
            kept = min(count, 2048)
            chosen = blocks[row, :kept].long()
            assert chosen.unique().numel() == kept
            assert bool(((0 <= chosen) & (chosen < count)).all())
            expected_ids = expected[row, :kept].long()
            assert torch.equal(
                keys[row, chosen].sort().values, keys[row, expected_ids].sort().values
            )
            if not kept:
                continue
            assert bool((chosen == count - 1).any())
            block_page = page_size // 8
            slots = table[row, chosen // block_page] * block_page + chosen % block_page
            assert torch.equal(physical[row, :kept].long(), slots)

    with envs.SGLANG_OPT_DSV41_TIRX_INDEXER_BLOCKMAX.override(True):
        check(*fused())
        graph = torch.cuda.CUDAGraph()
        cold = blockmax.TirxBlockMaxScorer()
        with torch.cuda.graph(graph):
            assert cold(*args) is None
            output = fused()
        lengths[4:] = torch.tensor([20487, 20488, 20489, 0], device="cuda")
        owners[6] = 7
        table[4:] = table[4:].flip(-1)
        graph.replay()
        check(*output)


if __name__ == "__main__":
    unittest.main()
