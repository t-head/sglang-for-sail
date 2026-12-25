import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=120, suite="extra-test-1-gpu-ppu")


def reference_keys(scores, lengths, page_size):
    width = scores.size(-1)
    padding = -width % page_size
    padded = F.pad(scores, (0, padding), value=-torch.inf) if padding else scores
    keys = padded.unflatten(-1, (-1, page_size)).amax(dim=-1)
    last = (lengths - 1) // page_size
    pages = torch.arange(keys.size(-1), device=keys.device)
    keys.masked_fill_(pages > last, -torch.inf)
    return keys.masked_fill_(pages == last, torch.inf)


def reference_ids(keys, count):
    top = keys.topk(min(count, keys.size(-1)), dim=-1)
    return top.indices.int().masked_fill(~(top.values > -torch.inf), -1)


class TestPrefillPublisherBlockKeysPPU(CustomTestCase):
    def setUp(self):
        from sglang.kernels.ops.attention.dsv4 import candidate_blocks

        if (
            not torch.cuda.is_available()
            or not candidate_blocks._supports_prefill_publisher(
                torch.device("cuda", torch.cuda.current_device())
            )
        ):
            self.skipTest("requires M890P with SAIL Torch 2.13.0")
        self.publisher = candidate_blocks

    def test_bitwise_keys_and_ordered_ids(self):
        # NaN lane 0 keeps its raw payload. NaN in another lane follows the
        # stock SAIL shuffle behavior. Signed-zero ties must keep the same bits.
        specials = (
            torch.tensor(
                [
                    [0x7F81, 0xFFBE, 0xFF80, 0x3F80, 0xFF80, 0xFF80, 0xFF80, 0xFF80],
                    [0x3F80, 0xFFBE, 0x7FE8, 0x0000, 0x0001, 0x8001, 0x8000, 0x7F80],
                    [0xFF80, 0xFF80, 0x0000, 0xFF80, 0x8000, 0xFF80, 0xFF80, 0xFF80],
                    [0x8000, 0x0000] * 4,
                    [0x8001, 0x8002, 0x8003, 0x8100, 0xFF80, 0xFF80, 0x8002, 0x8003],
                    [0x3F80] * 8,
                    [0x3F80] * 8,
                ],
                dtype=torch.int32,
            )
            .to(torch.int16)
            .flatten()
        )
        rows = 10
        for width, stride, offset in (
            (56, 56, 0),
            (56, 64, 0),
            (53, 61, 1),
            (2056, 2056, 0),
            (2051, 2057, 1),
            (8200, 8200, 0),
            (8201, 8205, 1),
            (131072, 131072, 0),
            (131072, 131075, 1),
        ):
            with self.subTest(width=width, row_stride=stride, offset=offset):
                raw = torch.full((rows, stride), 0x7FC0, dtype=torch.int16)
                columns = torch.arange(width)[None, :] + 8 * torch.arange(rows)[:, None]
                raw[:, offset : offset + width] = specials[
                    columns.remainder(specials.numel())
                ]
                scores = raw.to("cuda")[:, offset : offset + width].view(torch.bfloat16)
                before = scores.view(torch.int16).clone()
                storage = torch.empty((rows, 3), dtype=torch.int32, device="cuda")
                lens = storage[:, 1:2]
                lens[:, 0] = torch.tensor(
                    [0, 1, 7, 8, 9, 17, width - 1, width, width, width]
                    if width < 2048
                    else [
                        0,
                        2047,
                        2048,
                        2049,
                        min(8191, width),
                        min(8192, width),
                        min(8193, width),
                        width - 1,
                        width,
                        width,
                    ],
                    dtype=torch.int32,
                    device="cuda",
                )
                expected = reference_keys(scores, lens, 8)
                actual = self.publisher._prefill_publisher_block_keys_ppu(
                    scores, lens, 8
                )
                self.assertIsNotNone(actual)
                self.assertEqual(
                    (actual.dtype, actual.shape, actual.stride()),
                    (expected.dtype, expected.shape, expected.stride()),
                )
                self.assertTrue(
                    torch.equal(actual.view(torch.int16), expected.view(torch.int16))
                )
                for count in (1, 3, 2048):
                    ids = self.publisher.select_candidate_block_ids(
                        scores, lens, count, 8, prefill_publisher=True
                    )
                    self.assertTrue(torch.equal(ids, reference_ids(expected, count)))
                self.assertTrue(torch.equal(scores.view(torch.int16), before))

    def test_real_publisher_and_fallback(self):
        from sglang.srt.layers.attention.dsv4.v41_indexer import dense_blocks

        scores = torch.ones((4, 40), dtype=torch.bfloat16, device="cuda")
        lens = torch.tensor([0, 1, 17, 32], dtype=torch.int32, device="cuda")
        output = torch.full((4, 3), -1, dtype=torch.int32, device="cuda")
        data = SimpleNamespace(
            compress_lens=lens, rows_per_request=[4], lens_per_request=[32]
        )
        expected = reference_ids(reference_keys(scores[:, :32], lens[:, None], 8), 3)
        with patch.object(
            self.publisher,
            "_prefill_publisher_block_keys_ppu",
            wraps=self.publisher._prefill_publisher_block_keys_ppu,
        ) as used:
            dense_blocks._publish_tile_blocks(
                data=data,
                tile=slice(0, 4),
                logits=scores,
                blocks=output,
                topk_blocks=3,
                block_size=8,
                cp_active=True,
            )
            used.assert_called_once()
        self.assertTrue(torch.equal(output, expected))

        fallbacks = (
            (scores.float(), lens[:, None], 8),
            (scores, lens[:, None].long(), 8),
            (scores[:, ::2], lens[:, None], 8),
            (scores[:, :0], lens[:, None], 8),
            (scores, 16, 8),
            (scores, lens[:, None], 4),
        )
        for logits, lengths, page_size in fallbacks:
            with self.subTest(shape=logits.shape, dtype=logits.dtype, page=page_size):
                self.assertIsNone(
                    self.publisher._prefill_publisher_block_keys_ppu(
                        logits, lengths, page_size
                    )
                )
                old = self.publisher.select_candidate_block_ids(
                    logits, lengths, 3, page_size
                )
                new = self.publisher.select_candidate_block_ids(
                    logits, lengths, 3, page_size, prefill_publisher=True
                )
                self.assertTrue(torch.equal(new, old))

        with patch.object(
            self.publisher, "_supports_prefill_publisher", return_value=False
        ):
            self.assertIsNone(
                self.publisher._prefill_publisher_block_keys_ppu(
                    scores, lens[:, None], 8
                )
            )


if __name__ == "__main__":
    unittest.main()
