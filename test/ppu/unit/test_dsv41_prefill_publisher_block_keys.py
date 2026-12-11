"""DSV4.1 Prefill publisher parity on SAIL with SGLANG_TEST_INDEXER_GPU=1."""

import ast
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[3]
CANDIDATE_BLOCKS = ROOT / "python/sglang/kernels/ops/attention/dsv4/candidate_blocks.py"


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


class TestPrefillPublisherFallback(unittest.TestCase):
    def test_dp_dense_fallback_does_not_select_fused_publisher(self):
        from unittest.mock import Mock

        path = ROOT / "python/sglang/srt/layers/attention/dsv4/v41_indexer/dense_blocks.py"
        nodes = [n for n in ast.parse(path.read_text()).body
                 if isinstance(n, ast.FunctionDef) and n.name == "_publish_tile_blocks"]
        module = ast.Module(body=[ast.ImportFrom("__future__", [ast.alias("annotations")], 0), *nodes], type_ignores=[])
        select = Mock(return_value=torch.tensor([[0]], dtype=torch.int32))
        scope = {"_requests_in_tile": lambda *args: [(slice(None), 8)],
                 "select_candidate_block_ids": select}
        exec(compile(ast.fix_missing_locations(module), str(path), "exec"), scope)
        for active in (False, True):
            with self.subTest(cp_active=active):
                scope["_publish_tile_blocks"](
                    data=SimpleNamespace(compress_lens=torch.tensor([8])),
                    tile=slice(None), logits=torch.ones(1, 8),
                    blocks=torch.empty(1, 1, dtype=torch.int32),
                    topk_blocks=1, block_size=8, cp_active=active,
                )
                self.assertIs(select.call_args.kwargs["prefill_publisher"], active)

    def test_cpu_uses_torch_for_empty_and_partial_inputs(self):
        # As in the neighboring PPU dispatch tests, isolate the Python entry
        # from GPU-only package imports while executing the real source.
        names = {
            "_prefill_publisher_block_keys_ppu",
            "_publisher_block_keys_torch",
            "select_candidate_block_ids",
        }
        body = [
            node
            for node in ast.parse(CANDIDATE_BLOCKS.read_text()).body
            if isinstance(node, ast.FunctionDef) and node.name in names
        ]
        future = ast.ImportFrom("__future__", [ast.alias("annotations")], 0)
        module = ast.fix_missing_locations(
            ast.Module(body=[future, *body], type_ignores=[])
        )
        scope = {"torch": torch, "F": F, "CANDIDATE_BLOCK_SIZE": 8}
        exec(compile(module, str(CANDIDATE_BLOCKS), "exec"), scope)
        select = scope["select_candidate_block_ids"]
        for rows, width in ((3, 19), (3, 0), (0, 19)):
            for dtype in (torch.bfloat16, torch.float32):
                scores = torch.arange(rows * width).view(rows, width).to(dtype)
                lens = torch.tensor([[0], [1], [width]], dtype=torch.int32)[:rows]
                with self.subTest(shape=scores.shape, dtype=dtype):
                    self.assertIsNone(
                        scope["_prefill_publisher_block_keys_ppu"](scores, lens, 8)
                    )
                    expected = reference_ids(reference_keys(scores, lens, 8), 3)
                    actual = select(scores, lens, 3, 8, prefill_publisher=True)
                    self.assertTrue(torch.equal(expected, actual))


@unittest.skipUnless(
    os.environ.get("SGLANG_TEST_INDEXER_GPU") == "1",
    "M890 device tests require explicit opt-in",
)
class TestPrefillPublisherBlockKeysPPU(unittest.TestCase):
    def setUp(self):
        from sglang.kernels.ops.attention.dsv4 import candidate_blocks

        self.assertTrue(torch.cuda.is_available())
        self.assertIn("M890P", torch.cuda.get_device_name())
        self.assertEqual(str(torch.__version__).split("+")[0], "2.13.0")
        self.publisher = candidate_blocks

    def test_bitwise_keys_and_ordered_ids(self):
        # NaN lane 0 keeps its raw payload. NaN in another lane follows the
        # stock SAIL shuffle behavior. Signed-zero ties must keep the same bits.
        specials = torch.tensor(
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
        ).to(torch.int16).flatten()
        rows = 10
        for width, stride, offset in ((56, 56, 0), (56, 64, 0), (53, 61, 1)):
            with self.subTest(width=width, row_stride=stride, offset=offset):
                raw = torch.full((rows, stride), 0x7fc0, dtype=torch.int16)
                columns = torch.arange(width)[None, :] + 8 * torch.arange(rows)[:, None]
                raw[:, offset:offset + width] = specials[columns.remainder(specials.numel())]
                scores = raw.to("cuda")[:, offset:offset + width].view(torch.bfloat16)
                before = scores.view(torch.int16).clone()
                storage = torch.empty((rows, 3), dtype=torch.int32, device="cuda")
                lens = storage[:, 1:2]
                lens[:, 0] = torch.tensor(
                    [0, 1, 7, 8, 9, 17, width - 1, width, width, width],
                    dtype=torch.int32,
                    device="cuda",
                )
                expected = reference_keys(scores, lens, 8)
                actual = self.publisher._prefill_publisher_block_keys_ppu(scores, lens, 8)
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
                old = self.publisher.select_candidate_block_ids(logits, lengths, 3, page_size)
                new = self.publisher.select_candidate_block_ids(
                    logits, lengths, 3, page_size, prefill_publisher=True
                )
                self.assertTrue(torch.equal(new, old))

        with patch.object(self.publisher.torch, "__version__", "2.12.0"):
            self.assertIsNone(
                self.publisher._prefill_publisher_block_keys_ppu(scores, lens[:, None], 8)
            )


if __name__ == "__main__":
    unittest.main()
