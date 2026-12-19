import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import torch
import torch.nn.functional as F

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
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


def load_functions(path, names, scope):
    nodes = []
    for node in ast.parse(path.read_text()).body:
        for f in node.body if isinstance(node, ast.ClassDef) else [node]:
            if isinstance(f, ast.FunctionDef) and f.name in names:
                nodes.append(f)
    future = ast.ImportFrom("__future__", [ast.alias("annotations")], 0)
    exec(
        compile(
            ast.fix_missing_locations(
                ast.Module(body=[future, *nodes], type_ignores=[])
            ),
            str(path),
            "exec",
        ),
        scope,
    )
    return scope


class TestPrefillPublisherFallback(CustomTestCase):
    def test_dense_publisher_propagates_cp(self):
        base = ROOT / "python/sglang/srt/layers/attention"
        scores = torch.arange(64).reshape(2, 32).bfloat16()
        lengths = torch.tensor([9, 32], dtype=torch.int32)
        data = SimpleNamespace(
            k_slots=None,
            compress_lens=lengths,
            rows_per_request=[2],
            lens_per_request=[32],
            num_rows=2,
            request_starts=torch.zeros(2, dtype=torch.int32),
            write_selection=Mock(),
            empty_selection=lambda k: torch.empty(2, k),
        )
        scope = dict(
            torch=torch,
            F=F,
            CANDIDATE_BLOCK_SIZE=8,
            PrefillInputs=SimpleNamespace,
            BlockIds=SimpleNamespace,
            is_cp_active=lambda fb: fb.cp,
            _as_int_list=list,
            get_low_ratio_index_k=Mock(),
            get_deep_gemm_prefill_data=lambda _: data,
            score_tiles=lambda *_: [(slice(0, 2), scores)],
            topk_ragged=Mock(),
        )
        load_functions(
            CANDIDATE_BLOCKS,
            {
                "_prefill_publisher_block_keys_ppu",
                "_publisher_block_keys_torch",
                "select_candidate_block_ids",
            },
            scope,
        )
        select = Mock(wraps=scope["select_candidate_block_ids"])
        scope["select_candidate_block_ids"] = select
        load_functions(
            base / "deepseek_v4_backend.py",
            {"_make_low_ratio_prefill_indexer_inputs"},
            scope,
        )
        load_functions(
            base / "dsv4/v41_indexer/dense_blocks.py",
            {
                "_deep_gemm_publish_prefill",
                "_publish_prefill_blocks",
                "_publish_tile_blocks",
                "_requests_in_tile",
            },
            scope,
        )
        backend = Mock(topk_blocks=3, block_size=8, use_sm90_deep_gemm_consume=False)
        backend.forward_metadata.late_layer_tail = None
        backend.forward_metadata.low_ratio_k_slots = {2: None}
        backend._low_ratio_prefill_reads_page_indices.return_value = False
        layer = Mock(compress_ratio=2)
        layer.indexer.index_topk = 3
        layer.indexer.use_int8 = False
        for active in (False, True):
            batch = Mock(cp=active, seq_lens_cpu=[64], extend_seq_lens_cpu=[2])
            inputs = scope["_make_low_ratio_prefill_indexer_inputs"](
                backend, layer, scores, None, None, None, batch, None
            )
            inputs.reset_outputs = Mock()
            select.reset_mock()
            result = scope["_deep_gemm_publish_prefill"](backend, inputs)
            select.assert_called_once()
            self.assertIs(select.call_args.kwargs["prefill_publisher"], active)
            self.assertTrue(
                torch.equal(
                    result.blocks,
                    reference_ids(reference_keys(scores, lengths[:, None], 8), 3),
                )
            )

    def test_cpu_uses_torch_for_empty_and_partial_inputs(self):
        # As in the neighboring PPU dispatch tests, isolate the Python entry
        # from GPU-only package imports while executing the real source.
        names = {
            "_prefill_publisher_block_keys_ppu",
            "_publisher_block_keys_torch",
            "select_candidate_block_ids",
        }
        scope = load_functions(
            CANDIDATE_BLOCKS, names, {"torch": torch, "F": F, "CANDIDATE_BLOCK_SIZE": 8}
        )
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


if __name__ == "__main__":
    unittest.main()
