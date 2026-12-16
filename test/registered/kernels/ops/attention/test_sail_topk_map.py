"""SAIL hardware accuracy and graph-replay tests for sail_topk_map Triton kernel."""

import unittest

import torch

from sglang.srt.layers.attention.dsa.indexer_request_sharding import (
    map_logical_topk_to_physical,
)
from sglang.srt.layers.attention.dsa.sail_topk_map import (
    map_logical_topk_to_physical_triton,
)
from sglang.srt.utils import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=60, suite="extra-test-1-gpu-ppu")


def _device() -> torch.device:
    if not (is_sail() and torch.accelerator.is_available()):
        raise unittest.SkipTest("SAIL accelerator is required")
    return torch.accelerator.current_accelerator()


def _ref_map(
    logical: torch.Tensor, page_table: torch.Tensor, page_size: int
) -> torch.Tensor:
    max_pos = page_table.shape[1] * page_size
    valid = (logical >= 0) & (logical < max_pos)
    safe = torch.where(valid, logical, torch.zeros_like(logical))
    pages = page_table.gather(1, (safe // page_size).long())
    valid = valid & (pages >= 0)
    slots = pages * page_size + (safe % page_size)
    return torch.where(valid, slots, torch.full_like(slots, -1)).to(torch.int32)


class TestSailTopKMap(CustomTestCase):
    def test_multi_shape_dynamic_width_and_negative_pages(self):
        device = _device()
        torch.manual_seed(2026)
        cases = [
            (8, 512, 16, 1),
            (16, 2048, 32, 16),
            (32, 2048, 64, 64),
            (160, 2048, 2048, 64),
            (160, 2048, 512, 64),  # narrower page_columns reusing same compiled kernel
        ]
        for rows, topk, num_pages, page_size in cases:
            with self.subTest(
                rows=rows, topk=topk, num_pages=num_pages, page_size=page_size
            ):
                max_pos = num_pages * page_size
                logical = torch.randint(
                    -8, max_pos + 16, (rows, topk), dtype=torch.int32, device=device
                )
                page_table = torch.randint(
                    -4, 4096, (rows, num_pages), dtype=torch.int32, device=device
                )
                # Inject explicit unallocated (-1) pages to pin negative-page sanitization.
                page_table[:, 0] = -1
                ref = _ref_map(logical, page_table, page_size)
                got_triton = map_logical_topk_to_physical_triton(
                    logical, page_table, page_size
                )
                got_dispatch = map_logical_topk_to_physical(
                    logical, page_table, page_size
                )
                self.assertTrue(torch.equal(got_triton, ref))
                self.assertTrue(torch.equal(got_dispatch, ref))

    def test_non_contiguous_strided_inputs_and_empty_batch(self):
        device = _device()
        torch.manual_seed(99)
        rows, topk, num_pages, page_size = 24, 2048, 128, 64
        max_pos = num_pages * page_size
        logical_base = torch.randint(
            -4, max_pos + 8, (rows, topk + 32), dtype=torch.int32, device=device
        )
        pt_base = torch.randint(
            -2, 2048, (rows, num_pages + 16), dtype=torch.int32, device=device
        )
        logical = logical_base[:, :topk]
        # Broadcast-expanded page table (row stride 0 for shared request rows).
        req_pt = pt_base[:6, :num_pages]
        expanded_pt = (
            req_pt.unsqueeze(1).expand(6, 4, num_pages).reshape(rows, num_pages)
        )

        ref = _ref_map(logical, expanded_pt, page_size)
        got = map_logical_topk_to_physical_triton(logical, expanded_pt, page_size)
        self.assertTrue(torch.equal(got, ref))

        empty_out = map_logical_topk_to_physical_triton(
            logical[:0], expanded_pt[:0], page_size
        )
        self.assertEqual(empty_out.shape, (0, topk))
        self.assertEqual(empty_out.dtype, torch.int32)

    def test_graph_capture_and_replay(self):
        device = _device()
        torch.manual_seed(7)
        rows, topk, num_pages, page_size = 160, 2048, 256, 64
        max_pos = num_pages * page_size
        logical = torch.randint(
            -2, max_pos + 4, (rows, topk), dtype=torch.int32, device=device
        )
        page_table = torch.randint(
            -2, 8192, (rows, num_pages), dtype=torch.int32, device=device
        )

        # Warmup before capture.
        _ = map_logical_topk_to_physical_triton(logical, page_table, page_size)
        torch.accelerator.synchronize()

        dev_mod = torch.get_device_module(device)
        graph_cls = next(
            (getattr(dev_mod, n) for n in dir(dev_mod) if n.endswith("Graph")), None
        )
        if graph_cls is None or not hasattr(dev_mod, "graph"):
            self.skipTest("Device graph capture API unavailable")

        graph = graph_cls()
        with dev_mod.graph(graph):
            captured_out = map_logical_topk_to_physical_triton(
                logical, page_table, page_size
            )

        for seed in (11, 22):
            torch.manual_seed(seed)
            fresh_logical = torch.randint(
                -5, max_pos + 10, (rows, topk), dtype=torch.int32, device=device
            )
            fresh_pt = torch.randint(
                -2, 8192, (rows, num_pages), dtype=torch.int32, device=device
            )
            logical.copy_(fresh_logical)
            page_table.copy_(fresh_pt)
            graph.replay()
            torch.accelerator.synchronize()
            ref = _ref_map(fresh_logical, fresh_pt, page_size)
            self.assertTrue(torch.equal(captured_out, ref))


if __name__ == "__main__":
    unittest.main()
