"""Verify page-table load reuse with fresh row owners on each replay."""

import unittest

import torch

from sglang.kernels.jit.utils.common import is_sail_runtime
from sglang.kernels.ops.attention.dsv4.attn_metadata_kernels import (
    build_page_table_positions_small,
)
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=30, suite="extra-test-1-gpu-ppu")


class TestDSV41VerifyPageTableReuse(CustomTestCase):
    def setUp(self):
        super().setUp()
        if not is_sail_runtime():
            self.skipTest("Requires PPU")

    def test_changed_owners_and_physical_pages(self):
        for requests, page_size, pages in ((64, 32, 4104), (8, 64, 2052)):
            with self.subTest(requests=requests, page_size=page_size):
                rows = requests * 4
                rows_ids = torch.arange(rows, device="cuda", dtype=torch.int64)
                arena = torch.empty(
                    (requests + 7, pages * page_size + 32),
                    dtype=torch.int32,
                    device="cuda",
                )
                physical = arena[:, : pages * page_size : page_size]
                lengths = torch.empty((rows,), dtype=torch.int32, device="cuda")
                owners = torch.empty_like(rows_ids)

                def update(step):
                    if step == 0:
                        lookup = rows_ids // 4
                    elif step == 1:
                        lookup = torch.where(
                            rows_ids % 7 == 3, rows_ids * 5, rows_ids // 4
                        )
                    else:
                        lookup = rows_ids
                    owners.copy_((lookup * 11 + step) % (requests + 7))
                    physical.random_(-page_size, 50000)
                    lengths.copy_((rows_ids + step * 67) % 513)

                def run(reuse):
                    return build_page_table_positions_small(
                        req_to_token=arena,
                        req_pool_indices_repeated=owners,
                        seq_lens_casual=lengths,
                        max_seq_len=pages * page_size - 3,
                        page_size=page_size,
                        swa_window=128,
                        reuse_request_pages=reuse,
                    )

                update(0)
                run(True)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    result = run(True)
                for step in (0, 1, 2, 0):
                    update(step)
                    graph.replay()
                    expected = run(False)
                    for field in (
                        "seq_lens_casual",
                        "positions_casual",
                        "page_table",
                        "swa_topk_lengths",
                    ):
                        self.assertTrue(
                            torch.equal(
                                getattr(result, field), getattr(expected, field)
                            ),
                            (step, field),
                        )


if __name__ == "__main__":
    unittest.main()
