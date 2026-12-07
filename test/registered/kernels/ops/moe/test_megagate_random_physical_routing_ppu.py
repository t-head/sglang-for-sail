import unittest

import torch

from sglang.kernels.ops.moe.mega_gate import bf16_mega_gate
from sglang.srt.utils import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=15, suite="extra-test-1-gpu-ppu")


@unittest.skipUnless(is_sail(), "requires PPU")
class TestMegaGatePhysicalRouting(CustomTestCase):
    def test_mega_gate_random_physical_ids_after_graph_replay(self):
        rows, hidden, logical, physical, k = 64, 5120, 384, 448, 6
        x = torch.zeros((rows, hidden), device="cuda", dtype=torch.bfloat16)
        gate = torch.zeros((logical, hidden), device="cuda", dtype=torch.bfloat16)
        mapping = torch.full((logical, 2), -1, device="cuda", dtype=torch.int32)
        mapping[:, 0] = torch.arange(logical, device="cuda", dtype=torch.int32)
        mapping[: physical - logical, 1] = torch.arange(
            logical, physical, device="cuda", dtype=torch.int32
        )
        count = torch.ones(logical, device="cuda", dtype=torch.int32)
        count[: physical - logical] = 2
        row_ids = torch.arange(rows, device="cuda", dtype=torch.int32)
        valid_rows = torch.tensor(rows, device="cuda", dtype=torch.int32)
        ids = torch.empty((rows, k), device="cuda", dtype=torch.int64)
        weights = torch.empty_like(ids, dtype=torch.float32)

        def run(rank):
            valid = row_ids < valid_rows
            bf16_mega_gate(
                x,
                gate,
                k,
                routed_scaling_factor=1.0,
                ep_rank=rank,
                valid_token_mask=valid,
                to_physical_map=mapping,
                logical_count=count,
                out=(ids, weights),
                force_random=valid,
            )

        rank = 7
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run(rank)
            full_ids, full_weights = ids.clone(), weights.clone()
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                run(rank)
        self.assertTrue(torch.all((0 <= full_ids) & (full_ids < physical)))
        self.assertTrue(torch.any(full_ids >= logical))
        self.assertTrue(torch.all(full_ids.sort(dim=-1).values.diff(dim=-1) != 0))
        self.assertTrue(torch.all((0 < full_weights) & (full_weights <= 1)))
        for valid in (rows, 17, 0, rows):
            valid_rows.fill_(valid)
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(ids[:valid], full_ids[:valid])
            torch.testing.assert_close(weights[:valid], full_weights[:valid])
            self.assertTrue(torch.all(ids[valid:] == -1))
            self.assertTrue(torch.all(weights[valid:] == 0))


if __name__ == "__main__":
    unittest.main()
