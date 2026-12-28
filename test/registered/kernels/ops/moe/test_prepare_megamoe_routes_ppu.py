# SPDX-License-Identifier: Apache-2.0
"""Numerical and CUDA graph-replay tests for PPU prepare_megamoe_routes."""

from __future__ import annotations

import unittest

import torch

from sglang.srt.utils import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=30, suite="extra-test-1-gpu-ppu")


@unittest.skipUnless(
    torch.cuda.is_available() and is_sail(),
    "prepare_megamoe_routes PPU test requires a SAIL device",
)
class TestPrepareMegaMoeRoutesPPU(CustomTestCase):
    def _reference(self, topk_ids, topk_weights, bound, scale):
        out_ids = topk_ids.to(torch.int64).clone()
        out_weights = topk_weights.to(torch.float32) * float(scale)
        if bound is not None:
            b = int(bound.item())
            if b < out_ids.shape[0]:
                out_ids[max(b, 0) :] = -1
        return out_ids, out_weights

    def test_ids_bounds_scaling_and_reused_outputs(self):
        from sglang.kernels.ops.moe.prepare_megamoe_routes import prepare_megamoe_routes

        for id_dtype in (torch.int32, torch.int64):
            for rows, k in ((0, 8), (1, 8), (17, 8), (64, 8)):
                ids = torch.randint(0, 128, (rows, k), dtype=id_dtype, device="cuda")
                weights = torch.randn((rows, k), dtype=torch.float32, device="cuda")
                for bound_val in (None, 0, rows // 2, rows):
                    for bound_dtype in (torch.int32, torch.int64):
                        bound = (
                            None
                            if bound_val is None
                            else torch.tensor(
                                bound_val, dtype=bound_dtype, device="cuda"
                            )
                        )
                        for scale in (1.0, 2.5):
                            with self.subTest(
                                id_dtype=id_dtype,
                                rows=rows,
                                bound=bound_val,
                                bound_dtype=bound_dtype,
                                scale=scale,
                            ):
                                out_ids, out_w = prepare_megamoe_routes(
                                    ids, weights, bound, routed_scaling_factor=scale
                                )
                                ref_ids, ref_w = self._reference(
                                    ids, weights, bound, scale
                                )
                                self.assertEqual(out_ids.dtype, torch.int64)
                                self.assertEqual(out_w.dtype, torch.float32)
                                self.assertTrue(torch.equal(out_ids, ref_ids))
                                torch.testing.assert_close(out_w, ref_w)

                                if rows > 0:
                                    buf_ids = torch.full_like(ref_ids, 999)
                                    buf_w = torch.full_like(ref_w, -999.0)
                                    r_ids, r_w = prepare_megamoe_routes(
                                        ids,
                                        weights,
                                        bound,
                                        routed_scaling_factor=scale,
                                        out_ids=buf_ids,
                                        out_weights=buf_w,
                                    )
                                    self.assertEqual(
                                        r_ids.data_ptr(), buf_ids.data_ptr()
                                    )
                                    self.assertEqual(r_w.data_ptr(), buf_w.data_ptr())
                                    self.assertTrue(torch.equal(r_ids, ref_ids))
                                    torch.testing.assert_close(r_w, ref_w)

    def test_cuda_graph_replay(self):
        from sglang.kernels.ops.moe.prepare_megamoe_routes import prepare_megamoe_routes

        ids = torch.randint(0, 128, (32, 8), dtype=torch.int32, device="cuda")
        weights = torch.randn((32, 8), dtype=torch.float32, device="cuda")
        bound = torch.tensor(12, dtype=torch.int32, device="cuda")
        out_ids = torch.empty((32, 8), dtype=torch.int64, device="cuda")
        out_w = torch.empty((32, 8), dtype=torch.float32, device="cuda")

        prepare_megamoe_routes(
            ids,
            weights,
            bound,
            routed_scaling_factor=2.0,
            out_ids=out_ids,
            out_weights=out_w,
        )
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            prepare_megamoe_routes(
                ids,
                weights,
                bound,
                routed_scaling_factor=2.0,
                out_ids=out_ids,
                out_weights=out_w,
            )
        bound.fill_(7)
        graph.replay()
        torch.cuda.synchronize()
        ref_ids, ref_w = self._reference(ids, weights, bound, 2.0)
        self.assertTrue(torch.equal(out_ids, ref_ids))
        torch.testing.assert_close(out_w, ref_w)


if __name__ == "__main__":
    unittest.main()
