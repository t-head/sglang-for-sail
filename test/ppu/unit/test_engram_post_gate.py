import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.embeddings.engram_gate import (
    can_fuse_second_engram_post_gate,
    fused_engram_gate,
    fused_engram_post_gate,
)
from sglang.kernels.ops.layernorm.mhc import mhc_post
from sglang.srt.utils.device import get_device_sm, is_sail


@unittest.skipUnless(is_sail() and get_device_sm() == 89, "requires SAIL SM89")
class TestSecondEngramPostGate(unittest.TestCase):
    @torch.inference_mode()
    def test_256_rows_with_shared_add_mask_and_replay(self):
        from sglang.kernels.ops.layernorm import mhc

        rows, hc, dim = 256, 4, 5120
        with torch.device("cuda"):
            x = torch.empty((rows, hc, dim), dtype=torch.bfloat16)
            y = torch.empty_like(x[:, 0], memory_format=torch.contiguous_format)
            shared = torch.empty_like(y)
            kv = torch.empty((rows, (hc + 1) * dim), dtype=x.dtype)
            qw = torch.ones((hc, dim), dtype=x.dtype)
            kw = torch.ones_like(qw)
            post, comb = torch.empty(rows, hc), torch.empty(rows, hc, hc)
            ids = torch.zeros(rows, dtype=torch.int32)
        self.assertTrue(can_fuse_second_engram_post_gate(x, y, shared, kv, qw, kw, ids))
        self.assertFalse(
            can_fuse_second_engram_post_gate(x, y, shared, kv, qw.float(), kw, ids)
        )
        self.assertFalse(
            can_fuse_second_engram_post_gate(x[:128], y[:128], shared, kv, qw, kw, ids)
        )

        def run():
            return fused_engram_post_gate(
                x, y, shared, post, comb, kv, qw, kw, 1e-6, 1e-6, ids, 1
            )

        def fill_halfway_case():
            x.zero_()
            y.fill_(1)
            shared.fill_(1 / 256)
            kv.zero_()
            post.fill_(1)
            comb.zero_()

        fill_halfway_case()
        self.assertTrue(torch.all(run() == 1).item())
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = run()

        with patch.object(mhc, "is_dsa_prefill_cp_interleave", return_value=False):
            for offset in (0, 1, 2):
                x.normal_(std=0.65)
                y.normal_(std=0.3)
                shared.normal_(std=0.2)
                kv.normal_(std=0.38)
                post.uniform_(0.1, 1.7)
                comb.uniform_(0.0, 0.5)
                ids.zero_()
                ids[offset::3] = 1
                graph.replay()
                residual = mhc_post(y + shared, x, post, comb)
                expected = fused_engram_gate(residual, kv, qw, kw, 1e-6, 1e-6, ids, 1)
                torch.testing.assert_close(out, expected, rtol=0, atol=0.015625)
                torch.testing.assert_close(
                    out[offset::3], residual[offset::3], rtol=0, atol=0.015625
                )
                relative_l2 = (
                    out.float() - expected.float()
                ).norm() / expected.float().norm()
                self.assertLess(relative_l2.item(), 5e-4)
