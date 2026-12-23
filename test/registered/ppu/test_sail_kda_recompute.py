"""Check varlen KDA recomputation without serving-time autotuning."""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.utils import get_device_sm, is_sail
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time={"sm89": 10, "sm80": 1}, suite="extra-test-1-gpu-ppu")


@unittest.skipUnless(is_sail() and get_device_sm() == 89, "Requires SAIL SM89")
class TestSailKDARecompute(unittest.TestCase):
    def test_varlen_static_tile(self):
        from sglang.kernels.ops.attention.fla import kda

        # Identity blocks and zero log-gates give an exact reference,
        # including the short last block of each variable-length sequence.
        heads, width, block = 6, 128, 64
        lengths = [131, 3965]
        n = sum(lengths)
        cu = torch.tensor([0, lengths[0], n], dtype=torch.int64, device="cuda")
        k = torch.randn(1, n, heads, width, dtype=torch.bfloat16, device="cuda")
        v = torch.randn_like(k)
        beta = torch.full((1, n, heads), 0.5, device="cuda")
        gate = torch.zeros_like(k, dtype=torch.float32)
        rows = torch.cat([torch.arange(t) % block for t in lengths])
        matrix = torch.eye(block, dtype=k.dtype)[rows].to(k.device)
        matrix = matrix[None, :, None, :].expand(1, n, heads, block).contiguous()
        with patch.object(kda, "recompute_w_u_fwd_kernel", None):
            self.assertTrue(
                kda.precompile_k3_recompute_w_u_kernel(
                    num_heads=heads, dtype=k.dtype, device=k.device
                )
            )
            w, u, kg = kda.recompute_w_u_fwd(k, v, beta, matrix, gate, cu)
        for actual, expected in ((w, k * 0.5), (u, v * 0.5), (kg, k)):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_large_varlen_solve_needs_no_runtime_tuning(self):
        import triton

        from sglang.kernels.ops.attention.fla import kda

        heads, width, n = 6, 128, 4096
        self.assertTrue(
            kda.precompile_k3_recompute_w_u_kernel(
                num_heads=heads, dtype=torch.bfloat16, device=torch.device("cuda")
            )
        )
        x = torch.zeros(1, n, heads, width, device="cuda", dtype=torch.bfloat16)
        v = torch.randn_like(x)
        beta = torch.full(x.shape[:-1], 0.5, device="cuda", dtype=torch.float32)
        with patch.object(
            triton.runtime.driver.active,
            "get_empty_cache_for_benchmark",
            side_effect=AssertionError("Unexpected KDA autotuning during prefill"),
        ):
            w, u, _, kg, _, _ = kda.chunk_kda_fwd_intra(
                q=x,
                k=x,
                v=v,
                gk=torch.zeros_like(x, dtype=torch.float32),
                beta=beta,
                scale=width**-0.5,
                cu_seqlens=torch.tensor([0, 131, n], dtype=torch.int32, device="cuda"),
                safe_gate=True,
                fuse_diagonal=False,
                fuse_recompute=False,
            )
        for actual, expected in ((w, x), (u, v * 0.5), (kg, x)):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
