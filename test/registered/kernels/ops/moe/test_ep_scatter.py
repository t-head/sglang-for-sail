"""Regression tests for scatter prefix offsets and padded expert indices."""

import unittest

import torch
import triton

from sglang.kernels.ops.moe.ep_moe_kernels import (
    _fwd_kernel_ep_scatter_1,
    _fwd_kernel_ep_scatter_1_sail,
    ep_gather,
    ep_scatter,
    ep_scatter_sail,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")


@unittest.skipUnless(torch.cuda.is_available(), "ep_scatter needs CUDA")
class TestEpScatter(CustomTestCase):
    def _check_prefix(
        self,
        counts,
        padded,
        block_e,
        num_warps,
        use_graph=False,
        fill_block_m=None,
        kernel=_fwd_kernel_ep_scatter_1,
    ):
        starts = padded.cumsum(0) - padded
        total = padded.sum().item()
        # Build an independent reference for live rows and alignment/slack rows.
        expected = torch.full((total,), -1, dtype=torch.int32)
        for expert, (start, valid) in enumerate(zip(starts.tolist(), counts.tolist())):
            expected[start : start + valid] = expert

        counts_gpu, padded_gpu = counts.cuda(), padded.cuda()
        guard, poison = 128, 0x3F3F3F3F
        prefix_storage = torch.empty(
            counts.numel() + 2 * guard, device="cuda", dtype=torch.int32
        )
        index_storage = torch.empty(total + 2 * guard, device="cuda", dtype=torch.int32)

        def launch():
            # Poison the offsets every iteration, including inside graph replay.
            prefix_storage.fill_(poison)
            index_storage.fill_(poison)
            extra = {} if fill_block_m is None else {"FILL_BLOCK_M": fill_block_m}
            kernel[(counts.numel(),)](
                padded_gpu,
                counts_gpu,
                prefix_storage[guard:-guard],
                index_storage[guard:-guard],
                num_experts=counts.numel(),
                BLOCK_E=block_e,
                BLOCK_EXPERT_NUM=triton.next_power_of_2(counts.numel()),
                num_warps=num_warps,
                **extra,
            )

        launch()
        if use_graph:
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                launch()
            run = graph.replay
        else:
            run = launch

        expected_prefix = torch.cat(
            [torch.full((guard,), poison), starts, torch.full((guard,), poison)]
        ).to(torch.int32)
        expected_indices = torch.cat(
            [torch.full((guard,), poison), expected, torch.full((guard,), poison)]
        ).to(torch.int32)
        for _ in range(10):
            run()
            torch.testing.assert_close(prefix_storage.cpu(), expected_prefix)
            torch.testing.assert_close(index_storage.cpu(), expected_indices)

    def test_prefix_and_padding(self):
        for experts in (1, 4, 64, 256, 288, 289):
            generator = torch.Generator().manual_seed(experts)
            cases = (
                torch.zeros(experts, dtype=torch.int32),
                torch.ones(experts, dtype=torch.int32),
                torch.randint(
                    0, 258, (experts,), generator=generator, dtype=torch.int32
                ),
            )
            for block_e in (64, 128):
                for num_warps in (4, 8):
                    for counts in cases:
                        with self.subTest(
                            experts=experts,
                            block_e=block_e,
                            num_warps=num_warps,
                            all_zero=not counts.any().item(),
                        ):
                            padded = triton.cdiv(counts, block_e) * block_e
                            self._check_prefix(counts, padded, block_e, num_warps)
                            # The compact layout puts graph-static slack in the
                            # last expert, even if that expert has no live rows.
                            padded = padded.clone()
                            padded[-1] += 2 * block_e
                            self._check_prefix(counts, padded, block_e, num_warps)

    def test_prefix_tile_boundaries(self):
        for block_e in (64, 128):
            counts = torch.tensor(
                [0, 1, block_e - 1, block_e, block_e + 1], dtype=torch.int32
            )
            padded = triton.cdiv(counts, block_e) * block_e
            with self.subTest(block_e=block_e):
                self._check_prefix(counts, padded, block_e, num_warps=8)

    def test_nopad_vectorized_fill_boundaries(self):
        # Segment lengths around FILL_BLOCK_M=64/128 boundaries under BLOCK_E=1,
        # plus valid < padded slack to verify per-segment tail masking and -1 fill.
        seg_lens = [0, 1, 63, 64, 65, 127, 128, 129, 255, 256, 257]
        padded_exact = torch.tensor(seg_lens, dtype=torch.int32)
        valid_partial = torch.tensor(
            [0, 0, 31, 64, 64, 63, 100, 128, 254, 128, 200], dtype=torch.int32
        )
        for kernel in (_fwd_kernel_ep_scatter_1, _fwd_kernel_ep_scatter_1_sail):
            for fill_block_m in (64, 128):
                for num_warps in (4, 8):
                    with self.subTest(
                        kernel=kernel.__name__,
                        fill_block_m=fill_block_m,
                        num_warps=num_warps,
                        mode="exact",
                    ):
                        self._check_prefix(
                            padded_exact,
                            padded_exact,
                            block_e=1,
                            num_warps=num_warps,
                            fill_block_m=fill_block_m,
                            kernel=kernel,
                        )
                    with self.subTest(
                        kernel=kernel.__name__,
                        fill_block_m=fill_block_m,
                        num_warps=num_warps,
                        mode="valid_lt_padded",
                    ):
                        self._check_prefix(
                            valid_partial,
                            padded_exact,
                            block_e=1,
                            num_warps=num_warps,
                            fill_block_m=fill_block_m,
                            kernel=kernel,
                        )

    def test_scatter_sail_and_gather_nopad(self):
        experts, num_tokens, topk, hidden = 256, 256, 8, 256
        total = num_tokens * topk
        counts = torch.zeros(experts, dtype=torch.int32)
        counts[0] = int(total * 0.9)
        rest = total - counts[0].item()
        counts[1:] = rest // (experts - 1)
        counts[1 : 1 + (rest % (experts - 1))] += 1
        ids = torch.repeat_interleave(
            torch.arange(experts, dtype=torch.int32), counts.to(torch.int64)
        )
        perm = torch.randperm(total, generator=torch.Generator().manual_seed(0))
        routes = ids[perm].reshape(num_tokens, topk).contiguous().cuda()
        x = torch.randn((num_tokens, hidden), device="cuda", dtype=torch.bfloat16)
        weights = torch.softmax(
            torch.randn((num_tokens, topk), device="cuda", dtype=torch.float32), dim=-1
        )
        counts_gpu = counts.cuda()
        starts = (counts.cumsum(0) - counts).to(torch.int32)
        expected_indices = torch.repeat_interleave(
            torch.arange(experts, dtype=torch.int32), counts.to(torch.int64)
        )

        prefix = torch.full((experts,), 0x3F3F3F3F, device="cuda", dtype=torch.int32)
        output = torch.empty((total, hidden), device="cuda", dtype=torch.bfloat16)
        m_indices = torch.full((total,), 0x3F3F3F3F, device="cuda", dtype=torch.int32)
        output_index = torch.empty((num_tokens, topk), device="cuda", dtype=torch.int32)
        ep_scatter_sail(
            recv_x=x,
            recv_topk=routes,
            num_recv_tokens_per_expert=counts_gpu,
            expert_start_loc=prefix,
            output_tensor=output,
            m_indices=m_indices,
            output_index=output_index,
            recv_x_scale=None,
            output_tensor_scale=None,
            BLOCK_E=1,
            BLOCK_D=128,
            num_valid_tokens_per_expert=counts_gpu,
        )
        self.assertTrue(torch.equal(m_indices.cpu(), expected_indices))
        self.assertTrue(torch.equal(prefix.cpu(), (starts + counts).to(torch.int32)))

        gathered = torch.empty_like(x)
        ep_gather(output, routes, weights, output_index, gathered)
        ref = x * weights.sum(dim=-1, keepdim=True).to(x.dtype)
        torch.testing.assert_close(gathered.float(), ref.float(), rtol=1e-2, atol=1e-2)

    def test_prefix_cuda_graph(self):
        block_e = 128
        counts = torch.arange(289, dtype=torch.int32) % 17
        padded = triton.cdiv(counts, block_e) * block_e
        padded[-1] += block_e
        self._check_prefix(counts, padded, block_e, num_warps=8, use_graph=True)

    def test_scatter_consumes_prefix(self):
        # Exercise experts across warp boundaries and non-power-of-two counts.
        experts, hidden, block_e = 289, 128, 128
        routes = torch.tensor(
            [[0, 32, 288], [31, 64, -1], [63, 256, 288], [255, 289, -1]],
            dtype=torch.int64,
        )
        valid_routes = routes[(routes >= 0) & (routes < experts)]
        counts = torch.bincount(valid_routes, minlength=experts).to(torch.int32)
        padded = triton.cdiv(counts, block_e) * block_e
        padded[-1] += block_e
        starts = padded.cumsum(0) - padded
        total = padded.sum().item()
        for dtype in (torch.bfloat16, torch.float8_e4m3fn):
            with self.subTest(dtype=dtype):
                x = torch.arange(routes.shape[0] * hidden).reshape(-1, hidden) % 16
                x = x.to(device="cuda", dtype=dtype)
                scales = torch.arange(1, routes.shape[0] + 1, device="cuda").float()
                scales = scales[:, None]
                output = torch.empty((total, hidden), device="cuda", dtype=dtype)
                output_scales = torch.empty((total, 1), device="cuda")
                indices = torch.empty(total, device="cuda", dtype=torch.int32)
                output_index = torch.empty_like(
                    routes, device="cuda", dtype=torch.int32
                )
                prefix = torch.full(
                    (experts,), 0x3F3F3F3F, device="cuda", dtype=torch.int32
                )
                ep_scatter(
                    x,
                    scales if dtype == torch.float8_e4m3fn else None,
                    routes.cuda(),
                    padded.cuda(),
                    counts.cuda(),
                    prefix,
                    output,
                    output_scales,
                    indices,
                    output_index,
                    expert_alignment=block_e,
                )
                destinations = output_index.cpu()
                # The second kernel advances the prefix entries as row cursors.
                torch.testing.assert_close(
                    prefix.cpu(), (starts + counts).to(torch.int32)
                )
                seen = set()
                for token, row in enumerate(routes.tolist()):
                    for slot, expert in enumerate(row):
                        dest = destinations[token, slot].item()
                        if not 0 <= expert < experts:
                            self.assertEqual(dest, -1)
                            continue
                        start = starts[expert].item()
                        self.assertTrue(start <= dest < start + counts[expert].item())
                        self.assertNotIn(dest, seen)
                        seen.add(dest)
                        self.assertEqual(indices[dest].item(), expert)
                        torch.testing.assert_close(
                            output[dest].float(), x[token].float()
                        )
                        if dtype == torch.float8_e4m3fn:
                            torch.testing.assert_close(
                                output_scales[dest], scales[token]
                            )


if __name__ == "__main__":
    unittest.main()
