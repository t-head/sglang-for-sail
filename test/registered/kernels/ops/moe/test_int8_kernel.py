import itertools
import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.quantization.int8_kernel import (
    per_token_group_quant_int8,
    per_token_quant_int8,
)
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_moe
from sglang.srt.layers.moe.topk import TopKConfig, select_experts
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=14, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd")


def native_w8a8_per_token_matmul(A, B, As, Bs, output_dtype=torch.float16):
    """Matrix multiplication function that supports per-token input quantization and per-column weight quantization"""
    A = A.to(torch.float32)
    B = B.to(torch.float32)

    assert A.shape[-1] == B.shape[-1], "Dimension mismatch"
    assert B.ndim == 2 and B.is_contiguous(), "B must be a 2D contiguous tensor"

    # Reshape input
    M = A.numel() // A.shape[-1]
    B = B.t()  # Transpose weight matrix
    N, K = B.shape
    origin_C_shape = A.shape[:-1] + (K,)
    A = A.reshape(M, N)

    # As is per-token [M, 1], Bs is per-column [1, K]
    C = torch.matmul(A, B)  # [M, K]
    C = As * C * Bs.view(1, -1)  # Broadcast per-column scale

    return C.reshape(origin_C_shape).to(output_dtype)


def torch_w8a8_per_column_moe(a, w1, w2, w1_s, w2_s, score, topk):
    """This function performs fused moe with per-column int8 quantization using native torch."""

    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))

    B, D = a.shape
    # Perform per-token quantization
    a_q, a_s = per_token_quant_int8(a)
    # Repeat tokens to match topk
    a_q = a_q.view(B, -1, D).repeat(1, topk, 1).reshape(-1, D)
    # Also repeat the scale
    a_s = a_s.view(B, -1, 1).repeat(1, topk, 1).reshape(-1, 1)  # [B*topk, 1]

    out = torch.zeros(B * topk, w2.shape[1], dtype=a.dtype, device=a.device)

    # Calculate routing
    score = torch.softmax(score, dim=-1, dtype=torch.float32)
    topk_weight, topk_ids = torch.topk(score, topk)
    topk_weight = topk_weight.view(-1)
    topk_ids = topk_ids.view(-1)
    # Process each expert
    for i in range(w1.shape[0]):
        mask = topk_ids == i
        if mask.sum():
            # First MLP layer: note that a_s is now per-token
            inter_out = native_w8a8_per_token_matmul(
                a_q[mask], w1[i], a_s[mask], w1_s[i], output_dtype=a.dtype
            )
            # Activation function
            act_out = SiluAndMul().forward_native(inter_out)
            # Quantize activation output with per-token
            act_out_q, act_out_s = per_token_quant_int8(act_out)

            # Second MLP layer
            out[mask] = native_w8a8_per_token_matmul(
                act_out_q, w2[i], act_out_s, w2_s[i], output_dtype=a.dtype
            )
    # Apply routing weights and sum
    return (
        out.view(B, -1, w2.shape[1]) * topk_weight.view(B, -1, 1).to(out.dtype)
    ).sum(dim=1)


class TestW8A8Int8FusedMoE(CustomTestCase):
    DTYPES = [torch.half, torch.bfloat16]
    M = [1, 33]
    N = [128, 1024]
    K = [256, 4096]
    E = [8]
    TOP_KS = [2, 6]
    BLOCK_SIZE = [[64, 64], [64, 128], [128, 64], [128, 128]]
    BLOCK_SIZE = [[128, 128]]
    SEEDS = [0]

    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA is not available")
        torch.set_default_device("cuda")

    def _w8a8_int8_fused_moe(self, M, N, K, E, topk, block_size, dtype, seed):
        torch.manual_seed(seed)
        # Initialize int8 quantization parameters
        factor_for_scale = 1e-2
        int8_max = 127
        int8_min = -128

        # Input tensor
        # M * K
        a = torch.randn((M, K), dtype=dtype) / 10

        # Generate int8 weights
        w1_fp32 = (torch.rand((E, 2 * N, K), dtype=torch.float32) - 0.5) * 2
        w1 = (w1_fp32 * int8_max).clamp(min=int8_min, max=int8_max).to(torch.int8)

        w2_fp32 = (torch.rand((E, K, N), dtype=torch.float32) - 0.5) * 2
        w2 = (w2_fp32 * int8_max).clamp(min=int8_min, max=int8_max).to(torch.int8)

        # Generate scale for each column (per-column quantization)
        w1_s = torch.rand(E, 2 * N, device=w1_fp32.device) * factor_for_scale
        w2_s = torch.rand(E, K, device=w2_fp32.device) * factor_for_scale
        score = torch.randn((M, E), dtype=dtype)

        with torch.inference_mode():
            ref_out = torch_w8a8_per_column_moe(a, w1, w2, w1_s, w2_s, score, topk)
            topk_output = select_experts(
                hidden_states=a,
                router_logits=score,
                topk_config=TopKConfig(top_k=topk, renormalize=False),
            )
            out = fused_moe(
                a,
                w1,
                w2,
                topk_output,
                use_fp8_w8a8=False,  # Not using fp8
                use_int8_w8a16=False,  # Not using int8-w8a16
                use_int8_w8a8=True,  # Using int8-w8a8
                per_channel_quant=True,
                w1_scale=w1_s,
                w2_scale=w2_s,
                block_shape=None,  # Not using block quantization
            )

        # Check results
        self.assertTrue(
            torch.mean(torch.abs(out.to(torch.float32) - ref_out.to(torch.float32)))
            / torch.mean(torch.abs(ref_out.to(torch.float32)))
            < 0.05
        )

    def test_w8a8_int8_fused_moe(self):
        for params in itertools.product(
            self.M,
            self.N,
            self.K,
            self.E,
            self.TOP_KS,
            self.BLOCK_SIZE,
            self.DTYPES,
            self.SEEDS,
        ):
            with self.subTest(
                M=params[0],
                N=params[1],
                K=params[2],
                E=params[3],
                topk=params[4],
                block_size=params[5],
                dtype=params[6],
                seed=params[7],
            ):
                self._w8a8_int8_fused_moe(*params)


@unittest.skipUnless(torch.cuda.is_available(), "requires a CUDA device")
class TestInt8QuantLargeInputOffsets(CustomTestCase):
    """Row offsets of the int8 quant kernels must not wrap at 2^31 elements."""

    ROWS = 83890
    COLS = 25600  # ROWS * COLS is just past 2^31 elements (fp16: 4.3 GB)

    @classmethod
    def setUpClass(cls):
        assert cls.ROWS * cls.COLS > 2**31
        free_bytes, _ = torch.cuda.mem_get_info()
        if free_bytes < 10 * 2**30:
            raise unittest.SkipTest("needs about 10 GB of free GPU memory")
        # Row r holds the constant value r % 100 + 1, so the per-row scale is
        # value / 127 and a row far past 2^31 elements must quantize exactly like
        # the early row with the same value, whatever the rounding of the kernel.
        cls.values = (torch.arange(cls.ROWS, device="cuda") % 100 + 1).half()
        cls.x = cls.values[:, None].expand(cls.ROWS, cls.COLS).contiguous()
        cls.expected_scales = cls.values.float() / 127
        tail = torch.arange(cls.ROWS - 16, cls.ROWS, device="cuda")
        cls.tail_rows, cls.twin_rows = tail, tail % 100

    @classmethod
    def tearDownClass(cls):
        for name in ("x", "values", "expected_scales", "tail_rows", "twin_rows"):
            if hasattr(cls, name):
                delattr(cls, name)
        torch.cuda.empty_cache()

    def _check_tail_matches_twin_rows(self, x_q, scales):
        torch.testing.assert_close(scales.view(-1), self.expected_scales)
        # Rows r and r % 100 hold the same value; the last rows sit past 2^31
        # elements, the twin rows well before it.
        self.assertTrue(bool((x_q[self.tail_rows] == x_q[self.twin_rows]).all()))

    def test_per_token_quant_int8(self):
        x_q, scales = per_token_quant_int8(self.x)
        self._check_tail_matches_twin_rows(x_q, scales)

    def test_per_token_group_quant_int8(self):
        x_q, scales = per_token_group_quant_int8(self.x, group_size=self.COLS)
        self._check_tail_matches_twin_rows(x_q, scales)


class TestSm80Int8MegaMoeKernel(CustomTestCase):
    """INT8 routed output and graph replay, including remote and empty EP ranks."""

    @classmethod
    def setUpClass(cls):
        import os
        import socket

        import torch.distributed as dist

        from sglang.srt.utils.device import is_sail

        if not is_sail() or not torch.cuda.is_available():
            raise unittest.SkipTest("requires PPU SM80 and INT8 DeepGEMM")
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
        if torch.cuda.get_device_capability() != (8, 0):
            raise unittest.SkipTest("requires PPU SM80")
        cls.owns_group = not dist.is_initialized()
        if cls.owns_group:
            if "RANK" in os.environ:
                dist.init_process_group("nccl")
            else:
                with socket.socket() as sock:
                    sock.bind(("127.0.0.1", 0))
                    port = sock.getsockname()[1]
                dist.init_process_group(
                    "nccl", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1
                )
        cls.group = dist.group.WORLD

    @classmethod
    def tearDownClass(cls):
        import torch.distributed as dist

        from sglang.srt.layers.moe import mega_moe

        if not hasattr(cls, "owns_group"):
            # setUpClass did not complete; skip cleanup.
            return
        torch.cuda.synchronize()
        for buf in mega_moe._MEGA_MOE_SYMM_BUFFER.values():
            buf.destroy()
        mega_moe._MEGA_MOE_SYMM_BUFFER.clear()
        if cls.owns_group:
            dist.destroy_process_group()

    @staticmethod
    def _reference(x, w1, w2, s1, s2, ids, weights, limit):
        device = x.device
        x, w1, w2, s1, s2, ids, weights = (
            tensor.cpu() for tensor in (x, w1, w2, s1, s2, ids, weights)
        )

        def quantize(rows, *, nearest_even=False):
            rows = rows.float()
            scales = rows.abs().amax(-1, keepdim=True).clamp_min(1e-10) / 127
            scaled = rows / scales
            quantized = scaled.round() if nearest_even else scaled.trunc()
            return quantized.clamp(-128, 127), scales

        # Input conversion rounds to nearest-even; activated BF16 scratch truncates.
        xq, xs = quantize(x, nearest_even=True)
        output = torch.zeros_like(x, dtype=torch.float32)
        for expert in range(w1.shape[0]):
            token, slot = torch.where(ids == expert)
            if token.numel() == 0:
                continue
            gate, up = (
                (xq[token] @ w1[expert].float().T) * xs[token] * s1[expert]
            ).chunk(2, -1)
            if limit is not None:
                gate = gate.clamp(max=limit)
                up = up.clamp(-limit, limit)
            act = (torch.nn.functional.silu(gate) * up).bfloat16()
            aq, a_scale = quantize(act)
            expert_output = (
                (aq @ w2[expert].float().T) * a_scale * s2[expert]
            ).bfloat16()
            output.index_add_(
                0, token, expert_output.float() * weights[token, slot, None]
            )
        return output.bfloat16().to(device)

    def test_full_glm53_int8_geometry(self):
        """Full GLM-5.3 checkpoint geometry: H6144/I2048/E256/topk8."""
        self._exercise_geometry(256, 6144, 2048, 8)

    def test_full_glm53_flash_int8_geometry(self):
        """Full GLM-5.3-Flash checkpoint geometry: H4096/I2048/E288/topk8."""
        self._exercise_geometry(288, 4096, 2048, 8)

    def test_full_glm53_flash_int8_geometry_clamped(self):
        """GLM-5.3-Flash clamps SiLU with swiglu_limit=10.0."""
        self._exercise_geometry(288, 4096, 2048, 8, limit=10.0)

    def _exercise_geometry(
        self, experts_count, hidden, intermediate, topk, *, limit=None
    ):
        from sglang.srt.environ import envs
        from sglang.srt.layers.moe import mega_moe
        from sglang.srt.layers.moe.mega_moe_sm80 import (
            build_sm80_mega_moe_experts_weights,
        )
        from sglang.srt.runtime_context import get_parallel

        rank, world = self.group.rank(), self.group.size()
        torch.manual_seed(42)
        w1 = torch.randint(
            -32,
            32,
            (experts_count, 2 * intermediate, hidden),
            device="cuda",
            dtype=torch.int8,
        )
        w2 = torch.randint(
            -32,
            32,
            (experts_count, hidden, intermediate),
            device="cuda",
            dtype=torch.int8,
        )
        s1 = torch.full((experts_count, 2 * intermediate), 0.007, device="cuda")
        s2 = torch.full((experts_count, hidden), 0.009, device="cuda")
        local = slice(
            rank * experts_count // world, (rank + 1) * experts_count // world
        )
        experts = torch.nn.Module()
        experts.num_experts = experts_count
        experts._mega_moe_weights_built = False
        experts._mega_moe_nvfp4 = False
        experts._mega_moe_w4a4 = False
        for name, value in (
            ("w13_weight", w1[local].clone()),
            ("w2_weight", w2[local].clone()),
            ("w13_weight_scale", s1[local, :, None].clone()),
            ("w2_weight_scale", s2[local, :, None].clone()),
        ):
            experts.register_parameter(
                name, torch.nn.Parameter(value, requires_grad=False)
            )
        build_sm80_mega_moe_experts_weights(experts)
        with (
            get_parallel().override(
                moe_ep_group=SimpleNamespace(device_group=self.group)
            ),
            envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(64),
        ):
            for rows in (1, 9, 0 if rank == 0 else 7):
                with self.subTest(rows=rows, limit=limit):
                    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
                    ids = (
                        torch.arange(rows * topk, device="cuda").reshape(rows, topk)
                        + (rank + 1) * experts_count // world
                        - topk // 2
                    ) % experts_count
                    weights = torch.full((rows, topk), 1 / topk, device="cuda")
                    reference = self._reference(
                        x, w1, w2, s1, s2, ids, weights * 2.5, limit
                    )

                    def run():
                        return mega_moe.run_mega_routed_experts(
                            experts,
                            x,
                            ids,
                            weights,
                            hidden_size=hidden,
                            intermediate_size=intermediate,
                            top_k=topk,
                            num_tokens=rows,
                            routed_scaling_factor=2.5,
                            activation_clamp=limit,
                        )

                    for _ in range(3):
                        actual = run()
                    torch.cuda.synchronize()
                    if rows:
                        relative_error = (
                            actual.float() - reference.float()
                        ).abs().mean() / reference.float().abs().mean()
                        self.assertLess(relative_error.item(), 0.05)
                    self.assertEqual(actual.shape, (rows, hidden))
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        replay_output = run()
                    graph.replay()
                    torch.cuda.synchronize()
                    torch.testing.assert_close(replay_output, actual, rtol=0, atol=0)
                    del graph


if __name__ == "__main__":
    unittest.main(verbosity=2)
