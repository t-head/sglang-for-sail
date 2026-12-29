"""Check that fused index-Q preparation agrees with the split operator chain."""

import json
import math
import tempfile
import unittest
from pathlib import Path

import torch

from sglang.kernels.ops.attention.dsv4.fp4_indexer_rope import (
    index_q_rope_pack_weights,
)
from sglang.kernels.ops.quantization.fp4_indexer_quant import (
    quantize_fp4_indexer_tensor,
)
from sglang.srt.layers.attention.dsv4.dsv41_sparse import _rope_fq4
from sglang.srt.utils import get_device_sm, is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=160, suite="extra-test-1-gpu-ppu")


def make_index_q_inputs(rows, heads, max_pos, pos_dtype):
    q = torch.randn(rows, heads, 128, device="cuda", dtype=torch.bfloat16)
    weights = torch.randn(rows, heads, device="cuda", dtype=torch.bfloat16)
    angles = torch.randn(max_pos, 32, device="cuda")
    freqs = torch.polar(torch.ones_like(angles), angles)
    # Non-monotonic positions distinguish a table lookup from a row lookup.
    positions = torch.randint(max_pos, (rows,), device="cuda", dtype=pos_dtype)
    return q, freqs, positions, weights, 128**-0.5 * heads**-0.5


def run_split_index_q(
    q, freqs, positions, raw_weights, weight_scale, weights_dtype=torch.float32
):
    rotated = _rope_fq4(q, freqs[positions], 64)
    payload, scales = quantize_fp4_indexer_tensor(rotated.flatten(0, 1), rne=True)
    weights = raw_weights * weight_scale
    if weights_dtype == torch.float32:
        weights = weights.float()
    return payload, scales, weights


def run_fused_index_q(
    q, freqs, positions, raw_weights, weight_scale, weights_dtype=None
):
    return index_q_rope_pack_weights(
        q,
        torch.view_as_real(freqs).flatten(-2),
        positions,
        raw_weights,
        weight_scale,
        weights_dtype=weights_dtype,
    )


def _assert_bytes_equal(actual, expected, case):
    for name, got, ref in zip(("payload", "scales", "weights"), actual, expected):
        if got.shape != ref.shape or got.dtype != ref.dtype:
            raise AssertionError(f"{case}: {name} shape/dtype mismatch")
        # Byte views also catch signed-zero differences in the FP32 weights.
        a, b = got.contiguous().view(torch.uint8), ref.contiguous().view(torch.uint8)
        mismatches = int((a != b).sum().item())
        if mismatches:
            raise AssertionError(f"{case}: {name}: {mismatches} bytes differ")


def _check_weights_dtypes(args, case):
    # Both output dtypes must match the split chain, keep payload/scales
    # byte-identical, and store exactly the fp32 result rounded to bf16.
    fp32 = run_fused_index_q(*args)
    bf16 = run_fused_index_q(*args, weights_dtype=torch.bfloat16)
    _assert_bytes_equal(fp32, run_split_index_q(*args), f"{case}: fp32 weights")
    _assert_bytes_equal(
        bf16,
        (*fp32[:2], fp32[2].to(torch.bfloat16)),
        f"{case}: bf16 weights vs fp32 run",
    )
    _assert_bytes_equal(
        bf16,
        run_split_index_q(*args, weights_dtype=torch.bfloat16),
        f"{case}: bf16 weights vs split",
    )


def _check_launch_parity(args, ref_args, case):
    # The split chain's rope may itself reject padded or misaligned views, so
    # pin such launches against the aligned contiguous fused launch instead.
    for dtype in (torch.float32, torch.bfloat16):
        _assert_bytes_equal(
            run_fused_index_q(*args, weights_dtype=dtype),
            run_fused_index_q(*ref_args, weights_dtype=dtype),
            f"{case}: weights_dtype={dtype}",
        )


def _launched_kernel_names(fn):
    """The device kernel names ``fn`` launches, read from a chrome trace."""
    fn()  # warm up: JIT compile and cache
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        fn()
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "index-q-dispatch.json"
        prof.export_chrome_trace(str(trace))
        return [
            e["name"]
            for e in json.loads(trace.read_text())["traceEvents"]
            if e.get("cat") == "kernel"
        ]


def _check_boundaries(heads, tokens=7):
    # Fix each block's amax at 6, making its fake-quant scale exactly 1.
    # The other entries then exercise every E2M1 tie, both signs and signed zero.
    values = torch.tensor(
        [0.0, -0.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0],
        device="cuda",
    )
    # Immediate BF16 neighbors distinguish the strict and inclusive midpoint
    # rounding decisions after the RoPE BF16 round trip.
    ties = values[2:-1].to(torch.bfloat16)
    values = torch.cat(
        (
            values,
            torch.nextafter(ties, torch.full_like(ties, float("-inf"))).float(),
            torch.nextafter(ties, torch.full_like(ties, float("inf"))).float(),
        )
    )
    values = torch.cat((values, -values))
    q, freqs, positions, weights, scale = make_index_q_inputs(
        tokens, heads, 8, torch.int64
    )
    freqs.fill_(1 + 0j)
    q.copy_(
        values.repeat(math.ceil(q.numel() / values.numel()))[: q.numel()].view_as(q)
    )
    q.unflatten(-1, (4, 32))[..., -1] = 6
    for magnitude in (0.0, 1.0, 2**-16, 2**-120, 2**-130, 2**8):
        case_q = q * magnitude
        # Flash's 32-head scale is exactly 1/64. A non-power-of-two scale
        # additionally guards the BF16 rounding before widening weights to FP32.
        for weight_scale in (scale, scale * math.sqrt(2)):
            _check_weights_dtypes(
                (case_q, freqs, positions, weights, weight_scale),
                f"E2M1 boundaries, tokens={tokens}, magnitude={magnitude}, "
                f"weight_scale={weight_scale}",
            )


@unittest.skipUnless(is_sail() and torch.cuda.is_available(), "requires a PPU")
class TestIndexQRoPEPackWeights(CustomTestCase):
    @unittest.skipUnless(
        is_sail() and torch.cuda.is_available() and get_device_sm() >= 89,
        "requires SAIL SM89+",
    )
    def test_padded_token_stride(self):
        torch.manual_seed(1234)
        q, freqs, pos, weights, scale = make_index_q_inputs(17, 32, 64, torch.int32)
        joint = q.new_full((q.size(0), 36864), float("nan"))
        tail = joint[:, 32768:].unflatten(-1, q.shape[1:])
        tail.copy_(q)
        _check_launch_parity(
            (tail, freqs, pos, weights, scale),
            (q, freqs, pos, weights, scale),
            "index-Q with joint projection stride",
        )
        _check_weights_dtypes(
            (q, freqs, pos, weights, scale), "index-Q contiguous reference"
        )

    def test_shapes_and_position_dtypes(self):
        torch.manual_seed(1234)
        # Exercise empty dispatch, CTA tails and power-of-two/non-power-of-two
        # head counts. 513 tokens also crosses the usual 512-token test point.
        for tokens, heads in ((0, 3), (1, 1), (3, 3), (7, 5), (17, 32), (513, 64)):
            for dtype in (torch.int32, torch.int64):
                with self.subTest(tokens=tokens, heads=heads, positions=dtype):
                    q, freqs, pos, weights, scale = make_index_q_inputs(
                        tokens, heads, 8192, dtype
                    )
                    if tokens >= 3:
                        pos[:3] = pos.new_tensor([8191, 0, 8191])
                    _check_weights_dtypes(
                        (q, freqs, pos, weights, scale),
                        f"index-Q tokens={tokens} heads={heads}",
                    )

    def test_e2m1_midpoints_and_scale_floors(self):
        torch.manual_seed(1234)
        for heads in (3, 32):
            with self.subTest(heads=heads):
                _check_boundaries(heads)

    @unittest.skipUnless(
        is_sail() and torch.cuda.is_available() and get_device_sm() >= 89,
        "requires SAIL SM89+",
    )
    def test_block_kernel_partial_final_block(self):
        torch.manual_seed(1234)
        # 8192 rows is the block-kernel threshold with every 64-row CTA full;
        # 8224 and 8193 rows leave a partial final CTA (32 and 1 live rows).
        for tokens, heads in ((256, 32), (257, 32), (2731, 3)):
            with self.subTest(tokens=tokens, heads=heads):
                q, freqs, pos, weights, scale = make_index_q_inputs(
                    tokens, heads, 64, torch.int32
                )
                _check_weights_dtypes(
                    (q, freqs, pos, weights, scale),
                    f"block kernel tokens={tokens} heads={heads}",
                )

    @unittest.skipUnless(
        is_sail() and torch.cuda.is_available() and get_device_sm() >= 89,
        "requires SAIL SM89+",
    )
    def test_block_kernel_padded_token_stride(self):
        torch.manual_seed(1234)
        q, freqs, pos, weights, scale = make_index_q_inputs(257, 32, 64, torch.int32)
        joint = q.new_full((q.size(0), 36864), float("nan"))
        tail = joint[:, 32768:].unflatten(-1, q.shape[1:])
        tail.copy_(q)
        _check_launch_parity(
            (tail, freqs, pos, weights, scale),
            (q, freqs, pos, weights, scale),
            "block kernel with joint projection stride",
        )
        _check_weights_dtypes(
            (q, freqs, pos, weights, scale), "block kernel contiguous reference"
        )

    @unittest.skipUnless(
        is_sail() and torch.cuda.is_available() and get_device_sm() >= 89,
        "requires SAIL SM89+",
    )
    def test_block_kernel_boundary_rounding(self):
        torch.manual_seed(1234)
        # 257 x 32 = 8224 rows: E2M1 ties and scale floors on the block kernel,
        # including its partial final CTA.
        _check_boundaries(32, tokens=257)

    @unittest.skipUnless(
        is_sail() and torch.cuda.is_available() and get_device_sm() >= 89,
        "requires SAIL SM89+",
    )
    def test_block_kernel_misaligned_view_warp_fallback(self):
        torch.manual_seed(1234)
        q, freqs, pos, weights, scale = make_index_q_inputs(257, 32, 64, torch.int32)
        # A 4-byte offset breaks the block kernel's 16B input alignment gate
        # while keeping the warp kernel's bf16x2 loads aligned, so these rows
        # must fall back to the warp kernel and stay identical.
        buf = q.new_empty(q.numel() + 2)
        view = buf[2:].view_as(q)
        view.copy_(q)
        _check_launch_parity(
            (view, freqs, pos, weights, scale),
            (q, freqs, pos, weights, scale),
            "misaligned large index-Q (warp fallback)",
        )

    @unittest.skipUnless(
        is_sail() and torch.cuda.is_available() and get_device_sm() >= 89,
        "requires SAIL SM89+",
    )
    def test_block_and_warp_dispatch_selection(self):
        torch.manual_seed(1234)
        q, freqs, pos, weights, scale = make_index_q_inputs(257, 32, 64, torch.int32)

        def _assert_dispatch(args, *, block):
            names = [
                n
                for n in _launched_kernel_names(
                    lambda: run_fused_index_q(*args, weights_dtype=torch.bfloat16)
                )
                if "index_q" in n
            ]
            self.assertTrue(names, "no index_q kernel launched")
            self.assertEqual(
                any("index_q_block_kernel" in n for n in names), block, names
            )
            self.assertEqual(
                any("index_q_kernel" in n for n in names), not block, names
            )

        # 8224 aligned rows qualify for the block specialization; parity alone
        # cannot see a disabled block path or a raised threshold.
        _assert_dispatch((q, freqs, pos, weights, scale), block=True)
        # 8160 aligned rows stay below kBlockKernelMinRows on the warp kernel.
        _assert_dispatch((q[:255], freqs, pos[:255], weights[:255], scale), block=False)
        # A 4-byte offset breaks the block kernel's 16B alignment gate.
        buf = q.new_empty(q.numel() + 2)
        view = buf[2:].view_as(q)
        view.copy_(q)
        _assert_dispatch((view, freqs, pos, weights, scale), block=False)


if __name__ == "__main__":
    unittest.main()
