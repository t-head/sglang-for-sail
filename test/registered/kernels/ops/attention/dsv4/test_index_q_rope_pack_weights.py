"""Check that fused index-Q preparation agrees with the split operator chain."""

import math
import unittest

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

register_ppu_ci(est_time=60, suite="extra-test-1-gpu-ppu")


def make_index_q_inputs(rows, heads, max_pos, pos_dtype):
    q = torch.randn(rows, heads, 128, device="cuda", dtype=torch.bfloat16)
    weights = torch.randn(rows, heads, device="cuda", dtype=torch.bfloat16)
    angles = torch.randn(max_pos, 32, device="cuda")
    freqs = torch.polar(torch.ones_like(angles), angles)
    # Non-monotonic positions distinguish a table lookup from a row lookup.
    positions = torch.randint(max_pos, (rows,), device="cuda", dtype=pos_dtype)
    return q, freqs, positions, weights, 128**-0.5 * heads**-0.5


def run_split_index_q(q, freqs, positions, raw_weights, weight_scale):
    rotated = _rope_fq4(q, freqs[positions], 64)
    payload, scales = quantize_fp4_indexer_tensor(rotated.flatten(0, 1), rne=True)
    return payload, scales, (raw_weights * weight_scale).float()


def run_fused_index_q(q, freqs, positions, raw_weights, weight_scale):
    return index_q_rope_pack_weights(
        q,
        torch.view_as_real(freqs).flatten(-2),
        positions,
        raw_weights,
        weight_scale,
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


def _check_boundaries(heads):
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
    q, freqs, positions, weights, scale = make_index_q_inputs(7, heads, 8, torch.int64)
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
            _assert_bytes_equal(
                run_fused_index_q(case_q, freqs, positions, weights, weight_scale),
                run_split_index_q(case_q, freqs, positions, weights, weight_scale),
                f"E2M1 boundaries, magnitude={magnitude}, weight_scale={weight_scale}",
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
        _assert_bytes_equal(
            run_fused_index_q(tail, freqs, pos, weights, scale),
            run_fused_index_q(q, freqs, pos, weights, scale),
            "index-Q with joint projection stride",
        )

    def test_warp_token_matches_stock_at_boundaries(self):
        # Compare one warp-dispatched call with two stock-sized calls on
        # identical rows. Include signed NaNs without using a NaN-sensitive
        # PyTorch reduction as the oracle.
        torch.manual_seed(1710)
        for dtype in (torch.int32, torch.int64):
            q, freqs, pos, weights, scale = make_index_q_inputs(1024, 32, 64, dtype)
            freqs.fill_(1 + 0j)
            values = q.new_tensor(
                [0.0, -0.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0]
            )
            blocks = q.unflatten(-1, (4, 32))
            blocks[..., :10] = values
            blocks[..., 10:20] = -values
            blocks[..., 20:] = 0
            for i, factor in enumerate((0.0, 2**-130, 2**-16, 2**-13, 1.0, 2**8)):
                q[i::6].mul_(factor)
            q.view(torch.int16)[0, 0, 0] = 0x7FC1
            q.view(torch.int16)[-1, -1, 31] = -63  # BF16 0xFFC1
            args = (q, freqs, pos, weights, scale)
            parts = [
                run_fused_index_q(q[r], freqs, pos[r], weights[r], scale)
                for r in (slice(0, 512), slice(512, 1024))
            ]
            expected = tuple(torch.cat(pair) for pair in zip(*parts))
            _assert_bytes_equal(run_fused_index_q(*args), expected, "warp vs stock")

    def test_warp_token_prefill(self):
        torch.manual_seed(1708)
        for tokens in (280, 511, 512, 513, 2048, 4096, 16384, 1023, 1024, 1025):
            for dtype in (torch.int32, torch.int64):
                with self.subTest(tokens=tokens, positions=dtype):
                    q, freqs, pos, weights, scale = make_index_q_inputs(
                        tokens, 32, 8192, dtype
                    )
                    pos[:3] = pos.new_tensor([8191, 0, 8191])
                    args = (q, freqs, pos, weights, scale * math.sqrt(2))
                    _assert_bytes_equal(
                        run_fused_index_q(*args), run_split_index_q(*args), "prefill"
                    )

    @unittest.skipUnless(
        is_sail() and torch.cuda.is_available() and get_device_sm() >= 89,
        "requires SAIL SM89+",
    )
    def test_token_stride_and_base_alignment(self):
        torch.manual_seed(1709)
        for dtype in (torch.int32, torch.int64):
            q, freqs, pos, weights, scale = make_index_q_inputs(1025, 32, 64, dtype)
            ref = run_split_index_q(q, freqs, pos, weights, scale)
            # Aligned stride, then a 4-byte-only stride and a 4-byte-only base.
            for pad, offset in ((8, 0), (2, 0), (8, 2)):
                with self.subTest(pad=pad, offset=offset, positions=dtype):
                    store = q.new_full((1025, 4096 + pad), float("nan"))
                    view = store[:, offset : offset + 4096].view_as(q)
                    view.copy_(q)
                    _assert_bytes_equal(
                        run_fused_index_q(view, freqs, pos, weights, scale),
                        ref,
                        "index-Q alignment",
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
                    args = (q, freqs, pos, weights, scale)
                    _assert_bytes_equal(
                        run_fused_index_q(*args), run_split_index_q(*args), "index-Q"
                    )

    def test_e2m1_midpoints_and_scale_floors(self):
        torch.manual_seed(1234)
        for heads in (3, 32):
            with self.subTest(heads=heads):
                _check_boundaries(heads)


if __name__ == "__main__":
    unittest.main()
