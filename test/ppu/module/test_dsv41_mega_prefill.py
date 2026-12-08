"""Isolated PPU1.7 accuracy check and A/B for the CP-local prefill projection."""

import math
import os
import unittest

import torch

from sglang.kernels.ops.attention.dsv4 import fused_q_norm_rope, fused_rope_inplace
from sglang.srt.layers.attention.dsv4.ppu_mega_prefill import (
    cos_sin_table,
    is_available,
    mega_prefill,
    pack_ppu_gemm_scales,
    prepare_wo_a,
    project_wo_a,
    unpack_output_scales,
)
from sglang.test.test_utils import CustomTestCase


class TestDSV41MegaPrefill(CustomTestCase):
    def test_ppu_scale_layout_with_partial_tile(self):
        rows, width = 33, 4
        logical = torch.arange(rows * width, dtype=torch.int32).view(rows, width)
        actual = pack_ppu_gemm_scales(logical).flatten()
        expected = torch.full((128 * width,), 0x7F7F7F7F, dtype=torch.int32)
        for row in range(rows):
            for column in range(width):
                index = column * 128 + (row % 32) * 4 + row // 32
                expected[index] = logical[row, column]
        torch.testing.assert_close(actual, expected)

    def test_packed_scale_byte_order(self):
        packed = torch.tensor([0x817F7E00, 0x7F7F7FFF], dtype=torch.int64).to(
            torch.int32
        )
        expected = torch.tensor([2.0**-127, 0.5, 1.0, 4.0, float("nan"), 1.0, 1.0, 1.0])
        torch.testing.assert_close(
            unpack_output_scales(packed), expected, rtol=0, atol=0, equal_nan=True
        )

    def test_projection(self):
        from flash_mla import flash_mla_sparse_fwd

        self.assertTrue(is_available())
        device = torch.device("cuda")
        torch.manual_seed(11)
        for rows in (33, 256, 2048):
            with self.subTest(rows=rows):
                q = torch.randn(rows, 64, 512, device=device, dtype=torch.bfloat16)
                kv = torch.randn(512, 1, 512, device=device, dtype=torch.bfloat16)
                weight = torch.randn(
                    8 * 1024, 4096, device=device, dtype=torch.bfloat16
                ) / math.sqrt(4096)
                packed_weight, weight_scale = prepare_wo_a(weight, 8)
                positions = torch.arange(rows, device=device, dtype=torch.int32)
                angles = positions.float()[:, None] * torch.linspace(
                    0.001, 1, 32, device=device
                )
                freqs = torch.polar(torch.ones_like(angles), angles)
                cos_sin = cos_sin_table(freqs)
                indices = (
                    torch.arange(128, device=device, dtype=torch.int32)[None, None, :]
                    + positions[:, None, None]
                ) % kv.shape[0]
                lengths = (positions % 128 + 1).contiguous()
                indices.masked_fill_(
                    torch.arange(128, device=device)[None, None, :]
                    >= lengths[:, None, None],
                    -1,
                )
                sink = torch.randn(64, device=device)
                scale = 512**-0.5

                def rotate(tensor, inverse=False):
                    fused_rope_inplace(
                        tensor[..., -64:],
                        None,
                        freqs,
                        positions=positions,
                        inverse=inverse,
                    )
                    return tensor

                def baseline():
                    import deep_gemm

                    rotated_q = torch.empty_like(q)
                    fused_q_norm_rope(q, rotated_q, None, freqs, positions)
                    output, _, _ = flash_mla_sparse_fwd(
                        rotated_q,
                        kv,
                        indices,
                        scale,
                        attn_sink=sink,
                        topk_length=lengths,
                    )
                    result = output.new_empty((rows, 8, 1024))
                    deep_gemm.einsum(
                        "bhr,hdr->bhd",
                        rotate(output, inverse=True).view(rows, 8, 4096),
                        weight.view(8, 1024, 4096),
                        result,
                        use_acblaslt=False,
                    )
                    return result

                def candidate():
                    data, scales = mega_prefill(
                        q,
                        kv,
                        indices,
                        lengths,
                        positions,
                        cos_sin,
                        sink,
                        scale,
                        8,
                        False,
                        1e-6,
                    )
                    if os.getenv("PPU_MEGA_DEBUG") == "1":
                        for name, tensor in (
                            ("weight", packed_weight.float()),
                            ("weight_scale", weight_scale),
                            ("attention", data.float()),
                            ("attention_scale", unpack_output_scales(scales)),
                        ):
                            print(
                                name,
                                tensor.shape,
                                tensor.isfinite().float().mean().item(),
                                flush=True,
                            )
                    return project_wo_a(data, scales, packed_weight, weight_scale)

                expected = baseline().float()
                actual = candidate().float()
                error = ((actual - expected).norm() / expected.norm()).item()
                print(f"rows={rows} relative_l2={error:.5f}", flush=True)
                self.assertTrue(expected.isfinite().all(), "nonfinite BF16 baseline")
                self.assertTrue(
                    actual.isfinite().all(), "nonfinite MegaAttention projection"
                )
                self.assertLess(error, 0.06)

                if os.getenv("PPU_MEGA_RUN_BENCH") == "1":
                    for name, run in (("bf16", baseline), ("mega_fp8", candidate)):
                        for warmup in range(3):
                            run()
                        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
                        start.record()
                        for iteration in range(10):
                            run()
                        end.record()
                        end.synchronize()
                        print(
                            f"rows={rows} {name}={start.elapsed_time(end) / 10:.3f} ms"
                        )


if __name__ == "__main__":
    unittest.main()
