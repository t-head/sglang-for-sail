"""Native M890 AVG logits, their row strides and the QSA top-k consumer."""

import math
import unittest

import torch

from sglang.kernels.ops.attention import sail_qsa
from sglang.srt.layers.attention.qsa.kernel import qsa_fast_topk
from sglang.srt.utils.device import get_device_sm, is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=60, suite="extra-test-1-gpu-ppu")


def _reference(q, k):
    return torch.relu(torch.einsum("mhd,nd->mnh", q, k)).sum(-1) / math.sqrt(
        q.shape[-1]
    )


@unittest.skipUnless(is_sail() and get_device_sm() == 89, "Requires SAIL M890")
class TestSailQSAAvgLogits(CustomTestCase):
    def test_strided_quantization_and_zero_rows(self):
        torch.manual_seed(41)
        for width in (64, 128, 256, 512):
            x = torch.randn(17, width * 2, device="cuda", dtype=torch.bfloat16)[:, ::2]
            x[0].zero_()
            values, scales = sail_qsa._quantize_rows(x)
            torch.testing.assert_close(scales, x.float().abs().amax(-1) / 448)
            restored = values.float() * scales[:, None]
            self.assertTrue(torch.isfinite(restored).all())
            self.assertEqual(restored[0].count_nonzero().item(), 0)
            torch.testing.assert_close(restored, x.float(), rtol=0.063, atol=1e-5)

    def test_accuracy_against_bf16_inputs(self):
        # Preserve the release branch's shape-specific normalized error limits.
        for rows, keys, dim, limit in (
            (17, 91, 128, 1e-3),
            (33, 65, 64, 1e-3),
            (3, 7, 128, 3.5e-3),
            (129, 1024, 128, 1e-3),
        ):
            with self.subTest(rows=rows, keys=keys, dim=dim):
                torch.manual_seed(42)
                q = torch.randn(rows, 4, dim, device="cuda", dtype=torch.bfloat16)
                k = torch.randn(keys, 1, dim, device="cuda", dtype=q.dtype)
                q[0].zero_()
                starts = torch.zeros(rows, dtype=torch.int32)
                starts[rows // 2 :] = keys // 2
                lengths = torch.arange(rows, dtype=torch.int32) % (keys // 2)
                raw = sail_qsa.qsa_fp8_avg_mqa_prefill(
                    q, k, starts.cuda(), (starts + lengths).cuda(), keys
                )
                ref = _reference(q.cpu().double(), k[:, 0].cpu().double())
                cols = torch.arange(keys)[None, :]
                valid = cols < lengths[:, None]
                x = raw.cpu().double()[valid]
                y = ref.gather(1, (starts[:, None] + cols).clamp_max(keys - 1))[valid]
                denominator = (x.square() + y.square()).sum()
                diff = (
                    float((x - y).square().sum() / denominator) if denominator else 0.0
                )
                self.assertLess(diff, limit)

    def test_native_compressed_logits_and_poisoned_padding(self):
        for rows, keys, dim, atol in (
            (3, 7, 128, 1e-4),
            (17, 1100, 128, 2.5e-3),
            (7, 777, 64, 1e-3),
        ):
            with self.subTest(rows=rows, keys=keys, dim=dim):
                self._check_windows(rows, keys, dim, atol)

    def _check_windows(self, rows, keys, dim, atol):
        torch.manual_seed(93)
        q = torch.randn(rows, 4, dim, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(keys, 1, dim, device="cuda", dtype=q.dtype)
        q[1].zero_()
        width = min(keys, 777)
        starts = torch.zeros(rows, dtype=torch.int32)
        starts[rows // 2 :] = keys // 2
        lengths = torch.tensor([0, 1, 511, 512, 513, 777], dtype=torch.int32)
        lengths = lengths.repeat((rows + 5) // 6)[:rows]
        lengths = torch.minimum(lengths, keys - starts).clamp_max(width)
        ks, ke = starts.cuda(), (starts + lengths).cuda()
        raw = sail_qsa.qsa_fp8_avg_mqa_prefill(q, k, ks, ke, width)
        self.assertEqual(raw.shape, (rows, width))
        self.assertEqual(raw.dtype, torch.float32)
        self.assertEqual(raw.stride(1), 1)
        self.assertEqual(raw.stride(0) % 256, 0)

        # Check the binding independently from FP8 rounding error.
        import deep_gemm

        q8, qs = sail_qsa._quantize_rows(q.flatten(1))
        k8, scales = sail_qsa._quantize_rows(k[:, 0])
        direct = deep_gemm.fp8_mqa_avg_logits(
            q8.view_as(q),
            (k8, scales),
            ks,
            ke,
            max_seqlen_k=width,
            q_scale=qs,
            logits_dtype=torch.float32,
        )
        valid = torch.arange(width)[None, :] < lengths[:, None]
        scores = raw.cpu()
        torch.testing.assert_close(scores[valid], direct.cpu()[valid], rtol=0, atol=0)
        q_ref = (q8.cpu().double() * qs.cpu().double()[:, None]).reshape_as(q)
        k_ref = k8.cpu().double() * scales.cpu().double()[:, None]
        ref = _reference(q_ref, k_ref)
        cols = (torch.arange(width)[None, :] + starts[:, None]).clamp_max(keys - 1)
        torch.testing.assert_close(
            scores.double()[valid], ref.gather(1, cols)[valid], rtol=1e-4, atol=atol
        )

        # Invalid columns are unspecified. Poison them at an unrelated stride.
        poisoned = raw.new_full((rows, width + 37), float("nan"))[:, :width]
        poisoned.copy_(raw.masked_fill(~valid.cuda(), float("nan")))
        for logits in (raw, poisoned):
            indices = qsa_fast_topk(
                logits, torch.zeros_like(ks), lengths.cuda(), topk=512
            ).cpu()
            for row, length in enumerate(lengths.tolist()):
                count = min(length, 512)
                chosen = indices[row, :count].long()
                self.assertTrue((indices[row, count:] == -1).all())
                self.assertEqual(chosen.unique().numel(), count)
                self.assertTrue(((chosen >= 0) & (chosen < length)).all())
                # Atomic selection can reorder ties, so compare score multisets.
                expected = scores[row, :length].topk(count).values.sort().values
                torch.testing.assert_close(
                    scores[row, chosen].sort().values, expected, rtol=0, atol=0
                )


if __name__ == "__main__":
    unittest.main()
