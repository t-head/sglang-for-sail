import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.cp import cp_decode_attn_tp
from sglang.srt.layers.linear import ColumnParallelLinear, RowParallelLinear
from sglang.srt.layers.quantization.w8a8_fp8 import W8A8Fp8LinearMethod
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _linear(linear_type, out_features, in_features):
    linear = linear_type.__new__(linear_type)
    torch.nn.Module.__init__(linear)
    linear.quant_method = W8A8Fp8LinearMethod.__new__(W8A8Fp8LinearMethod)
    weight_bytes = torch.arange(out_features * in_features, dtype=torch.uint8).reshape(
        out_features, in_features
    )
    # Serialized W8A8 stores the runtime weight transposed.
    linear.weight = torch.nn.Parameter(
        weight_bytes.view(torch.float8_e4m3fn).t(), requires_grad=False
    )
    linear.weight_scale = torch.nn.Parameter(
        torch.arange(1, out_features + 1, dtype=torch.float32).view(-1, 1),
        requires_grad=False,
    )
    linear.input_size_per_partition = in_features
    linear.output_size_per_partition = out_features
    linear.use_decode_attn_tp = False
    return linear, weight_bytes


class TestCpDecodeAttnTp(unittest.TestCase):
    def test_channelwise_fp8_slices_and_restores_both_ranks(self):
        for rank in range(2):
            with self.subTest(rank=rank):
                self._check_rank(rank)

    def _check_rank(self, rank):
        q_proj, q_bytes = _linear(ColumnParallelLinear, 8, 6)
        o_proj, o_bytes = _linear(RowParallelLinear, 5, 8)
        q_scales = q_proj.weight_scale.detach()
        o_scales = o_proj.weight_scale
        original_pointers = (q_proj.weight.data_ptr(), o_proj.weight.data_ptr())
        attention = SimpleNamespace(tp_q_head_num=128)
        parallel = SimpleNamespace(
            enable_cp_decode_attn_tp=True, attn_cp_size=2, attn_cp_rank=rank
        )
        with patch.object(cp_decode_attn_tp, "get_parallel", return_value=parallel):
            ctx = cp_decode_attn_tp.CpDecodeAttnTpContext()

        shard_pointers = None
        with (
            patch.object(cp_decode_attn_tp, "is_cp_active", return_value=False),
            patch.object(cp_decode_attn_tp, "dsa_use_prefill_cp", return_value=False),
        ):
            for _ in range(2):
                with ctx.maybe_use_decode_attn_tp(
                    SimpleNamespace(),
                    [q_proj, o_proj],
                    radix_attn=attention,
                    channelwise_fp8=True,
                ):
                    self.assertEqual(attention.tp_q_head_num, 64)
                    self.assertEqual(q_proj.output_size_per_partition, 4)
                    self.assertEqual(o_proj.input_size_per_partition, 4)
                    self.assertTrue(o_proj.use_decode_attn_tp)
                    self.assertTrue(q_proj.weight.t().is_contiguous())
                    self.assertTrue(o_proj.weight.t().is_contiguous())
                    self.assertTrue(
                        torch.equal(
                            q_proj.weight.t().view(torch.uint8), q_bytes.chunk(2)[rank]
                        )
                    )
                    self.assertTrue(
                        torch.equal(
                            o_proj.weight.t().view(torch.uint8),
                            o_bytes.chunk(2, dim=1)[rank],
                        )
                    )
                    self.assertTrue(
                        torch.equal(q_proj.weight_scale, q_scales.chunk(2)[rank])
                    )
                    self.assertIs(o_proj.weight_scale, o_scales)
                    pointers = (q_proj.weight.data_ptr(), o_proj.weight.data_ptr())
                    if shard_pointers is not None:
                        self.assertEqual(pointers, shard_pointers)
                    shard_pointers = pointers

                self.assertEqual(attention.tp_q_head_num, 128)
                self.assertEqual(q_proj.output_size_per_partition, 8)
                self.assertEqual(o_proj.input_size_per_partition, 8)
                self.assertFalse(o_proj.use_decode_attn_tp)
                self.assertTrue(
                    torch.equal(q_proj.weight.t().view(torch.uint8), q_bytes)
                )
                self.assertTrue(
                    torch.equal(o_proj.weight.t().view(torch.uint8), o_bytes)
                )
                self.assertTrue(torch.equal(q_proj.weight_scale, q_scales))
                self.assertEqual(
                    (q_proj.weight.data_ptr(), o_proj.weight.data_ptr()),
                    original_pointers,
                )


if __name__ == "__main__":
    unittest.main()
