"""CPU unit tests for publishing DP-attention buffer sizes from a ForwardBatch."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import (
    DpPaddingMode,
    _dp_gather_max_len_via_all_reduce,
    _dp_gather_via_all_gather,
    _DpGatheredBufferWrapper,
    get_dp_global_num_tokens,
    get_global_dp_buffer_len,
    get_local_dp_buffer_len,
    is_dp_max_padding,
    set_dp_buffer_len,
    set_dp_buffer_len_from_batch,
)
from sglang.srt.runtime_context import get_flags, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


def _batch(**overrides):
    fields = dict(
        global_dp_buffer_len=8,
        global_num_tokens_cpu=[3, 1],
        global_num_tokens_padded_cpu=[4, 4],
        global_num_tokens_gpu=torch.tensor([3, 1]),
        dp_padding_mode=DpPaddingMode.MAX_LEN,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


class TestSetDpBufferLenFromBatch(unittest.TestCase):
    def setUp(self):
        self.addCleanup(set_dp_buffer_len, 0, 0, False)

    def test_publishes_the_padded_list_and_this_ranks_entry(self):
        batch = _batch()
        with get_parallel().override(attn_dp_rank=1, attn_dp_size=2):
            set_dp_buffer_len_from_batch(batch)
        self.assertEqual(get_global_dp_buffer_len(), 8)
        self.assertEqual(get_local_dp_buffer_len(), 4)
        self.assertTrue(is_dp_max_padding())
        self.assertEqual(get_dp_global_num_tokens(), [4, 4])
        self.assertIs(
            _DpGatheredBufferWrapper.get_dp_global_num_tokens_gpu(),
            batch.global_num_tokens_gpu,
        )

    def test_falls_back_to_the_raw_list_when_no_padded_list_is_carried(self):
        batch = _batch(
            global_dp_buffer_len=4,
            global_num_tokens_padded_cpu=None,
            dp_padding_mode=DpPaddingMode.SUM_LEN,
        )
        with get_parallel().override(attn_dp_rank=0, attn_dp_size=2):
            set_dp_buffer_len_from_batch(batch)
        self.assertEqual(get_local_dp_buffer_len(), 3)
        self.assertFalse(is_dp_max_padding())
        self.assertEqual(get_dp_global_num_tokens(), [3, 1])

    def test_a_single_entry_list_ignores_the_rank(self):
        batch = _batch(
            global_dp_buffer_len=3,
            global_num_tokens_cpu=[3],
            global_num_tokens_padded_cpu=None,
            global_num_tokens_gpu=torch.tensor([3]),
            dp_padding_mode=DpPaddingMode.SUM_LEN,
        )
        with get_parallel().override(attn_dp_rank=1):
            set_dp_buffer_len_from_batch(batch)
        self.assertEqual(get_local_dp_buffer_len(), 3)

    def test_elastic_joiner_uses_its_expanded_world_slot(self):
        batch = _batch(
            global_dp_buffer_len=4,
            global_num_tokens_cpu=[3, 1, 0],
            global_num_tokens_padded_cpu=None,
            global_num_tokens_gpu=torch.tensor([3, 1, 0]),
            dp_padding_mode=DpPaddingMode.SUM_LEN,
        )
        with (
            get_flags().dp.override(
                use_world_group_for_gather=True,
                joiner_skip_all_gather=False,
            ),
            get_parallel().override(
                num_dp_ranks=3,
                tp_rank=0,
                ep_join_rank_offset=4,
                attn_tp_size=2,
                attn_cp_size=1,
                attn_dp_rank=0,
            ),
        ):
            set_dp_buffer_len_from_batch(batch)
        self.assertEqual(get_local_dp_buffer_len(), 0)


class TestMaxLenGatherAllReduce(CustomTestCase):
    def test_cpu_fallbacks_without_cuda_collective_module(self):
        from sglang.srt.layers.layer_boundary.ops import dp_reduce_scatterv

        source = torch.arange(24, dtype=torch.float32).reshape(4, 6)
        output = torch.empty_like(source)
        group = SimpleNamespace(
            world_size=1,
            all_gather_into_tensor=lambda out, inp: out.copy_(inp),
            reduce_scatterv=lambda inp, output, sizes: output.copy_(inp),
        )
        with (
            envs.SGLANG_OPT_DP_COLLECTIVES.override(True),
            get_flags().dp.override(use_world_group_for_gather=False),
            get_parallel().override(
                tp_group=group,
                attn_tp_size=1,
                attn_dp_size=1,
                attn_tp_rank=0,
                attn_dp_rank=0,
            ),
            patch.dict(
                "sys.modules", {"sglang.srt.layers.communication.dp_collective": None}
            ),
        ):
            _dp_gather_via_all_gather(
                output, source, SimpleNamespace(num_token_non_padded=None), False
            )
            torch.testing.assert_close(output, source)
            output.fill_(float("nan"))
            dp_reduce_scatterv(output, source, None)
            torch.testing.assert_close(output, source)

    def test_rank_payloads_preserve_replicated_and_partial_layouts(self):
        rows, hidden, world = 4, 6, 8
        for attn_tp_size in (1, 2, 4):
            for partial in (False, True):
                with self.subTest(attn_tp_size=attn_tp_size, partial=partial):
                    dp_size = world // attn_tp_size
                    base = torch.arange(rows * hidden, dtype=torch.float32).view(
                        rows, hidden
                    )
                    payloads = []

                    def all_reduce(value):
                        payloads.append(value.clone())
                        return value

                    group = SimpleNamespace(all_reduce=all_reduce, world_size=world)
                    for rank in range(world):
                        dp_rank, tp_rank = divmod(rank, attn_tp_size)
                        local = base + dp_rank * 100
                        if partial:
                            local = local + tp_rank
                        output = torch.full((rows * dp_size, hidden), 999.0)
                        with (
                            get_flags().dp.override(
                                use_world_group_for_gather=False,
                                scoped_gather_slot=None,
                            ),
                            get_parallel().override(
                                attn_tp_size=attn_tp_size,
                                attn_tp_rank=tp_rank,
                                attn_dp_size=dp_size,
                                attn_dp_rank=dp_rank,
                                tp_group=group,
                            ),
                        ):
                            _dp_gather_max_len_via_all_reduce(
                                group,
                                output,
                                local,
                                is_partial=partial,
                            )
                    expected = torch.cat([base + rank * 100 for rank in range(dp_size)])
                    if partial:
                        expected = (
                            expected * attn_tp_size
                            + attn_tp_size * (attn_tp_size - 1) // 2
                        )
                    torch.testing.assert_close(
                        torch.stack(payloads).sum(0), expected, rtol=0, atol=0
                    )


if __name__ == "__main__":
    unittest.main()
