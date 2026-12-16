"""DiT attention break points write their outputs into buffers allocated
before the break, so a replay refreshes the tensors the next captured segment
reads."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.nn as nn

from sglang.multimodal_gen.runtime.layers.attention import layer
from sglang.multimodal_gen.runtime.layers.attention.backends import flash_attn
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    breakable_cuda_graph as bcg,
)


class TestPPUFlashAttentionOutputs(unittest.TestCase):
    def setUp(self):
        self.wheel = Mock()
        self.enterContext(patch.dict("sys.modules", flash_attn_interface=self.wheel))
        self.enterContext(patch.object(flash_attn, "is_sail", return_value=True))

    def test_dense_writes_preallocated_output(self):
        q = torch.ones(1, 4, 2, 8)
        out = torch.zeros_like(q)
        self.wheel.flash_attn_func.return_value = q
        result = flash_attn.flash_attn_varlen_func(
            q, q, q, None, None, max_seqlen_q=4, max_seqlen_k=4, out=out
        )
        self.assertIs(result, out)
        torch.testing.assert_close(out, q)
        self.wheel.flash_attn_func.assert_called_once_with(
            q, q, q, return_attn_probs=False, s_aux=None
        )

    def test_packed_preserves_ring_lse(self):
        q = torch.ones(4, 2, 8)
        cu = torch.tensor([0, 1, 4], dtype=torch.int32)
        lse = torch.ones(2, 4)
        out = torch.zeros_like(q)
        self.wheel.flash_attn_varlen_func.return_value = (q, lse)
        args = (q, q, q, cu, cu)
        result, actual_lse = flash_attn.flash_attn_varlen_func(
            *args, max_seqlen_q=3, max_seqlen_k=3, return_softmax_lse=True, out=out
        )
        self.assertIs(result, out)
        self.assertIs(actual_lse, lse)
        torch.testing.assert_close(out, q)
        self.wheel.flash_attn_varlen_func.assert_called_once_with(
            *args, max_seqlen_q=3, max_seqlen_k=3, return_attn_probs=True, s_aux=None
        )

    def test_other_backends_keep_original_dispatch(self):
        for sail, ver in ((False, 3), (True, 4)):
            flash_attn.is_sail.return_value = sail
            with patch.object(flash_attn, "_flash_attn_varlen_func") as original:
                args = (1, 2, 3, None, None)
                flash_attn.flash_attn_varlen_func(*args, ver=ver, causal=True)
                original.assert_called_once_with(*args, ver=ver, causal=True)


class _CountingImpl:
    def __init__(self):
        self.calls = 0

    def preprocess_qkv(self, qkv, _attn_metadata):
        return qkv

    def postprocess_output(self, output, _attn_metadata):
        return output

    def forward(self, q, k, v, attn_metadata=None):
        self.calls += 1
        return torch.full_like(q, float(self.calls))


def _attention(cls):
    attention = cls.__new__(cls)
    nn.Module.__init__(attention)
    attention.attn_impl = _CountingImpl()
    attention.backend = AttentionBackendEnum.FA
    attention.is_cross_attention = False
    attention.sp_attention_mode = "ulysses"
    attention.sp_attention_mode_is_auto = False
    return attention


class TestAttentionBCGOutputs(unittest.TestCase):
    def _capture_and_replay(self, attention, *args, **kwargs):
        graph = bcg.BreakableCUDAGraph()
        capture = SimpleNamespace(
            end_current_segment=lambda: None,
            begin_next_segment=lambda: None,
            register_eager_call=graph._break_fns.append,
            retain_for_replay=lambda value: value,
        )
        with (
            patch.object(layer, "is_in_breakable_cuda_graph", return_value=True),
            patch.object(
                layer,
                "get_forward_context",
                return_value=SimpleNamespace(attn_metadata=None),
            ),
            patch.object(layer, "get_sp_parallel_rank", return_value=0),
            patch.object(layer, "get_sp_world_size", return_value=1),
            patch.object(
                layer, "sequence_model_parallel_all_to_all_4D", lambda x, **_: x
            ),
            patch.object(layer, "sequence_model_parallel_all_gather", lambda x, **_: x),
        ):
            with bcg.use_breakable_capture_recorder(capture):
                captured = attention(*args, **kwargs)
            self.assertEqual(len(graph._break_fns), 1)
            self.assertIsNone(graph._break_fns[0]())
        return captured

    def test_local_attention_replays_into_captured_output(self):
        q = torch.zeros(1, 4, 2, 3)
        output = self._capture_and_replay(_attention(layer.LocalAttention), q, q, q)
        self.assertTrue(torch.all(output == 1))

    def test_ulysses_attention_replays_into_captured_tuple(self):
        q = torch.zeros(1, 4, 2, 3)
        replicated_q = torch.zeros(1, 2, 2, 3)
        attention = _attention(layer.UlyssesAttention)
        output, replicated_output = self._capture_and_replay(attention, q, q, q)
        self.assertTrue(torch.all(output == 1))
        self.assertIsNone(replicated_output)

        output, replicated_output = self._capture_and_replay(
            attention,
            q,
            q,
            q,
            replicated_q=replicated_q,
            replicated_k=replicated_q,
            replicated_v=replicated_q,
        )
        self.assertEqual(output.shape, q.shape)
        self.assertEqual(replicated_output.shape, replicated_q.shape)
        self.assertTrue(torch.all(output == 2))
        self.assertTrue(torch.all(replicated_output == 2))


if __name__ == "__main__":
    unittest.main()
