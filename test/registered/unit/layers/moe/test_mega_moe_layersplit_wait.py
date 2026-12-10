"""CPU regressions for MegaMoE LayerSplit wait guard and post-FFN KV prefetch."""

from __future__ import annotations

import os
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe import mega_moe as mega_moe_mod
from sglang.srt.models import deepseek_v2 as deepseek_v2_mod
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestMegaMoELayerSplitWait(CustomTestCase):
    def test_megamoe_waits_before_any_fused_compute(self):
        class ComputeReached(Exception):
            pass

        class Hidden:
            @property
            def shape(self):
                raise ComputeReached

        for pending in (False, True):
            with self.subTest(pending=pending):
                stream = Mock()
                broadcast_stream = object()
                pool = SimpleNamespace(
                    pending_remote_kv_broadcast=pending,
                    kv_broadcast_stream=broadcast_stream,
                )
                with (
                    patch.object(
                        mega_moe_mod, "_use_amd_flydsl_mega_moe", return_value=False
                    ),
                    patch.object(
                        mega_moe_mod,
                        "get_token_to_kv_pool",
                        return_value=pool,
                    ),
                    patch.object(torch.cuda, "current_stream", return_value=stream),
                    self.assertRaises(ComputeReached),
                ):
                    mega_moe_mod.forward_mega_moe(None, Hidden())
                self.assertEqual(stream.wait_stream.call_count, int(pending))
                if pending:
                    stream.wait_stream.assert_called_once_with(broadcast_stream)

    def test_prefetch_after_moe_env_default_and_override(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SGLANG_OPT_DSA_LAYER_SPLIT_PREFETCH_AFTER_MOE", None)
            self.assertIs(
                envs.SGLANG_OPT_DSA_LAYER_SPLIT_PREFETCH_AFTER_MOE.get(), False
            )

            os.environ["SGLANG_OPT_DSA_LAYER_SPLIT_PREFETCH_AFTER_MOE"] = "1"
            self.assertIs(
                envs.SGLANG_OPT_DSA_LAYER_SPLIT_PREFETCH_AFTER_MOE.get(), True
            )

    def test_decoder_layer_prefetch_placement(self):
        for prefetch_after_moe in (False, True):
            with self.subTest(prefetch_after_moe=prefetch_after_moe):
                events = []
                tensor = torch.ones((2, 4), dtype=torch.bfloat16)

                @contextmanager
                def noop_ctx(*args, **kwargs):
                    yield

                class FakeFFNExit:
                    def finish(self, hidden):
                        events.append("ffn_finish")
                        return hidden

                @contextmanager
                def ffn_exit_ctx(forward_batch):
                    events.append("ffn_enter")
                    yield FakeFFNExit()

                def fake_self_attn(**kwargs):
                    events.append("attn")
                    return kwargs["hidden_states"]

                fake_self_attn.maybe_use_decode_attn_tp = noop_ctx

                def fake_mlp(hidden, forward_batch, gemm_alloc):
                    events.append("mlp")
                    return hidden

                layer = deepseek_v2_mod.DeepseekV2DecoderLayer.__new__(
                    deepseek_v2_mod.DeepseekV2DecoderLayer
                )
                layer.prefetch_after_moe = prefetch_after_moe
                layer._gfx95_quant_format = ""
                layer.attn_boundary = SimpleNamespace(
                    input_on_attn_tp_slices=False,
                    prepare=lambda h, fb, **kw: h,
                    finish=lambda h, fb: events.append("attn_finish") or h,
                )
                layer.ffn_boundary = SimpleNamespace(
                    prepare=lambda h, fb: events.append("ffn_prepare") or h,
                    exit=ffn_exit_ctx,
                )
                layer.self_attn = fake_self_attn
                layer.mlp = fake_mlp

                attn_tp_ctx = SimpleNamespace(
                    clear_attn_inputs=lambda: events.append("clear_attn_inputs")
                )

                with (
                    patch.object(
                        deepseek_v2_mod.residual_access,
                        "buffer",
                        side_effect=lambda x: x,
                    ),
                    patch.object(
                        deepseek_v2_mod,
                        "get_attn_tp_context",
                        return_value=attn_tp_ctx,
                    ),
                    patch.object(
                        deepseek_v2_mod,
                        "maybe_prefetch_next_full_attention_kv",
                        side_effect=lambda fb, lid: events.append(("prefetch", lid)),
                    ),
                ):
                    out, topk = layer.forward(
                        positions=torch.arange(2),
                        hidden_states=tensor,
                        forward_batch=SimpleNamespace(),
                        zero_allocator=None,
                        next_full_attention_layer_id=7,
                    )

                self.assertIs(out, tensor)
                self.assertIsNone(topk)
                self.assertEqual(events.count(("prefetch", 7)), 1)
                if prefetch_after_moe:
                    self.assertGreater(
                        events.index(("prefetch", 7)),
                        events.index("ffn_finish"),
                    )
                else:
                    self.assertLess(
                        events.index(("prefetch", 7)),
                        events.index("ffn_prepare"),
                    )


if __name__ == "__main__":
    unittest.main()
