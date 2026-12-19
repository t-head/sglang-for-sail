import sys
from types import SimpleNamespace
from unittest import TestCase, mock

import pytest

from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
    has_standard_gqa_for_all_local_layers,
    index_attention_layers_by_global_id,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


@pytest.mark.parametrize("width", [1, 6])
@pytest.mark.parametrize("gathered_buffer_required", [False, True])
@pytest.mark.parametrize(
    "cp_size,dispatch,overrides,model_overrides,expected",
    [
        (1, False, {}, {}, {1: [1, 2, 4, 8], 6: [1, 2, 4, 8]}),
        (8, False, {}, {}, {1: [8], 6: [4, 8]}),
        (8, True, {}, {}, {1: [1, 2, 4, 8], 6: [1, 2, 4, 8]}),
        (4, True, {}, {}, {1: [4, 8], 6: [2, 4, 8]}),
        (8, True, {"enable_lora": True}, {}, {1: [8], 6: [4, 8]}),
        (8, True, {"enable_layernorm_sp": True}, {}, {1: [8], 6: [4, 8]}),
        (8, True, {"enable_quant_communications": True}, {}, {1: [8], 6: [4, 8]}),
        (8, True, {}, {"q_lora_rank": None}, {1: [8], 6: [4, 8]}),
        (8, True, {}, {"index_topk": None}, {1: [8], 6: [4, 8]}),
    ],
)
def test_cp_decode_dispatch_capture_buckets(
    width,
    gathered_buffer_required,
    cp_size,
    dispatch,
    overrides,
    model_overrides,
    expected,
):
    from sglang.srt.layers.dp_attention import get_cuda_graph_batch_size_alignment
    from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
        get_batch_sizes_to_capture,
    )
    from sglang.srt.runtime_context import get_context

    hf_config = SimpleNamespace(
        **{
            "architectures": ["GlmMoeDsaForCausalLM"],
            "index_topk": 2048,
            "q_lora_rank": 2048,
            **model_overrides,
        }
    )
    model_runner = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_config),
        req_to_token_pool=SimpleNamespace(size=8),
        server_args=SimpleNamespace(dllm_algorithm=None),
    )
    with get_context().override_server_args(
        tp_size=8,
        attn_cp_size=cp_size,
        enable_prefill_cp=cp_size > 1,
        enable_cp_decode_attn_tp=dispatch,
        cp_strategy="interleave",
        device="cuda",
        enable_torch_compile=False,
        enable_two_batch_overlap=False,
        cuda_graph_config=SimpleNamespace(
            decode=SimpleNamespace(backend="default", bs=[1, 2, 4, 8])
        ),
        **overrides,
    ):
        capture_bs, compile_bs = get_batch_sizes_to_capture(
            model_runner, width, gathered_buffer_required=gathered_buffer_required
        )
        # A gather has its own row-alignment contract. Dispatch must not
        # relax it, even when attention alone could run an unpadded graph.
        assert capture_bs == (
            {1: [8], 6: [4, 8]}[width] if gathered_buffer_required else expected[width]
        )
        assert compile_bs == []
        # Only the decode bucket builder opts out. Other users, including
        # startup capacity alignment, retain the original CP requirement.
        assert (
            get_cuda_graph_batch_size_alignment(gathered_buffer_required=False)
            == cp_size
        )


class TestSailDSparkCapture(TestCase):
    def test_prefill_cp_does_not_shard_draft_queries(self):
        from sglang.srt.model_executor.runner import base_cuda_graph_runner as runner
        from sglang.srt.runtime_context import get_context

        hf = SimpleNamespace(architectures=["DeepseekV4ForCausalLMDSpark"])
        model = SimpleNamespace(
            model_config=SimpleNamespace(hf_config=hf),
            is_draft_worker=True,
            req_to_token_pool=SimpleNamespace(size=16),
            server_args=SimpleNamespace(dllm_algorithm=None),
        )
        buckets = [1, 2, 4, 8, 16]
        with (
            get_context().override_server_args(
                tp_size=32,
                attn_cp_size=32,
                attn_dp_size=1,
                moe_dense_tp_size=1,
                enable_prefill_cp=True,
                enable_cp_decode_attn_tp=False,
                cp_strategy="interleave",
                device="cuda",
                enable_torch_compile=False,
                enable_two_batch_overlap=False,
                cuda_graph_config=SimpleNamespace(
                    decode=SimpleNamespace(backend="full", bs=buckets)
                ),
            ),
            mock.patch.object(runner, "is_sail", return_value=True) as sail,
        ):

            def captures(width, gather=False):
                return runner.get_batch_sizes_to_capture(
                    model, width, gathered_buffer_required=gather
                )[0]

            self.assertEqual(captures(5), buckets)
            self.assertEqual(captures(5, gather=True), buckets)
            self.assertEqual(captures(5, gather=None), buckets)
            self.assertEqual(captures(6, gather=True), buckets)
            with runner.get_parallel().override(attn_tp_size=2, attn_cp_size=16):
                self.assertEqual(captures(6, gather=True), [16])
            model.is_draft_worker = False
            self.assertEqual(captures(6), [16])
            model.is_draft_worker = True
            sail.return_value = False
            self.assertEqual(captures(6), [16])


def test_standard_gqa_gate_uses_pipeline_local_layer_range():
    # PP rank owns layers [23, 46), while the full model has 92 layers.
    assert has_standard_gqa_for_all_local_layers(
        attention_layer_count=23, start_layer=23, end_layer=46
    )
    assert not has_standard_gqa_for_all_local_layers(
        attention_layer_count=22, start_layer=23, end_layer=46
    )


def test_pipeline_attention_metadata_is_indexed_by_global_layer_id():
    layer23 = SimpleNamespace(layer_id=23)
    layer24 = SimpleNamespace(layer_id=24)
    companion24 = object()

    attention, companions = index_attention_layers_by_global_id(
        [layer23, layer24], [None, companion24]
    )

    assert len(attention) == 25
    assert all(layer is None for layer in attention[:23])
    assert attention[23] is layer23
    assert attention[24] is layer24
    assert companions[23] is None
    assert companions[24] is companion24


def test_reuse_tables_pass_through_but_distinct_duplicates_raise():
    looped = SimpleNamespace(layer_id=1)
    companion = object()
    attention_in = [SimpleNamespace(layer_id=0), looped, looped]
    companions_in = [None, companion, companion]

    attention, companions = index_attention_layers_by_global_id(
        attention_in, companions_in
    )

    assert attention is attention_in
    assert companions is companions_in

    with pytest.raises(ValueError, match="duplicate attention layer_id: 2"):
        index_attention_layers_by_global_id(
            [SimpleNamespace(layer_id=2), SimpleNamespace(layer_id=2)], [None, None]
        )


def test_shared_kv_layers_keep_distinct_graph_entries():
    from sglang.srt.layers.radix_attention import RadixAttention

    owner = RadixAttention(4, 16, 1.0, 2, layer_id=0)
    shared = RadixAttention(4, 16, 1.0, 2, layer_id=0, graph_layer_id=1)
    attention, companions = index_attention_layers_by_global_id(
        [owner, shared], [None, None]
    )
    assert attention == [owner, shared]
    assert companions == [None, None]
    assert shared.layer_id == owner.layer_id == 0

    duplicate = RadixAttention(4, 16, 1.0, 2, layer_id=0)
    with pytest.raises(ValueError, match="duplicate attention layer_id: 0"):
        index_attention_layers_by_global_id([owner, duplicate], [None, None])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))


@pytest.mark.parametrize(
    "sail,backend,mode,limit,width,expected",
    [
        (True, "deepep", "auto", 256, 1, [1, 32, 128, 256]),
        (True, "deepep", "low_latency", 256, 2, [1, 32, 128]),
        (True, "deepep", "normal", 256, 1, [1, 32, 128, 256, 512]),
        (False, "deepep", "auto", 256, 1, [1, 32, 128, 256, 512]),
        (True, "none", "auto", 256, 1, [1, 32, 128, 256, 512]),
        (True, "deepep", "auto", None, 1, [1, 32, 128]),
        (True, "deepep", "low_latency", None, 3, [1, 32]),
        (True, "deepep", "normal", None, 1, [1, 32, 128, 256, 512]),
    ],
)
def test_sail_deepep_capture_limit(
    monkeypatch, sail, backend, mode, limit, width, expected
):
    from sglang.srt.environ import envs
    from sglang.srt.layers.moe import utils as moe
    from sglang.srt.model_executor.runner import base_cuda_graph_runner as runner_module
    from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
        get_batch_sizes_to_capture,
    )
    from sglang.srt.runtime_context import get_context

    bound = envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK
    monkeypatch.setattr(bound, "is_set", lambda: limit is not None)
    monkeypatch.setattr(bound, "get", lambda: 128 if limit is None else limit)
    monkeypatch.setattr(runner_module, "is_sail", lambda: sail)
    monkeypatch.setattr(moe, "get_moe_a2a_backend", lambda: moe.MoeA2ABackend(backend))
    monkeypatch.setattr(moe, "get_deepep_mode", lambda: moe.DeepEPMode(mode))
    runner = SimpleNamespace(
        server_args=SimpleNamespace(dllm_algorithm=None),
        req_to_token_pool=SimpleNamespace(size=2048),
    )
    with get_context().override_server_args(
        tp_size=8,
        attn_dp_size=8,
        attn_cp_size=1,
        enable_prefill_cp=False,
        enable_cp_decode_attn_tp=False,
        enable_torch_compile=False,
        enable_two_batch_overlap=False,
        cuda_graph_config=SimpleNamespace(
            decode=SimpleNamespace(backend="default", bs=[1, 32, 128, 256, 512])
        ),
    ):
        assert get_batch_sizes_to_capture(
            runner, width, gathered_buffer_required=False
        ) == (expected, [])
