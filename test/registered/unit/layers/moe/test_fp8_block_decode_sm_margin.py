import sys
from contextlib import nullcontext
from unittest.mock import patch

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm as runner
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_flags
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _batch(mode: ForwardMode) -> ForwardBatch:
    empty = torch.empty(0, dtype=torch.int32)
    return ForwardBatch(
        forward_mode=mode,
        batch_size=1,
        input_ids=empty,
        req_pool_indices=empty,
        seq_lens=empty,
        out_cache_loc=empty,
        seq_lens_sum=0,
    )


@pytest.fixture
def dispatch_margin():
    empty = torch.empty(0)
    quant_info = runner.FlashInferTrtllmFp8MoeQuantInfo(
        w13_weight=empty,
        w2_weight=empty,
        global_num_experts=32,
        local_expert_offset=0,
        local_num_experts=32,
        intermediate_size=128,
        routing_method_type=0,
        block_quant=True,
        weight_block_k=128,
    )

    with (
        envs.SGLANG_OPT_FP8_BLOCK_DECODE_MOE_SM_MARGIN.override(8),
        get_flags().moe.override(
            runner_backend=MoeRunnerBackend.FLASHINFER_TRTLLM_FP8_BLOCK_DECODE
        ),
        patch.object(
            runner.fp8_block_decode_moe, "is_supported_arch", return_value=True
        ),
        patch.object(
            runner.fp8_block_decode_moe,
            "fp8_block_decode_moe",
            return_value=(empty, empty, empty),
        ) as kernel,
    ):

        def invoke(num_tokens: int) -> int:
            ids = torch.zeros((num_tokens, 1), dtype=torch.int32)
            weights = torch.ones((num_tokens, 1))
            with patch.object(
                runner,
                "_get_routing_for_flashinfer_routed",
                return_value=(ids, weights),
            ):
                result = runner._try_cuda_fp8_block_decode_moe(
                    torch.empty((num_tokens, 256), dtype=torch.bfloat16),
                    None,
                    quant_info,
                    MoeRunnerConfig(),
                )
            assert result is not None
            return kernel.call_args.kwargs["sm_margin"]

        yield invoke


@pytest.mark.parametrize("num_tokens", [1, 4])
@pytest.mark.parametrize(
    "mode,expected",
    [
        (ForwardMode.DECODE, 8),
        (ForwardMode.TARGET_VERIFY, 8),
        (ForwardMode.DRAFT_EXTEND_V2, 8),
        (ForwardMode.EXTEND, 0),
        (ForwardMode.MIXED, 0),
        (ForwardMode.DLLM_EXTEND, 0),
        (ForwardMode.IDLE, 0),
        (ForwardMode.PREBUILT, 0),
    ],
)
def test_small_batch_phase_isolation(dispatch_margin, mode, expected, num_tokens):
    with forward_context(ForwardContext(attn_backend=None), forward_batch=_batch(mode)):
        assert dispatch_margin(num_tokens) == expected


@pytest.mark.parametrize("num_tokens", [5, 16])
@pytest.mark.parametrize(
    "mode", [ForwardMode.DECODE, ForwardMode.TARGET_VERIFY, ForwardMode.DRAFT_EXTEND_V2]
)
def test_large_speculative_batches_keep_full_grid(dispatch_margin, mode, num_tokens):
    with forward_context(ForwardContext(attn_backend=None), forward_batch=_batch(mode)):
        assert dispatch_margin(num_tokens) == 0


@pytest.mark.parametrize("margin", [None, 0])
@pytest.mark.parametrize(
    "mode", [ForwardMode.DECODE, ForwardMode.TARGET_VERIFY, ForwardMode.DRAFT_EXTEND_V2]
)
def test_default_margin_keeps_full_grid(dispatch_margin, mode, margin):
    field = envs.SGLANG_OPT_FP8_BLOCK_DECODE_MOE_SM_MARGIN
    if margin is None:
        field.clear()
    else:
        field.set(margin)
    with forward_context(ForwardContext(attn_backend=None), forward_batch=_batch(mode)):
        assert dispatch_margin(1) == 0


@pytest.mark.parametrize("with_context", [False, True])
def test_missing_phase_keeps_full_grid(dispatch_margin, with_context):
    scope = (
        forward_context(ForwardContext(attn_backend=None))
        if with_context
        else nullcontext()
    )
    with scope:
        assert dispatch_margin(1) == 0


def test_nested_batch_overrides_and_restores_phase(dispatch_margin):
    ctx = ForwardContext(attn_backend=None)
    with forward_context(ctx, forward_batch=_batch(ForwardMode.DECODE)):
        assert dispatch_margin(1) == 8
        with forward_context(ctx, forward_batch=_batch(ForwardMode.EXTEND)):
            with forward_context(ctx):
                assert dispatch_margin(1) == 0
        assert dispatch_margin(1) == 8
    assert dispatch_margin(1) == 0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
