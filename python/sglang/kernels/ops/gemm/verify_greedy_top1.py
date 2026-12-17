"""Shape-scoped PPU Verify head handoff for greedy batches."""

from contextlib import contextmanager
import os
from pathlib import Path

import torch
import triton

from sglang.kernels.ops.gemm.verify_greedy_top1_native import (
    Driver, K, M, N, PARTS, finalize_dynamic_greedy,
)
from sglang.srt.utils import is_sail


ARTIFACT = Path(__file__).with_name("verify-head-top1.hgbin")
ENABLED = (
    is_sail()
    and os.environ.get("SGLANG_EXPERIMENT_PPU_DSV41_VERIFY_GREEDY_TOP1", "1") == "1"
    and ARTIFACT.is_file()
)
STATES = {}


class GreedyHead:
    def __init__(self, device):
        if not ARTIFACT.is_file():
            raise FileNotFoundError(f"Build the PPU Verify head artifact at {ARTIFACT}")
        self.buffer = torch.empty(M * (N + 2 * PARTS) + 1, dtype=torch.float32, device=device)
        self.logits = self.buffer[: M * N].view(M, N)
        self.partials = self.buffer[M * N : -1].view(torch.int64)
        self.omit = self.buffer[-1:].view(torch.int32)
        self.omit.zero_()
        self.ids = torch.empty((2, M), dtype=torch.int64, device=device)
        self.driver = Driver(ARTIFACT)
        self.kernel = self.driver.kernel("verify_head_dynamic_top1")

    def execute(self, hidden, weight):
        self.driver.run(self.kernel, hidden, weight, self.buffer)
        finalize_dynamic_greedy[(M,)](
            self.partials, self.omit, self.ids[0], self.ids[1],
            PARTS, triton.next_power_of_2(PARTS),
        )
        return self.logits, self.ids


@contextmanager
def arm(device, eligible):
    state = STATES.get(device)
    if not eligible or state is None:
        yield False
        return
    state.omit.fill_(1)
    try:
        yield True
    finally:
        state.omit.zero_()


def try_head(processor, hidden, lm_head, metadata, sample_indices):
    from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method

    if (
        not ENABLED or not metadata.forward_mode.is_target_verify()
        or metadata.extend_return_logprob or sample_indices is not None
        or hidden.shape != (M, K) or hidden.dtype != torch.bfloat16
        or hidden.device.type != "cuda" or not hidden.is_contiguous()
        or torch.cuda.get_device_properties(hidden.device).multi_processor_count != 36
        or processor.valid_vocab_size != N or processor.return_full_logits
        or not processor.use_fp32_lm_head or processor.logit_scale is not None
        or processor.final_logit_softcapping or processor.do_tensor_parallel_all_gather
        or processor.do_tensor_parallel_all_gather_dp_attn or processor.rl_on_policy_target is not None
        or processor.beam_trie_output_head is not None
        or (hasattr(lm_head, "set_lora") and hasattr(lm_head, "apply_lora"))
        or should_apply_lm_head_quant_method(lm_head, getattr(lm_head, "quant_method", None))
    ):
        return None
    weight = getattr(lm_head, "weight", None)
    if (
        weight is None or weight.shape != (N, K) or weight.device != hidden.device
        or weight.dtype != torch.bfloat16 or not weight.is_contiguous()
    ):
        return None
    state = STATES.get(hidden.device)
    if state is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        state = STATES[hidden.device] = GreedyHead(hidden.device)
    return state.execute(hidden, weight)
