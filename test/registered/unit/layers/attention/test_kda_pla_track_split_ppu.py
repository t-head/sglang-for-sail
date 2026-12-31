"""PPU numerical parity tests for two-stage SAIL PLA tracked KDA prefill."""

import unittest

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.linear.kernels import kda_flashkda
from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
from sglang.srt.utils.device import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=10, suite="extra-test-1-gpu-ppu")


@unittest.skipUnless(
    is_sail() and torch.cuda.is_available() and kda_flashkda.ppu_pla_prefill_gate_open(),
    "Requires PPU SAIL PLA prefill kernel",
)
class TestKdaPlaTrackSplitPPU(CustomTestCase):
    def _run_case(self, num_tokens: int, track_chunk_idx_val: int):
        from sglang.kernels.ops.attention.fla.kda import chunk_kda

        torch.manual_seed(0)
        device = torch.device("cuda")
        num_heads, head_dim = 4, 128
        q = torch.randn(
            (1, num_tokens, num_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        g = torch.randn_like(q)
        beta = torch.randn((1, num_tokens, num_heads), dtype=torch.bfloat16, device=device)
        A_log = torch.zeros((1, 1, num_heads, 1), dtype=torch.float32, device=device)
        dt_bias = torch.zeros((num_heads * head_dim,), dtype=torch.float32, device=device)
        init_state = (
            torch.randn((num_heads, head_dim, head_dim), dtype=torch.float32, device=device)
            * 0.1
        )
        lower_bound = -5.0

        # Reference Triton chunk_kda path (same contract as FlashKDA fallback).
        cache_indices = torch.tensor([2], dtype=torch.int32, device=device)
        query_start_loc = torch.tensor([0, num_tokens], dtype=torch.int32, device=device)
        track_chunk_idx = torch.tensor(
            [track_chunk_idx_val], dtype=torch.int32, device=device
        )
        ref_states = torch.zeros(
            (4, num_heads, head_dim, head_dim), dtype=torch.float32, device=device
        )
        ref_states[2].copy_(init_state)
        ref_track_state = torch.zeros(
            (1, num_heads, head_dim, head_dim), dtype=torch.float32, device=device
        )
        ref_out, _ = chunk_kda(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=ref_states,
            initial_state_indices=cache_indices,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=query_start_loc,
            A_log=A_log,
            dt_bias=dt_bias,
            lower_bound=lower_bound,
            beta_is_raw=True,
            output_intermediate_states=True,
            track_state=ref_track_state,
            track_chunk_idx=track_chunk_idx,
        )

        # Two-stage SAIL PLA split path.
        ssm_states = torch.zeros(
            (4, num_heads, head_dim, head_dim), dtype=torch.float32, device=device
        )
        ssm_states[2].copy_(init_state)
        track_state = torch.zeros(
            (1, num_heads, head_dim, head_dim), dtype=torch.float32, device=device
        )
        metadata = ForwardMetadata(
            query_start_loc=query_start_loc,
            mamba_cache_indices=cache_indices,
            track_chunk_idx=track_chunk_idx,
            track_chunk_idx_cpu=[track_chunk_idx_val],
        )
        kernel = kda_flashkda.FlashKDAKernel()
        with envs.SGLANG_SAIL_PLA_TRACK_SPLIT.override(True):
            got_out, got_h = kernel.extend(
                q,
                k,
                v,
                g,
                beta,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                A_log=A_log,
                dt_bias=dt_bias,
                lower_bound=lower_bound,
                beta_is_raw=True,
                extend_seq_lens_cpu=[num_tokens],
                req_pool_indices_cpu=torch.tensor([2], dtype=torch.int64),
                pla_prefill_metadata=metadata,
                return_intermediate_states=True,
                track_state=track_state,
                track_chunk_idx=track_chunk_idx,
            )

        self.assertIsNone(got_h)
        torch.testing.assert_close(got_out, ref_out, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(ssm_states[2], ref_states[2], rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(track_state[0], ref_track_state[0], rtol=2e-2, atol=2e-2)

    def test_split_matches_chunk_kda_with_short_tail_and_nonzero_initial_state(self):
        self._run_case(num_tokens=150, track_chunk_idx_val=2)

    def test_chunk_zero_matches_chunk_kda_with_nonzero_initial_state(self):
        self._run_case(num_tokens=150, track_chunk_idx_val=0)


if __name__ == "__main__":
    unittest.main()
