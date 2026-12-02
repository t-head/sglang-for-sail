"""Causal-conv input preservation and repeated aliased verify snapshots."""

import sys

import pytest
import torch

from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update
from sglang.test.ci.ci_register import register_cuda_ci, register_ppu_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-large")
# backend-specific: PPU alias-store ordering in the causal-conv verify kernel.
register_ppu_ci(est_time=10, suite="extra-test-1-gpu-ppu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
@pytest.mark.parametrize("draft", [3, 4])
@pytest.mark.parametrize("dim", [128, 6144])
@pytest.mark.parametrize("replay", [False, True])
def test_indirect_conv_preserves_input_and_matches_copy_commit(draft, dim, replay):
    """An indirect input aliases a verify output after the first accept commit."""
    torch.manual_seed(77)
    batch, base = 2, 5
    states = torch.randn(
        base + batch * draft, dim, 3, device="cuda", dtype=torch.bfloat16
    )
    seed = states.clone()
    groups = torch.arange(batch, device="cuda")
    initial = groups + 1
    current = initial.clone()
    reference = states[initial].clone()
    ref_windows = torch.empty(batch, draft, dim, 3, device="cuda", dtype=states.dtype)
    windows = states[base:].view(batch, draft, dim, 3)
    weight = torch.randn(dim, 4, device="cuda", dtype=states.dtype)
    x = torch.randn(batch, draft, dim, device="cuda", dtype=states.dtype).transpose(
        1, 2
    )

    def forward():
        expected = causal_conv1d_update(
            x,
            reference,
            weight,
            activation="silu",
            conv_state_indices=groups,
            intermediate_conv_window=ref_windows,
            intermediate_state_indices=groups,
        )
        actual = causal_conv1d_update(
            x,
            states,
            weight,
            activation="silu",
            conv_state_indices=current,
            intermediate_conv_window=windows,
            intermediate_state_indices=groups,
            skip_state_update=True,
        )
        return expected, actual

    forward()
    graph = None
    if replay:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            expected, actual = forward()
    states.copy_(seed)
    reference.copy_(seed[initial])
    for iteration in range(12):
        x.normal_()
        if graph is None:
            expected, actual = forward()
        else:
            graph.replay()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        # Input-only persistent rows must not be rolled by an indirect verify.
        torch.testing.assert_close(states[:base], seed[:base], rtol=0, atol=0)
        step = iteration % draft
        snapshot = ref_windows[groups, step].clone()
        torch.testing.assert_close(windows[groups, step], snapshot, rtol=0, atol=0)
        reference.copy_(snapshot)
        current.copy_(base + groups * draft + step)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
