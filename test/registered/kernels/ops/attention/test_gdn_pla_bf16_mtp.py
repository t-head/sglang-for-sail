"""BF16 GDN target verification, intermediate state and accept-two commit."""

from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.attention.linear import fused_sigmoid_gating_recurrent as ops
from sglang.srt.environ import envs
from sglang.srt.utils.device import is_sail
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=40, suite="extra-test-1-gpu-ppu")
pla = pytest.importorskip("pla.decode")
pytestmark = pytest.mark.skipif(not is_sail(), reason="requires SAIL PLA")


@pytest.mark.parametrize("batch", [1, 4, 16, 64])
@pytest.mark.parametrize("branched", [False, True])
def test_bf16_mtp_snapshots_accept_two_and_graph(batch, branched):
    torch.manual_seed(213 + batch)
    hq, hv, dim, steps = 16, 48, 128, 3
    n = batch * steps
    packed = (
        torch.randn(n, (2 * hq + hv) * dim, device="cuda", dtype=torch.bfloat16) * 0.2
    )
    q, k, v = packed.split([hq * dim, hq * dim, hv * dim], -1)
    q = q.reshape(1, n, hq, dim)
    k = k.reshape(1, n, hq, dim)
    v = v.reshape(1, n, hv, dim)
    a, b = [torch.randn(n, hv, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    alog = torch.randn(hv, device="cuda") * 0.3 - 2
    bias = torch.randn(hv, device="cuda", dtype=torch.bfloat16)
    slots = torch.arange(1, batch + 1, device="cuda", dtype=torch.int32)
    cu = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * steps
    # Tokens 1 and 2 share parent 0 in the branched tree; neither is the
    # descendant of the other, unlike ordinary sequential verification.
    parents = (
        torch.tensor([[0, 0, 0]] * batch, device="cuda", dtype=torch.int32)
        if branched
        else None
    )
    initial = (
        torch.randn(batch + 2, hv, dim, dim, device="cuda", dtype=torch.bfloat16) * 0.02
    )
    states = [initial.clone(), initial.clone()]
    snapshots = [
        torch.full(
            (batch + 2, steps, hv, dim, dim), -7.0, device="cuda", dtype=torch.bfloat16
        )
        for _ in range(2)
    ]

    def call(i):
        return ops.fused_sigmoid_gating_delta_rule_update(
            A_log=alog,
            a=a,
            dt_bias=bias,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            q=q,
            k=k,
            v=v,
            b=b.reshape(1, n, hv),
            initial_state_source=states[i],
            initial_state_indices=slots,
            scale=dim**-0.5,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu,
            disable_state_update=True,
            intermediate_states_buffer=snapshots[i],
            intermediate_state_indices=slots,
            cache_steps=steps,
            retrieve_parent_token=parents,
        )

    outputs = []
    for i, enabled in enumerate([False, True]):
        with (
            envs.SGLANG_SAIL_PLA_CUDA.override(enabled),
            patch.object(
                pla,
                "fused_sigmoid_gating_delta_rule_forward_k_last",
                wraps=pla.fused_sigmoid_gating_delta_rule_forward_k_last,
            ) as spy,
        ):
            outputs.append(call(i))
            torch.cuda.synchronize()
            assert spy.call_count == int(enabled)
        torch.testing.assert_close(states[i], initial, atol=0, rtol=0)
        assert (snapshots[i][slots.long()] != -7).any()
        assert (snapshots[i][[0, -1]] == -7).all()
    torch.testing.assert_close(*outputs, atol=0.002, rtol=0.02)
    torch.testing.assert_close(*snapshots, atol=0.003, rtol=0.02)

    with envs.SGLANG_SAIL_PLA_CUDA.override(True):
        for _ in range(3):
            call(1)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = call(1)
        for _ in range(8):
            graph.replay()
            with envs.SGLANG_SAIL_PLA_CUDA.override(False):
                expected = call(0)
            torch.cuda.synchronize()
            torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.02)
            torch.testing.assert_close(*snapshots, atol=0.003, rtol=0.02)
            # Accept length 2 includes the root/bonus token: commit snapshot 1.
            for i in (0, 1):
                states[i][slots.long()] = snapshots[i][slots.long(), 1]
            torch.testing.assert_close(*states, atol=0.003, rtol=0.02)
            torch.testing.assert_close(
                states[1][[0, -1]], initial[[0, -1]], atol=0, rtol=0
            )


@pytest.mark.parametrize(
    "state_dtype,snapshot_dtype",
    [(torch.float32, torch.bfloat16), (torch.bfloat16, torch.float32)],
)
def test_mixed_storage_dtypes_retain_triton_fallback(state_dtype, snapshot_dtype):
    torch.manual_seed(213)
    q = torch.randn(1, 3, 1, 128, device="cuda", dtype=torch.bfloat16)
    state = torch.randn(3, 1, 128, 128, device="cuda", dtype=state_dtype) * 0.02
    before = state.clone()
    snapshots = torch.zeros(3, 3, 1, 128, 128, device="cuda", dtype=snapshot_dtype)
    slots = torch.tensor([1], device="cuda", dtype=torch.int32)
    with (
        envs.SGLANG_SAIL_PLA_CUDA.override(True),
        patch.object(
            pla,
            "fused_sigmoid_gating_delta_rule_forward_k_last",
            wraps=pla.fused_sigmoid_gating_delta_rule_forward_k_last,
        ) as spy,
    ):
        output = ops.fused_sigmoid_gating_delta_rule_update(
            A_log=torch.zeros(1, device="cuda"),
            a=torch.zeros(3, 1, device="cuda", dtype=q.dtype),
            dt_bias=torch.zeros(1, device="cuda"),
            softplus_beta=1.0,
            softplus_threshold=20.0,
            q=q,
            k=q,
            v=q,
            b=torch.zeros(1, 3, 1, device="cuda", dtype=q.dtype),
            initial_state_source=state,
            initial_state_indices=slots,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=torch.tensor([0, 3], device="cuda", dtype=torch.int32),
            disable_state_update=True,
            intermediate_states_buffer=snapshots,
            intermediate_state_indices=slots,
            cache_steps=3,
        )
        torch.cuda.synchronize()
        assert spy.call_count == 0
    assert torch.isfinite(output).all() and snapshots[1].abs().sum() > 0
    torch.testing.assert_close(state, before, atol=0, rtol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
