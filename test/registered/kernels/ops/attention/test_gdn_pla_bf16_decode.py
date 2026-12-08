"""Native BF16 packed GDN decode: dispatch, state writes and Graph."""

from contextlib import nullcontext
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.attention.fla import fused_recurrent
from sglang.srt.environ import envs
from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel
from sglang.srt.utils.device import is_sail
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=30, suite="extra-test-1-gpu-ppu")
pla_decode = pytest.importorskip("pla.decode")

pytestmark = pytest.mark.skipif(not is_sail(), reason="requires SAIL PLA")


@pytest.mark.parametrize("batch", [1, 4, 16, 64])
def test_bf16_dispatch_state_and_graph(batch):
    torch.manual_seed(812 + batch)
    hq, hv, dim = 16, 48, 128
    packed = (
        torch.randn(batch, (2 * hq + hv) * dim, device="cuda", dtype=torch.bfloat16)
        * 0.2
    )
    b, a = torch.randn(batch, 2 * hv, device="cuda", dtype=torch.bfloat16).split(hv, -1)
    alog = torch.randn(hv, device="cuda") * 0.3 - 2
    bias = torch.randn(hv, device="cuda", dtype=torch.bfloat16)
    slots = torch.arange(1, batch + 1, device="cuda", dtype=torch.int32)
    initial = (
        torch.randn(batch + 2, hv, dim, dim, device="cuda", dtype=torch.bfloat16) * 0.02
    )
    kernel = TritonGDNKernel()
    args = {
        "A_log": alog,
        "dt_bias": bias,
        "scale": dim**-0.5,
        "cache_indices": slots,
        "num_v_heads": hv,
        "head_v_dim": dim,
    }

    def call(state):
        return kernel.packed_decode(packed, a, b, ssm_states=state, **args)

    reference = initial.clone()
    with envs.SGLANG_SAIL_PLA_CUDA.override(False):
        expected = call(reference)
    native = pla_decode.fused_sigmoid_gating_delta_rule_forward_k_last_packed
    for master, force_triton in [(False, False), (True, False), (True, True)]:
        state = initial.clone()
        with (
            envs.SGLANG_SAIL_PLA_CUDA.override(master),
            (
                patch.object(fused_recurrent, "is_sail", return_value=False)
                if force_triton
                else nullcontext()
            ),
            patch.object(
                pla_decode,
                "fused_sigmoid_gating_delta_rule_forward_k_last_packed",
                wraps=native,
            ) as spy,
        ):
            actual = call(state)
            torch.cuda.synchronize()
            assert spy.call_count == int(master and not force_triton)
        torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.02)
        torch.testing.assert_close(state, reference, atol=0.003, rtol=0.02)
        torch.testing.assert_close(state[[0, -1]], initial[[0, -1]], atol=0, rtol=0)
        assert state.dtype == torch.bfloat16 and torch.isfinite(state).all()

    state = initial.clone()
    reference = initial.clone()
    with envs.SGLANG_SAIL_PLA_CUDA.override(True):
        for _ in range(3):
            call(state)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = call(state)
        state.copy_(initial)
        for _ in range(8):
            graph.replay()
            with envs.SGLANG_SAIL_PLA_CUDA.override(False):
                expected = call(reference)
            torch.cuda.synchronize()
            torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.02)
            torch.testing.assert_close(state, reference, atol=0.003, rtol=0.02)
            torch.testing.assert_close(state[[0, -1]], initial[[0, -1]], atol=0, rtol=0)


@pytest.mark.parametrize("batch", [1, 4, 16, 64])
def test_bf16_nonpacked_decode_state_and_graph(batch):
    from sglang.kernels.ops.attention.linear import (
        fused_sigmoid_gating_recurrent as ops,
    )

    torch.manual_seed(912 + batch)
    hq, hv, dim = 16, 48, 128
    q, k = [
        torch.randn(1, batch, hq, dim, device="cuda", dtype=torch.bfloat16) * 0.2
        for _ in range(2)
    ]
    v = torch.randn(1, batch, hv, dim, device="cuda", dtype=q.dtype) * 0.2
    a, b = [torch.randn(batch, hv, device="cuda", dtype=q.dtype) for _ in range(2)]
    alog = torch.randn(hv, device="cuda") * 0.3 - 2
    bias = torch.randn(hv, device="cuda", dtype=q.dtype)
    slots = torch.arange(1, batch + 1, device="cuda", dtype=torch.int32)
    cu = torch.arange(batch + 1, device="cuda", dtype=torch.int32)
    initial = torch.randn(batch + 2, hv, dim, dim, device="cuda", dtype=q.dtype) * 0.02
    states = [initial.clone(), initial.clone()]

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
            b=b.reshape(1, batch, hv),
            initial_state_source=states[i],
            initial_state_indices=slots,
            scale=dim**-0.5,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu,
            disable_state_update=False,
        )

    outputs = []
    for i, enabled in enumerate([False, True]):
        with (
            envs.SGLANG_SAIL_PLA_CUDA.override(enabled),
            patch.object(
                pla_decode,
                "fused_sigmoid_gating_delta_rule_forward_k_last",
                wraps=pla_decode.fused_sigmoid_gating_delta_rule_forward_k_last,
            ) as spy,
        ):
            outputs.append(call(i))
            torch.cuda.synchronize()
            assert spy.call_count == int(enabled)
        assert not torch.equal(states[i][slots.long()], initial[slots.long()])
        torch.testing.assert_close(states[i][[0, -1]], initial[[0, -1]], atol=0, rtol=0)
    torch.testing.assert_close(*outputs, atol=0.002, rtol=0.02)
    torch.testing.assert_close(*states, atol=0.003, rtol=0.02)

    with envs.SGLANG_SAIL_PLA_CUDA.override(True):
        for _ in range(3):
            call(1)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = call(1)
        for state in states:
            state.copy_(initial)
        for _ in range(8):
            graph.replay()
            with envs.SGLANG_SAIL_PLA_CUDA.override(False):
                expected = call(0)
            torch.cuda.synchronize()
            torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.02)
            torch.testing.assert_close(*states, atol=0.003, rtol=0.02)
            torch.testing.assert_close(
                states[1][[0, -1]], initial[[0, -1]], atol=0, rtol=0
            )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
