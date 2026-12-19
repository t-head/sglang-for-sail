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
@pytest.mark.parametrize("layout", ["shared", "distinct", "padded"])
def test_bf16_mtp_snapshots_accept_two_and_graph(batch, branched, layout):
    torch.manual_seed(213 + batch)
    hq, hv, dim, steps = 16, 48, 128, 3
    padded = layout == "padded"
    physical_batch = batch + 2 if padded else batch
    n = physical_batch * steps
    checked_rows = batch + 1 if padded else batch + 2
    packed = (
        torch.randn(n, (2 * hq + hv) * dim, device="cuda", dtype=torch.bfloat16) * 0.2
    )
    q, k, v = packed.split([hq * dim, hq * dim, hv * dim], -1)
    q = q.reshape(1, n, hq, dim)
    k = k.reshape(1, n, hq, dim)
    v = v.reshape(1, n, hv, dim)
    a, b = [torch.randn(n, hv, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    a_log = torch.randn(hv, device="cuda") * 0.3 - 2
    bias = torch.randn(hv, device="cuda", dtype=torch.bfloat16)
    live_slots = torch.arange(1, batch + 1, device="cuda", dtype=torch.int32)
    live_snapshots = live_slots if layout == "shared" else live_slots - 1
    slots = torch.empty(physical_batch, device="cuda", dtype=torch.int32)
    snapshot_slots = torch.empty_like(slots)
    offsets = torch.arange(physical_batch + 1, device="cuda", dtype=torch.int32) * steps
    cu = torch.empty_like(offsets)

    def set_live_count(live):
        slots.fill_(-1)
        slots[:live].copy_(live_slots[:live])
        # Serving routes padded snapshots to an allocated discard row.
        snapshot_slots.fill_(batch + 1)
        snapshot_slots[:live].copy_(live_snapshots[:live])
        cu.copy_(offsets.clamp(max=live * steps))

    set_live_count(batch)
    # Tokens 1 and 2 share parent 0 in the branched tree; neither is the
    # descendant of the other, unlike ordinary sequential verification.
    parents = (
        torch.tensor([[0, 0, 0]] * physical_batch, device="cuda", dtype=torch.int32)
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
            A_log=a_log,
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
            intermediate_state_indices=snapshot_slots,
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
        assert (snapshots[i][live_snapshots.long()] != -7).any()
        untouched = torch.ones(checked_rows, device="cuda", dtype=torch.bool)
        untouched[live_snapshots.long()] = False
        assert (snapshots[i][:checked_rows][untouched] == -7).all()
    # Verify outputs are consumed only for live tokens; padded positions have
    # no cu_seqlens interval and PLA leaves their output storage unspecified.
    torch.testing.assert_close(
        outputs[0][:, : batch * steps],
        outputs[1][:, : batch * steps],
        atol=0.002,
        rtol=0.02,
    )
    # Discard-row contents are irrelevant; compare all real snapshot rows.
    torch.testing.assert_close(
        snapshots[0][:checked_rows], snapshots[1][:checked_rows], atol=0.003, rtol=0.02
    )

    with envs.SGLANG_SAIL_PLA_CUDA.override(True):
        for _ in range(3):
            call(1)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = call(1)
        for replay in range(8):
            live = batch - replay % 2 if padded else batch
            set_live_count(live)
            before_state = states[1].clone()
            before_snapshots = snapshots[1].clone()
            graph.replay()
            with envs.SGLANG_SAIL_PLA_CUDA.override(False):
                expected = call(0)
            torch.cuda.synchronize()
            torch.testing.assert_close(
                actual[:, : live * steps],
                expected[:, : live * steps],
                atol=0.002,
                rtol=0.02,
            )
            torch.testing.assert_close(states[1], before_state, atol=0, rtol=0)
            torch.testing.assert_close(
                snapshots[0][:checked_rows],
                snapshots[1][:checked_rows],
                atol=0.003,
                rtol=0.02,
            )
            untouched = torch.ones(checked_rows, device="cuda", dtype=torch.bool)
            untouched[live_snapshots[:live].long()] = False
            torch.testing.assert_close(
                snapshots[1][:checked_rows][untouched],
                before_snapshots[:checked_rows][untouched],
                atol=0,
                rtol=0,
            )
            # Accept length 2 includes the root/bonus token: commit snapshot 1.
            for i in (0, 1):
                states[i][live_slots[:live].long()] = snapshots[i][
                    live_snapshots[:live].long(), 1
                ]
            torch.testing.assert_close(*states, atol=0.003, rtol=0.02)
            torch.testing.assert_close(
                states[1][[0, -1]], initial[[0, -1]], atol=0, rtol=0
            )


@pytest.mark.parametrize("is_kda", [False, True])
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("snapshot_dtype", [torch.bfloat16, torch.float32])
def test_pla_snapshot_dtype_dispatch(is_kda, state_dtype, snapshot_dtype):
    torch.manual_seed(213)
    gate_dim = 128 if is_kda else 1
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
            a=torch.zeros(3, gate_dim, device="cuda", dtype=q.dtype),
            dt_bias=torch.zeros(
                gate_dim, device="cuda", dtype=torch.float32 if is_kda else q.dtype
            ),
            is_kda=is_kda,
            lower_bound=-5.0 if is_kda else None,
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
        assert spy.call_count == int(state_dtype == snapshot_dtype)
    assert torch.isfinite(output).all() and snapshots[1].abs().sum() > 0
    torch.testing.assert_close(state, before, atol=0, rtol=0)


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("verify", [False, True])
@pytest.mark.parametrize(
    "round_beta,round_state", [(True, False), (False, True), (True, True)]
)
def test_explicit_precision_options_retain_triton(
    state_dtype, verify, round_beta, round_state
):
    torch.manual_seed(716)
    batch, hq, hv, dim = 2, 16, 48, 128
    steps = 3 if verify else 1
    tokens = batch * steps
    q, k = [
        torch.randn(1, tokens, hq, dim, device="cuda", dtype=torch.bfloat16) * 0.2
        for _ in range(2)
    ]
    v = torch.randn(1, tokens, hv, dim, device="cuda", dtype=q.dtype) * 0.2
    a, b = [torch.randn(tokens, hv, device="cuda", dtype=q.dtype) for _ in range(2)]
    a_log = torch.randn(hv, device="cuda") * 0.3 - 2
    bias = torch.randn(hv, device="cuda", dtype=q.dtype)
    slots = torch.tensor([1, 3], device="cuda", dtype=torch.int32)
    cu = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * steps
    initial = (
        torch.randn(batch + 2, hv, dim, dim, device="cuda", dtype=state_dtype) * 0.02
    )
    states = [initial.clone(), initial.clone()]
    snapshots = [
        torch.full(
            (batch + 2, steps, hv, dim, dim), -7.0, device="cuda", dtype=state_dtype
        )
        if verify
        else None
        for _ in range(2)
    ]

    def call(i):
        return ops.fused_sigmoid_gating_delta_rule_update(
            A_log=a_log,
            a=a,
            dt_bias=bias,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            q=q,
            k=k,
            v=v,
            b=b.reshape(1, tokens, hv),
            initial_state_source=states[i],
            initial_state_indices=slots,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu,
            disable_state_update=verify,
            intermediate_states_buffer=snapshots[i],
            intermediate_state_indices=slots if verify else None,
            cache_steps=steps if verify else None,
            round_beta_to_input_dtype=round_beta,
            round_state_to_bf16=round_state,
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
            assert spy.call_count == 0
        torch.testing.assert_close(states[i][[0, 2]], initial[[0, 2]], atol=0, rtol=0)
        if verify:
            torch.testing.assert_close(states[i], initial, atol=0, rtol=0)
    torch.testing.assert_close(*outputs, atol=0, rtol=0)
    torch.testing.assert_close(*states, atol=0, rtol=0)
    if verify:
        torch.testing.assert_close(*snapshots, atol=0, rtol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
