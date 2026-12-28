# SPDX-License-Identifier: Apache-2.0
"""Numerical & CUDA-Graph tests for PPU KDA lazy-commit & Conv1D verify.

Covers:
  1. Per-CTA folded fast path inside commit_kernel<State, true>.
  2. Fused lazy-commit inside verify_tc_wy_kernel (multi-step,
     multi-layer, partial-batch/paused slots, track crossings, GPU-only flush,
     and CUDA Graph capture + multi-step replay).
  3. Zero-SMEM causal_conv1d_verify_ppu + deduplicated sliding-window
     scratch + fused_conv_window_scatter_with_mask rollback & track snapshot.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import pytest
import torch

from sglang.srt.utils import get_device_sm
from sglang.srt.utils.device import is_sail
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=120, suite="extra-test-1-gpu-ppu")

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_sail() and get_device_sm() >= 89),
    reason="PPU KDA lazy-commit and Conv1D verify tests require SM89+ SAIL PPU",
)


@pytest.fixture(autouse=True)
def _enable_kda_verify_tc_wy(monkeypatch):
    monkeypatch.setenv("SGLANG_SAIL_KDA_VERIFY_TC_WY", "1")


@dataclass
class _MockSpecState:
    conv: List[torch.Tensor]
    temporal: torch.Tensor
    intermediate_conv_window: List[torch.Tensor]
    replayssm_correction: torch.Tensor
    replayssm_normkey: torch.Tensor
    replayssm_decay: torch.Tensor


def _make_dedup_conv_window(
    num_layers: int,
    spec_slots: int,
    draft_tokens: int,
    dim: int,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
):
    phys = torch.zeros(
        (num_layers, spec_slots + 1, draft_tokens + 2, dim),
        dtype=dtype,
        device=device,
    )
    view = phys.as_strided(
        (num_layers, spec_slots + 1, draft_tokens, 3, dim),
        (phys.stride(0), phys.stride(1), dim, dim, 1),
    )
    return phys, view


def _ref_commit_sequential(
    state: torch.Tensor,
    correction: torch.Tensor,
    key: torch.Tensor,
    decay: torch.Tensor,
    indices: torch.Tensor,
    accepts: torch.Tensor,
    tracks: Optional[torch.Tensor] = None,
    steps: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    out = state.clone()
    B = indices.shape[0]
    for b in range(B):
        slot = int(indices[b].item())
        n = int(accepts[b].item())
        if slot < 0 or n <= 0:
            continue
        tr = int(tracks[b].item()) if tracks is not None else -1
        ts = int(steps[b].item()) if steps is not None else -1
        h = out[:, slot].float()  # [L, H, 128, 128]
        for t in range(n):
            d_t = decay[:, slot, :, t, :].unsqueeze(-2)  # [L, H, 1, 128]
            k_t = key[:, slot, :, t, :].unsqueeze(-2)  # [L, H, 1, 128]
            u_t = correction[:, slot, :, t, :].unsqueeze(-1)  # [L, H, 128, 1]
            h = h * d_t + u_t * k_t
            if tr >= 0 and t == ts:
                out[:, tr] = h.to(out.dtype)
        out[:, slot] = h.to(out.dtype)
    return out


# ---------------------------------------------------------------------------
# Per-CTA folded fast path in commit_kernel<State, true>
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_win_a1_commit_track_per_cta_folded(state_dtype):
    from sglang.kernels.jit.kda_replayssm_ppu import commit

    torch.manual_seed(101)
    device = torch.device("cuda:0")
    Layers, Slots, H, L, B = 4, 96, 12, 5, 32

    state_init = (
        torch.randn((Layers, Slots, H, 128, 128), dtype=state_dtype, device=device)
        * 0.25
    )
    correction = (
        torch.randn((Layers, Slots, H, L, 128), dtype=torch.float32, device=device)
        * 0.2
    )
    key = torch.randn((Layers, Slots, H, L, 128), dtype=torch.float32, device=device)
    key = key / (key.norm(dim=-1, keepdim=True) + 1e-6)
    decay = torch.empty(
        (Layers, Slots, H, L, 128), dtype=torch.float32, device=device
    ).uniform_(0.6, 0.99)

    indices = torch.arange(1, B + 1, dtype=torch.int32, device=device)
    indices[-2] = -1  # pad slot
    accepts = torch.randint(1, L + 1, (B,), dtype=torch.int32, device=device)
    accepts[-1] = 0  # zero-accept slot

    tracks = torch.full((B,), -1, dtype=torch.int32, device=device)
    steps = torch.full((B,), -1, dtype=torch.int32, device=device)
    # ~6.25% crossing slots + edge case where track_step >= accept_len
    tracks[0] = 64
    steps[0] = 0
    tracks[7] = 65
    steps[7] = int(accepts[7].item()) - 1
    tracks[15] = 66
    steps[15] = int(accepts[15].item())  # out-of-range step: must not write track slot

    ref = _ref_commit_sequential(
        state_init, correction, key, decay, indices, accepts, tracks, steps
    )

    state_got = state_init.clone()
    commit(state_got, correction, key, decay, indices, accepts, tracks, steps)
    # Also compare untracked slots directly against commit(..., tracks=None)
    # to confirm the per-CTA folded fast path is bitwise identical.
    state_notrack = state_init.clone()
    commit(state_notrack, correction, key, decay, indices, accepts)
    torch.cuda.synchronize()

    if state_dtype == torch.float32:
        max_diff = (state_got - ref).abs().max().item()
        assert max_diff <= 1e-5, f"folded commit FP32 max_diff={max_diff} > 1e-5"
    else:
        # In BF16, folded vs sequential FP32 accumulation differs by ~1e-7,
        # which can round across a BF16 midpoint by at most 1 ULP on ~1/10^7
        # elements; verify tight numerical closeness vs FP32 ref AND bitwise
        # equality vs the untracked folded kernel on all non-tracked slots.
        torch.testing.assert_close(state_got, ref, rtol=1e-2, atol=1e-3)
        for b in range(B):
            slot = int(indices[b].item())
            if slot >= 0 and b not in (0, 7):
                assert torch.equal(state_got[:, slot], state_notrack[:, slot])
    # Verify tracked crossing slots 64 and 65 match bit-exact sequential ref
    assert torch.equal(state_got[:, 64], ref[:, 64]) or (
        state_got[:, 64].float() - ref[:, 64].float()
    ).abs().max().item() <= (1e-5 if state_dtype == torch.float32 else 1e-3)
    assert torch.equal(state_got[:, 65], ref[:, 65]) or (
        state_got[:, 65].float() - ref[:, 65].float()
    ).abs().max().item() <= (1e-5 if state_dtype == torch.float32 else 1e-3)
    # Verify untouched track slot 66 stayed identical to init
    assert torch.equal(state_got[:, 66], state_init[:, 66])
    # Verify pad slot / zero-accept slot remained intact
    assert torch.equal(
        state_got[:, int(indices[-1].item())], state_init[:, int(indices[-1].item())]
    )


def test_win_a1_commit_persistent_track(monkeypatch):
    from sglang.kernels.jit.kda_replayssm_ppu import commit

    monkeypatch.setenv("SGLANG_SAIL_KDA_COMMIT_MAX_CTAS", "32")
    torch.manual_seed(111)
    device = torch.device("cuda:0")
    Layers, Slots, H, L, B = 4, 96, 12, 5, 32
    state_init = (
        torch.randn((Layers, Slots, H, 128, 128), dtype=torch.bfloat16, device=device)
        * 0.25
    )
    correction = (
        torch.randn((Layers, Slots, H, L, 128), dtype=torch.float32, device=device)
        * 0.2
    )
    key = torch.randn((Layers, Slots, H, L, 128), dtype=torch.float32, device=device)
    key = key / (key.norm(dim=-1, keepdim=True) + 1e-6)
    decay = torch.empty(
        (Layers, Slots, H, L, 128), dtype=torch.float32, device=device
    ).uniform_(0.6, 0.99)
    indices = torch.arange(1, B + 1, dtype=torch.int32, device=device)
    accepts = torch.randint(1, L + 1, (B,), dtype=torch.int32, device=device)
    tracks = torch.full((B,), -1, dtype=torch.int32, device=device)
    steps = torch.full((B,), -1, dtype=torch.int32, device=device)
    tracks[0], steps[0] = 64, 0
    tracks[7], steps[7] = 65, int(accepts[7].item()) - 1

    s_track = state_init.clone()
    commit(s_track, correction, key, decay, indices, accepts, tracks, steps)
    s_notrack = state_init.clone()
    commit(s_notrack, correction, key, decay, indices, accepts)
    torch.cuda.synchronize()
    for b in range(B):
        slot = int(indices[b].item())
        if b not in (0, 7):
            assert torch.equal(s_track[:, slot], s_notrack[:, slot])
    # Check tracked slots via sequential fp32
    for b, tr, ts in [(0, 64, 0), (7, 65, int(accepts[7].item()) - 1)]:
        slot = int(indices[b].item())
        h = state_init[:, slot].float()
        for t in range(int(accepts[b].item())):
            h = h * decay[:, slot, :, t, :].unsqueeze(-2) + correction[
                :, slot, :, t, :
            ].unsqueeze(-1) * key[:, slot, :, t, :].unsqueeze(-2)
            if t == ts:
                assert (
                    s_track[:, tr].float() - h.to(torch.bfloat16).float()
                ).abs().max().item() <= 1e-3
        assert (
            s_track[:, slot].float() - h.to(torch.bfloat16).float()
        ).abs().max().item() <= 1e-3


# ---------------------------------------------------------------------------
# Fused Lazy-Commit into verify_tc_wy_kernel
# ---------------------------------------------------------------------------
def _make_verify_inputs(B, T, H, device, seed):
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    N = B * T
    q = (
        torch.randn((1, N, H, 128), dtype=torch.bfloat16, device=device, generator=g)
        * 0.5
    )
    k = (
        torch.randn((1, N, H, 128), dtype=torch.bfloat16, device=device, generator=g)
        * 0.5
    )
    v = (
        torch.randn((1, N, H, 128), dtype=torch.bfloat16, device=device, generator=g)
        * 0.5
    )
    a = (
        torch.randn((1, N, H, 128), dtype=torch.bfloat16, device=device, generator=g)
        * 0.5
    )
    b = torch.randn((1, N, H), dtype=torch.bfloat16, device=device, generator=g) * 0.5
    return q, k, v, a, b


@pytest.mark.parametrize("fast_bf16", [False, True])
def test_win_a2_multistep_multilayer_lazy_commit(fast_bf16, monkeypatch):
    from sglang.kernels.jit.kda_replayssm_ppu import (
        commit,
        flush_pending_kda_commit,
        get_lazy_verify_call_count,
        get_or_create_lazy_commit_table,
        record_pending_lazy_commit,
        reset_lazy_verify_call_count,
        target_verify,
    )

    monkeypatch.delenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT_MIN_BS", raising=False)
    torch.manual_seed(202)
    device = torch.device("cuda:0")
    Layers, Slots, H, T, L, B = 4, 96, 12, 5, 5, 24
    lower_bound = -5.0

    A_log = torch.randn((Layers, H), dtype=torch.float32, device=device) * 0.2
    dt_bias = torch.randn((Layers, H, 128), dtype=torch.float32, device=device) * 0.2
    state_init = (
        torch.randn((Layers, Slots, H, 128, 128), dtype=torch.bfloat16, device=device)
        * 0.2
    )

    # Unfused reference state
    state_ref = state_init.clone()
    corr_ref = torch.zeros(
        (Layers, Slots, H, L, 128), dtype=torch.float32, device=device
    )
    key_ref = torch.zeros_like(corr_ref)
    dec_ref = torch.zeros_like(corr_ref)

    # Fused lazy-commit state
    state_lazy = state_init.clone()
    corr_lazy = torch.zeros_like(corr_ref)
    key_lazy = torch.zeros_like(corr_ref)
    dec_lazy = torch.zeros_like(corr_ref)
    get_or_create_lazy_commit_table(state_lazy, num_slots=Slots, reset=True)
    reset_lazy_verify_call_count(device)

    indices = torch.arange(1, B + 1, dtype=torch.int32, device=device)
    indices[-1] = -1  # pad slot

    for step_idx in range(4):
        q, k, v, a, b = _make_verify_inputs(B, T, H, device, seed=300 + step_idx)
        accepts = torch.randint(1, T + 1, (B,), dtype=torch.int32, device=device)
        accepts[-1] = 1
        tracks = torch.full((B,), -1, dtype=torch.int32, device=device)
        steps = torch.full((B,), -1, dtype=torch.int32, device=device)
        # Include track crossing on different requests each step
        tr_row = step_idx % (B - 1)
        tracks[tr_row] = 60 + step_idx
        steps[tr_row] = min(2, int(accepts[tr_row].item()) - 1)

        # Unfused path
        monkeypatch.setenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT", "0")
        outs_ref = []
        for lyr in range(Layers):
            outs_ref.append(
                target_verify(
                    q=q,
                    k=k,
                    v=v,
                    a=a,
                    b=b,
                    A_log=A_log[lyr],
                    dt_bias=dt_bias[lyr],
                    ssm_states=state_ref[lyr],
                    cache_indices=indices,
                    correction=corr_ref[lyr],
                    key=key_ref[lyr],
                    decay=dec_ref[lyr],
                    lower_bound=lower_bound,
                    fast_bf16=fast_bf16,
                )
            )
        commit(state_ref, corr_ref, key_ref, dec_ref, indices, accepts, tracks, steps)

        # Fused lazy-commit path (B=24 >= default MIN_BS=24)
        monkeypatch.setenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT", "1")
        before_cnt = get_lazy_verify_call_count(device)
        outs_lazy = []
        for lyr in range(Layers):
            outs_lazy.append(
                target_verify(
                    q=q,
                    k=k,
                    v=v,
                    a=a,
                    b=b,
                    A_log=A_log[lyr],
                    dt_bias=dt_bias[lyr],
                    ssm_states=state_lazy[lyr],
                    cache_indices=indices,
                    correction=corr_lazy[lyr],
                    key=key_lazy[lyr],
                    decay=dec_lazy[lyr],
                    lower_bound=lower_bound,
                    fast_bf16=fast_bf16,
                )
            )
        assert get_lazy_verify_call_count(device) == before_cnt + Layers, (
            f"step={step_idx}: expected fused lazy-verify to launch on all {Layers} layers"
        )
        record_pending_lazy_commit(
            temporal=state_lazy,
            correction=corr_lazy,
            normkey=key_lazy,
            decay=dec_lazy,
            indices=indices,
            accepts=accepts,
            tracks=tracks,
            steps=steps,
        )

        torch.cuda.synchronize()
        for lyr in range(Layers):
            diff = (outs_lazy[lyr].float() - outs_ref[lyr].float()).abs().max().item()
            assert diff <= 1e-3, (
                f"step={step_idx} lyr={lyr} fast={fast_bf16} out diff={diff}"
            )

    # Flush final pending commit and verify full state + track slots match
    flush_pending_kda_commit(device)
    torch.cuda.synchronize()
    state_diff = (state_lazy.float() - state_ref.float()).abs().max().item()
    assert state_diff <= 1e-3, f"final state diff={state_diff}"


def test_win_a2_partial_batch_paused_slots_and_flush(monkeypatch):
    from sglang.kernels.jit.kda_replayssm_ppu import (
        commit,
        flush_pending_kda_commit,
        get_lazy_verify_call_count,
        get_or_create_lazy_commit_table,
        has_pending_lazy_commit,
        record_pending_lazy_commit,
        reset_lazy_verify_call_count,
        target_verify,
    )

    monkeypatch.delenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT_MIN_BS", raising=False)
    torch.manual_seed(404)
    device = torch.device("cuda:0")
    Layers, Slots, H, T, L = 3, 96, 12, 5, 5
    lower_bound = -5.0

    A_log = torch.randn((Layers, H), dtype=torch.float32, device=device) * 0.2
    dt_bias = torch.randn((Layers, H, 128), dtype=torch.float32, device=device) * 0.2
    state_init = (
        torch.randn((Layers, Slots, H, 128, 128), dtype=torch.bfloat16, device=device)
        * 0.2
    )

    state_ref, state_lazy = state_init.clone(), state_init.clone()
    corr_ref = torch.zeros(
        (Layers, Slots, H, L, 128), dtype=torch.float32, device=device
    )
    key_ref, dec_ref = torch.zeros_like(corr_ref), torch.zeros_like(corr_ref)
    corr_lazy, key_lazy, dec_lazy = (
        torch.zeros_like(corr_ref),
        torch.zeros_like(corr_ref),
        torch.zeros_like(corr_ref),
    )
    get_or_create_lazy_commit_table(state_lazy, num_slots=Slots, reset=True)
    reset_lazy_verify_call_count(device)

    # Step 0: batch of 32 slots [1..32] (slot 5 crosses track -> slot 70, slot 29 -> slot 71)
    idx0 = torch.arange(1, 33, dtype=torch.int32, device=device)
    acc0 = torch.randint(1, T + 1, (32,), dtype=torch.int32, device=device)
    acc0[4] = 3
    acc0[28] = 4
    tr0 = torch.full((32,), -1, dtype=torch.int32, device=device)
    st0 = torch.full((32,), -1, dtype=torch.int32, device=device)
    tr0[4], st0[4] = 70, 1
    tr0[28], st0[28] = 71, 2
    q0, k0, v0, a0, b0 = _make_verify_inputs(32, T, H, device, seed=500)

    monkeypatch.setenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT", "0")
    for lyr in range(Layers):
        target_verify(
            q=q0,
            k=k0,
            v=v0,
            a=a0,
            b=b0,
            A_log=A_log[lyr],
            dt_bias=dt_bias[lyr],
            ssm_states=state_ref[lyr],
            cache_indices=idx0,
            correction=corr_ref[lyr],
            key=key_ref[lyr],
            decay=dec_ref[lyr],
            lower_bound=lower_bound,
        )
    commit(state_ref, corr_ref, key_ref, dec_ref, idx0, acc0, tr0, st0)

    monkeypatch.setenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT", "1")
    for lyr in range(Layers):
        target_verify(
            q=q0,
            k=k0,
            v=v0,
            a=a0,
            b=b0,
            A_log=A_log[lyr],
            dt_bias=dt_bias[lyr],
            ssm_states=state_lazy[lyr],
            cache_indices=idx0,
            correction=corr_lazy[lyr],
            key=key_lazy[lyr],
            decay=dec_lazy[lyr],
            lower_bound=lower_bound,
        )
    assert get_lazy_verify_call_count(device) == Layers
    record_pending_lazy_commit(
        temporal=state_lazy,
        correction=corr_lazy,
        normkey=key_lazy,
        decay=dec_lazy,
        indices=idx0,
        accepts=acc0,
        tracks=tr0,
        steps=st0,
    )
    assert has_pending_lazy_commit(device)

    # Step 1: partial batch of 24 slots [1..24] (slots [25..32] incl. tracked slot 29 are paused!)
    idx1 = torch.arange(1, 25, dtype=torch.int32, device=device)
    acc1 = torch.randint(1, T + 1, (24,), dtype=torch.int32, device=device)
    q1, k1, v1, a1, b1 = _make_verify_inputs(24, T, H, device, seed=501)

    monkeypatch.setenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT", "0")
    out1_ref = []
    for lyr in range(Layers):
        out1_ref.append(
            target_verify(
                q=q1,
                k=k1,
                v=v1,
                a=a1,
                b=b1,
                A_log=A_log[lyr],
                dt_bias=dt_bias[lyr],
                ssm_states=state_ref[lyr],
                cache_indices=idx1,
                correction=corr_ref[lyr],
                key=key_ref[lyr],
                decay=dec_ref[lyr],
                lower_bound=lower_bound,
            )
        )
    commit(state_ref, corr_ref, key_ref, dec_ref, idx1, acc1)

    monkeypatch.setenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT", "1")
    out1_lazy = []
    for lyr in range(Layers):
        out1_lazy.append(
            target_verify(
                q=q1,
                k=k1,
                v=v1,
                a=a1,
                b=b1,
                A_log=A_log[lyr],
                dt_bias=dt_bias[lyr],
                ssm_states=state_lazy[lyr],
                cache_indices=idx1,
                correction=corr_lazy[lyr],
                key=key_lazy[lyr],
                decay=dec_lazy[lyr],
                lower_bound=lower_bound,
            )
        )
    assert get_lazy_verify_call_count(device) == 2 * Layers
    record_pending_lazy_commit(
        temporal=state_lazy,
        correction=corr_lazy,
        normkey=key_lazy,
        decay=dec_lazy,
        indices=idx1,
        accepts=acc1,
    )

    # Flush ALL pending slots (must flush active [1..24] AND paused [25..32] + track slots 70, 71!)
    flush_pending_kda_commit(device)
    assert not has_pending_lazy_commit(device)
    torch.cuda.synchronize()

    for lyr in range(Layers):
        assert (
            out1_lazy[lyr].float() - out1_ref[lyr].float()
        ).abs().max().item() <= 1e-3
    assert (state_lazy.float() - state_ref.float()).abs().max().item() <= 1e-3

    # Step 2: verify after flush (pending_accept == 0) with previously paused slots
    idx2 = torch.arange(9, 33, dtype=torch.int32, device=device)
    q2, k2, v2, a2, b2 = _make_verify_inputs(24, T, H, device, seed=502)
    monkeypatch.setenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT", "0")
    out2_ref = [
        target_verify(
            q=q2,
            k=k2,
            v=v2,
            a=a2,
            b=b2,
            A_log=A_log[lyr],
            dt_bias=dt_bias[lyr],
            ssm_states=state_ref[lyr],
            cache_indices=idx2,
            correction=corr_ref[lyr],
            key=key_ref[lyr],
            decay=dec_ref[lyr],
            lower_bound=lower_bound,
        )
        for lyr in range(Layers)
    ]
    monkeypatch.setenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT", "1")
    out2_lazy = [
        target_verify(
            q=q2,
            k=k2,
            v=v2,
            a=a2,
            b=b2,
            A_log=A_log[lyr],
            dt_bias=dt_bias[lyr],
            ssm_states=state_lazy[lyr],
            cache_indices=idx2,
            correction=corr_lazy[lyr],
            key=key_lazy[lyr],
            decay=dec_lazy[lyr],
            lower_bound=lower_bound,
        )
        for lyr in range(Layers)
    ]
    assert get_lazy_verify_call_count(device) == 3 * Layers
    torch.cuda.synchronize()
    for lyr in range(Layers):
        assert (
            out2_lazy[lyr].float() - out2_ref[lyr].float()
        ).abs().max().item() <= 1e-3


def test_win_a2_cuda_graph_capture_and_replay(monkeypatch):
    from sglang.kernels.jit.kda_replayssm_ppu import (
        clear_captured_graph_lazy_state,
        commit,
        get_captured_graph_is_lazy,
        get_lazy_verify_call_count,
        get_or_create_lazy_commit_table,
        has_pending_lazy_commit,
        reset_lazy_verify_call_count,
        target_verify,
    )
    from sglang.kernels.ops.attention.linear.kda_replayssm_spec_decode import (
        commit_kda_replayssm_after_verify,
        wait_pending_kda_commit,
    )

    monkeypatch.delenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT_MIN_BS", raising=False)
    torch.manual_seed(606)
    device = torch.device("cuda:0")
    Layers, Slots, H, T, L, B, D = 3, 96, 12, 5, 5, 32, 512
    lower_bound = -5.0

    A_log = torch.randn((Layers, H), dtype=torch.float32, device=device) * 0.2
    dt_bias = torch.randn((Layers, H, 128), dtype=torch.float32, device=device) * 0.2
    state_init = (
        torch.randn((Layers, Slots, H, 128, 128), dtype=torch.bfloat16, device=device)
        * 0.2
    )
    conv_init = torch.randn((Layers, Slots, 3, D), dtype=torch.bfloat16, device=device)

    state_ref = state_init.clone()
    corr_ref = torch.zeros(
        (Layers, Slots, H, L, 128), dtype=torch.float32, device=device
    )
    key_ref, dec_ref = torch.zeros_like(corr_ref), torch.zeros_like(corr_ref)
    conv_ref = conv_init.clone()
    inter_ref = torch.zeros(
        (Layers, B + 1, T, 3, D), dtype=torch.bfloat16, device=device
    )

    state_lazy = state_init.clone()
    corr_lazy, key_lazy, dec_lazy = (
        torch.zeros_like(corr_ref),
        torch.zeros_like(corr_ref),
        torch.zeros_like(corr_ref),
    )
    conv_lazy = conv_init.clone()
    inter_lazy = torch.zeros(
        (Layers, B + 1, T, 3, D), dtype=torch.bfloat16, device=device
    )

    spec_lazy = _MockSpecState(
        conv=[conv_lazy],
        temporal=state_lazy,
        intermediate_conv_window=[inter_lazy],
        replayssm_correction=corr_lazy,
        replayssm_normkey=key_lazy,
        replayssm_decay=dec_lazy,
    )
    get_or_create_lazy_commit_table(state_lazy, num_slots=Slots, reset=True)
    reset_lazy_verify_call_count(device)
    clear_captured_graph_lazy_state(device)

    # Static graph I/O buffers (B=32 >= default MIN_BS=24, with 20 active + 12 pad)
    q_buf, k_buf, v_buf, a_buf, b_buf = _make_verify_inputs(B, T, H, device, seed=700)
    orig_bs = 20
    idx_buf = torch.full((B,), -1, dtype=torch.int32, device=device)
    idx_buf[:orig_bs] = torch.arange(1, orig_bs + 1, dtype=torch.int32, device=device)

    # Warmup & capture CUDA Graph with lazy commit enabled (pending_accept == 0 at capture)
    monkeypatch.setenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT", "1")
    monkeypatch.setenv("SGLANG_SAIL_KDA_COMMIT_OVERLAP", "1")
    for lyr in range(Layers):
        target_verify(
            q=q_buf,
            k=k_buf,
            v=v_buf,
            a=a_buf,
            b=b_buf,
            A_log=A_log[lyr],
            dt_bias=dt_bias[lyr],
            ssm_states=state_lazy[lyr],
            cache_indices=idx_buf,
            correction=corr_lazy[lyr],
            key=key_lazy[lyr],
            decay=dec_lazy[lyr],
            lower_bound=lower_bound,
        )
    assert get_lazy_verify_call_count(device) == Layers
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    graph_outs = []
    with torch.cuda.graph(g):
        for lyr in range(Layers):
            graph_outs.append(
                target_verify(
                    q=q_buf,
                    k=k_buf,
                    v=v_buf,
                    a=a_buf,
                    b=b_buf,
                    A_log=A_log[lyr],
                    dt_bias=dt_bias[lyr],
                    ssm_states=state_lazy[lyr],
                    cache_indices=idx_buf,
                    correction=corr_lazy[lyr],
                    key=key_lazy[lyr],
                    decay=dec_lazy[lyr],
                    lower_bound=lower_bound,
                )
            )
    assert get_captured_graph_is_lazy(device, B) is True

    # Reset state_lazy back to state_init before multi-step graph replay
    state_lazy.copy_(state_init)
    get_or_create_lazy_commit_table(state_lazy, num_slots=Slots, reset=True)

    for step_idx in range(3):
        q, k, v, a, b = _make_verify_inputs(B, T, H, device, seed=710 + step_idx)
        q_buf.copy_(q)
        k_buf.copy_(k)
        v_buf.copy_(v)
        a_buf.copy_(a)
        b_buf.copy_(b)

        # Only the 20 active requests are passed to commit (original_bs=20 / padded_bs=32)
        active_idx = idx_buf[:orig_bs]
        accepts = torch.randint(1, T + 1, (orig_bs,), dtype=torch.int32, device=device)
        last_step = accepts - 1
        tracks = torch.full((orig_bs,), -1, dtype=torch.int32, device=device)
        t_steps = torch.full((orig_bs,), -1, dtype=torch.int32, device=device)
        tracks[step_idx] = 64 + step_idx
        t_steps[step_idx] = 0

        # Populate matching dense conv intermediate scratch
        inter_data = torch.randn(
            (Layers, B + 1, T, 3, D), dtype=torch.bfloat16, device=device
        )
        inter_ref.copy_(inter_data)
        inter_lazy.copy_(inter_data)

        # Replay captured graph (mark_ring_mutated=True mirrors init_forward_metadata_out_graph)
        monkeypatch.setenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT", "1")
        wait_pending_kda_commit(device, flush_lazy=False, mark_ring_mutated=True)
        g.replay()
        commit_kda_replayssm_after_verify(
            spec_state=spec_lazy,
            state_batch_indices=active_idx,
            accept_lens=accepts,
            last_correct_step_indices=last_step,
            mamba_track_indices=tracks,
            mamba_steps_to_track=t_steps,
            verify_batch_size=B,
        )
        assert has_pending_lazy_commit(device), (
            "replay commit must use lazy path even when orig_bs=20 < 24"
        )

        # Unfused eager reference
        monkeypatch.setenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT", "0")
        outs_ref = []
        for lyr in range(Layers):
            outs_ref.append(
                target_verify(
                    q=q,
                    k=k,
                    v=v,
                    a=a,
                    b=b,
                    A_log=A_log[lyr],
                    dt_bias=dt_bias[lyr],
                    ssm_states=state_ref[lyr],
                    cache_indices=idx_buf,
                    correction=corr_ref[lyr],
                    key=key_ref[lyr],
                    decay=dec_ref[lyr],
                    lower_bound=lower_bound,
                )
            )
        commit(
            state_ref, corr_ref, key_ref, dec_ref, active_idx, accepts, tracks, t_steps
        )
        from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
            fused_conv_window_scatter_with_mask,
        )

        fused_conv_window_scatter_with_mask(conv_ref, inter_ref, active_idx, last_step)
        fused_conv_window_scatter_with_mask(conv_ref, inter_ref, tracks, t_steps)

        torch.cuda.synchronize()
        for lyr in range(Layers):
            diff = (
                (
                    graph_outs[lyr][:, : orig_bs * T].float()
                    - outs_ref[lyr][:, : orig_bs * T].float()
                )
                .abs()
                .max()
                .item()
            )
            assert diff <= 1e-3, f"graph step={step_idx} lyr={lyr} out diff={diff}"

    # Final full wait (flushes lazy SSM + waits async conv rollback)
    wait_pending_kda_commit(device, flush_lazy=True)
    torch.cuda.synchronize()
    assert (state_lazy.float() - state_ref.float()).abs().max().item() <= 1e-3
    assert torch.equal(conv_lazy, conv_ref)


@pytest.mark.parametrize("T", [1, 3, 6, 8])
def test_win_a2_cold_start_and_long_ring_lengths(T, monkeypatch):
    """Verify cold-start (H_0 == 0), all prev_n in 1..8 (both TC-fold <= 5 and Phase 0 fallback 6..8), and T in {1,3,6,8}."""
    from sglang.kernels.jit.kda_replayssm_ppu import (
        commit,
        flush_pending_kda_commit,
        get_lazy_verify_call_count,
        get_or_create_lazy_commit_table,
        record_pending_lazy_commit,
        reset_lazy_verify_call_count,
        target_verify,
    )

    monkeypatch.delenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT_MIN_BS", raising=False)
    torch.manual_seed(900 + T)
    device = torch.device("cuda:0")
    Layers, Slots, H, L, B = 2, 96, 12, 8, 24
    lower_bound = -5.0

    A_log = torch.randn((Layers, H), dtype=torch.float32, device=device) * 0.2
    dt_bias = torch.randn((Layers, H, 128), dtype=torch.float32, device=device) * 0.2
    # Start strictly from zero state to exercise cold-start precision
    state_ref = torch.zeros(
        (Layers, Slots, H, 128, 128), dtype=torch.bfloat16, device=device
    )
    state_lazy = torch.zeros_like(state_ref)
    corr_ref = torch.zeros(
        (Layers, Slots, H, L, 128), dtype=torch.float32, device=device
    )
    key_ref, dec_ref = torch.zeros_like(corr_ref), torch.zeros_like(corr_ref)
    corr_lazy = torch.zeros_like(corr_ref)
    key_lazy, dec_lazy = torch.zeros_like(corr_ref), torch.zeros_like(corr_ref)
    get_or_create_lazy_commit_table(state_lazy, num_slots=Slots, reset=True)
    reset_lazy_verify_call_count(device)

    indices = torch.arange(1, B + 1, dtype=torch.int32, device=device)
    indices[-1] = -1  # pad slot

    for step_idx in range(3):
        q, k, v, a, b = _make_verify_inputs(
            B, T, H, device, seed=950 + T * 10 + step_idx
        )
        # Cover every accept length from 1 up to T (exercises both <=5 TC-fold and 6..8 Phase 0)
        accepts = torch.tensor(
            [min(T, (i % T) + 1) for i in range(B - 1)] + [1],
            dtype=torch.int32,
            device=device,
        )
        tracks = torch.full((B,), -1, dtype=torch.int32, device=device)
        t_steps = torch.full((B,), -1, dtype=torch.int32, device=device)
        tracks[0] = 60 + step_idx
        t_steps[0] = 0
        tracks[1] = 66 + step_idx
        t_steps[1] = int(accepts[1].item()) - 1

        monkeypatch.setenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT", "0")
        outs_ref = []
        for lyr in range(Layers):
            outs_ref.append(
                target_verify(
                    q=q,
                    k=k,
                    v=v,
                    a=a,
                    b=b,
                    A_log=A_log[lyr],
                    dt_bias=dt_bias[lyr],
                    ssm_states=state_ref[lyr],
                    cache_indices=indices,
                    correction=corr_ref[lyr],
                    key=key_ref[lyr],
                    decay=dec_ref[lyr],
                    lower_bound=lower_bound,
                )
            )
        commit(state_ref, corr_ref, key_ref, dec_ref, indices, accepts, tracks, t_steps)

        monkeypatch.setenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT", "1")
        before_cnt = get_lazy_verify_call_count(device)
        outs_lazy = []
        for lyr in range(Layers):
            outs_lazy.append(
                target_verify(
                    q=q,
                    k=k,
                    v=v,
                    a=a,
                    b=b,
                    A_log=A_log[lyr],
                    dt_bias=dt_bias[lyr],
                    ssm_states=state_lazy[lyr],
                    cache_indices=indices,
                    correction=corr_lazy[lyr],
                    key=key_lazy[lyr],
                    decay=dec_lazy[lyr],
                    lower_bound=lower_bound,
                )
            )
        assert get_lazy_verify_call_count(device) == before_cnt + Layers
        record_pending_lazy_commit(
            temporal=state_lazy,
            correction=corr_lazy,
            normkey=key_lazy,
            decay=dec_lazy,
            indices=indices,
            accepts=accepts,
            tracks=tracks,
            steps=t_steps,
        )

        torch.cuda.synchronize()
        for lyr in range(Layers):
            torch.testing.assert_close(
                outs_lazy[lyr].float(), outs_ref[lyr].float(), rtol=1e-2, atol=1e-3
            )

    flush_pending_kda_commit(device)
    torch.cuda.synchronize()
    torch.testing.assert_close(
        state_lazy.float(), state_ref.float(), rtol=1e-2, atol=1e-3
    )


def test_win_a2_min_bs_threshold_gating(monkeypatch):
    """Under default MIN_BS=24, lazy-verify counter increments at B>=24 and stays unchanged at B=16."""
    from sglang.kernels.jit.kda_replayssm_ppu import (
        get_last_verify_lazy,
        get_lazy_verify_call_count,
        get_or_create_lazy_commit_table,
        reset_lazy_verify_call_count,
        target_verify,
    )

    monkeypatch.delenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT_MIN_BS", raising=False)
    monkeypatch.setenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT", "1")
    torch.manual_seed(1101)
    device = torch.device("cuda:0")
    Layers, Slots, H, T, L = 2, 64, 12, 5, 5
    lower_bound = -5.0

    A_log = torch.randn((Layers, H), dtype=torch.float32, device=device) * 0.2
    dt_bias = torch.randn((Layers, H, 128), dtype=torch.float32, device=device) * 0.2
    state = (
        torch.randn((Layers, Slots, H, 128, 128), dtype=torch.bfloat16, device=device)
        * 0.2
    )
    corr = torch.zeros((Layers, Slots, H, L, 128), dtype=torch.float32, device=device)
    key, dec = torch.zeros_like(corr), torch.zeros_like(corr)
    get_or_create_lazy_commit_table(state, num_slots=Slots, reset=True)
    reset_lazy_verify_call_count(device)

    for B, expect_lazy in [(16, False), (24, True), (32, True), (16, False)]:
        q, k, v, a, b = _make_verify_inputs(B, T, H, device, seed=1110 + B)
        idx = torch.arange(1, B + 1, dtype=torch.int32, device=device)
        before = get_lazy_verify_call_count(device)
        for lyr in range(Layers):
            target_verify(
                q=q,
                k=k,
                v=v,
                a=a,
                b=b,
                A_log=A_log[lyr],
                dt_bias=dt_bias[lyr],
                ssm_states=state[lyr],
                cache_indices=idx,
                correction=corr[lyr],
                key=key[lyr],
                decay=dec[lyr],
                lower_bound=lower_bound,
            )
        expected_delta = Layers if expect_lazy else 0
        assert get_lazy_verify_call_count(device) == before + expected_delta, (
            f"B={B}: expected delta={expected_delta}"
        )
        assert get_last_verify_lazy(device) is expect_lazy
    get_or_create_lazy_commit_table(state, num_slots=Slots, reset=True)


def test_win_a2_dynamic_bs_transitions_and_padded_batch(monkeypatch):
    """Multi-step B=32 -> B=16 -> (orig=20/padded=32) -> B=32 transitions with default MIN_BS=24."""
    from sglang.kernels.jit.kda_replayssm_ppu import (
        commit,
        get_lazy_verify_call_count,
        get_or_create_lazy_commit_table,
        has_pending_lazy_commit,
        reset_lazy_verify_call_count,
        target_verify,
    )
    from sglang.kernels.ops.attention.linear.kda_replayssm_spec_decode import (
        commit_kda_replayssm_after_verify,
        wait_pending_kda_commit,
    )
    from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
        fused_conv_window_scatter_with_mask,
    )

    monkeypatch.delenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT_MIN_BS", raising=False)
    monkeypatch.setenv("SGLANG_SAIL_KDA_COMMIT_OVERLAP", "1")
    torch.manual_seed(1202)
    device = torch.device("cuda:0")
    Layers, Slots, H, T, L, D = 3, 96, 12, 5, 5, 256
    lower_bound = -5.0

    A_log = torch.randn((Layers, H), dtype=torch.float32, device=device) * 0.2
    dt_bias = torch.randn((Layers, H, 128), dtype=torch.float32, device=device) * 0.2
    state_init = (
        torch.randn((Layers, Slots, H, 128, 128), dtype=torch.bfloat16, device=device)
        * 0.2
    )
    conv_init = torch.randn((Layers, Slots, 3, D), dtype=torch.bfloat16, device=device)

    state_ref, state_lazy = state_init.clone(), state_init.clone()
    corr_ref = torch.zeros(
        (Layers, Slots, H, L, 128), dtype=torch.float32, device=device
    )
    key_ref, dec_ref = torch.zeros_like(corr_ref), torch.zeros_like(corr_ref)
    corr_lazy, key_lazy, dec_lazy = (
        torch.zeros_like(corr_ref),
        torch.zeros_like(corr_ref),
        torch.zeros_like(corr_ref),
    )
    conv_ref, conv_lazy = conv_init.clone(), conv_init.clone()
    inter_ref = torch.zeros((Layers, 33, T, 3, D), dtype=torch.bfloat16, device=device)
    inter_lazy = torch.zeros_like(inter_ref)

    spec_lazy = _MockSpecState(
        conv=[conv_lazy],
        temporal=state_lazy,
        intermediate_conv_window=[inter_lazy],
        replayssm_correction=corr_lazy,
        replayssm_normkey=key_lazy,
        replayssm_decay=dec_lazy,
    )
    tbl = get_or_create_lazy_commit_table(state_lazy, num_slots=Slots, reset=True)
    reset_lazy_verify_call_count(device)

    # Sequence of (padded_bs, active_bs, expect_lazy)
    schedule = [
        (32, 32, True),  # Step 0: full lazy
        (16, 16, False),  # Step 1: flush + non-lazy eager
        (32, 20, True),  # Step 2: padded=32 / original=20 (active < 24, padded >= 24)
        (32, 32, True),  # Step 3: consume Step 2's 20 pending commits
    ]

    for step_idx, (padded_bs, active_bs, expect_lazy) in enumerate(schedule):
        q, k, v, a, b = _make_verify_inputs(
            padded_bs, T, H, device, seed=1250 + step_idx
        )
        idx_full = torch.full((padded_bs,), -1, dtype=torch.int32, device=device)
        idx_full[:active_bs] = torch.arange(
            1, active_bs + 1, dtype=torch.int32, device=device
        )
        idx_active = idx_full[:active_bs]
        accepts = torch.randint(
            1, T + 1, (active_bs,), dtype=torch.int32, device=device
        )
        last_step = accepts - 1
        tracks = torch.full((active_bs,), -1, dtype=torch.int32, device=device)
        t_steps = torch.full((active_bs,), -1, dtype=torch.int32, device=device)
        tracks[step_idx] = 64 + step_idx
        t_steps[step_idx] = min(1, int(accepts[step_idx].item()) - 1)

        inter_data = torch.randn(
            (Layers, 33, T, 3, D), dtype=torch.bfloat16, device=device
        )
        inter_ref.copy_(inter_data)
        inter_lazy.copy_(inter_data)

        # Unfused reference
        monkeypatch.setenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT", "0")
        outs_ref = [
            target_verify(
                q=q,
                k=k,
                v=v,
                a=a,
                b=b,
                A_log=A_log[lyr],
                dt_bias=dt_bias[lyr],
                ssm_states=state_ref[lyr],
                cache_indices=idx_full,
                correction=corr_ref[lyr],
                key=key_ref[lyr],
                decay=dec_ref[lyr],
                lower_bound=lower_bound,
            )
            for lyr in range(Layers)
        ]
        commit(
            state_ref, corr_ref, key_ref, dec_ref, idx_active, accepts, tracks, t_steps
        )
        fused_conv_window_scatter_with_mask(conv_ref, inter_ref, idx_active, last_step)
        fused_conv_window_scatter_with_mask(conv_ref, inter_ref, tracks, t_steps)

        # Dynamic lazy/non-lazy path
        monkeypatch.setenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT", "1")
        wait_pending_kda_commit(device, flush_lazy=not expect_lazy)
        before_cnt = get_lazy_verify_call_count(device)
        outs_lazy = [
            target_verify(
                q=q,
                k=k,
                v=v,
                a=a,
                b=b,
                A_log=A_log[lyr],
                dt_bias=dt_bias[lyr],
                ssm_states=state_lazy[lyr],
                cache_indices=idx_full,
                correction=corr_lazy[lyr],
                key=key_lazy[lyr],
                decay=dec_lazy[lyr],
                lower_bound=lower_bound,
            )
            for lyr in range(Layers)
        ]
        assert get_lazy_verify_call_count(device) == before_cnt + (
            Layers if expect_lazy else 0
        )
        commit_kda_replayssm_after_verify(
            spec_state=spec_lazy,
            state_batch_indices=idx_active,
            accept_lens=accepts,
            last_correct_step_indices=last_step,
            mamba_track_indices=tracks,
            mamba_steps_to_track=t_steps,
            verify_batch_size=padded_bs,
        )
        assert has_pending_lazy_commit(device) is expect_lazy
        # Slot 0 (padding slot) must never acquire pending entries
        assert int(tbl.pending_accept[0].item()) == 0

        torch.cuda.synchronize()
        for lyr in range(Layers):
            diff = (
                (
                    outs_lazy[lyr][:, : active_bs * T].float()
                    - outs_ref[lyr][:, : active_bs * T].float()
                )
                .abs()
                .max()
                .item()
            )
            assert diff <= 1e-3, (
                f"step={step_idx} padded={padded_bs} active={active_bs} diff={diff}"
            )

    wait_pending_kda_commit(device, flush_lazy=True)
    torch.cuda.synchronize()
    assert (state_lazy.float() - state_ref.float()).abs().max().item() <= 1e-3
    assert torch.equal(conv_lazy, conv_ref)


def test_win_a2_slot_free_and_track_slot_reuse_no_clobber(monkeypatch):
    """Freeing a paused slot with pending_track must flush & clear (0,-1,-1) so reused track/active slots are never clobbered."""
    from sglang.kernels.jit.kda_replayssm_ppu import (
        commit,
        flush_pending_kda_commit,
        get_lazy_verify_call_count,
        get_or_create_lazy_commit_table,
        has_pending_lazy_commit,
        record_pending_lazy_commit,
        reset_lazy_verify_call_count,
        target_verify,
    )
    from sglang.srt.mem_cache.memory_pool import _flush_pending_kda_for_slot_op

    monkeypatch.delenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT_MIN_BS", raising=False)
    monkeypatch.setenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT", "1")
    monkeypatch.setenv("SGLANG_SAIL_KDA_SELECTIVE_SLOT_FLUSH", "1")
    torch.manual_seed(1303)
    device = torch.device("cuda:0")
    Layers, Slots, H, T, L, B = 2, 96, 12, 5, 5, 24
    lower_bound = -5.0

    A_log = torch.randn((Layers, H), dtype=torch.float32, device=device) * 0.2
    dt_bias = torch.randn((Layers, H, 128), dtype=torch.float32, device=device) * 0.2
    state_init = (
        torch.randn((Layers, Slots, H, 128, 128), dtype=torch.bfloat16, device=device)
        * 0.2
    )

    state_lazy = state_init.clone()
    corr_lazy = torch.zeros(
        (Layers, Slots, H, L, 128), dtype=torch.float32, device=device
    )
    key_lazy, dec_lazy = torch.zeros_like(corr_lazy), torch.zeros_like(corr_lazy)
    tbl = get_or_create_lazy_commit_table(state_lazy, num_slots=Slots, reset=True)
    reset_lazy_verify_call_count(device)

    # Step 0: Request A owns slot s_A=3 and crosses track -> t_slot=70
    s_A, t_slot = 3, 70
    idx0 = torch.arange(1, B + 1, dtype=torch.int32, device=device)
    acc0 = torch.randint(2, T + 1, (B,), dtype=torch.int32, device=device)
    tr0 = torch.full((B,), -1, dtype=torch.int32, device=device)
    st0 = torch.full((B,), -1, dtype=torch.int32, device=device)
    tr0[s_A - 1] = t_slot
    st0[s_A - 1] = 1
    q0, k0, v0, a0, b0 = _make_verify_inputs(B, T, H, device, seed=1310)

    # Build true unfused Step-0 reference BEFORE eviction so we can verify both:
    # (1) evicted Request A (s_A) & t_slot are selectively flushed & cleared, and
    # (2) remaining 23 active slots STAY pending and fuse cleanly into Step 1!
    state_ref = state_init.clone()
    corr_ref = torch.zeros_like(corr_lazy)
    key_ref, dec_ref = torch.zeros_like(corr_lazy), torch.zeros_like(corr_lazy)
    monkeypatch.setenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT", "0")
    for lyr in range(Layers):
        target_verify(
            q=q0,
            k=k0,
            v=v0,
            a=a0,
            b=b0,
            A_log=A_log[lyr],
            dt_bias=dt_bias[lyr],
            ssm_states=state_ref[lyr],
            cache_indices=idx0,
            correction=corr_ref[lyr],
            key=key_ref[lyr],
            decay=dec_ref[lyr],
            lower_bound=lower_bound,
        )
    commit(state_ref, corr_ref, key_ref, dec_ref, idx0, acc0, tr0, st0)

    monkeypatch.setenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT", "1")
    for lyr in range(Layers):
        target_verify(
            q=q0,
            k=k0,
            v=v0,
            a=a0,
            b=b0,
            A_log=A_log[lyr],
            dt_bias=dt_bias[lyr],
            ssm_states=state_lazy[lyr],
            cache_indices=idx0,
            correction=corr_lazy[lyr],
            key=key_lazy[lyr],
            decay=dec_lazy[lyr],
            lower_bound=lower_bound,
        )
    assert get_lazy_verify_call_count(device) == Layers
    record_pending_lazy_commit(
        temporal=state_lazy,
        correction=corr_lazy,
        normkey=key_lazy,
        decay=dec_lazy,
        indices=idx0,
        accepts=acc0,
        tracks=tr0,
        steps=st0,
    )
    assert has_pending_lazy_commit(device)
    assert int(tbl.pending_accept[s_A].item()) == int(acc0[s_A - 1].item())
    assert int(tbl.pending_track[s_A].item()) == t_slot

    # Evict/free Request A's active slot s_A and track slot t_slot via memory_pool hook.
    # Selective per-slot flush must commit & clear s_A / t_slot while leaving the
    # remaining 23 active slots pending!
    freed = torch.tensor([s_A, t_slot], dtype=torch.int32, device=device)
    _flush_pending_kda_for_slot_op(device, temporal=state_lazy, slots=freed)
    assert has_pending_lazy_commit(device)
    assert int(tbl.pending_accept[s_A].item()) == 0
    assert int(tbl.pending_track[s_A].item()) == -1
    assert int(tbl.pending_track_step[s_A].item()) == -1
    assert int(tbl.pending_accept[t_slot].item()) == 0
    assert int(tbl.pending_track[t_slot].item()) == -1
    # Verify remaining active slots kept their pending_accept intact.
    for other_slot in (1, 2, 4, B):
        assert int(tbl.pending_accept[other_slot].item()) == int(
            acc0[other_slot - 1].item()
        )
    # Verify s_A and t_slot were committed BEFORE overwrite.
    assert (
        state_lazy[:, s_A].float() - state_ref[:, s_A].float()
    ).abs().max().item() <= 1e-3
    assert (
        state_lazy[:, t_slot].float() - state_ref[:, t_slot].float()
    ).abs().max().item() <= 1e-3

    # Request B now stores its own prefix-cache checkpoint in reused track slot t_slot,
    # and Request C reuses slot s_A with freshly initialized state init_C.
    sentinel_B = (
        torch.randn((Layers, H, 128, 128), dtype=torch.bfloat16, device=device) * 0.3
    )
    init_C = (
        torch.randn((Layers, H, 128, 128), dtype=torch.bfloat16, device=device) * 0.25
    )
    state_lazy[:, t_slot].copy_(sentinel_B)
    state_lazy[:, s_A].copy_(init_C)
    state_ref[:, t_slot].copy_(sentinel_B)
    state_ref[:, s_A].copy_(init_C)

    q1, k1, v1, a1, b1 = _make_verify_inputs(B, T, H, device, seed=1320)
    acc1 = torch.randint(1, T + 1, (B,), dtype=torch.int32, device=device)

    monkeypatch.setenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT", "0")
    outs_ref = [
        target_verify(
            q=q1,
            k=k1,
            v=v1,
            a=a1,
            b=b1,
            A_log=A_log[lyr],
            dt_bias=dt_bias[lyr],
            ssm_states=state_ref[lyr],
            cache_indices=idx0,
            correction=corr_ref[lyr],
            key=key_ref[lyr],
            decay=dec_ref[lyr],
            lower_bound=lower_bound,
        )
        for lyr in range(Layers)
    ]
    commit(state_ref, corr_ref, key_ref, dec_ref, idx0, acc1)

    monkeypatch.setenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT", "1")
    outs_lazy = [
        target_verify(
            q=q1,
            k=k1,
            v=v1,
            a=a1,
            b=b1,
            A_log=A_log[lyr],
            dt_bias=dt_bias[lyr],
            ssm_states=state_lazy[lyr],
            cache_indices=idx0,
            correction=corr_lazy[lyr],
            key=key_lazy[lyr],
            decay=dec_lazy[lyr],
            lower_bound=lower_bound,
        )
        for lyr in range(Layers)
    ]
    assert get_lazy_verify_call_count(device) == 2 * Layers
    record_pending_lazy_commit(
        temporal=state_lazy,
        correction=corr_lazy,
        normkey=key_lazy,
        decay=dec_lazy,
        indices=idx0,
        accepts=acc1,
    )
    flush_pending_kda_commit(device)
    torch.cuda.synchronize()

    # Request B's reused track slot must be completely untouched, Request C's slot s_A
    # AND all 23 remaining active slots must match the clean 2-step unfused reference!
    assert torch.equal(state_lazy[:, t_slot], sentinel_B)
    for lyr in range(Layers):
        assert (
            outs_lazy[lyr].float() - outs_ref[lyr].float()
        ).abs().max().item() <= 1e-3
    assert (
        state_lazy[:, 1 : B + 1].float() - state_ref[:, 1 : B + 1].float()
    ).abs().max().item() <= 1e-3


def test_win_a2_selective_flush_track_target_only_and_rollback(monkeypatch):
    """Freeing ONLY a track slot t_slot must flush the active slot whose pending_track==t_slot; rollback env restores full flush."""
    from sglang.kernels.jit.kda_replayssm_ppu import (
        commit,
        flush_pending_kda_commit,
        get_or_create_lazy_commit_table,
        has_pending_lazy_commit,
        record_pending_lazy_commit,
        target_verify,
    )
    from sglang.srt.mem_cache.memory_pool import _flush_pending_kda_for_slot_op

    monkeypatch.delenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT_MIN_BS", raising=False)
    monkeypatch.setenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT", "1")
    monkeypatch.setenv("SGLANG_SAIL_KDA_SELECTIVE_SLOT_FLUSH", "1")
    torch.manual_seed(1404)
    device = torch.device("cuda:0")
    Layers, Slots, H, T, L, B = 2, 96, 12, 5, 5, 24
    lower_bound = -5.0

    A_log = torch.randn((Layers, H), dtype=torch.float32, device=device) * 0.2
    dt_bias = torch.randn((Layers, H, 128), dtype=torch.float32, device=device) * 0.2
    state_init = (
        torch.randn((Layers, Slots, H, 128, 128), dtype=torch.bfloat16, device=device)
        * 0.2
    )

    state_lazy = state_init.clone()
    corr_lazy = torch.zeros(
        (Layers, Slots, H, L, 128), dtype=torch.float32, device=device
    )
    key_lazy, dec_lazy = torch.zeros_like(corr_lazy), torch.zeros_like(corr_lazy)
    tbl = get_or_create_lazy_commit_table(state_lazy, num_slots=Slots, reset=True)

    s_A, t_slot = 5, 72
    idx0 = torch.arange(1, B + 1, dtype=torch.int32, device=device)
    acc0 = torch.randint(2, T + 1, (B,), dtype=torch.int32, device=device)
    tr0 = torch.full((B,), -1, dtype=torch.int32, device=device)
    st0 = torch.full((B,), -1, dtype=torch.int32, device=device)
    tr0[s_A - 1] = t_slot
    st0[s_A - 1] = 1
    q0, k0, v0, a0, b0 = _make_verify_inputs(B, T, H, device, seed=1410)

    state_ref = state_init.clone()
    corr_ref = torch.zeros_like(corr_lazy)
    key_ref, dec_ref = torch.zeros_like(corr_lazy), torch.zeros_like(corr_lazy)
    monkeypatch.setenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT", "0")
    for lyr in range(Layers):
        target_verify(
            q=q0,
            k=k0,
            v=v0,
            a=a0,
            b=b0,
            A_log=A_log[lyr],
            dt_bias=dt_bias[lyr],
            ssm_states=state_ref[lyr],
            cache_indices=idx0,
            correction=corr_ref[lyr],
            key=key_ref[lyr],
            decay=dec_ref[lyr],
            lower_bound=lower_bound,
        )
    commit(state_ref, corr_ref, key_ref, dec_ref, idx0, acc0, tr0, st0)

    monkeypatch.setenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT", "1")
    for lyr in range(Layers):
        target_verify(
            q=q0,
            k=k0,
            v=v0,
            a=a0,
            b=b0,
            A_log=A_log[lyr],
            dt_bias=dt_bias[lyr],
            ssm_states=state_lazy[lyr],
            cache_indices=idx0,
            correction=corr_lazy[lyr],
            key=key_lazy[lyr],
            decay=dec_lazy[lyr],
            lower_bound=lower_bound,
        )
    record_pending_lazy_commit(
        temporal=state_lazy,
        correction=corr_lazy,
        normkey=key_lazy,
        decay=dec_lazy,
        indices=idx0,
        accepts=acc0,
        tracks=tr0,
        steps=st0,
    )

    # Pass ONLY [t_slot] (NOT s_A!) -> kernel must detect pending_track[s_A] == t_slot
    # and flush s_A + write t_slot snapshot while leaving slot 1..4, 6..24 pending!
    _flush_pending_kda_for_slot_op(
        device,
        temporal=state_lazy,
        slots=torch.tensor([t_slot], dtype=torch.int32, device=device),
    )
    torch.cuda.synchronize()
    assert has_pending_lazy_commit(device)
    assert int(tbl.pending_accept[s_A].item()) == 0
    assert int(tbl.pending_track[s_A].item()) == -1
    assert int(tbl.pending_accept[1].item()) == int(acc0[0].item())
    assert (
        state_lazy[:, s_A].float() - state_ref[:, s_A].float()
    ).abs().max().item() <= 1e-3
    assert (
        state_lazy[:, t_slot].float() - state_ref[:, t_slot].float()
    ).abs().max().item() <= 1e-3

    # Rollback switch SGLANG_SAIL_KDA_SELECTIVE_SLOT_FLUSH=0 flushes everything immediately.
    monkeypatch.setenv("SGLANG_SAIL_KDA_SELECTIVE_SLOT_FLUSH", "0")
    _flush_pending_kda_for_slot_op(
        device,
        temporal=state_lazy,
        slots=torch.tensor([1], dtype=torch.int32, device=device),
    )
    assert not has_pending_lazy_commit(device)
    assert (
        state_lazy[:, 1 : B + 1].float() - state_ref[:, 1 : B + 1].float()
    ).abs().max().item() <= 1e-3
    flush_pending_kda_commit(device)


def test_win_a2_selective_flush_bool_mask_and_empty_event_safety(monkeypatch):
    """Boolean masks must fall back to full flush (not cast to [0,1]); empty-slot event drain must not poison _LAST_VERIFY_LAZY."""
    from sglang.kernels.jit.kda_replayssm_ppu import (
        flush_pending_kda_commit,
        get_kda_replayssm_state,
        get_last_verify_lazy,
        get_or_create_lazy_commit_table,
        has_pending_lazy_commit,
        record_pending_lazy_commit,
        set_last_verify_lazy,
        target_verify,
    )
    from sglang.srt.mem_cache.memory_pool import _flush_pending_kda_for_slot_op

    monkeypatch.delenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT_MIN_BS", raising=False)
    monkeypatch.setenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT", "1")
    monkeypatch.setenv("SGLANG_SAIL_KDA_SELECTIVE_SLOT_FLUSH", "1")
    torch.manual_seed(1455)
    device = torch.device("cuda:0")
    Layers, Slots, H, T, L, B = 2, 96, 12, 5, 5, 24

    A_log = torch.randn((Layers, H), dtype=torch.float32, device=device) * 0.2
    dt_bias = torch.randn((Layers, H, 128), dtype=torch.float32, device=device) * 0.2
    state_lazy = (
        torch.randn((Layers, Slots, H, 128, 128), dtype=torch.bfloat16, device=device)
        * 0.2
    )
    corr_lazy = torch.zeros(
        (Layers, Slots, H, L, 128), dtype=torch.float32, device=device
    )
    key_lazy, dec_lazy = torch.zeros_like(corr_lazy), torch.zeros_like(corr_lazy)
    tbl = get_or_create_lazy_commit_table(state_lazy, num_slots=Slots, reset=True)

    idx0 = torch.arange(1, B + 1, dtype=torch.int32, device=device)
    acc0 = torch.full((B,), 3, dtype=torch.int32, device=device)
    q0, k0, v0, a0, b0 = _make_verify_inputs(B, T, H, device, seed=1456)
    for lyr in range(Layers):
        target_verify(
            q=q0,
            k=k0,
            v=v0,
            a=a0,
            b=b0,
            A_log=A_log[lyr],
            dt_bias=dt_bias[lyr],
            ssm_states=state_lazy[lyr],
            cache_indices=idx0,
            correction=corr_lazy[lyr],
            key=key_lazy[lyr],
            decay=dec_lazy[lyr],
            lower_bound=-5.0,
        )
    record_pending_lazy_commit(
        temporal=state_lazy,
        correction=corr_lazy,
        normkey=key_lazy,
        decay=dec_lazy,
        indices=idx0,
        accepts=acc0,
    )

    # (1) Passing a torch.bool mask must NOT cast to [0, 1] and miss slot 5 -> must fall back to full flush.
    mask = torch.zeros((Slots,), dtype=torch.bool, device=device)
    mask[5] = True
    flush_pending_kda_commit(device, temporal=state_lazy, slots=mask)
    assert not has_pending_lazy_commit(device)
    assert int(tbl.pending_accept[5].item()) == 0

    # (2) Empty-slot flush while an async commit event is pending must NOT flip last_verify_lazy from False to True.
    set_last_verify_lazy(device, False)
    ev = torch.cuda.Event()
    ev.record(torch.cuda.current_stream(device))
    pending_events = get_kda_replayssm_state().pending_commit_events
    pending_events[0] = ev
    _flush_pending_kda_for_slot_op(
        device,
        temporal=state_lazy,
        slots=torch.empty((0,), dtype=torch.int64, device=device),
    )
    assert 0 not in pending_events
    assert get_last_verify_lazy(device) is False


def test_win_a2_direct_api_b2_generation_safety(monkeypatch):
    """Direct target_verify -> commit_kda_replayssm_after_verify (no pre-verify call) cannot hit B2, and mid-verify flush fails fast."""
    from sglang.kernels.jit.kda_replayssm_ppu import (
        commit,
        flush_pending_kda_commit,
        get_last_verify_lazy,
        get_lazy_verify_call_count,
        get_or_create_lazy_commit_table,
        has_pending_lazy_commit,
        is_lazy_verify_ring_mutated,
        reset_lazy_verify_call_count,
        set_last_verify_lazy,
        target_verify,
    )
    from sglang.kernels.ops.attention.linear.kda_replayssm_spec_decode import (
        commit_kda_replayssm_after_verify,
        wait_pending_kda_commit,
    )

    monkeypatch.delenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT_MIN_BS", raising=False)
    monkeypatch.setenv("SGLANG_SAIL_KDA_COMMIT_OVERLAP", "0")
    torch.manual_seed(1404)
    device = torch.device("cuda:0")
    Layers, Slots, H, T, L, B, D = 2, 64, 12, 5, 5, 24, 256
    lower_bound = -5.0

    A_log = torch.randn((Layers, H), dtype=torch.float32, device=device) * 0.2
    dt_bias = torch.randn((Layers, H, 128), dtype=torch.float32, device=device) * 0.2
    state_init = (
        torch.randn((Layers, Slots, H, 128, 128), dtype=torch.bfloat16, device=device)
        * 0.2
    )
    conv_init = torch.randn((Layers, Slots, 3, D), dtype=torch.bfloat16, device=device)

    state_ref, state_lazy = state_init.clone(), state_init.clone()
    corr_ref = torch.zeros(
        (Layers, Slots, H, L, 128), dtype=torch.float32, device=device
    )
    key_ref, dec_ref = torch.zeros_like(corr_ref), torch.zeros_like(corr_ref)
    corr_lazy, key_lazy, dec_lazy = (
        torch.zeros_like(corr_ref),
        torch.zeros_like(corr_ref),
        torch.zeros_like(corr_ref),
    )
    conv_lazy = conv_init.clone()
    inter_lazy = torch.zeros(
        (Layers, B + 1, T, 3, D), dtype=torch.bfloat16, device=device
    )
    spec_lazy = _MockSpecState(
        conv=[conv_lazy],
        temporal=state_lazy,
        intermediate_conv_window=[inter_lazy],
        replayssm_correction=corr_lazy,
        replayssm_normkey=key_lazy,
        replayssm_decay=dec_lazy,
    )
    get_or_create_lazy_commit_table(state_lazy, num_slots=Slots, reset=True)
    reset_lazy_verify_call_count(device)

    indices = torch.arange(1, B + 1, dtype=torch.int32, device=device)

    # Part 1: Start with _LAST_VERIFY_LAZY=False and call target_verify -> commit_kda_replayssm_after_verify
    # directly WITHOUT calling wait_pending_kda_commit(flush_lazy=False) first!
    set_last_verify_lazy(device, False)
    for step_idx in range(3):
        q, k, v, a, b = _make_verify_inputs(B, T, H, device, seed=1410 + step_idx)
        accepts = torch.randint(1, T + 1, (B,), dtype=torch.int32, device=device)
        last_step = accepts - 1

        monkeypatch.setenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT", "0")
        outs_ref = [
            target_verify(
                q=q,
                k=k,
                v=v,
                a=a,
                b=b,
                A_log=A_log[lyr],
                dt_bias=dt_bias[lyr],
                ssm_states=state_ref[lyr],
                cache_indices=indices,
                correction=corr_ref[lyr],
                key=key_ref[lyr],
                decay=dec_ref[lyr],
                lower_bound=lower_bound,
            )
            for lyr in range(Layers)
        ]
        commit(state_ref, corr_ref, key_ref, dec_ref, indices, accepts)

        monkeypatch.setenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT", "1")
        outs_lazy = [
            target_verify(
                q=q,
                k=k,
                v=v,
                a=a,
                b=b,
                A_log=A_log[lyr],
                dt_bias=dt_bias[lyr],
                ssm_states=state_lazy[lyr],
                cache_indices=indices,
                correction=corr_lazy[lyr],
                key=key_lazy[lyr],
                decay=dec_lazy[lyr],
                lower_bound=lower_bound,
            )
            for lyr in range(Layers)
        ]
        assert get_last_verify_lazy(device) is True
        assert is_lazy_verify_ring_mutated(device, temporal=state_lazy) is True
        assert get_lazy_verify_call_count(device) == (step_idx + 1) * Layers

        commit_kda_replayssm_after_verify(
            spec_state=spec_lazy,
            state_batch_indices=indices,
            accept_lens=accepts,
            last_correct_step_indices=last_step,
        )
        assert has_pending_lazy_commit(device) is True
        assert is_lazy_verify_ring_mutated(device, temporal=state_lazy) is False

        torch.cuda.synchronize()
        for lyr in range(Layers):
            assert (
                outs_lazy[lyr].float() - outs_ref[lyr].float()
            ).abs().max().item() <= 1e-3

    # Part 2: B2 fail-fast guard — layer 0 runs lazy verify while gen g-1 is pending,
    # then attempting flush_pending_kda_commit OR layer-1 non-lazy fallback MUST raise RuntimeError!
    q_next, k_next, v_next, a_next, b_next = _make_verify_inputs(
        B, T, H, device, seed=1499
    )
    monkeypatch.setenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT", "1")
    target_verify(
        q=q_next,
        k=k_next,
        v=v_next,
        a=a_next,
        b=b_next,
        A_log=A_log[0],
        dt_bias=dt_bias[0],
        ssm_states=state_lazy[0],
        cache_indices=indices,
        correction=corr_lazy[0],
        key=key_lazy[0],
        decay=dec_lazy[0],
        lower_bound=lower_bound,
    )
    assert is_lazy_verify_ring_mutated(device, temporal=state_lazy) is True
    with pytest.raises(RuntimeError, match="mutated"):
        flush_pending_kda_commit(device)
    # Layer 1 trying to fall back to non-lazy verify (B=16 < 24) on the same pool must also fail fast
    q_s, k_s, v_s, a_s, b_s = _make_verify_inputs(16, T, H, device, seed=1500)
    with pytest.raises(RuntimeError, match="mid-verify|mutated"):
        target_verify(
            q=q_s,
            k=k_s,
            v=v_s,
            a=a_s,
            b=b_s,
            A_log=A_log[1],
            dt_bias=dt_bias[1],
            ssm_states=state_lazy[1],
            cache_indices=indices[:16],
            correction=corr_lazy[1],
            key=key_lazy[1],
            decay=dec_lazy[1],
            lower_bound=lower_bound,
        )
    # Reset table and verify final reference check via clean flush on a fresh step
    get_or_create_lazy_commit_table(state_lazy, num_slots=Slots, reset=True)
    wait_pending_kda_commit(device, flush_lazy=True)


def _ref_commit_batched_fp32(
    state: torch.Tensor,
    correction: torch.Tensor,
    key: torch.Tensor,
    decay: torch.Tensor,
    indices: torch.Tensor,
    accepts: torch.Tensor,
) -> None:
    """Vectorized FP32 SIMT reference commit over [Layers, Slots, H, 128, 128] in place."""
    idx = indices.to(torch.int64)
    h = state[:, idx].float()  # [L, B, H, 128, 128]
    max_n = int(accepts.max().item())
    for t in range(max_n):
        active = (accepts > t).view(1, -1, 1, 1, 1)
        d_t = decay[:, idx, :, t, :].unsqueeze(-2)  # [L, B, H, 1, 128]
        k_t = key[:, idx, :, t, :].unsqueeze(-2)  # [L, B, H, 1, 128]
        u_t = correction[:, idx, :, t, :].unsqueeze(-1)  # [L, B, H, 128, 1]
        h_next = h * d_t + u_t * k_t
        h = torch.where(active, h_next, h)
    state[:, idx] = h.to(state.dtype)


def test_win_a2_long_horizon_1000_step_drift(monkeypatch):
    """1,000-step drift test: split-BF16 TC lazy-commit vs FP32 SIMT reference commit."""
    from sglang.kernels.jit.kda_replayssm_ppu import (
        flush_pending_kda_commit,
        get_lazy_verify_call_count,
        get_or_create_lazy_commit_table,
        record_pending_lazy_commit,
        reset_lazy_verify_call_count,
        target_verify,
    )

    monkeypatch.delenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT_MIN_BS", raising=False)
    torch.manual_seed(2026)
    device = torch.device("cuda:0")
    Layers, Slots, H, T, L, B, num_steps = 1, 40, 4, 5, 5, 24, 1000
    lower_bound = -5.0

    A_log = torch.randn((Layers, H), dtype=torch.float32, device=device) * 0.2
    dt_bias = torch.randn((Layers, H, 128), dtype=torch.float32, device=device) * 0.2
    state_init = (
        torch.randn((Layers, Slots, H, 128, 128), dtype=torch.bfloat16, device=device)
        * 0.2
    )

    state_ref = state_init.clone()
    corr_ref = torch.zeros(
        (Layers, Slots, H, L, 128), dtype=torch.float32, device=device
    )
    key_ref, dec_ref = torch.zeros_like(corr_ref), torch.zeros_like(corr_ref)

    state_lazy = state_init.clone()
    corr_lazy = torch.zeros_like(corr_ref)
    key_lazy, dec_lazy = torch.zeros_like(corr_ref), torch.zeros_like(corr_ref)
    get_or_create_lazy_commit_table(state_lazy, num_slots=Slots, reset=True)
    reset_lazy_verify_call_count(device)

    indices = torch.arange(1, B + 1, dtype=torch.int32, device=device)
    accept_gen = torch.Generator(device=device)
    accept_gen.manual_seed(2027)

    last_out_ref = None
    last_out_lazy = None
    for step_idx in range(num_steps):
        q, k, v, a, b = _make_verify_inputs(B, T, H, device, seed=3000 + step_idx)
        accepts = torch.randint(
            1, T + 1, (B,), dtype=torch.int32, device=device, generator=accept_gen
        )

        monkeypatch.setenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT", "0")
        last_out_ref = target_verify(
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            A_log=A_log[0],
            dt_bias=dt_bias[0],
            ssm_states=state_ref[0],
            cache_indices=indices,
            correction=corr_ref[0],
            key=key_ref[0],
            decay=dec_ref[0],
            lower_bound=lower_bound,
            fast_bf16=False,
        )
        _ref_commit_batched_fp32(
            state_ref, corr_ref, key_ref, dec_ref, indices, accepts
        )

        monkeypatch.setenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT", "1")
        last_out_lazy = target_verify(
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            A_log=A_log[0],
            dt_bias=dt_bias[0],
            ssm_states=state_lazy[0],
            cache_indices=indices,
            correction=corr_lazy[0],
            key=key_lazy[0],
            decay=dec_lazy[0],
            lower_bound=lower_bound,
            fast_bf16=False,
        )
        record_pending_lazy_commit(
            temporal=state_lazy,
            correction=corr_lazy,
            normkey=key_lazy,
            decay=dec_lazy,
            indices=indices,
            accepts=accepts,
        )

    assert get_lazy_verify_call_count(device) == num_steps
    flush_pending_kda_commit(device)
    torch.cuda.synchronize()

    ref_s = state_ref[:, indices.to(torch.int64)].float().reshape(-1)
    lazy_s = state_lazy[:, indices.to(torch.int64)].float().reshape(-1)
    assert torch.isfinite(lazy_s).all() and torch.isfinite(last_out_lazy).all()

    state_max_abs_diff = (lazy_s - ref_s).abs().max().item()
    state_cos_sim = torch.nn.functional.cosine_similarity(
        lazy_s.unsqueeze(0), ref_s.unsqueeze(0)
    ).item()
    out_max_abs_diff = (last_out_lazy.float() - last_out_ref.float()).abs().max().item()
    out_cos_sim = torch.nn.functional.cosine_similarity(
        last_out_lazy.float().reshape(1, -1), last_out_ref.float().reshape(1, -1)
    ).item()

    assert state_cos_sim >= 0.999, (
        f"1000-step state drift: max_abs_diff={state_max_abs_diff:.6f}, cos_sim={state_cos_sim:.6f}"
    )
    assert state_max_abs_diff <= 5e-2, (
        f"1000-step state drift: max_abs_diff={state_max_abs_diff:.6f}, cos_sim={state_cos_sim:.6f}"
    )
    assert out_cos_sim >= 0.999, (
        f"1000-step out drift: max_abs_diff={out_max_abs_diff:.6f}, cos_sim={out_cos_sim:.6f}"
    )


# ---------------------------------------------------------------------------
# Zero-SMEM causal_conv1d_verify_ppu + sliding-window scratch dedup
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("B,T", [(1, 5), (16, 3), (88, 5), (128, 4), (256, 6)])
@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16])
def test_win_b1_conv1d_verify_vs_triton(B, T, weight_dtype):
    from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update
    from sglang.kernels.ops.mamba.causal_conv1d_verify_ppu import (
        causal_conv1d_verify_ppu,
        causal_conv1d_verify_ppu_covered,
    )
    from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
        fused_conv_window_scatter_with_mask,
    )

    torch.manual_seed(800 + B + T)
    device = torch.device("cuda:0")
    D = 4608
    row_stride = 6336  # Realistic strided slice from fused in_proj
    Slots = B + 32

    proj = torch.randn((B * T, row_stride), dtype=torch.bfloat16, device=device) * 0.5
    mixed_qkv = proj[:, :D]
    weight = torch.randn((D, 4), dtype=weight_dtype, device=device) * 0.3
    conv_init = torch.randn((1, Slots, 3, D), dtype=torch.bfloat16, device=device) * 0.5

    cs_idx = torch.arange(1, B + 1, dtype=torch.int32, device=device)
    if B >= 4:
        cs_idx[-1] = -1  # pad slot
    inter_idx = torch.arange(0, B, dtype=torch.int32, device=device)
    accepts = torch.randint(1, T + 1, (B,), dtype=torch.int32, device=device)
    last_step = accepts - 1
    tracks = torch.full((B,), -1, dtype=torch.int32, device=device)
    t_steps = torch.full((B,), -1, dtype=torch.int32, device=device)
    tracks[0] = B + 10
    t_steps[0] = min(1, int(accepts[0].item()) - 1)
    if B >= 16:
        tracks[8] = B + 11
        t_steps[8] = int(accepts[8].item()) - 1

    # Triton reference (dense scratch)
    conv_ref = conv_init.clone()
    inter_ref = torch.zeros((1, B + 1, T, 3, D), dtype=torch.bfloat16, device=device)
    x_triton = mixed_qkv.view(B, T, D).transpose(1, 2)
    y_ref = (
        causal_conv1d_update(
            x_triton,
            conv_ref[0].transpose(-1, -2),
            weight,
            None,
            activation="silu",
            conv_state_indices=cs_idx,
            intermediate_conv_window=inter_ref[0].transpose(-1, -2),
            intermediate_state_indices=inter_idx,
        )
        .transpose(1, 2)
        .reshape(B * T, D)
    )
    fused_conv_window_scatter_with_mask(conv_ref, inter_ref, cs_idx, last_step)
    fused_conv_window_scatter_with_mask(conv_ref, inter_ref, tracks, t_steps)

    # PPU CUDA JIT with deduplicated sliding-window scratch & skip conv_states write
    conv_ppu = conv_init.clone()
    _, inter_dedup = _make_dedup_conv_window(1, B, T, D, device)
    assert causal_conv1d_verify_ppu_covered(
        mixed_qkv=mixed_qkv,
        weight=weight,
        bias=None,
        conv_states=conv_ppu[0],
        conv_state_indices=cs_idx,
        intermediate_conv_window=inter_dedup[0],
        intermediate_state_indices=inter_idx,
        draft_token_num=T,
        activation="silu",
    )
    y_ppu = causal_conv1d_verify_ppu(
        mixed_qkv=mixed_qkv,
        weight=weight,
        conv_states=conv_ppu[0],
        conv_state_indices=cs_idx,
        intermediate_conv_window=inter_dedup[0],
        intermediate_state_indices=inter_idx,
        draft_token_num=T,
        update_conv_state=False,
    )
    # Before rollback, conv_ppu must be unmodified (redundant write skipped)
    assert torch.equal(conv_ppu, conv_init)

    fused_conv_window_scatter_with_mask(conv_ppu, inter_dedup, cs_idx, last_step)
    fused_conv_window_scatter_with_mask(conv_ppu, inter_dedup, tracks, t_steps)
    torch.cuda.synchronize()

    # Check non-pad rows against exact FP32 reference (max_abs <= 1e-3) AND
    # against Triton causal_conv1d_update (<= 1 BF16 ULP for FP32 weights).
    valid_rows = cs_idx >= 0
    valid_tok = valid_rows.repeat_interleave(T)

    w_f32 = weight.float()
    x_3d = mixed_qkv.view(B, T, D).float()
    y_fp32_list = []
    for b in range(B):
        slot = int(cs_idx[b].item())
        if slot < 0:
            y_fp32_list.append(torch.zeros((T, D), dtype=torch.bfloat16, device=device))
            continue
        seq = torch.cat([conv_init[0, slot].float(), x_3d[b]], dim=0)  # [T+3, D]
        acc = (
            seq[0:T] * w_f32[:, 0]
            + seq[1 : T + 1] * w_f32[:, 1]
            + seq[2 : T + 2] * w_f32[:, 2]
            + seq[3 : T + 3] * w_f32[:, 3]
        )
        y_fp32_list.append(torch.nn.functional.silu(acc).to(torch.bfloat16))
    y_fp32 = torch.cat(y_fp32_list, dim=0)
    torch.testing.assert_close(
        y_ppu[valid_tok], y_fp32[valid_tok], rtol=1e-2, atol=1e-3
    )
    mean_diff_fp32 = (
        (y_ppu[valid_tok].float() - y_fp32[valid_tok].float()).abs().mean().item()
    )
    assert mean_diff_fp32 <= 1e-5, (
        f"B={B} T={T} w={weight_dtype} mean_diff_vs_fp32={mean_diff_fp32}"
    )

    if weight_dtype == torch.float32:
        torch.testing.assert_close(
            y_ppu[valid_tok], y_ref[valid_tok], rtol=1e-2, atol=1e-3
        )
        mean_diff_triton = (
            (y_ppu[valid_tok].float() - y_ref[valid_tok].float()).abs().mean().item()
        )
        assert mean_diff_triton <= 1e-5, (
            f"B={B} T={T} mean_diff_vs_triton={mean_diff_triton}"
        )

    # Check pad row output is exactly zero
    if B >= 4:
        assert torch.all(y_ppu[(B - 1) * T : B * T] == 0)

    # Check rolled-back conv_states AND track slots are bit-exact with Triton
    assert torch.equal(conv_ppu, conv_ref)


def test_win_b1_conv1d_verify_dense_and_update_state():
    from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update
    from sglang.kernels.ops.mamba.causal_conv1d_verify_ppu import (
        causal_conv1d_verify_ppu,
    )

    torch.manual_seed(909)
    device = torch.device("cuda:0")
    B, T, D, Slots = 8, 5, 1024, 16
    mixed_qkv = torch.randn((B * T, D), dtype=torch.bfloat16, device=device) * 0.5
    weight = torch.randn((D, 4), dtype=torch.float32, device=device) * 0.3
    conv_init = torch.randn((Slots, 3, D), dtype=torch.bfloat16, device=device) * 0.5
    cs_idx = torch.arange(0, B, dtype=torch.int32, device=device)
    inter_idx = torch.arange(0, B, dtype=torch.int32, device=device)

    conv_ref = conv_init.clone()
    inter_ref = torch.zeros((B + 1, T, 3, D), dtype=torch.bfloat16, device=device)
    y_ref = (
        causal_conv1d_update(
            mixed_qkv.view(B, T, D).transpose(1, 2),
            conv_ref.transpose(-1, -2),
            weight,
            None,
            activation="silu",
            conv_state_indices=cs_idx,
            intermediate_conv_window=inter_ref.transpose(-1, -2),
            intermediate_state_indices=inter_idx,
        )
        .transpose(1, 2)
        .reshape(B * T, D)
    )

    conv_ppu = conv_init.clone()
    inter_ppu = torch.zeros_like(inter_ref)
    y_ppu = causal_conv1d_verify_ppu(
        mixed_qkv=mixed_qkv,
        weight=weight,
        conv_states=conv_ppu,
        conv_state_indices=cs_idx,
        intermediate_conv_window=inter_ppu,
        intermediate_state_indices=inter_idx,
        draft_token_num=T,
        update_conv_state=True,
    )
    torch.cuda.synchronize()
    assert (y_ppu.float() - y_ref.float()).abs().max().item() <= 1e-3
    assert torch.equal(conv_ppu, conv_ref)
    assert torch.equal(inter_ppu[:B], inter_ref[:B])


def test_win_b1_conv_window_dedup_policy(monkeypatch):
    from sglang.srt.mem_cache.memory_pool import conv_window_dedup_enabled

    # KDA always uses non-overlapping dense intermediate conv windows so
    # ragged/tree/bias/T>8 Triton fallback paths can never corrupt scratch stores.
    monkeypatch.setenv("SGLANG_SAIL_KDA_CONV1D_VERIFY", "1")
    assert conv_window_dedup_enabled(False, False, None, True) is False
    assert conv_window_dedup_enabled(False, False, 1, True) is False
    assert conv_window_dedup_enabled(False, False, 4, True) is False
    assert conv_window_dedup_enabled(True, False, 1, True) is False
    assert conv_window_dedup_enabled(False, True, 1, True) is False

    # Non-KDA (GDN) linear chains keep deduplicated sliding windows on CUDA.
    assert conv_window_dedup_enabled(False, False, None, False) is True
    assert conv_window_dedup_enabled(False, False, 1, False) is True
    assert conv_window_dedup_enabled(False, False, 4, False) is False
    assert conv_window_dedup_enabled(True, False, 1, False) is False
    assert conv_window_dedup_enabled(False, True, 1, False) is False

    monkeypatch.setenv("SGLANG_SAIL_KDA_CONV1D_VERIFY", "0")
    assert conv_window_dedup_enabled(False, False, 1, True) is False


def test_win_a2_commit_m2b_last_lazy_none_with_captured_graph(monkeypatch):
    """Even when last_verify_lazy is None and active bs=20 < MIN_BS=24, verify_batch_size=32 binds to captured graph state."""
    from sglang.kernels.jit.kda_replayssm_ppu import (
        clear_captured_graph_lazy_state,
        clear_last_verify_lazy,
        flush_pending_kda_commit,
        get_or_create_lazy_commit_table,
        has_pending_lazy_commit,
        set_captured_graph_is_lazy,
    )
    from sglang.kernels.ops.attention.linear.kda_replayssm_spec_decode import (
        commit_kda_replayssm_after_verify,
    )

    monkeypatch.delenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT_MIN_BS", raising=False)
    monkeypatch.setenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT", "1")
    monkeypatch.setenv("SGLANG_SAIL_KDA_COMMIT_OVERLAP", "0")
    device = torch.device("cuda:0")
    Layers, Slots, H, T, L, D = 2, 64, 12, 5, 5, 128

    state_lazy = (
        torch.randn((Layers, Slots, H, 128, 128), dtype=torch.bfloat16, device=device)
        * 0.1
    )
    corr_lazy = torch.zeros(
        (Layers, Slots, H, L, 128), dtype=torch.float32, device=device
    )
    key_lazy, dec_lazy = torch.zeros_like(corr_lazy), torch.zeros_like(corr_lazy)
    conv_lazy = torch.zeros((Layers, Slots, 3, D), dtype=torch.bfloat16, device=device)
    inter_lazy = torch.zeros((Layers, 33, T, 3, D), dtype=torch.bfloat16, device=device)
    spec_lazy = _MockSpecState(
        conv=[conv_lazy],
        temporal=state_lazy,
        intermediate_conv_window=[inter_lazy],
        replayssm_correction=corr_lazy,
        replayssm_normkey=key_lazy,
        replayssm_decay=dec_lazy,
    )
    get_or_create_lazy_commit_table(state_lazy, num_slots=Slots, reset=True)
    clear_captured_graph_lazy_state(device)

    # Simulate captured bs=32 lazy graph with last_verify_lazy unset (None)
    set_captured_graph_is_lazy(device, 32, True)
    clear_last_verify_lazy(0)

    active_idx = torch.arange(1, 21, dtype=torch.int32, device=device)  # 20 < 24
    accepts = torch.full((20,), 3, dtype=torch.int32, device=device)
    commit_kda_replayssm_after_verify(
        spec_state=spec_lazy,
        state_batch_indices=active_idx,
        accept_lens=accepts,
        last_correct_step_indices=accepts - 1,
        verify_batch_size=32,
    )
    assert has_pending_lazy_commit(device) is True
    flush_pending_kda_commit(device)

    # Now simulate captured bs=32 non-lazy graph (e.g. captured with lazy disabled)
    set_captured_graph_is_lazy(device, 32, False)
    clear_last_verify_lazy(0)
    commit_kda_replayssm_after_verify(
        spec_state=spec_lazy,
        state_batch_indices=active_idx,
        accept_lens=accepts,
        last_correct_step_indices=accepts - 1,
        verify_batch_size=32,
    )
    assert has_pending_lazy_commit(device) is False
    clear_captured_graph_lazy_state(device)


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__]))
