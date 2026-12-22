"""PPU GDN ReplaySSM verify/commit PLA vs Triton parity and CUDA Graph tests.

CUDA_VISIBLE_DEVICES=0 SGLANG_SAIL_PLA_CUDA=1 \
    python3 test/registered/kernels/ops/attention/test_gdn_pla_replayssm.py

Requires a PPU PLA build containing pla.decode.gdn_replayssm_sglang (PR #88).
"""

import copy
import unittest
from contextlib import contextmanager
from types import SimpleNamespace

import torch

from sglang.kernels.ops.attention.linear import gdn_replayssm_spec_decode as gdn_mod
from sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode import (
    commit_gdn_replayssm_after_verify,
    gdn_replayssm_spec_decode,
)
from sglang.srt.environ import envs
from sglang.srt.utils.device import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=60, suite="extra-test-1-gpu-ppu")


@contextmanager
def _spy_pla_calls(pla_mod):
    counts = {"verify": 0, "after_verify": 0}
    orig_verify = pla_mod.gdn_replayssm_spec_decode
    orig_after = pla_mod.commit_gdn_replayssm_after_verify

    def wrapped_verify(*args, **kwargs):
        counts["verify"] += 1
        return orig_verify(*args, **kwargs)

    def wrapped_after(*args, **kwargs):
        counts["after_verify"] += 1
        return orig_after(*args, **kwargs)

    pla_mod.gdn_replayssm_spec_decode = wrapped_verify
    pla_mod.commit_gdn_replayssm_after_verify = wrapped_after
    try:
        yield counts
    finally:
        pla_mod.gdn_replayssm_spec_decode = orig_verify
        pla_mod.commit_gdn_replayssm_after_verify = orig_after


def _make_entry_strided_slot_tensor(
    tensor: torch.Tensor, *, sentinel: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Embed a [layers, slots, ...] tensor into an interleaved slot backing buffer."""
    backing_shape = list(tensor.shape)
    backing_shape[1] *= 2
    backing = torch.full(
        backing_shape, sentinel, device=tensor.device, dtype=tensor.dtype
    )
    view = backing[:, ::2]
    view.copy_(tensor)
    return view, backing


def _make_entry_strided_cursor(
    tensor: torch.Tensor, *, sentinel: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Embed a 1D cursor tensor into a 2D padded backing buffer with stride(0) == 3."""
    backing = torch.full(
        (tensor.shape[0], 3), sentinel, device=tensor.device, dtype=tensor.dtype
    )
    view = backing[:, 1]
    view.copy_(tensor)
    return view, backing


def _clone_bundle(bundle):
    """Clone bundle while preserving entry-strided backing layouts and sentinels."""
    out = {}
    for k, v in bundle.items():
        if k in ("spec_state", "strided_backings"):
            continue
        out[k] = v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)

    ss = bundle["spec_state"]
    if bundle["entry_strided"]:
        backings = {}

        def clone_slot_view(name, view):
            if view is None:
                return None
            src_backing = bundle["strided_backings"][name]
            new_backing = src_backing.clone()
            backings[name] = new_backing
            return new_backing[:, ::2]

        def clone_cursor_view(name):
            src_backing = bundle["strided_backings"][name]
            new_backing = src_backing.clone()
            backings[name] = new_backing
            return new_backing[:, 1]

        out["write_pos"] = clone_cursor_view("write_pos")
        out["cache_base"] = clone_cursor_view("cache_base")
        out["is_flush"] = clone_cursor_view("is_flush")
        out["spec_state"] = SimpleNamespace(
            temporal=clone_slot_view("temporal", ss.temporal),
            replayssm_d=clone_slot_view("replayssm_d", ss.replayssm_d),
            replayssm_k=clone_slot_view("replayssm_k", ss.replayssm_k),
            replayssm_g=clone_slot_view("replayssm_g", ss.replayssm_g),
            replayssm_rawv=clone_slot_view("replayssm_rawv", ss.replayssm_rawv),
            replayssm_rawk=clone_slot_view("replayssm_rawk", ss.replayssm_rawk),
            conv=[t.clone() for t in ss.conv],
            intermediate_conv_window=[t.clone() for t in ss.intermediate_conv_window],
        )
        out["strided_backings"] = backings
    else:
        out["spec_state"] = SimpleNamespace(
            temporal=ss.temporal.clone(),
            replayssm_d=ss.replayssm_d.clone(),
            replayssm_k=ss.replayssm_k.clone(),
            replayssm_g=ss.replayssm_g.clone(),
            replayssm_rawv=(
                None if ss.replayssm_rawv is None else ss.replayssm_rawv.clone()
            ),
            replayssm_rawk=(
                None if ss.replayssm_rawk is None else ss.replayssm_rawk.clone()
            ),
            conv=[t.clone() for t in ss.conv],
            intermediate_conv_window=[t.clone() for t in ss.intermediate_conv_window],
        )
        out["strided_backings"] = {}
    return out


def _make_bundle(
    *,
    B=4,
    H=2,
    HV=8,
    K=128,
    V=128,
    T=4,
    L=16,
    layers=2,
    state_dtype=torch.float32,
    ring_dtype=torch.bfloat16,
    bias_dtype=torch.bfloat16,
    entry_strided=False,
    seed=20261203,
):
    torch.manual_seed(seed)
    device = torch.device("cuda")
    tokens = B * T
    slots = 2 * B + 2
    replay_slots = B + 4
    packed = (torch.randn(tokens, 2 * H * K + HV * V, device=device) * 0.2).to(
        torch.bfloat16
    )
    q_raw, k_raw, v_raw = torch.split(packed, [H * K, H * K, HV * V], dim=-1)
    q = q_raw.reshape(tokens, H, K)
    k = k_raw.reshape(tokens, H, K)
    v = v_raw.reshape(tokens, HV, V)
    a = (torch.randn(tokens, HV, device=device) * 0.2).to(torch.bfloat16)
    b = (torch.randn(tokens, HV, device=device) * 0.2).to(torch.bfloat16)
    a_log = (torch.randn(HV, device=device) * 0.1).to(bias_dtype)
    dt_bias = (torch.randn(HV, device=device) * 0.1).to(bias_dtype)

    temporal = (torch.randn(layers, slots, HV, V, K, device=device) * 0.05).to(
        state_dtype
    )
    d_cache = (torch.randn(layers, replay_slots, HV, L, V, device=device) * 0.05).to(
        ring_dtype
    )
    k_cache = (torch.randn(layers, replay_slots, H, L, K, device=device) * 0.05).to(
        ring_dtype
    )
    g_cache = -torch.rand(
        layers, replay_slots, HV, L, device=device, dtype=torch.float32
    )
    # Match MambaPool (memory_pool.py): residual rings depend on ring_dtype,
    # independent of checkpoint state_dtype (even FP32 checkpoints use BF16 rings
    # with compensated residuals).
    has_residual = ring_dtype != torch.float32
    rawv = (
        torch.zeros(layers, replay_slots, HV, L, V, device=device, dtype=ring_dtype)
        if has_residual
        else None
    )
    rawk = (
        torch.zeros(layers, replay_slots, H, L, K, device=device, dtype=ring_dtype)
        if has_residual
        else None
    )

    conv_dim, conv_w = 2 * H * K + HV * V, 3
    # Allocate B + 2 scratch rows and use a non-identity src_indices mapping
    # (reversed, skipping row 0) so scratch-row remapping is genuinely tested.
    conv_backing = torch.arange(
        layers * (B + 2) * conv_dim * (T + conv_w - 1),
        device=device,
        dtype=torch.bfloat16,
    ).reshape(layers, B + 2, conv_dim, T + conv_w - 1)
    conv_window = conv_backing.as_strided(
        (layers, B + 2, T, conv_dim, conv_w),
        (conv_backing.stride(0), conv_backing.stride(1), 1, conv_backing.stride(2), 1),
    )
    conv_pool = torch.zeros(
        layers, slots, conv_dim, conv_w, device=device, dtype=torch.bfloat16
    )

    state_indices = torch.tensor(
        [i + 1 if i != 1 else -1 for i in range(B)], device=device, dtype=torch.int32
    )
    replay_indices = torch.arange(B, device=device, dtype=torch.int32)
    track_indices = torch.tensor(
        [slots - 1 - i if i % 2 == 0 else -1 for i in range(B)],
        device=device,
        dtype=torch.int32,
    )
    track_steps = torch.tensor(
        [0 if i % 2 == 0 else -1 for i in range(B)], device=device, dtype=torch.int32
    )
    accept_lens = torch.tensor(
        [min(T, i + 1) if i != 1 else 0 for i in range(B)],
        device=device,
        dtype=torch.int32,
    )
    last_steps = torch.where(accept_lens > 0, accept_lens - 1, -1).to(torch.int32)
    src_indices = torch.arange(B, 0, -1, device=device, dtype=torch.int32)
    write_pos = torch.zeros(replay_slots, device=device, dtype=torch.int32)
    cache_base = torch.zeros(replay_slots, device=device, dtype=torch.int32)
    is_flush = torch.zeros(replay_slots, device=device, dtype=torch.int8)
    query_start_loc = torch.arange(0, tokens + 1, T, device=device, dtype=torch.int32)

    strided_backings = {}
    if entry_strided:
        write_pos, strided_backings["write_pos"] = _make_entry_strided_cursor(
            write_pos, sentinel=777
        )
        cache_base, strided_backings["cache_base"] = _make_entry_strided_cursor(
            cache_base, sentinel=888
        )
        is_flush, strided_backings["is_flush"] = _make_entry_strided_cursor(
            is_flush, sentinel=99
        )
        temporal, strided_backings["temporal"] = _make_entry_strided_slot_tensor(
            temporal, sentinel=-13.5
        )
        d_cache, strided_backings["replayssm_d"] = _make_entry_strided_slot_tensor(
            d_cache, sentinel=-7.25
        )
        k_cache, strided_backings["replayssm_k"] = _make_entry_strided_slot_tensor(
            k_cache, sentinel=-5.5
        )
        g_cache, strided_backings["replayssm_g"] = _make_entry_strided_slot_tensor(
            g_cache, sentinel=-3.75
        )
        if rawv is not None:
            rawv, strided_backings["replayssm_rawv"] = _make_entry_strided_slot_tensor(
                rawv, sentinel=-2.5
            )
            rawk, strided_backings["replayssm_rawk"] = _make_entry_strided_slot_tensor(
                rawk, sentinel=-1.25
            )

    spec_state = SimpleNamespace(
        temporal=temporal,
        replayssm_d=d_cache,
        replayssm_k=k_cache,
        replayssm_g=g_cache,
        replayssm_rawv=rawv,
        replayssm_rawk=rawk,
        conv=[conv_pool],
        intermediate_conv_window=[conv_window],
    )
    return dict(
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        A_log=a_log,
        dt_bias=dt_bias,
        spec_state=spec_state,
        query_start_loc=query_start_loc,
        state_indices=state_indices,
        replay_indices=replay_indices,
        write_pos=write_pos,
        cache_base=cache_base,
        is_flush=is_flush,
        accept_lens=accept_lens,
        last_steps=last_steps,
        track_indices=track_indices,
        track_steps=track_steps,
        src_indices=src_indices,
        B=B,
        H=H,
        HV=HV,
        K=K,
        V=V,
        L=L,
        T=T,
        layers=layers,
        fold_every_commit=state_dtype != torch.float32,
        entry_strided=entry_strided,
        strided_backings=strided_backings,
    )


def _refresh_round_inputs(ref_bundle, pla_bundle, *, round_idx: int):
    """Generate fresh step inputs for consecutive verify/commit rounds."""
    B, H, HV, K, V, T = (
        ref_bundle["B"],
        ref_bundle["H"],
        ref_bundle["HV"],
        ref_bundle["K"],
        ref_bundle["V"],
        ref_bundle["T"],
    )
    layers = ref_bundle["layers"]
    device = ref_bundle["q"].device
    tokens = B * T
    torch.manual_seed(20261203 + round_idx * 97)

    packed = (torch.randn(tokens, 2 * H * K + HV * V, device=device) * 0.2).to(
        torch.bfloat16
    )
    q_raw, k_raw, v_raw = torch.split(packed, [H * K, H * K, HV * V], dim=-1)
    q = q_raw.reshape(tokens, H, K)
    k = k_raw.reshape(tokens, H, K)
    v = v_raw.reshape(tokens, HV, V)
    a = (torch.randn(tokens, HV, device=device) * 0.2).to(torch.bfloat16)
    b = (torch.randn(tokens, HV, device=device) * 0.2).to(torch.bfloat16)

    accept_lens = torch.tensor(
        [0 if i == 1 else ((i + round_idx) % T) + 1 for i in range(B)],
        device=device,
        dtype=torch.int32,
    )
    last_steps = torch.where(accept_lens > 0, accept_lens - 1, -1).to(torch.int32)
    track_steps = torch.tensor(
        [
            min(int(accept_lens[i].item()) - 1, round_idx % T) if i % 2 == 0 else -1
            for i in range(B)
        ],
        device=device,
        dtype=torch.int32,
    )

    conv_dim, conv_w = 2 * H * K + HV * V, 3
    conv_backing = (
        torch.randn(layers, B + 2, conv_dim, T + conv_w - 1, device=device) * 0.2
    ).to(torch.bfloat16)
    conv_window = conv_backing.as_strided(
        (layers, B + 2, T, conv_dim, conv_w),
        (conv_backing.stride(0), conv_backing.stride(1), 1, conv_backing.stride(2), 1),
    )

    for bundle in (ref_bundle, pla_bundle):
        bundle["q"] = q.clone()
        bundle["k"] = k.clone()
        bundle["v"] = v.clone()
        bundle["a"] = a.clone()
        bundle["b"] = b.clone()
        bundle["accept_lens"] = accept_lens.clone()
        bundle["last_steps"] = last_steps.clone()
        bundle["track_steps"] = track_steps.clone()
        bundle["spec_state"].intermediate_conv_window = [conv_window.clone()]


def _run_step(bundle):
    spec_state = bundle["spec_state"]
    outputs = []
    for layer_idx in range(bundle["layers"]):
        out = torch.empty_like(bundle["v"])
        gdn_replayssm_spec_decode(
            q=bundle["q"],
            k=bundle["k"],
            v=bundle["v"],
            a=bundle["a"],
            b=bundle["b"],
            A_log=bundle["A_log"],
            dt_bias=bundle["dt_bias"],
            checkpoint_state=spec_state.temporal[layer_idx],
            d_cache=spec_state.replayssm_d[layer_idx],
            k_cache=spec_state.replayssm_k[layer_idx],
            g_cache=spec_state.replayssm_g[layer_idx],
            rawv_cache=(
                None
                if spec_state.replayssm_rawv is None
                else spec_state.replayssm_rawv[layer_idx]
            ),
            rawk_cache=(
                None
                if spec_state.replayssm_rawk is None
                else spec_state.replayssm_rawk[layer_idx]
            ),
            beta_cache=None,
            out=out,
            query_start_loc=bundle["query_start_loc"],
            ssm_state_indices=bundle["state_indices"],
            replay_indices=bundle["replay_indices"],
            write_pos=bundle["write_pos"],
            cache_base=bundle["cache_base"],
            is_flush=bundle["is_flush"],
            max_cache_len=bundle["L"],
            max_spec_len=bundle["T"],
            null_block_id=-1,
            launch_mode="verify",
        )
        outputs.append(out)
    commit_gdn_replayssm_after_verify(
        spec_state=spec_state,
        write_pos=bundle["write_pos"],
        cache_base=bundle["cache_base"],
        is_flush=bundle["is_flush"],
        state_batch_indices=bundle["state_indices"],
        replay_indices=bundle["replay_indices"],
        accept_lens=bundle["accept_lens"],
        last_correct_step_indices=bundle["last_steps"],
        fold_every_commit=bundle["fold_every_commit"],
        max_spec_len=None if bundle["fold_every_commit"] else bundle["T"],
        mamba_track_indices=bundle["track_indices"],
        mamba_steps_to_track=bundle["track_steps"],
        src_indices_raw=bundle["src_indices"],
        null_block_id=-1,
    )
    torch.cuda.synchronize()
    return outputs


@unittest.skipUnless(is_sail(), "requires PPU")
class TestGDNPLAReplaySSM(CustomTestCase):
    def _require_pla_module(self):
        with envs.SGLANG_SAIL_PLA_CUDA.override(True):
            gdn_mod._get_pla_gdn_replayssm_module_cached.cache_clear()
            mod = gdn_mod._pla_gdn_replayssm_module()
        if mod is None:
            self.skipTest("PLA build lacks pla.decode.gdn_replayssm_sglang (PR #88)")
        return mod

    def _assert_round_parity(
        self, ref_bundle, pla_bundle, ref_outs, pla_outs, *, state_dtype
    ):
        atol = 4e-3 if state_dtype == torch.bfloat16 else 2.5e-3
        rtol = 1.5e-2 if state_dtype == torch.bfloat16 else 5e-3
        for ref_o, pla_o in zip(ref_outs, pla_outs):
            torch.testing.assert_close(pla_o, ref_o, atol=atol, rtol=rtol)
        torch.testing.assert_close(
            pla_bundle["spec_state"].temporal,
            ref_bundle["spec_state"].temporal,
            atol=atol,
            rtol=rtol,
        )
        torch.testing.assert_close(
            pla_bundle["spec_state"].conv[0],
            ref_bundle["spec_state"].conv[0],
            atol=0.0,
            rtol=0.0,
        )
        for key in ("write_pos", "cache_base", "is_flush"):
            self.assertTrue(torch.equal(pla_bundle[key], ref_bundle[key]), key)

    def _assert_strided_neighbors_untouched(self, bundle):
        backings = bundle["strided_backings"]
        for name, sentinel in (
            ("write_pos", 777),
            ("cache_base", 888),
            ("is_flush", 99),
        ):
            backing = backings[name]
            self.assertTrue(
                torch.all(backing[:, 0] == sentinel), f"{name} left neighbor corrupted"
            )
            self.assertTrue(
                torch.all(backing[:, 2] == sentinel), f"{name} right neighbor corrupted"
            )
        for name, sentinel in (
            ("temporal", -13.5),
            ("replayssm_d", -7.25),
            ("replayssm_k", -5.5),
            ("replayssm_g", -3.75),
            ("replayssm_rawv", -2.5),
            ("replayssm_rawk", -1.25),
        ):
            if name in backings:
                backing = backings[name]
                expected = torch.full_like(backing[:, 1::2], sentinel)
                self.assertTrue(
                    torch.equal(backing[:, 1::2], expected),
                    f"{name} interleaved neighbor slot corrupted",
                )

    def test_pla_matches_triton_verify_and_after_verify(self):
        pla_mod = self._require_pla_module()
        cases = (
            (torch.float32, 3, 16),
            (torch.float32, 4, 16),
            (torch.bfloat16, 4, 16),
            (torch.bfloat16, 9, 16),
        )
        for state_dtype, T, L in cases:
            with self.subTest(state_dtype=state_dtype, T=T, L=L):
                ref_bundle = _make_bundle(state_dtype=state_dtype, T=T, L=L)
                pla_bundle = _clone_bundle(ref_bundle)
                num_rounds = max(6, (2 * L) // T + 2)

                saw_nonzero_history = False
                saw_fold = False
                saw_wrap = False

                with _spy_pla_calls(pla_mod) as spy:
                    for round_idx in range(num_rounds):
                        if round_idx > 0:
                            _refresh_round_inputs(
                                ref_bundle, pla_bundle, round_idx=round_idx
                            )
                        prev_wp = ref_bundle["write_pos"].clone()
                        prev_cb = ref_bundle["cache_base"].clone()
                        if torch.any(prev_wp > 0):
                            saw_nonzero_history = True
                        if torch.any((prev_cb + prev_wp + T) > L):
                            saw_wrap = True

                        with envs.SGLANG_SAIL_PLA_CUDA.override(False):
                            ref_outs = _run_step(ref_bundle)
                        with envs.SGLANG_SAIL_PLA_CUDA.override(True):
                            pla_outs = _run_step(pla_bundle)

                        self._assert_round_parity(
                            ref_bundle,
                            pla_bundle,
                            ref_outs,
                            pla_outs,
                            state_dtype=state_dtype,
                        )
                        if torch.any(ref_bundle["cache_base"] != prev_cb):
                            saw_fold = True
                        if torch.any(ref_bundle["cache_base"] < prev_cb):
                            saw_wrap = True

                self.assertEqual(spy["verify"], num_rounds * ref_bundle["layers"])
                self.assertEqual(spy["after_verify"], num_rounds)
                self.assertTrue(
                    saw_fold,
                    "expected multi-round execution to exercise a checkpoint fold",
                )
                self.assertTrue(
                    saw_wrap,
                    "expected multi-round execution to exercise ring wraparound",
                )
                if not ref_bundle["fold_every_commit"]:
                    self.assertTrue(
                        saw_nonzero_history,
                        "expected lazy-fold FP32 path to verify against committed history",
                    )

    def test_pla_matches_triton_entry_strided_views_preserve_neighbors(self):
        pla_mod = self._require_pla_module()
        L, T = 16, 4
        for state_dtype in (torch.float32, torch.bfloat16):
            with self.subTest(state_dtype=state_dtype):
                ref_bundle = _make_bundle(
                    state_dtype=state_dtype, T=T, L=L, entry_strided=True
                )
                pla_bundle = _clone_bundle(ref_bundle)

                self.assertEqual(pla_bundle["write_pos"].stride(0), 3)
                self.assertEqual(pla_bundle["cache_base"].stride(0), 3)
                self.assertEqual(pla_bundle["is_flush"].stride(0), 3)

                num_rounds = 8
                with _spy_pla_calls(pla_mod) as spy:
                    for round_idx in range(num_rounds):
                        if round_idx > 0:
                            _refresh_round_inputs(
                                ref_bundle, pla_bundle, round_idx=round_idx
                            )
                        with envs.SGLANG_SAIL_PLA_CUDA.override(False):
                            ref_outs = _run_step(ref_bundle)
                        with envs.SGLANG_SAIL_PLA_CUDA.override(True):
                            pla_outs = _run_step(pla_bundle)
                        self._assert_round_parity(
                            ref_bundle,
                            pla_bundle,
                            ref_outs,
                            pla_outs,
                            state_dtype=state_dtype,
                        )
                        self._assert_strided_neighbors_untouched(pla_bundle)

                self.assertEqual(spy["verify"], num_rounds * ref_bundle["layers"])
                self.assertEqual(spy["after_verify"], num_rounds)

    def test_pla_verify_and_after_verify_cuda_graph_replay(self):
        pla_mod = self._require_pla_module()
        bundle = _make_bundle(
            B=48, H=2, HV=8, T=4, L=16, layers=1, state_dtype=torch.float32
        )
        spec_state = bundle["spec_state"]
        saved_temporal = spec_state.temporal.clone()
        saved_d = spec_state.replayssm_d.clone()
        saved_k = spec_state.replayssm_k.clone()
        saved_g = spec_state.replayssm_g.clone()
        saved_rawv = spec_state.replayssm_rawv.clone()
        saved_rawk = spec_state.replayssm_rawk.clone()
        saved_conv = spec_state.conv[0].clone()
        out = torch.empty_like(bundle["v"])

        def reset():
            spec_state.temporal.copy_(saved_temporal)
            spec_state.replayssm_d.copy_(saved_d)
            spec_state.replayssm_k.copy_(saved_k)
            spec_state.replayssm_g.copy_(saved_g)
            spec_state.replayssm_rawv.copy_(saved_rawv)
            spec_state.replayssm_rawk.copy_(saved_rawk)
            spec_state.conv[0].copy_(saved_conv)
            bundle["write_pos"].zero_()
            bundle["cache_base"].zero_()
            bundle["is_flush"].zero_()
            out.fill_(17.0)

        def launch():
            gdn_replayssm_spec_decode(
                q=bundle["q"],
                k=bundle["k"],
                v=bundle["v"],
                a=bundle["a"],
                b=bundle["b"],
                A_log=bundle["A_log"],
                dt_bias=bundle["dt_bias"],
                checkpoint_state=spec_state.temporal[0],
                d_cache=spec_state.replayssm_d[0],
                k_cache=spec_state.replayssm_k[0],
                g_cache=spec_state.replayssm_g[0],
                rawv_cache=spec_state.replayssm_rawv[0],
                rawk_cache=spec_state.replayssm_rawk[0],
                beta_cache=None,
                out=out,
                query_start_loc=bundle["query_start_loc"],
                ssm_state_indices=bundle["state_indices"],
                replay_indices=bundle["replay_indices"],
                write_pos=bundle["write_pos"],
                cache_base=bundle["cache_base"],
                is_flush=bundle["is_flush"],
                max_cache_len=bundle["L"],
                max_spec_len=bundle["T"],
                null_block_id=-1,
                launch_mode="verify",
            )
            commit_gdn_replayssm_after_verify(
                spec_state=spec_state,
                write_pos=bundle["write_pos"],
                cache_base=bundle["cache_base"],
                is_flush=bundle["is_flush"],
                state_batch_indices=bundle["state_indices"],
                replay_indices=bundle["replay_indices"],
                accept_lens=bundle["accept_lens"],
                last_correct_step_indices=bundle["last_steps"],
                fold_every_commit=False,
                max_spec_len=bundle["T"],
                mamba_track_indices=bundle["track_indices"],
                mamba_steps_to_track=bundle["track_steps"],
                src_indices_raw=bundle["src_indices"],
                null_block_id=-1,
            )

        with envs.SGLANG_SAIL_PLA_CUDA.override(True), _spy_pla_calls(pla_mod) as spy:
            reset()
            launch()
            torch.cuda.synchronize()
            eager_out = out.clone()
            eager_temporal = spec_state.temporal.clone()
            eager_conv = spec_state.conv[0].clone()
            eager_wp = bundle["write_pos"].clone()

            reset()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                launch()
            torch.cuda.current_stream().wait_stream(stream)

            self.assertEqual(spy["verify"], 2)
            self.assertEqual(spy["after_verify"], 2)

            for _ in range(2):
                reset()
                graph.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(out, eager_out))
                self.assertTrue(torch.equal(spec_state.temporal, eager_temporal))
                self.assertTrue(torch.equal(spec_state.conv[0], eager_conv))
                self.assertTrue(torch.equal(bundle["write_pos"], eager_wp))


@unittest.skipUnless(is_sail(), "requires PPU")
class TestPLAStepFoldVerify(unittest.TestCase):
    def test_pending_fold_uses_prepared_decays(self):
        # A large first gate makes subtracting FP32 prefixes lose the second
        # gate. Use distinct layer factors, slot 0, row 1 and ring wraparound.
        import math

        def zeros(*shape, dtype=torch.float32):
            return torch.zeros(*shape, device="cuda", dtype=dtype)

        h = zeros(2, 1, 1, 128, 128, dtype=torch.bfloat16)
        d = zeros(2, 2, 1, 16, 128)
        k = torch.zeros_like(d)
        g = zeros(2, 2, 1, 16)
        decays = zeros(2, 2, 1, 5)
        d[:, 1, 0, 15, 0] = k[:, 1, 0, 15, 0] = 1
        g[:, 1, 0, 15] = -(2**24)
        for layer, factor in enumerate((0.5, 0.25)):
            g[layer, 1, 0, 0] = math.log(factor)
            decays[layer, 1, 0, 1] = factor
            decays[layer, 1, 0, 2] = 1
        slot = zeros(1, dtype=torch.int32)
        wp = torch.tensor([0, 2], device="cuda", dtype=torch.int32)
        base = torch.tensor([0, 15], device="cuda", dtype=torch.int32)
        flush = torch.tensor([0, 1], device="cuda", dtype=torch.int8)
        gdn_mod.commit_gdn_replayssm_circular(
            checkpoint_state=h,
            d_cache=d,
            k_cache=k,
            g_cache=g,
            d_residual_cache=None,
            k_residual_cache=None,
            state_batch_indices=slot,
            replay_indices=slot + 1,
            write_pos=wp,
            cache_base=base,
            is_flush=flush,
            accept_lens=slot,
            fold_decays=decays,
        )
        self.assertEqual(h[:, 0, 0, 0, 0].tolist(), [0.5, 0.25])
        self.assertEqual((wp[1].item(), base[1].item(), flush[1].item()), (0, 1, 0))

    def test_next_verify_folds_once(self):
        from unittest.mock import patch

        from sglang.srt import runtime_context as ctx
        from sglang.srt.mem_cache import memory_pool as mem

        launch = gdn_mod._load_step_fold_verify()
        if launch is None or torch.cuda.get_device_name() != "ZW-M890P":
            self.skipTest("requires the M890P PLA Step Fold extension")
        spec = SimpleNamespace(
            speculative_algorithm="EAGLE",
            speculative_adaptive=False,
            speculative_eagle_topk=1,
        )
        parallel = SimpleNamespace(
            attn_tp_size=1, pp_size=1, tp_size=8, enable_cp_tp_group_sharing=False
        )
        memory = SimpleNamespace(
            enable_page_major_kv_layout=False,
            disable_radix_cache=True,
            enable_unified_memory=False,
            enable_hierarchical_cache=False,
        )
        disagg = SimpleNamespace(
            disaggregation_mode="decode",
            disaggregation_transfer_backend="fake",
            enable_pd_role_switch=False,
        )
        with (
            envs.SGLANG_SAIL_PLA_CUDA.override(True),
            envs.SGLANG_SAIL_GDN_REPLAYSSM_FUSE_FOLD_INTO_VERIFY.override(True),
            patch.object(ctx, "get_parallel", return_value=parallel),
            patch.object(mem, "get_parallel", return_value=parallel),
            patch.object(ctx, "get_disagg", return_value=disagg),
            patch.object(ctx, "get_memory", return_value=memory),
            patch.object(ctx, "get_spec", return_value=spec),
            patch.object(
                mem, "maybe_init_custom_mem_pool", return_value=(False, None, None)
            ),
            patch.object(mem.MambaPool, "_warmup_fused_copy_slot_kernel"),
        ):
            for dtype in (torch.bfloat16, torch.float16, torch.float32):
                launch = gdn_mod._load_step_fold_verify(dtype)
                if launch is None:
                    with self.subTest(dtype=dtype):
                        self.skipTest(f"installed PLA lacks {dtype} Step Fold")
                    continue
                for width, ring in ((2, 8), (3, 16), (4, 32)):
                    with self.subTest(width=width, requested_ring=ring, dtype=dtype):
                        spec.speculative_num_steps = width - 1
                        spec.speculative_num_draft_tokens = width
                        disagg.disaggregation_transfer_backend = (
                            "mooncake" if width == 4 else "fake"
                        )
                        self._compare_steps(mem, launch, width, ring, dtype)

    def _compare_steps(self, mem, launch, width, ring, dtype):
        from unittest.mock import patch

        from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend

        def pool(length, *, allow_step_fold=True):
            return mem.MambaPool(
                size=6,
                spec_state_size=5,
                cache_params=SimpleNamespace(
                    is_kda=False,
                    shape=SimpleNamespace(
                        conv=[(10240, 3)],
                        temporal=(48, 128, 128),
                        num_k_heads_per_tp=16,
                        disable_conv_window_dedup=False,
                        conv_kernel=4,
                    ),
                    dtype=SimpleNamespace(conv=torch.bfloat16, temporal=dtype),
                ),
                mamba_layer_ids=[0, 1],
                device="cuda:0",
                speculative_num_draft_tokens=width,
                speculative_eagle_topk=1,
                enable_linear_replayssm_spec=True,
                allow_gdn_step_fold=allow_step_fold,
                linear_replayssm_cache_len=length,
            )

        torch.manual_seed(1337)
        fused = pool(ring)
        self.assertEqual(fused.linear_replayssm_cache_len, 16)
        self.assertEqual(fused.mamba_cache.temporal.dtype, dtype)
        self.assertIsNotNone(fused.mamba_cache.replayssm_fold_decays)
        self.assertEqual(fused.mamba_cache.replayssm_d.dtype, torch.float32)
        # A smaller final request cap must respect the solver's native layout.
        if width == 4:
            native = pool(32, allow_step_fold=False)
        else:
            with envs.SGLANG_SAIL_GDN_REPLAYSSM_FUSE_FOLD_INTO_VERIFY.override(False):
                native = pool(32)
        self.assertEqual(native.linear_replayssm_cache_len, 32)
        self.assertIsNone(native.mamba_cache.replayssm_fold_decays)
        native.mamba_cache.temporal.normal_(0, 0.1)
        fused.mamba_cache.temporal.copy_(native.mamba_cache.temporal)
        for p in (native, fused):
            p.replayssm_cache_base.fill_(15)
        src = torch.arange(5, device="cuda", dtype=torch.int32)
        slots = torch.tensor([0, 5, 2, 1, -1], device="cuda")
        rows = src.flip(0)
        offsets = width * torch.arange(6, device="cuda", dtype=torch.int32)
        layer = SimpleNamespace(
            num_k_heads=16,
            num_v_heads=48,
            head_k_dim=128,
            head_v_dim=128,
            A_log=torch.zeros(48, device="cuda"),
            dt_bias=torch.zeros(48, device="cuda", dtype=torch.bfloat16),
        )

        def step(p):
            outputs = []
            for i in range(2):
                q, k, v = x[i].split((16, 16, 48), dim=1)
                a, b = ab[i].split(48, dim=-1)
                outputs.append(
                    GDNAttnBackend._replayssm_target_verify(
                        None,
                        layer=layer,
                        query=q,
                        key=k,
                        value=v,
                        a=a,
                        b=b,
                        mamba_pool=p,
                        layer_cache=p.mamba2_layer_cache(i),
                        cache_indices=slots,
                        replay_indices=rows,
                        query_start_loc=offsets,
                        draft_token_num=width,
                        fixed_verify_width=True,
                    )
                )
            h = p.mamba_cache.temporal.clone()
            commit_gdn_replayssm_after_verify(
                spec_state=p.mamba_cache,
                write_pos=p.replayssm_spec_write_pos,
                cache_base=p.replayssm_cache_base,
                is_flush=p.replayssm_is_flush,
                state_batch_indices=slots,
                replay_indices=rows,
                accept_lens=accept,
                last_correct_step_indices=accept - 1,
                # Reference materializes every round. Pass the actual upstream
                # FP32 policy to the deferred pool to test its override.
                fold_every_commit=p is native or dtype != torch.float32,
                max_spec_len=width,
                src_indices_raw=src,
            )
            return torch.stack(outputs), h

        hits = []

        fixed = getattr(
            gdn_mod._pla_gdn_replayssm_module(), "supports_fixed_step_fold", False
        )

        def record(*args, **kwargs):
            self.assertIs(args[12], None if fixed else offsets)
            result = launch(*args, **kwargs)
            hits.append(result)
            return result

        peak = 0.0

        def check(actual, expected):
            nonlocal peak
            error = (actual.float() - expected.float()).norm()
            rel = (error / expected.float().norm().clamp_min(1e-8)).item()
            self.assertLess(rel, 1e-3, f"step={i}, shape={actual.shape}")
            peak = max(peak, rel)

        for i in range(8):
            slots[:-1] = slots[:-1].roll(1)
            rows[:-1] = rows[:-1].roll(1)
            accept = (src + i) % width + 1
            accept[-1] = 0
            x = torch.randn(2, 5 * width, 80, 128, device="cuda", dtype=torch.bfloat16)
            ab = torch.randn(2, 5 * width, 96, device="cuda", dtype=torch.bfloat16)
            # FP16 bias forces a pre-launch decline. FP32 must resume fusion.
            bias_dtype = {4: torch.float16, 5: torch.float32}.get(i, torch.bfloat16)
            layer.dt_bias = layer.dt_bias.to(bias_dtype)
            expected, old_h = step(native)
            with (
                patch.object(gdn_mod, "_load_step_fold_verify", return_value=record),
                envs.SGLANG_SAIL_PLA_CUDA.override(i != 6),
            ):
                previous = len(hits)
                if i == 2:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        actual, new_h = step(fused)
                    graph.replay()
                else:
                    actual, new_h = step(fused)
            self.assertEqual(hits[previous:], [] if i == 6 else [i != 4] * 2)
            active = rows[:-1].long()
            if i == 6:  # PLA disabled at runtime: commit immediately.
                self.assertTrue(torch.all(fused.replayssm_spec_write_pos[active] == 0))
                self.assertTrue(torch.all(fused.replayssm_is_flush[active] == 0))
            else:
                self.assertTrue(
                    torch.equal(fused.replayssm_spec_write_pos[active], accept[:-1])
                )
                self.assertTrue(torch.all(fused.replayssm_is_flush[active] != 0))
            self.assertEqual(actual[:, -width:].count_nonzero().item(), 0)
            check(actual, expected)
            check(new_h, old_h)
        self.assertEqual(len(hits), 14)
        # Reuse one capture for duplicates, padding and changing source slots.
        requested = torch.full_like(slots, -1)
        fused.materialize_step_fold(requested)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fused.materialize_step_fold(requested)
        pending = fused.mamba_cache.replayssm_pending_rows
        expected_pending = pending.clone()
        requested[:2] = slots[:1]
        expected_pending[slots[0]] = -1
        graph.replay()
        self.assertTrue(torch.equal(pending, expected_pending))
        requested.copy_(slots)
        for _ in range(2):
            graph.replay()
            check(fused.mamba_cache.temporal, native.mamba_cache.temporal)
        print(
            f"Step Fold {dtype} width={width} hits={sum(hits)}/{len(hits)} max_rel_l2={peak:.6g}"
        )


if __name__ == "__main__":
    unittest.main()
