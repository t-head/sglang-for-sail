"""CPU routing, ABI-compatibility and fallback contracts for GDN ReplaySSM PLA."""

import contextlib
import sys
import unittest
from contextlib import ExitStack
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.kernels.ops.attention.linear import gdn_nvtx
from sglang.kernels.ops.attention.linear import gdn_replayssm_spec_decode as gdn_mod
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _FakeTritonKernel:
    def __init__(self, launcher):
        self._launcher = launcher

    def __getitem__(self, _grid):
        return self._launcher


def _make_fake_pla_module(*, legacy_cursor=False):
    mod = ModuleType("pla.decode.gdn_replayssm_sglang")
    calls = {}

    def verify(**kwargs):
        calls["verify"] = kwargs
        kwargs["out"].fill_(3.25)
        return kwargs["out"]

    if legacy_cursor:

        def cursors(
            write_pos,
            cache_base,
            is_flush,
            num_accepted,
            replay_indices,
            max_cache_len,
            max_spec_len,
            fold_every_commit=False,
            cache_buf_len=None,
            null_block_id=0,
        ):
            calls["cursors"] = dict(replay_indices=replay_indices)

    else:

        def cursors(
            write_pos,
            cache_base,
            is_flush,
            num_accepted,
            replay_indices,
            state_batch_indices,
            max_cache_len,
            max_spec_len,
            fold_every_commit=False,
            cache_buf_len=None,
            null_block_id=0,
        ):
            calls["cursors"] = dict(
                write_pos=write_pos,
                cache_base=cache_base,
                is_flush=is_flush,
                num_accepted=num_accepted,
                replay_indices=replay_indices,
                state_batch_indices=state_batch_indices,
                max_cache_len=max_cache_len,
                max_spec_len=max_spec_len,
                fold_every_commit=fold_every_commit,
                cache_buf_len=cache_buf_len,
                null_block_id=null_block_id,
            )
            write_pos.add_(1)

    def circular(**kwargs):
        calls["circular"] = kwargs
        kwargs["checkpoint_state"].add_(1.0)

    def after_verify(**kwargs):
        calls["after_verify"] = kwargs
        kwargs["write_pos"].add_(2)
        kwargs["spec_state"].temporal.add_(2.0)

    mod.gdn_replayssm_spec_decode = verify
    mod.commit_gdn_replayssm_spec = cursors
    mod.commit_gdn_replayssm_circular = circular
    mod.commit_gdn_replayssm_after_verify = after_verify
    return mod, calls


def _make_verify_inputs(
    *,
    B=3,
    H=2,
    HV=4,
    K=128,
    V=128,
    T=4,
    L=16,
    state_dtype=torch.float32,
    bias_dtype=torch.bfloat16,
    strided_qkv=True,
    with_residuals=False,
    with_beta=False,
    is_flush_dtype=torch.int8,
    launch_mode="verify",
):
    tokens = B * T
    if strided_qkv:
        packed = torch.randn(tokens, (2 * H * K + HV * V), dtype=torch.bfloat16)
        q_raw, k_raw, v_raw = torch.split(packed, [H * K, H * K, HV * V], dim=-1)
        q = q_raw.reshape(tokens, H, K)
        k = k_raw.reshape(tokens, H, K)
        v = v_raw.reshape(tokens, HV, V)
    else:
        q = torch.randn(tokens, H, K, dtype=torch.bfloat16)
        k = torch.randn(tokens, H, K, dtype=torch.bfloat16)
        v = torch.randn(tokens, HV, V, dtype=torch.bfloat16)
    slots = B + 2
    replay_slots = B + 3
    return dict(
        q=q,
        k=k,
        v=v,
        a=torch.randn(tokens, HV, dtype=torch.bfloat16),
        b=torch.randn(tokens, HV, dtype=torch.bfloat16),
        A_log=torch.randn(HV, dtype=bias_dtype),
        dt_bias=torch.randn(HV, dtype=bias_dtype),
        checkpoint_state=torch.zeros(slots, HV, V, K, dtype=state_dtype),
        d_cache=torch.zeros(replay_slots, HV, L, V, dtype=torch.bfloat16),
        k_cache=torch.zeros(replay_slots, H, L, K, dtype=torch.bfloat16),
        g_cache=torch.zeros(replay_slots, HV, L, dtype=torch.float32),
        rawv_cache=(
            torch.zeros(replay_slots, HV, L, V, dtype=torch.bfloat16)
            if (with_residuals or with_beta)
            else None
        ),
        rawk_cache=(
            torch.zeros(replay_slots, H, L, K, dtype=torch.bfloat16)
            if (with_residuals or with_beta)
            else None
        ),
        beta_cache=(
            torch.zeros(replay_slots, HV, L, dtype=torch.float32) if with_beta else None
        ),
        out=torch.zeros(tokens, HV, V, dtype=torch.bfloat16),
        query_start_loc=torch.arange(0, tokens + 1, T, dtype=torch.int32),
        ssm_state_indices=torch.tensor([1, -1, 2][:B], dtype=torch.int32),
        replay_indices=torch.arange(B, dtype=torch.int32),
        write_pos=torch.zeros(replay_slots, dtype=torch.int32),
        cache_base=torch.zeros(replay_slots, dtype=torch.int32),
        is_flush=torch.zeros(replay_slots, dtype=is_flush_dtype),
        max_cache_len=L,
        max_spec_len=T,
        null_block_id=-1,
        launch_mode=launch_mode,
        dot_precision="tf32",
    )


def _make_commit_inputs(
    *,
    layers=2,
    B=3,
    H=2,
    HV=4,
    K=128,
    V=128,
    L=16,
    state_dtype=torch.float32,
    with_residuals=False,
    with_tracking=False,
    is_flush_dtype=torch.int8,
):
    slots = B + 2
    replay_slots = B + 3
    return dict(
        checkpoint_state=torch.zeros(layers, slots, HV, V, K, dtype=state_dtype),
        d_cache=torch.zeros(layers, replay_slots, HV, L, V, dtype=torch.bfloat16),
        k_cache=torch.zeros(layers, replay_slots, H, L, K, dtype=torch.bfloat16),
        g_cache=torch.zeros(layers, replay_slots, HV, L, dtype=torch.float32),
        d_residual_cache=(
            torch.zeros(layers, replay_slots, HV, L, V, dtype=torch.bfloat16)
            if with_residuals
            else None
        ),
        k_residual_cache=(
            torch.zeros(layers, replay_slots, H, L, K, dtype=torch.bfloat16)
            if with_residuals
            else None
        ),
        state_batch_indices=torch.tensor([1, -1, 2][:B], dtype=torch.int32),
        replay_indices=torch.arange(B, dtype=torch.int32),
        write_pos=torch.zeros(replay_slots, dtype=torch.int32),
        cache_base=torch.zeros(replay_slots, dtype=torch.int32),
        is_flush=torch.zeros(replay_slots, dtype=is_flush_dtype),
        accept_lens=torch.tensor([2, 0, 4][:B], dtype=torch.int32),
        mamba_track_indices=(
            torch.tensor([3, -1, 4][:B], dtype=torch.int32) if with_tracking else None
        ),
        mamba_steps_to_track=(
            torch.tensor([1, -1, 2][:B], dtype=torch.int32) if with_tracking else None
        ),
        null_block_id=-1,
    )


def _make_after_verify_inputs(
    *,
    layers=2,
    B=3,
    H=2,
    HV=4,
    K=128,
    V=128,
    L=16,
    T=4,
    fold_every_commit=True,
    max_spec_len=None,
    with_tracking=True,
    with_src_remap=True,
):
    commit = _make_commit_inputs(
        layers=layers,
        B=B,
        H=H,
        HV=HV,
        K=K,
        V=V,
        L=L,
        state_dtype=torch.bfloat16,
        with_residuals=True,
        with_tracking=with_tracking,
    )
    slots = commit["checkpoint_state"].shape[1]
    dim, width = 16, 3
    pool = torch.zeros(layers, slots, dim, width, dtype=torch.bfloat16)
    window = torch.zeros(layers, B + 1, T, dim, width, dtype=torch.bfloat16)
    spec_state = SimpleNamespace(
        temporal=commit["checkpoint_state"],
        replayssm_d=commit["d_cache"],
        replayssm_k=commit["k_cache"],
        replayssm_g=commit["g_cache"],
        replayssm_rawv=commit["d_residual_cache"],
        replayssm_rawk=commit["k_residual_cache"],
        conv=[pool],
        intermediate_conv_window=[window],
    )
    return dict(
        spec_state=spec_state,
        write_pos=commit["write_pos"],
        cache_base=commit["cache_base"],
        is_flush=commit["is_flush"],
        state_batch_indices=commit["state_batch_indices"],
        replay_indices=commit["replay_indices"],
        accept_lens=commit["accept_lens"],
        last_correct_step_indices=torch.tensor([1, -1, 3][:B], dtype=torch.int32),
        fold_every_commit=fold_every_commit,
        max_spec_len=max_spec_len,
        mamba_track_indices=commit["mamba_track_indices"],
        mamba_steps_to_track=commit["mamba_steps_to_track"],
        src_indices_raw=(
            torch.tensor([2, 0, 1][:B], dtype=torch.int32) if with_src_remap else None
        ),
        null_block_id=-1,
    )


class TestGDNReplaySSMPLADispatch(CustomTestCase):
    def _pla_env(
        self,
        *,
        pla_mod,
        sail=True,
        enabled=True,
        pla_device=True,
    ):
        stack = ExitStack()
        gdn_mod._get_pla_gdn_replayssm_module_cached.cache_clear()
        stack.callback(gdn_mod._get_pla_gdn_replayssm_module_cached.cache_clear)
        stack.enter_context(envs.SGLANG_SAIL_PLA_CUDA.override(enabled))
        stack.enter_context(patch.object(gdn_mod, "is_sail", return_value=sail))
        if pla_device:
            stack.enter_context(
                patch.object(gdn_mod, "_is_pla_device", return_value=True)
            )
        if pla_mod is not None:
            stack.enter_context(
                patch.dict(sys.modules, {"pla.decode.gdn_replayssm_sglang": pla_mod})
            )
        else:
            stack.enter_context(
                patch.dict(sys.modules, {"pla.decode.gdn_replayssm_sglang": None})
            )
        return stack

    def test_verify_needs_dense_host_layout_on_both_backends(self):
        layer = SimpleNamespace(activation="silu", conv_weights=torch.empty(16, 4))
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_target_verify=lambda: True),
            batch_size=3,
            spec_info=SimpleNamespace(draft_token_num=4),
            ragged_verify_layout=None,
            num_padding=0,
        )
        state = torch.empty(3, 4, 32, 64)
        ring = torch.empty(3, 4, 16, 32)
        with (
            patch.object(gdn_nvtx, "_ENABLED", True),
            patch.object(gdn_nvtx, "_PLA_ENABLED", True),
            patch.object(torch.Tensor, "is_cuda", True),
            patch.object(torch, "get_device_module", return_value=torch.cuda),
            patch.object(torch.cuda.nvtx, "range") as timed,
            patch.object(
                gdn_nvtx, "_pla_metadata", return_value=contextlib.nullcontext()
            ) as metadata,
        ):

            @gdn_nvtx.profile_gdn_layer
            def launch(self, layer, batch, rows, impl):
                q = torch.empty(rows, 2, 64, dtype=torch.bfloat16)
                for backend in ("triton", "pla"):
                    with gdn_nvtx.gdn_range(
                        "verify",
                        backend,
                        q,
                        state,
                        3,
                        impl=impl,
                        seqlen=4,
                        ring=ring,
                        launch_mode="verify",
                    ):
                        pass

            for impl in ("recurrent", "replayssm"):
                timed.reset_mock()
                metadata.reset_mock()
                batch.ragged_verify_layout = SimpleNamespace(verify_lens=[4, 0, 2])
                launch(None, layer, batch, 6, impl)
                launch(None, layer, batch, 12, impl)
                batch.ragged_verify_layout = None
                batch.num_padding = 1
                launch(None, layer, batch, 12, impl)
                batch.num_padding = 0
                launch(None, layer, batch, 6, impl)
                launch(None, layer, SimpleNamespace(), 12, impl)
                timed.assert_not_called()
                metadata.assert_not_called()
                launch(None, layer, batch, 12, impl)
                timed.assert_called_once()
                metadata.assert_called_once()
                self.assertEqual(tuple(metadata.call_args.args[-1]), (0, 4, 8, 12))
                self.assertIsNone(gdn_nvtx._VERIFY_OFFSETS.get())

    def test_operator_tag_follows_dispatch(self):
        q = torch.empty(8, 2, 64, dtype=torch.bfloat16)
        state = torch.empty(2, 4, 32, 64)
        layer = SimpleNamespace(activation="silu", conv_weights=torch.empty(16, 4))
        with (
            patch.object(gdn_nvtx, "_ENABLED", True),
            patch.object(torch.Tensor, "is_cuda", True),
            patch.object(
                torch, "get_device_module", return_value=torch.cuda
            ) as device_module,
            patch.object(torch.cuda.nvtx, "mark") as marker,
            patch.object(torch.cuda.nvtx, "range") as timed,
        ):

            @gdn_nvtx.profile_gdn_layer
            def launch(self, layer, batch, backend, mode="verify"):
                with gdn_nvtx.gdn_range(
                    "verify",
                    backend,
                    q,
                    state,
                    2,
                    impl="replayssm",
                    seqlen=4,
                    ring=torch.empty(2, 4, 16, 32),
                    launch_mode=mode,
                ):
                    pass

            batch = SimpleNamespace(
                forward_mode=SimpleNamespace(is_target_verify=lambda: True),
                batch_size=2,
                spec_info=SimpleNamespace(draft_token_num=4),
                ragged_verify_layout=None,
            )
            launch(None, layer, batch, "pla")
            marker.assert_not_called()
            timed.assert_not_called()
            device_module.assert_not_called()
            launch(None, layer, batch, "triton")
            device_module.assert_called_once_with(q.device)
            marker.assert_not_called()
            self.assertEqual(
                timed.call_args.args[0],
                "[GDN]:[D][2]gdn_attn:seqlen_q:4,head_dim_qk:64,head_dim_v:32,"
                "num_heads_qk:2,num_heads_v:4,hidden_act:silu,conv_kdim:4,"
                "batch_size:2,dtype:bf16,ssm_dtype:fp32,replayssm_mode:verify_commit,replayssm_cache_len:16.",
            )
            timed.return_value.__exit__.assert_called_once()
            for mode in ("flush", "both"):
                launch(None, layer, batch, "triton", mode)
            q = q[:6]
            launch(None, layer, batch, "triton")
            with patch.object(gdn_nvtx, "_pla_metadata") as metadata:
                launch(None, layer, batch, "pla")
                metadata.assert_not_called()
            timed.assert_called_once()
            marker.assert_not_called()

        tag = gdn_nvtx._operator_tag(
            "prefill", "chunk", q, state, 2, 2, None, (0, 3, 8), None, layer
        )
        self.assertTrue(tag.startswith("[GDN]:[P][2,200]gdn_attn:"))
        self.assertTrue(tag.endswith("cu_seqlens_q:[0,3,8]."))

    def test_pla_and_triton_case_contract(self):
        # Golden strings also exercised by PLA's native serializer tests.
        q = torch.empty(8, 2, 64, dtype=torch.bfloat16)
        state = torch.empty(2, 4, 32, 64)
        layer = SimpleNamespace(activation="silu", conv_weights=torch.empty(16, 3))
        self.assertEqual(
            gdn_nvtx._operator_tag(
                "prefill", "chunk", q, state, 2, 2, None, (0, 3, 8), None, layer
            ),
            "[GDN]:[P][2,200]gdn_attn:head_dim_qk:64,head_dim_v:32,"
            "num_heads_qk:2,num_heads_v:4,hidden_act:silu,conv_kdim:3,"
            "batch_size:2,dtype:bf16,ssm_dtype:fp32,cu_seqlens_q:[0,3,8].",
        )
        self.assertEqual(
            gdn_nvtx._operator_tag(
                "decode", "recurrent", q, state.bfloat16(), 2, 2, 1, None, None, layer
            ),
            "[GDN]:[D][2]gdn_attn:seqlen_q:1,head_dim_qk:64,head_dim_v:32,"
            "num_heads_qk:2,num_heads_v:4,hidden_act:silu,conv_kdim:3,"
            "batch_size:2,dtype:bf16,ssm_dtype:bf16.",
        )

    def test_pla_metadata_without_framework_tracing(self):
        layer = SimpleNamespace(activation="silu", conv_weights=torch.empty(16, 3))
        hook = Mock(return_value=contextlib.nullcontext())
        with (
            patch.object(gdn_nvtx, "_PLA_ENABLED", True),
            patch.object(gdn_nvtx, "_ENABLED", False),
            patch.object(torch.Tensor, "is_cuda", True),
            patch.object(torch, "get_device_module", return_value=torch.cuda),
            patch.dict(
                sys.modules, {"pla.gdn_nvtx": SimpleNamespace(gdn_metadata=hook)}
            ),
            patch.object(torch.cuda.nvtx, "mark") as marker,
            patch.object(torch.cuda.nvtx, "range") as timed,
        ):

            @gdn_nvtx.profile_gdn_layer
            def launch(self, layer, forward_batch):
                with gdn_nvtx.gdn_range(
                    "prefill",
                    "pla",
                    torch.empty(8, 2, 64),
                    torch.empty(2, 4, 32, 64),
                    2,
                    impl="flashqla",
                    offsets=(0, 3, 8),
                ):
                    pass

            launch(None, layer, SimpleNamespace(forward_mode=None))
            hook.assert_called_once_with("flashqla", "silu", 3, (0, 3, 8))
            marker.assert_not_called()
            timed.assert_not_called()

    def test_skip_incomplete_or_unsupported_cases(self):
        q = torch.empty(1, 7, 2, 64, dtype=torch.bfloat16)
        state = torch.empty(5, 4, 32, 64)
        with (
            patch.object(gdn_nvtx, "_ENABLED", True),
            patch.object(torch.Tensor, "is_cuda", True),
            patch.object(torch, "get_device_module", return_value=torch.cuda),
            patch.object(torch.cuda.nvtx, "range") as timed,
            patch.object(torch.cuda.nvtx, "mark") as marker,
        ):
            gdn_nvtx.gdn_range(
                "decode", "triton", q, state, 2, impl="recurrent", seqlen=1
            )
            token = gdn_nvtx._LAYER.set(
                SimpleNamespace(activation="silu", conv_weights=torch.empty(16, 3))
            )
            try:
                gdn_nvtx.gdn_range(
                    "prefill", "triton", q, state, 2, impl="chunk", lengths=[5, 9]
                )
                gdn_nvtx.gdn_range("commit", "triton", q, state, 2, impl="replayssm")
                gdn_nvtx.gdn_range(
                    "decode", "triton", q, state, 2, impl="recurrent", is_kda=True
                )
                with patch.object(gdn_nvtx, "_ENABLED", False):
                    gdn_nvtx.gdn_range(
                        "decode", "triton", q, state, 2, impl="recurrent", seqlen=1
                    )
            finally:
                gdn_nvtx._LAYER.reset(token)
            timed.assert_not_called()
            marker.assert_not_called()

    def test_nvtx_layer_metadata_is_scoped_even_on_error(self):
        layer = SimpleNamespace(activation="silu", conv_weights=torch.empty(16, 3))
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_draft_extend_v2=lambda: True)
        )
        with (
            patch.object(gdn_nvtx, "_ENABLED", True),
            patch.object(torch.Tensor, "is_cuda", True),
            patch.object(torch, "get_device_module", return_value=torch.cuda),
            patch.object(torch.cuda.nvtx, "mark") as marker,
            patch.object(torch.cuda.nvtx, "range") as timed,
        ):

            @gdn_nvtx.profile_gdn_layer
            def launch(self, layer, forward_batch):
                with gdn_nvtx.gdn_range(
                    "prefill",
                    "pla",
                    torch.empty(1, 5, 2, 64),
                    torch.empty(3, 4, 32, 64),
                    1,
                    impl="flashqla",
                ):
                    raise ValueError("launch failed")

            with self.assertRaisesRegex(ValueError, "launch failed"):
                launch(None, layer, batch)
            marker.assert_not_called()
            timed.assert_not_called()
            self.assertIsNone(gdn_nvtx._LAYER.get())

    def test_verify_routes_to_pla_widens_bf16_params_and_respects_env_switch(self):
        pla_mod, calls = _make_fake_pla_module()
        kwargs = _make_verify_inputs(bias_dtype=torch.bfloat16, strided_qkv=True)
        triton_spec = Mock(side_effect=lambda *a, **kw: kwargs["out"].fill_(-2.0))

        with (
            self._pla_env(pla_mod=pla_mod, enabled=True),
            patch.object(gdn_mod, "_launch_gdn_spec", triton_spec),
        ):
            out = gdn_mod.gdn_replayssm_spec_decode(**kwargs)

        self.assertIs(out, kwargs["out"])
        self.assertTrue(torch.equal(out, torch.full_like(out, 3.25)))
        self.assertEqual(triton_spec.call_count, 0)
        # Strided QKV passes through zero-copy; BF16 A_log/dt_bias widen exactly.
        self.assertIs(calls["verify"]["q"], kwargs["q"])
        self.assertEqual(calls["verify"]["A_log"].dtype, torch.float32)
        self.assertEqual(calls["verify"]["dt_bias"].dtype, torch.float32)
        self.assertTrue(
            torch.equal(calls["verify"]["dt_bias"], kwargs["dt_bias"].float())
        )
        self.assertEqual(kwargs["dt_bias"].dtype, torch.bfloat16)

        # Repeated hot-path probes hit the lru_cache without re-importing.
        with (
            self._pla_env(pla_mod=pla_mod, enabled=True),
            patch.object(
                gdn_mod.importlib, "import_module", return_value=pla_mod
            ) as import_mock,
        ):
            self.assertIs(gdn_mod._pla_gdn_replayssm_module(), pla_mod)
            self.assertIs(gdn_mod._pla_gdn_replayssm_module(), pla_mod)
            self.assertEqual(import_mock.call_count, 1)

        # Disabling SGLANG_SAIL_PLA_CUDA routes back to Triton.
        calls.clear()
        with (
            self._pla_env(pla_mod=pla_mod, enabled=False),
            patch.object(gdn_mod, "_launch_gdn_spec", triton_spec),
        ):
            out = gdn_mod.gdn_replayssm_spec_decode(**kwargs)
        self.assertEqual(calls, {})
        self.assertEqual(triton_spec.call_count, 1)
        self.assertTrue(torch.equal(out, torch.full_like(out, -2.0)))

        # Real CPU tensors never enter PLA even on a SAIL host with the switch on.
        triton_spec.reset_mock()
        with (
            self._pla_env(pla_mod=pla_mod, enabled=True, pla_device=False),
            patch.object(gdn_mod, "_launch_gdn_spec", triton_spec),
        ):
            gdn_mod.gdn_replayssm_spec_decode(**kwargs)
        self.assertEqual(calls, {})
        self.assertEqual(triton_spec.call_count, 1)

    def test_verify_falls_back_on_unsupported_shapes_and_legacy_pla(self):
        cases = (
            ("non_power_of_two_K", dict(K=96, V=128)),
            ("non_power_of_two_L", dict(L=12)),
            ("oversized_K", dict(K=512, V=128)),
            ("shared_mem_overflow", dict(K=256, V=128, T=16, L=16)),
            ("too_many_spec_steps", dict(T=33, L=64)),
        )
        for label, overrides in cases:
            with self.subTest(case=label):
                pla_mod, calls = _make_fake_pla_module()
                kwargs = _make_verify_inputs(**overrides)
                triton_spec = Mock(
                    side_effect=lambda *a, **kw: kwargs["out"].fill_(-5.0)
                )
                with (
                    self._pla_env(pla_mod=pla_mod, enabled=True),
                    patch.object(gdn_mod, "_launch_gdn_spec", triton_spec),
                ):
                    out = gdn_mod.gdn_replayssm_spec_decode(**kwargs)
                self.assertEqual(calls, {})
                self.assertEqual(triton_spec.call_count, 1)
                self.assertTrue(torch.equal(out, torch.full_like(out, -5.0)))

        # Legacy PLA lacking state_batch_indices on commit_gdn_replayssm_spec falls back.
        legacy_mod, legacy_calls = _make_fake_pla_module(legacy_cursor=True)
        kwargs = _make_verify_inputs()
        triton_spec = Mock()
        with (
            self._pla_env(pla_mod=legacy_mod, enabled=True),
            patch.object(gdn_mod, "_launch_gdn_spec", triton_spec),
        ):
            gdn_mod.gdn_replayssm_spec_decode(**kwargs)
        self.assertEqual(legacy_calls, {})
        self.assertEqual(triton_spec.call_count, 1)

        # Missing exact-fold raw buffers raises before entering either backend.
        pla_mod, calls = _make_fake_pla_module()
        bad = _make_verify_inputs(launch_mode="both", with_beta=False)
        with (
            self._pla_env(pla_mod=pla_mod, enabled=True),
            self.assertRaisesRegex(ValueError, "raw replay buffers are required"),
        ):
            gdn_mod.gdn_replayssm_spec_decode(**bad)
        self.assertEqual(calls, {})

    def test_cursors_dispatch_and_validation(self):
        pla_mod, calls = _make_fake_pla_module()
        wp = torch.zeros(5, dtype=torch.int32)
        cb = torch.zeros(5, dtype=torch.int32)
        fl = torch.zeros(5, dtype=torch.int8)
        acc = torch.tensor([1, 2, 3], dtype=torch.int32)
        replay = torch.tensor([0, 1, 2], dtype=torch.int32)
        slots = torch.tensor([4, -1, 5], dtype=torch.int32)

        with self._pla_env(pla_mod=pla_mod, enabled=True):
            gdn_mod.commit_gdn_replayssm_spec(
                wp, cb, fl, acc, replay, slots, 16, None, fold_every_commit=True
            )
        self.assertIs(calls["cursors"]["state_batch_indices"], slots)
        self.assertIsNone(calls["cursors"]["max_spec_len"])
        self.assertTrue(torch.equal(wp, torch.ones_like(wp)))

        # Lazy fold without max_spec_len still raises ValueError before dispatch.
        calls.clear()
        with (
            self._pla_env(pla_mod=pla_mod, enabled=True),
            self.assertRaisesRegex(ValueError, "lazy fold needs max_spec_len"),
        ):
            gdn_mod.commit_gdn_replayssm_spec(
                wp, cb, fl, acc, replay, slots, 16, None, fold_every_commit=False
            )
        self.assertEqual(calls, {})

        # Bool flush tensor is unsupported by PLA's in-place ABI -> falls back to Triton.
        triton_cursor = Mock()
        triton_launcher = Mock(return_value=triton_cursor)
        with (
            self._pla_env(pla_mod=pla_mod, enabled=True),
            patch.object(
                gdn_mod,
                "_advance_gdn_spec_cursors_kernel",
                _FakeTritonKernel(triton_launcher),
            ),
        ):
            gdn_mod.commit_gdn_replayssm_spec(
                wp,
                cb,
                torch.zeros(5, dtype=torch.bool),
                acc,
                replay,
                slots,
                16,
                4,
                fold_every_commit=False,
            )
        self.assertEqual(calls, {})
        self.assertEqual(triton_launcher.call_count, 1)

    def test_circular_commit_routes_and_guards_shared_memory(self):
        pla_mod, calls = _make_fake_pla_module()
        kwargs = _make_commit_inputs(
            state_dtype=torch.bfloat16, with_residuals=True, with_tracking=True
        )
        with self._pla_env(pla_mod=pla_mod, enabled=True):
            gdn_mod.commit_gdn_replayssm_circular(**kwargs)
        self.assertIn("circular", calls)
        self.assertTrue(
            torch.equal(
                kwargs["checkpoint_state"],
                torch.ones_like(kwargs["checkpoint_state"]),
            )
        )

        # K=256, L=64 exceeds PLA commit's 48KiB shared memory -> falls back to Triton.
        calls.clear()
        oversized = _make_commit_inputs(K=256, V=128, L=64)
        compact_launcher = Mock()
        finish_launcher = Mock()
        with (
            self._pla_env(pla_mod=pla_mod, enabled=True),
            patch.object(
                gdn_mod,
                "gdn_replayssm_compact_commit_kernel",
                _FakeTritonKernel(compact_launcher),
            ),
            patch.object(
                gdn_mod,
                "_finish_gdn_replayssm_circular_fold_kernel",
                _FakeTritonKernel(finish_launcher),
            ),
        ):
            gdn_mod.commit_gdn_replayssm_circular(**oversized)
        self.assertEqual(calls, {})
        self.assertEqual(compact_launcher.call_count, 1)
        self.assertEqual(finish_launcher.call_count, 1)

    def test_after_verify_routes_to_pla_and_falls_back_on_oversized_ring(self):
        pla_mod, calls = _make_fake_pla_module()
        kwargs = _make_after_verify_inputs(
            fold_every_commit=True,
            max_spec_len=None,
            with_tracking=True,
            with_src_remap=True,
        )
        with self._pla_env(pla_mod=pla_mod, enabled=True):
            gdn_mod.commit_gdn_replayssm_after_verify(**kwargs)
        self.assertIn("after_verify", calls)
        self.assertIs(
            calls["after_verify"]["src_indices_raw"], kwargs["src_indices_raw"]
        )
        self.assertTrue(
            torch.equal(kwargs["write_pos"], torch.full_like(kwargs["write_pos"], 2))
        )
        self.assertTrue(
            torch.equal(
                kwargs["spec_state"].temporal,
                torch.full_like(kwargs["spec_state"].temporal, 2.0),
            )
        )

        # K=256, L=64 exceeds PLA commit's 48KiB shared memory -> Triton path.
        calls.clear()
        oversized = _make_after_verify_inputs(K=256, V=128, L=64)
        scatter_mock = Mock()
        scatter_mod = ModuleType("sglang.kernels.ops.mamba.mamba_state_scatter_triton")
        scatter_mod.fused_conv_window_scatter_with_mask = scatter_mock
        with (
            self._pla_env(pla_mod=pla_mod, enabled=True),
            patch.dict(sys.modules, {scatter_mod.__name__: scatter_mod}),
            patch.object(gdn_mod, "commit_gdn_replayssm_spec") as spec_mock,
            patch.object(gdn_mod, "commit_gdn_replayssm_circular") as circ_mock,
        ):
            gdn_mod.commit_gdn_replayssm_after_verify(**oversized)
        self.assertEqual(calls, {})
        self.assertEqual(spec_mock.call_count, 1)
        self.assertEqual(circ_mock.call_count, 1)
        self.assertEqual(scatter_mock.call_count, 2)

        # Lazy fold without max_spec_len still raises ValueError before mutating state.
        calls.clear()
        invalid_lazy = _make_after_verify_inputs(
            fold_every_commit=False, max_spec_len=None
        )
        with (
            self._pla_env(pla_mod=pla_mod, enabled=True),
            patch.dict(sys.modules, {scatter_mod.__name__: scatter_mod}),
            self.assertRaisesRegex(ValueError, "lazy fold needs max_spec_len"),
        ):
            gdn_mod.commit_gdn_replayssm_after_verify(**invalid_lazy)
        self.assertEqual(calls, {})


if __name__ == "__main__":
    unittest.main()
