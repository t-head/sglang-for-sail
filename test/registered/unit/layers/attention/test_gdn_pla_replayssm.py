"""CPU routing, ABI-compatibility and fallback contracts for GDN ReplaySSM PLA."""

import sys
import unittest
from contextlib import ExitStack
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch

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


class TestPLAStepFoldGate(unittest.TestCase):
    def test_step_fold_contract(self):
        from sglang.srt import runtime_context as ctx
        from sglang.srt.mem_cache import memory_pool as mem

        spec = SimpleNamespace(
            speculative_algorithm="EAGLE",
            speculative_adaptive=False,
            speculative_num_draft_tokens=4,
            speculative_num_steps=3,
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
        params = SimpleNamespace(
            is_kda=False,
            dtype=SimpleNamespace(conv=torch.bfloat16, temporal=torch.bfloat16),
            shape=SimpleNamespace(temporal=(48, 128, 128), num_k_heads_per_tp=16),
        )

        def eligible(slots=65536, rows=16384):
            return mem.use_pla_gdn_step_fold(
                params,
                spec.speculative_num_draft_tokens,
                1,
                state_slots=slots,
                replay_rows=rows,
            )

        switch = envs.SGLANG_SAIL_GDN_REPLAYSSM_FUSE_FOLD_INTO_VERIFY
        with (
            patch.object(mem, "is_sail", return_value=True),
            patch.object(gdn_mod, "is_sail", return_value=True),
            patch.object(ctx, "get_parallel", return_value=parallel),
            patch.object(mem, "get_parallel", return_value=parallel),
            patch.object(ctx, "get_disagg", return_value=disagg),
            patch.object(ctx, "get_memory", return_value=memory),
            patch.object(ctx, "get_spec", return_value=spec),
            patch.object(torch.cuda, "get_device_name", return_value="ZW-M890P"),
            patch.object(
                gdn_mod, "_load_step_fold_verify", return_value=Mock()
            ) as load,
            envs.SGLANG_SAIL_PLA_CUDA.override(True),
            switch.override(True),
        ):
            for flag in (switch, envs.SGLANG_SAIL_PLA_CUDA):
                with flag.override(False):
                    self.assertFalse(eligible())
            self.assertFalse(eligible(slots=65537))
            self.assertFalse(eligible(rows=16385))
            load.assert_not_called()
            with patch.object(disagg, "disaggregation_transfer_backend", "mooncake"):
                self.assertTrue(eligible())
                with patch.object(disagg, "disaggregation_mode", "prefill"):
                    self.assertFalse(eligible())
            for steps, width in ((1, 2), (2, 3), (3, 4)):
                spec.speculative_num_steps = steps
                spec.speculative_num_draft_tokens = width
                for dtype in (torch.bfloat16, torch.float16, torch.float32):
                    with patch.object(params.dtype, "temporal", dtype):
                        self.assertTrue(eligible())
                        load.assert_called_with(dtype)
            for obj, key, value in (
                (parallel, "attn_tp_size", 2),
                (parallel, "pp_size", 2),
                (parallel, "enable_cp_tp_group_sharing", True),
                (params.dtype, "temporal", torch.float64),
                (params.dtype, "conv", torch.float16),
                (params.shape, "temporal", (48, 64, 128)),
                (params.shape, "temporal", (48, 128, 64)),
                (params.shape, "temporal", (24, 128, 128)),
                (params.shape, "num_k_heads_per_tp", 8),
                (params, "is_kda", True),
                (spec, "speculative_num_steps", 2),
                (spec, "speculative_num_draft_tokens", 5),
                (spec, "speculative_eagle_topk", 2),
                (spec, "speculative_adaptive", True),
                (spec, "speculative_algorithm", "DFLASH"),
                (disagg, "disaggregation_mode", "prefill"),
                (disagg, "disaggregation_transfer_backend", "nixl"),
                (disagg, "enable_pd_role_switch", True),
                (memory, "disable_radix_cache", False),
                (memory, "enable_unified_memory", True),
                (memory, "enable_page_major_kv_layout", True),
            ):
                with self.subTest(key=key, value=value), patch.object(obj, key, value):
                    self.assertFalse(eligible())
            load.return_value = None
            self.assertFalse(eligible())

    def test_step_fold_wrapper_without_runtime_context(self):
        from sglang.srt import runtime_context as ctx

        launch = Mock()
        with (
            patch.object(ctx, "get_spec", side_effect=AssertionError),
            patch.object(ctx, "get_parallel", side_effect=AssertionError),
            patch.object(gdn_mod, "is_sail", return_value=True),
            patch.object(gdn_mod, "_load_step_fold_verify", return_value=launch),
            envs.SGLANG_SAIL_PLA_CUDA.override(True),
            envs.SGLANG_SAIL_GDN_REPLAYSSM_FUSE_FOLD_INTO_VERIFY.override(True),
        ):
            self.assertIs(gdn_mod.pla_step_fold_verify(4, torch.bfloat16), launch)
            self.assertIsNone(gdn_mod.pla_step_fold_verify(5, torch.bfloat16))

    def test_materialize_only_requested_slots(self):
        from sglang.srt.mem_cache.memory_pool import MambaPool

        pool = MambaPool.__new__(MambaPool)
        pool._pending_rows = torch.full((128,), -1, dtype=torch.int32)
        pool._pending_rows[[0, 5, 23, 127]] = torch.tensor(
            [4, 7, 2, 8], dtype=torch.int32
        )
        pool.mamba_cache = Mock()
        pool.replayssm_spec_write_pos = pool.replayssm_cache_base = Mock()
        pool.replayssm_is_flush = Mock()
        with patch.object(gdn_mod, "commit_gdn_replayssm_circular") as commit:
            pool.materialize_step_fold([])
            commit.assert_not_called()
            for indices, expected in (
                ([5], {5: 7}),
                ([23, -1, 23, 5, 128, 2**32], {23: 2}),
                ([0, 0, -1], {0: 4}),
                ([-1, 128, 23], {}),
            ):
                before = pool._pending_rows.clone()
                pool.materialize_step_fold(indices)
                args = commit.call_args.kwargs
                slots = args["state_batch_indices"]
                rows = args["replay_indices"]
                self.assertEqual(slots.numel(), len(indices))
                active = slots >= 0
                self.assertEqual(active.sum().item(), len(expected))
                self.assertEqual(
                    dict(zip(slots[active].tolist(), rows[active].tolist())), expected
                )
                for slot in expected:
                    before[slot] = -1
                self.assertTrue(torch.equal(pool._pending_rows, before))

            commit.side_effect = RuntimeError("commit failed")
            with self.assertRaisesRegex(RuntimeError, "commit failed"):
                pool.materialize_step_fold([127])
            self.assertEqual(pool._pending_rows[127].item(), 8)

    def test_pd_rebind_invalidates_only_new_slots(self):
        from sglang.srt.mem_cache.allocator.mamba import MambaSlotAllocator
        from sglang.srt.mem_cache.kv.state_storage import StateStorage
        from sglang.srt.mem_cache.memory_pool import MambaPool

        storage = StateStorage.empty("mamba")
        storage.pool = object.__new__(MambaPool)
        storage.pool.replayssm_write_pos = None
        # Slot 1 is being recycled. Its old row 2 now belongs to slot 2.
        storage.pool._pending_rows = torch.tensor([-1, 2, 2], dtype=torch.int32)
        storage.slots = MambaSlotAllocator(2, "cpu")
        table = SimpleNamespace(
            device="cpu",
            enable_mamba_extra_buffer=False,
            req_index_to_mamba_index_mapping=torch.zeros(3, dtype=torch.int32),
        )
        fresh = SimpleNamespace(kv=SimpleNamespace(holds_mamba=False))
        live = SimpleNamespace(
            kv=SimpleNamespace(holds_mamba=True, mamba_pool_idx=torch.tensor(2))
        )
        storage.acquire(table, [fresh, live], [1, 2])
        self.assertEqual(storage.pool._pending_rows.tolist(), [-1, -1, 2])
        self.assertEqual(table.req_index_to_mamba_index_mapping.tolist(), [0, 1, 2])

    def test_legacy_pla_does_not_opt_in(self):
        for mod in (
            None,
            SimpleNamespace(),
            SimpleNamespace(try_step_fold_verify=Mock()),
        ):
            with patch.dict(sys.modules, {"pla.decode.gdn_replayssm_sglang": mod}):
                self.assertIsNone(gdn_mod._load_step_fold_verify.__wrapped__())

    def test_pla_loader_error_falls_back_to_triton(self):
        args = _make_verify_inputs()
        with (
            patch.object(gdn_mod, "is_sail", return_value=True),
            envs.SGLANG_SAIL_PLA_CUDA.override(True),
            patch.object(gdn_mod, "_launch_gdn_spec") as triton_verify,
            patch.object(
                gdn_mod.importlib, "import_module", side_effect=OSError("ABI")
            ),
        ):
            cache = gdn_mod._get_pla_gdn_replayssm_module_cached
            cache.cache_clear()
            self.addCleanup(cache.cache_clear)
            self.assertIsNone(gdn_mod._load_step_fold_verify.__wrapped__())
            self.assertIs(gdn_mod.gdn_replayssm_spec_decode(**args), args["out"])
            triton_verify.assert_called_once()

    def test_fp32_pending_prefix_controls_cursor_policy(self):
        scatter_mod = ModuleType("sglang.kernels.ops.mamba.mamba_state_scatter_triton")
        scatter_mod.fused_conv_window_scatter_with_mask = Mock()
        for fused in (False, True):
            prepare = Mock()
            pla = SimpleNamespace(prepare_step_fold_decays=prepare)
            args = _make_after_verify_inputs(
                fold_every_commit=False, max_spec_len=4, with_tracking=False
            )
            state = args["spec_state"]
            state.temporal = state.temporal.float()
            if fused:
                state.replayssm_fold_decays = torch.zeros(2, 6, 48, 5)
                state.replayssm_pending_rows = torch.full((6,), -1, dtype=torch.int32)
            with (
                self.subTest(fused=fused),
                patch.dict(sys.modules, {scatter_mod.__name__: scatter_mod}),
                patch.object(gdn_mod, "_pla_gdn_replayssm_module", return_value=None),
                patch.dict(sys.modules, {"pla.decode.gdn_replayssm_sglang": pla}),
                envs.SGLANG_SAIL_PLA_CUDA.override(True),
                envs.SGLANG_SAIL_GDN_REPLAYSSM_FUSE_FOLD_INTO_VERIFY.override(True),
                patch.object(gdn_mod, "commit_gdn_replayssm_spec") as cursors,
                patch.object(gdn_mod, "commit_gdn_replayssm_circular") as commit,
            ):
                gdn_mod.commit_gdn_replayssm_after_verify(**args)
                self.assertEqual(cursors.call_args.kwargs["fold_every_commit"], fused)
                self.assertEqual(commit.call_count, int(not fused))
                self.assertEqual(prepare.call_count, int(fused))

    def test_requires_both_step_fold_operations(self):
        launch = Mock()
        mod = SimpleNamespace(
            try_step_fold_verify=launch,
            supports_step_fold_state=lambda dtype: dtype == torch.bfloat16,
        )
        with patch.dict(sys.modules, {"pla.decode.gdn_replayssm_sglang": mod}):
            resolve = gdn_mod._load_step_fold_verify.__wrapped__
            self.assertIsNone(resolve(torch.bfloat16))
            mod.prepare_step_fold_decays = Mock()
            self.assertIs(resolve(torch.bfloat16), launch)
            self.assertIsNone(resolve(torch.float16))
            self.assertIsNone(resolve(torch.float32))
            mod.try_step_fold_verify = None
            self.assertIsNone(resolve(torch.bfloat16))

    def test_step_fold_projection_matches_native_verify(self):
        for dtype, dot, projection in (
            (torch.bfloat16, "tf32", None),
            (torch.float16, "tf32", "bf16"),
            (torch.float32, "tf32", "tf32"),
            (torch.float32, "ieee", "ieee"),
        ):
            with self.subTest(dtype=dtype, dot=dot):
                args = _make_verify_inputs(B=1, H=16, HV=48, state_dtype=dtype)
                args.update(
                    dot_precision=dot,
                    fold_decays=torch.zeros((4, 48, 5)),
                    fixed_verify_width=True,
                )
                launch = Mock(return_value=True)
                with patch.object(gdn_mod, "pla_step_fold_verify", return_value=launch):
                    out = gdn_mod.gdn_replayssm_spec_decode(**args)
                self.assertIs(out, args["out"])
                launch.assert_called_once()
                self.assertEqual(
                    launch.call_args.kwargs.get("projection_precision"), projection
                )

    def test_fixed_verify_offsets_and_native_fallback(self):
        args = _make_verify_inputs(B=2, H=16, HV=48, state_dtype=torch.bfloat16)
        args["fold_decays"] = torch.zeros((5, 48, 5))
        launch = Mock(return_value=True)
        mod = SimpleNamespace()
        with (
            patch.object(gdn_mod, "pla_step_fold_verify", return_value=launch),
            patch.object(gdn_mod, "_pla_gdn_replayssm_module", return_value=mod),
            patch.object(gdn_mod, "commit_gdn_replayssm_circular") as fold,
            patch.object(gdn_mod, "_launch_gdn_spec") as native,
        ):
            gdn_mod.gdn_replayssm_spec_decode(**args, fixed_verify_width=True)
            self.assertIs(launch.call_args.args[12], args["query_start_loc"])
            mod.supports_fixed_step_fold = True
            gdn_mod.gdn_replayssm_spec_decode(**args, fixed_verify_width=True)
            self.assertIsNone(launch.call_args.args[12])
            fold.assert_not_called()
            # Equal row counts alone must not opt a ragged batch into fusion.
            gdn_mod.gdn_replayssm_spec_decode(**args, fixed_verify_width=False)
            self.assertEqual(launch.call_count, 2)
            fold.assert_called_once()
            self.assertIs(native.call_args.args[15], args["query_start_loc"])

    def test_launch_error_is_not_retried(self):
        args = _make_verify_inputs(B=1, H=16, HV=48, state_dtype=torch.bfloat16)
        args["fold_decays"] = torch.zeros((4, 48, 5))
        args["fixed_verify_width"] = True
        launch = Mock(side_effect=RuntimeError("launch error"))
        with (
            patch.object(gdn_mod, "pla_step_fold_verify", return_value=launch),
            patch.object(gdn_mod, "commit_gdn_replayssm_circular") as fallback,
            self.assertRaisesRegex(RuntimeError, "launch error"),
        ):
            gdn_mod.gdn_replayssm_spec_decode(**args)
        launch.assert_called_once()
        fallback.assert_not_called()


if __name__ == "__main__":
    unittest.main()
