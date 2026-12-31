"""Unit tests for Sail/PPU AllGather + GEMM dispatch and layer_boundary wiring."""

import types
import unittest
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.deep_gemm_wrapper import all_gather_gemm as ag_mod
from sglang.srt.layers.layer_boundary import (
    BatchVariant,
    declare_attn,
    declare_ffn,
    layer_stack,
)
from sglang.srt.layers.layer_boundary.layout import TokenAxis
from sglang.srt.layers.layer_boundary.residual.attn_bank import (
    AttnBankState,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _FakeGroup:
    def __init__(self, world_size: int = 8):
        self.world_size = world_size
        self.device_group = object()
        self.ag_calls = []

    def all_gather_into_tensor(self, output: torch.Tensor, input_: torch.Tensor):
        self.ag_calls.append((tuple(input_.shape), input_.dtype, tuple(output.shape)))
        # Fill deterministically by repeating the shard along dim 0.
        output.copy_(input_.repeat(self.world_size, 1))


class TestSailSpAgGemmDispatch(CustomTestCase):
    def setUp(self):
        ag_mod._fixed_fp8_workspaces.clear()
        ag_mod._bf16_workspaces.clear()
        ag_mod._gemm_rs_workspaces.clear()
        ag_mod._retired_workspaces.clear()
        ag_mod._workspace_last_stream.clear()
        ag_mod._device_sm_counts.clear()

    def test_default_env_flag_is_off(self):
        with (
            envs.SGLANG_SAIL_SP_AG_GEMM.override(False),
            envs.SGLANG_SAIL_SP_GEMM_RS.override(False),
        ):
            self.assertFalse(envs.SGLANG_SAIL_SP_AG_GEMM.get())
            self.assertFalse(envs.SGLANG_SAIL_SP_GEMM_RS.get())

    def test_initial_workspace_capacity_sizing(self):
        # Fallback when runtime context is unavailable -> 4096 floor, pow2 growth.
        with patch.object(ag_mod, "get_disagg", side_effect=RuntimeError("unset")):
            self.assertEqual(ag_mod._initial_workspace_capacity(160), 4096)
            self.assertEqual(ag_mod._initial_workspace_capacity(4096), 4096)
            self.assertEqual(ag_mod._initial_workspace_capacity(5000), 8192)

        # Disaggregated decode worker sizes from decode.max_bs * spec tokens.
        fake_disagg = types.SimpleNamespace(disaggregation_mode="decode")
        fake_exec = types.SimpleNamespace(
            graph=types.SimpleNamespace(
                cuda_graph_config=types.SimpleNamespace(
                    decode=types.SimpleNamespace(max_bs=128)
                )
            )
        )
        fake_spec = types.SimpleNamespace(speculative_num_draft_tokens=8)
        with (
            patch.object(ag_mod, "get_disagg", return_value=fake_disagg),
            patch.object(ag_mod, "get_exec", return_value=fake_exec),
            patch.object(ag_mod, "get_spec", return_value=fake_spec),
        ):
            self.assertEqual(ag_mod._initial_workspace_capacity(160), 1024)

        # Colocate / prefill worker sizes from chunked_prefill_size (capped at 16384).
        fake_disagg_none = types.SimpleNamespace(disaggregation_mode="null")
        fake_sched = types.SimpleNamespace(chunked_prefill_size=8192)
        with (
            patch.object(ag_mod, "get_disagg", return_value=fake_disagg_none),
            patch.object(ag_mod, "get_schedule", return_value=fake_sched),
        ):
            self.assertEqual(ag_mod._initial_workspace_capacity(160), 8192)

    def test_bf16_try_gemm_rs_gating_and_graph_capture_safety(self):
        group = _FakeGroup(world_size=8)
        w = torch.randn((7168, 1536), dtype=torch.bfloat16)
        fake_dg = MagicMock()
        fake_ws = MagicMock()
        fake_ws.num_max_rows = 4096
        fake_dg.get_workspace_for_gemm_reduce_scatter.return_value = fake_ws

        with (
            patch.object(ag_mod, "_deep_gemm", fake_dg),
            patch.object(ag_mod, "is_sail", return_value=True),
            patch.object(ag_mod, "_is_tbo_enabled", return_value=False),
            patch.object(ag_mod, "get_disagg", side_effect=RuntimeError("unset")),
            patch("torch.cuda.current_device", return_value=0),
        ):
            # Skips workspace allocation during CUDA Graph capture.
            with patch("torch.cuda.is_current_stream_capturing", return_value=True):
                x_cap = torch.randn((512, 1536), dtype=torch.bfloat16)
                self.assertIsNone(
                    ag_mod.try_bf16_gemm_nt_reduce_scatter(x_cap, w, group=group)
                )
                fake_dg.get_workspace_for_gemm_reduce_scatter.assert_not_called()

            with patch("torch.cuda.is_current_stream_capturing", return_value=False):
                # m_local < 64 (e.g. M=160 -> 20 rows/rank on TP8) skips fused path.
                x_small_tile = torch.randn((160, 1536), dtype=torch.bfloat16)
                self.assertIsNone(
                    ag_mod.try_bf16_gemm_nt_reduce_scatter(x_small_tile, w, group=group)
                )
                # M % world != 0 skips fused path.
                x_unaligned = torch.randn((516, 1536), dtype=torch.bfloat16)
                self.assertIsNone(
                    ag_mod.try_bf16_gemm_nt_reduce_scatter(x_unaligned, w, group=group)
                )
                # N % 16 != 0 skips fused path.
                w_bad_n = torch.randn((7160, 1536), dtype=torch.bfloat16)
                x_ok = torch.randn((512, 1536), dtype=torch.bfloat16)
                self.assertIsNone(
                    ag_mod.try_bf16_gemm_nt_reduce_scatter(x_ok, w_bad_n, group=group)
                )
                # Eligible M=512 (m_local=64) and Prefill M=4096 hit fused GEMM+RS and share 1 workspace.
                out_dec = ag_mod.try_bf16_gemm_nt_reduce_scatter(x_ok, w, group=group)
                self.assertIsNotNone(out_dec)
                self.assertEqual(tuple(out_dec.shape), (64, 7168))
                x_pf = torch.randn((4096, 1536), dtype=torch.bfloat16)
                out_pf = ag_mod.try_bf16_gemm_nt_reduce_scatter(x_pf, w, group=group)
                self.assertIsNotNone(out_pf)
                self.assertEqual(tuple(out_pf.shape), (512, 7168))
                fake_dg.get_workspace_for_gemm_reduce_scatter.assert_called_once_with(
                    group.device_group, 4096, 7168
                )
                self.assertEqual(fake_dg.bf16_gemm_nt_reduce_scatter.call_count, 2)

    def test_fp8_path_a_allocates_only_in_capture_mode_and_reuses_in_eager(self):
        group = _FakeGroup(world_size=8)
        x_shard = torch.randn((20, 7168), dtype=torch.bfloat16)  # M_global = 160
        w_fp8 = torch.empty((6400, 7168), dtype=torch.uint8)
        w_scale = torch.ones((6400, 1), dtype=torch.float32)
        out = torch.empty((160, 6400), dtype=torch.bfloat16)

        fake_ws = MagicMock()
        fake_dg = MagicMock()
        fake_dg.get_workspace_for_all_gather_gemm.return_value = fake_ws

        def fake_quant(x):
            return (
                torch.zeros(x.shape, dtype=torch.uint8),
                torch.ones((x.shape[0], 1), dtype=torch.float32),
            )

        with (
            patch.object(ag_mod, "_deep_gemm", fake_dg),
            patch.object(ag_mod, "is_sail", return_value=True),
            patch.object(ag_mod, "_is_tbo_enabled", return_value=False),
            patch("torch.cuda.is_current_stream_capturing", return_value=False),
            patch("torch.cuda.current_device", return_value=0),
            patch(
                "sglang.kernels.ops.quantization.fp8_kernel.sglang_per_token_quant_fp8",
                side_effect=fake_quant,
            ),
            patch(
                "sglang.srt.layers.deep_gemm_wrapper.entrypoint.gemm_nt_f8f8bf16",
            ),
        ):
            # Regular eager mode (not capture warmup) must NOT leak fixed-shape workspaces.
            with patch.object(ag_mod, "get_is_capture_mode", return_value=False):
                ag_mod.fp8_channelwise_all_gather_gemm_nt(
                    x_shard, (w_fp8, w_scale), out, group=group
                )
            fake_dg.get_workspace_for_all_gather_gemm.assert_not_called()
            self.assertEqual(len(group.ag_calls), 1)
            group.ag_calls.clear()

            # Capture warmup allocates and caches the fixed-shape workspace.
            with patch.object(ag_mod, "get_is_capture_mode", return_value=True):
                ret = ag_mod.fp8_channelwise_all_gather_gemm_nt(
                    x_shard, (w_fp8, w_scale), out, group=group
                )
            self.assertIs(ret, out)
            fake_dg.get_workspace_for_all_gather_gemm.assert_called_once_with(
                group.device_group,
                mode="channelwise",
                fixed_shape=(160, 6400, 7168),
            )
            self.assertEqual(fake_dg.fp8_all_gather_gemm_nt.call_count, 1)
            self.assertEqual(len(group.ag_calls), 0)

            # Subsequent eager call with the already-cached bucket reuses it.
            with patch.object(ag_mod, "get_is_capture_mode", return_value=False):
                ag_mod.fp8_channelwise_all_gather_gemm_nt(
                    x_shard, (w_fp8, w_scale), out, group=group
                )
            self.assertEqual(fake_dg.fp8_all_gather_gemm_nt.call_count, 2)
            self.assertEqual(len(group.ag_calls), 0)

    def test_fp8_path_a_skips_alloc_during_graph_capture(self):
        group = _FakeGroup(world_size=8)
        x_shard = torch.randn((20, 7168), dtype=torch.bfloat16)  # M_global = 160
        w_fp8 = torch.empty((6400, 7168), dtype=torch.uint8)
        w_scale = torch.ones((6400, 1), dtype=torch.float32)
        out = torch.empty((160, 6400), dtype=torch.bfloat16)

        fake_dg = MagicMock()

        def fake_quant(x):
            return (
                torch.zeros(x.shape, dtype=torch.uint8),
                torch.ones((x.shape[0], 1), dtype=torch.float32),
            )

        gemm_calls = []

        def fake_gemm(lhs, rhs, dst):
            gemm_calls.append((lhs[0].shape, rhs[0].shape, dst.shape))

        with (
            patch.object(ag_mod, "_deep_gemm", fake_dg),
            patch.object(ag_mod, "is_sail", return_value=True),
            patch.object(ag_mod, "_is_tbo_enabled", return_value=False),
            patch.object(ag_mod, "get_is_capture_mode", return_value=True),
            patch("torch.cuda.is_current_stream_capturing", return_value=True),
            patch("torch.cuda.current_device", return_value=0),
            patch(
                "sglang.kernels.ops.quantization.fp8_kernel.sglang_per_token_quant_fp8",
                side_effect=fake_quant,
            ),
            patch(
                "sglang.srt.layers.deep_gemm_wrapper.entrypoint.gemm_nt_f8f8bf16",
                side_effect=fake_gemm,
            ),
        ):
            ag_mod.fp8_channelwise_all_gather_gemm_nt(
                x_shard, (w_fp8, w_scale), out, group=group
            )
            fake_dg.get_workspace_for_all_gather_gemm.assert_not_called()
            # Falls back to Path C (BF16 gather + quant + GEMM) since M=160 < 512.
            self.assertEqual(len(group.ag_calls), 1)
            self.assertEqual(group.ag_calls[0][1], torch.bfloat16)
            self.assertEqual(len(gemm_calls), 1)

    def test_fp8_path_b_views_fp8_as_uint8_for_pynccl_all_gather(self):
        group = _FakeGroup(world_size=8)
        x_shard = torch.randn((512, 7168), dtype=torch.bfloat16)  # M_global = 4096
        fp8_dtype = getattr(torch, "float8_e4m3fn", torch.uint8)
        w_fp8 = torch.empty((6400, 7168), dtype=fp8_dtype)
        w_scale = torch.ones((6400, 1), dtype=torch.float32)
        out = torch.empty((4096, 6400), dtype=torch.bfloat16)

        quant_shapes = []

        def fake_quant(x):
            quant_shapes.append(tuple(x.shape))
            return (
                torch.zeros(x.shape, dtype=fp8_dtype),
                torch.ones((x.shape[0], 1), dtype=torch.float32),
            )

        gemm_calls = []

        def fake_gemm(lhs, rhs, dst):
            gemm_calls.append((tuple(lhs[0].shape), lhs[0].dtype, tuple(lhs[1].shape)))

        with (
            patch.object(ag_mod, "_deep_gemm", None),
            patch(
                "sglang.kernels.ops.quantization.fp8_kernel.sglang_per_token_quant_fp8",
                side_effect=fake_quant,
            ),
            patch(
                "sglang.srt.layers.deep_gemm_wrapper.entrypoint.gemm_nt_f8f8bf16",
                side_effect=fake_gemm,
            ),
        ):
            ag_mod.fp8_channelwise_all_gather_gemm_nt(
                x_shard, (w_fp8, w_scale), out, group=group
            )
            # Quantizes ONLY the local shard [512, 7168], NOT [4096, 7168].
            self.assertEqual(quant_shapes, [(512, 7168)])
            # AllGather receives uint8 view for pynccl graph-capture compatibility.
            self.assertEqual(len(group.ag_calls), 2)
            self.assertEqual(
                group.ag_calls[0], ((512, 7168), torch.uint8, (4096, 7168))
            )
            self.assertEqual(group.ag_calls[1], ((512, 1), torch.float32, (4096, 1)))
            # GEMM receives the original FP8 tensor dtype.
            self.assertEqual(gemm_calls, [((4096, 7168), fp8_dtype, (4096, 1))])

    def test_workspace_allocation_failure_propagates_no_per_rank_fallback(self):
        group = _FakeGroup(world_size=8)
        fake_dg = MagicMock()
        fake_dg.get_workspace_for_all_gather_gemm.side_effect = RuntimeError("OOM")
        fake_dg.get_workspace_for_gemm_reduce_scatter.side_effect = RuntimeError("OOM")
        x_shard = torch.randn((512, 7168), dtype=torch.bfloat16)
        w = torch.randn((6400, 7168), dtype=torch.bfloat16)
        x_rs = torch.randn((512, 1536), dtype=torch.bfloat16)
        w_rs = torch.randn((7168, 1536), dtype=torch.bfloat16)

        with (
            patch.object(ag_mod, "_deep_gemm", fake_dg),
            patch.object(ag_mod, "is_sail", return_value=True),
            patch.object(ag_mod, "_is_tbo_enabled", return_value=False),
            patch.object(ag_mod, "get_is_capture_mode", return_value=True),
            patch("torch.cuda.is_current_stream_capturing", return_value=False),
            patch("torch.cuda.current_device", return_value=0),
        ):
            with self.assertRaisesRegex(RuntimeError, "OOM"):
                ag_mod.try_bf16_all_gather_gemm_nt(x_shard, w, group=group)
            with self.assertRaisesRegex(RuntimeError, "OOM"):
                ag_mod.try_bf16_gemm_nt_reduce_scatter(x_rs, w_rs, group=group)
            x_dec = torch.randn((20, 7168), dtype=torch.bfloat16)
            w_fp8 = torch.empty((6400, 7168), dtype=torch.uint8)
            w_scale = torch.ones((6400, 1), dtype=torch.float32)
            out_dec = torch.empty((160, 6400), dtype=torch.bfloat16)
            with self.assertRaisesRegex(RuntimeError, "OOM"):
                ag_mod.fp8_channelwise_all_gather_gemm_nt(
                    x_dec, (w_fp8, w_scale), out_dec, group=group
                )

    def test_tbo_disables_shared_workspace_fusion(self):
        group = _FakeGroup(world_size=8)
        fake_dg = MagicMock()
        x_shard = torch.randn((512, 7168), dtype=torch.bfloat16)
        w = torch.randn((6400, 7168), dtype=torch.bfloat16)
        x_rs = torch.randn((512, 1536), dtype=torch.bfloat16)
        w_rs = torch.randn((7168, 1536), dtype=torch.bfloat16)

        with (
            patch.object(ag_mod, "_deep_gemm", fake_dg),
            patch.object(ag_mod, "is_sail", return_value=True),
            patch.object(ag_mod, "_is_tbo_enabled", return_value=True),
            patch("torch.cuda.is_current_stream_capturing", return_value=False),
            patch("torch.cuda.current_device", return_value=0),
        ):
            self.assertIsNone(
                ag_mod.try_bf16_all_gather_gemm_nt(x_shard, w, group=group)
            )
            self.assertIsNone(
                ag_mod.try_bf16_gemm_nt_reduce_scatter(x_rs, w_rs, group=group)
            )
            fake_dg.get_workspace_for_all_gather_gemm.assert_not_called()
            fake_dg.get_workspace_for_gemm_reduce_scatter.assert_not_called()

    def test_close_workspaces_per_group_and_retired(self):
        g_a = object()
        g_b = object()
        ws_a_fp8 = MagicMock()
        ws_a_bf16 = MagicMock()
        ws_a_retired = MagicMock()
        ws_b_rs = MagicMock()

        ag_mod._fixed_fp8_workspaces[(id(g_a), 160, 6400, 7168, 0)] = ws_a_fp8
        ag_mod._bf16_workspaces[(id(g_a), 7168, 0)] = ws_a_bf16
        ag_mod._retired_workspaces.append((id(g_a), ws_a_retired))
        ag_mod._gemm_rs_workspaces[(id(g_b), 7168, 0)] = ws_b_rs

        ag_mod.close_all_gather_gemm_workspaces(g_a)
        ws_a_fp8.close.assert_called_once()
        ws_a_bf16.close.assert_called_once()
        ws_a_retired.close.assert_called_once()
        ws_b_rs.close.assert_not_called()
        self.assertEqual(len(ag_mod._gemm_rs_workspaces), 1)

        ag_mod.close_all_gather_gemm_workspaces()
        ws_b_rs.close.assert_called_once()
        self.assertEqual(len(ag_mod._gemm_rs_workspaces), 0)

    def test_fp8_empty_batch_noop(self):
        group = _FakeGroup(world_size=8)
        x_shard = torch.empty((0, 7168), dtype=torch.bfloat16)
        w_fp8 = torch.empty((6400, 7168), dtype=torch.uint8)
        w_scale = torch.ones((6400, 1), dtype=torch.float32)
        out = torch.empty((0, 6400), dtype=torch.bfloat16)
        ret = ag_mod.fp8_channelwise_all_gather_gemm_nt(
            x_shard, (w_fp8, w_scale), out, group=group
        )
        self.assertIs(ret, out)
        self.assertEqual(len(group.ag_calls), 0)

    def test_workspace_guards_cross_stream_and_capture_isolation(self):
        ws = object()
        stream_a = MagicMock(name="stream_a")
        stream_b = MagicMock(name="stream_b")
        cuda_dev = torch.device("cuda", 0)
        called = []

        with (
            patch.object(ag_mod, "_is_eplb_active", return_value=False),
            patch("torch.cuda.is_current_stream_capturing", return_value=False),
            patch(
                "torch.cuda.current_stream", side_effect=[stream_a, stream_a, stream_b]
            ),
        ):
            ag_mod._run_with_workspace_guards(ws, cuda_dev, lambda: called.append(1))
            stream_a.wait_stream.assert_not_called()
            # Same stream: zero wait_stream overhead.
            ag_mod._run_with_workspace_guards(ws, cuda_dev, lambda: called.append(2))
            stream_a.wait_stream.assert_not_called()
            # Different stream in eager mode: serialize workspace epoch.
            ag_mod._run_with_workspace_guards(ws, cuda_dev, lambda: called.append(3))
            stream_b.wait_stream.assert_called_once_with(stream_a)

        # Capture mode clears last_stream and never issues cross-stream wait_stream.
        with (
            patch.object(ag_mod, "_is_eplb_active", return_value=False),
            patch("torch.cuda.is_current_stream_capturing", return_value=True),
        ):
            ag_mod._run_with_workspace_guards(ws, cuda_dev, lambda: called.append(4))
        self.assertNotIn(id(ws), ag_mod._workspace_last_stream)
        self.assertEqual(called, [1, 2, 3, 4])

    def test_workspace_guards_eplb_sm_reservation_caches_device_props(self):
        ws = object()
        cpu_dev = torch.device("cpu")
        fake_dg = MagicMock()
        fake_dg.get_num_sms.return_value = 39
        fake_props = MagicMock(multi_processor_count=39)
        seen_sms = []
        fake_dg.set_num_sms.side_effect = seen_sms.append

        with (
            patch.object(ag_mod, "_deep_gemm", fake_dg),
            patch.object(ag_mod, "_is_eplb_active", return_value=True),
            patch("torch.cuda.is_current_stream_capturing", return_value=False),
            patch("torch.cuda.current_device", return_value=0),
            patch(
                "torch.cuda.get_device_properties", return_value=fake_props
            ) as mock_props,
            envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS.override(3),
        ):
            ag_mod._run_with_workspace_guards(ws, cpu_dev, lambda: None)
            ag_mod._run_with_workspace_guards(ws, cpu_dev, lambda: None)
            # Device SM count is cached per device index (only 1 get_device_properties call).
            mock_props.assert_called_once_with(0)
        self.assertEqual(seen_sms, [36, 39, 36, 39])

        # Inactive EPLB leaves SM count untouched.
        seen_sms.clear()
        with (
            patch.object(ag_mod, "_deep_gemm", fake_dg),
            patch.object(ag_mod, "_is_eplb_active", return_value=False),
            patch("torch.cuda.is_current_stream_capturing", return_value=False),
        ):
            ag_mod._run_with_workspace_guards(ws, cpu_dev, lambda: None)
        self.assertEqual(seen_sms, [])

    def test_bf16_try_all_gather_gemm_gating(self):
        group = _FakeGroup(world_size=8)
        w = torch.randn((6400, 7168), dtype=torch.bfloat16)
        x_small = torch.randn((128, 7168), dtype=torch.bfloat16)  # M_global = 1024
        fake_dg = MagicMock()
        fake_ws = MagicMock()
        fake_ws.num_max_rows = 4096
        fake_dg.get_workspace_for_all_gather_gemm.return_value = fake_ws

        with (
            patch.object(ag_mod, "_deep_gemm", fake_dg),
            patch.object(ag_mod, "is_sail", return_value=True),
            patch.object(ag_mod, "_is_tbo_enabled", return_value=False),
            patch.object(ag_mod, "get_disagg", side_effect=RuntimeError("unset")),
            patch("torch.cuda.is_current_stream_capturing", return_value=False),
            patch("torch.cuda.current_device", return_value=0),
        ):
            # M=1024 is skipped in both prefill-only and decode+prefill modes.
            self.assertIsNone(
                ag_mod.try_bf16_all_gather_gemm_nt(
                    x_small, w, group=group, num_tokens=1020
                )
            )
            self.assertIsNone(
                ag_mod.try_bf16_all_gather_gemm_nt(
                    x_small, w, group=group, include_decode=True
                )
            )
            # Decode M=160 hits when include_decode=True and skips when False.
            x_dec = torch.randn((20, 7168), dtype=torch.bfloat16)
            self.assertIsNone(ag_mod.try_bf16_all_gather_gemm_nt(x_dec, w, group=group))
            out_dec = ag_mod.try_bf16_all_gather_gemm_nt(
                x_dec, w, group=group, include_decode=True
            )
            self.assertIsNotNone(out_dec)
            self.assertEqual(tuple(out_dec.shape), (160, 6400))
            # Large M (4096) hits DeepGEMM BF16 AG+GEMM and narrows to num_tokens.
            x_large = torch.randn((512, 7168), dtype=torch.bfloat16)
            out = ag_mod.try_bf16_all_gather_gemm_nt(
                x_large, w, group=group, num_tokens=4091
            )
            self.assertIsNotNone(out)
            self.assertEqual(tuple(out.shape), (4091, 6400))
            self.assertEqual(fake_dg.bf16_all_gather_gemm_nt.call_count, 2)


class TestLayerBoundaryOrdinaryAttnTpGather(CustomTestCase):
    def test_ordinary_gather_deferred_only_when_sharded_and_opted_in(self):
        import test_declared_decoder_boundary as fixture

        from sglang.srt.layers.layer_boundary import append_stages
        from sglang.srt.layers.layer_boundary.residual.attn_bank import (
            AttnBank,
            AttnBankOutputRead,
        )

        parallel = fixture.parallel_of(attn_dp=1, attn_tp=8)
        parallel.pp_size = 1

        def build_l1_boundary(*, reads_slices: bool, opt_in: bool):
            bank = AttnBank()
            state = AttnBankState.facts(reads_slices=reads_slices)
            final_read = AttnBankOutputRead(
                bank,
                None,
                None,
                fixture.Norm(),
                reads_attn_tp_slices=reads_slices,
            )
            with fixture.planning(parallel, a2a=True):
                with layer_stack(final_read=final_read):
                    append_stages(
                        (
                            declare_attn(
                                read=state.attn_readout, update=state.attn_update
                            ),
                            fixture.Norm(),
                        ),
                        (
                            declare_ffn(
                                read=state.ffn_readout,
                                update=state.ffn_update,
                                sparse=True,
                                next_layer_sparse=True,
                            ),
                            fixture.Norm(),
                        ),
                    )
                    attn_b1, _ = append_stages(
                        (
                            declare_attn(
                                read=state.attn_readout,
                                update=state.attn_update,
                                gathers_attn_tp_input_on_ordinary=opt_in,
                            ),
                            fixture.Norm(),
                        ),
                        (
                            declare_ffn(
                                read=state.ffn_readout,
                                update=state.ffn_update,
                                sparse=True,
                                next_layer_sparse=False,
                            ),
                            fixture.Norm(),
                        ),
                    )
            return attn_b1

        # Sharded bank + opt-in -> ORDINARY defers ATTN_TP gather and marks capture_gathers_attn_tp.
        b_opt = build_l1_boundary(reads_slices=True, opt_in=True)
        ord_entry = b_opt.plan.paths[BatchVariant.ORDINARY].entry
        self.assertIsNone(ord_entry.input_move)
        self.assertIn(TokenAxis.ATTN_TP, ord_entry.input_rows.sharded)
        self.assertTrue(ord_entry.capture_gathers_attn_tp)
        self.assertTrue(b_opt.input_on_attn_tp_slices)
        for variant, path in b_opt.plan.paths.items():
            if variant is not BatchVariant.ORDINARY:
                self.assertFalse(path.entry.capture_gathers_attn_tp)
        if BatchVariant.UNPADDED in b_opt.plan.paths:
            unpadded_entry = b_opt.plan.paths[BatchVariant.UNPADDED].entry
            self.assertNotIn(TokenAxis.ATTN_TP, unpadded_entry.input_rows.sharded)

        # Sharded bank without opt-in -> boundary gathers ATTN_TP, capture_gathers_attn_tp=False.
        b_default = build_l1_boundary(reads_slices=True, opt_in=False)
        self.assertFalse(b_default.input_on_attn_tp_slices)
        self.assertFalse(
            b_default.plan.paths[BatchVariant.ORDINARY].entry.capture_gathers_attn_tp
        )
        self.assertIsNotNone(
            b_default.plan.paths[BatchVariant.ORDINARY].entry.input_move
        )

        # Unsharded bank (SGLANG_K3_SP_ATTN_RES=0) with opt-in -> no effect.
        b_full = build_l1_boundary(reads_slices=False, opt_in=True)
        self.assertFalse(b_full.input_on_attn_tp_slices)
        self.assertFalse(
            b_full.plan.paths[BatchVariant.ORDINARY].entry.capture_gathers_attn_tp
        )

    def test_ordinary_scatter_and_closed_loop_ag_rs_contracts(self):
        import test_declared_decoder_boundary as fixture

        from sglang.srt.layers.layer_boundary import append_stages
        from sglang.srt.layers.layer_boundary.residual.attn_bank import (
            AttnBank,
            AttnBankOutputRead,
        )

        parallel = fixture.parallel_of(attn_dp=1, attn_tp=8)
        parallel.pp_size = 1

        def build_l1_pair(*, ag_opt_in: bool, rs_opt_in: bool):
            bank = AttnBank()
            state = AttnBankState.facts(reads_slices=True)
            final_read = AttnBankOutputRead(
                bank,
                None,
                None,
                fixture.Norm(),
                reads_attn_tp_slices=True,
            )
            with fixture.planning(parallel, a2a=True):
                with layer_stack(final_read=final_read):
                    append_stages(
                        (
                            declare_attn(
                                read=state.attn_readout, update=state.attn_update
                            ),
                            fixture.Norm(),
                        ),
                        (
                            declare_ffn(
                                read=state.ffn_readout,
                                update=state.ffn_update,
                                sparse=True,
                                next_layer_sparse=True,
                            ),
                            fixture.Norm(),
                        ),
                    )
                    attn_b1, ffn_b1 = append_stages(
                        (
                            declare_attn(
                                read=state.attn_readout,
                                update=state.attn_update,
                                gathers_attn_tp_input_on_ordinary=ag_opt_in,
                                scatters_attn_tp_output_on_ordinary=rs_opt_in,
                            ),
                            fixture.Norm(),
                        ),
                        (
                            declare_ffn(
                                read=state.ffn_readout,
                                update=state.ffn_update,
                                sparse=True,
                                next_layer_sparse=False,
                            ),
                            fixture.Norm(),
                        ),
                    )
            return attn_b1, ffn_b1

        # Closed loop (both AG and RS opted in): ORDINARY neither gathers on entry
        # nor owes ATTN_TP reduction on exit; FFN entry receives sharded rows with no RS move.
        attn_b, ffn_b = build_l1_pair(ag_opt_in=True, rs_opt_in=True)
        ord_attn = attn_b.plan.paths[BatchVariant.ORDINARY]
        self.assertIsNone(ord_attn.entry.input_move)
        self.assertIn(TokenAxis.ATTN_TP, ord_attn.entry.input_rows.sharded)
        self.assertIn(TokenAxis.ATTN_TP, ord_attn.output.layout.sharded)
        self.assertIsNone(ord_attn.output.group)
        self.assertFalse(ord_attn.output.always_partial)
        ord_ffn = ffn_b.plan.paths[BatchVariant.ORDINARY]
        self.assertIsNone(ord_ffn.entry.declared_sum)
        self.assertIsNone(ord_ffn.entry.input_move)
        self.assertIn(TokenAxis.ATTN_TP, ord_ffn.entry.input_rows.sharded)
        if BatchVariant.UNPADDED in attn_b.plan.paths:
            unpadded_attn = attn_b.plan.paths[BatchVariant.UNPADDED]
            self.assertNotIn(TokenAxis.ATTN_TP, unpadded_attn.output.layout.sharded)
            self.assertIsNotNone(unpadded_attn.output.group)

        # RS-only (AG off, RS on): entry still gathers, output is already sharded.
        attn_rs, ffn_rs = build_l1_pair(ag_opt_in=False, rs_opt_in=True)
        self.assertIsNotNone(attn_rs.plan.paths[BatchVariant.ORDINARY].entry.input_move)
        self.assertIn(
            TokenAxis.ATTN_TP,
            attn_rs.plan.paths[BatchVariant.ORDINARY].output.layout.sharded,
        )
        self.assertIsNone(ffn_rs.plan.paths[BatchVariant.ORDINARY].entry.declared_sum)

    def test_kimi_k3_stage_facts_and_decoder_layer_idle_and_ordinary_wiring(self):
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.models import kimi_k3

        def make_config(*, full_rank_gate: bool):
            return types.SimpleNamespace(
                is_moe=True,
                num_experts=8,
                attn_res_block_size=8,
                first_k_dense_replace=1,
                moe_layer_freq=1,
                moe_latent_size=None,
                routed_expert_hidden_size=None,
                linear_attn_config={"use_full_rank_gate": full_rank_gate},
                is_kda_layer=lambda idx: idx % 4 != 3,
                use_latent_moe=False,
            )

        fake_parallel = types.SimpleNamespace(
            attn_cp_size=1,
            attn_tp_size=8,
            cp_strategy="interleave",
            enable_cp_tp_group_sharing=False,
        )

        with (
            patch.object(kimi_k3, "is_sail", return_value=True),
            patch.object(kimi_k3, "_carries_bank_slices", return_value=True),
            patch.object(kimi_k3, "_fuses_attn_all_reduce", return_value=False),
            patch.object(kimi_k3, "get_parallel", return_value=fake_parallel),
            patch.object(kimi_k3, "linear_attn_parallel_group", return_value="attn_tp"),
            envs.SGLANG_SAIL_SP_AG_GEMM.override(True),
            envs.SGLANG_SAIL_SP_GEMM_RS.override(True),
        ):
            # Full-rank-gate KDA layer after MoE enables both AG+GEMM and GEMM+RS.
            attn_kda, _ = kimi_k3._stage_facts(
                make_config(full_rank_gate=True), 2, sp_collective=False
            )
            self.assertTrue(attn_kda.gathers_attn_tp_input_on_ordinary)
            self.assertTrue(attn_kda.scatters_attn_tp_output_on_ordinary)

            # Non-full-rank-gate KDA layer does NOT defer AG+GEMM.
            attn_low_rank, _ = kimi_k3._stage_facts(
                make_config(full_rank_gate=False), 2, sp_collective=False
            )
            self.assertFalse(attn_low_rank.gathers_attn_tp_input_on_ordinary)
            self.assertTrue(attn_low_rank.scatters_attn_tp_output_on_ordinary)

            # MLA layer (layer 3) does NOT defer KDA AG+GEMM, still enables GEMM+RS.
            attn_mla, _ = kimi_k3._stage_facts(
                make_config(full_rank_gate=True), 3, sp_collective=False
            )
            self.assertFalse(attn_mla.gathers_attn_tp_input_on_ordinary)
            self.assertTrue(attn_mla.scatters_attn_tp_output_on_ordinary)

        # Verify KimiK3DecoderLayer._run_self_attn IDLE shape contract across all 4 (AG, RS) combinations
        # and ORDINARY flag propagation + finally cleanup.
        layer = kimi_k3.KimiK3DecoderLayer.__new__(kimi_k3.KimiK3DecoderLayer)
        torch.nn.Module.__init__(layer)
        layer.next_full_attention_layer_id = None
        layer.self_attn = MagicMock(spec=kimi_k3.KimiK3DeltaAttention)
        layer.self_attn._scatter_o_proj_output = False
        layer.self_attn.return_value = torch.ones((4, 16), dtype=torch.bfloat16)

        idle_fb = types.SimpleNamespace(forward_mode=ForwardMode.IDLE)
        ord_fb = types.SimpleNamespace(forward_mode=ForwardMode.DECODE)
        x_in = torch.randn((4, 16), dtype=torch.bfloat16)

        with patch.object(kimi_k3, "get_parallel", return_value=fake_parallel):
            for ag_on, rs_on, expected_rows in [
                (False, False, 4),
                (True, False, 32),
                (False, True, 0),
                (True, True, 4),
            ]:
                layer.attn_boundary = MagicMock()
                layer.attn_boundary.input_on_attn_tp_slices_for.return_value = ag_on
                layer.attn_boundary.output_on_attn_tp_slices_for.return_value = rs_on
                x_case = (
                    torch.randn((16, 16), dtype=torch.bfloat16)
                    if (not ag_on and rs_on)
                    else x_in
                )
                out_idle = layer._attend(x_case, None, idle_fb, None)
                self.assertEqual(
                    out_idle.shape[0],
                    2 if (not ag_on and rs_on) else expected_rows,
                )

            # ORDINARY passes input_on_attn_tp_slices=True, sets & clears _scatter_o_proj_output.
            layer.attn_boundary.input_on_attn_tp_slices_for.return_value = True
            layer.attn_boundary.output_on_attn_tp_slices_for.return_value = True
            seen_scatter = []

            def fake_attn(**kwargs):
                seen_scatter.append(
                    (
                        kwargs.get("input_on_attn_tp_slices"),
                        layer.self_attn._scatter_o_proj_output,
                    )
                )
                return torch.zeros((4, 16), dtype=torch.bfloat16)

            layer.self_attn.side_effect = fake_attn
            layer._attend(x_in, None, ord_fb, None)
            self.assertEqual(seen_scatter, [(True, True)])
            self.assertFalse(layer.self_attn._scatter_o_proj_output)

            # Under LayerNorm SP (sp_gathered=True), rows are already gathered by
            # _run_self_attn so _attend must not defer AG or scatter o_proj again.
            seen_scatter.clear()
            layer._attend(x_in, None, ord_fb, None, sp_gathered=True)
            self.assertEqual(seen_scatter, [(None, False)])
            self.assertFalse(layer.self_attn._scatter_o_proj_output)


if __name__ == "__main__":
    unittest.main()
