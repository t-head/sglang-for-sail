"""Check SAIL DeepEP FABRIC isolation and the dispatch dtype state switch."""

from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail.moe import deepep as sail_deepep
from sglang.srt.layers.moe import utils as moe_utils
from sglang.srt.layers.moe.token_dispatcher import deepep
from sglang.srt.layers.moe.utils import DeepEPMode, DispatcherOutputDtype
from sglang.srt.runtime_context import get_context, get_resources
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _PlainBuffer:
    num_sms = 20  # DeepEP's default

    @staticmethod
    def get_low_latency_rdma_size_hint(tokens, hidden, ranks, experts):
        return tokens * hidden * ranks * experts

    def __init__(
        self,
        group,
        nvl_bytes,
        rdma_bytes,
        *,
        low_latency_mode,
        num_qps_per_rank,
        allow_mnnvl,
    ):
        self.group = group
        self.nvl_bytes = nvl_bytes
        self.rdma_bytes = rdma_bytes
        self.low_latency_mode = low_latency_mode
        self.num_qps_per_rank = num_qps_per_rank
        self.allow_mnnvl = allow_mnnvl


class _FabricBuffer(_PlainBuffer):
    def __init__(self, *args, use_fabric=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_fabric = use_fabric


class TestDeepEPFabric(CustomTestCase):
    def _build_ll_buffer(self, buffer_facade, buffer_type, *extra_patches):
        group = SimpleNamespace(size=lambda: 2)
        with ExitStack() as stack:
            for context in (
                patch.dict(get_resources().buffers, {}, clear=True),
                patch.object(deepep, "use_deepep", True),
                patch.object(deepep, "Buffer", buffer_type, create=True),
                patch.object(deepep, "_is_npu", False),
                patch.object(deepep, "_set_nvshmem_qp_depth"),
                patch.object(
                    torch.cuda,
                    "get_device_properties",
                    return_value=SimpleNamespace(multi_processor_count=32),
                ),
                *extra_patches,
            ):
                stack.enter_context(context)
            buffer = buffer_facade.get_deepep_buffer(
                group,
                hidden_size=128,
                param_bytes=2,
                deepep_mode=DeepEPMode.LOW_LATENCY,
                num_max_dispatch_tokens_per_rank=64,
                num_experts=4,
            )
            self.assertIs(buffer.group, group)
            self.assertEqual(buffer.nvl_bytes, 0)
            self.assertEqual(buffer.rdma_bytes, 64 * 128 * 2 * 4)
            self.assertEqual(buffer.num_qps_per_rank, 2)
            self.assertTrue(buffer.low_latency_mode)
            # The cache stays in the runtime resources; it is not rebuilt for
            # later call arguments.
            self.assertIs(
                buffer_facade.get_deepep_buffer(None, 0, 0, DeepEPMode.NORMAL),
                buffer,
            )
        return buffer

    def test_shared_buffer_follows_installed_fabric_signature(self):
        for buffer_type in (_PlainBuffer, _FabricBuffer):
            for advertised in (False, True):
                with self.subTest(buffer_type=buffer_type, advertised=advertised):
                    buffer = self._build_ll_buffer(
                        deepep.DeepEPBuffer,
                        buffer_type,
                        patch.object(
                            deepep,
                            "_is_mnnvl_fabric_supported",
                            return_value=advertised,
                        ),
                    )
                    self.assertEqual(buffer.allow_mnnvl, advertised)
                    if buffer_type is _FabricBuffer:
                        self.assertEqual(buffer.use_fabric, advertised)
                    else:
                        self.assertFalse(hasattr(buffer, "use_fabric"))

    def test_sail_buffer_kwargs_follow_installed_signature(self):
        """A SAIL vendor without a use_fabric parameter must still be able to create
        an LL buffer, even when FABRIC is advertised."""
        for buffer_type in (_PlainBuffer, _FabricBuffer):
            supports_fabric = sail_deepep._buffer_supports_use_fabric(buffer_type)
            self.assertEqual(supports_fabric, buffer_type is _FabricBuffer)
            for advertised in (False, True):
                with self.subTest(
                    buffer_type=buffer_type.__name__, advertised=advertised
                ):
                    buffer = self._build_ll_buffer(
                        sail_deepep.SailDeepEPBuffer,
                        buffer_type,
                        patch.object(
                            sail_deepep, "DEEPEP_SUPPORT_USE_FABRIC", supports_fabric
                        ),
                        patch.object(
                            sail_deepep, "DEEPEP_SUPPORT_TIMEOUT_CONTROL", False
                        ),
                        envs.SGLANG_SAIL_MNNVL_FABRIC_SUPPORTED.override(advertised),
                    )
                    self.assertEqual(buffer.allow_mnnvl, advertised)
                    if supports_fabric:
                        self.assertEqual(buffer.use_fabric, advertised)

    def test_uninspectable_vendor_signature_keeps_default_behavior(self):
        """An optional extension that cannot be inspected must neither block the module
        import nor let us guess support for an unknown keyword."""
        for error in (TypeError, ValueError):
            with (
                self.subTest(error=error),
                patch.object(sail_deepep.inspect, "signature", side_effect=error),
            ):
                self.assertFalse(sail_deepep._buffer_supports_use_fabric(object))

    def test_sail_override_without_flashinfer(self):
        """SAIL reads its own fabric flag instead of probing NVIDIA FABRIC."""
        with patch.object(
            deepep,
            "is_flashinfer_available",
            side_effect=AssertionError("SAIL must not probe NVIDIA FABRIC"),
        ):
            with envs.SGLANG_SAIL_MNNVL_FABRIC_SUPPORTED.override(False):
                self.assertFalse(sail_deepep.SailDeepEPBuffer.mnnvl_fabric_supported())
            with envs.SGLANG_SAIL_MNNVL_FABRIC_SUPPORTED.override(True):
                self.assertTrue(sail_deepep.SailDeepEPBuffer.mnnvl_fabric_supported())

    def test_sail_verify_capacity_is_per_rank_and_preserves_explicit_limits(self):
        limit = envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK
        capacity = sail_deepep.SailDeepEPBuffer.dispatch_token_capacity
        with (
            patch.object(limit, "get", return_value=128),
            patch.object(limit, "is_set", return_value=False) as configured,
            patch.object(sail_deepep, "get_disagg") as disagg,
            patch.object(sail_deepep, "get_parallel") as parallel,
            patch.object(
                sail_deepep, "max_speculative_num_draft_tokens", return_value=3
            ) as draft,
            patch.object(
                sail_deepep, "max_decode_batch_tokens", return_value=48 * 3
            ) as tokens,
        ):
            disagg.return_value.disaggregation_mode = "null"
            parallel.return_value.attn_dp_size = 1
            self.assertEqual(capacity(DeepEPMode.AUTO), 144)
            self.assertEqual(capacity(DeepEPMode.LOW_LATENCY), 144)
            self.assertEqual(capacity(DeepEPMode.NORMAL), 128)
            self.assertEqual(
                deepep.DeepEPBuffer.dispatch_token_capacity(DeepEPMode.AUTO), 128
            )
            tokens.return_value = 24 * 3
            self.assertEqual(capacity(DeepEPMode.AUTO), 128)
            tokens.return_value = 512 * 3
            self.assertEqual(capacity(DeepEPMode.AUTO), 1024)
            tokens.return_value = 48 * 3
            configured.return_value = True
            self.assertEqual(capacity(DeepEPMode.AUTO), 128)
            configured.return_value = False
            parallel.return_value.attn_dp_size = 8
            self.assertEqual(capacity(DeepEPMode.AUTO), 128)
            parallel.return_value.attn_dp_size = 1
            disagg.return_value.disaggregation_mode = "prefill"
            self.assertEqual(capacity(DeepEPMode.AUTO), 128)
            disagg.return_value.disaggregation_mode = "null"
            draft.return_value = None
            self.assertEqual(capacity(DeepEPMode.AUTO), 128)

    def test_sail_prefill_prebuilds_one_shared_buffer_before_pool_sizing(self):
        buffer = sail_deepep.SailDeepEPBuffer
        with (
            patch.dict(get_resources().buffers, {}, clear=True),
            get_context().override_server_args(deepep_dispatcher_output_dtype="auto"),
            patch.object(deepep, "use_deepep", True),
            patch.object(deepep, "is_sail", return_value=True),
            patch.object(sail_deepep, "get_disagg") as disagg,
            patch.object(sail_deepep, "get_exec") as execution,
            patch.object(
                sail_deepep, "max_speculative_num_draft_tokens", return_value=None
            ) as draft,
        ):
            moe = execution.return_value.moe
            moe.is_ep_scale_joiner = moe.is_ep_offset_joiner = False
            disagg.return_value.disaggregation_mode = "prefill"
            model = torch.nn.Module()
            model.dispatcher = deepep.DeepEPDispatcher(
                group=None,
                router_topk=2,
                num_experts=4,
                num_local_experts=4,
                hidden_size=128,
                params_dtype=torch.bfloat16,
                deepep_mode=DeepEPMode.AUTO,
            )
            state = buffer._state()
            original = state.registered_layouts.copy()
            with patch.object(model.dispatcher, "prebuild") as prebuild:
                for role in ("null", "decode"):
                    disagg.return_value.disaggregation_mode = role
                    buffer.prebuild_prefill_buffer(model)
                disagg.return_value.disaggregation_mode = "prefill"
                moe.is_ep_offset_joiner = True
                buffer.prebuild_prefill_buffer(model)
                moe.is_ep_offset_joiner = False
                moe.is_ep_scale_joiner = True
                buffer.prebuild_prefill_buffer(model)
                moe.is_ep_scale_joiner = False
                draft.return_value = 4
                buffer.prebuild_prefill_buffer(model)
                draft.return_value = None
                prebuild.assert_not_called()
                buffer.prebuild_prefill_buffer(model)
                state.buffer = object()
                buffer.prebuild_prefill_buffer(model)
                prebuild.assert_called_once_with()
                self.assertEqual(state.registered_layouts, original)

    def test_sail_auto_decode_uses_the_aligned_request_pool(self):
        from sglang.srt.layers import dp_attention
        from sglang.srt.model_executor.cuda_graph_config import Backend

        buffer = sail_deepep.SailDeepEPBuffer
        limit = envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK
        with (
            patch.dict(get_resources().buffers, {}, clear=True),
            get_context().override_server_args(deepep_dispatcher_output_dtype="auto"),
            patch.object(deepep, "use_deepep", True),
            patch.object(deepep, "is_sail", return_value=True),
            patch.object(limit, "get", return_value=128),
            patch.object(limit, "is_set", return_value=False) as explicit,
            patch.object(sail_deepep, "get_disagg") as disagg,
            patch.object(sail_deepep, "get_parallel") as parallel,
            patch.object(sail_deepep, "get_exec") as execution,
            patch.object(
                sail_deepep, "max_speculative_num_draft_tokens", return_value=None
            ),
            patch.object(
                dp_attention, "get_cuda_graph_max_batch_size", return_value=64
            ),
            patch.object(dp_attention, "get_eager_max_batch_size", return_value=56),
        ):
            graph = execution.return_value.graph.cuda_graph_config
            graph.prefill.backend = Backend.DISABLED
            disagg.return_value.disaggregation_mode = "null"
            parallel.return_value.attn_dp_size = 1
            model = torch.nn.Module()
            model.dispatcher = deepep.DeepEPDispatcher(
                group=None,
                router_topk=2,
                num_experts=4,
                num_local_experts=4,
                hidden_size=128,
                params_dtype=torch.bfloat16,
                deepep_mode=DeepEPMode.AUTO,
            )
            state = buffer._state()
            explicit.return_value = True
            buffer.bind_decode_pool(model, 56)
            self.assertEqual(state.registered_layouts, {(128, 128, 4)})
            explicit.return_value = False
            graph.prefill.backend = Backend.FULL
            buffer.bind_decode_pool(model, 56)
            self.assertEqual(state.registered_layouts, {(128, 128, 4)})
            graph.prefill.backend = Backend.DISABLED
            state.buffer = object()
            buffer.bind_decode_pool(model, 56)
            self.assertEqual(state.registered_layouts, {(128, 128, 4)})
            state.buffer = None
            buffer.bind_decode_pool(model, 56)
            self.assertEqual(state.registered_layouts, {(64, 128, 4)})
            for impl in (
                model.dispatcher._normal_dispatcher,
                model.dispatcher._low_latency_dispatcher,
            ):
                self.assertEqual(impl.num_max_dispatch_tokens_per_rank, 64)

    def test_sail_fabric_flag_does_not_leak_into_the_shared_buffer(self):
        with (
            patch.object(deepep, "is_flashinfer_available", return_value=False),
            envs.SGLANG_SAIL_MNNVL_FABRIC_SUPPORTED.override(True),
        ):
            self.assertFalse(deepep.DeepEPBuffer.mnnvl_fabric_supported())


class TestDeepEPDispatcherDtype(CustomTestCase):
    def _dispatcher(self, *, sail=False, npu=False):
        self.enterContext(
            get_context().override_server_args(deepep_dispatcher_output_dtype="auto")
        )
        self.enterContext(envs.SGLANG_DEEPEP_BF16_DISPATCH.override(False))
        self.enterContext(
            envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(64)
        )
        self.enterContext(patch.object(moe_utils, "_is_npu", npu))
        self.enterContext(patch.object(deepep, "use_deepep", True))
        self.enterContext(patch.object(deepep, "_is_npu", npu))
        impl_cls = (
            sail_deepep.SailDeepEPDispatcherImplBase
            if sail
            else deepep._DeepEPDispatcherImplBase
        )
        return impl_cls(
            group=None,
            router_topk=2,
            permute_fusion=False,
            num_experts=4,
            num_local_experts=4,
            hidden_size=128,
            params_dtype=torch.bfloat16,
            deepep_mode=DeepEPMode.NORMAL,
        )

    def test_sail_dtype_switch_clears_previous_transport_flags(self):
        """A missing key must not break initialization, and switching dtype must not
        leave INT8/FP4 state behind."""
        dispatcher = self._dispatcher(sail=True)
        flag_names = ("use_fp8", "use_int8", "use_mxfp4", "use_mxfp8", "use_nvfp4")
        for dtype, active in (
            ("int8", "use_int8"),
            ("bf16", None),
            ("uint8", "use_mxfp4"),
            ("fp8", "use_fp8"),
            ("mxfp4", "use_mxfp4"),
            ("mxfp8", "use_mxfp8"),
            ("bf16", None),
        ):
            with self.subTest(dtype=dtype):
                dispatcher.set_quant_config({"dispatcher_output_dtype": dtype})
                self.assertEqual(dispatcher.deepep_output_dtype.value, dtype)
                self.assertEqual(
                    {name for name in flag_names if getattr(dispatcher, name)},
                    {active} if active else set(),
                )
        with self.assertRaises(RuntimeError):
            dispatcher.set_quant_config({"dispatcher_output_dtype": "nvfp4"})

    def test_nvidia_int8_fallback_remains_fp8(self):
        dispatcher = self._dispatcher()
        dispatcher.set_quant_config({"dispatcher_output_dtype": "int8"})
        self.assertEqual(dispatcher.deepep_output_dtype, DispatcherOutputDtype.FP8)
        self.assertTrue(dispatcher.use_fp8)
        self.assertFalse(dispatcher.use_int8)
        self.assertFalse(dispatcher.use_mxfp4)

    def test_npu_int8_reuses_fp8_transport_without_stale_flags(self):
        dispatcher = self._dispatcher(npu=True)
        dispatcher.set_quant_config({"dispatcher_output_dtype": "int8"})
        self.assertEqual(dispatcher.deepep_output_dtype, DispatcherOutputDtype.INT8)
        self.assertTrue(dispatcher.use_fp8)
        self.assertFalse(dispatcher.use_int8)
        dispatcher.set_quant_config({"dispatcher_output_dtype": "bf16"})
        self.assertFalse(dispatcher.use_fp8)
        self.assertFalse(dispatcher.use_int8)

    def test_dispatcher_installs_sail_impls_only_on_sail(self):
        for sail, expected in (
            (
                True,
                (
                    sail_deepep.SailDeepEPDispatcherImplNormal,
                    sail_deepep.SailDeepEPDispatcherImplLowLatency,
                ),
            ),
            (
                False,
                (
                    deepep._DeepEPDispatcherImplNormal,
                    deepep._DeepEPDispatcherImplLowLatency,
                ),
            ),
        ):
            with (
                self.subTest(sail=sail),
                get_context().override_server_args(
                    deepep_dispatcher_output_dtype="auto"
                ),
                envs.SGLANG_DEEPEP_BF16_DISPATCH.override(False),
                envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(64),
                patch.object(deepep, "use_deepep", True),
                patch.object(deepep, "_is_npu", False),
                patch.object(deepep, "is_sail", return_value=sail),
            ):
                dispatcher = deepep.DeepEPDispatcher(
                    group=None,
                    router_topk=2,
                    num_experts=4,
                    num_local_experts=4,
                    hidden_size=128,
                    params_dtype=torch.bfloat16,
                    deepep_mode=DeepEPMode.AUTO,
                )

            self.assertIsInstance(dispatcher._normal_dispatcher, expected[0])
            self.assertIsInstance(dispatcher._low_latency_dispatcher, expected[1])


if __name__ == "__main__":
    import unittest

    unittest.main()
