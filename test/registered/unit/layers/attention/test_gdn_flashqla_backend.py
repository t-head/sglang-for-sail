"""Policy and adapter tests for the PPU PLA FlashQLA GDN prefill backend.

These run on CPU: the PLA extension is replaced by a fake
``pla.prefill.flashqla`` module, so the adapter's argument marshalling and the
per-runner default's gating are covered without PPU hardware or a built PLA
wheel. The kernel itself is validated on the PPU cluster.
"""

import sys
import types
import unittest
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.linear import gdn_backend
from sglang.srt.layers.attention.linear.gdn_backend import (
    GDNKernelDispatcher,
    ppu_pla_gdn_prefill_default,
)
from sglang.srt.layers.attention.linear.kernels import gdn_flashqla
from sglang.srt.layers.attention.linear.utils import (
    LinearAttnKernelBackend,
    resolve_linear_attn_backends,
)
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


def _publish(testcase, **fields):
    base = dict(
        linear_attn_backend="triton",
        linear_attn_prefill_backend=None,
        enable_deterministic_inference=False,
        enable_page_major_kv_layout=False,
        enable_mis=False,
    )
    base.update(fields)
    override = get_context().override_server_args(**base)
    override.install()
    testcase.addCleanup(override.restore)


def _gdn_config(**overrides):
    config = dict(
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_num_value_heads=32,
        linear_num_key_heads=16,
    )
    config.update(overrides)
    return SimpleNamespace(**config)


@contextmanager
def _fake_pla(record):
    def chunk_gated_delta_rule_fwd(q, k, v, g, beta, **kwargs):
        record.update(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            **kwargs,
        )
        return None, None, v.clone(), None, None

    flashqla = types.ModuleType("pla.prefill.flashqla")
    flashqla.chunk_gated_delta_rule_fwd = chunk_gated_delta_rule_fwd
    prefill = types.ModuleType("pla.prefill")
    prefill.flashqla = flashqla
    pla = types.ModuleType("pla")
    pla.prefill = prefill
    with patch.dict(
        sys.modules,
        {
            "pla": pla,
            "pla.prefill": prefill,
            "pla.prefill.flashqla": flashqla,
        },
    ):
        yield record


class TestPPUPLAGDNPrefillDefault(CustomTestCase):
    def test_packed_prefill_reuses_convolution_output(self):
        from sglang.srt.layers.attention.linear.kernels.gdn_flashqla import (
            FlashQLAGDNKernel,
        )

        with _fake_pla({}):
            kernel = FlashQLAGDNKernel()
        layer = SimpleNamespace(
            num_v_heads=16,
            num_q_heads=2,
            num_k_heads=2,
            A_log=torch.ones(16),
            dt_bias=torch.zeros(16),
        )
        qkv = torch.ones(3, 20 * 128, dtype=torch.bfloat16)
        gates = torch.ones(3, 16, dtype=qkv.dtype)
        indices = torch.tensor([-1, 2], dtype=torch.int32)
        starts = torch.tensor([0, 1, 3], dtype=torch.int32)
        output = object()

        def packed(buffer, a, b, *args, **kwargs):
            self.assertIs(buffer, qkv)
            self.assertIs(a, gates)
            self.assertEqual(kwargs["initial_state_indices"].tolist(), [0, 2])
            return None, None, output, None, None

        kernel._packed = packed
        self.assertIs(
            kernel.try_packed(layer, qkv, gates, gates, None, indices, starts), output
        )
        self.assertIsNone(
            kernel.try_packed(layer, qkv, gates.float(), gates, None, indices, starts)
        )

    def make_runner(
        self, *, ppu=True, tp_size=8, sail_env=True, gdn_config=None, **fields
    ):
        _publish(self, **fields)
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(gdn_backend, "is_sail", return_value=ppu))
        stack.enter_context(
            patch.object(
                gdn_backend,
                "hybrid_gdn_config",
                return_value=_gdn_config() if gdn_config is None else gdn_config,
            )
        )
        stack.enter_context(
            patch.object(
                gdn_backend,
                "get_parallel",
                return_value=SimpleNamespace(attn_tp_size=tp_size),
            )
        )
        stack.enter_context(
            patch.object(
                gdn_backend, "get_pla_op", return_value=object() if sail_env else None
            )
        )
        stack.enter_context(envs.SGLANG_SAIL_PLA_CUDA.override(sail_env))
        return SimpleNamespace(model_config=SimpleNamespace())

    def assert_default(self, runner, expected):
        self.assertEqual(ppu_pla_gdn_prefill_default(runner), expected)

    def test_selects_flashqla_for_supported_gdn(self):
        runner = self.make_runner()
        self.assert_default(runner, "flashqla")

    def test_selects_flashqla_after_tp_sharding(self):
        # 32/16 heads sharded by 4 lands on the 8/4 table entry.
        runner = self.make_runner(tp_size=4)
        self.assert_default(runner, "flashqla")

    def test_missing_tc03_extension_keeps_triton(self):
        runner = self.make_runner()
        with (
            patch.object(gdn_backend, "is_sail_v900p", return_value=True),
            patch.object(gdn_backend, "get_pla_op", side_effect=[object(), None]),
        ):
            self.assert_default(runner, None)

    def test_declines_outside_ppu(self):
        self.assert_default(self.make_runner(ppu=False), None)

    def test_declines_when_sail_gates_are_closed(self):
        self.assert_default(self.make_runner(sail_env=False), None)

    def test_declines_on_explicit_prefill_backend(self):
        for backend in ("triton", "flashinfer", "cutedsl"):
            with self.subTest(backend=backend):
                self.assert_default(
                    self.make_runner(linear_attn_prefill_backend=backend), None
                )

    def test_declines_on_non_triton_base_backend(self):
        self.assert_default(self.make_runner(linear_attn_backend="flashinfer"), None)

    def test_declines_with_multi_item_scoring(self):
        self.assert_default(self.make_runner(enable_mis=True), None)

    def test_declines_on_deterministic_inference(self):
        self.assert_default(self.make_runner(enable_deterministic_inference=True), None)

    def test_declines_on_page_major_layout(self):
        self.assert_default(self.make_runner(enable_page_major_kv_layout=True), None)

    def test_declines_on_unsupported_head_dims(self):
        for dims in ({"linear_key_head_dim": 64}, {"linear_value_head_dim": 256}):
            with self.subTest(dims=dims):
                self.assert_default(
                    self.make_runner(gdn_config=_gdn_config(**dims)), None
                )

    def test_declines_when_per_rank_heads_miss_the_dispatch_table(self):
        # 32/16 sharded by 16 gives 2/1, which the PLA table does not cover.
        self.assert_default(self.make_runner(tp_size=16), None)

    def test_declines_when_heads_do_not_divide(self):
        self.assert_default(
            self.make_runner(
                gdn_config=_gdn_config(linear_num_key_heads=12), tp_size=8
            ),
            None,
        )

    def test_declines_for_non_gdn_config(self):
        runner = self.make_runner()
        with patch.object(gdn_backend, "hybrid_gdn_config", return_value=None):
            self.assert_default(runner, None)

    def test_declines_when_tp_size_is_unreadable(self):
        runner = self.make_runner()
        with patch.object(
            gdn_backend,
            "get_parallel",
            side_effect=RuntimeError("parallel not published"),
        ):
            self.assert_default(runner, None)


class TestFlashQLADeterministicValidation(CustomTestCase):
    def _validate(self, *, prefill_backend, deterministic):
        _publish(
            self,
            linear_attn_prefill_backend=prefill_backend,
            enable_deterministic_inference=deterministic,
        )
        gdn_backend._validate_gdn_linear_attn_backends(resolve_linear_attn_backends())

    def test_deterministic_rejects_flashqla_prefill(self):
        with self.assertRaisesRegex(ValueError, "FlashQLA GDN prefill"):
            self._validate(prefill_backend="flashqla", deterministic=True)

    def test_deterministic_allows_triton_prefill(self):
        self._validate(prefill_backend="triton", deterministic=True)

    def test_non_deterministic_allows_flashqla_prefill(self):
        self._validate(prefill_backend="flashqla", deterministic=False)


class TestFlashQLADispatcher(unittest.TestCase):
    def test_rejects_non_ppu_build(self):
        with patch.object(gdn_backend, "is_sail", return_value=False):
            with self.assertRaisesRegex(ValueError, "requires PPU"):
                GDNKernelDispatcher(
                    LinearAttnKernelBackend.TRITON,
                    LinearAttnKernelBackend.FLASHQLA,
                )

    def test_prefill_backend_builds_flashqla_kernel(self):
        kernel = MagicMock()
        with (
            patch.object(gdn_backend, "is_sail", return_value=True),
            patch.object(gdn_flashqla, "FlashQLAGDNKernel", return_value=kernel),
        ):
            dispatcher = GDNKernelDispatcher(
                LinearAttnKernelBackend.TRITON,
                LinearAttnKernelBackend.FLASHQLA,
            )
        self.assertIs(dispatcher.extend_kernel, kernel)

    def _dispatcher(self, kernel):
        with (
            patch.object(gdn_backend, "is_sail", return_value=True),
            patch.object(gdn_flashqla, "FlashQLAGDNKernel", return_value=kernel),
        ):
            return GDNKernelDispatcher(
                LinearAttnKernelBackend.TRITON,
                LinearAttnKernelBackend.FLASHQLA,
            )

    def test_tracked_batches_fall_back_to_triton(self):
        kernel = MagicMock()
        dispatcher = self._dispatcher(kernel)
        tensor = MagicMock()
        with patch.object(dispatcher.triton_kernel, "extend") as triton_extend:
            dispatcher.extend(
                tensor,
                tensor,
                tensor,
                tensor,
                tensor,
                ssm_states=tensor,
                cache_indices=tensor,
                query_start_loc=tensor,
                require_chunk_states=True,
            )
        triton_extend.assert_called_once()
        kernel.extend.assert_not_called()

    def test_state_checkpoint_batches_fall_back_to_triton(self):
        kernel = MagicMock()
        dispatcher = self._dispatcher(kernel)
        tensor = MagicMock()
        with patch.object(dispatcher.triton_kernel, "extend") as triton_extend:
            dispatcher.extend(
                tensor,
                tensor,
                tensor,
                tensor,
                tensor,
                ssm_states=tensor,
                cache_indices=tensor,
                query_start_loc=tensor,
                num_state_checkpoints=4,
            )
        triton_extend.assert_called_once()
        kernel.extend.assert_not_called()

    def test_plain_batches_use_flashqla(self):
        kernel = MagicMock()
        dispatcher = self._dispatcher(kernel)
        tensor = MagicMock()
        with patch.object(dispatcher.triton_kernel, "extend") as triton_extend:
            dispatcher.extend(
                tensor,
                tensor,
                tensor,
                tensor,
                tensor,
                ssm_states=tensor,
                cache_indices=tensor,
                query_start_loc=tensor,
            )
        kernel.extend.assert_called_once()
        triton_extend.assert_not_called()


class TestFlashQLAGDNKernel(CustomTestCase):
    def setUp(self):
        self.q = torch.zeros(1, 4, 4, 128, dtype=torch.bfloat16)
        self.k = torch.zeros(1, 4, 2, 128, dtype=torch.bfloat16)
        self.v = torch.zeros(1, 4, 4, 128, dtype=torch.bfloat16)
        self.g = torch.zeros(1, 4, 4, dtype=torch.float32)
        self.beta = torch.zeros(1, 4, 4, dtype=torch.float32)
        self.pool = torch.zeros(3, 4, 128, 128, dtype=torch.float32)

    def test_shape_gate_covers_dispatch_table(self):
        self.assertTrue(gdn_flashqla.flashqla_gdn_supports(self.q, self.k, self.v))
        bad_k = torch.zeros(1, 4, 1, 128, dtype=torch.bfloat16)
        self.assertFalse(gdn_flashqla.flashqla_gdn_supports(self.q, bad_k, self.v))
        bad_dim = torch.zeros(1, 4, 4, 64, dtype=torch.bfloat16)
        self.assertFalse(gdn_flashqla.flashqla_gdn_supports(self.q, self.k, bad_dim))

    def test_marshals_indices_and_returns_contract(self):
        record = {}
        cache_indices = torch.tensor([0, -1, 2], dtype=torch.int64)
        query_start_loc = torch.tensor([0, 2, 4], dtype=torch.int64)
        with _fake_pla(record):
            kernel = gdn_flashqla.FlashQLAGDNKernel()
            out, last_state, h = kernel.extend(
                self.q,
                self.k,
                self.v,
                self.g,
                self.beta,
                ssm_states=self.pool,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
            )

        # -1 padding markers are routed to the reserved slot 0, without
        # mutating the caller's tensor.
        self.assertEqual(record["initial_state_indices"].tolist(), [0, 0, 2])
        self.assertEqual(record["initial_state_indices"].dtype, torch.int32)
        self.assertEqual(cache_indices.tolist(), [0, -1, 2])
        self.assertEqual(record["cu_seqlens"].dtype, torch.int32)
        self.assertIs(record["initial_state"], self.pool)
        self.assertTrue(record["normalize_qk"])
        self.assertTrue(record["output_final_state"])
        torch.testing.assert_close(out, self.v)
        self.assertIsNone(h)

    def test_non_contiguous_inputs_are_made_contiguous(self):
        # torch.split-style q/k/v views are not contiguous; PLA rejects them.
        packed = torch.zeros(1, 4, 8, 128, dtype=torch.bfloat16)
        q = packed[:, :, :4]
        self.assertFalse(q.is_contiguous())
        record = {}
        with _fake_pla(record):
            gdn_flashqla.FlashQLAGDNKernel().extend(
                q,
                self.k,
                self.v,
                self.g,
                self.beta,
                ssm_states=self.pool,
                cache_indices=torch.tensor([0], dtype=torch.int32),
                query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
            )
        self.assertTrue(record["q"].is_contiguous())

    def test_decode_is_prefill_only(self):
        with _fake_pla({}):
            kernel = gdn_flashqla.FlashQLAGDNKernel()
        with self.assertRaisesRegex(NotImplementedError, "only supports prefill"):
            kernel.decode(
                self.q,
                self.k,
                self.v,
                self.g,
                self.beta,
                A_log=self.g,
                dt_bias=self.g,
                ssm_states=self.pool,
                cache_indices=torch.tensor([0], dtype=torch.int32),
                query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
            )

    def test_unsupported_shape_fails_loudly(self):
        record = {}
        with _fake_pla(record):
            kernel = gdn_flashqla.FlashQLAGDNKernel()
            bad_k = torch.zeros(1, 4, 1, 128, dtype=torch.bfloat16)
            with self.assertRaisesRegex(NotImplementedError, "does not cover"):
                kernel.extend(
                    self.q,
                    bad_k,
                    self.v,
                    self.g,
                    self.beta,
                    ssm_states=self.pool,
                    cache_indices=torch.tensor([0], dtype=torch.int32),
                    query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
                )


if __name__ == "__main__":
    unittest.main()
