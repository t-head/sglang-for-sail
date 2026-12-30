"""Unit tests for the env-gated PPU DeepGEMM route of unquantized BF16 dense GEMM.

The routing itself is pure Python (dtype/shape/bias gate, switch check, warmup
skip condition), so it is covered here without a PPU device. The numerical
equivalence check against the acblas path needs the real kernel and lives in
test/registered/kernels/ops/gemm/test_ppu_bf16_dense_gemm.py, which is
registered for the PPU suite instead.
"""

import traceback
import weakref
from contextlib import ExitStack, contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, patch

import torch
import torch.nn.functional as F

import sglang.srt.layers.deep_gemm_wrapper.compile_utils as compile_utils
import sglang.srt.layers.deep_gemm_wrapper.entrypoint as dg_entrypoint
import sglang.srt.layers.quantization.unquant as unquant
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class TestRouterCompileBoundaries(CustomTestCase):
    def test_bounded_warmup_does_not_complete_generic_dense_warmup(self):
        """Router startup must not precompile unrelated rows or suppress them later."""
        compiled = []

        def compile_shapes(**kwargs):
            compiled.append(kwargs["m_list"])

        kind = compile_utils.DeepGemmKernelType.GEMM_NT_BF16BF16BF16
        with (
            patch.object(compile_utils, "_INITIALIZATION_DICT", {}),
            patch.object(compile_utils, "_BUILTIN_M_LIST", [1, 64]),
            patch.object(compile_utils, "_ENABLE_JIT_DEEPGEMM_PRECOMPILE", True),
            patch.object(compile_utils, "_DO_COMPILE_ALL", True),
            patch.object(compile_utils, "_IS_FIRST_RANK_ON_NODE", False),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            patch.object(
                compile_utils,
                "_local_rank_compile_lock",
                side_effect=lambda *args: nullcontext(),
            ),
            patch.object(
                compile_utils,
                "_compile_deep_gemm_one_type_all",
                side_effect=compile_shapes,
            ),
        ):
            for _ in range(2):
                compile_utils._maybe_compile_deep_gemm_one_type_all(
                    kind, 512, 2560, 1, m_list=tuple(range(2, 33))
                )
            for _ in range(2):
                compile_utils._maybe_compile_deep_gemm_one_type_all(kind, 512, 2560, 1)
        self.assertEqual(compiled, [list(range(2, 33)), [1, 64]])

    def test_export_accepts_rows_on_both_sides_of_router_boundary(self):
        """Compiled fallback must not inherit the eager router's row-count guards."""

        class Router(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(
                    torch.randn(512, 2560, dtype=torch.bfloat16), requires_grad=False
                )
                self._ppu_decode_small_bf16 = True
                self.method = unquant.UnquantizedLinearMethod()

            def forward(self, x):
                return self.method.apply(self, x)

        module = Router()
        example = torch.randn(3, 2560, dtype=torch.bfloat16)
        with (
            patch.object(unquant, "_is_ppu", False),
            patch.object(unquant, "_PPU_BF16_DENSE_DEVICE_SM", 89),
            patch.object(unquant, "_BF16_GEMM_BACKEND", unquant.Bf16GemmBackend.AUTO),
            patch.object(unquant.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True),
        ):
            exported = torch.export.export(
                module,
                (example,),
                dynamic_shapes={"x": {0: torch.export.Dim("rows", min=2, max=64)}},
            ).module()
        for rows in [2, 33, 64]:
            x = torch.randn(rows, 2560, dtype=torch.bfloat16)
            torch.testing.assert_close(
                exported(x), F.linear(x, module.weight), rtol=0, atol=0
            )


def _bf16(*shape):
    return torch.empty(shape, dtype=torch.bfloat16)


class TestPpuBf16DenseGate(CustomTestCase):
    """Only bias-free, K-major, aligned BF16 layers may take the DeepGEMM path."""

    def test_accepts_contiguous_k_major_without_bias(self):
        self.assertTrue(
            unquant._is_k_major_bf16_dense(_bf16(8, 64), _bf16(32, 64), None)
        )

    def test_accepts_1d_activation(self):
        self.assertTrue(unquant._is_k_major_bf16_dense(_bf16(64), _bf16(32, 64), None))

    def test_rejects_any_bias(self):
        # `out + bias` rounds twice (bf16 GEMM result, then bf16 add) where
        # F.linear adds the bias in the fp32 accumulator, so bias-carrying
        # layers must keep falling back.
        for bias in (_bf16(32), torch.empty(32, dtype=torch.float32)):
            with self.subTest(bias_dtype=bias.dtype):
                self.assertFalse(
                    unquant._is_k_major_bf16_dense(_bf16(8, 64), _bf16(32, 64), bias)
                )

    def test_rejects_zero_sized_feature_dim(self):
        # Guards the `x.numel() // x.shape[-1]` in _ppu_bf16_dense_linear.
        self.assertFalse(
            unquant._is_k_major_bf16_dense(_bf16(8, 0), _bf16(32, 0), None)
        )

    def test_rejects_unaligned_shapes(self):
        self.assertFalse(
            unquant._is_k_major_bf16_dense(_bf16(8, 60), _bf16(32, 60), None)
        )
        self.assertFalse(
            unquant._is_k_major_bf16_dense(_bf16(8, 64), _bf16(33, 64), None)
        )

    def test_rejects_non_k_major_and_foreign_dtypes(self):
        self.assertFalse(
            unquant._is_k_major_bf16_dense(_bf16(64, 8).t(), _bf16(32, 64), None)
        )
        self.assertFalse(
            unquant._is_k_major_bf16_dense(_bf16(8, 64), _bf16(64, 32).t(), None)
        )
        self.assertFalse(
            unquant._is_k_major_bf16_dense(
                torch.empty((8, 64), dtype=torch.float16), _bf16(32, 64), None
            )
        )
        self.assertFalse(
            unquant._is_k_major_bf16_dense(
                _bf16(8, 64), torch.empty((32, 64), dtype=torch.float32), None
            )
        )


class TestPpuBf16DenseSwitch(CustomTestCase):
    def test_switch_declares_default_off(self):
        # Assert the declared default rather than the resolved value: this file
        # must stay valid when the suite runs with the switch exported as 1.
        self.assertIs(
            unquant.envs.SGLANG_SAIL_DEEPGEMM_DENSE_BF16.default,
            False,
        )

    @staticmethod
    def _enabled(*, ppu, env_on, jit, sm, compiling, batch_invariant=False):
        with (
            patch.object(unquant, "_is_ppu", ppu),
            patch.object(unquant, "_PPU_BF16_DENSE_DEVICE_SM", sm),
            patch.object(
                unquant.envs.SGLANG_SAIL_DEEPGEMM_DENSE_BF16,
                "get",
                return_value=env_on,
            ),
            patch.object(unquant.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", jit),
            patch.object(
                unquant,
                "is_batch_invariant_mode_enabled",
                return_value=batch_invariant,
            ),
            patch.object(torch.compiler, "is_compiling", return_value=compiling),
        ):
            return unquant._ppu_bf16_dense_enabled()

    def test_enabled_when_every_condition_holds(self):
        self.assertTrue(
            self._enabled(ppu=True, env_on=True, jit=True, sm=80, compiling=False)
        )

    def test_disabled_when_any_condition_fails(self):
        for case in (
            dict(ppu=False, env_on=True, jit=True, sm=80, compiling=False),
            dict(ppu=True, env_on=False, jit=True, sm=80, compiling=False),
            dict(ppu=True, env_on=True, jit=False, sm=80, compiling=False),
            dict(ppu=True, env_on=True, jit=True, sm=70, compiling=False),
            dict(ppu=True, env_on=True, jit=True, sm=80, compiling=True),
            # --enable-deterministic-inference must keep winning over this
            # opt-in: its aten::mm/addmm overrides cannot see this kernel.
            dict(
                ppu=True,
                env_on=True,
                jit=True,
                sm=80,
                compiling=False,
                batch_invariant=True,
            ),
        ):
            with self.subTest(**case):
                self.assertFalse(self._enabled(**case))


class TestPpuBf16DenseLinear(CustomTestCase):
    def setUp(self):
        self._saved_stats = dict(unquant._ppu_bf16_dense_stats())
        unquant._ppu_bf16_dense_stats().update(hit=0, logged_hit=0, fallback=0, error=0)

    def tearDown(self):
        unquant._ppu_bf16_dense_stats().update(self._saved_stats)

    def test_empty_batch_returns_empty_output_without_the_kernel(self):
        kernel = Mock()
        with patch.object(unquant, "_ppu_gemm_nt_bf16", kernel):
            out = unquant._ppu_bf16_dense_linear(_bf16(0, 64), _bf16(32, 64))

        kernel.assert_not_called()
        self.assertEqual(out.shape, (0, 32))
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertEqual(unquant._ppu_bf16_dense_stats()["hit"], 0)
        self.assertEqual(unquant._ppu_bf16_dense_stats()["error"], 0)

    def test_flattens_leading_dims_and_counts_a_hit(self):
        kernel = Mock()

        def _fake_kernel(lhs, rhs, out):
            self.assertEqual(lhs.shape, (6, 64))
            self.assertEqual(rhs.shape, (32, 64))
            out.fill_(1.0)

        kernel.side_effect = _fake_kernel
        with patch.object(unquant, "_ppu_gemm_nt_bf16", kernel):
            out = unquant._ppu_bf16_dense_linear(_bf16(2, 3, 64), _bf16(32, 64))

        kernel.assert_called_once()
        self.assertEqual(out.shape, (2, 3, 32))
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertTrue(torch.all(out == 1.0))
        self.assertEqual(unquant._ppu_bf16_dense_stats()["hit"], 1)

    def test_kernel_error_falls_back_to_acblas(self):
        x = torch.randn(4, 64, dtype=torch.bfloat16)
        weight = torch.randn(32, 64, dtype=torch.bfloat16)

        with patch.object(
            unquant, "_ppu_gemm_nt_bf16", side_effect=RuntimeError("boom")
        ):
            with self.assertLogs(unquant.logger, level="WARNING"):
                out = unquant._ppu_bf16_dense_linear(x, weight)

        self.assertTrue(torch.equal(out, F.linear(x, weight)))
        self.assertEqual(unquant._ppu_bf16_dense_stats()["error"], 1)
        self.assertEqual(unquant._ppu_bf16_dense_stats()["hit"], 0)

    def test_output_buffer_dies_before_the_fallback_allocates(self):
        # Recovery must not hold the routed (M, N) buffer while F.linear
        # allocates its own, or a large prefill needs two output buffers. Only a
        # lifetime check can see this: the buffer survives `del out` through the
        # exception traceback's callee frame.
        x = torch.randn(4, 64, dtype=torch.bfloat16)
        weight = torch.randn(32, 64, dtype=torch.bfloat16)
        probe = {}

        def _raising_kernel(lhs, rhs, out):
            probe["buffer"] = weakref.ref(out)
            raise RuntimeError("boom")

        def _fallback_probe(x, weight):
            probe["alive_at_fallback"] = probe["buffer"]() is not None
            return F.linear(x, weight)

        with (
            patch.object(unquant, "_ppu_gemm_nt_bf16", _raising_kernel),
            patch.object(unquant, "F", SimpleNamespace(linear=_fallback_probe)),
            self.assertLogs(unquant.logger, level="WARNING"),
        ):
            out = unquant._ppu_bf16_dense_linear(x, weight)

        self.assertFalse(probe["alive_at_fallback"])
        self.assertEqual(out.shape, (4, 32))
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(out, F.linear(x, weight)))
        self.assertEqual(unquant._ppu_bf16_dense_stats()["error"], 1)

    def test_log_hits_false_silences_success_marker_only(self):
        x = torch.randn(4, 64, dtype=torch.bfloat16)
        weight = torch.randn(32, 64, dtype=torch.bfloat16)
        kernel = Mock(side_effect=lambda lhs, rhs, out: out.fill_(1.0))

        # 25 successes cross the first-20 marker window without a single log.
        with (
            patch.object(unquant, "_ppu_gemm_nt_bf16", kernel),
            self.assertNoLogs(unquant.logger, level="WARNING"),
        ):
            for _ in range(25):
                unquant._ppu_bf16_dense_linear(x, weight, log_hits=False)
        self.assertEqual(unquant._ppu_bf16_dense_stats()["hit"], 25)

        # The default keeps the validation marker even after quiet hits.
        with (
            patch.object(unquant, "_ppu_gemm_nt_bf16", kernel),
            self.assertLogs(unquant.logger, level="WARNING") as logs,
        ):
            unquant._ppu_bf16_dense_linear(x, weight)
        self.assertTrue(any("SAIL-DG-BF16-HIT" in m for m in logs.output))
        self.assertEqual(unquant._ppu_bf16_dense_stats()["hit"], 26)

        # Error/fallback diagnostics survive log_hits=False.
        with (
            patch.object(
                unquant, "_ppu_gemm_nt_bf16", side_effect=RuntimeError("boom")
            ),
            self.assertLogs(unquant.logger, level="WARNING") as logs,
        ):
            out = unquant._ppu_bf16_dense_linear(x, weight, log_hits=False)
        self.assertTrue(any("fallback" in m for m in logs.output))
        self.assertTrue(torch.equal(out, F.linear(x, weight)))
        self.assertEqual(unquant._ppu_bf16_dense_stats()["error"], 1)

    def test_quiet_hits_do_not_consume_the_logged_marker_cadence(self):
        x = torch.randn(4, 64, dtype=torch.bfloat16)
        weight = torch.randn(32, 64, dtype=torch.bfloat16)
        kernel = Mock(side_effect=lambda lhs, rhs, out: out.fill_(1.0))
        with patch.object(unquant, "_ppu_gemm_nt_bf16", kernel):
            for _ in range(30):
                unquant._ppu_bf16_dense_linear(x, weight, log_hits=False)
            with self.assertLogs(unquant.logger, level="WARNING") as logs:
                for _ in range(500):
                    unquant._ppu_bf16_dense_linear(x, weight)
        markers = [m for m in logs.output if "SAIL-DG-BF16-HIT" in m]
        # First 20 logged hits plus the 500th, despite 30 quiet hits before them.
        self.assertEqual(len(markers), 21)
        stats = unquant._ppu_bf16_dense_stats()
        self.assertEqual(stats["hit"], 530)
        self.assertEqual(stats["logged_hit"], 500)


class TestDsv41IndexerWeightsProjRoute(CustomTestCase):
    @staticmethod
    def _route(
        *,
        ppu=True,
        flag=True,
        jit=True,
        backend="auto",
        batch_invariant=False,
        compiling=False,
        dtype=torch.bfloat16,
    ):
        import sglang.srt.layers.attention.dsv4.dsv41_sparse as dsv41_sparse

        class _FakeTensor:
            is_cuda = True
            device = "cuda"

            def __init__(self, shape):
                self.shape = shape
                self.dtype = dtype

            def dim(self):
                return len(self.shape)

            def is_contiguous(self):
                return True

            def data_ptr(self):
                return 0

        x = _FakeTensor((8, 64))
        w = _FakeTensor((32, 64))
        sentinel = object()
        with (
            patch.object(dsv41_sparse, "is_sail", return_value=ppu),
            dsv41_sparse.envs.SGLANG_SAIL_OPT_DSV41_INDEXER_WEIGHTS_DEEPGEMM.override(
                flag
            ),
            patch.object(
                dsv41_sparse, "get_platform", return_value=SimpleNamespace(device_sm=89)
            ),
            patch.object(dsv41_sparse.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", jit),
            patch.object(
                dsv41_sparse,
                "get_bf16_gemm_backend",
                return_value=unquant.Bf16GemmBackend(backend),
            ),
            patch.object(
                dsv41_sparse,
                "is_batch_invariant_mode_enabled",
                return_value=batch_invariant,
            ),
            patch.object(torch.compiler, "is_compiling", return_value=compiling),
            patch.object(
                dsv41_sparse,
                "_ppu_bf16_dense_linear",
                return_value=sentinel,
            ) as shared,
        ):
            got = dsv41_sparse._sail_deepgemm_bf16_linear(x, w)
        return got, shared

    def test_routes_eligible_inputs_through_shared_helper(self):
        got, shared = self._route()
        self.assertIs(got, shared.return_value)
        shared.assert_called_once()
        # The default-on indexer route bounds cold-cache warmup and must not
        # spam SAIL-DG-BF16-HIT markers.
        self.assertEqual(
            shared.call_args.kwargs, {"indexer_weights": True, "log_hits": False}
        )

    def test_flag_defaults_to_sail(self):
        from sglang.srt.environ import _default_sail

        self.assertIs(
            unquant.envs.SGLANG_SAIL_OPT_DSV41_INDEXER_WEIGHTS_DEEPGEMM.default,
            _default_sail,
        )

    def test_rejects_explicit_opt_outs_and_guards(self):
        for kwargs in (
            dict(ppu=False),
            dict(flag=False),
            dict(jit=False),
            dict(backend="torch"),
            dict(batch_invariant=True),
            dict(compiling=True),
            dict(dtype=torch.float16),
        ):
            with self.subTest(**kwargs):
                got, shared = self._route(**kwargs)
                self.assertIsNone(got)
                shared.assert_not_called()

    def test_indexer_opt_out_holds_under_generic_dense_switch(self):
        # SGLANG_SAIL_DEEPGEMM_DENSE_BF16=1 must not re-route the indexer
        # weights_proj when its dedicated flag is 0: the rollback promise is
        # projection-only, and other dense layers keep the DeepGEMM route.
        x = torch.zeros(8, 64, dtype=torch.bfloat16)
        weight = torch.zeros(32, 64, dtype=torch.bfloat16)
        proj = SimpleNamespace(weight=weight, _dsv41_indexer_weights_proj=True)
        other = SimpleNamespace(weight=weight)
        method = unquant.UnquantizedLinearMethod()
        sentinel = object()
        fallback_before = unquant._ppu_bf16_dense_stats()["fallback"]
        with (
            unquant.envs.SGLANG_SAIL_DEEPGEMM_DENSE_BF16.override(True),
            unquant.envs.SGLANG_SAIL_OPT_DSV41_INDEXER_WEIGHTS_DEEPGEMM.override(False),
            patch.object(unquant, "_is_ppu", True),
            patch.object(unquant, "_PPU_BF16_DENSE_DEVICE_SM", 89),
            patch.object(unquant.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True),
            patch.object(
                unquant, "_ppu_bf16_dense_linear", return_value=sentinel
            ) as dense,
        ):
            got_proj = method.apply(proj, x)
            got_other = method.apply(other, x)
        self.assertIs(got_other, sentinel)
        dense.assert_called_once()
        torch.testing.assert_close(got_proj, F.linear(x, weight))
        # A deliberate opt-out is not a kernel fallback.
        self.assertEqual(unquant._ppu_bf16_dense_stats()["fallback"], fallback_before)

    def test_head_weights_raw_keeps_lora_wrapper_forward(self):
        import sglang.srt.layers.attention.dsv4.dsv41_sparse as dsv41_sparse
        from sglang.srt.layers.linear import ReplicatedLinear

        fast_out, wrapped_out = object(), object()

        class _LoraWrapped(ReplicatedLinear):
            def forward(self, x):
                return wrapped_out, None

        x = SimpleNamespace(shape=(8, 64))
        for proj, expected in (
            (ReplicatedLinear(64, 32, bias=False), fast_out),
            (_LoraWrapped(64, 32, bias=False), wrapped_out),
        ):
            indexer = SimpleNamespace(weights_proj=proj, weights_proj_small_max_m=0)
            with (
                patch.object(dsv41_sparse, "is_sail", return_value=True),
                dsv41_sparse.envs.SGLANG_SAIL_OPT_DSV41_INDEXER_WEIGHTS_DEEPGEMM.override(
                    True
                ),
                patch.object(
                    dsv41_sparse,
                    "get_platform",
                    return_value=SimpleNamespace(device_sm=89),
                ),
                patch.object(
                    dsv41_sparse, "_sail_deepgemm_bf16_linear", return_value=fast_out
                ) as fast,
            ):
                got = dsv41_sparse.DeepseekV41Indexer.head_weights_raw(indexer, x)
            self.assertIs(got, expected)
            if expected is fast_out:
                fast.assert_called_once_with(x, proj.weight)
            else:
                fast.assert_not_called()

    def test_head_weights_raw_observation_guard(self):
        from torch.nn.modules import module as torch_module

        import sglang.srt.layers.attention.dsv4.dsv41_sparse as dsv41_sparse
        from sglang.srt.layers import linear as linear_layers
        from sglang.srt.layers.linear import ReplicatedLinear

        x = torch.zeros(8, 64)
        # An exact ReplicatedLinear instance with a mocked forward: a subclass
        # would fail the type check before the guard, making every case vacuous.
        proj = ReplicatedLinear(64, 32, bias=False)
        indexer = SimpleNamespace(weights_proj=proj, weights_proj_small_max_m=0)
        fast_out = object()
        base = torch.ones(8, 32)

        def _call():
            with (
                patch.object(dsv41_sparse, "is_sail", return_value=True),
                dsv41_sparse.envs.SGLANG_SAIL_OPT_DSV41_INDEXER_WEIGHTS_DEEPGEMM.override(
                    True
                ),
                patch.object(
                    dsv41_sparse,
                    "get_platform",
                    return_value=SimpleNamespace(device_sm=89),
                ),
                patch.object(
                    dsv41_sparse, "_sail_deepgemm_bf16_linear", return_value=fast_out
                ) as fast,
            ):
                got = dsv41_sparse.DeepseekV41Indexer.head_weights_raw(indexer, x)
            return got, fast

        # Unobserved: the raw-weight fast path runs and forward is never called.
        with patch.object(
            proj, "forward", side_effect=AssertionError("unexpected module call")
        ) as fwd:
            got, fast = _call()
        self.assertIs(got, fast_out)
        fast.assert_called_once_with(x, proj.weight)
        fwd.assert_not_called()

        @contextmanager
        def _registered(register, hook):
            handle = register(hook)
            try:
                yield
            finally:
                handle.remove()

        def _assert_module_call(ctx, expect):
            with ctx, patch.object(proj, "forward", return_value=(base, None)) as fwd:
                got, fast = _call()
            fast.assert_not_called()
            fwd.assert_called_once()
            self.assertTrue(torch.all(got == expect))

        # Per-module hooks run and their output edits survive.
        _assert_module_call(
            _registered(
                proj.register_forward_hook,
                lambda m, args, out: (out[0] + 1.0, out[1]),
            ),
            2.0,
        )
        _assert_module_call(
            _registered(proj.register_forward_pre_hook, lambda m, args: None), 1.0
        )
        # Global hook registries observe every module call too.
        _assert_module_call(
            _registered(
                torch_module.register_module_forward_hook,
                lambda m, args, out: (out[0] + 1.0, out[1]),
            ),
            2.0,
        )
        _assert_module_call(
            _registered(
                torch_module.register_module_forward_pre_hook, lambda m, args: None
            ),
            1.0,
        )
        _assert_module_call(
            _registered(
                lambda h: torch_module.register_module_forward_hook(
                    h, with_kwargs=True
                ),
                lambda m, args, kwargs, out: (out[0] + 1.0, out[1]),
            ),
            2.0,
        )
        _assert_module_call(
            _registered(
                lambda h: torch_module.register_module_forward_hook(
                    h, always_call=True
                ),
                lambda m, args, out: (out[0] + 1.0, out[1]),
            ),
            2.0,
        )
        # Profiler and NVTX instrumentation also require the module call.
        _assert_module_call(
            patch.object(torch.autograd, "_profiler_enabled", return_value=True), 1.0
        )
        _assert_module_call(
            patch.object(
                dsv41_sparse.envs.SGLANG_PROFILE_NVTX, "get", return_value=True
            ),
            1.0,
        )
        _assert_module_call(
            patch.object(linear_layers, "SGLANG_PROFILE_NVTX", True), 1.0
        )

    def test_head_weights_raw_compiling_skips_observation_guard(self):
        import sglang.srt.layers.attention.dsv4.dsv41_sparse as dsv41_sparse
        from sglang.srt.layers.linear import ReplicatedLinear

        proj = ReplicatedLinear(64, 32, bias=False)
        indexer = SimpleNamespace(weights_proj=proj, weights_proj_small_max_m=0)
        x = torch.zeros(8, 64)
        module_out = (torch.ones(8, 32), None)
        # Under compilation the guard itself must not run: _profiler_enabled()
        # graph-breaks under Dynamo (and fails fullgraph=True), so compiling
        # forwards must take the plain module call without touching either.
        with (
            patch.object(torch.compiler, "is_compiling", return_value=True),
            patch.object(
                dsv41_sparse,
                "_indexer_weights_deepgemm_eligible",
                side_effect=AssertionError("eligibility check ran while compiling"),
            ) as eligible,
            patch.object(
                dsv41_sparse,
                "_weights_proj_observed",
                side_effect=AssertionError("observation guard ran while compiling"),
            ) as observed,
            patch.object(
                torch.autograd,
                "_profiler_enabled",
                side_effect=AssertionError("_profiler_enabled ran while compiling"),
            ) as profiler,
            patch.object(
                dsv41_sparse, "_sail_deepgemm_bf16_linear", return_value=object()
            ) as fast,
            patch.object(proj, "forward", return_value=module_out) as fwd,
        ):
            got = dsv41_sparse.DeepseekV41Indexer.head_weights_raw(indexer, x)
        self.assertIs(got, module_out[0])
        eligible.assert_not_called()
        observed.assert_not_called()
        profiler.assert_not_called()
        fast.assert_not_called()
        fwd.assert_called_once_with(x)

    def test_head_weights_raw_ineligible_skips_observation_guard(self):
        import sglang.srt.layers.attention.dsv4.dsv41_sparse as dsv41_sparse
        from sglang.srt.layers.linear import ReplicatedLinear

        proj = ReplicatedLinear(64, 32, bias=False)
        indexer = SimpleNamespace(weights_proj=proj, weights_proj_small_max_m=0)
        x = torch.zeros(8, 64)
        module_out = (torch.ones(8, 32), None)
        # Non-SAIL devices, explicit opt-outs, and pre-SM89 SAIL parts must
        # reach the module call without inspecting hook registries, profiler
        # state, or the raw-weight fast path; a non-SAIL device must not even
        # read the dedicated flag.
        for sail, flag, sm in ((False, True, 89), (True, False, 89), (True, True, 80)):
            with self.subTest(sail=sail, flag=flag, sm=sm):
                flag_ctx = (
                    dsv41_sparse.envs.SGLANG_SAIL_OPT_DSV41_INDEXER_WEIGHTS_DEEPGEMM.override(
                        flag
                    )
                    if sail
                    else patch.object(
                        dsv41_sparse.envs.SGLANG_SAIL_OPT_DSV41_INDEXER_WEIGHTS_DEEPGEMM,
                        "get",
                        side_effect=AssertionError("flag read on non-SAIL"),
                    )
                )
                with (
                    patch.object(dsv41_sparse, "is_sail", return_value=sail),
                    flag_ctx,
                    patch.object(
                        dsv41_sparse,
                        "get_platform",
                        return_value=SimpleNamespace(device_sm=sm),
                    ),
                    patch.object(
                        dsv41_sparse,
                        "_weights_proj_observed",
                        side_effect=AssertionError(
                            "observation guard ran while ineligible"
                        ),
                    ) as observed,
                    patch.object(
                        dsv41_sparse,
                        "_sail_deepgemm_bf16_linear",
                        side_effect=AssertionError("fast path ran while ineligible"),
                    ) as fast,
                    patch.object(proj, "forward", return_value=module_out) as fwd,
                ):
                    got = dsv41_sparse.DeepseekV41Indexer.head_weights_raw(indexer, x)
                self.assertIs(got, module_out[0])
                observed.assert_not_called()
                fast.assert_not_called()
                fwd.assert_called_once_with(x)

    def test_observed_module_call_keeps_indexer_deepgemm_under_profiler(self):
        # An active profiler forces head_weights_raw through the module call;
        # with the flag on, UnquantizedLinearMethod.apply must keep the same
        # bounded-warmup indexer DeepGEMM (generic dense switch off), so
        # profiling measures the same projection. Flag off keeps F.linear.
        import sglang.srt.layers.attention.dsv4.dsv41_sparse as dsv41_sparse
        from sglang.srt.layers.linear import ReplicatedLinear

        proj = ReplicatedLinear(64, 32, bias=False, params_dtype=torch.bfloat16)
        # DeepseekV41Indexer.__init__ marks its projection; this test builds
        # the indexer namespace by hand, so set the marker explicitly.
        proj._dsv41_indexer_weights_proj = True
        proj.weight.data.normal_()
        indexer = SimpleNamespace(weights_proj=proj, weights_proj_small_max_m=0)
        x = torch.randn(8, 64, dtype=torch.bfloat16)
        deepgemm_out = torch.ones(8, 32, dtype=torch.bfloat16)

        def _call(flag):
            with (
                patch.object(dsv41_sparse, "is_sail", return_value=True),
                dsv41_sparse.envs.SGLANG_SAIL_OPT_DSV41_INDEXER_WEIGHTS_DEEPGEMM.override(
                    flag
                ),
                patch.object(
                    dsv41_sparse,
                    "get_platform",
                    return_value=SimpleNamespace(device_sm=89),
                ),
                unquant.envs.SGLANG_SAIL_DEEPGEMM_DENSE_BF16.override(False),
                patch.object(torch.autograd, "_profiler_enabled", return_value=True),
                patch.object(unquant, "_is_ppu", True),
                patch.object(unquant, "_PPU_BF16_DENSE_DEVICE_SM", 89),
                patch.object(unquant.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True),
                patch.object(
                    unquant,
                    "get_bf16_gemm_backend",
                    return_value=unquant.Bf16GemmBackend.AUTO,
                ),
                patch.object(
                    unquant, "is_batch_invariant_mode_enabled", return_value=False
                ),
                patch.object(torch.Tensor, "is_cuda", True),
                patch.object(
                    unquant, "_ppu_bf16_dense_linear", return_value=deepgemm_out
                ) as dense,
                patch.object(dsv41_sparse, "_sail_deepgemm_bf16_linear") as fast,
            ):
                got = dsv41_sparse.DeepseekV41Indexer.head_weights_raw(indexer, x)
            return got, dense, fast

        got, dense, fast = _call(True)
        self.assertIs(got, deepgemm_out)
        fast.assert_not_called()
        dense.assert_called_once()
        self.assertIs(dense.call_args.args[0], x)
        self.assertIs(dense.call_args.args[1], proj.weight)
        self.assertEqual(
            dense.call_args.kwargs,
            {"decode_only": False, "indexer_weights": True, "log_hits": False},
        )

        got, dense, fast = _call(False)
        fast.assert_not_called()
        dense.assert_not_called()
        torch.testing.assert_close(got, F.linear(x, proj.weight), rtol=0, atol=0)

    def test_indexer_opt_in_respects_platform_and_mode_guards(self):
        x = torch.zeros(8, 64, dtype=torch.bfloat16)
        weight = torch.zeros(32, 64, dtype=torch.bfloat16)
        proj = SimpleNamespace(weight=weight, _dsv41_indexer_weights_proj=True)
        method = unquant.UnquantizedLinearMethod()
        for kwargs in (
            dict(ppu=False),
            dict(sm=80),
            dict(flag=False),
            dict(jit=False),
            dict(backend="torch"),
            dict(batch_invariant=True),
            dict(compiling=True),
        ):
            with self.subTest(**kwargs):
                with (
                    unquant.envs.SGLANG_SAIL_OPT_DSV41_INDEXER_WEIGHTS_DEEPGEMM.override(
                        kwargs.get("flag", True)
                    ),
                    unquant.envs.SGLANG_SAIL_DEEPGEMM_DENSE_BF16.override(False),
                    patch.object(unquant, "_is_ppu", kwargs.get("ppu", True)),
                    patch.object(
                        unquant, "_PPU_BF16_DENSE_DEVICE_SM", kwargs.get("sm", 89)
                    ),
                    patch.object(
                        unquant.deep_gemm_wrapper,
                        "ENABLE_JIT_DEEPGEMM",
                        kwargs.get("jit", True),
                    ),
                    patch.object(
                        unquant,
                        "get_bf16_gemm_backend",
                        return_value=unquant.Bf16GemmBackend(
                            kwargs.get("backend", "auto")
                        ),
                    ),
                    patch.object(
                        unquant,
                        "is_batch_invariant_mode_enabled",
                        return_value=kwargs.get("batch_invariant", False),
                    ),
                    patch.object(
                        torch.compiler,
                        "is_compiling",
                        return_value=kwargs.get("compiling", False),
                    ),
                    patch.object(torch.Tensor, "is_cuda", True),
                    patch.object(unquant, "_ppu_bf16_dense_linear") as dense,
                ):
                    got = method.apply(proj, x)
                dense.assert_not_called()
                torch.testing.assert_close(got, F.linear(x, weight), rtol=0, atol=0)

    def test_indexer_flag_on_uses_bounded_warmup_under_generic_switch(self):
        # With both switches on, the marked projection keeps the same
        # bounded-warmup quiet kernel as its raw-weight fast path, while
        # unmarked dense layers keep the generic logged kernel.
        x = torch.zeros(8, 64, dtype=torch.bfloat16)
        weight = torch.zeros(32, 64, dtype=torch.bfloat16)
        proj = SimpleNamespace(weight=weight, _dsv41_indexer_weights_proj=True)
        other = SimpleNamespace(weight=weight)
        method = unquant.UnquantizedLinearMethod()
        sentinel = object()
        with (
            unquant.envs.SGLANG_SAIL_DEEPGEMM_DENSE_BF16.override(True),
            unquant.envs.SGLANG_SAIL_OPT_DSV41_INDEXER_WEIGHTS_DEEPGEMM.override(True),
            patch.object(unquant, "_is_ppu", True),
            patch.object(unquant, "_PPU_BF16_DENSE_DEVICE_SM", 89),
            patch.object(unquant.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True),
            patch.object(
                unquant,
                "get_bf16_gemm_backend",
                return_value=unquant.Bf16GemmBackend.AUTO,
            ),
            patch.object(
                unquant, "is_batch_invariant_mode_enabled", return_value=False
            ),
            patch.object(torch.Tensor, "is_cuda", True),
            patch.object(
                unquant, "_ppu_bf16_dense_linear", return_value=sentinel
            ) as dense,
        ):
            self.assertIs(method.apply(proj, x), sentinel)
            self.assertEqual(
                dense.call_args.kwargs,
                {"decode_only": False, "indexer_weights": True, "log_hits": False},
            )
            self.assertIs(method.apply(other, x), sentinel)
            self.assertEqual(
                dense.call_args.kwargs,
                {"decode_only": False, "indexer_weights": False, "log_hits": True},
            )
        self.assertEqual(dense.call_count, 2)

    def test_indexer_backend_opt_out_holds_under_generic_dense_switch(self):
        # --bf16-gemm-backend=torch disables the indexer's own DeepGEMM guard;
        # with both switches on, the generic dense arm must not re-route the
        # marked projection (its own guards are authoritative), while unmarked
        # dense layers keep the generic route.
        x = torch.zeros(8, 64, dtype=torch.bfloat16)
        weight = torch.zeros(32, 64, dtype=torch.bfloat16)
        proj = SimpleNamespace(weight=weight, _dsv41_indexer_weights_proj=True)
        other = SimpleNamespace(weight=weight)
        method = unquant.UnquantizedLinearMethod()
        sentinel = object()
        fallback_before = unquant._ppu_bf16_dense_stats()["fallback"]
        with (
            unquant.envs.SGLANG_SAIL_DEEPGEMM_DENSE_BF16.override(True),
            unquant.envs.SGLANG_SAIL_OPT_DSV41_INDEXER_WEIGHTS_DEEPGEMM.override(True),
            patch.object(unquant, "_is_ppu", True),
            patch.object(unquant, "_PPU_BF16_DENSE_DEVICE_SM", 89),
            patch.object(unquant.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True),
            patch.object(
                unquant,
                "get_bf16_gemm_backend",
                return_value=unquant.Bf16GemmBackend("torch"),
            ),
            patch.object(
                unquant, "is_batch_invariant_mode_enabled", return_value=False
            ),
            patch.object(torch.Tensor, "is_cuda", True),
            patch.object(
                unquant, "_ppu_bf16_dense_linear", return_value=sentinel
            ) as dense,
        ):
            got_proj = method.apply(proj, x)
            got_other = method.apply(other, x)
        torch.testing.assert_close(got_proj, F.linear(x, weight), rtol=0, atol=0)
        self.assertIs(got_other, sentinel)
        dense.assert_called_once()
        # A deliberate backend opt-out is not a kernel fallback.
        self.assertEqual(unquant._ppu_bf16_dense_stats()["fallback"], fallback_before)

    def test_head_weights_raw_keeps_debug_wrapped_quant_apply(self):
        # Kernel API logging wraps quant_method.apply on the instance; the
        # raw-weight fast path must keep the module call so the wrapper's logs
        # and crash dumps still see the projection, and the wrapped apply must
        # still select the same indexer DeepGEMM route.
        import sglang.srt.layers.attention.dsv4.dsv41_sparse as dsv41_sparse
        from sglang.kernels import kernel_api_logging
        from sglang.srt.layers.linear import ReplicatedLinear

        proj = ReplicatedLinear(64, 32, bias=False, params_dtype=torch.bfloat16)
        proj._dsv41_indexer_weights_proj = True
        proj.weight.data.normal_()
        indexer = SimpleNamespace(weights_proj=proj, weights_proj_small_max_m=0)
        x = torch.randn(8, 64, dtype=torch.bfloat16)
        deepgemm_out = torch.ones(8, 32, dtype=torch.bfloat16)

        with (
            patch.object(kernel_api_logging, "_KERNEL_API_LOG_LEVEL", 1),
            patch.object(dsv41_sparse, "is_sail", return_value=True),
            dsv41_sparse.envs.SGLANG_SAIL_OPT_DSV41_INDEXER_WEIGHTS_DEEPGEMM.override(
                True
            ),
            patch.object(
                dsv41_sparse,
                "get_platform",
                return_value=SimpleNamespace(device_sm=89),
            ),
            patch.object(dsv41_sparse, "_sail_deepgemm_bf16_linear") as fast,
        ):
            kernel_api_logging.wrap_method_with_debug_kernel_once(
                proj.quant_method,
                "apply",
                op_name="sglang.quant_method.UnquantizedLinearMethod.apply",
            )
            self.assertTrue(
                getattr(proj.quant_method.apply, "_debug_kernel_wrapped", False)
            )

            # Guard detection: the real wrapper logs the module-call apply on
            # CPU instead of the raw-weight fast path silently skipping it.
            with self.assertLogs(kernel_api_logging._logger, level="DEBUG") as logs:
                got = dsv41_sparse.DeepseekV41Indexer.head_weights_raw(indexer, x)
            fast.assert_not_called()
            self.assertTrue(
                any("UnquantizedLinearMethod.apply" in m for m in logs.output)
            )
            torch.testing.assert_close(got, F.linear(x, proj.weight), rtol=0, atol=0)

            # Same GEMM: on eligible SAIL the wrapped apply still hits the
            # bounded-warmup indexer DeepGEMM route.
            with (
                unquant.envs.SGLANG_SAIL_DEEPGEMM_DENSE_BF16.override(False),
                patch.object(unquant, "_is_ppu", True),
                patch.object(unquant, "_PPU_BF16_DENSE_DEVICE_SM", 89),
                patch.object(unquant.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True),
                patch.object(
                    unquant,
                    "get_bf16_gemm_backend",
                    return_value=unquant.Bf16GemmBackend.AUTO,
                ),
                patch.object(
                    unquant, "is_batch_invariant_mode_enabled", return_value=False
                ),
                patch.object(torch.Tensor, "is_cuda", True),
                patch.object(
                    unquant, "_ppu_bf16_dense_linear", return_value=deepgemm_out
                ) as dense,
            ):
                got = dsv41_sparse.DeepseekV41Indexer.head_weights_raw(indexer, x)
            self.assertIs(got, deepgemm_out)
            fast.assert_not_called()
            dense.assert_called_once()
            self.assertEqual(
                dense.call_args.kwargs,
                {"decode_only": False, "indexer_weights": True, "log_hits": False},
            )

    @staticmethod
    def _unaligned_bf16_view(rows, cols):
        # A contiguous BF16 view whose base pointer is not 16-byte aligned.
        base = torch.randn(rows * cols + 8, dtype=torch.bfloat16)
        for off in range(1, 9):
            view = base[off : off + rows * cols].view(rows, cols)
            if view.data_ptr() % 16 != 0:
                assert view.is_contiguous()
                return view
        raise AssertionError("could not build an unaligned contiguous view")

    def test_unaligned_view_declined_by_fast_path_falls_back_in_apply(self):
        # The raw-weight path declines a contiguous view with an unaligned
        # base pointer; the subsequent module call must fall back to F.linear
        # instead of routing the same input back into the DeepGEMM kernel.
        import sglang.srt.layers.attention.dsv4.dsv41_sparse as dsv41_sparse
        from sglang.srt.layers.linear import ReplicatedLinear

        proj = ReplicatedLinear(64, 32, bias=False, params_dtype=torch.bfloat16)
        proj._dsv41_indexer_weights_proj = True
        proj.weight.data.normal_()
        indexer = SimpleNamespace(weights_proj=proj, weights_proj_small_max_m=0)
        x = self._unaligned_bf16_view(8, 64)
        deepgemm_out = torch.ones(8, 32, dtype=torch.bfloat16)
        with (
            patch.object(dsv41_sparse, "is_sail", return_value=True),
            dsv41_sparse.envs.SGLANG_SAIL_OPT_DSV41_INDEXER_WEIGHTS_DEEPGEMM.override(
                True
            ),
            unquant.envs.SGLANG_SAIL_DEEPGEMM_DENSE_BF16.override(False),
            patch.object(
                dsv41_sparse,
                "get_platform",
                return_value=SimpleNamespace(device_sm=89),
            ),
            patch.object(dsv41_sparse.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True),
            patch.object(
                dsv41_sparse,
                "get_bf16_gemm_backend",
                return_value=unquant.Bf16GemmBackend.AUTO,
            ),
            patch.object(
                unquant,
                "get_bf16_gemm_backend",
                return_value=unquant.Bf16GemmBackend.AUTO,
            ),
            patch.object(
                dsv41_sparse, "is_batch_invariant_mode_enabled", return_value=False
            ),
            patch.object(
                unquant, "is_batch_invariant_mode_enabled", return_value=False
            ),
            patch.object(unquant, "_is_ppu", True),
            patch.object(unquant, "_PPU_BF16_DENSE_DEVICE_SM", 89),
            patch.object(torch.Tensor, "is_cuda", True),
            patch.object(
                unquant, "_ppu_bf16_dense_linear", return_value=deepgemm_out
            ) as dense_apply,
            patch.object(
                dsv41_sparse, "_ppu_bf16_dense_linear", return_value=deepgemm_out
            ) as dense_fast,
        ):
            got = dsv41_sparse.DeepseekV41Indexer.head_weights_raw(indexer, x)
        dense_fast.assert_not_called()
        dense_apply.assert_not_called()
        torch.testing.assert_close(got, F.linear(x, proj.weight), rtol=0, atol=0)

    def test_hook_forced_apply_respects_pointer_alignment(self):
        # A forward hook forces the module call; unaligned inputs must still
        # fall back to F.linear there, while aligned inputs hit DeepGEMM.
        import sglang.srt.layers.attention.dsv4.dsv41_sparse as dsv41_sparse
        from sglang.srt.layers.linear import ReplicatedLinear

        proj = ReplicatedLinear(64, 32, bias=False, params_dtype=torch.bfloat16)
        proj._dsv41_indexer_weights_proj = True
        proj.weight.data.normal_()
        indexer = SimpleNamespace(weights_proj=proj, weights_proj_small_max_m=0)
        x_bad = self._unaligned_bf16_view(8, 64)
        x_ok = torch.randn(8, 64, dtype=torch.bfloat16)
        self.assertEqual(x_ok.data_ptr() % 16, 0)
        deepgemm_out = torch.ones(8, 32, dtype=torch.bfloat16)
        hook_calls = []
        handle = proj.register_forward_hook(
            lambda m, args, out: hook_calls.append(None)
        )
        try:
            with (
                patch.object(dsv41_sparse, "is_sail", return_value=True),
                dsv41_sparse.envs.SGLANG_SAIL_OPT_DSV41_INDEXER_WEIGHTS_DEEPGEMM.override(
                    True
                ),
                unquant.envs.SGLANG_SAIL_DEEPGEMM_DENSE_BF16.override(False),
                patch.object(
                    dsv41_sparse,
                    "get_platform",
                    return_value=SimpleNamespace(device_sm=89),
                ),
                patch.object(unquant.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True),
                patch.object(
                    unquant,
                    "get_bf16_gemm_backend",
                    return_value=unquant.Bf16GemmBackend.AUTO,
                ),
                patch.object(
                    unquant, "is_batch_invariant_mode_enabled", return_value=False
                ),
                patch.object(unquant, "_is_ppu", True),
                patch.object(unquant, "_PPU_BF16_DENSE_DEVICE_SM", 89),
                patch.object(torch.Tensor, "is_cuda", True),
                patch.object(
                    unquant, "_ppu_bf16_dense_linear", return_value=deepgemm_out
                ) as dense,
            ):
                got_bad = dsv41_sparse.DeepseekV41Indexer.head_weights_raw(
                    indexer, x_bad
                )
                dense.assert_not_called()
                got_ok = dsv41_sparse.DeepseekV41Indexer.head_weights_raw(indexer, x_ok)
            torch.testing.assert_close(
                got_bad, F.linear(x_bad, proj.weight), rtol=0, atol=0
            )
            self.assertIs(got_ok, deepgemm_out)
            dense.assert_called_once()
            self.assertIs(dense.call_args.args[0], x_ok)
            self.assertEqual(
                dense.call_args.kwargs,
                {"decode_only": False, "indexer_weights": True, "log_hits": False},
            )
            self.assertEqual(len(hook_calls), 2)
        finally:
            handle.remove()

    def test_unaligned_weight_falls_back_in_apply(self):
        x = torch.randn(8, 64, dtype=torch.bfloat16)
        weight = self._unaligned_bf16_view(32, 64)
        proj = SimpleNamespace(weight=weight, _dsv41_indexer_weights_proj=True)
        method = unquant.UnquantizedLinearMethod()
        with (
            unquant.envs.SGLANG_SAIL_OPT_DSV41_INDEXER_WEIGHTS_DEEPGEMM.override(True),
            unquant.envs.SGLANG_SAIL_DEEPGEMM_DENSE_BF16.override(False),
            patch.object(unquant, "_is_ppu", True),
            patch.object(unquant, "_PPU_BF16_DENSE_DEVICE_SM", 89),
            patch.object(unquant.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True),
            patch.object(
                unquant,
                "get_bf16_gemm_backend",
                return_value=unquant.Bf16GemmBackend.AUTO,
            ),
            patch.object(
                unquant, "is_batch_invariant_mode_enabled", return_value=False
            ),
            patch.object(torch.Tensor, "is_cuda", True),
            patch.object(unquant, "_ppu_bf16_dense_linear") as dense,
        ):
            got = method.apply(proj, x)
        dense.assert_not_called()
        torch.testing.assert_close(got, F.linear(x, weight), rtol=0, atol=0)

    def test_indexer_route_uses_bounded_warmup_kernel(self):
        kernel = Mock(side_effect=lambda lhs, rhs, out: out.fill_(1.0))
        generic = Mock()
        x = torch.randn(4, 64, dtype=torch.bfloat16)
        weight = torch.randn(32, 64, dtype=torch.bfloat16)
        saved = dict(unquant._ppu_bf16_dense_stats())
        unquant._ppu_bf16_dense_stats().update(hit=0, logged_hit=0, fallback=0, error=0)
        try:
            with (
                patch.object(unquant, "_ppu_indexer_weights_gemm_nt_bf16", kernel),
                patch.object(unquant, "_ppu_gemm_nt_bf16", generic),
            ):
                out = unquant._ppu_bf16_dense_linear(
                    x, weight, indexer_weights=True, log_hits=False
                )
        finally:
            unquant._ppu_bf16_dense_stats().update(saved)
        kernel.assert_called_once()
        generic.assert_not_called()
        self.assertEqual(out.shape, (4, 32))
        self.assertTrue(torch.all(out == 1.0))

    def test_indexer_op_warmup_list_is_bounded_to_configured_sizes(self):
        schedule = SimpleNamespace(
            max_running_requests=32,
            chunked_prefill_size=4096,
            max_prefill_tokens=16384,
        )
        graph = SimpleNamespace(
            cuda_graph_config=SimpleNamespace(
                decode=SimpleNamespace(bs=[1, 2, 4, 8], max_bs=8),
                prefill=SimpleNamespace(bs=[512, 1024], max_bs=1024),
            )
        )
        with (
            patch.object(unquant, "get_schedule", return_value=schedule),
            patch.object(
                unquant, "get_exec", return_value=SimpleNamespace(graph=graph)
            ),
            patch(
                "sglang.srt.runtime_context.max_decode_batch_tokens",
                return_value=64,
            ),
            patch.object(unquant.deep_gemm_wrapper, "gemm_nt_bf16bf16bf16") as gemm,
        ):
            # Bypass the CUDA-only custom-op dispatcher for this CPU test.
            unquant._ppu_indexer_weights_gemm_nt_bf16.__wrapped__(
                torch.zeros(2, 4), torch.zeros(3, 4), torch.zeros(2, 3)
            )
        gemm.assert_called_once()
        # Configured serving/capture sizes only, never the generic 16K sweep.
        self.assertEqual(
            gemm.call_args.kwargs["warmup_m_list"],
            (1, 2, 4, 8, 32, 64, 512, 1024, 4096, 16384),
        )


class TestPpuBf16DenseWarmupExecutor(CustomTestCase):
    @staticmethod
    def _executor(max_m):
        # Bypass __init__: setup_tensors allocates on "cuda".
        executor = object.__new__(compile_utils._NormalWarmupExecutor_bf16)
        executor.max_m = max_m
        executor.lhs = executor.rhs = executor.out = [-1]
        return executor

    def test_registered_for_the_dense_bf16_kernel_type(self):
        executor = Mock()
        with patch.object(
            compile_utils, "_NormalWarmupExecutor_bf16", return_value=executor
        ) as factory:
            created = compile_utils._BaseWarmupExecutor.create(
                compile_utils.DeepGemmKernelType.GEMM_NT_BF16BF16BF16,
                max_m=16,
                n=256,
                k=256,
                num_groups=1,
            )

        self.assertIs(created, executor)
        factory.assert_called_once_with(max_m=16, n=256, k=256, num_groups=1)
        self.assertGreater(
            compile_utils._BaseWarmupExecutor.get_memory_requirement(
                compile_utils.DeepGemmKernelType.GEMM_NT_BF16BF16BF16,
                max_m=16,
                n=256,
                k=256,
                num_groups=1,
            ),
            0,
        )

    def test_warms_up_max_m_and_only_skips_beyond_it(self):
        deep_gemm = Mock()
        executor = self._executor(max_m=8)

        with (
            patch.object(compile_utils, "deep_gemm", deep_gemm, create=True),
            self.assertLogs(compile_utils.logger, level="WARNING"),
        ):
            executor.execute(m=4)
            executor.execute(m=8)  # m == max_m is a warmup shape and must run
            executor.execute(m=9)  # only m > max_m is skipped

        self.assertEqual(deep_gemm.bf16_gemm_nt.call_count, 2)


class TestPpuEngramWkvRoute(CustomTestCase):
    def test_route_declares_default_off(self):
        self.assertIs(
            unquant.envs.SGLANG_SAIL_OPT_DSV41_ENGRAM_BF16_DEEPGEMM.default,
            False,
        )

    def test_bounded_warmup_uses_configured_serving_and_capture_sizes(self):
        schedule = SimpleNamespace(
            max_running_requests=32,
            chunked_prefill_size=4096,
            max_prefill_tokens=16384,
        )
        graph = SimpleNamespace(
            cuda_graph_config=SimpleNamespace(
                decode=SimpleNamespace(bs=[1, 2, 4, 8], max_bs=8),
                prefill=SimpleNamespace(bs=[512, 1024], max_bs=1024),
            )
        )
        with (
            patch.object(unquant, "get_schedule", return_value=schedule),
            patch.object(
                unquant,
                "get_exec",
                return_value=SimpleNamespace(graph=graph),
            ),
            patch(
                "sglang.srt.runtime_context.max_decode_batch_tokens",
                return_value=64,
            ),
        ):
            rows = unquant._bounded_gemm_warmup_m_list()
        self.assertEqual(rows, (1, 2, 4, 8, 32, 64, 512, 1024, 4096, 16384))

    def test_engram_route_uses_bounded_warmup_kernel(self):
        kernel = Mock()

        def _fake_kernel(lhs, rhs, out):
            out.fill_(1.0)

        kernel.side_effect = _fake_kernel
        x = torch.randn(4, 64, dtype=torch.bfloat16)
        weight = torch.randn(32, 64, dtype=torch.bfloat16)
        saved = dict(unquant._ppu_bf16_dense_stats())
        unquant._ppu_bf16_dense_stats().update(hit=0, logged_hit=0, fallback=0, error=0)
        try:
            with patch.object(unquant, "_ppu_engram_wkv_gemm_nt_bf16", kernel):
                out = unquant._ppu_bf16_dense_linear(x, weight, engram_wkv=True)
        finally:
            unquant._ppu_bf16_dense_stats().update(saved)
        kernel.assert_called_once()
        self.assertEqual(kernel.call_args.args[0].shape, (4, 64))
        self.assertEqual(out.shape, (4, 32))
        self.assertTrue(torch.all(out == 1.0))

    def test_engram_wkv_op_passes_bounded_warmup_list(self):
        with (
            patch.object(unquant, "_bounded_gemm_warmup_m_list", return_value=(1, 32)),
            patch.object(unquant.deep_gemm_wrapper, "gemm_nt_bf16bf16bf16") as gemm,
        ):
            # Bypass the CUDA-only custom-op dispatcher for this CPU test.
            unquant._ppu_engram_wkv_gemm_nt_bf16.__wrapped__(
                torch.zeros(2, 4), torch.zeros(3, 4), torch.zeros(2, 3)
            )
        gemm.assert_called_once()
        self.assertEqual(gemm.call_args.kwargs["warmup_m_list"], (1, 32))

    def test_try_engram_wkv_forwards_to_engram_warmup_kernel(self):
        layer = SimpleNamespace(
            quant_method=unquant.UnquantizedLinearMethod(),
            weight=torch.empty((32, 64), dtype=torch.bfloat16),
            bias=None,
        )
        x = torch.empty((4, 64), dtype=torch.bfloat16)
        expected = torch.empty((4, 32), dtype=torch.bfloat16)
        with (
            patch.object(unquant, "_PPU_BF16_DENSE_DEVICE_SM", 89),
            patch.object(unquant.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True),
            patch.object(
                unquant,
                "get_bf16_gemm_backend",
                return_value=unquant.Bf16GemmBackend.AUTO,
            ),
            patch.object(
                unquant, "is_batch_invariant_mode_enabled", return_value=False
            ),
            patch.object(
                unquant, "_ppu_bf16_dense_linear", return_value=expected
            ) as linear,
        ):
            out = unquant.try_ppu_engram_wkv_bf16(layer, x)
        self.assertIs(out, expected)
        linear.assert_called_once_with(x, layer.weight, engram_wkv=True)


class TestSailDeepgemmBf16Warmup(CustomTestCase):
    @staticmethod
    def _gate_patches():
        stack = ExitStack()
        stack.enter_context(patch.object(unquant, "_is_ppu", True))
        stack.enter_context(patch.object(unquant, "_PPU_BF16_DENSE_DEVICE_SM", 89))
        stack.enter_context(
            patch.object(unquant.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True)
        )
        stack.enter_context(
            patch.object(
                unquant,
                "get_bf16_gemm_backend",
                return_value=unquant.Bf16GemmBackend.AUTO,
            )
        )
        stack.enter_context(
            patch.object(unquant, "is_batch_invariant_mode_enabled", return_value=False)
        )
        stack.enter_context(
            patch.object(torch.compiler, "is_compiling", return_value=False)
        )
        stack.enter_context(
            patch.object(unquant, "_is_k_major_bf16_dense", return_value=True)
        )
        return stack

    def test_helper_forwards_bounded_warmup_m_list(self):
        x = SimpleNamespace(
            is_cuda=True, dim=lambda: 2, shape=(3, 64), data_ptr=lambda: 0
        )
        weight = SimpleNamespace(dim=lambda: 2, shape=(32, 64), data_ptr=lambda: 0)
        expected = object()
        with (
            self._gate_patches(),
            patch.object(
                unquant, "_ppu_bf16_dense_linear", return_value=expected
            ) as dense,
        ):
            out = unquant.sail_deepgemm_bf16_linear(
                x, weight, warmup_m_list=(8, 3, 4, 3)
            )
        self.assertIs(out, expected)
        dense.assert_called_once_with(
            x, weight, warmup_m_list=(3, 4, 8), log_hits=False
        )

    def test_helper_keeps_default_dense_warmup_when_unbounded(self):
        x = SimpleNamespace(
            is_cuda=True, dim=lambda: 2, shape=(3, 64), data_ptr=lambda: 0
        )
        weight = SimpleNamespace(dim=lambda: 2, shape=(32, 64), data_ptr=lambda: 0)
        expected = object()
        with (
            self._gate_patches(),
            patch.object(
                unquant, "_ppu_bf16_dense_linear", return_value=expected
            ) as dense,
        ):
            out = unquant.sail_deepgemm_bf16_linear(x, weight)
        self.assertIs(out, expected)
        dense.assert_called_once_with(x, weight, log_hits=False)

    def test_op_forwards_warmup_list_to_deep_gemm(self):
        with patch.object(unquant.deep_gemm_wrapper, "gemm_nt_bf16bf16bf16") as gemm:
            unquant._ppu_gemm_nt_bf16.__wrapped__(
                _bf16(2, 64),
                _bf16(32, 64),
                _bf16(2, 32),
                warmup_m_list=[3, 4, 8],
            )
        gemm.assert_called_once()
        self.assertEqual(gemm.call_args.kwargs["warmup_m_list"], (3, 4, 8))

    def test_linear_passes_warmup_list_to_kernel(self):
        kernel = Mock()

        def _fake_kernel(lhs, rhs, out, **kwargs):
            out.fill_(1.0)

        kernel.side_effect = _fake_kernel
        saved = dict(unquant._ppu_bf16_dense_stats())
        unquant._ppu_bf16_dense_stats().update(hit=0, fallback=0, error=0)
        try:
            with patch.object(unquant, "_ppu_gemm_nt_bf16", kernel):
                out = unquant._ppu_bf16_dense_linear(
                    _bf16(3, 64), _bf16(32, 64), warmup_m_list=(3, 4, 8)
                )
        finally:
            unquant._ppu_bf16_dense_stats().update(saved)
        kernel.assert_called_once()
        self.assertEqual(kernel.call_args.kwargs["warmup_m_list"], [3, 4, 8])
        self.assertEqual(out.shape, (3, 32))


class _ModeAwareDeepGemmBackend:
    """CPU stand-in for the SAIL DeepGEMM runtime.

    Compile mode 1 is ONLY_COMPILE: the real backend compiles the kernel but
    skips the launch, leaving the output buffer unwritten. Mode 0 launches.
    """

    def __init__(self):
        self.compile_mode = 0
        self.launches = 0

    def get_compile_mode(self):
        return self.compile_mode

    def set_compile_mode(self, mode):
        self.compile_mode = mode

    def bf16_gemm_nt(self, lhs, rhs, out, **kwargs):
        if self.compile_mode == 1:
            return
        self.launches += 1
        out.copy_(lhs @ rhs.T)


class _FakeWarmupExecutor:
    def __init__(self, backend, max_m, n, k, fail_ms):
        self.backend = backend
        self.max_m = max_m
        self.fail_ms = fail_ms
        self.warmed = []
        self.lhs = torch.zeros((max_m, k), dtype=torch.bfloat16)
        self.rhs = torch.zeros((n, k), dtype=torch.bfloat16)
        self.out = torch.zeros((max_m, n), dtype=torch.bfloat16)

    def execute(self, m):
        self.warmed.append(m)
        if m in self.fail_ms:
            raise RuntimeError("injected warmup failure")
        self.backend.bf16_gemm_nt(self.lhs[:m], self.rhs, self.out[:m])


class TestWarmupFailureRecovery(CustomTestCase):
    """A failed shared warmup must not poison later projections.

    If executor.execute() raises mid-sweep, the process must leave
    ONLY_COMPILE mode and the warmup key must be cleared for a bounded
    retry; otherwise the next call skips the kernel launch, counts a hit,
    and returns the unwritten torch.empty output buffer. Once the retry
    budget is exhausted the key stays marked so a persistently failing
    sweep stops re-running, while runtime shapes still execute on demand.
    """

    def test_warmup_failure_restores_mode_and_next_call_executes(self):
        backend = _ModeAwareDeepGemmBackend()
        fail_ms = {4}  # inject at the second warmup size
        executors = []
        m_list = (2, 4, 8)

        def create_executor(kernel_type, *, max_m, n, k, num_groups):
            executor = _FakeWarmupExecutor(backend, max_m, n, k, fail_ms)
            executors.append(executor)
            return executor

        x = torch.randn(4, 64, dtype=torch.bfloat16)
        weight = torch.randn(32, 64, dtype=torch.bfloat16)
        expected = F.linear(x, weight)
        init_dict = {}
        saved_stats = dict(unquant._ppu_bf16_dense_stats())
        unquant._ppu_bf16_dense_stats().update(hit=0, fallback=0, error=0)
        try:
            with (
                patch.object(compile_utils, "deep_gemm", backend, create=True),
                patch.object(dg_entrypoint, "deep_gemm", backend, create=True),
                patch.object(dg_entrypoint, "is_sail", return_value=True),
                patch.object(compile_utils, "_INITIALIZATION_DICT", init_dict),
                patch.object(compile_utils, "_WARMUP_FAILURE_COUNTS", {}),
                patch.object(compile_utils, "_UNPREPARED_CAPTURE_SHAPES", set()),
                patch.object(compile_utils, "_ENABLE_JIT_DEEPGEMM_PRECOMPILE", True),
                patch.object(compile_utils, "_DO_COMPILE_ALL", True),
                patch.object(compile_utils, "_IS_FIRST_RANK_ON_NODE", False),
                patch.object(compile_utils, "_IN_PRECOMPILE_STAGE", True),
                patch.object(
                    compile_utils,
                    "_local_rank_compile_lock",
                    side_effect=lambda *args: nullcontext(),
                ),
                patch.object(
                    compile_utils, "get_available_gpu_memory", return_value=100.0
                ),
                patch.object(
                    compile_utils._BaseWarmupExecutor,
                    "create",
                    side_effect=create_executor,
                ),
                patch.object(
                    torch.cuda, "is_current_stream_capturing", return_value=False
                ),
                patch.object(torch.cuda, "current_device", return_value=0),
                patch.object(torch.cuda, "current_stream"),
                patch.object(torch.cuda, "empty_cache"),
                patch.object(
                    unquant, "_ppu_gemm_nt_bf16", unquant._ppu_gemm_nt_bf16.__wrapped__
                ),
            ):
                # First call: warmup dies at m=4; the projection must fall
                # back to F.linear and leave no poisoned state behind. The
                # best-effort single-shape warm of the current m=4 also fails
                # here (same injected failure), leaving compile mode restored.
                with self.assertLogs(unquant.logger, level="WARNING"):
                    out1 = unquant._ppu_bf16_dense_linear(
                        x, weight, warmup_m_list=m_list
                    )
                self.assertTrue(torch.equal(out1, expected))
                self.assertEqual(unquant._ppu_bf16_dense_stats()["error"], 1)
                self.assertEqual(unquant._ppu_bf16_dense_stats()["hit"], 0)
                self.assertEqual(executors[0].warmed, [2, 4])
                self.assertEqual(executors[1].warmed, [4])
                self.assertEqual(len(executors), 2)
                self.assertEqual(backend.compile_mode, 0)
                self.assertEqual(backend.launches, 0)
                self.assertEqual(init_dict, {})

                # Second call: warmup retries from scratch, then the real
                # projection must launch the kernel and write the output.
                fail_ms.clear()
                out2 = unquant._ppu_bf16_dense_linear(x, weight, warmup_m_list=m_list)
                self.assertEqual(len(executors), 3)
                self.assertEqual(executors[2].warmed, [2, 4, 8])
                self.assertEqual(backend.compile_mode, 0)
                self.assertEqual(backend.launches, 1)
                self.assertTrue(torch.equal(out2, expected))
                self.assertEqual(unquant._ppu_bf16_dense_stats()["hit"], 1)
                self.assertEqual(unquant._ppu_bf16_dense_stats()["error"], 1)
                self.assertEqual(len(init_dict), 1)

                # Third call: the successful warmup is reused, the kernel
                # still launches.
                out3 = unquant._ppu_bf16_dense_linear(x, weight, warmup_m_list=m_list)
                self.assertEqual(len(executors), 3)
                self.assertEqual(backend.launches, 2)
                self.assertTrue(torch.equal(out3, expected))
        finally:
            unquant._ppu_bf16_dense_stats().update(saved_stats)

    def test_persistent_warmup_failure_stops_repeating_bulk_sweep(self):
        """After the bounded retry is exhausted, later eager calls must not
        re-run the full sweep, its allocations or the cross-rank lock; the
        kernel still executes on demand and other warmup keys keep sweeping.
        """
        backend = _ModeAwareDeepGemmBackend()
        executors = []
        locks = []
        m_list = (2, 4, 8)

        def create_executor(kernel_type, *, max_m, n, k, num_groups):
            executor = _FakeWarmupExecutor(backend, max_m, n, k, {4})
            executors.append(executor)
            return executor

        def counting_lock(*args):
            locks.append(args)
            return nullcontext()

        x = torch.randn(4, 64, dtype=torch.bfloat16)
        weight = torch.randn(32, 64, dtype=torch.bfloat16)
        expected = F.linear(x, weight)
        init_dict = {}
        failure_counts = {}
        saved_stats = dict(unquant._ppu_bf16_dense_stats())
        unquant._ppu_bf16_dense_stats().update(hit=0, fallback=0, error=0)
        try:
            with (
                patch.object(compile_utils, "deep_gemm", backend, create=True),
                patch.object(dg_entrypoint, "deep_gemm", backend, create=True),
                patch.object(dg_entrypoint, "is_sail", return_value=True),
                patch.object(compile_utils, "_INITIALIZATION_DICT", init_dict),
                patch.object(compile_utils, "_WARMUP_FAILURE_COUNTS", failure_counts),
                patch.object(compile_utils, "_UNPREPARED_CAPTURE_SHAPES", set()),
                patch.object(compile_utils, "_ENABLE_JIT_DEEPGEMM_PRECOMPILE", True),
                patch.object(compile_utils, "_DO_COMPILE_ALL", True),
                patch.object(compile_utils, "_IS_FIRST_RANK_ON_NODE", False),
                patch.object(compile_utils, "_IN_PRECOMPILE_STAGE", True),
                patch.object(
                    compile_utils, "_local_rank_compile_lock", side_effect=counting_lock
                ),
                patch.object(
                    compile_utils, "get_available_gpu_memory", return_value=100.0
                ),
                patch.object(
                    compile_utils._BaseWarmupExecutor,
                    "create",
                    side_effect=create_executor,
                ),
                patch.object(
                    torch.cuda, "is_current_stream_capturing", return_value=False
                ),
                patch.object(torch.cuda, "current_device", return_value=0),
                patch.object(torch.cuda, "current_stream"),
                patch.object(torch.cuda, "empty_cache"),
                patch.object(
                    unquant, "_ppu_gemm_nt_bf16", unquant._ppu_gemm_nt_bf16.__wrapped__
                ),
            ):
                # Initial attempt fails; the key is cleared for one retry.
                # The best-effort single-shape warm of m=4 hits the same
                # injected failure, so each failed call adds sweep + single.
                with self.assertLogs(unquant.logger, level="WARNING"):
                    out1 = unquant._ppu_bf16_dense_linear(
                        x, weight, warmup_m_list=m_list
                    )
                self.assertTrue(torch.equal(out1, expected))
                self.assertEqual(len(executors), 2)
                self.assertEqual(len(locks), 1)
                self.assertEqual(backend.compile_mode, 0)
                self.assertEqual(init_dict, {})
                self.assertEqual(list(failure_counts.values()), [1])

                # Bounded retry fails too; the key stays marked as handled.
                with self.assertLogs(compile_utils.logger, level="WARNING"):
                    out2 = unquant._ppu_bf16_dense_linear(
                        x, weight, warmup_m_list=m_list
                    )
                self.assertTrue(torch.equal(out2, expected))
                self.assertEqual(len(executors), 4)
                self.assertEqual(len(locks), 2)
                self.assertEqual(backend.compile_mode, 0)
                self.assertEqual(len(init_dict), 1)
                self.assertEqual(list(failure_counts.values()), [2])
                self.assertEqual(unquant._ppu_bf16_dense_stats()["error"], 2)

                # Later eager calls skip the sweep and the lock entirely but
                # still launch the kernel on demand and compute correctly.
                for call in range(2):
                    out = unquant._ppu_bf16_dense_linear(
                        x, weight, warmup_m_list=m_list
                    )
                    self.assertTrue(torch.equal(out, expected))
                    self.assertEqual(len(executors), 4)
                    self.assertEqual(len(locks), 2)
                    self.assertEqual(backend.compile_mode, 0)
                    self.assertEqual(backend.launches, call + 1)
                self.assertEqual(unquant._ppu_bf16_dense_stats()["error"], 2)
                self.assertEqual(unquant._ppu_bf16_dense_stats()["hit"], 2)

                # The cap is per key: a different warmup list still sweeps.
                other = unquant._ppu_bf16_dense_linear(x, weight, warmup_m_list=(2, 8))
                self.assertTrue(torch.equal(other, expected))
                self.assertEqual(len(executors), 5)
                self.assertEqual(executors[4].warmed, [2, 8])
                self.assertEqual(len(init_dict), 2)
        finally:
            unquant._ppu_bf16_dense_stats().update(saved_stats)

    def test_capture_after_two_failed_warmups_launches_warmed_shape(self):
        """Two sweep failures may consume both eager warmups; the best-effort
        single-shape warm must leave the current shape compiled so an
        immediately following graph capture launches it without any sweep,
        lock, or first-use setup inside capture.
        """
        backend = _ModeAwareDeepGemmBackend()
        executors = []
        locks = []
        m_list = (2, 4, 8)

        def create_executor(kernel_type, *, max_m, n, k, num_groups):
            executor = _FakeWarmupExecutor(backend, max_m, n, k, {4})
            executors.append(executor)
            return executor

        def counting_lock(*args):
            locks.append(args)
            return nullcontext()

        # Current projection shape m=3 is not the failing warmup size, so the
        # single-shape eager warm succeeds while the sweep keeps dying at 4.
        x = torch.randn(3, 64, dtype=torch.bfloat16)
        weight = torch.randn(32, 64, dtype=torch.bfloat16)
        expected = F.linear(x, weight)
        init_dict = {}
        saved_stats = dict(unquant._ppu_bf16_dense_stats())
        unquant._ppu_bf16_dense_stats().update(hit=0, fallback=0, error=0)
        capturing = False
        try:
            with (
                patch.object(compile_utils, "deep_gemm", backend, create=True),
                patch.object(dg_entrypoint, "deep_gemm", backend, create=True),
                patch.object(dg_entrypoint, "is_sail", return_value=True),
                patch.object(compile_utils, "_INITIALIZATION_DICT", init_dict),
                patch.object(compile_utils, "_WARMUP_FAILURE_COUNTS", {}),
                patch.object(compile_utils, "_UNPREPARED_CAPTURE_SHAPES", set()),
                patch.object(compile_utils, "_ENABLE_JIT_DEEPGEMM_PRECOMPILE", True),
                patch.object(compile_utils, "_DO_COMPILE_ALL", True),
                patch.object(compile_utils, "_IS_FIRST_RANK_ON_NODE", False),
                patch.object(compile_utils, "_IN_PRECOMPILE_STAGE", True),
                patch.object(
                    compile_utils, "_local_rank_compile_lock", side_effect=counting_lock
                ),
                patch.object(
                    compile_utils, "get_available_gpu_memory", return_value=100.0
                ),
                patch.object(
                    compile_utils._BaseWarmupExecutor,
                    "create",
                    side_effect=create_executor,
                ),
                patch.object(
                    torch.cuda,
                    "is_current_stream_capturing",
                    side_effect=lambda: capturing,
                ),
                patch.object(torch.cuda, "current_device", return_value=0),
                patch.object(torch.cuda, "current_stream"),
                patch.object(torch.cuda, "empty_cache"),
                patch.object(
                    unquant, "_ppu_gemm_nt_bf16", unquant._ppu_gemm_nt_bf16.__wrapped__
                ),
            ):
                # Both eager warmups fail their sweep at m=4 and fall back to
                # F.linear, but each warms the current m=3 shape eagerly.
                # unquant logs only the first error; compile_utils logs the
                # retry-budget exhaustion on the second failure.
                for attempt, log_owner in enumerate(
                    (unquant.logger, compile_utils.logger)
                ):
                    with self.assertLogs(log_owner, level="WARNING"):
                        out = unquant._ppu_bf16_dense_linear(
                            x, weight, warmup_m_list=m_list
                        )
                    self.assertTrue(torch.equal(out, expected))
                    self.assertEqual(executors[2 * attempt].warmed, [2, 4])
                    self.assertEqual(executors[2 * attempt + 1].warmed, [3])
                    self.assertEqual(backend.compile_mode, 0)
                self.assertEqual(len(executors), 4)
                self.assertEqual(len(locks), 2)
                self.assertEqual(backend.launches, 0)
                self.assertEqual(unquant._ppu_bf16_dense_stats()["error"], 2)

                # Capture immediately after: no sweep, no single-shape warm,
                # no lock; the already-warmed kernel launches and computes.
                capturing = True
                out = unquant._ppu_bf16_dense_linear(x, weight, warmup_m_list=m_list)
                self.assertTrue(torch.equal(out, expected))
                self.assertEqual(len(executors), 4)
                self.assertEqual(len(locks), 2)
                self.assertEqual(backend.compile_mode, 0)
                self.assertEqual(backend.launches, 1)
                self.assertEqual(unquant._ppu_bf16_dense_stats()["error"], 2)
                self.assertEqual(unquant._ppu_bf16_dense_stats()["hit"], 1)
        finally:
            unquant._ppu_bf16_dense_stats().update(saved_stats)

    @staticmethod
    @contextmanager
    def _mocked_sweep(sweep):
        with (
            patch.object(compile_utils, "_INITIALIZATION_DICT", {}),
            patch.object(compile_utils, "_WARMUP_FAILURE_COUNTS", {}),
            patch.object(compile_utils, "_UNPREPARED_CAPTURE_SHAPES", set()),
            patch.object(compile_utils, "_ENABLE_JIT_DEEPGEMM_PRECOMPILE", True),
            patch.object(compile_utils, "_DO_COMPILE_ALL", True),
            patch.object(compile_utils, "_IS_FIRST_RANK_ON_NODE", False),
            patch.object(compile_utils, "_IN_PRECOMPILE_STAGE", True),
            patch.object(
                compile_utils,
                "_local_rank_compile_lock",
                side_effect=lambda *args: nullcontext(),
            ),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            patch.object(torch.cuda, "current_stream"),
            patch.object(compile_utils, "_compile_deep_gemm_one_type_all", sweep),
        ):
            yield

    def test_recovery_only_applies_to_dense_bf16_executor(self):
        """FP8 and several grouped executors skip m >= max_m, and grouped
        contiguous layouts drop unaligned row counts, so a single-shape
        recovery sweep there would allocate buffers without ever warming the
        requested shape; only the dense BF16-output and FP32-output executors
        (which never skip rows) may recover.
        """
        kernel_types = compile_utils.DeepGemmKernelType
        for kernel_type, expect_recovery in (
            (kernel_types.GEMM_NT_BF16BF16BF16, True),
            (kernel_types.GEMM_NT_BF16BF16F32, True),
            (kernel_types.GEMM_NT_F8F8BF16, False),
            (kernel_types.GROUPED_GEMM_NT_BF16_CONTIG, False),
            (kernel_types.GROUPED_GEMM_NT_F8F8BF16_CONTIG, False),
        ):
            with self.subTest(kernel_type=kernel_type.name):
                sweep = Mock(side_effect=RuntimeError("injected warmup failure"))
                with self._mocked_sweep(sweep):
                    with self.assertRaises(RuntimeError):
                        compile_utils._maybe_compile_deep_gemm_one_type_all(
                            kernel_type=kernel_type,
                            n=32,
                            k=64,
                            num_groups=1,
                            m_list=(2, 4, 8),
                            current_m=3,
                        )
                if expect_recovery:
                    self.assertEqual(sweep.call_count, 2)
                    self.assertEqual(sweep.call_args_list[1].kwargs["m_list"], [3])
                else:
                    self.assertEqual(sweep.call_count, 1)

    def test_recovery_propagates_interrupt_and_exit(self):
        """A KeyboardInterrupt or SystemExit raised by the recovery warm must
        propagate instead of being swallowed in favor of the sweep error;
        an ordinary recovery error still falls back to the sweep error.
        """
        for recovery_error, expected_error in (
            (KeyboardInterrupt(), KeyboardInterrupt),
            (SystemExit(1), SystemExit),
            (ValueError("recovery"), RuntimeError),
        ):
            with self.subTest(recovery=type(recovery_error).__name__):
                sweep = Mock(
                    side_effect=[
                        RuntimeError("injected warmup failure"),
                        recovery_error,
                    ]
                )
                with self._mocked_sweep(sweep):
                    with self.assertRaises(expected_error):
                        compile_utils._maybe_compile_deep_gemm_one_type_all(
                            kernel_type=compile_utils.DeepGemmKernelType.GEMM_NT_BF16BF16BF16,
                            n=32,
                            k=64,
                            num_groups=1,
                            m_list=(2, 4, 8),
                            current_m=3,
                        )
                self.assertEqual(sweep.call_count, 2)

    def test_sweep_interrupt_skips_recovery_and_restores_mode(self):
        """A KeyboardInterrupt or SystemExit raised by the bulk sweep must
        propagate without starting more GPU work: no stream synchronize, no
        recovery compile, while the ONLY_COMPILE mode is still restored.
        """
        for interrupt in (KeyboardInterrupt(), SystemExit(1)):
            with self.subTest(exc=type(interrupt).__name__):
                backend = _ModeAwareDeepGemmBackend()
                executors = []

                class InterruptingExecutor(_FakeWarmupExecutor):
                    def execute(self, m):
                        self.warmed.append(m)
                        if m == 4:
                            raise interrupt
                        self.backend.bf16_gemm_nt(self.lhs[:m], self.rhs, self.out[:m])

                def create_executor(kernel_type, *, max_m, n, k, num_groups):
                    executor = InterruptingExecutor(backend, max_m, n, k, set())
                    executors.append(executor)
                    return executor

                with (
                    patch.object(compile_utils, "deep_gemm", backend, create=True),
                    patch.object(compile_utils, "_INITIALIZATION_DICT", {}),
                    patch.object(compile_utils, "_WARMUP_FAILURE_COUNTS", {}),
                    patch.object(compile_utils, "_UNPREPARED_CAPTURE_SHAPES", set()),
                    patch.object(
                        compile_utils, "_ENABLE_JIT_DEEPGEMM_PRECOMPILE", True
                    ),
                    patch.object(compile_utils, "_DO_COMPILE_ALL", True),
                    patch.object(compile_utils, "_IS_FIRST_RANK_ON_NODE", False),
                    patch.object(compile_utils, "_IN_PRECOMPILE_STAGE", True),
                    patch.object(
                        compile_utils,
                        "_local_rank_compile_lock",
                        side_effect=lambda *args: nullcontext(),
                    ),
                    patch.object(
                        compile_utils, "get_available_gpu_memory", return_value=100.0
                    ),
                    patch.object(
                        compile_utils._BaseWarmupExecutor,
                        "create",
                        side_effect=create_executor,
                    ),
                    patch.object(
                        torch.cuda, "is_current_stream_capturing", return_value=False
                    ),
                    patch.object(torch.cuda, "current_device", return_value=0),
                    patch.object(torch.cuda, "current_stream") as stream,
                    patch.object(torch.cuda, "empty_cache"),
                ):
                    with self.assertRaises(type(interrupt)):
                        compile_utils._maybe_compile_deep_gemm_one_type_all(
                            kernel_type=compile_utils.DeepGemmKernelType.GEMM_NT_BF16BF16BF16,
                            n=32,
                            k=64,
                            num_groups=1,
                            m_list=(2, 4, 8),
                            current_m=3,
                        )
                self.assertEqual(len(executors), 1)
                self.assertEqual(executors[0].warmed, [2, 4])
                self.assertEqual(backend.compile_mode, 0)
                stream.return_value.synchronize.assert_not_called()

    def test_recovery_releases_failed_executor_before_allocating(self):
        """The failed sweep's traceback pins its executor's activation,
        weight, and output buffers; recovery must release them before
        allocating a second executor so the two buffer sets do not stack,
        while the re-raised error keeps its file/line diagnostics.
        """
        backend = _ModeAwareDeepGemmBackend()
        m_list = (2, 4, 8)
        refs = []
        warmed = []
        alive_at_recovery = []

        def create_executor(kernel_type, *, max_m, n, k, num_groups):
            if refs:
                # Recovery allocation: the failed sweep executor must already
                # be garbage, not kept alive by its exception traceback.
                alive_at_recovery.append(refs[0]() is not None)
            executor = _FakeWarmupExecutor(
                backend, max_m, n, k, {4} if not refs else set()
            )
            refs.append(weakref.ref(executor))
            warmed.append(executor.warmed)
            return executor

        with (
            patch.object(compile_utils, "deep_gemm", backend, create=True),
            patch.object(compile_utils, "_INITIALIZATION_DICT", {}),
            patch.object(compile_utils, "_WARMUP_FAILURE_COUNTS", {}),
            patch.object(compile_utils, "_UNPREPARED_CAPTURE_SHAPES", set()),
            patch.object(compile_utils, "_ENABLE_JIT_DEEPGEMM_PRECOMPILE", True),
            patch.object(compile_utils, "_DO_COMPILE_ALL", True),
            patch.object(compile_utils, "_IS_FIRST_RANK_ON_NODE", False),
            patch.object(compile_utils, "_IN_PRECOMPILE_STAGE", True),
            patch.object(
                compile_utils,
                "_local_rank_compile_lock",
                side_effect=lambda *args: nullcontext(),
            ),
            patch.object(compile_utils, "get_available_gpu_memory", return_value=100.0),
            patch.object(
                compile_utils._BaseWarmupExecutor,
                "create",
                side_effect=create_executor,
            ),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(torch.cuda, "current_stream"),
            patch.object(torch.cuda, "empty_cache"),
        ):
            # assertRaises strips the traceback, so capture the error by hand
            # to also check its diagnostics.
            caught = None
            try:
                compile_utils._maybe_compile_deep_gemm_one_type_all(
                    kernel_type=compile_utils.DeepGemmKernelType.GEMM_NT_BF16BF16BF16,
                    n=32,
                    k=64,
                    num_groups=1,
                    m_list=m_list,
                    current_m=3,
                )
            except RuntimeError as exc:
                caught = exc
        self.assertIsNotNone(caught)
        self.assertEqual(alive_at_recovery, [False])
        self.assertEqual(len(refs), 2)
        self.assertIsNone(refs[0]())
        self.assertEqual(warmed[0], [2, 4])
        self.assertEqual(warmed[1], [3])
        self.assertEqual(backend.compile_mode, 0)
        # Clearing frame locals must keep the failure site in the traceback.
        frames = traceback.extract_tb(caught.__traceback__)
        self.assertTrue(any(f.name == "execute" for f in frames))

    def test_recovery_releases_chained_failed_executor_before_allocating(self):
        """A wrapped compilation error keeps the failed executor alive through
        its cause/context traceback; recovery must clear the whole chain so
        the buffers are released before a second executor is allocated.
        """
        backend = _ModeAwareDeepGemmBackend()
        refs = []
        alive_at_recovery = []

        class ChainedFailExecutor(_FakeWarmupExecutor):
            def _fail(self, m):
                # This deeper frame holds self (the executor) and appears only
                # in the inner exception's traceback, not the outer one, so
                # clearing just the outer traceback would keep the executor
                # alive through the cause chain.
                raise ValueError("inner compile failure")

            def execute(self, m):
                self.warmed.append(m)
                if m == 4:
                    try:
                        self._fail(m)
                    except ValueError as inner:
                        raise RuntimeError("injected warmup failure") from inner
                self.backend.bf16_gemm_nt(self.lhs[:m], self.rhs, self.out[:m])

        def create_executor(kernel_type, *, max_m, n, k, num_groups):
            if refs:
                alive_at_recovery.append(refs[0]() is not None)
            executor = ChainedFailExecutor(backend, max_m, n, k, set())
            refs.append(weakref.ref(executor))
            return executor

        with (
            patch.object(compile_utils, "deep_gemm", backend, create=True),
            patch.object(compile_utils, "_INITIALIZATION_DICT", {}),
            patch.object(compile_utils, "_WARMUP_FAILURE_COUNTS", {}),
            patch.object(compile_utils, "_UNPREPARED_CAPTURE_SHAPES", set()),
            patch.object(compile_utils, "_ENABLE_JIT_DEEPGEMM_PRECOMPILE", True),
            patch.object(compile_utils, "_DO_COMPILE_ALL", True),
            patch.object(compile_utils, "_IS_FIRST_RANK_ON_NODE", False),
            patch.object(compile_utils, "_IN_PRECOMPILE_STAGE", True),
            patch.object(
                compile_utils,
                "_local_rank_compile_lock",
                side_effect=lambda *args: nullcontext(),
            ),
            patch.object(compile_utils, "get_available_gpu_memory", return_value=100.0),
            patch.object(
                compile_utils._BaseWarmupExecutor,
                "create",
                side_effect=create_executor,
            ),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(torch.cuda, "current_stream"),
            patch.object(torch.cuda, "empty_cache"),
        ):
            with self.assertRaises(RuntimeError):
                compile_utils._maybe_compile_deep_gemm_one_type_all(
                    kernel_type=compile_utils.DeepGemmKernelType.GEMM_NT_BF16BF16BF16,
                    n=32,
                    k=64,
                    num_groups=1,
                    m_list=(2, 4, 8),
                    current_m=3,
                )
        self.assertEqual(alive_at_recovery, [False])
        self.assertEqual(len(refs), 2)
        self.assertIsNone(refs[0]())
        self.assertEqual(backend.compile_mode, 0)

    def test_pruned_recovery_falls_back_to_linear_during_capture(self):
        """Memory pruning can remove recovery's only row count without
        compiling a kernel (modelled on M=4096, N=32768, K=256 with ~0.20 GiB
        free). That shape must not be treated as prepared: an immediately
        following capture falls back to F.linear instead of launching an
        unprepared kernel, until an eager launch prepares it.
        """
        backend = _ModeAwareDeepGemmBackend()
        executors = []
        fail_ms = {4}
        budget = [0.20]
        capturing = [False]

        def create_executor(kernel_type, *, max_m, n, k, num_groups):
            executor = _FakeWarmupExecutor(backend, max_m, n, k, set(fail_ms))
            executors.append(executor)
            return executor

        def memory_requirement(kernel_type, *, max_m, n, k, num_groups, **kwargs):
            # 4096 rows need ~0.27 GiB (above the 0.20 budget); 2048 fit.
            return 0.27 if max_m >= 4096 else 0.14

        x = torch.randn(4096, 64, dtype=torch.bfloat16)
        weight = torch.randn(512, 64, dtype=torch.bfloat16)
        expected = F.linear(x, weight)
        shape_key = (
            compile_utils.DeepGemmKernelType.GEMM_NT_BF16BF16BF16,
            512,
            64,
            1,
            4096,
        )
        unprepared = set()
        saved_stats = dict(unquant._ppu_bf16_dense_stats())
        unquant._ppu_bf16_dense_stats().update(hit=0, fallback=0, error=0)
        try:
            with (
                patch.object(compile_utils, "deep_gemm", backend, create=True),
                patch.object(dg_entrypoint, "deep_gemm", backend, create=True),
                patch.object(dg_entrypoint, "is_sail", return_value=True),
                patch.multiple(
                    compile_utils,
                    _INITIALIZATION_DICT={},
                    _WARMUP_FAILURE_COUNTS={},
                    _UNPREPARED_CAPTURE_SHAPES=unprepared,
                    _ENABLE_JIT_DEEPGEMM_PRECOMPILE=True,
                    _DO_COMPILE_ALL=True,
                    _IS_FIRST_RANK_ON_NODE=False,
                    _IN_PRECOMPILE_STAGE=True,
                ),
                patch.object(
                    compile_utils,
                    "_local_rank_compile_lock",
                    side_effect=lambda *args: nullcontext(),
                ),
                patch.object(
                    compile_utils,
                    "get_available_gpu_memory",
                    side_effect=lambda **kwargs: budget[0],
                ),
                patch.object(
                    compile_utils._BaseWarmupExecutor,
                    "get_memory_requirement",
                    side_effect=memory_requirement,
                ),
                patch.object(
                    compile_utils._BaseWarmupExecutor,
                    "create",
                    side_effect=create_executor,
                ),
                patch.object(
                    torch.cuda,
                    "is_current_stream_capturing",
                    side_effect=lambda: capturing[0],
                ),
                patch.object(torch.cuda, "current_device", return_value=0),
                patch.object(torch.cuda, "current_stream"),
                patch.object(torch.cuda, "empty_cache"),
                patch.object(
                    unquant, "_ppu_gemm_nt_bf16", unquant._ppu_gemm_nt_bf16.__wrapped__
                ),
            ):
                # Eager call: the sweep fails at 4096 and recovery's only row
                # count is pruned away, so nothing is compiled for m=4096.
                with self.assertLogs(unquant.logger, level="WARNING"):
                    out1 = unquant._ppu_bf16_dense_linear(
                        x, weight, warmup_m_list=(2, 4, 8)
                    )
                self.assertTrue(torch.equal(out1, expected))
                self.assertEqual(executors[0].warmed, [2, 4])
                self.assertEqual(executors[1].warmed, [])
                self.assertIn(shape_key, unprepared)
                self.assertEqual(backend.launches, 0)

                # Capture immediately after: the unprepared shape must fall
                # back to F.linear, never launching the kernel inside the graph.
                capturing[0] = True
                out2 = unquant._ppu_bf16_dense_linear(
                    x, weight, warmup_m_list=(2, 4, 8)
                )
                self.assertTrue(torch.equal(out2, expected))
                self.assertEqual(backend.launches, 0)
                self.assertIn(shape_key, unprepared)

                # With memory headroom an eager launch prepares the shape and
                # clears the mark, so a later capture may use the kernel again.
                capturing[0] = False
                budget[0] = 100.0
                fail_ms.clear()
                out3 = unquant._ppu_bf16_dense_linear(
                    x, weight, warmup_m_list=(2, 4, 8)
                )
                self.assertTrue(torch.equal(out3, expected))
                self.assertNotIn(shape_key, unprepared)
                self.assertEqual(backend.launches, 1)

                capturing[0] = True
                out4 = unquant._ppu_bf16_dense_linear(
                    x, weight, warmup_m_list=(2, 4, 8)
                )
                self.assertTrue(torch.equal(out4, expected))
                self.assertEqual(backend.launches, 2)
        finally:
            unquant._ppu_bf16_dense_stats().update(saved_stats)

    def test_allocation_shrink_marks_shape_unprepared_for_capture(self):
        """Allocation retries can shrink the recovery executor below the
        requested row count (4096 -> 3072); execute() then silently skips
        m=4096. The returned row counts must reflect the executor's final
        max_m so the shape is marked unprepared and capture falls back to
        F.linear instead of launching an unprepared kernel.
        """
        backend = _ModeAwareDeepGemmBackend()
        executors = []
        fail_ms = {4}
        capturing = [False]
        orig_create = compile_utils._BaseWarmupExecutor.create
        orig_execute = compile_utils._NormalWarmupExecutor_bf16.execute

        def create_executor(kernel_type, **kwargs):
            executor = orig_create(kernel_type, **kwargs)
            executors.append(executor)
            return executor

        def setup_tensors(self, max_m, n, k, num_groups):
            # Model an allocation failure above 3072 rows: the real
            # _BaseWarmupExecutor.__init__ retry loop shrinks max_m by 1024.
            if max_m > 3072:
                raise RuntimeError("injected allocation failure")
            self.lhs = torch.zeros((max_m, k), dtype=torch.bfloat16)
            self.rhs = torch.zeros((n, k), dtype=torch.bfloat16)
            self.out = torch.zeros((max_m, n), dtype=torch.bfloat16)

        def failing_execute(self, m):
            if m in fail_ms:
                raise RuntimeError("injected warmup failure")
            return orig_execute(self, m)

        x = torch.randn(4096, 64, dtype=torch.bfloat16)
        weight = torch.randn(512, 64, dtype=torch.bfloat16)
        expected = F.linear(x, weight)
        shape_key = (
            compile_utils.DeepGemmKernelType.GEMM_NT_BF16BF16BF16,
            512,
            64,
            1,
            4096,
        )
        unprepared = set()
        saved_stats = dict(unquant._ppu_bf16_dense_stats())
        unquant._ppu_bf16_dense_stats().update(hit=0, fallback=0, error=0)
        try:
            with (
                patch.object(compile_utils, "deep_gemm", backend, create=True),
                patch.object(dg_entrypoint, "deep_gemm", backend, create=True),
                patch.object(dg_entrypoint, "is_sail", return_value=True),
                patch.multiple(
                    compile_utils,
                    _INITIALIZATION_DICT={},
                    _WARMUP_FAILURE_COUNTS={},
                    _UNPREPARED_CAPTURE_SHAPES=unprepared,
                    _ENABLE_JIT_DEEPGEMM_PRECOMPILE=True,
                    _DO_COMPILE_ALL=True,
                    _IS_FIRST_RANK_ON_NODE=False,
                    _IN_PRECOMPILE_STAGE=True,
                ),
                patch.object(
                    compile_utils,
                    "_local_rank_compile_lock",
                    side_effect=lambda *args: nullcontext(),
                ),
                patch.object(
                    compile_utils, "get_available_gpu_memory", return_value=100.0
                ),
                patch.object(
                    compile_utils._BaseWarmupExecutor,
                    "create",
                    side_effect=create_executor,
                ),
                patch.object(
                    compile_utils._NormalWarmupExecutor_bf16,
                    "setup_tensors",
                    setup_tensors,
                ),
                patch.object(
                    compile_utils._NormalWarmupExecutor_bf16,
                    "execute",
                    failing_execute,
                ),
                patch.object(
                    torch.cuda,
                    "is_current_stream_capturing",
                    side_effect=lambda: capturing[0],
                ),
                patch.object(torch.cuda, "current_device", return_value=0),
                patch.object(torch.cuda, "current_stream"),
                patch.object(torch.cuda, "empty_cache"),
                patch.object(
                    unquant, "_ppu_gemm_nt_bf16", unquant._ppu_gemm_nt_bf16.__wrapped__
                ),
            ):
                # Eager call: the sweep fails and recovery's executor shrinks
                # from 4096 to 3072 rows, so m=4096 is skipped, not compiled.
                with self.assertLogs(unquant.logger, level="WARNING"):
                    out1 = unquant._ppu_bf16_dense_linear(
                        x, weight, warmup_m_list=(2, 4, 8)
                    )
                self.assertTrue(torch.equal(out1, expected))
                self.assertEqual(executors[1].max_m, 3072)
                self.assertIn(shape_key, unprepared)
                self.assertEqual(backend.launches, 0)

                # Capture immediately after: the skipped shape must fall back
                # to F.linear, never launching an unprepared kernel.
                capturing[0] = True
                out2 = unquant._ppu_bf16_dense_linear(
                    x, weight, warmup_m_list=(2, 4, 8)
                )
                self.assertTrue(torch.equal(out2, expected))
                self.assertEqual(backend.launches, 0)
                self.assertIn(shape_key, unprepared)

                # An eager launch prepares the shape on demand and clears the
                # mark, so a later capture may use the kernel again.
                capturing[0] = False
                fail_ms.clear()
                out3 = unquant._ppu_bf16_dense_linear(
                    x, weight, warmup_m_list=(2, 4, 8)
                )
                self.assertTrue(torch.equal(out3, expected))
                self.assertNotIn(shape_key, unprepared)
                self.assertEqual(backend.launches, 1)

                capturing[0] = True
                out4 = unquant._ppu_bf16_dense_linear(
                    x, weight, warmup_m_list=(2, 4, 8)
                )
                self.assertTrue(torch.equal(out4, expected))
                self.assertEqual(backend.launches, 2)
        finally:
            unquant._ppu_bf16_dense_stats().update(saved_stats)

    def test_capture_guard_checks_membership_before_cuda_query(self):
        """Healthy callers (prepared shapes, FP8/grouped kernels) must not pay
        a CUDA capture-state query on every shared-hook call: the guard checks
        the unprepared-shape set first and only queries CUDA on a hit.
        """
        kernel_type = compile_utils.DeepGemmKernelType.GEMM_NT_BF16BF16BF16
        shape_key = (kernel_type, 32, 64, 1, 3)
        query = Mock(return_value=True)
        with (
            patch.object(compile_utils, "_INITIALIZATION_DICT", {}),
            patch.object(compile_utils, "_UNPREPARED_CAPTURE_SHAPES", set()),
            patch.object(compile_utils, "_ENABLE_JIT_DEEPGEMM_PRECOMPILE", False),
            patch.object(torch.cuda, "is_current_stream_capturing", query),
        ):
            compile_utils._maybe_compile_deep_gemm_one_type_all(
                kernel_type=kernel_type,
                n=32,
                k=64,
                num_groups=1,
                m_list=(2, 4, 8),
                current_m=3,
            )
            query.assert_not_called()

            # A healthy FP8 caller also skips the query even when the set is
            # non-empty, because its own shape is not marked.
            compile_utils._UNPREPARED_CAPTURE_SHAPES.add(shape_key)
            compile_utils._maybe_compile_deep_gemm_one_type_all(
                kernel_type=compile_utils.DeepGemmKernelType.GEMM_NT_F8F8BF16,
                n=32,
                k=64,
                num_groups=1,
                m_list=(2, 4, 8),
                current_m=3,
            )
            query.assert_not_called()

            # Only a marked shape triggers the CUDA query, and capture raises.
            with self.assertRaises(RuntimeError):
                compile_utils._maybe_compile_deep_gemm_one_type_all(
                    kernel_type=kernel_type,
                    n=32,
                    k=64,
                    num_groups=1,
                    m_list=(2, 4, 8),
                    current_m=3,
                )
            query.assert_called_once()

    def test_successful_recovery_clears_stale_unprepared_mark(self):
        """First sweep and recovery both fail (shape marked unprepared), then
        the second sweep fails but its recovery compiles the shape: the stale
        mark must be cleared so the following capture launches the DeepGEMM
        kernel instead of recording F.linear on every replay.
        """
        backend = _ModeAwareDeepGemmBackend()
        executors = []
        # Per-executor failure plan: sweep 1 fails at 4, recovery 1 fails at
        # 3, sweep 2 fails at 4, recovery 2 succeeds.
        fail_plan = [{4}, {3}, {4}, set()]
        capturing = [False]

        def create_executor(kernel_type, *, max_m, n, k, num_groups):
            executor = _FakeWarmupExecutor(
                backend, max_m, n, k, fail_plan[len(executors)]
            )
            executors.append(executor)
            return executor

        x = torch.randn(3, 64, dtype=torch.bfloat16)
        weight = torch.randn(32, 64, dtype=torch.bfloat16)
        expected = F.linear(x, weight)
        shape_key = (
            compile_utils.DeepGemmKernelType.GEMM_NT_BF16BF16BF16,
            32,
            64,
            1,
            3,
        )
        unprepared = set()
        saved_stats = dict(unquant._ppu_bf16_dense_stats())
        unquant._ppu_bf16_dense_stats().update(hit=0, fallback=0, error=0)
        try:
            with (
                patch.object(compile_utils, "deep_gemm", backend, create=True),
                patch.object(dg_entrypoint, "deep_gemm", backend, create=True),
                patch.object(dg_entrypoint, "is_sail", return_value=True),
                patch.multiple(
                    compile_utils,
                    _INITIALIZATION_DICT={},
                    _WARMUP_FAILURE_COUNTS={},
                    _UNPREPARED_CAPTURE_SHAPES=unprepared,
                    _ENABLE_JIT_DEEPGEMM_PRECOMPILE=True,
                    _DO_COMPILE_ALL=True,
                    _IS_FIRST_RANK_ON_NODE=False,
                    _IN_PRECOMPILE_STAGE=True,
                ),
                patch.object(
                    compile_utils,
                    "_local_rank_compile_lock",
                    side_effect=lambda *args: nullcontext(),
                ),
                patch.object(
                    compile_utils, "get_available_gpu_memory", return_value=100.0
                ),
                patch.object(
                    compile_utils._BaseWarmupExecutor,
                    "create",
                    side_effect=create_executor,
                ),
                patch.object(
                    torch.cuda,
                    "is_current_stream_capturing",
                    side_effect=lambda: capturing[0],
                ),
                patch.object(torch.cuda, "current_device", return_value=0),
                patch.object(torch.cuda, "current_stream"),
                patch.object(torch.cuda, "empty_cache"),
                patch.object(
                    unquant, "_ppu_gemm_nt_bf16", unquant._ppu_gemm_nt_bf16.__wrapped__
                ),
            ):
                # Eager call 1: sweep and recovery both fail -> marked.
                with self.assertLogs(unquant.logger, level="WARNING"):
                    out1 = unquant._ppu_bf16_dense_linear(
                        x, weight, warmup_m_list=(2, 4, 8)
                    )
                self.assertTrue(torch.equal(out1, expected))
                self.assertEqual(executors[1].warmed, [3])
                self.assertIn(shape_key, unprepared)

                # Eager call 2: sweep fails again but recovery compiles m=3,
                # which must clear the stale mark from the first failure.
                out2 = unquant._ppu_bf16_dense_linear(
                    x, weight, warmup_m_list=(2, 4, 8)
                )
                self.assertTrue(torch.equal(out2, expected))
                self.assertEqual(executors[3].warmed, [3])
                self.assertNotIn(shape_key, unprepared)
                self.assertEqual(backend.launches, 0)

                # Capture: the kernel is prepared, so it launches inside the
                # graph instead of falling back to F.linear.
                capturing[0] = True
                out3 = unquant._ppu_bf16_dense_linear(
                    x, weight, warmup_m_list=(2, 4, 8)
                )
                self.assertTrue(torch.equal(out3, expected))
                self.assertEqual(backend.launches, 1)
                stats = unquant._ppu_bf16_dense_stats()
                self.assertEqual(stats["hit"], 1)
                self.assertEqual(stats["error"], 2)
        finally:
            unquant._ppu_bf16_dense_stats().update(saved_stats)

    def test_bf16_fp32_executor_without_max_m_reports_all_rows(self):
        """_BF16F32WarmupExecutor never sets max_m; the compiled-row report
        must read the attribute defensively (as check_and_skip_execute does)
        and return every completed row instead of raising AttributeError
        after an otherwise successful BF16->FP32 warmup.
        """

        class CountingBackend(_ModeAwareDeepGemmBackend):
            def __init__(self):
                super().__init__()
                self.compiles = []

            def bf16_gemm_nt(self, lhs, rhs, out, **kwargs):
                self.compiles.append(lhs.shape[0])
                super().bf16_gemm_nt(lhs, rhs, out, **kwargs)

        backend = CountingBackend()
        executors = []
        orig_create = compile_utils._BaseWarmupExecutor.create
        orig_empty = torch.empty

        def create_executor(kernel_type, **kwargs):
            executor = orig_create(kernel_type, **kwargs)
            executors.append(executor)
            return executor

        def cpu_empty(*args, **kwargs):
            kwargs["device"] = "cpu"
            return orig_empty(*args, **kwargs)

        with (
            patch.object(compile_utils, "deep_gemm", backend, create=True),
            patch.multiple(
                compile_utils,
                _INITIALIZATION_DICT={},
                _WARMUP_FAILURE_COUNTS={},
                _UNPREPARED_CAPTURE_SHAPES=set(),
                _ENABLE_JIT_DEEPGEMM_PRECOMPILE=True,
                _DO_COMPILE_ALL=True,
                _IS_FIRST_RANK_ON_NODE=False,
                _IN_PRECOMPILE_STAGE=True,
            ),
            patch.object(
                compile_utils,
                "_local_rank_compile_lock",
                side_effect=lambda *args: nullcontext(),
            ),
            patch.object(compile_utils, "get_available_gpu_memory", return_value=100.0),
            patch.object(
                compile_utils._BaseWarmupExecutor,
                "create",
                side_effect=create_executor,
            ),
            patch.object(torch, "empty", cpu_empty),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(torch.cuda, "current_stream"),
            patch.object(torch.cuda, "empty_cache"),
        ):
            warmed = compile_utils._compile_deep_gemm_one_type_all(
                kernel_type=compile_utils.DeepGemmKernelType.GEMM_NT_BF16BF16F32,
                n=32,
                k=64,
                num_groups=1,
                m_list=[2, 4, 8],
            )
            self.assertEqual(warmed, [2, 4, 8])
            self.assertEqual(backend.compiles, [2, 4, 8])
            self.assertFalse(hasattr(executors[0], "max_m"))
            self.assertEqual(backend.compile_mode, 0)

            # The shared warmup entry (the linear_bf16_fp32 startup path) must
            # also complete without the AttributeError reaching callers.
            compile_utils._maybe_compile_deep_gemm_one_type_all(
                kernel_type=compile_utils.DeepGemmKernelType.GEMM_NT_BF16BF16F32,
                n=32,
                k=64,
                num_groups=1,
                m_list=(2, 4, 8),
                current_m=3,
            )
            self.assertEqual(backend.compiles, [2, 4, 8, 2, 4, 8])
            self.assertEqual(backend.compile_mode, 0)


class TestFp32WarmupFailureRecovery(CustomTestCase):
    """FP32-output projections share the failed-warmup recovery and capture
    guards with the dense BF16 route: a failed sweep warms just the current
    shape, a shape recovery could not prepare is rejected during CUDA Graph
    capture, and a successful eager launch clears the stale mark.
    """

    @contextmanager
    def _fp32_env(self, *, fail_ms):
        backend = _ModeAwareDeepGemmBackend()
        executors = []
        unprepared = set()
        state = SimpleNamespace(
            backend=backend,
            executors=executors,
            unprepared=unprepared,
            capturing=False,
        )

        def create_executor(kernel_type, *, max_m, n, k, num_groups):
            executor = _FakeWarmupExecutor(backend, max_m, n, k, fail_ms)
            # _BF16F32WarmupExecutor never sets max_m and never skips rows.
            del executor.max_m
            executors.append(executor)
            return executor

        with (
            patch.object(compile_utils, "deep_gemm", backend, create=True),
            patch.object(dg_entrypoint, "deep_gemm", backend, create=True),
            patch.multiple(
                compile_utils,
                _INITIALIZATION_DICT={},
                _WARMUP_FAILURE_COUNTS={},
                _UNPREPARED_CAPTURE_SHAPES=unprepared,
                _ENABLE_JIT_DEEPGEMM_PRECOMPILE=True,
                _DO_COMPILE_ALL=True,
                _IS_FIRST_RANK_ON_NODE=False,
                _IN_PRECOMPILE_STAGE=True,
                _BUILTIN_M_LIST=[2, 4, 8],
            ),
            patch.object(
                compile_utils,
                "_local_rank_compile_lock",
                side_effect=lambda *args: nullcontext(),
            ),
            patch.object(compile_utils, "get_available_gpu_memory", return_value=100.0),
            patch.object(
                compile_utils._BaseWarmupExecutor,
                "create",
                side_effect=create_executor,
            ),
            patch.object(
                torch.cuda,
                "is_current_stream_capturing",
                side_effect=lambda: state.capturing,
            ),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(torch.cuda, "current_stream"),
            patch.object(torch.cuda, "empty_cache"),
            patch.object(unquant, "_is_ppu", True),
            patch.object(unquant, "_PPU_BF16_DENSE_DEVICE_SM", 89),
            patch.object(unquant.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True),
            patch.object(
                unquant,
                "get_bf16_gemm_backend",
                return_value=unquant.Bf16GemmBackend.AUTO,
            ),
            patch.object(
                unquant, "is_batch_invariant_mode_enabled", return_value=False
            ),
            patch.object(
                torch.Tensor, "is_cuda", new_callable=PropertyMock, return_value=True
            ),
        ):
            yield state

    def test_fp32_recovery_warms_current_shape_for_capture(self):
        """Both eager FP32 warmups fail their sweep at m=4, but each warms
        the current m=3 shape eagerly; an immediately following capture
        launches the already-compiled kernel without any sweep or lock.
        """
        x = torch.randn(3, 64, dtype=torch.bfloat16)
        weight = torch.randn(32, 64, dtype=torch.bfloat16)
        out = torch.empty(3, 32, dtype=torch.float32)
        expected = F.linear(x, weight).float()
        saved_stats = dict(unquant._ppu_bf16_dense_stats())
        unquant._ppu_bf16_dense_stats().update(hit=0, fallback=0, error=0)
        try:
            with self._fp32_env(fail_ms={4}) as env:
                for log_owner in (unquant.logger, compile_utils.logger):
                    with self.assertLogs(log_owner, level="WARNING"):
                        got = unquant.sail_deepgemm_bf16_linear(
                            x, weight, out=out, out_dtype=torch.float32
                        )
                    self.assertIsNone(got)
                self.assertEqual(len(env.executors), 4)
                self.assertEqual(env.executors[0].warmed, [2, 4])
                self.assertEqual(env.executors[1].warmed, [3])
                self.assertEqual(env.executors[2].warmed, [2, 4])
                self.assertEqual(env.executors[3].warmed, [3])
                self.assertEqual(env.backend.launches, 0)
                self.assertEqual(env.backend.compile_mode, 0)
                self.assertEqual(unquant._ppu_bf16_dense_stats()["error"], 2)
                self.assertFalse(env.unprepared)

                env.capturing = True
                got = unquant.sail_deepgemm_bf16_linear(
                    x, weight, out=out, out_dtype=torch.float32
                )
                self.assertIs(got, out)
                self.assertTrue(torch.equal(got, expected))
                self.assertEqual(len(env.executors), 4)
                self.assertEqual(env.backend.launches, 1)
                self.assertEqual(unquant._ppu_bf16_dense_stats()["error"], 2)
                self.assertEqual(unquant._ppu_bf16_dense_stats()["hit"], 1)
        finally:
            unquant._ppu_bf16_dense_stats().update(saved_stats)

    def test_fp32_failed_recovery_rejects_capture_until_eager_success(self):
        """When the single-shape recovery also fails, the FP32 shape must be
        marked unprepared so capture falls back instead of launching a cold
        kernel; a later successful eager launch clears the mark for capture.
        """
        x = torch.randn(3, 64, dtype=torch.bfloat16)
        weight = torch.randn(32, 64, dtype=torch.bfloat16)
        out = torch.empty(3, 32, dtype=torch.float32)
        expected = F.linear(x, weight).float()
        shape_key = (
            compile_utils.DeepGemmKernelType.GEMM_NT_BF16BF16F32,
            32,
            64,
            1,
            3,
        )
        fail_ms = {3, 4}
        saved_stats = dict(unquant._ppu_bf16_dense_stats())
        unquant._ppu_bf16_dense_stats().update(hit=0, fallback=0, error=0)
        try:
            with self._fp32_env(fail_ms=fail_ms) as env:
                # The sweep fails at m=4 and recovery's m=3 warm fails too.
                with self.assertLogs(compile_utils.logger, level="WARNING"):
                    got = unquant.sail_deepgemm_bf16_linear(
                        x, weight, out=out, out_dtype=torch.float32
                    )
                self.assertIsNone(got)
                self.assertIn(shape_key, env.unprepared)
                self.assertEqual(env.backend.launches, 0)
                self.assertEqual(unquant._ppu_bf16_dense_stats()["error"], 1)

                # Capture must reject the unprepared shape, not launch it.
                env.capturing = True
                got = unquant.sail_deepgemm_bf16_linear(
                    x, weight, out=out, out_dtype=torch.float32
                )
                self.assertIsNone(got)
                self.assertEqual(env.backend.launches, 0)
                self.assertIn(shape_key, env.unprepared)
                self.assertEqual(unquant._ppu_bf16_dense_stats()["error"], 2)

                # A successful eager launch prepares the shape and clears
                # the stale mark so a later capture may use the kernel.
                env.capturing = False
                fail_ms.clear()
                got = unquant.sail_deepgemm_bf16_linear(
                    x, weight, out=out, out_dtype=torch.float32
                )
                self.assertIs(got, out)
                self.assertTrue(torch.equal(got, expected))
                self.assertNotIn(shape_key, env.unprepared)
                self.assertEqual(env.backend.launches, 1)

                env.capturing = True
                got = unquant.sail_deepgemm_bf16_linear(
                    x, weight, out=out, out_dtype=torch.float32
                )
                self.assertIs(got, out)
                self.assertTrue(torch.equal(got, expected))
                self.assertEqual(env.backend.launches, 2)
                self.assertEqual(unquant._ppu_bf16_dense_stats()["hit"], 2)
        finally:
            unquant._ppu_bf16_dense_stats().update(saved_stats)


class TestSailLmHeadDeepgemmRoute(CustomTestCase):
    def _tensors(self, m=8, n=64, k=64):
        return (
            torch.randn(m, k, dtype=torch.bfloat16),
            torch.randn(n, k, dtype=torch.bfloat16),
        )

    def _fake_self(self, *, fp32=False):
        return SimpleNamespace(
            use_fp32_lm_head=fp32,
            use_fp32_lm_head_output=False,
            rl_on_policy_target=None,
        )

    @contextmanager
    def _sail_env(self, *, enabled=True, ppu=True, batch_invariant=False):
        import sglang.srt.layers.logits_processor as lp

        saved = dict(unquant._ppu_bf16_dense_stats())
        with (
            lp.envs.SGLANG_SAIL_DEEPGEMM_LM_HEAD.override(enabled),
            patch.object(lp, "_is_ppu", ppu),
            patch.object(unquant, "_is_ppu", ppu),
            patch.object(unquant, "_PPU_BF16_DENSE_DEVICE_SM", 89),
            patch.object(unquant.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True),
            patch.object(
                unquant,
                "get_bf16_gemm_backend",
                return_value=unquant.Bf16GemmBackend.AUTO,
            ),
            patch.object(
                unquant,
                "is_batch_invariant_mode_enabled",
                return_value=batch_invariant,
            ),
            patch.object(
                torch.Tensor, "is_cuda", new_callable=PropertyMock, return_value=True
            ),
        ):
            try:
                yield lp
            finally:
                unquant._ppu_bf16_dense_stats().update(saved)

    def test_switch_defaults_to_false(self):
        import sglang.srt.layers.logits_processor as lp

        self.assertFalse(lp.envs.SGLANG_SAIL_DEEPGEMM_LM_HEAD.default)
        x, w = self._tensors()
        with self._sail_env(enabled=False) as lp:
            self.assertIsNone(lp.sail_deepgemm_lm_head(x, w))
            self.assertIsNone(lp.sail_deepgemm_lm_head(x, w, fp32_out=True))

    def test_bf16_and_fp32_out_buffers_and_validation(self):
        x, w = self._tensors()
        bf16_out = torch.empty(x.shape[0], w.shape[0], dtype=torch.bfloat16)
        fp32_out = torch.empty(x.shape[0], w.shape[0], dtype=torch.float32)
        with self._sail_env() as lp:
            with patch.object(
                unquant,
                "_ppu_gemm_nt_bf16",
                side_effect=lambda a, b, c: c.copy_(F.linear(a, b)),
            ) as bf16_k:
                got = lp.sail_deepgemm_lm_head(x, w, out=bf16_out)
            self.assertIs(got, bf16_out)
            torch.testing.assert_close(got, F.linear(x, w), rtol=0, atol=0)
            bf16_k.assert_called_once()

            with patch.object(
                unquant.deep_gemm_wrapper,
                "gemm_nt_bf16bf16f32",
                side_effect=lambda a, b, c: c.copy_(torch.mm(a.float(), b.float().T)),
            ) as fp32_k:
                got = lp.sail_deepgemm_lm_head(x, w, out=fp32_out, fp32_out=True)
            self.assertIs(got, fp32_out)
            fp32_k.assert_called_once()

            # Mismatched out dtype/shape must be rejected by validation
            # before either kernel is reached, not by a kernel failure.
            wrong_shape_bf16 = torch.empty(
                x.shape[0] + 1, w.shape[0], dtype=torch.bfloat16
            )
            wrong_shape_fp32 = torch.empty(
                x.shape[0] + 1, w.shape[0], dtype=torch.float32
            )
            with (
                patch.object(unquant, "_ppu_gemm_nt_bf16") as bf16_k,
                patch.object(
                    unquant.deep_gemm_wrapper, "gemm_nt_bf16bf16f32"
                ) as fp32_k,
            ):
                self.assertIsNone(
                    lp.sail_deepgemm_lm_head(x, w, out=bf16_out, fp32_out=True)
                )
                self.assertIsNone(lp.sail_deepgemm_lm_head(x, w, out=fp32_out))
                self.assertIsNone(lp.sail_deepgemm_lm_head(x, w, out=wrong_shape_bf16))
                self.assertIsNone(
                    lp.sail_deepgemm_lm_head(x, w, out=wrong_shape_fp32, fp32_out=True)
                )
                bf16_k.assert_not_called()
                fp32_k.assert_not_called()

    def test_fp32_large_m_and_deterministic_fall_back_to_torch_mm(self):
        x_big, w = self._tensors(m=1025, n=64, k=64)
        head = SimpleNamespace(weight=w, quant_method=None)
        sentinel = object()
        with self._sail_env() as lp:
            with (
                patch.object(torch, "mm", return_value=sentinel) as mm,
                patch.object(
                    unquant.deep_gemm_wrapper, "gemm_nt_bf16bf16f32"
                ) as fp32_k,
            ):
                got = lp.LogitsProcessor._compute_lm_head(
                    self._fake_self(fp32=True), x_big, head
                )
            self.assertIs(got, sentinel)
            mm.assert_called_once()
            # The row cap must reject before the kernel, not via a kernel error.
            fp32_k.assert_not_called()

        x, w = self._tensors()
        head = SimpleNamespace(weight=w, quant_method=None)
        with self._sail_env(batch_invariant=True) as lp:
            with (
                patch.object(torch, "mm", return_value=sentinel) as mm,
                patch.object(
                    unquant.deep_gemm_wrapper, "gemm_nt_bf16bf16f32"
                ) as fp32_k,
            ):
                got = lp.LogitsProcessor._compute_lm_head(
                    self._fake_self(fp32=True), x, head
                )
            self.assertIs(got, sentinel)
            mm.assert_called_once()
            # The deterministic gate must reject before the kernel as well.
            fp32_k.assert_not_called()

    def test_kernel_error_falls_back_to_torch_mm(self):
        x, w = self._tensors()
        head = SimpleNamespace(weight=w, quant_method=None)
        sentinel = object()
        with self._sail_env() as lp:
            before = unquant._ppu_bf16_dense_stats()["error"]
            with (
                patch.object(
                    unquant.deep_gemm_wrapper,
                    "gemm_nt_bf16bf16f32",
                    side_effect=RuntimeError("boom"),
                ),
                patch.object(torch, "mm", return_value=sentinel) as mm,
            ):
                got = lp.LogitsProcessor._compute_lm_head(
                    self._fake_self(fp32=True), x, head
                )
            self.assertIs(got, sentinel)
            mm.assert_called_once()
            self.assertEqual(unquant._ppu_bf16_dense_stats()["error"], before + 1)

    def test_12bit_lora_quant_precedence_and_dspark_draft(self):
        from sglang.srt.models import dspark

        x, w = self._tensors()
        head = SimpleNamespace(weight=w, quant_method=None)
        sentinel = torch.zeros(x.shape[0], w.shape[0], dtype=torch.bfloat16)
        with self._sail_env() as lp:
            with (
                lp.envs.SGLANG_SAIL_12BIT_BF16_WEIGHTS.override(True),
                patch.object(
                    lp,
                    "_get_sail_12bit_alloc",
                    return_value=Mock(return_value=sentinel),
                ),
                patch.object(lp, "sail_deepgemm_lm_head") as route,
            ):
                got = lp.LogitsProcessor._compute_lm_head(
                    self._fake_self(fp32=False), x, head
                )
            self.assertIs(got, sentinel)
            route.assert_not_called()

            with (
                patch.object(
                    dspark,
                    "get_spec",
                    return_value=SimpleNamespace(speculative_dspark_lm_head_dtype=None),
                ),
                patch.object(
                    unquant,
                    "_ppu_gemm_nt_bf16",
                    side_effect=lambda a, b, c: c.copy_(F.linear(a, b)),
                ) as kernel,
            ):
                got = dspark.project_through_lm_head(x, head)
            kernel.assert_called_once()
            torch.testing.assert_close(got, F.linear(x, w), rtol=0, atol=0)


if __name__ == "__main__":
    import unittest

    unittest.main()
