"""CPU checks for DeepGEMM wrapper and warmup contracts."""

import unittest
from contextlib import ExitStack, contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch
from weakref import ref

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.deep_gemm_wrapper import compile_utils, entrypoint
from sglang.srt.layers.deep_gemm_wrapper.compile_utils import (
    DeepGemmKernelType,
    _BaseWarmupExecutor,
)

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


def _allocate_on_meta(factory):
    def allocate(*args, **kwargs):
        kwargs["device"] = "meta"
        return factory(*args, **kwargs)

    return allocate


def _storage_bytes(*tensors):
    return sum(tensor.untyped_storage().nbytes() for tensor in tensors)


def _pack_scales_on_meta(scales):
    scales = scales.unsqueeze(0) if scales.ndim == 2 else scales
    groups, rows, cols = scales.shape
    aligned_rows = (rows + 3) // 4 * 4
    packed_cols = (cols + 3) // 4
    initial = torch.empty_strided(
        (groups, rows, packed_cols),
        (aligned_rows * packed_cols, 1, aligned_rows),
        dtype=torch.int32,
        device="meta",
    )
    peak = _storage_bytes(initial)
    if groups > 1 and rows * cols % 4:
        shifted = scales.view(torch.int32) >> 23
        unpacked = shifted.to(torch.uint8)
        peak = max(peak, _storage_bytes(initial, shifted, unpacked))
        padded = torch.zeros(
            (groups, aligned_rows, packed_cols * 4), dtype=torch.uint8, device="meta"
        )
        packed = torch.empty_strided(
            (groups, aligned_rows, packed_cols),
            (aligned_rows * packed_cols, 1, aligned_rows),
            dtype=torch.int32,
            device="meta",
        )
        peak = max(peak, _storage_bytes(initial, unpacked, padded, packed))
        return packed, peak
    return initial, peak


def _scale_workspace_on_meta(executor, architecture):
    if not hasattr(executor, "lhs_s") or architecture == "musa":
        return 0
    scales = executor.lhs_s
    if architecture == "hopper":
        scales = scales.unsqueeze(0) if scales.ndim == 2 else scales
        _, rows, cols = scales.shape
        aligned_rows = (rows + 3) // 4 * 4
        workspace = torch.empty_strided(
            scales.shape,
            (aligned_rows * cols, 1, aligned_rows),
            dtype=scales.dtype,
            device="meta",
        )
        return _storage_bytes(workspace)
    lhs_packed, lhs_peak = _pack_scales_on_meta(scales)
    rows = executor.rhs_q.shape[-2]
    indices = torch.arange(rows, device="meta") // 128
    broadcast = executor.rhs_s.index_select(-2, indices)
    _, rhs_peak = _pack_scales_on_meta(broadcast)
    return max(
        lhs_peak,
        _storage_bytes(lhs_packed, broadcast) + max(_storage_bytes(indices), rhs_peak),
    )


_BLOCK_FP8_KERNELS = (
    DeepGemmKernelType.GEMM_NT_F8F8BF16,
    DeepGemmKernelType.GEMM_NT_F8F8BF16_BLOCK32,
    DeepGemmKernelType.GROUPED_GEMM_NT_F8F8BF16_CONTIG,
    DeepGemmKernelType.GROUPED_GEMM_NT_F8F8BF16_MASKED,
    DeepGemmKernelType.GROUPED_GEMM_NT_F8F8BF16_NOPAD,
)


class TestWarmupMemory(CustomTestCase):
    def test_budget_covers_executor_buffers(self):
        native = SimpleNamespace(
            preprocess_mxfp4_scales=lambda scales: scales.clone(),
            PreprocessMode=SimpleNamespace(W4A8_MXFP4_MMA=object()),
            preprocess_weights_and_scales=lambda mode, transpose, weight, scale: (
                weight.clone(),
                scale.clone(),
                None,
            ),
        )
        for architecture in ("hopper", "blackwell", "musa", "ppu"):
            kernels = (
                tuple(DeepGemmKernelType)
                if architecture == "ppu"
                else _BLOCK_FP8_KERNELS
            )
            for kernel_type in kernels:
                if kernel_type == DeepGemmKernelType.GEMM_NT_F8F8BF16_BLOCK32 and (
                    architecture in ("musa", "ppu")
                ):
                    continue  # Native block32 is dispatched on SM90/SM100.
                small_shape = (
                    (9, 131, 259, 3)
                    if kernel_type in _BLOCK_FP8_KERNELS
                    else (9, 192, 256, 3)
                )
                for max_m, n, k, num_groups in (
                    small_shape,
                    (16384, 4096, 7168, 32),  # V3 DP8/EP8 startup OOM shape.
                ):
                    with self.subTest(
                        architecture=architecture, kernel_type=kernel_type, max_m=max_m
                    ):
                        with ExitStack() as stack:
                            stack.enter_context(
                                patch.object(
                                    compile_utils,
                                    "DEEPGEMM_NEED_TMA_ALIGNED_SCALES",
                                    architecture == "hopper",
                                )
                            )
                            stack.enter_context(
                                patch.object(
                                    compile_utils,
                                    "DEEPGEMM_SCALE_UE8M0",
                                    architecture == "blackwell",
                                )
                            )
                            stack.enter_context(
                                patch.object(
                                    compile_utils, "deep_gemm", native, create=True
                                )
                            )
                            for name in ("empty", "ones", "zeros", "full", "randint"):
                                factory = getattr(torch, name)
                                stack.enter_context(
                                    patch.object(
                                        torch,
                                        name,
                                        side_effect=_allocate_on_meta(factory),
                                    )
                                )
                            executor = _BaseWarmupExecutor.create(
                                kernel_type,
                                max_m=max_m,
                                n=n,
                                k=k,
                                num_groups=num_groups,
                            )
                            budget_gib = _BaseWarmupExecutor.get_memory_requirement(
                                kernel_type,
                                max_m=max_m,
                                n=n,
                                k=k,
                                num_groups=num_groups,
                            )
                        allocated_m = (
                            executor.max_m
                            if hasattr(executor, "max_m")
                            else executor.out.shape[0]
                        )
                        self.assertGreaterEqual(allocated_m, max_m)
                        allocated_bytes = _storage_bytes(
                            *(
                                tensor
                                for tensor in vars(executor).values()
                                if isinstance(tensor, torch.Tensor)
                            )
                        )
                        block_fp8 = kernel_type in _BLOCK_FP8_KERNELS
                        peak_bytes = allocated_bytes
                        if block_fp8 and architecture != "ppu":
                            peak_bytes += _scale_workspace_on_meta(
                                executor, architecture
                            )
                        self.assertGreaterEqual(budget_gib * (1 << 30), peak_bytes)
                        if block_fp8:
                            # The tight block-FP8 estimates include the final row's TMA padding.
                            self.assertLess(budget_gib * (1 << 30) - peak_bytes, 64)

    def test_fused_fp4_warmup_shrinks_for_scale_preprocessing_peak(self):
        """The raw and converted weight scales coexist before output allocation."""
        kernel = DeepGemmKernelType.GROUPED_GEMM_NT_F4F4BF16_FUSED
        executed = []
        preprocess_peaks = []

        def preprocess(scales):
            converted = scales.clone()
            executor = allocate.call_args.args[0]
            preprocess_peaks.append(
                _storage_bytes(
                    executor.lhs_q, executor.lhs_s, executor.rhs_q, scales, converted
                )
            )
            return converted

        executor_type = compile_utils._GroupedFusedWarmupExecutor_fp4
        with (
            patch.object(
                executor_type,
                "setup_tensors",
                autospec=True,
                side_effect=executor_type.setup_tensors,
            ) as allocate,
            patch.object(executor_type, "execute", lambda self, m: executed.append(m)),
            patch.object(
                compile_utils,
                "deep_gemm",
                SimpleNamespace(preprocess_mxfp4_scales=preprocess),
                create=True,
            ),
            patch.object(compile_utils, "disable_symmetric_memory_context"),
            patch.object(compile_utils, "restore_symmetric_memory_context"),
            patch.object(compile_utils, "get_available_gpu_memory", return_value=1.0),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(torch.cuda, "current_stream"),
            patch.object(torch.cuda, "empty_cache"),
            patch.object(torch, "empty", side_effect=_allocate_on_meta(torch.empty)),
            patch.object(
                torch, "randint", side_effect=_allocate_on_meta(torch.randint)
            ),
        ):
            compile_utils._compile_deep_gemm_one_type_all(
                kernel, n=4096, k=7168, num_groups=32, m_list=[2048, 4096]
            )
        self.assertEqual(executed, [2048])
        self.assertEqual(len(preprocess_peaks), 1)
        self.assertLessEqual(preprocess_peaks[0], 1 << 30)


class TestInt8Int4Contracts(CustomTestCase):
    def test_masked_wrapper_returns_overlap_metadata(self):
        """Dropping the kernel result breaks two-batch overlap metadata handoff."""
        lhs = (
            torch.empty((2, 3, 8), dtype=torch.int8),
            torch.empty((2, 3, 1), dtype=torch.float32),
        )
        rhs = (
            torch.empty((2, 16, 4), dtype=torch.uint8),
            torch.empty((2, 16, 1), dtype=torch.float32),
        )
        out = torch.empty((2, 3, 16), dtype=torch.bfloat16)
        masked_m = torch.zeros((2,), dtype=torch.int32)
        kernel = Mock(return_value=(64, 7))
        fake_deep_gemm = SimpleNamespace(m_grouped_gemm_int8_int4_bf16_nt_masked=kernel)

        with (
            patch.object(entrypoint, "_is_sail", True),
            patch.object(entrypoint, "deep_gemm", fake_deep_gemm, create=True),
            patch.object(
                compile_utils, "deep_gemm_execution_hook", return_value=nullcontext()
            ),
        ):
            result = entrypoint.grouped_gemm_nt_i8i4bf16_masked(
                lhs, rhs, out, masked_m, expected_m=3, configs=()
            )

        self.assertEqual(result, (64, 7))


class TestBf16NopadWarmup(CustomTestCase):
    _N, _K, _E = 2048, 768, 128
    _FIXED_BYTES = _E * _N * _K * 2
    _ROW_BYTES = _K * 2 + _N * 2 + 4

    @contextmanager
    def _warmup_device(self, budget, *, limit=None, allocation_error=MemoryError):
        # Use meta empty for both factories: only storage sizes and lifetimes matter.
        allocations, buffers, launched_rows = [], [], []
        on_meta = _allocate_on_meta(torch.empty)
        limit_bytes = budget if limit is None else limit

        def allocate(shape, **kwargs):
            live_bytes = sum(size for buffer, size in buffers if buffer() is not None)
            allocations.append((shape, live_bytes))
            tensor = on_meta(shape, **kwargs)
            size = _storage_bytes(tensor)
            if live_bytes + size > limit_bytes:
                raise allocation_error("simulated allocation failure")
            buffers.append((ref(tensor), size))
            return tensor

        def nopad(lhs, rhs, out, *, m_indices):
            m = lhs.shape[0]
            self.assertEqual((out.shape[0], m_indices.shape[0]), (m, m))
            launched_rows.append(m)

        native = SimpleNamespace(
            m_grouped_gemm_bf16_bf16_bf16_nt_nopad=nopad,
            get_compile_mode=Mock(return_value=2),
            set_compile_mode=Mock(),
        )
        saved_context = object()
        with (
            patch.multiple(
                compile_utils,
                _BUILTIN_M_LIST=list(range(1, 1025)),
                _INITIALIZATION_DICT={},
                _ENABLE_JIT_DEEPGEMM_PRECOMPILE=True,
                _DO_COMPILE_ALL=True,
                _IN_PRECOMPILE_STAGE=True,
                _local_rank_compile_lock=Mock(return_value=nullcontext()),
                get_available_gpu_memory=Mock(return_value=budget / (1 << 30)),
                disable_symmetric_memory_context=Mock(return_value=saved_context),
                restore_symmetric_memory_context=Mock(),
            ),
            patch.multiple(
                torch.cuda,
                current_device=Mock(return_value=0),
                current_stream=Mock(),
                empty_cache=Mock(),
                is_current_stream_capturing=Mock(return_value=False),
            ),
            patch.object(compile_utils, "deep_gemm", native, create=True),
            patch.multiple(torch, empty=allocate, zeros=allocate),
        ):
            yield allocations, launched_rows, native.set_compile_mode
            compile_utils.restore_symmetric_memory_context.assert_called_once_with(
                saved_context
            )
            self.assertFalse(any(buffer() is not None for buffer, _ in buffers))

    def _warmup(self, **kwargs):
        compile_utils._maybe_compile_deep_gemm_one_type_all(
            DeepGemmKernelType.GROUPED_GEMM_NT_BF16_NOPAD,
            self._N,
            self._K,
            self._E,
            nopad_top_k=8,
            **kwargs,
        )

    def test_routed_sweep_fits_budget(self):
        """A routed sweep must not OOM when the largest fitting M is below 2048."""
        for budget_mib, capacity in ((432, 8192), (392, 1488)):
            with self.subTest(budget_mib=budget_mib):
                with self._warmup_device(budget_mib << 20) as (allocations, rows, _):
                    self._warmup()
                    self._warmup()  # Do not repeat even a partial sweep for this key.

                self.assertEqual(rows, list(range(8, capacity + 1, 8)))
                self.assertEqual(allocations[0], ((capacity, self._K), 0))
                self.assertEqual(len(allocations), 4)

    def test_sparse_explicit_sweep_includes_exact_fit(self):
        """Keep explicit samples in order, including one that fills the budget."""
        budget = self._FIXED_BYTES + 17 * self._ROW_BYTES
        with self._warmup_device(budget) as (_, rows, _):
            self._warmup(m_list=(17, 63, 5))

        self.assertEqual(rows, [17, 5])

    def test_skips_when_no_sample_fits(self):
        """Skip allocation if the weights or the smallest sampled M cannot fit."""
        for budget in (383 << 20, self._FIXED_BYTES + 4 * self._ROW_BYTES):
            with self.subTest(budget=budget):
                with (
                    self._warmup_device(budget) as (allocations, rows, set_mode),
                    self.assertLogs(compile_utils.logger, "WARNING") as logs,
                ):
                    self._warmup(m_list=(5, 17))
                    self._warmup(m_list=(5, 17))

                self.assertEqual(allocations, [])
                self.assertEqual(rows, [])
                set_mode.assert_not_called()
                self.assertEqual(len(logs.output), 1)
                self.assertIn("no sampled M fits", logs.output[0])

    def test_allocation_oom_releases_partial_buffers_before_retry(self):
        """A late OOM must not leave the next attempt competing with old buffers."""
        for error, exhausted in (
            (MemoryError, False),
            (torch.cuda.OutOfMemoryError, False),
            (MemoryError, True),
        ):
            with self.subTest(error=error, exhausted=exhausted):
                # Fail at the output allocation after lhs, rhs and indices exist.
                partial_bytes = self._FIXED_BYTES + 17 * (self._K * 2 + 4)
                limit = (
                    partial_bytes
                    if exhausted
                    else self._FIXED_BYTES + 5 * self._ROW_BYTES
                )
                with (
                    self._warmup_device(
                        432 << 20, limit=limit, allocation_error=error
                    ) as (allocations, rows, set_mode),
                    self.assertLogs(compile_utils.logger, "WARNING") as logs,
                ):
                    self._warmup(m_list=(17, 5))
                    self._warmup(m_list=(17, 5))

                self.assertIn(((17, self._N), partial_bytes), allocations)
                lhs_attempts = [
                    (shape[0], live_bytes)
                    for shape, live_bytes in allocations
                    if len(shape) == 2 and shape[1] == self._K
                ]
                self.assertEqual(lhs_attempts, [(17, 0), (5, 0)])
                self.assertEqual(rows, [] if exhausted else [5])
                self.assertEqual(len(logs.output), 1)
                self.assertIn("allocation OOM", logs.output[0])
                if exhausted:
                    self.assertIn("Skipping", logs.output[0])
                    set_mode.assert_not_called()
                else:
                    self.assertIn("1/2 sampled M values through M=5", logs.output[0])

    def test_non_oom_allocation_error_propagates(self):
        """Setup errors other than allocation OOM must not be swallowed."""
        limit = self._FIXED_BYTES + 5 * self._ROW_BYTES
        with self._warmup_device(
            432 << 20, limit=limit, allocation_error=RuntimeError
        ) as (allocations, rows, set_mode):
            with self.assertRaisesRegex(RuntimeError, "simulated allocation failure"):
                self._warmup(m_list=(17, 5))

        self.assertEqual(len(allocations), 4)
        self.assertEqual(rows, [])
        set_mode.assert_not_called()

    def test_fused_gemm2_passes_layer_top_k(self):
        from sglang.srt.layers.moe.moe_runner import ppu_deepgemm_moe as moe

        with (
            torch.device("meta"),
            patch.object(
                moe.envs.SGLANG_SAIL_DEEPGEMM_MOE_TP_FUSED, "get", return_value=True
            ),
            patch.object(moe, "SGLANG_PROFILE_NVTX", False),
            patch.object(moe, "silu_and_mul"),
            patch.object(moe, "ep_gather"),
            patch.object(
                moe,
                "grouped_gemm_nt_bf16bf16bf16_nopad",
                wraps=moe.grouped_gemm_nt_bf16bf16bf16_nopad,
            ) as gemm2,
        ):
            for top_k in (4, 8):
                moe.deep_moe_impl_fused(
                    hidden_states=torch.empty((257, 16), dtype=torch.bfloat16),
                    w1=torch.empty((8, 16, 16), dtype=torch.bfloat16),
                    w2=torch.empty((8, 16, 8), dtype=torch.bfloat16),
                    w1_scale=None,
                    w2_scale=None,
                    topk_weights=torch.empty((257, top_k)),
                    topk_ids=torch.empty((257, top_k), dtype=torch.int32),
                )
                gemm2.assert_called_once()
                self.assertEqual(gemm2.call_args.args[0].shape[0], 257 * top_k)
                self.assertEqual(gemm2.call_args.kwargs["warmup_top_k"], top_k)
                gemm2.reset_mock()

    def test_routed_warmup_width_does_not_change_runtime_dispatch(self):
        lhs = torch.empty((2056, 8), dtype=torch.bfloat16)
        rhs = torch.empty((8, 4, 8), dtype=torch.bfloat16)
        out = torch.empty((2056, 4), dtype=torch.bfloat16)
        indices = torch.arange(8, dtype=torch.int32).repeat_interleave(257)
        rows = torch.full((8,), 257, dtype=torch.int32)
        args = (lhs, rhs, out, indices, rows)
        native = Mock()
        tuner = Mock()
        compiled_rows = []

        def precompile(kernel_type, n, k, num_groups, m_list):
            compiled_rows.append(m_list)

        with (
            patch.multiple(
                compile_utils,
                _BUILTIN_M_LIST=[257, 513, 1024],
                _INITIALIZATION_DICT={},
                _ENABLE_JIT_DEEPGEMM_PRECOMPILE=True,
                _DO_COMPILE_ALL=True,
                _IN_PRECOMPILE_STAGE=True,
                _local_rank_compile_lock=Mock(return_value=nullcontext()),
                _compile_deep_gemm_one_type_all=precompile,
            ),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            patch.object(entrypoint, "_is_sail", True),
            patch.object(entrypoint, "tuner", tuner, create=True),
            patch.object(entrypoint, "deep_gemm", native, create=True),
        ):
            gemm = entrypoint.grouped_gemm_nt_bf16_nopad
            kernel = native.m_grouped_gemm_bf16_bf16_bf16_nt_nopad
            for width in (8, 4, 2):
                tuner.reset_mock()
                kernel.reset_mock()
                gemm(*args, warmup_top_k=width)
                tuner.get_deep_gemm_config.assert_called_once_with(
                    2056, 4, 8, num_groups=8, nopad=True, dtype="bf16"
                )
                kernel.assert_called_once_with(
                    *args, configs=tuner.get_deep_gemm_config.return_value
                )

            tuner.reset_mock()
            gemm(*args, configs=(), warmup_top_k=8)  # Same width, no new warmup.
            tuner.get_deep_gemm_config.assert_not_called()
            kernel.assert_called_with(*args, configs=())
            gemm(*args)

            kernel_type = DeepGemmKernelType.GROUPED_GEMM_NT_BF16_NOPAD
            for width in (8, 4):
                with compile_utils.deep_gemm_execution_hook(
                    2056, 4, 8, 8, kernel_type, m_list=(5, 7), nopad_top_k=width
                ):
                    pass

        self.assertEqual(
            compiled_rows,
            [
                [2056, 4104, 8192],
                [1028, 2052, 4096],
                [514, 1026, 2048],
                [257, 513, 1024],
                [5, 7],
            ],
        )

    def test_warmup_executes_at_capacity_but_not_above_it(self):
        launched_rows = []

        def nopad(lhs, rhs, out, *, m_indices):
            launched_rows.append(lhs.shape[0])

        with (
            patch.object(torch, "empty", side_effect=_allocate_on_meta(torch.empty)),
            patch.object(torch, "zeros", side_effect=_allocate_on_meta(torch.zeros)),
            patch.object(
                compile_utils,
                "deep_gemm",
                SimpleNamespace(m_grouped_gemm_bf16_bf16_bf16_nt_nopad=nopad),
                create=True,
            ),
        ):
            executor = _BaseWarmupExecutor.create(
                DeepGemmKernelType.GROUPED_GEMM_NT_BF16_NOPAD,
                max_m=7,
                n=4,
                k=8,
                num_groups=2,
            )
            for m in (6, 7, 8):
                executor.execute(m)

        self.assertEqual(launched_rows, [6, 7])


if __name__ == "__main__":
    unittest.main()
