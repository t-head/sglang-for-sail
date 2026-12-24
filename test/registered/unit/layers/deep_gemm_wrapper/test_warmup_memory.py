"""CPU checks for DeepGEMM wrapper and warmup contracts."""

import unittest
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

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


class TestEinsumChannelPrecompileContracts(CustomTestCase):
    def test_einsum_channel_executor_includes_max_m_and_passes_recipe(self):
        calls = []

        def fake_fp8_einsum(expr, lhs, rhs, out, recipe=None):
            calls.append(
                (
                    expr,
                    tuple(lhs[0].shape),
                    tuple(lhs[1].shape),
                    tuple(rhs[0].shape),
                    tuple(rhs[1].shape),
                    tuple(out.shape),
                    recipe,
                )
            )

        with ExitStack() as stack:
            stack.enter_context(
                patch.object(
                    compile_utils,
                    "deep_gemm",
                    SimpleNamespace(fp8_einsum=fake_fp8_einsum),
                    create=True,
                )
            )
            for name in ("empty", "ones", "zeros"):
                factory = getattr(torch, name)
                stack.enter_context(
                    patch.object(torch, name, side_effect=_allocate_on_meta(factory))
                )
            executor = _BaseWarmupExecutor.create(
                DeepGemmKernelType.EINSUM_F8F8BF16_CHANNEL,
                max_m=16,
                n=1024,
                k=4096,
                num_groups=8,
            )
            executor.execute(1)
            executor.execute(16)
            executor.execute(17)  # exceeds max_m -> skipped

        self.assertEqual(len(calls), 2)
        self.assertEqual(
            calls[0],
            (
                "bhr,hdr->bhd",
                (1, 8, 4096),
                (1, 8, 1),
                (8, 1024, 4096),
                (8, 1024, 1),
                (1, 8, 1024),
                (1, 1, 4096),
            ),
        )
        self.assertEqual(
            calls[1],
            (
                "bhr,hdr->bhd",
                (16, 8, 4096),
                (16, 8, 1),
                (8, 1024, 4096),
                (8, 1024, 1),
                (16, 8, 1024),
                (1, 1, 4096),
            ),
        )

    def test_einsum_channel_executor_preserves_reduced_max_m_on_retry(self):
        real_empty = torch.empty
        calls = []

        def empty_fail_above_3072(size, *args, **kwargs):
            if size and size[0] > 3072:
                raise torch.OutOfMemoryError("simulated OOM")
            kwargs["device"] = "meta"
            return real_empty(size, *args, **kwargs)

        def fake_fp8_einsum(expr, lhs, rhs, out, recipe=None):
            calls.append(lhs[0].shape[0])

        with ExitStack() as stack:
            stack.enter_context(
                patch.object(
                    compile_utils,
                    "deep_gemm",
                    SimpleNamespace(fp8_einsum=fake_fp8_einsum),
                    create=True,
                )
            )
            stack.enter_context(
                patch.object(torch, "empty", side_effect=empty_fail_above_3072)
            )
            executor = _BaseWarmupExecutor.create(
                DeepGemmKernelType.EINSUM_F8F8BF16_CHANNEL,
                max_m=4096,
                n=1024,
                k=4096,
                num_groups=8,
            )
            self.assertEqual(executor.max_m, 3073)
            executor.execute(3072)
            executor.execute(3073)
            executor.execute(4096)

        self.assertEqual(calls, [3072])

    def test_einsum_channel_executor_skips_cleanly_when_output_allocation_fails(self):
        """An OOM after both inputs are allocated must leave warmup disabled."""
        calls = []
        allocate = _allocate_on_meta(torch.empty)

        def fail_output(*args, **kwargs):
            if kwargs["dtype"] == torch.bfloat16:
                raise torch.OutOfMemoryError("simulated OOM")
            return allocate(*args, **kwargs)

        with ExitStack() as stack:
            stack.enter_context(
                patch.object(
                    compile_utils,
                    "deep_gemm",
                    SimpleNamespace(
                        fp8_einsum=lambda *a, **kw: calls.append(a),
                    ),
                    create=True,
                )
            )
            stack.enter_context(patch.object(torch, "empty", side_effect=fail_output))
            executor = _BaseWarmupExecutor.create(
                DeepGemmKernelType.EINSUM_F8F8BF16_CHANNEL,
                max_m=1024,
                n=1024,
                k=4096,
                num_groups=8,
            )
            self.assertEqual(executor.max_m, 0)
            executor.execute(1)
            executor.execute(1024)

        self.assertEqual(calls, [])

    def test_entrypoint_fp8_einsum_hooks_sail_channelwise_only(self):
        lhs = (
            torch.empty((4, 8, 64), dtype=torch.float8_e4m3fn),
            torch.empty((4, 8, 1), dtype=torch.float32),
        )
        rhs = (
            torch.empty((8, 32, 64), dtype=torch.float8_e4m3fn),
            torch.empty((8, 32, 1), dtype=torch.float32),
        )
        out = torch.empty((4, 8, 32), dtype=torch.bfloat16)
        kernel = Mock()
        hook = Mock(return_value=nullcontext())
        fake_deep_gemm = SimpleNamespace(fp8_einsum=kernel)

        with (
            patch.object(entrypoint, "_is_sail", True),
            patch.object(entrypoint, "ENABLE_JIT_DEEPGEMM", True),
            patch.object(entrypoint, "deep_gemm", fake_deep_gemm, create=True),
            patch.object(compile_utils, "deep_gemm_execution_hook", hook),
        ):
            entrypoint.fp8_einsum("bhr,hdr->bhd", lhs, rhs, out, recipe=(1, 1, 64))
            hook.assert_called_once_with(
                4, 32, 64, 8, DeepGemmKernelType.EINSUM_F8F8BF16_CHANNEL
            )
            kernel.assert_called_once_with(
                "bhr,hdr->bhd", lhs, rhs, out, recipe=(1, 1, 64)
            )
            hook.reset_mock()
            kernel.reset_mock()
            # Blockwise recipe must bypass the channelwise precompile hook.
            entrypoint.fp8_einsum("bhr,hdr->bhd", lhs, rhs, out, recipe=(1, 128, 128))
            hook.assert_not_called()
            kernel.assert_called_once_with(
                "bhr,hdr->bhd", lhs, rhs, out, recipe=(1, 128, 128)
            )

        hook.reset_mock()
        kernel.reset_mock()
        with (
            patch.object(entrypoint, "_is_sail", False),
            patch.object(entrypoint, "ENABLE_JIT_DEEPGEMM", True),
            patch.object(entrypoint, "deep_gemm", fake_deep_gemm, create=True),
            patch.object(compile_utils, "deep_gemm_execution_hook", hook),
        ):
            entrypoint.fp8_einsum("bhr,hdr->bhd", lhs, rhs, out, recipe=(1, 1, 64))
            hook.assert_not_called()
            kernel.assert_called_once_with(
                "bhr,hdr->bhd", lhs, rhs, out, recipe=(1, 1, 64)
            )

    def test_entrypoint_fp8_einsum_works_when_jit_disabled(self):
        lhs = (
            torch.empty((2, 4, 64), dtype=torch.float8_e4m3fn),
            torch.empty((2, 4, 1), dtype=torch.float32),
        )
        rhs = (
            torch.empty((4, 32, 64), dtype=torch.float8_e4m3fn),
            torch.empty((4, 32, 1), dtype=torch.float32),
        )
        out = torch.empty((2, 4, 32), dtype=torch.bfloat16)
        raw_kernel = Mock()
        hook = Mock(return_value=nullcontext())

        with (
            patch.object(entrypoint, "_is_sail", True),
            patch.object(entrypoint, "ENABLE_JIT_DEEPGEMM", False),
            patch.object(compile_utils, "deep_gemm_execution_hook", hook),
            patch.dict(
                "sys.modules", {"deep_gemm": SimpleNamespace(fp8_einsum=raw_kernel)}
            ),
        ):
            entrypoint.fp8_einsum("bhr,hdr->bhd", lhs, rhs, out, recipe=(1, 1, 64))

        hook.assert_not_called()
        raw_kernel.assert_called_once_with(
            "bhr,hdr->bhd", lhs, rhs, out, recipe=(1, 1, 64)
        )

    def test_precompile_capture_skip_reuse_and_group_key_isolation(self):
        compiled = []

        def fake_compile(kernel_type, n, k, num_groups, m_list, **kwargs):
            compiled.append((kernel_type, n, k, num_groups, tuple(m_list)))

        with (
            patch.object(compile_utils, "_ENABLE_JIT_DEEPGEMM_PRECOMPILE", True),
            patch.object(compile_utils, "_DO_COMPILE_ALL", True),
            patch.object(compile_utils, "_IN_PRECOMPILE_STAGE", True),
            patch.object(compile_utils, "_BUILTIN_M_LIST", [1, 8]),
            patch.object(compile_utils, "_INITIALIZATION_DICT", {}),
            patch.object(
                compile_utils, "_local_rank_compile_lock", return_value=nullcontext()
            ),
            patch.object(
                compile_utils,
                "_compile_deep_gemm_one_type_all",
                side_effect=fake_compile,
            ),
        ):
            # During CUDA graph capture: skip without marking key initialized.
            with patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=True
            ):
                compile_utils._maybe_compile_deep_gemm_one_type_all(
                    DeepGemmKernelType.EINSUM_F8F8BF16_CHANNEL, 1024, 4096, 8
                )
            self.assertEqual(compiled, [])
            self.assertEqual(compile_utils._INITIALIZATION_DICT, {})

            # First eager call compiles once; repeat reuses key; G=1 has distinct key.
            with patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=False
            ):
                compile_utils._maybe_compile_deep_gemm_one_type_all(
                    DeepGemmKernelType.EINSUM_F8F8BF16_CHANNEL, 1024, 4096, 8
                )
                compile_utils._maybe_compile_deep_gemm_one_type_all(
                    DeepGemmKernelType.EINSUM_F8F8BF16_CHANNEL, 1024, 4096, 8
                )
                compile_utils._maybe_compile_deep_gemm_one_type_all(
                    DeepGemmKernelType.EINSUM_F8F8BF16_CHANNEL, 1024, 4096, 1
                )

        self.assertEqual(
            compiled,
            [
                (DeepGemmKernelType.EINSUM_F8F8BF16_CHANNEL, 1024, 4096, 8, (1, 8)),
                (DeepGemmKernelType.EINSUM_F8F8BF16_CHANNEL, 1024, 4096, 1, (1, 8)),
            ],
        )

    def test_memory_budget_truncation_includes_reduced_max_m(self):
        executed = []
        mode = [0]

        def fake_fp8_einsum(expr, lhs, rhs, out, recipe=None):
            executed.append(lhs[0].shape[0])

        with (
            patch.object(
                compile_utils,
                "deep_gemm",
                SimpleNamespace(
                    fp8_einsum=fake_fp8_einsum,
                    get_compile_mode=lambda: mode[0],
                    set_compile_mode=lambda val: mode.__setitem__(0, val),
                ),
                create=True,
            ),
            patch.object(compile_utils, "disable_symmetric_memory_context"),
            patch.object(compile_utils, "restore_symmetric_memory_context"),
            patch.object(compile_utils, "get_available_gpu_memory", return_value=0.2),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(torch.cuda, "current_stream"),
            patch.object(torch.cuda, "empty_cache"),
            patch.object(torch, "empty", side_effect=_allocate_on_meta(torch.empty)),
        ):
            compile_utils._compile_deep_gemm_one_type_all(
                DeepGemmKernelType.EINSUM_F8F8BF16_CHANNEL,
                n=1024,
                k=4096,
                num_groups=8,
                m_list=[1, 2048, 4096],
            )
        self.assertEqual(executed, [1, 2048])
        self.assertEqual(mode[0], 0)

    def test_compile_all_restores_compile_mode_on_exception(self):
        mode = [0]

        def get_mode():
            return mode[0]

        def set_mode(val):
            mode[0] = val

        def failing_exec(executor, m):
            self.assertEqual(mode[0], 1)
            raise RuntimeError("boom")

        executor_type = compile_utils._EinsumWarmupExecutor_channel
        with (
            patch.object(executor_type, "execute", failing_exec),
            patch.object(
                compile_utils,
                "deep_gemm",
                SimpleNamespace(get_compile_mode=get_mode, set_compile_mode=set_mode),
                create=True,
            ),
            patch.object(compile_utils, "disable_symmetric_memory_context"),
            patch.object(compile_utils, "restore_symmetric_memory_context"),
            patch.object(compile_utils, "get_available_gpu_memory", return_value=16.0),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(torch.cuda, "current_stream"),
            patch.object(torch.cuda, "empty_cache"),
            patch.object(torch, "empty", side_effect=_allocate_on_meta(torch.empty)),
        ):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                compile_utils._compile_deep_gemm_one_type_all(
                    DeepGemmKernelType.EINSUM_F8F8BF16_CHANNEL,
                    n=1024,
                    k=4096,
                    num_groups=8,
                    m_list=[1, 8],
                )
        self.assertEqual(mode[0], 0)

    def test_compile_all_skips_einsum_when_compile_mode_api_missing(self):
        with (
            patch.object(
                compile_utils,
                "deep_gemm",
                SimpleNamespace(fp8_einsum=Mock()),
                create=True,
            ),
            patch.object(compile_utils, "disable_symmetric_memory_context"),
            patch.object(compile_utils, "restore_symmetric_memory_context") as restore,
            patch.object(compile_utils, "get_available_gpu_memory", return_value=16.0),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(_BaseWarmupExecutor, "create") as create_exec,
        ):
            compile_utils._compile_deep_gemm_one_type_all(
                DeepGemmKernelType.EINSUM_F8F8BF16_CHANNEL,
                n=1024,
                k=4096,
                num_groups=8,
                m_list=[1, 8],
            )
        create_exec.assert_not_called()
        restore.assert_called_once()


if __name__ == "__main__":
    unittest.main()
