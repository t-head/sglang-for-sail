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

    def test_fused_grouped_warmup_propagates_topk(self):
        """Fused MoE warmup must pass runtime top_k so moe_align_single_block<TOP_K> compiles."""
        m, n, k, num_groups, top_k = 4, 192, 256, 16, 8
        align_shapes = []
        out_shapes = []

        def fake_align(lhs, rhs, topk_ids, **kwargs):
            align_shapes.append(tuple(topk_ids.shape))
            return ((), None, None, None, None, None, None)

        def fake_gemm(*args, **kwargs):
            out_shapes.append(tuple(args[2].shape))

        native = SimpleNamespace(
            preprocess_mxfp4_scales=lambda scales: scales.clone(),
            moe_align_block_size=fake_align,
            m_grouped_gemm_fp4_fp4_bf16_nt_fused=fake_gemm,
            m_grouped_gemm_fp8_fp8_bf16_nt_fused=fake_gemm,
            m_grouped_gemm_int8_int8_bf16_nt_fused=fake_gemm,
            m_grouped_gemm_bf16_bf16_bf16_nt_fused=fake_gemm,
            m_grouped_gemm_w4a16_fused=fake_gemm,
        )
        fused_kernels = (
            DeepGemmKernelType.GROUPED_GEMM_NT_F4F4BF16_FUSED,
            DeepGemmKernelType.GROUPED_GEMM_NT_F8F8BF16_FUSED,
            DeepGemmKernelType.GROUPED_GEMM_NT_F8F8BF16_FUSED_CHANNEL,
            DeepGemmKernelType.GROUPED_GEMM_NT_I8I8BF16_FUSED,
            DeepGemmKernelType.GROUPED_GEMM_NT_BF16_FUSED,
            DeepGemmKernelType.GROUPED_GEMM_NT_BF16I4BF16_FUSED,
            DeepGemmKernelType.GROUPED_GEMM_NT_BF16I4BF16_MMA_FUSED,
            DeepGemmKernelType.GROUPED_GEMM_NT_BF16I4BF16_VALU_FUSED,
        )
        with ExitStack() as stack:
            stack.enter_context(
                patch.object(compile_utils, "deep_gemm", native, create=True)
            )
            for name in ("empty", "ones", "zeros", "full", "randint"):
                factory = getattr(torch, name)
                stack.enter_context(
                    patch.object(
                        torch, name, side_effect=_allocate_on_meta(factory)
                    )
                )
            for kernel_type in fused_kernels:
                align_shapes.clear()
                out_shapes.clear()
                executor = _BaseWarmupExecutor.create(
                    kernel_type,
                    max_m=16,
                    n=n,
                    k=k,
                    num_groups=num_groups,
                    top_k=top_k,
                )
                budget_gib = _BaseWarmupExecutor.get_memory_requirement(
                    kernel_type,
                    max_m=16,
                    n=n,
                    k=k,
                    num_groups=num_groups,
                    top_k=top_k,
                )
                allocated_bytes = _storage_bytes(
                    *(
                        t
                        for t in vars(executor).values()
                        if isinstance(t, torch.Tensor)
                    )
                )
                self.assertGreaterEqual(budget_gib * (1 << 30), allocated_bytes)
                executor.execute(m)
                self.assertEqual(align_shapes, [(m, top_k)])
                self.assertEqual(out_shapes, [(m * top_k, n)])

        # Entrypoint must infer top_k from out.shape[0] // m and pass it to the hook.
        seen_kwargs = []

        def capture_hook(*args, **kwargs):
            seen_kwargs.append(kwargs)
            return nullcontext()

        with (
            patch.object(entrypoint, "_is_sail", True),
            patch.object(entrypoint, "deep_gemm", native, create=True),
            patch.object(
                compile_utils, "deep_gemm_execution_hook", side_effect=capture_hook
            ),
        ):
            lhs_fp4 = (
                torch.empty((m, k // 2), dtype=torch.uint8, device="meta"),
                torch.empty((m, k // 32), dtype=torch.uint16, device="meta"),
            )
            rhs_fp4 = (
                torch.empty((num_groups, n, k // 2), dtype=torch.uint8, device="meta"),
                torch.empty((num_groups, n, k // 32), dtype=torch.uint8, device="meta"),
            )
            out_fp4 = torch.empty((m * top_k, n), dtype=torch.bfloat16, device="meta")
            entrypoint.grouped_gemm_nt_f4f4bf16_fused(
                lhs_fp4, rhs_fp4, out_fp4, None, None, None, None, ()
            )
        self.assertEqual(seen_kwargs, [{"top_k": top_k}])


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


if __name__ == "__main__":
    unittest.main()
