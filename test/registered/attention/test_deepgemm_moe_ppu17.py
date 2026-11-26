"""PPU1.7 FP8/FP4 dual-fused MoE correctness and graph regression.

Run in the PPU1.7 SGLang environment:
    python test/srt/test_deepgemm_moe_ppu17.py
    python test/srt/test_deepgemm_moe_ppu17.py --dtype fp8 --m 1 129
    python test/srt/test_deepgemm_moe_ppu17.py --dtype fp4 --tp-fused-env 1
    python test/srt/test_deepgemm_moe_ppu17.py --dtype masked
    CUDA_VISIBLE_DEVICES=0,1 python test/srt/test_deepgemm_moe_ppu17.py --dtype fp4_deepep
    CUDA_VISIBLE_DEVICES=0,1 python test/srt/test_deepgemm_moe_ppu17.py --dtype fp4_native_ep

Single-rank FP8/FP4 cases exercise FusedMoE -> dispatcher -> MoeRunner -> DeepGemm -> combine
(TP=EP=1), including quantization weight postprocessing. FP8 uses SGLang's
Triton GEMM1 with independent FP32 activation/quantization and down GEMM,
while retaining the drift bound against the legacy Triton MoE. FP4 uses
independently unpacked E2M1/E8M0 reference
GEMMs and the existing activation quantization helpers. Its fixed case matrix
covers bias, activation variants, invalid routes and different topk values.
FP4 dual-fused uses DeepGEMM dense activation with K-major packed scales for
plain SiLU/clamp; its special activations retain SGLang implementations.
FP4 and FP8 TP use dual-fused GEMMs and DeepGEMM activation. Runner-core cases
exercise masked W4A8/MXFP8, W4A4/MXFP4 and FP8 block without DeepEP communication.

Each dtype and TP_FUSED setting runs in a fresh process. Dual fused must
align once, reuse BM/metadata, and replay graphs correctly for either value
of the legacy TP_FUSED switch. W4A4 masked is reserved for EP dispatch;
runner-core masked tests do not validate distributed communication.
Native EP cases use two ranks with sharded experts, global-to-local routing,
output reduction and graph replay; both GEMMs must remain fused.
DeepEP LL cases run actual two-rank dispatch/combine with native SM90 INT32
scales and two masked GEMMs. They require a DeepEP build with the SM90 layout.
Only scheduler bookkeeping is stubbed in the isolated layer test.
Kernel JIT stays enabled; only the offline precompile sweep is disabled.
Framework import errors and missing PPU1.7 APIs are errors, never skips.
The precompile sweep remains in test_deepgemm_warmup_ppu17.py.
"""

import argparse
import contextlib
import functools
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

NUM_EXPERTS = 256
HIDDEN_SIZE = 6144
INTERMEDIATE_SIZE = 128
TOP_K = 8
BLOCK_SIZE = 128
DEFAULT_M = (1, 4, 32, 127, 128, 129, 256, 1024)
# Retain the existing integration test's pointwise FP8 tolerance, with an
# additional relative L2 bound so a large absolute tolerance cannot hide drift.
RTOL, ATOL, MAX_REL_L2 = 0.2, 1.0, 0.05
FUSED_API = "m_grouped_fp8_fp4_gemm_nt_fused"


def positive_int(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--dtype",
        choices=("fp8", "fp4", "fp4_native_ep", "fp4_deepep", "masked", "both"),
        default="both",
    )
    parser.add_argument(
        "--tp-fused-env",
        choices=("both", "0", "1"),
        default="both",
        help="Legacy PPU1.5 switch; PPU1.7 must use dual fused for either value",
    )
    parser.add_argument(
        "--m",
        nargs="+",
        type=positive_int,
        default=list(DEFAULT_M),
        help="FP8 token counts; FP4 uses its fixed matrix",
    )
    parser.add_argument(
        "--routing",
        choices=("both", "random", "hot"),
        default="both",
        help="FP8 routing; FP4 uses its fixed matrix",
    )
    parser.add_argument(
        "--repeats", type=positive_int, default=2, help="FP8 repeats per case"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--worker", choices=("0", "1"), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker is not None and args.dtype == "both":
        parser.error("--worker requires a single --dtype")
    return args


OPTIONS = parse_args([])


def run_setting(check, dtype, value):
    """Keep import-time environment settings isolated, including under discovery."""
    command = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--dtype",
        dtype,
        "--worker",
        value,
        "--m",
        *map(str, OPTIONS.m),
        "--routing",
        OPTIONS.routing,
        "--repeats",
        str(OPTIONS.repeats),
        "--seed",
        str(OPTIONS.seed),
    ]
    if dtype in ("fp4_native_ep", "fp4_deepep"):
        command = [
            sys.executable,
            "-u",
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nnodes=1",
            "--nproc-per-node=2",
            "--",
            *command[2:],
        ]
    result = subprocess.run(command, check=False)
    check.assertEqual(
        result.returncode,
        0,
        f"dtype={dtype} env={value} worker failed; see traceback above",
    )


class TestDeepGemmMoePpu17Fp8(unittest.TestCase):
    def test_env_0(self):
        run_setting(self, "fp8", "0")

    def test_env_1(self):
        run_setting(self, "fp8", "1")


class TestDeepGemmMoePpu17Fp4(unittest.TestCase):
    def test_env_0(self):
        run_setting(self, "fp4", "0")

    def test_env_1(self):
        run_setting(self, "fp4", "1")


class TestDeepGemmMoePpu17Fp4NativeEp(unittest.TestCase):
    def test_env_0(self):
        run_setting(self, "fp4_native_ep", "0")

    def test_env_1(self):
        run_setting(self, "fp4_native_ep", "1")


class TestDeepGemmMoePpu17Fp4DeepEp(unittest.TestCase):
    def test_env_0(self):
        run_setting(self, "fp4_deepep", "0")

    def test_env_1(self):
        run_setting(self, "fp4_deepep", "1")


class TestDeepGemmMoePpu17MaskedActivation(unittest.TestCase):
    def test_env_0(self):
        run_setting(self, "masked", "0")

    def test_env_1(self):
        run_setting(self, "masked", "1")


def configure_worker(args):
    os.environ["SGLANG_ENABLE_JIT_DEEPGEMM"] = "1"
    os.environ["SGLANG_JIT_DEEPGEMM_PRECOMPILE"] = "0"
    os.environ["SGLANG_PROFILE_NVTX"] = "0"
    os.environ["SGLANG_SAIL_DEEPGEMM_MOE_TP_FUSED"] = args.worker
    os.environ["SGLANG_CI_DISABLE_MOE_FUSED_FUNC"] = "0"
    if args.dtype == "fp4_deepep":
        os.environ["SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK"] = "256"
    # Select W4A4 even when the parent shell enables another FP4 backend.
    os.environ["SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16"] = "0"
    os.environ["SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16_MMA"] = "0"
    print(f"BEGIN dtype={args.dtype} tp_fused_env={args.worker}", flush=True)


def check_device(torch, check, deep_gemm, sglang):
    from sglang.srt.utils import is_sail

    check.assertTrue(torch.cuda.is_available(), "A PPU1.7 device is required")
    check.assertTrue(is_sail(), "This test requires the PPU backend")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    capability = torch.cuda.get_device_capability()
    check.assertEqual(capability[0] * 10 + capability[1], 90)
    for name in (
        FUSED_API,
        "moe_align_block_size",
        "silu_and_mul_post_quant_fp8",
        "silu_and_mul_post_quant_mxfp4",
        "silu_and_mul_masked_post_quant_fp8",
        "silu_and_mul_masked_post_quant_mxfp4",
        "silu_and_mul_masked_post_quant_mxfp8",
    ):
        check.assertTrue(callable(getattr(deep_gemm, name, None)), f"Missing {name}")
    print(
        f"torch={torch.__version__} device={torch.cuda.get_device_name()} "
        f"sm={capability} sglang={sglang.__file__} deep_gemm={deep_gemm.__file__}",
        flush=True,
    )


def run_worker(args):
    import deep_gemm
    import torch

    import sglang
    from sglang.srt.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )

    # Preserve the framework's import order, including its backend registration.
    from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_moe
    from sglang.srt.layers.moe.topk import (
        StandardTopKOutput,
        TopKConfig,
        select_experts,
    )
    from sglang.srt.layers.moe.utils import initialize_moe_config
    from sglang.srt.layers.quantization.fp8 import Fp8Config
    from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config
    from sglang.srt.runtime_context import publish
    from sglang.srt.server_args import ServerArgs

    check = unittest.TestCase()
    check_device(torch, check, deep_gemm, sglang)

    distributed_ep = args.dtype in ("fp4_native_ep", "fp4_deepep")
    world_size = int(os.environ["WORLD_SIZE"]) if distributed_ep else 1
    rank = int(os.environ["RANK"]) if distributed_ep else 0
    local_rank = int(os.environ["LOCAL_RANK"]) if distributed_ep else 0
    if distributed_ep:
        check.assertEqual(world_size, 2)
        check.assertGreaterEqual(torch.cuda.device_count(), world_size)
    server_args = ServerArgs(
        model_path="dummy",
        moe_runner_backend="deep_gemm",
        moe_a2a_backend="deepep" if args.dtype == "fp4_deepep" else "none",
        deepep_mode="low_latency",
        tp_size=world_size,
        ep_size=world_size,
    )
    publish(server_args, role="scheduler")
    initialize_moe_config(server_args)

    # A file rendezvous avoids the bind/close race of selecting an unused port.
    with (
        tempfile.TemporaryDirectory(prefix="ppu17-moe-") as rendezvous,
        contextlib.ExitStack() as buffer_lifecycle,
    ):
        try:
            init_distributed_environment(
                world_size=world_size,
                rank=rank,
                local_rank=local_rank,
                backend="nccl",
                timeout=120,
                distributed_init_method=(
                    "env://" if distributed_ep else Path(rendezvous, "store").as_uri()
                ),
            )
            initialize_model_parallel(
                tensor_model_parallel_size=world_size,
                pipeline_model_parallel_size=1,
                expert_model_parallel_size=world_size,
                moe_data_model_parallel_size=1,
            )
            if args.dtype == "fp4_deepep":
                buffer_lifecycle.enter_context(explicit_deepep_buffer_lifecycle(torch))
                check_deepep_layout_selection(check)
                from types import SimpleNamespace

                from sglang.srt.eplb.expert_location_updater import (
                    set_global_expert_location_updater,
                )

                set_global_expert_location_updater(
                    SimpleNamespace(set_cpu_stage=lambda: None)
                )
            with torch.inference_mode():
                if args.dtype == "fp8":
                    run_fp8_cases(
                        args,
                        torch,
                        check,
                        FusedMoE,
                        Fp8Config,
                        MoeRunnerConfig,
                        fused_moe,
                        TopKConfig,
                        select_experts,
                        deep_gemm,
                    )
                elif args.dtype == "masked":
                    torch.manual_seed(args.seed)
                    run_masked_activation_cases(torch, check, deep_gemm)
                else:
                    run_fp4_cases(
                        args,
                        torch,
                        check,
                        FusedMoE,
                        Mxfp4Config,
                        StandardTopKOutput,
                        deep_gemm,
                    )

        finally:
            # DeepEP destroy performs collective sailSHMEM cleanup. Keep its
            # process groups alive until every explicitly owned buffer exits.
            try:
                buffer_lifecycle.close()
            finally:
                try:
                    destroy_model_parallel()
                finally:
                    destroy_distributed_environment()


@contextlib.contextmanager
def explicit_deepep_buffer_lifecycle(torch):
    from sglang.srt.layers.moe.token_dispatcher import deepep as dispatcher_module

    original_buffer = dispatcher_module.Buffer
    buffers = []

    class ExplicitDestroyBuffer(original_buffer):
        # Inherit the real class so its static size/config helpers remain real.
        def __init__(self, *args, **kwargs):
            kwargs["explicitly_destroy"] = True
            super().__init__(*args, **kwargs)
            buffers.append(self)

    with patch.object(dispatcher_module, "Buffer", ExplicitDestroyBuffer):
        try:
            yield
        finally:
            for buffer in reversed(buffers):
                torch.cuda.synchronize()
                torch.distributed.barrier(group=buffer.group)
                print(
                    f"BEGIN explicit DeepEP buffer.destroy rank={torch.distributed.get_rank()}",
                    flush=True,
                )
                buffer.destroy()
                state = dispatcher_module.DeepEPBuffer._state()
                if state.buffer is buffer:
                    state.buffer = None
                print(
                    f"PASS explicit DeepEP buffer.destroy rank={torch.distributed.get_rank()}",
                    flush=True,
                )


def fill_blockwise_weight(torch, weight, scale):
    """Populate existing parameters without losing framework metadata."""
    experts, n, k = weight.shape
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    # Bound temporary FP32 storage instead of materializing all experts in FP32.
    for start in range(0, experts, 8):
        stop = min(start + 8, experts)
        source = (
            torch.empty(
                (stop - start, n, k), dtype=torch.bfloat16, device=weight.device
            )
            .normal_(std=0.2)
            .float()
        )
        blocks = source.reshape(
            stop - start, n // BLOCK_SIZE, BLOCK_SIZE, k // BLOCK_SIZE, BLOCK_SIZE
        )
        scales = blocks.abs().amax(dim=(2, 4), keepdim=True).clamp_min(1e-12) / fp8_max
        quantized = (blocks / scales).clamp(-fp8_max, fp8_max).to(weight.dtype)
        weight[start:stop].copy_(quantized.reshape(stop - start, n, k))
        scale[start:stop].copy_(scales.squeeze(4).squeeze(2))


@contextlib.contextmanager
def trace_gemms(torch, check, deep_gemm, dtype, topk, biases, activation_outputs=None):
    """Observe the real APIs: one align, two fused GEMMs, shared BM/metadata."""
    calls, align_results = [], []
    original_align = deep_gemm.moe_align_block_size
    original_fused = getattr(deep_gemm, FUSED_API)
    operand_dtype = torch.int8 if dtype == "fp4" else torch.float8_e4m3fn

    def traced_align(*args, **kwargs):
        check.assertEqual(len(calls), 0, "Align must precede GEMM1")
        check.assertEqual(args[0].dtype, operand_dtype)
        check.assertEqual(args[1].dtype, operand_dtype)
        result = original_align(*args, **kwargs)
        align_results.append(result)
        return result

    @functools.wraps(original_fused)
    def traced_fused(lhs, rhs, out, sorted_ids, layout, blocks, **kwargs):
        check.assertEqual(lhs[0].dtype, operand_dtype)
        check.assertEqual(rhs[0].dtype, operand_dtype)
        if dtype == "fp4":
            check.assertEqual(rhs[1].dtype, torch.int32)
            check.assertEqual(lhs[1].dtype, torch.int32)
            check.assertTrue(lhs[1].is_contiguous())
            check.assertEqual(
                tuple(lhs[1].shape),
                (lhs[0].shape[0], (lhs[0].shape[1] * 2 + 127) // 128),
            )
            if calls and activation_outputs is not None:
                check.assertEqual(len(activation_outputs), 1)
                check.assertEqual(
                    lhs[1].data_ptr(),
                    activation_outputs[0][1].data_ptr(),
                    "GEMM2 must consume DeepGEMM K-major scales directly",
                )
            check.assertEqual(kwargs["recipe_a"], (1, 32))
            check.assertEqual(kwargs["recipe_b"], (1, 32))
        else:
            check.assertEqual(rhs[1].dtype, torch.float32)
            check.assertEqual(lhs[1].dtype, torch.float32)
            check.assertIs(kwargs.get("disable_ue8m0_cast"), True)
        expected_bias = biases[0 if not calls else 1]
        actual_bias = kwargs.get("bias")
        if expected_bias is None:
            check.assertIsNone(actual_bias)
        else:
            check.assertIsNotNone(actual_bias, "Bias must be fused into GEMM")
            check.assertEqual(actual_bias.data_ptr(), expected_bias.data_ptr())
        check.assertEqual(kwargs["topk"], topk if not calls else 1)
        check.assertEqual(out.shape[0], lhs[0].shape[0] * kwargs["topk"])
        check.assertEqual(len(align_results), 1, "Exactly one align per forward")
        block_m, expected_layout, expected_ids, expected_blocks = align_results[0]
        check.assertIsInstance(block_m, int)
        check.assertEqual(kwargs["block_m"], block_m)
        for actual, expected in zip(
            (sorted_ids, layout, blocks),
            (expected_ids, expected_layout, expected_blocks),
        ):
            check.assertEqual(
                actual.data_ptr(),
                expected.data_ptr(),
                "Routing metadata must be reused",
            )
        calls.append((FUSED_API, tuple(rhs[0].shape)))
        return original_fused(lhs, rhs, out, sorted_ids, layout, blocks, **kwargs)

    with (
        patch.object(deep_gemm, FUSED_API, traced_fused),
        patch.object(deep_gemm, "moe_align_block_size", traced_align),
    ):
        yield calls
    check.assertEqual(len(align_results), 1, "Exactly one align per forward")
    check.assertEqual(len(calls), 2, "Both GEMMs must use fused")


def check_runner(check, layer):
    check.assertTrue(layer.runner.runner_backend.is_deep_gemm())
    check.assertIsNotNone(
        layer.runner.fused_func, "PPU fused MoE function not registered"
    )
    check.assertEqual(
        layer.runner.fused_func.__module__,
        "sglang.srt.layers.moe.moe_runner.ppu_deepgemm_moe",
    )


@contextlib.contextmanager
def trace_moe(
    torch, check, deep_gemm, layer, dtype, topk, expect_deepgemm_activation=True
):
    api = {
        "fp8": "silu_and_mul_post_quant_fp8",
        "fp4": "silu_and_mul_post_quant_mxfp4",
    }[dtype]
    biases = (
        (layer.w13_weight_bias, layer.w2_weight_bias)
        if layer.with_bias
        else (None, None)
    )
    activation_outputs = []
    original_activation = getattr(deep_gemm, api)

    def traced_activation(*args, **kwargs):
        if dtype == "fp4":
            check.assertIs(kwargs.get("use_k_major_sf"), True)
        result = original_activation(*args, **kwargs)
        activation_outputs.append(result)
        return result

    activation_trace = patch.object(deep_gemm, api, side_effect=traced_activation)
    gemm_trace = trace_gemms(
        torch,
        check,
        deep_gemm,
        dtype,
        topk,
        biases,
        activation_outputs if dtype == "fp4" and expect_deepgemm_activation else None,
    )
    with (
        patch.object(
            layer.dispatcher, "dispatch", wraps=layer.dispatcher.dispatch
        ) as dispatch,
        patch.object(layer.runner, "run", wraps=layer.runner.run) as runner,
        patch.object(
            layer.dispatcher, "combine", wraps=layer.dispatcher.combine
        ) as combine,
        gemm_trace as calls,
        activation_trace as activation,
    ):
        yield calls
    dispatch.assert_called_once()
    runner.assert_called_once()
    combine.assert_called_once()
    if expect_deepgemm_activation:
        activation.assert_called_once()
    else:
        activation.assert_not_called()


@contextlib.contextmanager
def trace_native_ep(torch, check, deep_gemm, layer, topk, expected_ids):
    import sglang.srt.layers.moe.fused_moe_triton.layer as layer_module

    received = []
    original_dispatch = layer.dispatcher.dispatch

    def dispatch(*args, **kwargs):
        result = original_dispatch(*args, **kwargs)
        received.append(result)
        return result

    with (
        patch.object(layer.dispatcher, "dispatch", side_effect=dispatch),
        patch.object(
            layer_module,
            "tensor_model_parallel_all_reduce",
            wraps=layer_module.tensor_model_parallel_all_reduce,
        ) as reduction,
        patch.object(
            deep_gemm,
            "m_grouped_fp8_fp4_gemm_nt_masked",
            side_effect=AssertionError("Native EP W4A4 must use fused GEMMs"),
        ),
        trace_moe(torch, check, deep_gemm, layer, "fp4", topk) as calls,
    ):
        yield calls
    reduction.assert_called_once()
    check.assertEqual(len(received), 1)
    check.assertIsNone(received[0].hidden_states_scale)
    torch.testing.assert_close(received[0].topk_output.topk_ids, expected_ids)


def check_deepep_layout_selection(check):
    from sglang.srt.layers.moe.token_dispatcher import deepep as dispatcher_module

    impl = dispatcher_module._DeepEPDispatcherImplLowLatency.__new__(
        dispatcher_module._DeepEPDispatcherImplLowLatency
    )
    impl.use_fp8 = impl.use_int8 = impl.use_nvfp4 = False
    impl.use_mxfp4 = True
    impl.quant_config = {}
    impl.return_recv_hook = False
    impl.num_max_dispatch_tokens_per_rank = 256
    impl.num_experts = 8
    buffer = Mock()
    buffer.low_latency_dispatch.return_value = (None, None, None, None, None)
    with (
        patch.object(impl, "_get_buffer", return_value=buffer),
        patch.object(dispatcher_module, "_deepep_precompile_tp_barrier"),
    ):
        for sm, expected in ((89, False), (90, True)):
            with patch.object(dispatcher_module, "get_device_sm", return_value=sm):
                impl._dispatch_core(None, None, None, quant_size=32)
            check.assertIs(
                buffer.low_latency_dispatch.call_args.kwargs["mxfp4_scale_row_major"],
                expected,
            )
    print("PASS DeepEP MXFP4 dispatch option: SM89 legacy / SM90 native", flush=True)


@contextlib.contextmanager
def trace_deepep_mxfp4(torch, check, deep_gemm, layer):
    import deep_ep

    calls, received, activations, combines = [], [], [], []
    dispatch_layouts = []
    original_dispatch = layer.dispatcher.dispatch
    original_ll = deep_ep.Buffer.low_latency_dispatch
    original_combine = deep_ep.Buffer.low_latency_combine
    original_gemm = deep_gemm.m_grouped_fp8_fp4_gemm_nt_masked
    original_activation = deep_gemm.silu_and_mul_masked_post_quant_mxfp4

    def dispatch(*args, **kwargs):
        result = original_dispatch(*args, **kwargs)
        received.append(result)
        # The runner disposes dispatch inputs after GEMM1. Snapshot metadata
        # before their tensor storage/shape is released.
        dispatch_layouts.append(
            (
                tuple(result.hidden_states.shape),
                tuple(result.hidden_states_scale.shape),
                result.hidden_states_scale.dtype,
                result.hidden_states_scale.is_contiguous(),
            )
        )
        return result

    def low_latency(buffer, *args, **kwargs):
        check.assertIs(kwargs["use_mxfp4"], True)
        check.assertIs(kwargs["mxfp4_scale_row_major"], True)
        check.assertEqual(kwargs["quant_size"], 32)
        return original_ll(buffer, *args, **kwargs)

    def combine(buffer, *args, **kwargs):
        combines.append(True)
        return original_combine(buffer, *args, **kwargs)

    def gemm(lhs, rhs, out, *args, **kwargs):
        check.assertEqual(lhs[0].dtype, torch.int8)
        check.assertEqual(lhs[1].dtype, torch.int32)
        check.assertEqual(rhs[1].dtype, torch.int32)
        expected_scale = (
            received[0].hidden_states_scale if not calls else activations[0][1]
        )
        check.assertEqual(lhs[1].data_ptr(), expected_scale.data_ptr())
        check.assertEqual(kwargs["recipe_a"], (1, 32))
        check.assertEqual(kwargs["recipe_b"], (1, 32))
        calls.append(("m_grouped_fp8_fp4_gemm_nt_masked", tuple(rhs[0].shape)))
        return original_gemm(lhs, rhs, out, *args, **kwargs)

    def activation(*args, **kwargs):
        result = original_activation(*args, **kwargs)
        activations.append(result)
        return result

    with (
        patch.object(layer.dispatcher, "dispatch", side_effect=dispatch),
        patch.object(deep_ep.Buffer, "low_latency_dispatch", low_latency),
        patch.object(deep_ep.Buffer, "low_latency_combine", combine),
        patch.object(deep_gemm, "m_grouped_fp8_fp4_gemm_nt_masked", gemm),
        patch.object(deep_gemm, "silu_and_mul_masked_post_quant_mxfp4", activation),
        patch.object(
            deep_gemm,
            "transform_sf_into_required_layout",
            side_effect=AssertionError("DeepEP native SFA must not be repacked"),
        ),
        patch.object(
            deep_gemm,
            FUSED_API,
            side_effect=AssertionError("DeepEP LL must use masked GEMMs"),
        ),
    ):
        yield calls
    check.assertEqual(len(received), 1)
    check.assertEqual(len(calls), 2)
    check.assertEqual(len(activations), 1)
    check.assertEqual(len(combines), 1)
    data_shape, scale_shape, scale_dtype, scale_contiguous = dispatch_layouts[0]
    check.assertEqual(scale_dtype, torch.int32)
    check.assertTrue(scale_contiguous)
    check.assertEqual(
        scale_shape,
        (
            data_shape[0],
            (data_shape[1] + 127) // 128 * 128,
            data_shape[2] * 2 // 128,
        ),
    )


def check_graph_replay(torch, run, output, trace, *, rtol=0, atol=0, collective=False):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    if collective:
        from sglang.srt.distributed.parallel_state import graph_capture

        capture_context = graph_capture(stream=stream)
    else:
        capture_context = contextlib.nullcontext()
    # Captured dispatch outputs become valid only after graph replay.
    with trace() as calls:
        with capture_context, torch.cuda.graph(graph, stream=stream):
            captured = run()
        for _ in range(2):
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(captured, output, rtol=rtol, atol=atol)
    return calls


def run_fp8_cases(
    args,
    torch,
    check,
    FusedMoE,
    Fp8Config,
    MoeRunnerConfig,
    fused_moe,
    TopKConfig,
    select_experts,
    deep_gemm,
):
    torch.manual_seed(args.seed)
    quant_config = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        weight_block_size=[BLOCK_SIZE, BLOCK_SIZE],
        activation_scheme="dynamic",
        ignored_layers=[],
        use_mxfp8=False,
    )
    with torch.device("cuda"):
        layer = FusedMoE(
            NUM_EXPERTS,
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
            0,
            top_k=TOP_K,
            params_dtype=torch.bfloat16,
            quant_config=quant_config,
            activation="silu",
            routed_scaling_factor=1.0,
        ).eval()
    for weight_name, scale_name in (
        ("w13_weight", "w13_weight_scale_inv"),
        ("w2_weight", "w2_weight_scale_inv"),
    ):
        fill_blockwise_weight(
            torch, getattr(layer, weight_name), getattr(layer, scale_name)
        )

    # Keep reference inputs independent of model-loader postprocessing.
    w1, w2, s1, s2 = [
        tensor.detach().clone()
        for tensor in (
            layer.w13_weight,
            layer.w2_weight,
            layer.w13_weight_scale_inv,
            layer.w2_weight_scale_inv,
        )
    ]
    layer.quant_method.process_weights_after_loading(layer)
    check_runner(check, layer)

    reference_config = MoeRunnerConfig(inplace=True, routed_scaling_factor=1.0)
    expected_calls = [
        (
            FUSED_API,
            (NUM_EXPERTS, 2 * INTERMEDIATE_SIZE, HIDDEN_SIZE),
        ),
        (FUSED_API, (NUM_EXPERTS, HIDDEN_SIZE, INTERMEDIATE_SIZE)),
    ]
    routing_modes = ("random", "hot") if args.routing == "both" else (args.routing,)
    checked = 0
    for routing in routing_modes:
        for m in args.m:
            # Both workers receive identical weights, activations and routing.
            torch.manual_seed(args.seed + m + (10000 if routing == "hot" else 0))
            hidden = torch.empty((m, HIDDEN_SIZE), device="cuda", dtype=torch.bfloat16)
            hidden.normal_(std=0.2)
            scores = torch.randn((m, NUM_EXPERTS), device="cuda", dtype=torch.float32)
            if routing == "hot":
                # Exactly TOP_K nonadjacent experts, including the first/last;
                # the remaining experts are empty, with tails around M=128.
                hot = (
                    torch.arange(TOP_K, device="cuda")
                    * (NUM_EXPERTS - 1)
                    // (TOP_K - 1)
                )
                active_scores = scores[:, hot].clone()
                scores.fill_(-float("inf"))
                scores[:, hot] = active_scores
            topk = select_experts(
                hidden_states=hidden,
                router_logits=scores,
                topk_config=TopKConfig(top_k=TOP_K, renormalize=True),
            )
            # Validate routing independently: two backends consuming broken
            # all-zero router outputs must not produce a false agreement.
            ids = topk.topk_ids.cpu().long()
            weights = topk.topk_weights.cpu()
            check.assertTrue(((ids >= 0) & (ids < NUM_EXPERTS)).all().item())
            sorted_ids = ids.sort(dim=-1).values
            check.assertTrue((sorted_ids[:, 1:] != sorted_ids[:, :-1]).all().item())
            check.assertTrue(torch.isfinite(weights).all().item())
            check.assertTrue((weights >= 0).all().item())
            torch.testing.assert_close(
                weights.sum(dim=-1), torch.ones(m), rtol=1e-5, atol=1e-6
            )
            counts = torch.bincount(ids.flatten(), minlength=NUM_EXPERTS)
            active = (counts > 0).sum().item()
            if routing == "hot":
                check.assertEqual(active, TOP_K)
            from sglang.srt.layers.moe.moe_runner.triton_utils import (
                fused_moe as ref_module,
            )

            gateup_reference = []
            original_silu = ref_module.silu_and_mul

            def capture_gateup(input, out, **kwargs):
                gateup_reference.append(input.detach().clone())
                return original_silu(input, out, **kwargs)

            with patch.object(ref_module, "silu_and_mul", side_effect=capture_gateup):
                reference = fused_moe(
                    hidden_states=hidden.clone(),
                    w1=w1,
                    w2=w2,
                    topk_output=topk,
                    moe_runner_config=reference_config,
                    use_fp8_w8a8=True,
                    per_channel_quant=False,
                    w1_scale=s1,
                    w2_scale=s2,
                    block_shape=[BLOCK_SIZE, BLOCK_SIZE],
                )
            check.assertTrue(
                torch.isfinite(reference).all().item(), "Nonfinite reference"
            )
            check.assertGreater(reference.float().norm().item(), 0, "Zero reference")
            check.assertEqual(len(gateup_reference), 1)
            contract_reference = fp8_block_contract_reference(
                torch, gateup_reference[0], w2, s2, topk
            )
            for repeat in range(args.repeats):
                with trace_moe(torch, check, deep_gemm, layer, "fp8", TOP_K) as calls:
                    output = layer(hidden.clone(), topk)
                    torch.cuda.synchronize()
                check.assertEqual(
                    calls, expected_calls, "Unexpected GEMM dispatch/fallback"
                )
                check.assertEqual(tuple(output.shape), (m, HIDDEN_SIZE))
                check.assertEqual(output.dtype, torch.bfloat16)
                check.assertTrue(
                    torch.isfinite(output).all().item(), "Nonfinite DeepGemm output"
                )
                delta = output.float() - reference.float()
                rel_l2 = (
                    delta.norm() / reference.float().norm().clamp_min(1e-12)
                ).item()
                max_abs = delta.abs().max().item()
                label = f"tp_fused_env={args.worker} M={m} routing={routing} repeat={repeat + 1}"
                print(
                    f"CHECK {label} active_experts={active} "
                    f"max_abs={max_abs:.6g} rel_l2={rel_l2:.6g}",
                    flush=True,
                )
                # The legacy Triton path rounds activation to BF16 before
                # quantization. Retain its end-to-end drift bound, but compare
                # pointwise against the new FP32 activation contract.
                check.assertLessEqual(rel_l2, MAX_REL_L2, label)
                torch.testing.assert_close(
                    output, contract_reference, rtol=RTOL, atol=ATOL
                )
                contract_l2 = (
                    (output.float() - contract_reference.float()).norm()
                    / contract_reference.float().norm().clamp_min(1e-12)
                ).item()
                check.assertLessEqual(contract_l2, 0.001, label)
                print(f"CONTRACT {label} rel_l2={contract_l2:.6g}", flush=True)
                graph_calls = check_graph_replay(
                    torch,
                    lambda: layer(hidden.clone(), topk),
                    output,
                    functools.partial(
                        trace_moe, torch, check, deep_gemm, layer, "fp8", TOP_K
                    ),
                )
                check.assertEqual(graph_calls, expected_calls)
                print(f"PASS {label} graph_replays=2", flush=True)
                checked += 1
    print(
        f"PASS tp_fused_env={args.worker} checked_forwards={checked} "
        f"rtol={RTOL} atol={ATOL} max_rel_l2={MAX_REL_L2}",
        flush=True,
    )


def fp8_block_contract_reference(torch, gateup, w2, scales, topk):
    """Triton GEMM1 + independent FP32 SiLU/quant and PyTorch down GEMM."""
    gate, up = gateup.float().chunk(2, -1)
    product = torch.nn.functional.silu(gate) * up
    groups = product.reshape(product.shape[0], -1, 128)
    sf = groups.abs().amax(-1).clamp_min(1e-10) / 448.0
    quant = (groups / sf[..., None]).to(torch.float8_e4m3fn)
    dequant = (quant.float() * sf[..., None]).reshape_as(product)
    ids = topk.topk_ids.flatten().long()
    result = torch.zeros(
        (ids.numel(), w2.shape[1]), device=gateup.device, dtype=torch.bfloat16
    )
    for expert in range(w2.shape[0]):
        rows = torch.where(ids == expert)[0]
        if rows.numel() == 0:
            continue
        weight = w2[expert].float() * scales[expert].repeat_interleave(
            128, 0
        ).repeat_interleave(128, 1)
        result[rows] = (dequant[rows] @ weight.T).to(torch.bfloat16)
    return (
        (result.view(*topk.topk_ids.shape, -1).float() * topk.topk_weights[..., None])
        .sum(1)
        .to(torch.bfloat16)
    )


def run_masked_activation_cases(torch, check, deep_gemm):
    """Real runner/GEMMs with masked inputs; no simulated DeepEP dispatcher."""
    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
    )
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.moe_runner.deep_gemm import (
        DeepGemmMoeQuantInfo,
        DeepGemmRunnerCore,
        DeepGemmRunnerInput,
    )
    from sglang.srt.layers.quantization.ppu_mxfp4_utils import downcast_to_mxfp4

    e, h, intermediate = 3, 256, 256

    def raw_mx_scales(sf):
        pair = sf.to(torch.int32)
        exp = torch.stack((pair & 255, pair >> 8), dim=-1).flatten(-2)
        return torch.pow(2.0, exp.float() - 127).contiguous()

    def block_weight(shape):
        q = torch.empty(shape, device="cuda", dtype=torch.float8_e4m3fn)
        sf = torch.empty(
            (shape[0], shape[1] // 128, shape[2] // 128),
            device="cuda",
            dtype=torch.float32,
        )
        fill_blockwise_weight(torch, q, sf)
        dq = q.float() * sf.repeat_interleave(128, 1).repeat_interleave(128, 2)
        return q, sf, dq.cpu()

    def fp4_weight(shape, a8w4):
        source = torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 0.1
        q, sf = downcast_to_mxfp4(source, axis=2)
        dq = unpack_fp4(torch, q, sf).cpu()
        if a8w4:
            return q.view(torch.int8), raw_mx_scales(sf), dq
        from sglang.srt.layers.quantization.mxfp4 import (
            _preprocess_ppu_mxfp4_weight_scales,
        )

        raw = sf.contiguous().view(torch.uint8).reshape(*q.shape[:-1], -1)
        native = _preprocess_ppu_mxfp4_weight_scales(raw, shape[-1])
        check.assertEqual(native.dtype, torch.int32)
        return q, native, dq

    for kind in ("fp8_block", "w4a4", "w4a8"):
        a8w4 = kind == "w4a8"
        api = {
            "fp8_block": "silu_and_mul_masked_post_quant_fp8",
            "w4a4": "silu_and_mul_masked_post_quant_mxfp4",
            "w4a8": "silu_and_mul_masked_post_quant_mxfp8",
        }[kind]
        if kind == "fp8_block":
            w1, s1, dw1 = block_weight((e, intermediate * 2, h))
            w2, s2, dw2 = block_weight((e, h, intermediate))
        else:
            w1, s1, dw1 = fp4_weight((e, intermediate * 2, h), a8w4)
            w2, s2, dw2 = fp4_weight((e, h, intermediate), a8w4)
        quant_info = DeepGemmMoeQuantInfo(
            w13_weight=w1,
            w2_weight=w2,
            w13_scale=s1,
            w2_scale=s2,
            use_fp8=kind != "w4a4",
            use_mxfp4=kind == "w4a4",
            is_fp4_experts=a8w4,
            act_gran_k=32 if a8w4 else None,
            block_shape=[0, 16] if kind == "w4a4" else [128, 128],
        )
        for m in (1, 17, 129):
            counts = [0, m // 2, m]
            mask = torch.tensor(counts, device="cuda", dtype=torch.int32)
            source = torch.randn((e, m, h), device="cuda", dtype=torch.bfloat16) * 0.2
            if kind == "w4a4":
                q, sf = downcast_to_mxfp4(source, axis=2)
                dq = unpack_fp4(torch, q, sf).cpu()
            else:
                gran = 32 if a8w4 else 128
                q, sf = sglang_per_token_group_quant_fp8(
                    source.flatten(0, 1),
                    gran,
                    scale_ue8m0=a8w4,
                    column_major_scales=False,
                )
                q, sf = q.view(e, m, h), sf.view(e, m, h // gran)
                dq = (q.float() * sf.repeat_interleave(gran, -1)).cpu()
            for limit in (None, 1.0):
                core = DeepGemmRunnerCore(
                    MoeRunnerConfig(
                        num_experts=e,
                        num_local_experts=e,
                        top_k=1,
                        activation="silu",
                        swiglu_limit=limit,
                    )
                )
                state = {"hidden_states_device": source.device}

                def run():
                    inp = DeepGemmRunnerInput(
                        hidden_states=q.clone(),
                        hidden_states_scale=sf.clone(),
                        use_masked_gemm=True,
                        masked_m=mask,
                        expected_m=1,
                    )
                    result = core.run(inp, quant_info, state).hidden_states
                    # GEMM leaves invalid rows unspecified; compare/replay only
                    # the contractually valid expert rows.
                    valid = torch.arange(m, device="cuda")[None, :] < mask[:, None]
                    return torch.where(valid[..., None], result, 0)

                # Inspect actual DeepGEMM calls, including scale identity at
                # GEMM2, to catch uint16 reinterpretation or fallback activation.
                @contextlib.contextmanager
                def trace():
                    calls, produced = [], []
                    original_act = getattr(deep_gemm, api)
                    original_gemm = deep_gemm.m_grouped_fp8_fp4_gemm_nt_masked

                    def act(*args, **kwargs):
                        result = original_act(*args, **kwargs)
                        produced.append(result)
                        expected_dtype = (
                            torch.float32 if kind == "fp8_block" else torch.int32
                        )
                        check.assertEqual(result[1].dtype, expected_dtype)
                        return result

                    def gemm(lhs, rhs, out, *args, **kwargs):
                        if kind == "w4a4":
                            check.assertEqual(rhs[1].dtype, torch.int32)
                            expected_sf = s2 if calls else s1
                            check.assertEqual(rhs[1].data_ptr(), expected_sf.data_ptr())
                        if calls:
                            check.assertEqual(len(produced), 1)
                            check.assertEqual(
                                lhs[1].data_ptr(), produced[0][1].data_ptr()
                            )
                        first = not calls
                        calls.append(api)
                        result = original_gemm(lhs, rhs, out, *args, **kwargs)
                        if first:
                            up_outputs.append(out.detach().clone())
                        return result

                    with (
                        patch.object(deep_gemm, api, act),
                        patch.object(
                            deep_gemm, "m_grouped_fp8_fp4_gemm_nt_masked", gemm
                        ),
                    ):
                        yield calls
                    check.assertEqual(len(produced), 1)
                    check.assertEqual(len(calls), 2)

                up_outputs = []
                with trace():
                    output = run()
                torch.cuda.synchronize()
                for expert, count in enumerate(counts):
                    if not count:
                        continue
                    # Validate GEMM1 separately, then use its actual BF16 output
                    # to keep FP4 rounding ties out of the GEMM1 error budget.
                    up_reference = (dq[expert, :count] @ dw1[expert].T).bfloat16()
                    gateup = up_outputs[0][expert, :count].cpu()
                    torch.testing.assert_close(
                        gateup, up_reference, rtol=0.05, atol=0.02
                    )
                    gate, up = gateup.chunk(2, -1)
                    if limit is None:
                        if kind == "fp8_block":
                            product = (
                                torch.nn.functional.silu(gate.float()) * up.float()
                            )
                        else:
                            product = (
                                torch.nn.functional.silu(gate.float()).bfloat16() * up
                            ).float()
                    else:
                        gate = gate.float().clamp(max=limit)
                        up = up.float().clamp(-limit, limit)
                        product = torch.nn.functional.silu(gate) * up
                    if kind == "w4a4":
                        # Independent CPU E2M1 rounding and power-of-two scales.
                        # Clamp uses FP32 product and normalization; plain SiLU
                        # rounds both to BF16, matching the public API contract.
                        groups = product.reshape(count, -1, 32)
                        raw = groups.abs().amax(-1).clamp_min(1e-10) / 6.0
                        scale = torch.pow(2.0, torch.ceil(torch.log2(raw)))
                        normalized = groups / scale[..., None]
                        if limit is None:
                            normalized = normalized.bfloat16().float()
                        table = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
                        # E2M1 nearest-even ties follow the code's low bit.
                        distance = (normalized.abs()[..., None] - table).abs()
                        best = distance.amin(-1, keepdim=True)
                        tie_rank = torch.arange(8) % 2 * 8 + torch.arange(8)
                        code = torch.where(distance == best, tie_rank, 100).argmin(-1)
                        down = (
                            table[code] * normalized.sign() * scale[..., None]
                        ).reshape(count, intermediate)
                    else:
                        gran = 32 if a8w4 else 128
                        groups = product.reshape(count, -1, gran)
                        raw = (
                            groups.abs().amax(-1).clamp_min(1e-30 if a8w4 else 1e-10)
                            / 448.0
                        )
                        scale = (
                            torch.pow(2.0, torch.ceil(torch.log2(raw))) if a8w4 else raw
                        )
                        down = (
                            (groups / scale[..., None]).to(torch.float8_e4m3fn).float()
                            * scale[..., None]
                        ).reshape(count, intermediate)
                    reference = (down @ dw2[expert].T).bfloat16()
                    actual = output[expert, :count].cpu()
                    check.assertTrue(torch.isfinite(actual).all().item())
                    torch.testing.assert_close(actual, reference, rtol=0.15, atol=0.03)
                    rel_l2 = (
                        actual.float() - reference.float()
                    ).norm() / reference.float().norm().clamp_min(1e-12)
                    check.assertLess(rel_l2.item(), 0.05)
                check_graph_replay(torch, run, output, trace)
                print(
                    f"PASS masked {kind} M={m} limit={limit} "
                    "deepgemm_activation=1 graph_replays=2",
                    flush=True,
                )


def unpack_fp4(torch, quant, scales):
    # Low nibble is the first value; low scale byte is the even K group.
    q = quant.view(torch.uint8).to(torch.long)
    codes = torch.stack((q & 15, q >> 4), dim=-1).flatten(-2)
    table = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=q.device)
    values = table[codes & 7] * torch.where(codes < 8, 1.0, -1.0)
    if scales.dtype == torch.uint8:
        exponents = scales.to(torch.int32)
    else:
        sf = scales.to(torch.int32)
        exponents = torch.stack((sf & 255, sf >> 8), dim=-1).flatten(-2)
    scale = torch.pow(2.0, exponents.float() - 127)
    return values * scale.repeat_interleave(32, dim=-1)


def fp4_reference(
    torch,
    runner,
    hidden,
    ids,
    weights,
    w1,
    s1,
    w2,
    s2,
    b1,
    b2,
    variant,
    routed_scaling_factor=0.75,
):
    experts, two_i, h = w1.shape
    h, intermediate = h * 2, two_i // 2
    m, topk = ids.shape
    valid = (ids >= 0) & (ids < experts)
    a, sf = runner.downcast_to_mxfp4(hidden, axis=1)
    a = unpack_fp4(torch, a, sf)
    w1, w2 = unpack_fp4(torch, w1, s1), unpack_fp4(torch, w2, s2)
    out1 = torch.zeros((m, topk, 2 * intermediate), dtype=torch.bfloat16, device="cuda")
    for e in range(experts):
        rows, slots = torch.where(ids == e)
        product = a[rows] @ w1[e].T
        if b1 is not None:
            product = product + b1[e]
        out1[rows, slots] = product.to(torch.bfloat16)
    out1 = out1.flatten(0, 1)
    if variant in ("plain", "clamp"):
        a, sf = runner.silu_and_mul_post_quant_mxfp4(
            out1, swiglu_limit=1.0 if variant == "clamp" else None
        )
    else:
        # torch.compile keeps activation intermediates in FP32 and rounds
        # once on output; eager BF16 arithmetic rounds after every op.
        out1_fp32 = out1.float()
        if variant == "alpha_interleaved":
            gate, up = out1_fp32[:, ::2], out1_fp32[:, 1::2]
        else:
            gate, up = out1_fp32.chunk(2, dim=-1)
        if variant == "limit":
            x = torch.nn.functional.silu(gate).clamp(max=1.0) * up.clamp(-1.0, 1.0)
        else:
            gate, up = gate.clamp(max=1.0), up.clamp(-1.0, 1.0)
            x = gate * torch.sigmoid(gate * 1.702) * (up + 1)
        a, sf = runner.downcast_to_mxfp4(x.to(torch.bfloat16), axis=1)
    a = unpack_fp4(torch, a, sf).view(m, topk, intermediate)
    out = torch.zeros((m, topk, h), dtype=torch.bfloat16, device="cuda")
    for e in range(experts):
        rows, slots = torch.where(ids == e)
        product = a[rows, slots] @ w2[e].T
        if b2 is not None:
            product = product + b2[e]
        out[rows, slots] = product.to(torch.bfloat16)
    return (
        (out.float() * (weights * valid).unsqueeze(-1))
        .sum(1)
        .mul(routed_scaling_factor)
        .to(torch.bfloat16)
    )


def run_fp4_cases(
    args, torch, check, FusedMoE, Mxfp4Config, StandardTopKOutput, deep_gemm
):
    from sglang.srt.layers.moe.moe_runner import ppu_deepgemm_moe as runner

    native_ep = args.dtype == "fp4_native_ep"
    deepep = args.dtype == "fp4_deepep"
    distributed_ep = native_ep or deepep
    rank = torch.distributed.get_rank() if distributed_ep else 0
    torch.manual_seed(args.seed + rank)
    experts, h, intermediate = 8, 2048 if deepep else 256, 256
    cases = (
        (1, 1, "random", "plain", False, False),
        (17, 3, "hot", "plain", True, True),
        (129, 6, "random", "clamp", True, False),
        (32, 3, "partial", "alpha_interleaved", True, False),
        (32, 3, "partial", "alpha_halves", True, False),
        (17, 3, "random", "limit", False, False),
        (4, 3, "empty", "plain", True, False),
        (32, 3, "partial", "plain", False, False),
        (4, 3, "empty", "plain", False, False),
    )
    if distributed_ep:
        cases = (
            (1, 2, "cross_rank", "plain", False, False),
            (17, 3, "cross_rank", "plain", not deepep, True),
            (129, 6, "random", "clamp", not deepep, False),
            (32, 3, "rank0_only", "plain", False, False),
            (32, 3, "rank1_only", "plain", not deepep, False),
        )
    for case_index, case in enumerate(cases):
        m, topk, routing, variant, bias, requested_inplace = case
        if distributed_ep:
            torch.manual_seed(args.seed + case_index * 10 + rank)
        with torch.device("cuda"):
            layer = FusedMoE(
                experts,
                h,
                intermediate,
                0,
                top_k=topk,
                params_dtype=torch.bfloat16,
                reduce_results=native_ep,
                quant_config=Mxfp4Config(is_checkpoint_mxfp4_serialized=True),
                activation="silu",
                with_bias=bias,
                inplace=requested_inplace,
                routed_scaling_factor=1.0 if deepep else 0.75,
                gemm1_alpha=1.702 if variant.startswith("alpha") else None,
                gemm1_clamp_limit=(
                    1.0 if variant.startswith("alpha") or variant == "limit" else None
                ),
                gate_up_interleaved=variant == "alpha_interleaved",
                swiglu_limit=1.0 if variant == "clamp" else None,
            ).eval()
        for weight_name, scale_name in (
            ("w13_weight", "w13_weight_scale"),
            ("w2_weight", "w2_weight_scale"),
        ):
            weight, scale = getattr(layer, weight_name), getattr(layer, scale_name)
            e, n, packed_k = weight.shape
            source = (
                torch.randn(e, n, packed_k * 2, device="cuda", dtype=torch.bfloat16)
                * 0.1
            )
            quant, packed_scale = runner.downcast_to_mxfp4(source, axis=2)
            weight.copy_(quant)
            # Populate the checkpoint ABI (raw UE8M0 bytes), then let the real
            # quantization method transform it for DeepGemm.
            sf = packed_scale.to(torch.int32)
            scale.copy_(
                torch.stack((sf & 255, sf >> 8), dim=-1).flatten(-2).to(torch.uint8)
            )
        if bias:
            layer.w13_weight_bias.normal_(std=0.03)
            layer.w2_weight_bias.normal_(std=0.03)
        w1, s1, w2, s2 = [
            tensor.detach().clone()
            for tensor in (
                layer.w13_weight,
                layer.w13_weight_scale,
                layer.w2_weight,
                layer.w2_weight_scale,
            )
        ]
        b1 = layer.w13_weight_bias.detach().float().clone() if bias else None
        b2 = layer.w2_weight_bias.detach().float().clone() if bias else None
        local_weight_shapes = [
            tuple(layer.w13_weight.shape),
            tuple(layer.w2_weight.shape),
        ]
        if distributed_ep:
            check.assertEqual(layer.moe_ep_size, 2)
            check.assertEqual(layer.moe_ep_rank, rank)
            check.assertEqual(layer.moe_tp_size, 1)
            check.assertEqual(w1.shape[0], experts // 2)

            def gather_experts(tensor):
                shards = [torch.empty_like(tensor) for _ in range(2)]
                torch.distributed.all_gather(shards, tensor.contiguous())
                return torch.cat(shards, dim=0)

            w1, s1, w2, s2 = [gather_experts(t) for t in (w1, s1, w2, s2)]
            if bias:
                b1, b2 = gather_experts(b1), gather_experts(b2)
        layer.quant_method.process_weights_after_loading(layer)
        for scale in (layer.w13_weight_scale, layer.w2_weight_scale):
            check.assertEqual(scale.dtype, torch.int32)
        if deepep:
            check.assertTrue(layer.runner.runner_backend.is_deep_gemm())
            check.assertIsNone(layer.runner.fused_func)
        else:
            check_runner(check, layer)
        # The production FP4 quantization method forces separate output for
        # shared-expert graph safety, including when inplace=True was requested.
        check.assertFalse(layer.moe_runner_config.inplace)
        # Native EP ranks see the same token batch but own different experts.
        if distributed_ep:
            torch.manual_seed(args.seed + case_index * 10 + 7)
        hidden = torch.randn(m, h, device="cuda", dtype=torch.bfloat16) * 0.2
        ids = (
            torch.rand(m, experts, device="cuda")
            .argsort(dim=1)[:, :topk]
            .to(torch.int32)
            .contiguous()
        )
        if routing == "cross_rank":
            ids[:] = torch.tensor([0, 4, 1][:topk], device="cuda", dtype=torch.int32)
        elif routing == "rank0_only":
            ids[:] = torch.arange(topk, device="cuda", dtype=torch.int32)
        elif routing == "rank1_only":
            ids[:] = torch.arange(topk, device="cuda", dtype=torch.int32) + experts // 2
        elif routing == "hot":
            ids[:] = torch.arange(topk, device="cuda", dtype=torch.int32)
        elif routing == "partial":
            ids[::2, 0] = -1
            ids[1::2, -1] = experts
        elif routing == "empty":
            ids.fill_(-1)
        weights = torch.softmax(torch.randn(m, topk, device="cuda"), dim=-1)
        topk_output = StandardTopKOutput(
            weights, ids, torch.empty(m, experts, device="cuda")
        )
        reference = fp4_reference(
            torch,
            runner,
            hidden,
            ids,
            weights,
            w1,
            s1,
            w2,
            s2,
            b1,
            b2,
            variant,
            routed_scaling_factor=1.0 if deepep else 0.75,
        )
        trace = functools.partial(
            trace_moe,
            torch,
            check,
            deep_gemm,
            layer,
            args.dtype,
            topk,
            expect_deepgemm_activation=variant in ("plain", "clamp"),
        )

        if native_ep:
            offset = rank * (experts // 2)
            expected_ids = torch.where(
                (ids >= offset) & (ids < offset + experts // 2), ids - offset, -1
            )
            if routing == "cross_rank":
                check.assertTrue((expected_ids == -1).any().item())
                check.assertTrue((expected_ids >= 0).any().item())
            elif routing in ("rank0_only", "rank1_only"):
                owner = 0 if routing == "rank0_only" else 1
                check.assertEqual((expected_ids == -1).all().item(), rank != owner)
            trace = functools.partial(
                trace_native_ep, torch, check, deep_gemm, layer, topk, expected_ids
            )

        if deepep:
            trace = functools.partial(
                trace_deepep_mxfp4, torch, check, deep_gemm, layer
            )

        def run():
            # Call FusedMoE itself: dispatch, quantization method, runner and
            # combine must all execute, including inside graph capture.
            return layer(hidden.clone(), topk_output)

        with trace() as calls:
            output = run()
        torch.cuda.synchronize()
        gemm_api = "m_grouped_fp8_fp4_gemm_nt_masked" if deepep else FUSED_API
        expected_calls = [(gemm_api, shape) for shape in local_weight_shapes]
        check.assertEqual(calls, expected_calls)
        check.assertEqual(output.shape, hidden.shape)
        check.assertEqual(output.dtype, torch.bfloat16)
        check.assertTrue(torch.isfinite(reference).all().item())
        check.assertTrue(torch.isfinite(output).all().item())
        torch.testing.assert_close(output, reference, rtol=0.05, atol=0.02)
        if routing == "empty":
            check.assertEqual(torch.count_nonzero(output).item(), 0)
            rel_l2 = 0.0
        else:
            check.assertGreater(reference.float().norm().item(), 0)
            rel_l2 = (
                (output.float() - reference.float()).norm()
                / reference.float().norm().clamp_min(1e-12)
            ).item()
            check.assertLess(rel_l2, 0.03)
        check.assertEqual(
            check_graph_replay(
                torch,
                run,
                output,
                trace,
                collective=distributed_ep,
                rtol=1 / 128 if deepep else 0,
                atol=1e-7 if deepep else 0,
            ),
            expected_calls,
        )
        print(
            f"PASS {args.dtype} rank={rank} env={args.worker} "
            f"M={m} topk={topk} routing={routing} "
            f"variant={variant} bias={bias} rel_l2={rel_l2:.6g} "
            "full_chain=1 gemms=2 graph_replays=2",
            flush=True,
        )


if __name__ == "__main__":
    OPTIONS = parse_args()
    if OPTIONS.worker is not None:
        configure_worker(OPTIONS)
        run_worker(OPTIONS)
    else:
        values = (
            ("0", "1") if OPTIONS.tp_fused_env == "both" else (OPTIONS.tp_fused_env,)
        )
        dtypes = (
            ("fp8", "fp4", "fp4_native_ep", "fp4_deepep", "masked")
            if OPTIONS.dtype == "both"
            else (OPTIONS.dtype,)
        )
        classes = {
            "fp8": TestDeepGemmMoePpu17Fp8,
            "fp4": TestDeepGemmMoePpu17Fp4,
            "fp4_native_ep": TestDeepGemmMoePpu17Fp4NativeEp,
            "fp4_deepep": TestDeepGemmMoePpu17Fp4DeepEp,
            "masked": TestDeepGemmMoePpu17MaskedActivation,
        }
        suite = unittest.TestSuite(
            classes[dtype](f"test_env_{value}") for dtype in dtypes for value in values
        )
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        sys.exit(0 if result.wasSuccessful() else 1)
