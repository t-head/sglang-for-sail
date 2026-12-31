"""AST-isolated CPU dispatch/state regressions for shifted MegaMHC.

Execute the actual HcState and pre/post orchestration, with tensor/kernel and
msgspec dependencies stubbed. Hardware acceptance tests live in
test/registered/ppu/test_dsv41_mega_mhc_ppu.py.
"""

import ast
import functools
import inspect
import logging
import re
import runpy
import subprocess
import sys
import unittest
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path
from types import MethodType, ModuleType, SimpleNamespace
from typing import NamedTuple, Tuple
from unittest.mock import Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")

SRC = Path(__file__).resolve().parents[4] / "python/sglang"
ADAPTER = SRC / "kernels/ops/layernorm/mhc_mega.py"
MODEL = SRC / "srt/models/deepseek_v4.py"
MHC = SRC / "srt/models/deepseek_v4_mhc.py"
BOUNDARY = SRC / "srt/models/deepseek_v4_boundary.py"
PLATFORM_STAGE = SRC / "srt/models/deepseek_v4_platform_stage.py"


def load_nodes(nodes, namespace, filename):
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            *nodes,
        ],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(filename), "exec"), namespace)
    return namespace


def load_definitions(path, names, namespace):
    nodes = [
        n
        for n in ast.parse(path.read_text(encoding="utf-8")).body
        if getattr(n, "name", None) in names
    ]
    assert {n.name for n in nodes} == set(names)
    return load_nodes(nodes, namespace, path)


def load_method(class_name, name, namespace, path=MODEL):
    cls = next(
        n
        for n in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(n, ast.ClassDef) and n.name == class_name
    )
    method = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name
    )
    return load_nodes([method], namespace, path)[name]


# Load the production test base without importing torch/serving dependencies.
# Only its CI/retry dependencies are replaced; unittest still runs every assertion.
ENV_NS = runpy.run_path(str(SRC / "srt/environ.py"))
BASE_NS = load_definitions(
    SRC / "test/test_utils.py",
    ["CustomTestCase"],
    {
        "unittest": unittest,
        "subprocess": subprocess,
        "envs": ENV_NS["envs"],
        "is_in_ci": lambda: False,
        "_wait_for_gpu_idle_in_ci": lambda: None,
        "retry": lambda fn, **kwargs: fn(),
    },
)
CustomTestCase = BASE_NS["CustomTestCase"]


class Tensor:
    def __init__(self, shape, dtype="bf16", device="cuda:0", contiguous=True):
        self.shape, self.dtype, self.device = tuple(shape), dtype, device
        self.is_cuda = device.startswith("cuda")
        self.ndim = len(shape)
        self.contiguous = contiguous
        self.source = self

    def is_contiguous(self):
        return self.contiguous

    def unsqueeze(self, dim):
        shape = list(self.shape)
        shape.insert(len(shape) if dim == -1 else dim, 1)
        out = Tensor(shape, self.dtype, self.device, self.contiguous)
        out.source = self
        return out

    def squeeze(self, dim):
        shape = list(self.shape)
        if shape[dim] == 1:
            shape.pop(dim)
        out = Tensor(shape, self.dtype, self.device)
        out.source = self
        return out

    def flatten(self, start):
        return Tensor(
            (self.shape[0], self.shape[1] * self.shape[2]), self.dtype, self.device
        )

    def stride(self, dim):
        return 1

    def data_ptr(self):
        return getattr(self, "ptr", 0)

    def add_(self, other):
        self.adds = getattr(self, "adds", []) + [other]
        return self

    def __add__(self, other):
        out = Tensor(self.shape, self.dtype, self.device, self.contiguous)
        out.source = self
        out.adds = [other]
        return out


def adapter_namespace():
    namespace = {
        "torch": SimpleNamespace(
            Tensor=Tensor,
            bfloat16="bf16",
            float32="fp32",
            float8_e4m3fn="fp8",
            uint8="uint8",
            uint16="uint16",
            empty_like=lambda t, **kw: Tensor(
                t.shape, kw.get("dtype", t.dtype), t.device
            ),
            empty=lambda shape, **kw: Tensor(shape, kw["dtype"], kw["device"]),
            compiler=SimpleNamespace(is_compiling=lambda: False),
        ),
        "functools": functools,
        "inspect": inspect,
        "re": re,
        "logger": logging.getLogger("test.mega_mhc"),
        "envs": ENV_NS["envs"],
        "ENABLE_JIT_DEEPGEMM": True,
        "get_device_sm": lambda: 89,
        "_is_sail": True,
        "is_cuda": lambda: True,
    }
    nodes = [
        n
        for n in ast.parse(ADAPTER.read_text(encoding="utf-8")).body
        if isinstance(n, ast.FunctionDef)
    ]
    return load_nodes(nodes, namespace, ADAPTER)


def inputs(rows=65, hidden=5120):
    return [
        Tensor((rows, hidden)),
        Tensor((rows, 4, hidden)),
        Tensor((rows, 4), "fp32"),
        Tensor((rows, 4), "fp32"),
        Tensor((rows, 4, 4), "fp32"),
        Tensor((24, 4 * hidden), "fp32"),
        Tensor((3,), "fp32"),
        Tensor((24,), "fp32"),
        Tensor((hidden,)),
    ]


def new_wheel_mega_mhc(
    *,
    x,
    residual,
    shifted_prev_mix,
    post_mix,
    comb_res_mix,
    fn,
    mix_scales,
    mix_bases,
    hc_mult,
    hc_norm_eps,
    hc_pre_eps,
    hc_post_scale,
    sinkhorn_eps,
    num_sinkhorn_iters,
    rmsnorm_weight,
    rmsnorm_eps,
    rmsnorm_scale,
    new_residual,
    new_prev_mix,
    new_post_mix,
    new_comb_res_mix,
    y_bf16=None,
    y_fp8=None,
    y_gemm_sf=None,
    y_routed_sf=None,
    y_shared_sf=None,
    shared_sf_block_m=0,
    y_token_sf=None,
    y_fp4=None,
    y_fp4_sf=None,
    shared_expert=None,
):
    """Strict copy of the DeepGEMM main ABI, so an extra keyword is a TypeError."""


def old_wheel_mega_mhc(
    *,
    x,
    residual,
    shifted_prev_mix,
    post_mix,
    comb_res_mix,
    fn,
    mix_scales,
    mix_bases,
    hc_mult,
    hc_norm_eps,
    hc_pre_eps,
    hc_post_scale,
    sinkhorn_eps,
    num_sinkhorn_iters,
    rmsnorm_weight,
    rmsnorm_eps,
    rmsnorm_scale,
    new_residual,
    new_prev_mix,
    new_post_mix,
    new_comb_res_mix,
    y_bf16=None,
    y_fp8=None,
    y_gemm_sf=None,
    y_routed_sf=None,
    y_shared_sf=None,
    shared_sf_block_m=0,
):
    """Wheel before #293: no y_token_sf / y_fp4*; forwarding one must raise."""


class MegaMHCFixture:
    CACHED_PROBES = (
        "_mega_mhc_kernel",
        "_mega_mhc_has_kwargs",
        "mega_mhc_capabilities",
        "mega_mhc_supports_shared_expert",
    )

    def setUp(self):
        self.ns = adapter_namespace()
        for cached in self.CACHED_PROBES:
            self.ns[cached].cache_clear()
        self.backend = ModuleType("deep_gemm")
        self.backend.mega_mhc = Mock()
        self.backend._C = SimpleNamespace()
        self.invariant = ModuleType("sglang.srt.batch_invariant_ops")
        self.invariant.is_batch_invariant_mode_enabled = lambda: False
        modules = patch.dict(
            sys.modules,
            {
                "deep_gemm": self.backend,
                self.invariant.__name__: self.invariant,
            },
        )
        modules.start()
        self.addCleanup(modules.stop)
        self.batch = SimpleNamespace(
            forward_mode=SimpleNamespace(
                is_extend_without_speculative=lambda: True,
                is_decode=lambda: False,
                is_target_verify=lambda: False,
            )
        )
        self.env = self.ns["envs"].SGLANG_OPT_DSV41_MEGA_MHC_PREFILL


class TestMegaMHCDispatch(MegaMHCFixture, CustomTestCase):
    def test_routed_mxfp4_runtime_override_does_not_cache_policy(self):
        self.backend.mega_mhc.__doc__ = "mega_mhc(..., y_fp4: Tensor, y_fp4_sf: Tensor)"
        self.backend._C.mega_moe_supports_prequant_fp4 = True
        flag = self.ns["envs"].SGLANG_OPT_DSV41_MEGA_MHC_ROUTED_MXFP4
        supports = self.ns["supports_routed_mxfp4_fusion"]
        for enabled in (False, True, False, True):
            with flag.override(enabled):
                self.assertIs(supports(), enabled)

    def test_routed_mxfp4_capability_gates(self):
        envs = self.ns["envs"]

        # Routed MXFP4 fusion requires y_fp4/y_fp4_sf binding + prequant_fp4 capability
        with envs.SGLANG_OPT_DSV41_MEGA_MHC_ROUTED_MXFP4.override(True):
            self.ns["_supports_routed_mxfp4_backend"].cache_clear()
            self.assertFalse(self.ns["supports_routed_mxfp4_fusion"]())
            self.backend.mega_mhc.__doc__ = (
                "mega_mhc(..., y_fp4: Tensor, y_fp4_sf: Tensor)"
            )
            self.backend._C.mega_moe_supports_prequant_fp4 = True
            self.ns["_supports_routed_mxfp4_backend"].cache_clear()
            self.backend.mega_mhc.__signature__ = inspect.signature(new_wheel_mega_mhc)
            self.ns["mega_mhc_capabilities"].cache_clear()
            self.assertTrue(self.ns["supports_routed_mxfp4_fusion"]())
            args = inputs(192)
            y_fp4 = Tensor((192, 2560), "uint8")
            y_fp4_sf = Tensor((192, 160), "uint8")
            res = self.ns["try_mhc_mega_boundary"](
                *args,
                1e-6,
                1e-6,
                1e-6,
                20,
                y_fp4=y_fp4,
                y_fp4_sf=y_fp4_sf,
            )
        self.assertIsNotNone(res)
        kw = self.backend.mega_mhc.call_args.kwargs
        self.assertIs(kw["y_fp4"], y_fp4)
        self.assertIs(kw["y_fp4_sf"], y_fp4_sf)

    def test_sail_sm80_and_newer_and_nvidia_sm10x(self):
        with self.env.override(True):
            for sail, sm, expected in [
                (True, 75, False),
                (True, 79, False),
                (True, 80, True),
                (True, 88, True),
                (True, 89, True),
                (True, 90, True),
                (True, 100, True),
                (True, 120, True),
                (False, 80, False),
                (False, 89, False),
                (False, 90, False),
                (False, 100, True),
                (False, 103, True),
                (False, 110, False),
                (False, 120, False),
            ]:
                with self.subTest(sail=sail, sm=sm):
                    self.ns["_is_sail"] = sail
                    self.ns["get_device_sm"] = lambda: sm
                    self.assertEqual(
                        self.ns["can_use_mega_mhc_prefill"](self.batch), expected
                    )

    def test_decode_verify_modes(self):
        env = self.ns["envs"].SGLANG_OPT_DSV41_MEGA_MHC_DECODE
        with env.override(True):
            for decode, verify, expected in (
                (False, False, False),
                (True, False, True),
                (False, True, True),
            ):
                self.batch.forward_mode.is_decode = lambda: decode
                self.batch.forward_mode.is_target_verify = lambda: verify
                self.assertEqual(
                    self.ns["can_use_mega_mhc_decode"](self.batch), expected
                )
        with env.override(False):
            self.assertFalse(self.ns["can_use_mega_mhc_decode"](self.batch))

    def test_env_default_is_sail_only_and_overridable(self):
        flags = (
            ENV_NS["envs"].SGLANG_OPT_DSV41_MEGA_MHC_PREFILL,
            ENV_NS["envs"].SGLANG_OPT_DSV41_MEGA_MHC_CP_PREFILL,
        )
        default = ENV_NS["_default_sail"]
        utils = ModuleType("sglang.srt.utils.device")
        with patch.dict(sys.modules, {utils.__name__: utils}):
            for sail in (False, True):
                utils.is_sail = lambda: sail
                default.cache_clear()
                self.assertEqual(default(), sail)
                for flag in flags:
                    with flag.override(not sail):
                        self.assertEqual(flag.get(), not sail)
                        flag.clear()
                        self.assertEqual(flag.get(), sail)
            default.cache_clear()
        definitions = next(
            n
            for n in ast.parse(
                (SRC / "srt/environ.py").read_text(encoding="utf-8")
            ).body
            if isinstance(n, ast.ClassDef) and n.name == "Envs"
        )
        self.assertEqual(
            sum(
                isinstance(n, ast.Assign)
                and any(
                    isinstance(t, ast.Name)
                    and t.id == "SGLANG_OPT_DSV41_MEGA_MHC_PREFILL"
                    for t in n.targets
                )
                for n in definitions.body
            ),
            1,
        )

    def test_disabled_mode_and_missing_api_fall_back(self):
        with self.env.override(False):
            self.assertFalse(self.ns["can_use_mega_mhc_prefill"](self.batch))
        with self.env.override(True):
            self.ns["ENABLE_JIT_DEEPGEMM"] = False
            self.assertFalse(self.ns["can_use_mega_mhc_prefill"](self.batch))
            self.ns["ENABLE_JIT_DEEPGEMM"] = True
            self.ns["_is_sail"] = False
            self.ns["is_cuda"] = lambda: False
            self.assertFalse(self.ns["can_use_mega_mhc_prefill"](self.batch))
            self.ns["_is_sail"] = True
            self.batch.forward_mode.is_extend_without_speculative = lambda: False
            self.assertFalse(self.ns["can_use_mega_mhc_prefill"](self.batch))
            self.batch.forward_mode.is_extend_without_speculative = lambda: True
            self.invariant.is_batch_invariant_mode_enabled = lambda: True
            self.assertFalse(self.ns["can_use_mega_mhc_prefill"](self.batch))
            self.invariant.is_batch_invariant_mode_enabled = lambda: False
            self.backend.mega_mhc = None
            self.ns["_mega_mhc_kernel"].cache_clear()
            with self.assertLogs("test.mega_mhc", level="WARNING") as logs:
                for _ in range(2):
                    self.assertFalse(self.ns["can_use_mega_mhc_prefill"](self.batch))
                    self.assertIsNone(
                        self.ns["try_mhc_mega_boundary"](
                            *inputs(), 1e-6, 1e-6, 1e-6, 10
                        )
                    )
            self.assertEqual(len(logs.output), 1)

    def test_shifted_api_contract_and_old_signature(self):
        args = inputs()
        updated, normalized, stats = self.ns["try_mhc_mega_boundary"](
            *args, 1e-6, 2e-6, 3e-6, 10
        )
        kw = self.backend.mega_mhc.call_args.kwargs
        self.assertIs(kw["shifted_prev_mix"].source, args[2])
        self.assertIs(kw["post_mix"].source, args[3])
        self.assertIs(kw["fn"], args[5])
        self.assertIs(kw["new_residual"], updated)
        self.assertIs(kw["y_bf16"], normalized)
        self.assertIs(stats[0].source, kw["new_prev_mix"])
        self.assertIs(stats[1].source, kw["new_post_mix"])
        self.assertIs(stats[2], kw["new_comb_res_mix"])
        self.assertIsNot(updated, args[1])
        self.assertEqual(
            (kw["hc_norm_eps"], kw["hc_pre_eps"], kw["rmsnorm_eps"]), (1e-6, 2e-6, 3e-6)
        )
        self.assertEqual(
            (kw["hc_post_scale"], kw["rmsnorm_scale"], kw["num_sinkhorn_iters"]),
            (2.0, 1.0, 10),
        )
        self.assertIsNone(kw["y_fp8"])
        old = self.ns["mhc_mega_boundary"](*args, 1e-6, 1e-6, 1e-6, 10)
        self.assertNotIn("shared_expert", self.backend.mega_mhc.call_args.kwargs)
        self.assertEqual(len(old), 3)
        self.assertEqual(old[1].shape, normalized.shape)
        self.assertEqual([t.shape for t in old[2]], [t.shape for t in stats])

    def test_invalid_inputs_decline_before_launch(self):
        cases = [
            inputs(0),
            inputs(hidden=5121),
            inputs(hidden=4096),
            inputs(1 << 20 | 1),
        ]
        for index, replacement in [
            (0, Tensor((65, 5120), device="cpu")),
            (1, Tensor((65, 3, 5120))),
            (2, Tensor((65, 4), "bf16")),
            (4, Tensor((65, 4, 4), "fp32", "cuda:1")),
            (5, Tensor((24, 20480), "fp32", contiguous=False)),
            (8, Tensor((5120,), "fp32")),
        ]:
            args = inputs()
            args[index] = replacement
            cases.append(args)
        for args in cases:
            with self.subTest(shapes=[t.shape for t in args]):
                self.assertIsNone(
                    self.ns["try_mhc_mega_boundary"](*args, 1e-6, 1e-6, 1e-6, 10)
                )
        self.assertIsNone(
            self.ns["try_mhc_mega_boundary"](*inputs(), 1e-6, 1e-6, 1e-6, 0)
        )
        self.backend.mega_mhc.assert_not_called()

    def test_backend_failure_is_not_swallowed(self):
        self.backend.mega_mhc.side_effect = RuntimeError("backend failed")
        with self.assertRaisesRegex(RuntimeError, "backend failed"):
            self.ns["try_mhc_mega_boundary"](*inputs(), 1e-6, 1e-6, 1e-6, 10)
        self.assertEqual(self.backend.mega_mhc.call_count, 1)

    def _use_kernel(self, kernel):
        self.backend.mega_mhc = kernel
        for name in self.CACHED_PROBES:
            self.ns[name].cache_clear()

    def test_capability_probe_new_old_sm80_and_signature_failure(self):
        with self.env.override(True):
            self.ns["_is_sail"] = True
            self.ns["get_device_sm"] = lambda: 89
            self._use_kernel(new_wheel_mega_mhc)
            self.assertEqual(self.ns["mega_mhc_capabilities"](), (True, True))
            self._use_kernel(old_wheel_mega_mhc)
            self.assertEqual(self.ns["mega_mhc_capabilities"](), (False, False))
            # 810E (SM80) and non-SAIL never expose FP8/FP4 outputs.
            self.ns["get_device_sm"] = lambda: 80
            self._use_kernel(new_wheel_mega_mhc)
            self.assertEqual(self.ns["mega_mhc_capabilities"](), (False, False))
            self.ns["get_device_sm"] = lambda: 89
            self.ns["_is_sail"] = False
            self._use_kernel(new_wheel_mega_mhc)
            self.assertEqual(self.ns["mega_mhc_capabilities"](), (False, False))

    def test_capability_probe_falls_back_to_docstring(self):
        class DocKernel:
            def __call__(self, **kwargs):
                raise AssertionError("capability probe must not launch")

        def raising_signature(_):
            raise TypeError("no signature for builtin")

        with self.env.override(True):
            self.ns["_is_sail"] = True
            self.ns["get_device_sm"] = lambda: 89
            self.ns["inspect"] = SimpleNamespace(signature=raising_signature)
            DocKernel.__doc__ = (
                "mega_mhc(..., y_token_sf: Optional[Tensor], y_fp4: ..., y_fp4_sf: ...)"
            )
            self._use_kernel(DocKernel())
            self.assertEqual(
                self.ns["mega_mhc_capabilities"](),
                (True, True),
            )
            DocKernel.__doc__ = "mega_mhc(..., y_fp8: Optional[Tensor])"
            self._use_kernel(DocKernel())
            self.assertEqual(self.ns["mega_mhc_capabilities"](), (False, False))
            DocKernel.__doc__ = "y_token_sf is not supported in this build"
            self._use_kernel(DocKernel())
            self.assertEqual(self.ns["mega_mhc_capabilities"](), (False, False))

    def test_three_outputs_forwarded_and_old_wheel_declines(self):
        with self.env.override(True):
            self.ns["_is_sail"] = True
            self.ns["get_device_sm"] = lambda: 89
            calls = {}

            def record(**kwargs):
                calls.update(kwargs)

            record.__signature__ = inspect.signature(new_wheel_mega_mhc)
            self._use_kernel(record)
            y_fp8 = Tensor((65, 5120), "fp8")
            y_token_sf = Tensor((65, 1), "fp32")
            y_fp4 = Tensor((65, 2560), "uint8")
            y_fp4_sf = Tensor((65, 80), "uint16")
            result = self.ns["try_mhc_mega_boundary"](
                *inputs(),
                1e-6,
                1e-6,
                1e-6,
                10,
                y_fp8=y_fp8,
                y_token_sf=y_token_sf,
                y_fp4=y_fp4,
                y_fp4_sf=y_fp4_sf,
            )
            self.assertIsNotNone(result)
            self.assertIs(calls["y_fp8"], y_fp8)
            self.assertIs(calls["y_token_sf"], y_token_sf)
            self.assertIs(calls["y_fp4"], y_fp4)
            self.assertIs(calls["y_fp4_sf"], y_fp4_sf)
            self.assertIs(calls["y_gemm_sf"], None)
            # Old wheel: the guarded entry declines instead of forwarding the
            # unsupported kwargs; the unguarded boundary would raise.
            self._use_kernel(old_wheel_mega_mhc)
            self.assertIsNone(
                self.ns["try_mhc_mega_boundary"](
                    *inputs(),
                    1e-6,
                    1e-6,
                    1e-6,
                    10,
                    y_fp8=y_fp8,
                    y_token_sf=y_token_sf,
                )
            )
            with self.assertRaises(TypeError):
                self.ns["mhc_mega_boundary"](
                    *inputs(),
                    1e-6,
                    1e-6,
                    1e-6,
                    10,
                    y_fp8=y_fp8,
                    y_token_sf=y_token_sf,
                )

    def test_invalid_fp4_or_token_pairs_decline(self):
        with self.env.override(True):
            self.ns["_is_sail"] = True
            self.ns["get_device_sm"] = lambda: 89
            self._use_kernel(new_wheel_mega_mhc)
            y_fp8 = Tensor((65, 5120), "fp8")
            y_token_sf = Tensor((65, 1), "fp32")
            y_fp4 = Tensor((65, 2560), "uint8")
            y_fp4_sf = Tensor((65, 80), "uint16")
            cases = [
                {"y_fp4": y_fp4},
                {"y_fp4_sf": y_fp4_sf},
                {"y_fp4": y_fp4, "y_fp4_sf": Tensor((65, 80), "uint8")},
                {"y_fp8": y_fp8, "y_fp4": y_fp4, "y_fp4_sf": y_fp4_sf},
                {"y_token_sf": y_token_sf},
                {"y_fp8": y_fp8, "y_token_sf": Tensor((65, 2), "fp32")},
            ]
            for kwargs in cases:
                with self.subTest(kwargs=sorted(kwargs)):
                    self.assertIsNone(
                        self.ns["try_mhc_mega_boundary"](
                            *inputs(), 1e-6, 1e-6, 1e-6, 10, **kwargs
                        )
                    )

    def test_shared_expert_capability_probe(self):
        with self.env.override(True):
            self.ns["_is_sail"] = True
            self.ns["get_device_sm"] = lambda: 89
            self._use_kernel(new_wheel_mega_mhc)
            self.assertTrue(self.ns["mega_mhc_supports_shared_expert"]())
            self.assertTrue(self.ns["_mega_mhc_has_kwargs"]("shared_expert"))
            self._use_kernel(old_wheel_mega_mhc)
            self.assertFalse(self.ns["mega_mhc_supports_shared_expert"]())
            # 810E (SM80) and non-SAIL never expose the shared_expert kwarg.
            self.ns["get_device_sm"] = lambda: 80
            self._use_kernel(new_wheel_mega_mhc)
            self.assertFalse(self.ns["mega_mhc_supports_shared_expert"]())
            self.ns["get_device_sm"] = lambda: 89
            self.ns["_is_sail"] = False
            self._use_kernel(new_wheel_mega_mhc)
            self.assertFalse(self.ns["mega_mhc_supports_shared_expert"]())

    def test_shared_expert_probe_falls_back_to_docstring(self):
        class DocKernel:
            def __call__(self, **kwargs):
                raise AssertionError("capability probe must not launch")

        def raising_signature(_):
            raise TypeError("no signature for builtin")

        with self.env.override(True):
            self.ns["_is_sail"] = True
            self.ns["get_device_sm"] = lambda: 89
            self.ns["inspect"] = SimpleNamespace(signature=raising_signature)
            DocKernel.__doc__ = "mega_mhc(..., shared_expert: Optional[Tensor])"
            self._use_kernel(DocKernel())
            self.assertTrue(self.ns["mega_mhc_supports_shared_expert"]())
            DocKernel.__doc__ = "mega_mhc(..., y_fp8: Optional[Tensor])"
            self._use_kernel(DocKernel())
            self.assertFalse(self.ns["mega_mhc_supports_shared_expert"]())

    def test_shared_expert_fusion_contract(self):
        with self.env.override(True):
            self.ns["_is_sail"] = True
            self.ns["get_device_sm"] = lambda: 89
            self._use_kernel(new_wheel_mega_mhc)
            can_fuse = self.ns["can_fuse_mega_mhc_shared_expert"]
            x = Tensor((65, 5120))
            good = Tensor((65, 5120))
            self.assertTrue(can_fuse(x, good, 20))
            misaligned = Tensor((65, 5120))
            misaligned.ptr = 8
            cases = [
                (x, None, 20),
                (x, good, 10),
                (Tensor((65, 4096)), Tensor((65, 4096)), 20),
                (x, Tensor((65, 5121)), 20),
                (x, Tensor((65, 5120), "fp32"), 20),
                (x, Tensor((65, 5120), device="cuda:1"), 20),
                (x, Tensor((65, 5120), contiguous=False), 20),
                (Tensor((65, 4, 5120)), Tensor((65, 4, 5120)), 20),
                (x, misaligned, 20),
            ]
            for xx, shared, iters in cases:
                with self.subTest(
                    x=xx.shape, shared=None if shared is None else shared.shape
                ):
                    self.assertFalse(can_fuse(xx, shared, iters))
            # An old wheel without the kwarg never fuses, even for valid tensors.
            self._use_kernel(old_wheel_mega_mhc)
            self.assertFalse(can_fuse(x, good, 20))

    def test_shared_expert_fusion_declines_under_compile(self):
        # Medium #1: data_ptr() is unsupported by Dynamo, so under torch.compile
        # the contract declines before touching it and keeps the regular path.
        with self.env.override(True):
            self.ns["_is_sail"] = True
            self.ns["get_device_sm"] = lambda: 89
            self._use_kernel(new_wheel_mega_mhc)
            can_fuse = self.ns["can_fuse_mega_mhc_shared_expert"]
            x = Tensor((65, 5120))
            shared = Tensor((65, 5120))
            shared.data_ptr = Mock(
                side_effect=AssertionError("data_ptr must not run under torch.compile")
            )
            compiler = self.ns["torch"].compiler
            with patch.object(compiler, "is_compiling", return_value=True):
                self.assertFalse(can_fuse(x, shared, 20))
            shared.data_ptr.assert_not_called()
            # Outside compile the same aligned contract fuses and reads data_ptr.
            self.assertTrue(can_fuse(x, Tensor((65, 5120)), 20))

    def test_try_boundary_forwards_and_guards_shared_expert(self):
        with self.env.override(True):
            self.ns["_is_sail"] = True
            self.ns["get_device_sm"] = lambda: 89
            calls = {}

            def record(**kwargs):
                calls.update(kwargs)

            record.__signature__ = inspect.signature(new_wheel_mega_mhc)
            self._use_kernel(record)
            shared = Tensor((65, 5120))
            result = self.ns["try_mhc_mega_boundary"](
                *inputs(), 1e-6, 1e-6, 1e-6, 20, shared_expert=shared
            )
            self.assertIsNotNone(result)
            self.assertIs(calls["shared_expert"], shared)
            # iters != 20 declines before any launch.
            calls.clear()
            self.assertIsNone(
                self.ns["try_mhc_mega_boundary"](
                    *inputs(), 1e-6, 1e-6, 1e-6, 10, shared_expert=shared
                )
            )
            self.assertEqual(calls, {})
            # Old wheel: the guarded entry declines; the unguarded one would raise.
            self._use_kernel(old_wheel_mega_mhc)
            self.assertIsNone(
                self.ns["try_mhc_mega_boundary"](
                    *inputs(), 1e-6, 1e-6, 1e-6, 20, shared_expert=shared
                )
            )
            with self.assertRaises(TypeError):
                self.ns["mhc_mega_boundary"](
                    *inputs(), 1e-6, 1e-6, 1e-6, 20, shared_expert=shared
                )


class StructStub:
    """Supply msgspec's constructor only; HcState methods/fields come from production."""

    def __init_subclass__(cls):
        dataclass(cls)


class Norm:
    cast_x_before_out_mul = False
    variance_size_override = None
    variance_epsilon = 1e-6

    def __init__(self):
        self.weight = Tensor((5120,))

    def __call__(self, x):
        return x


def mhc_namespace(namespace):
    runtime = SRC / "srt/runtime_context.py"
    flags_ns = load_definitions(
        runtime,
        ["LoRABatchLayout", "ForwardFlags"],
        {
            "contextmanager": contextmanager,
            "Enum": Enum,
            "auto": auto,
        },
    )
    flags = flags_ns["ForwardFlags"]()
    namespace.update(
        NamedTuple=NamedTuple,
        Tuple=Tuple,
        PPU_MHC_SHARED_FP8_TAG="_ppu_mhc_shared_token_fp8",
        msgspec=SimpleNamespace(Struct=StructStub),
        envs=ENV_NS["envs"],
        run_deferred_attn_stats_fork=lambda: None,
        get_forward=lambda: flags,
        get_parallel=lambda: SimpleNamespace(attn_dp_size=1),
        get_platform=lambda: SimpleNamespace(
            is_blackwell=False, is_sm90=False, is_sail=False
        ),
        DECODE_POST_COMBINE_MAX_ROWS=256,
        _is_hip=False,
        _is_npu=False,
        _is_xpu=False,
        MoEOutput=type("MoEOutputStub", (), {}),
        # Target-side quantized-handover helpers: this suite exercises the BF16
        # seam, so decline the MXFP8 pair and keep the normed rows in BF16.
        fused_mxfp8_rows=lambda rows: False,
        empty_deepgemm_mxfp8_pair=lambda *args: (None, None),
        mega_mhc_capabilities=lambda: (False, False),
        can_use_mega_mhc_token_fp8=lambda batch, rows: False,
        padded_extend_real_tokens=lambda rows, batch: None,
    )
    load_definitions(
        MHC,
        [
            "HcConfig",
            "HcSubLayer",
            "HcNormed",
            "HcQuantized",
            "HcTokenFP8Input",
            "AttnOutput",
            "HcPending",
            "HcState",
            "HcNextBoundary",
            "make_boundary",
            "accepts_shared_token_fp8",
            "combine",
            "combine_attention",
            "_combine",
            "post",
            "mix_stats",
            "fork_stats_stream",
            "supports_sail_decode_stats",
            "use_stats_stream",
            "_compute_triplet",
            "_mega_mhc_interleave_extend",
            "_mega_mhc_megamoe_backend",
            "_mega_mhc_in_prefill_graph_scope",
            "_mega_mhc_cp_prefill_batch",
            "_can_use_mega_mhc",
            "_can_use_decode_post_combine",
            "_post_fusion",
            "run_attn_post",
            "run_moe_post",
        ],
        namespace,
    )
    namespace["_mega_mhc_interleave_extend"] = lambda forward_batch: True
    namespace["_mega_mhc_megamoe_backend"] = lambda: True
    namespace["_mega_mhc_in_prefill_graph_scope"] = lambda: False
    return namespace


class TestMegaMHCState(MegaMHCFixture, CustomTestCase):
    def setUp(self):
        super().setUp()
        self.ns = mhc_namespace(self.ns)
        self.cfg = self.ns["HcConfig"](4, 10, 1e-6, 1e-6, 5120, True, False)
        args = inputs()
        self.hc = self.ns["HcSubLayer"](self.cfg, *args[5:8], Norm())
        self.next = self.ns["make_boundary"](
            self.hc.norm, accepts_mxfp8=False, hc=self.hc, extend=True
        )
        self.mix = Mock(
            side_effect=lambda hc, residual, **_: tuple(inputs(residual.shape[0])[2:5])
        )
        self.ns["_mix_stats_impl"] = self.mix
        kernels = ModuleType("sglang.kernels.ops.layernorm.mhc")
        kernels.mhc_combine = Mock(
            side_effect=lambda x, *args: Tensor((x.shape[0], 5120))
        )
        kernels.mhc_post = Mock(
            side_effect=lambda x, residual, *args: Tensor(residual.shape)
        )
        finalize = ModuleType(
            "sglang.srt.layers.quantization.mxfp4_flashinfer_trtllm_moe"
        )
        finalize.can_fuse_all_reduce = lambda *args: False
        modules = patch.dict(
            sys.modules, {kernels.__name__: kernels, finalize.__name__: finalize}
        )
        modules.start()
        self.addCleanup(modules.stop)
        self.kernels = kernels

    def boundary(self, args=None, next_boundary=True, shared=None):
        args = inputs() if args is None else args
        return self.ns["_post_fusion"](
            self.hc,
            *args[:2],
            tuple(args[2:5]),
            self.next if next_boundary else None,
            self.batch,
            shared=shared,
        )

    def test_routed_mxfp4_boundary_tags_normalized_rows_only_when_unpadded(self):
        self.backend.mega_mhc.__doc__ = "mega_mhc(..., y_fp4: Tensor, y_fp4_sf: Tensor)"
        self.backend.mega_mhc.__signature__ = inspect.signature(new_wheel_mega_mhc)
        self.ns["mega_mhc_capabilities"] = lambda: (False, True)
        self.backend._C.mega_moe_supports_prequant_fp4 = True
        self.ns["_supports_routed_mxfp4_backend"].cache_clear()
        self.cfg = self.cfg._replace(sinkhorn_iters=20)
        self.hc = self.hc._replace(cfg=self.cfg)
        buf = object()
        y_fp4 = Tensor((192, 2560), "uint8")
        y_fp4_sf = Tensor((192, 160), "uint8")
        self.next = self.next._replace(
            hc=self.hc,
            ppu_routed_mxfp4_target=lambda rows, dev: (buf, y_fp4, y_fp4_sf),
        )
        with (
            self.env.override(True),
            self.ns["envs"].SGLANG_OPT_DSV41_MEGA_MHC_ROUTED_MXFP4.override(True),
        ):
            state = self.boundary(inputs(192))
            self.assertEqual(
                getattr(state.input.rows, "_ppu_mhc_routed_mxfp4", None),
                (buf, 192, y_fp4_sf),
            )
            # Padded extend declines routed MXFP4 emission cleanly
            self.backend.mega_mhc.reset_mock()
            with patch.dict(
                self.ns, {"padded_extend_real_tokens": lambda rows, batch: 128}
            ):
                state_padded = self.boundary(inputs(192))
            self.assertIsNone(
                getattr(state_padded.input.rows, "_ppu_mhc_routed_mxfp4", None)
            )
            self.assertNotIn("y_fp4", self.backend.mega_mhc.call_args.kwargs)

    def test_routed_mxfp4_unsupported_iterations_keep_bf16_boundary(self):
        allocator = Mock(
            return_value=(
                object(),
                Tensor((192, 2560), "uint8"),
                Tensor((192, 160), "uint8"),
            )
        )
        self.next = self.next._replace(ppu_routed_mxfp4_target=allocator)
        graph_utils = ModuleType("sglang.srt.layers.attention.graph_utils")
        graph_utils.padded_extend_real_tokens = lambda rows, batch: None
        with (
            self.env.override(True),
            self.ns["envs"].SGLANG_OPT_DSV41_MEGA_MHC_ROUTED_MXFP4.override(True),
            patch.dict(sys.modules, {graph_utils.__name__: graph_utils}),
        ):
            self.boundary(inputs(192))
        allocator.assert_not_called()
        self.backend.mega_mhc.assert_called_once()
        self.assertNotIn("y_fp4", self.backend.mega_mhc.call_args.kwargs)

    def test_precomputed_stats_join_deferred_stream(self):
        args = inputs()
        precomputed = tuple(args[2:5])
        stats_stream = object()
        events = []
        self.ns["run_deferred_attn_stats_fork"] = lambda: events.append("fork")
        self.ns["torch"].cuda = SimpleNamespace(
            current_stream=lambda: SimpleNamespace(
                wait_stream=lambda stream: events.append(stream)
            )
        )

        coefficients = self.ns["_compute_triplet"](
            self.hc, args[1], stats_stream, precomputed
        )

        self.assertIs(coefficients, precomputed)
        self.mix.assert_not_called()
        self.assertEqual(events, ["fork", stats_stream])

    def test_read_forks_only_for_independent_stats(self):
        args = inputs()
        precomputed = tuple(args[2:5])
        stats_stream = Mock()
        self.ns["torch"].cuda = SimpleNamespace(current_stream=object)
        self.ns["is_in_prefill_graph_scope"] = lambda: False
        self.ns["mhc"] = SimpleNamespace(**self.ns)
        load_definitions(BOUNDARY, ["ReadState"], self.ns)
        read = load_method("HcReadCall", "read", self.ns, BOUNDARY)
        call = SimpleNamespace(
            attention=True,
            batch=self.batch,
            call=None,
            layer=SimpleNamespace(
                boundary_pre_from_prev=True,
                hc_cfg=self.cfg,
                hc_stats_stream=stats_stream,
                attn_hc=self.hc,
                self_attn=SimpleNamespace(
                    use_mega_attention=False,
                    accepts_mxfp8_swizzled_input=lambda: False,
                ),
            ),
        )
        self.batch.forward_mode.is_target_verify = lambda: True
        for sm in (89, 100):
            with self.subTest(sm=sm):
                self.ns["get_platform"] = lambda sm=sm: SimpleNamespace(
                    device_sm=sm, is_sail=sm == 89, is_sm90=False
                )
                for stats in (precomputed, None):
                    stats_stream.reset_mock()
                    residual = self.ns["HcState"](
                        args[1], args[2], self.ns["HcNormed"](args[0]), stats
                    )
                    _, carry = read(call, residual, self.hc.norm)
                    self.assertIs(carry.stats, stats)
                    self.assertIs(
                        carry.stats_stream, stats_stream if stats is None else None
                    )
                    self.assertEqual(
                        stats_stream.wait_stream.call_count, int(stats is None)
                    )

    def test_two_boundaries_use_hcstate_stats_once(self):
        namespace = self.ns
        layer = SimpleNamespace(
            hc_cfg=self.cfg,
            attn_hc=self.hc,
            ffn_hc=self.hc,
            local_boundary=self.next,
            next_boundary=self.next,
            _init_boundaries=lambda: None,
            _can_fuse_attn_mhc=False,
            _can_fuse_ffn_mhc=False,
            self_attn=SimpleNamespace(
                attn_tp_size=1,
                accepts_mxfp8_swizzled_input=lambda: False,
                maybe_use_decode_attn_tp=lambda batch: nullcontext(),
            ),
            mlp=SimpleNamespace(tp_size=1),
        )

        class Attention:
            attn_tp_size = 1
            accepts_mxfp8_swizzled_input = staticmethod(lambda: False)
            maybe_use_decode_attn_tp = staticmethod(lambda batch: nullcontext())

            def __call__(self, **kwargs):
                return Tensor(kwargs["x"].shape)

        layer.self_attn = Attention()
        layer._run_moe_ffn_dp_sync = lambda x, *args, **kwargs: Tensor(x.shape)
        namespace["mhc"] = SimpleNamespace(**namespace)
        namespace["can_fuse_all_reduce"] = lambda *args: False
        forward = load_method(
            "NonCudaDecoderMixin",
            "forward_hc_pre_from_prev",
            namespace,
            PLATFORM_STAGE,
        )
        initial = namespace["HcState"](Tensor((65, 4, 5120)), Tensor((65, 4), "fp32"))
        with self.env.override(True):
            state = forward(layer, None, initial, None, self.batch, None)
            self.assertIsNone(initial.streams)  # release empties aliases
            self.assertEqual(state.input.rows.shape, (65, 5120))
            self.assertIs(
                state.pre.source,
                self.backend.mega_mhc.call_args_list[0].kwargs["new_prev_mix"],
            )
            self.assertIs(
                state.stats[0].source,
                self.backend.mega_mhc.call_args_list[1].kwargs["new_prev_mix"],
            )
            self.assertEqual(self.mix.call_count, 1)
            self.assertEqual(self.kernels.mhc_combine.call_count, 1)
            carried = state.stats
            layer.next_boundary = None
            final = forward(layer, None, state, None, self.batch, None)
        self.assertIsNone(state.streams)
        self.assertIsNone(final.input)
        self.assertIsNone(final.stats)
        self.assertEqual(final.residual.shape, (65, 4, 5120))
        self.assertIs(
            self.backend.mega_mhc.call_args.kwargs["shifted_prev_mix"].source,
            carried[0],
        )
        self.assertEqual(self.mix.call_count, 1)
        self.assertEqual(self.kernels.mhc_combine.call_count, 1)
        self.assertEqual(self.kernels.mhc_post.call_count, 1)

    def test_state_gate_closes_non_ppu_cp_sp_unshifted_and_norm_seams(self):
        with self.env.override(True):
            for field, value in (
                ("cp_prefill", True),
                ("pre_from_prev", False),
                ("mult", 3),
            ):
                cfg = self.cfg._replace(**{field: value})
                self.assertFalse(self.ns["_can_use_mega_mhc"](cfg, self.batch))
            with self.ns["get_forward"]().scoped(sp_active=True):
                state = self.boundary()
                self.assertIsNone(state.input)
                self.assertIsNone(state.stats)
            for boundary in (
                None,
                self.next._replace(norm_fusable=False),
                self.next._replace(hc=None),
            ):
                self.next = boundary
                state = self.boundary()
                self.assertIsNone(state.input)
                self.assertIsNone(state.stats)
        self.backend.mega_mhc.assert_not_called()

    def test_ppu_cp_extend_preserves_shifted_state(self):
        self.ns["get_platform"] = lambda: SimpleNamespace(
            is_sail=True, is_blackwell=False, is_sm90=False
        )
        self.cfg = self.cfg._replace(cp_prefill=True)
        self.hc = self.hc._replace(cfg=self.cfg)
        self.next = self.next._replace(hc=self.hc)
        with self.env.override(True):
            self.assertFalse(self.ns["_can_use_mega_mhc"](self.cfg, None))
            self.assertTrue(self.ns["_can_use_mega_mhc"](self.cfg, self.batch))
            state = self.boundary()
            self.assertIsInstance(state.input, self.ns["HcNormed"])
            self.assertIsNotNone(state.stats)
        self.backend.mega_mhc.assert_called_once()

    def test_cp_prefill_strict_gate_only_controls_optional_fusion(self):
        cp_cfg = self.cfg._replace(cp_prefill=True, sinkhorn_iters=20)
        env = self.ns["envs"].SGLANG_OPT_DSV41_MEGA_MHC_CP_PREFILL
        self.backend.mega_mhc.__signature__ = inspect.signature(new_wheel_mega_mhc)
        self.ns["get_platform"] = lambda: SimpleNamespace(
            is_blackwell=False, is_sm90=False, is_sail=True
        )
        self.hc = self.hc._replace(cfg=cp_cfg)
        buf = object()
        fp4, fp4_sf = Tensor((65, 2560), "uint8"), Tensor((65, 160), "uint8")
        allocate = Mock(return_value=(buf, fp4, fp4_sf))
        direct_buffer = Mock(return_value=None)
        fake_mega = ModuleType("sglang.srt.layers.moe.mega_moe")
        fake_mega.MegaMoeFp4Input = type("MegaMoeFp4Input", (), {})
        self.next = self.next._replace(
            hc=self.hc,
            accepts_token_fp8=True,
            mega_moe_input=direct_buffer,
            ppu_routed_mxfp4_target=allocate,
        )
        probe = Mock(return_value=(True, True))
        self.ns["mega_mhc_capabilities"] = probe
        self.ns["can_use_mega_mhc_token_fp8"] = lambda *args: True
        fused = self.ns["try_mhc_mega_boundary"] = Mock(
            side_effect=lambda *args, **kwargs: (
                Tensor((65, 4, 5120)),
                Tensor((65, 5120)),
                tuple(Tensor((65, 4), "fp32") for _ in range(3)),
            )
        )
        with (
            self.env.override(True),
            patch.dict(sys.modules, {fake_mega.__name__: fake_mega}),
        ):
            for interleave, megamoe, graph, enabled, optional in (
                (True, True, False, True, True),
                (False, True, False, True, False),
                (True, False, False, True, False),
                (True, True, True, True, False),
                (True, True, False, False, False),
            ):
                with (
                    self.subTest(
                        interleave=interleave,
                        megamoe=megamoe,
                        graph=graph,
                        enabled=enabled,
                    ),
                    env.override(enabled),
                ):
                    self.ns["_mega_mhc_interleave_extend"] = lambda _: interleave
                    self.ns["_mega_mhc_megamoe_backend"] = lambda: megamoe
                    self.ns["_mega_mhc_in_prefill_graph_scope"] = lambda: graph
                    args = inputs()
                    routed, shared = args[0], Tensor((65, 5120))
                    for mock in (fused, probe, allocate, direct_buffer):
                        mock.reset_mock()
                    self.assertTrue(self.ns["_can_use_mega_mhc"](cp_cfg, self.batch))
                    self.assertEqual(
                        self.ns["_mega_mhc_cp_prefill_batch"](self.batch), optional
                    )
                    state = self.boundary(args, shared=shared if optional else None)
                    fused.assert_called_once()
                    kwargs = fused.call_args.kwargs
                    if optional:
                        probe.assert_called_once()
                        allocate.assert_called_once()
                        direct_buffer.assert_called_once()
                        self.assertIsInstance(state.input, self.ns["HcQuantized"])
                        self.assertIsNotNone(kwargs["y_fp8"])
                        self.assertIs(kwargs["y_fp4"], fp4)
                        self.assertIs(kwargs["shared_expert"], shared)
                    else:
                        probe.assert_not_called()
                        allocate.assert_not_called()
                        direct_buffer.assert_not_called()
                        self.assertIsInstance(state.input, self.ns["HcNormed"])
                        for name in (
                            "y_fp8",
                            "y_gemm_sf",
                            "y_token_sf",
                            "y_fp4",
                            "y_fp4_sf",
                            "moe_input",
                            "shared_expert",
                        ):
                            self.assertIsNone(kwargs[name], name)
                    self.assertEqual(getattr(routed, "adds", []), [])
            self.assertFalse(self.ns["_mega_mhc_cp_prefill_batch"](None))

    def test_decline_preserves_pure_post_and_nvidia_combined_fallback(self):
        args = inputs()
        args[5] = Tensor((24, 20480), "fp32", contiguous=False)
        self.hc = self.hc._replace(fn=args[5])
        self.next = self.next._replace(hc=self.hc)
        with self.env.override(True):
            state = self.boundary(args)
            self.assertIs(state.pre, args[2])
            self.assertIsNone(state.input)
            self.assertIsNone(state.stats)
            self.assertEqual(state.residual.shape, args[1].shape)
            combined = ModuleType(
                "sglang.kernels.ops.layernorm.mhc_post_combine_norm_prefill"
            )
            updated, normalized = Tensor((4096, 4, 5120)), Tensor((4096, 5120))
            combined.mhc_post_combine_norm_prefill = lambda *args: (updated, normalized)
            self.ns["get_platform"] = lambda: SimpleNamespace(
                is_blackwell=True, is_sm90=False
            )
            with patch.dict(sys.modules, {combined.__name__: combined}):
                state = self.boundary(inputs(4096))
            self.assertIs(state.residual, updated)
            self.assertIs(state.input.rows, normalized)
            self.assertIsNone(state.stats)
        self.backend.mega_mhc.assert_not_called()

    def test_decode_verify_boundaries_reuse_carried_pre_and_next_stats(self):
        env = self.ns["envs"].SGLANG_OPT_DSV41_MEGA_MHC_DECODE
        self.next = self.next._replace(extend=False)
        self.batch.forward_mode.is_extend_without_speculative = lambda: False
        with env.override(True):
            for verify in (False, True):
                self.batch.forward_mode.is_decode = lambda: not verify
                self.batch.forward_mode.is_target_verify = lambda: verify
                args = inputs(rows=3)
                state = self.boundary(args)
                self.assertIs(state.pre, args[2])
                self.assertIsInstance(state.input, self.ns["HcNormed"])
                self.assertIsNotNone(state.stats)
                self.assertIs(
                    self.backend.mega_mhc.call_args.kwargs["shifted_prev_mix"].source,
                    args[2],
                )
        self.assertEqual(self.backend.mega_mhc.call_count, 2)
        self.kernels.mhc_post.assert_not_called()

    def test_verify_seam_follows_decode_flag(self):
        self.next = self.next._replace(extend=False)
        self.batch.forward_mode.is_extend_without_speculative = lambda: False
        self.batch.forward_mode.is_target_verify = lambda: True
        env = ENV_NS["envs"].SGLANG_OPT_DSV41_MEGA_MHC_DECODE
        with env.override(False):
            self.assertIsNone(self.boundary().stats)
        with env.override(True):
            self.assertIsNotNone(self.boundary().stats)
        self.backend.mega_mhc.assert_called_once()

    def test_missing_api_and_decode_keep_original_state_chain(self):
        args = inputs()
        with self.env.override(False):
            disabled = self.boundary(args)
        self.assertIs(disabled.pre, args[2])
        self.assertIsNone(disabled.input)
        self.assertIsNone(disabled.stats)
        with self.env.override(True):
            self.batch.forward_mode.is_extend_without_speculative = lambda: False
            decode = self.boundary(args)
            self.assertIs(decode.pre, args[2])
            self.assertIsNone(decode.input)
            self.assertIsNone(decode.stats)
            self.batch.forward_mode.is_extend_without_speculative = lambda: True
            self.backend.mega_mhc = None
            self.ns["_mega_mhc_kernel"].cache_clear()
            with self.assertLogs("test.mega_mhc", level="WARNING"):
                missing = self.boundary(args)
            self.assertIs(missing.pre, args[2])
            self.assertIsNone(missing.input)
            self.assertIsNone(missing.stats)
            self.assertEqual(missing.residual.shape, args[1].shape)
        self.assertEqual(self.kernels.mhc_post.call_count, 3)

    def test_tail_narrows_token_fp8_pair_and_drops_mxfp8(self):
        def take(tensor):
            return Tensor((3, *tensor.shape[1:]), tensor.dtype, tensor.device)

        values = Tensor((65, 5120), "fp8")
        scale = Tensor((65, 1), "fp32")
        pair = self.ns["HcTokenFP8Input"](values, scale, "bf16")
        quantized = self.ns["HcState"](
            Tensor((65, 4, 5120)),
            None,
            self.ns["HcQuantized"](Tensor((65, 5120)), pair),
            None,
        )
        narrowed = quantized.take_rows(take)
        self.assertIsInstance(narrowed.input.pair, self.ns["HcTokenFP8Input"])
        self.assertEqual(narrowed.input.pair.values.shape, (3, 5120))
        self.assertEqual(narrowed.input.pair.scale.shape, (3, 1))

        mxfp8 = self.ns["HcState"](
            Tensor((65, 4, 5120)),
            None,
            self.ns["HcQuantized"](Tensor((65, 5120)), (values, scale)),
            None,
        )
        self.assertIsNone(mxfp8.take_rows(take).input)

    def test_tail_drops_megamoe_and_shared_tags_with_normed_rows(self):
        rows = Tensor((65, 5120))
        rows.mega_tag = "mega"
        rows.shared_tag = "shared"
        state = self.ns["HcState"](
            Tensor((65, 4, 5120)), None, self.ns["HcNormed"](rows), None
        )
        narrowed = state.take_rows(lambda t: Tensor((3, *t.shape[1:])))
        self.assertEqual(narrowed.input.rows.shape, (3, 5120))
        self.assertFalse(hasattr(narrowed.input.rows, "mega_tag"))
        self.assertFalse(hasattr(narrowed.input.rows, "shared_tag"))

    def _three_output_next(self, *, accepts_token, accepts_shared, mega_input):
        self.ns["mega_mhc_capabilities"] = lambda: (True, True)
        self.ns["can_use_mega_mhc_token_fp8"] = lambda batch, rows: True
        self.ns["padded_extend_real_tokens"] = lambda rows, batch: None
        return self.next._replace(
            accepts_token_fp8=accepts_token,
            accepts_shared_token_fp8=accepts_shared,
            mega_moe_input=mega_input,
        )

    def test_post_fusion_writes_shared_token_fp8_and_routed_mxfp4_together(self):
        with self.env.override(True):
            from types import ModuleType

            fake_mega = ModuleType("sglang.srt.layers.moe.mega_moe")

            class MegaMoeFp4Input:
                def __init__(self, buf, num_tokens, y_fp4, y_fp4_sf):
                    self.buf, self.num_tokens = buf, num_tokens
                    self.y_fp4, self.y_fp4_sf = y_fp4, y_fp4_sf

                def mark(self, rows):
                    setattr(
                        rows, "_mega_moe_input_in_buffer", (self.buf, self.num_tokens)
                    )

            fake_mega.MegaMoeFp4Input = MegaMoeFp4Input
            y_fp4 = Tensor((65, 2560), "uint8")
            y_fp4_sf = Tensor((65, 80), "uint16")
            buf = object()
            self.next = self._three_output_next(
                accepts_token=False,
                accepts_shared=True,
                mega_input=lambda y: MegaMoeFp4Input(buf, 65, y_fp4, y_fp4_sf),
            )
            updated = Tensor((65, 4, 5120))
            normalized = Tensor((65, 5120))
            stats = tuple(Tensor((65, 4), "fp32") for _ in range(3))
            self.ns["try_mhc_mega_boundary"] = Mock(
                return_value=(updated, normalized, stats)
            )
            with patch.dict(sys.modules, {fake_mega.__name__: fake_mega}):
                state = self.boundary()
            kwargs = self.ns["try_mhc_mega_boundary"].call_args.kwargs
            self.assertIsNotNone(kwargs["y_token_sf"])
            self.assertIs(kwargs["y_fp4"], y_fp4)
            self.assertIs(kwargs["y_fp4_sf"], y_fp4_sf)
            self.assertIsNone(kwargs["y_gemm_sf"])
            self.assertIsInstance(state.input, self.ns["HcNormed"])
            self.assertEqual(
                getattr(state.input.rows, "_mega_moe_input_in_buffer"), (buf, 65)
            )
            shared = getattr(state.input.rows, "_ppu_mhc_shared_token_fp8")
            self.assertIs(shared.values, kwargs["y_fp8"])
            self.assertIs(shared.scale, kwargs["y_token_sf"])

    def test_post_fusion_token_fp8_feeds_attention_projection(self):
        with self.env.override(True):
            self.next = self._three_output_next(
                accepts_token=True, accepts_shared=False, mega_input=None
            )
            normalized = Tensor((65, 5120))
            self.ns["try_mhc_mega_boundary"] = Mock(
                return_value=(
                    Tensor((65, 4, 5120)),
                    normalized,
                    tuple(Tensor((65, 4), "fp32") for _ in range(3)),
                )
            )
            state = self.boundary()
            kwargs = self.ns["try_mhc_mega_boundary"].call_args.kwargs
            self.assertIsNotNone(kwargs["y_token_sf"])
            self.assertIsNone(kwargs["y_fp4"])
            self.assertIsInstance(state.input, self.ns["HcQuantized"])
            self.assertIsInstance(state.input.pair, self.ns["HcTokenFP8Input"])
            self.assertIs(state.input.pair.values, kwargs["y_fp8"])

    def test_post_fusion_token_fp8_declines_when_extend_rows_are_trimmed(self):
        with self.env.override(True):
            self.next = self._three_output_next(
                accepts_token=True, accepts_shared=False, mega_input=None
            )
            normalized = Tensor((65, 5120))
            self.ns["try_mhc_mega_boundary"] = Mock(
                return_value=(
                    Tensor((65, 4, 5120)),
                    normalized,
                    tuple(Tensor((65, 4), "fp32") for _ in range(3)),
                )
            )
            # TP-padded extend runs attention on its real-row prefix only, so a
            # full-row token-FP8 pair would go unread.
            self.ns["padded_extend_real_tokens"] = lambda rows, batch: rows - 8
            state = self.boundary()
            kwargs = self.ns["try_mhc_mega_boundary"].call_args.kwargs
            self.assertIsNone(kwargs["y_token_sf"])
            self.assertIsNone(kwargs["y_fp8"])
            self.assertIsInstance(state.input, self.ns["HcNormed"])
            self.assertIs(state.input.rows, normalized)

            # Without trimming the same boundary emits the token-FP8 pair.
            self.ns["padded_extend_real_tokens"] = lambda rows, batch: None
            state = self.boundary()
            kwargs = self.ns["try_mhc_mega_boundary"].call_args.kwargs
            self.assertIsNotNone(kwargs["y_token_sf"])
            self.assertIsNotNone(kwargs["y_fp8"])
            self.assertIsInstance(state.input, self.ns["HcQuantized"])
            self.assertIsInstance(state.input.pair, self.ns["HcTokenFP8Input"])
            self.assertIs(state.input.pair.values, kwargs["y_fp8"])

    def test_post_fusion_old_wheel_and_partial_hit_keep_bf16(self):
        with self.env.override(True):
            from types import ModuleType

            fake_mega = ModuleType("sglang.srt.layers.moe.mega_moe")
            fake_mega.MegaMoeFp4Input = type("MegaMoeFp4Input", (), {})
            self.ns["mega_mhc_capabilities"] = lambda: (False, False)
            self.ns["can_use_mega_mhc_token_fp8"] = lambda batch, rows: True
            self.ns["padded_extend_real_tokens"] = lambda rows, batch: None
            self.next = self.next._replace(
                accepts_shared_token_fp8=True,
                mega_moe_input=lambda y: None,
            )
            normalized = Tensor((65, 5120))
            self.ns["try_mhc_mega_boundary"] = Mock(
                return_value=(
                    Tensor((65, 4, 5120)),
                    normalized,
                    tuple(Tensor((65, 4), "fp32") for _ in range(3)),
                )
            )
            with patch.dict(sys.modules, {fake_mega.__name__: fake_mega}):
                state = self.boundary()
            kwargs = self.ns["try_mhc_mega_boundary"].call_args.kwargs
            self.assertIsNone(kwargs["y_token_sf"])
            self.assertIsNone(kwargs["y_fp4"])
            self.assertIs(state.input.rows, normalized)
            self.assertFalse(hasattr(normalized, "_ppu_mhc_shared_token_fp8"))

    def _shared_boundary(self, shared, *, can_fuse, try_result, next_boundary=True):
        self.ns["can_fuse_mega_mhc_shared_expert"] = lambda x, s, iters: can_fuse
        self.ns["try_mhc_mega_boundary"] = Mock(return_value=try_result)
        args = inputs()
        state = self.ns["_post_fusion"](
            self.hc,
            args[0],
            args[1],
            tuple(args[2:5]),
            self.next if next_boundary else None,
            self.batch,
            shared,
        )
        return args, state

    def test_post_fusion_folds_shared_into_mega_boundary(self):
        with self.env.override(True):
            updated, normalized = Tensor((65, 4, 5120)), Tensor((65, 5120))
            stats = tuple(Tensor((65, 4), "fp32") for _ in range(3))
            shared = Tensor((65, 5120))
            args, state = self._shared_boundary(
                shared, can_fuse=True, try_result=(updated, normalized, stats)
            )
            kwargs = self.ns["try_mhc_mega_boundary"].call_args.kwargs
            self.assertIs(kwargs["shared_expert"], shared)
            # The kernel owns the add; the routed rows are never touched in place.
            self.assertFalse(hasattr(args[0], "adds"))
            self.assertIsInstance(state.input, self.ns["HcNormed"])
            self.assertIs(state.residual, updated)

    def test_shared_contract_failure_still_hits_mega_boundary(self):
        # Regression: a failed shared contract must add non-inplace and STILL fuse
        # the MegaMHC boundary, not demote the whole seam to the plain mHC post.
        with self.env.override(True):
            updated, normalized = Tensor((65, 4, 5120)), Tensor((65, 5120))
            stats = tuple(Tensor((65, 4), "fp32") for _ in range(3))
            shared = Tensor((65, 5120))
            args, state = self._shared_boundary(
                shared, can_fuse=False, try_result=(updated, normalized, stats)
            )
            # The producer's routed rows stay untouched; a fresh routed+shared
            # tensor rides into the boundary so the seam still hits.
            self.assertFalse(hasattr(args[0], "adds"))
            fused_x = self.ns["try_mhc_mega_boundary"].call_args.args[0]
            self.assertIs(fused_x.source, args[0])
            self.assertEqual(fused_x.adds, [shared])
            kwargs = self.ns["try_mhc_mega_boundary"].call_args.kwargs
            self.assertIsNone(kwargs["shared_expert"])
            self.assertIsNotNone(state.input)
            self.assertIs(state.residual, updated)

    def test_declined_or_closed_seam_adds_shared_exactly_once(self):
        with self.env.override(True):
            shared = Tensor((65, 5120))
            args, state = self._shared_boundary(shared, can_fuse=True, try_result=None)
            # Non-inplace: the routed rows are never mutated; the plain post sees
            # a fresh routed+shared tensor added exactly once.
            self.assertFalse(hasattr(args[0], "adds"))
            posted = self.kernels.mhc_post.call_args.args[0]
            self.assertIs(posted.source, args[0])
            self.assertEqual(posted.adds, [shared])
            self.assertIsNone(state.input)
            self.kernels.mhc_post.assert_called_once()
            # A closed seam (next=None) takes the same single explicit add.
            self.kernels.mhc_post.reset_mock()
            shared2 = Tensor((65, 5120))
            args2, state2 = self._shared_boundary(
                shared2, can_fuse=True, try_result=None, next_boundary=False
            )
            self.assertFalse(hasattr(args2[0], "adds"))
            posted2 = self.kernels.mhc_post.call_args.args[0]
            self.assertIs(posted2.source, args2[0])
            self.assertEqual(posted2.adds, [shared2])
            self.assertIsNone(state2.input)
            self.kernels.mhc_post.assert_called_once()

    def test_tail_narrows_norm_and_stats_engram_drops_both(self):
        args = inputs()
        with self.env.override(True):
            state = self.boundary(args)

        def take(tensor):
            selected = Tensor((3, *tensor.shape[1:]), tensor.dtype, tensor.device)
            selected.source = tensor
            return selected

        tail = state.take_rows(take)
        self.assertEqual(tail.residual.shape[0], 3)
        self.assertIs(tail.pre.source, state.pre)
        self.assertIs(tail.input.rows.source, state.input.rows)
        for selected, original in zip(tail.stats, state.stats):
            self.assertEqual(selected.shape[0], 3)
            self.assertIs(selected.source, original)
        rewritten = tail.with_residual(Tensor((3, 4, 5120)))
        self.assertIs(rewritten.pre, tail.pre)
        self.assertIsNone(rewritten.input)
        self.assertIsNone(rewritten.stats)
        quantized = self.ns["HcState"](
            state.residual,
            state.pre,
            self.ns["HcQuantized"](state.input.rows, object()),
            state.stats,
        )
        narrowed = quantized.take_rows(take)
        self.assertIsNone(narrowed.input)
        self.assertEqual(narrowed.stats[0].shape[0], 3)

    def test_actual_model_loop_preserves_tail_and_engram_state_lifecycle(self):
        for tail_start, engram_index in ((None, None), (2, None), (None, 1)):
            with self.subTest(tail_start=tail_start, engram_index=engram_index):
                ns = self.ns.copy()
                ns.update(
                    mhc=SimpleNamespace(**self.ns),
                    _is_cuda=False,
                    nullcontext=nullcontext,
                    is_cp_active=lambda batch: False,
                    is_in_breakable_cuda_graph=lambda: False,
                    check_cuda_graph_backend=lambda *args: True,
                    Phase=SimpleNamespace(PREFILL=0),
                    Backend=SimpleNamespace(TC_PIECEWISE=0),
                )
                take = lambda t: Tensor((3, *t.shape[1:]), t.dtype, t.device)
                tail = SimpleNamespace(
                    rows=take, cp_metadata=None, positions=None, scatter_indices=None
                )
                backend = SimpleNamespace(
                    tail_forward_metadata=SimpleNamespace(late_layer_tail=tail),
                    enter_late_layer_tail=lambda batch: object(),
                    exit_late_layer_tail=lambda *args: None,
                )
                ns["get_attn_backend"] = lambda: backend
                seen = []

                class Engram:
                    layer_hash_index = 0

                    def __call__(self, residual, *args, **kwargs):
                        return Tensor(residual.shape)

                def forward(layer, **kwargs):
                    state = kwargs["state"]
                    seen.append((state.residual.shape[0], state.input, state.stats))
                    rows = state.residual.shape[0]
                    return self.ns["HcState"](
                        state.residual,
                        Tensor((rows, 4), "fp32"),
                        self.ns["HcNormed"](Tensor((rows, 5120))),
                        tuple(inputs(rows)[2:5]),
                    )

                layers = [
                    SimpleNamespace(
                        hc_cfg=self.cfg,
                        engram=Engram() if i == engram_index else None,
                        forward_hc_pre_from_prev=MethodType(forward, object()),
                    )
                    for i in range(3)
                ]
                model = SimpleNamespace(
                    pp_group=SimpleNamespace(world_size=1),
                    engram_wkv_stream=None,
                    engram_hasher=(lambda *args: object())
                    if engram_index is not None
                    else None,
                    late_layer_start=tail_start,
                    start_layer=0,
                    end_layer=3,
                    layers=layers,
                    config=SimpleNamespace(
                        model_type="deepseek_v41", vision_n_layers=0
                    ),
                    decoder_replay_tail=None,
                    tail_writes_source_kv=False,
                    _check_late_layer_tail_readers=lambda batch, tail: None,
                )

                class HashIDs:
                    def __getitem__(self, key):
                        return None

                if engram_index is not None:
                    model.engram_hasher = lambda *args: HashIDs()
                loop = load_method(
                    "DeepseekV4Model", "_forward_layers_hc_pre_from_prev", ns
                )
                batch = SimpleNamespace(
                    forward_mode=SimpleNamespace(
                        is_extend=lambda: True,
                        is_extend_without_speculative=lambda: True,
                    ),
                    input_ids=None,
                )
                result = loop(
                    model,
                    None,
                    Tensor((65, 4, 5120)),
                    batch,
                    Tensor((65,)),
                    Tensor((65,)),
                    False,
                    [],
                )
                self.assertIsNone(seen[0][1])
                if tail_start is not None:
                    self.assertEqual(result[0].shape[0], 3)
                    self.assertIs(result[2], tail)
                    self.assertEqual(seen[2][1].rows.shape[0], 3)
                    self.assertEqual(seen[2][2][0].shape[0], 3)
                elif engram_index is not None:
                    self.assertIsNone(seen[1][1])
                    self.assertIsNone(seen[1][2])
                    self.assertIsNotNone(seen[2][1])
                else:
                    self.assertIsNotNone(seen[1][1])
                    self.assertIsNotNone(seen[2][2])


if __name__ == "__main__":
    unittest.main()
