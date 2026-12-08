"""AST-isolated CPU dispatch/state regressions for shifted MegaMHC.

Execute the actual HcState and pre/post orchestration, with tensor/kernel and
msgspec dependencies stubbed. Hardware acceptance tests live in
test/registered/ppu/test_dsv41_mega_mhc_ppu.py.
"""

import ast
import functools
import logging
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
MEGA_MOE = SRC / "srt/layers/moe/mega_moe.py"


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
        self.added = []

    def is_contiguous(self):
        return self.contiguous

    def data_ptr(self):
        return 16

    def add_(self, other):
        self.added.append(other)
        return self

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


def adapter_namespace():
    namespace = {
        "torch": SimpleNamespace(
            Tensor=Tensor,
            bfloat16="bf16",
            float32="fp32",
            float8_e4m3fn="fp8",
            empty_like=lambda t, dtype=None: Tensor(
                t.shape, dtype or t.dtype, t.device
            ),
            uint8="u8",
            empty=lambda shape, **kw: Tensor(shape, kw["dtype"], kw["device"]),
        ),
        "functools": functools,
        "logger": logging.getLogger("test.mega_mhc"),
        "envs": ENV_NS["envs"],
        "ENABLE_JIT_DEEPGEMM": True,
        "get_device_sm": lambda: 89,
        "_is_sail": True,
        "get_platform": lambda: SimpleNamespace(is_sail=namespace["_is_sail"]),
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


class MegaMHCFixture:
    def setUp(self):
        self.ns = adapter_namespace()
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
    def test_256_row_verify_shared_add_requires_opt_in_and_backend_capability(self):
        gate = self.ns["can_defer_mega_mhc_shared_add"]
        envs = self.ns["envs"]
        self.batch.forward_mode.is_target_verify = lambda: True
        x = Tensor((256, 5120))
        with envs.SGLANG_OPT_DSV41_MEGA_MHC_DECODE.override(True):
            self.assertFalse(gate(self.batch, x, 20))
            with envs.SGLANG_EXPERIMENT_PPU_MHC_SHARED_ADD.override(True):
                self.assertFalse(gate(self.batch, x, 20))
                self.backend._C.mega_mhc_supports_shared_expert_256 = True
                self.ns["_has_mega_mhc_shared_expert_256"].cache_clear()
                self.assertTrue(gate(self.batch, x, 20))
                self.assertFalse(gate(self.batch, Tensor((255, 5120)), 20))
                self.assertFalse(gate(self.batch, x, 10))
                self.batch.forward_mode.is_target_verify = lambda: False
                self.assertFalse(gate(self.batch, x, 20))
                self.ns["_is_sail"] = False
                self.batch.forward_mode.is_target_verify = lambda: True
                self.assertFalse(gate(self.batch, x, 20))

    def test_full_m_shared_add_and_routed_mxfp4_capability_gates(self):
        gate = self.ns["can_defer_mega_mhc_shared_add"]
        envs = self.ns["envs"]
        self.backend._C.mega_mhc_supports_shared_expert = True
        self.ns["_has_mega_mhc_shared_expert_any"].cache_clear()
        self.ns["_has_mega_mhc_shared_expert_256"].cache_clear()
        with (
            envs.SGLANG_EXPERIMENT_PPU_MHC_SHARED_ADD.override(True),
            envs.SGLANG_OPT_DSV41_MEGA_MHC_DECODE.override(True),
            envs.SGLANG_OPT_DSV41_MEGA_MHC_PREFILL.override(True),
        ):
            # Decode / Draft M=192
            self.batch.forward_mode.is_extend_without_speculative = lambda: False
            self.batch.forward_mode.is_decode = lambda: True
            self.assertTrue(gate(self.batch, Tensor((192, 5120)), 20))
            # Prefill M=4096 and M=32768
            self.batch.forward_mode.is_decode = lambda: False
            self.batch.forward_mode.is_extend_without_speculative = lambda: True
            self.assertTrue(gate(self.batch, Tensor((4096, 5120)), 20))
            self.assertTrue(gate(self.batch, Tensor((32768, 5120)), 20))
            self.assertFalse(gate(self.batch, Tensor((192, 4096)), 20))

        # Routed MXFP4 fusion requires y_fp4/y_fp4_sf binding + prequant_fp4 capability
        with envs.SGLANG_OPT_DSV41_MEGA_MHC_ROUTED_MXFP4.override(True):
            self.ns["supports_routed_mxfp4_fusion"].cache_clear()
            self.assertFalse(self.ns["supports_routed_mxfp4_fusion"]())
            self.backend.mega_mhc.__doc__ = "mega_mhc(..., y_fp4: Tensor, y_fp4_sf: Tensor)"
            self.backend._C.mega_moe_supports_prequant_fp4 = True
            self.ns["supports_routed_mxfp4_fusion"].cache_clear()
            self.assertTrue(self.ns["supports_routed_mxfp4_fusion"]())
            args = inputs(192)
            y_fp4 = Tensor((192, 2560), "u8")
            y_fp4_sf = Tensor((192, 160), "u8")
            res = self.ns["try_mhc_mega_boundary"](
                *args, 1e-6, 1e-6, 1e-6, 20,
                shared_expert=Tensor((192, 5120)),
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
        env = ENV_NS["envs"].SGLANG_OPT_DSV41_MEGA_MHC_PREFILL
        default = ENV_NS["_default_sail"]
        utils = ModuleType("sglang.srt.utils.device")
        with patch.dict(sys.modules, {utils.__name__: utils}):
            for sail in (False, True):
                utils.is_sail = lambda: sail
                default.cache_clear()
                self.assertEqual(default(), sail)
                with env.override(not sail):
                    self.assertEqual(env.get(), not sail)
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
        msgspec=SimpleNamespace(Struct=StructStub),
        run_deferred_attn_stats_fork=lambda: None,
        get_forward=lambda: flags,
        get_parallel=lambda: SimpleNamespace(attn_dp_size=1, attn_tp_size=1),
        get_platform=lambda: SimpleNamespace(
            is_blackwell=False, is_sm90=False, is_sail=namespace["_is_sail"]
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
        # No TP-padded extend batch by default; tests narrow it explicitly.
        padded_extend_real_tokens=lambda rows, batch: None,
    )
    load_definitions(MEGA_MOE, ["MhcExpertPair"], namespace)
    namespace["PPU_MHC_SHARED_FP8_TAG"] = "_ppu_mhc_shared_token_fp8"
    return load_definitions(
        MHC,
        [
            "HcConfig",
            "HcSubLayer",
            "HcNormed",
            "HcTokenFP8Input",
            "HcQuantized",
            "AttnOutput",
            "HcPending",
            "HcState",
            "HcNextBoundary",
            "accepts_shared_token_fp8",
            "make_boundary",
            "combine",
            "combine_attention",
            "_combine",
            "post",
            "mix_stats",
            "fork_stats_stream",
            "supports_sail_decode_stats",
            "use_stats_stream",
            "_compute_triplet",
            "_can_use_mega_mhc",
            "_can_use_decode_post_combine",
            "_post_fusion",
            "run_attn_post",
            "run_moe_post",
        ],
        namespace,
    )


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

    def boundary(self, args=None, next_boundary=True):
        args = inputs() if args is None else args
        return self.ns["_post_fusion"](
            self.hc,
            *args[:2],
            tuple(args[2:5]),
            self.next if next_boundary else None,
            self.batch,
        )

    def test_expert_pair_fuses_or_materializes_exactly_once(self):
        self.backend._C.mega_mhc_supports_shared_expert_256 = True
        self.cfg = self.cfg._replace(sinkhorn_iters=20)
        self.hc = self.hc._replace(cfg=self.cfg)
        self.next = self.next._replace(hc=self.hc)
        x, shared = inputs(256)[0], Tensor((256, 5120))
        args = inputs(256)
        args[0] = self.ns["MhcExpertPair"](x, shared)
        with self.env.override(True):
            self.boundary(args)
            self.assertIs(
                self.backend.mega_mhc.call_args.kwargs["shared_expert"], shared
            )
            self.assertEqual(x.added, [])
            self.backend.mega_mhc.reset_mock()
            self.boundary(args, next_boundary=False)
            self.assertEqual(x.added, [shared])
            self.backend.mega_mhc.assert_not_called()

    def test_routed_mxfp4_boundary_tags_normalized_rows_only_when_unpadded(self):
        self.backend.mega_mhc.__doc__ = "mega_mhc(..., y_fp4: Tensor, y_fp4_sf: Tensor)"
        self.backend._C.mega_moe_supports_prequant_fp4 = True
        self.ns["supports_routed_mxfp4_fusion"].cache_clear()
        self.cfg = self.cfg._replace(sinkhorn_iters=20)
        self.hc = self.hc._replace(cfg=self.cfg)
        buf = object()
        y_fp4 = Tensor((192, 2560), "u8")
        y_fp4_sf = Tensor((192, 160), "u8")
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
            self.ns["padded_extend_real_tokens"] = lambda rows, batch: 128
            state_padded = self.boundary(inputs(192))
            self.assertIsNone(
                getattr(state_padded.input.rows, "_ppu_mhc_routed_mxfp4", None)
            )
            self.assertNotIn("y_fp4", self.backend.mega_mhc.call_args.kwargs)

    def test_shared_fp8_and_routed_mxfp4_reuse_only_on_compatible_verify(self):
        envs = self.ns["envs"]
        self.backend.mega_mhc.__doc__ = (
            "mega_mhc(y_token_sf: Tensor, y_fp4: Tensor, y_fp4_sf: Tensor)"
        )
        self.backend._C.mega_moe_supports_prequant_fp4 = True
        self.hc = self.hc._replace(cfg=self.cfg._replace(sinkhorn_iters=20))
        buf = object()
        fp4 = Tensor((192, 2560), "u8")
        fp4_scale = Tensor((192, 160), "u8")
        self.next = self.next._replace(
            hc=self.hc,
            accepts_shared_token_fp8=True,
            ppu_routed_mxfp4_target=lambda *_: (buf, fp4, fp4_scale),
        )
        self.batch.forward_mode.is_target_verify = lambda: True
        self.batch.forward_mode.is_extend_without_speculative = lambda: False

        with (
            envs.SGLANG_OPT_DSV41_MEGA_MHC_DECODE.override(True),
            envs.SGLANG_OPT_DSV41_MEGA_MHC_TOKEN_FP8.override(True),
            envs.SGLANG_OPT_DSV41_MEGA_MHC_ROUTED_MXFP4.override(True),
        ):
            for enabled, binding in ((False, True), (True, False), (True, True)):
                signature = "shared_fp8_sglang_compat: bool" if binding else ""
                self.backend.mega_mhc.__doc__ = (
                    f"mega_mhc(y_token_sf: Tensor, y_fp4: Tensor, y_fp4_sf: Tensor, {signature})"
                )
                self.ns["_supports_shared_fp8_compat_binding"].cache_clear()
                with envs.SGLANG_OPT_DSV41_MEGA_MHC_SHARED_FP8.override(enabled):
                    state = self.boundary(inputs(192))
                    kwargs = self.backend.mega_mhc.call_args.kwargs
                    tag = getattr(state.input.rows, self.ns["PPU_MHC_SHARED_FP8_TAG"], None)
                    self.assertEqual(state.input.rows._ppu_mhc_routed_mxfp4, (buf, 192, fp4_scale))
                    self.assertIs(kwargs["y_fp4"], fp4)
                    if enabled and binding:
                        self.assertTrue(kwargs["shared_fp8_sglang_compat"])
                        self.assertIs(tag.values, kwargs["y_fp8"])
                        self.assertIs(tag.scale, kwargs["y_token_sf"])
                        self.assertFalse(self.ns["can_use_mega_mhc_shared_fp8"](self.batch, 160, 20))
                        self.batch.forward_mode.is_target_verify = lambda: False
                        self.assertFalse(self.ns["can_use_mega_mhc_shared_fp8"](self.batch, 192, 20))
                    else:
                        self.assertNotIn("shared_fp8_sglang_compat", kwargs)
                        self.assertIsNone(tag)

    def test_transport_preserves_split_only_with_unchanged_local_rows(self):
        def init(transport, layer, hidden_states, batch, *args, **kwargs):
            transport.input = hidden_states
            transport.mlp_reduce_scatter = False
            transport.do_shared_local = False
            transport._use_cp = kwargs["use_cp"]
            transport._use_tp_moe_gather = kwargs["moe_gather"]
            transport._use_tp_attn_a2a_scatter = kwargs["attn_scatter"]

        ns = {
            "MoeRowTransport": type("MoeRowTransport", (), {"__init__": init}),
            "MhcExpertPair": self.ns["MhcExpertPair"],
            "TokenAxis": SimpleNamespace(ATTN_CP="cp", ATTN_DP="dp", ATTN_TP="tp"),
            "get_moe_a2a_backend": lambda: SimpleNamespace(
                is_none=lambda: False, is_megamoe=lambda: True
            ),
            "can_defer_mega_mhc_shared_add": lambda *args: True,
        }
        transport_type = load_definitions(BOUNDARY, ["MoeTransport"], ns)[
            "MoeTransport"
        ]
        local = SimpleNamespace(sharded=frozenset({"dp"}))
        gathered = SimpleNamespace(sharded=frozenset())
        rows = SimpleNamespace(
            source=local, compute=local, returned=local, group=None, decode_group=None
        )
        call = SimpleNamespace(
            input_ids=None, input_ids_global=None, allow_cross_layer_fusion=True
        )
        layer = SimpleNamespace(
            mlp=object(),
            config=SimpleNamespace(model_type="deepseek_v41"),
            boundary_mhc_fusions=False,
            boundary_pre_from_prev=True,
            hc_cfg=SimpleNamespace(sinkhorn_iters=20),
        )
        x, shared = Tensor((256, 5120)), Tensor((256, 5120))
        pair = self.ns["MhcExpertPair"](x, shared)
        transport = transport_type(layer, x, self.batch, call, rows)
        self.assertTrue(transport.defer_mhc_add)
        self.assertIs(transport.return_output(pair), pair)
        rows.compute = gathered
        self.assertFalse(transport_type(layer, x, self.batch, call, rows).defer_mhc_add)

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

    def test_token_fp8_all_rows_prefill_decode_verify_and_fallback(self):
        envs = self.ns["envs"]
        token_env = envs.SGLANG_OPT_DSV41_MEGA_MHC_TOKEN_FP8
        # Without y_token_sf in the backend signature, dual-output FP8 declines
        # and mega_mhc still runs BF16-only without passing y_token_sf.
        self.next = self.next._replace(accepts_token_fp8=True)
        with self.env.override(True), token_env.override(True):
            self.backend.mega_mhc.__doc__ = "mega_mhc(x, residual) -> None"
            self.ns["_supports_token_fp8_binding"].cache_clear()
            state = self.boundary(inputs(64))
            self.assertIsInstance(state.input, self.ns["HcNormed"])
            self.assertNotIn("y_token_sf", self.backend.mega_mhc.call_args.kwargs)

            # With native y_token_sf binding, all positive row counts emit FP8.
            self.backend.mega_mhc.__doc__ = (
                "mega_mhc(..., y_fp8: Tensor | None = None, "
                "y_token_sf: Tensor | None = None) -> None"
            )
            self.ns["_supports_token_fp8_binding"].cache_clear()
            for rows in (1, 16, 24, 32, 64, 128, 192, 256, 512, 4096):
                state = self.boundary(inputs(rows))
                kw = self.backend.mega_mhc.call_args.kwargs
                self.assertEqual(kw["y_fp8"].shape, (rows, 5120))
                self.assertEqual(kw["y_fp8"].dtype, "fp8")
                self.assertEqual(kw["y_token_sf"].shape, (rows, 1))
                self.assertEqual(kw["y_token_sf"].dtype, "fp32")
                self.assertIsInstance(state.input, self.ns["HcQuantized"])
                self.assertIsInstance(state.input.pair, self.ns["HcTokenFP8Input"])
                self.assertIs(state.input.pair.scale, kw["y_token_sf"])
                for accept in (True, False):
                    attention = SimpleNamespace(
                        accepts_ppu_mhc_token_fp8_input=lambda: accept,
                        accepts_mxfp8_swizzled_input=lambda: False,
                    )
                    rows_out, pair = self.ns["combine_attention"](
                        self.hc, state, attention
                    )
                    self.assertIs(rows_out, state.input.rows)
                    self.assertIs(pair, state.input.pair if accept else None)

            # Disabling the env var reverts cleanly to BF16-only.
            with token_env.override(False):
                state = self.boundary(inputs(128))
                self.assertIsInstance(state.input, self.ns["HcNormed"])
                self.assertNotIn("y_token_sf", self.backend.mega_mhc.call_args.kwargs)

            # Decode and target-verify modes are accepted by can_use_mega_mhc_token_fp8
            # across all positive row counts (ready for stacking with PR #629).
            self.batch.forward_mode.is_extend_without_speculative = lambda: False
            with envs.SGLANG_OPT_DSV41_MEGA_MHC_DECODE.override(True):
                for verify in (False, True):
                    self.batch.forward_mode.is_decode = lambda: not verify
                    self.batch.forward_mode.is_target_verify = lambda: verify
                    for rows in (16, 32, 64, 128, 192, 256):
                        self.assertTrue(
                            self.ns["can_use_mega_mhc_token_fp8"](self.batch, rows)
                        )
                    self.assertFalse(
                        self.ns["can_use_mega_mhc_token_fp8"](self.batch, 0)
                    )

            # Non-SAIL platforms never activate dual-output FP8 even if env is set.
            orig_get_platform = self.ns["get_platform"]
            self.ns["get_platform"] = lambda: SimpleNamespace(
                is_blackwell=False, is_sm90=False, is_sail=False
            )
            try:
                self.assertFalse(self.ns["can_use_mega_mhc_token_fp8"](self.batch, 64))
                self.batch.forward_mode.is_extend_without_speculative = lambda: True
                state = self.boundary(inputs(64))
                self.assertIsInstance(state.input, self.ns["HcNormed"])
                self.assertNotIn("y_token_sf", self.backend.mega_mhc.call_args.kwargs)
            finally:
                self.ns["get_platform"] = orig_get_platform

    def test_token_fp8_declines_when_extend_rows_are_trimmed(self):
        envs = self.ns["envs"]
        token_env = envs.SGLANG_OPT_DSV41_MEGA_MHC_TOKEN_FP8
        self.backend.mega_mhc.__doc__ = (
            "mega_mhc(..., y_fp8: Tensor | None = None, "
            "y_token_sf: Tensor | None = None) -> None"
        )
        self.ns["_supports_token_fp8_binding"].cache_clear()
        self.next = self.next._replace(accepts_token_fp8=True)
        with self.env.override(True), token_env.override(True):
            # attention runs x[:real] only, so the full-row pair would be unused.
            self.ns["padded_extend_real_tokens"] = lambda rows, batch: rows - 8
            state = self.boundary(inputs(64))
            self.assertIsInstance(state.input, self.ns["HcNormed"])
            self.assertNotIn("y_token_sf", self.backend.mega_mhc.call_args.kwargs)
            self.assertIsNone(self.backend.mega_mhc.call_args.kwargs["y_fp8"])

            # Without trimming the same boundary emits the pair again.
            self.ns["padded_extend_real_tokens"] = lambda rows, batch: None
            state = self.boundary(inputs(64))
            self.assertIsInstance(state.input, self.ns["HcQuantized"])
            self.assertIsInstance(state.input.pair, self.ns["HcTokenFP8Input"])

    def test_shared_token_fp8_tag_and_transport_policy(self):
        envs = self.ns["envs"]
        token_env = envs.SGLANG_OPT_DSV41_MEGA_MHC_TOKEN_FP8
        self.backend.mega_mhc.__doc__ = (
            "mega_mhc(..., y_token_sf: Tensor | None = None)"
        )
        self.ns["_supports_token_fp8_binding"].cache_clear()
        self.next = self.next._replace(
            accepts_token_fp8=False, accepts_shared_token_fp8=True
        )
        with self.env.override(True), token_env.override(True):
            state = self.boundary(inputs(128))
            self.assertIsInstance(state.input, self.ns["HcNormed"])
            tag = getattr(state.input.rows, self.ns["PPU_MHC_SHARED_FP8_TAG"], None)
            self.assertIsInstance(tag, self.ns["HcTokenFP8Input"])
            self.assertEqual(tag.values.shape, (128, 5120))
            self.assertEqual(tag.scale.shape, (128, 1))
            # Narrowing drops the attribute tag on the new tensor.
            narrowed = state.take_rows(
                lambda t: Tensor((16, *t.shape[1:]), t.dtype, t.device)
            )
            self.assertIsNone(
                getattr(narrowed.input.rows, self.ns["PPU_MHC_SHARED_FP8_TAG"], None)
            )

            # Transport policy: DP16/EP16 enabled; TP16/EP16 disabled (scatter drops rows).
            moe_mod = ModuleType("sglang.srt.layers.moe")
            transport_mod = ModuleType(
                "sglang.srt.models.deepseek_common.moe_transport"
            )
            layer = SimpleNamespace(
                mlp=SimpleNamespace(accepts_ppu_mhc_shared_fp8_input=lambda: True)
            )
            with patch.dict(
                sys.modules,
                {moe_mod.__name__: moe_mod, transport_mod.__name__: transport_mod},
            ):
                # DP16/EP16: attn_tp_size=1, ep=True -> enabled
                moe_mod.get_moe_a2a_backend = lambda: SimpleNamespace(
                    is_none=lambda: False
                )
                self.ns["get_parallel"] = lambda: SimpleNamespace(
                    attn_dp_size=16, attn_tp_size=1
                )
                self.assertTrue(self.ns["accepts_shared_token_fp8"](layer))

                # TP16/EP16: attn_tp_size=16, ep=True -> disabled (avoid wasting 15/16 rows)
                self.ns["get_parallel"] = lambda: SimpleNamespace(
                    attn_dp_size=1, attn_tp_size=16
                )
                self.assertFalse(self.ns["accepts_shared_token_fp8"](layer))

                # DP without EP: follows shared_expert_runs_locally
                moe_mod.get_moe_a2a_backend = lambda: SimpleNamespace(
                    is_none=lambda: True
                )
                self.ns["get_parallel"] = lambda: SimpleNamespace(
                    attn_dp_size=16, attn_tp_size=1
                )
                transport_mod.shared_expert_runs_locally = lambda mlp: False
                self.assertFalse(self.ns["accepts_shared_token_fp8"](layer))
                transport_mod.shared_expert_runs_locally = lambda mlp: True
                self.assertTrue(self.ns["accepts_shared_token_fp8"](layer))

                # Non-SAIL platforms never enable shared token FP8.
                orig_get_platform = self.ns["get_platform"]
                self.ns["get_platform"] = lambda: SimpleNamespace(
                    is_blackwell=False, is_sm90=False, is_sail=False
                )
                try:
                    self.assertFalse(self.ns["accepts_shared_token_fp8"](layer))
                finally:
                    self.ns["get_platform"] = orig_get_platform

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
            accepts_ppu_mhc_token_fp8_input = staticmethod(lambda: False)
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

    def test_state_gate_closes_cp_sp_unshifted_and_norm_seams(self):
        with self.env.override(True):
            for field, value in (
                ("cp_prefill", True),
                ("pre_from_prev", False),
                ("mult", 3),
            ):
                cfg = self.cfg._replace(**{field: value})
                self.assertFalse(self.ns["_can_use_mega_mhc"](cfg))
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

        # A per-token FP8 pair narrows with the retained rows instead of dropping,
        # while the swizzled MXFP8 pair above keeps its existing fallback.
        rows = state.input.rows.shape[0]
        values = Tensor((rows, 5120), "fp8")
        scale = Tensor((rows, 1), "fp32")
        token_pair = self.ns["HcTokenFP8Input"](values, scale, "bf16")
        token_state = self.ns["HcState"](
            state.residual,
            state.pre,
            self.ns["HcQuantized"](state.input.rows, token_pair),
            state.stats,
        )
        narrowed_token = token_state.take_rows(take)
        self.assertIsInstance(narrowed_token.input, self.ns["HcQuantized"])
        pair = narrowed_token.input.pair
        self.assertIsInstance(pair, self.ns["HcTokenFP8Input"])
        self.assertIs(pair.values.source, values)
        self.assertIs(pair.scale.source, scale)
        self.assertEqual(pair.values.shape[0], 3)
        self.assertEqual(pair.scale.shape, (3, 1))
        self.assertEqual(pair.output_dtype, "bf16")
        self.assertIs(narrowed_token.input.rows.source, state.input.rows)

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
