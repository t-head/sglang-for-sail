"""CPU dispatch/wiring guards for the remaining mHC fusion work.

Two things are checked without an accelerator or a serving stack:

1. ``_mix_stats_impl`` picks the fused split-K/Sinkhorn kernel on SAIL SM89 for
   every row count when ``hc_mult == 4``, and keeps the explicit
   ``hc_mix_stats`` + ``hc_split_sinkhorn`` split path everywhere else (other
   devices, SM80, non-power-of-two ``hc_mult``, and batch-invariant mode).
2. The DSpark draft stages opt into the same boundary fusion as the main layers
   only on SAIL and only for the shifted ``hc_pre_from_prev_sublayer`` drafts:
   ``DSparkAttention`` advertises ``accepts_deepgemm_mxfp8_input() -> False``,
   and both fusion flags (``boundary_mhc_fusions`` / ``allow_cross_layer_fusion``)
   read ``get_platform().is_sail`` and ``hc_pre_from_prev_sublayer`` so non-SAIL
   platforms and non-shifted V4 drafts keep the original disabled behavior.

This mirrors the AST-isolated style of ``test_dsv41_mega_mhc.py``; hardware
numerics and CUDA Graph replay live in ``test_dsv41_mhc_remaining_ppu.py``.
"""

import ast
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

SRC = Path(__file__).resolve().parents[4] / "python/sglang"
MHC = SRC / "srt/models/deepseek_v4_mhc.py"
DSPARK = SRC / "srt/models/deepseek_v4_dspark.py"


def load_definition(path, name, namespace):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    node = next(
        n
        for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name
    )
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            node,
        ],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace[name]


def find_class(path, name):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)


def source_of(path, class_name):
    cls = find_class(path, class_name)
    return ast.get_source_segment(path.read_text(encoding="utf-8"), cls)


class Tensor:
    def __init__(self, shape, dtype="bf16", device="cuda:0", contiguous=True):
        self.shape, self.dtype, self.device = tuple(shape), dtype, device
        self.is_cuda = device.startswith("cuda")
        self.ndim = len(shape)
        self.contiguous = contiguous
        self.source = self

    def is_contiguous(self):
        return self.contiguous

    def flatten(self, start):
        rows = self.shape[0]
        width = 1
        for dim in self.shape[1:]:
            width *= dim
        out = Tensor((rows, width), self.dtype, self.device)
        out.source = self
        return out

    def unsqueeze(self, dim):
        shape = list(self.shape)
        shape.insert(len(shape) if dim == -1 else dim, 1)
        out = Tensor(shape, self.dtype, self.device)
        out.source = self
        return out

    def squeeze(self, dim):
        shape = list(self.shape)
        if shape[dim] == 1:
            shape.pop(dim)
        return Tensor(shape, self.dtype, self.device)


class Platform(SimpleNamespace):
    pass


def platform(is_sail=False, device_sm=89):
    return Platform(
        is_sail=is_sail,
        device_sm=device_sm,
        is_blackwell=False,
        is_sm90=False,
        is_sm100=False,
        is_sm120=False,
    )


class MixStatsFixture:
    """Loads ``_mix_stats_impl`` with recording kernel stubs."""

    def build(self, *, sail, sm, batch_invariant, rows=192, mult=4):
        calls = []

        def record(name):
            def kernel(*args, **kwargs):
                calls.append(name)
                if name == "hc_split_sinkhorn":
                    return (Tensor((1, 1)), Tensor((1, 1)), Tensor((1, 1, 1)))
                return ("pre", "post", "comb")

            return kernel

        kernels = SimpleNamespace(
            hc_mix_stats=lambda *a, **k: Tensor((0, 1)),
            hc_mix_stats_sinkhorn=record("hc_mix_stats_sinkhorn"),
            hc_mix_stats_sinkhorn_bf16x3=record("hc_mix_stats_sinkhorn_bf16x3"),
            hc_mix_stats_sinkhorn_deepgemm=record("hc_mix_stats_sinkhorn_deepgemm"),
            hc_split_sinkhorn=record("hc_split_sinkhorn"),
        )
        kernel_module = type(sys)("sglang.kernels.ops.layernorm.mhc")
        for key, value in vars(kernels).items():
            setattr(kernel_module, key, value)
        invariant = type(sys)("sglang.srt.batch_invariant_ops")
        invariant.is_batch_invariant_mode_enabled = lambda: batch_invariant

        namespace = {
            "torch": SimpleNamespace(
                Tensor=Tensor,
                bfloat16="bf16",
                float32="fp32",
                version=SimpleNamespace(cuda="12.0"),
            ),
            "get_platform": lambda: platform(is_sail=sail, device_sm=sm),
            # The definition is executed standalone, so every module-level name
            # the body touches has to be present here as well.
            "is_batch_invariant_mode_enabled": lambda: batch_invariant,
            "envs": SimpleNamespace(
                SGLANG_OPT_DEEPGEMM_HC_PRENORM=SimpleNamespace(get=lambda: False)
            ),
            "_is_gfx95_supported": False,
            "_is_xpu": False,
            "HcTriplet": object,
            "HcSubLayer": object,
            "Any": object,
        }
        fake = {
            "sglang.kernels.ops.layernorm.mhc": kernel_module,
            "sglang.srt.batch_invariant_ops": invariant,
        }
        saved = {name: sys.modules.get(name) for name in fake}
        sys.modules.update(fake)
        try:
            impl = load_definition(MHC, "_mix_stats_impl", namespace)
            hc = SimpleNamespace(
                cfg=SimpleNamespace(
                    mult=mult, sinkhorn_iters=10, rms_eps=1e-6, eps=1e-6
                ),
                fn=Tensor((24, mult * 8)),
                scale=Tensor((3,)),
                base=Tensor((24,)),
                tf32_parts=None,
                bf16_parts=None,
            )
            x = Tensor((rows, mult, 8))
            impl(hc, x)
        finally:
            for name, previous in saved.items():
                if previous is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = previous
        return calls

    def assert_fused(self, calls):
        self.assertEqual(calls, ["hc_mix_stats_sinkhorn"], calls)

    def assert_split(self, calls):
        self.assertEqual(calls, ["hc_split_sinkhorn"], calls)


class TestSailFusedStatsDispatch(MixStatsFixture, unittest.TestCase):
    def test_sail_sm89_every_row_count_uses_fused_sinkhorn(self):
        for rows in (64, 192, 256, 512):
            with self.subTest(rows=rows):
                self.assert_fused(
                    self.build(sail=True, sm=89, batch_invariant=False, rows=rows)
                )

    def test_non_power_of_two_mult_keeps_split_path(self):
        # The fused reduction tiles with tl.arange(0, HC), so hc_mult=3 must not
        # reach it; only the validated hc_mult=4 contract fuses.
        self.assert_split(self.build(sail=True, sm=89, batch_invariant=False, mult=3))

    def test_batch_invariant_keeps_split_path(self):
        self.assert_split(self.build(sail=True, sm=89, batch_invariant=True))

    def test_non_sail_and_old_sail_keep_split_path(self):
        self.assert_split(self.build(sail=False, sm=100, batch_invariant=False))
        self.assert_split(self.build(sail=True, sm=80, batch_invariant=False))


class TestDSparkStageWiring(unittest.TestCase):
    def test_draft_attention_declines_deepgemm_mxfp8(self):
        attention = source_of(DSPARK, "DSparkAttention")
        node = ast.parse(attention)
        method = next(
            n
            for n in ast.walk(node)
            if isinstance(n, ast.FunctionDef)
            and n.name == "accepts_deepgemm_mxfp8_input"
        )
        self.assertTrue(
            any(
                isinstance(d, ast.Name) and d.id == "staticmethod"
                for d in method.decorator_list
            ),
            "accepts_deepgemm_mxfp8_input must stay a staticmethod",
        )
        returns = [n for n in method.body if isinstance(n, ast.Return)]
        self.assertEqual(len(returns), 1)
        self.assertIsInstance(returns[0].value, ast.Constant)
        self.assertIs(returns[0].value.value, False)

    def _super_kwargs(self, class_name, method_name):
        cls = find_class(DSPARK, class_name)
        method = next(
            n
            for n in cls.body
            if isinstance(n, ast.FunctionDef) and n.name == method_name
        )
        for node in ast.walk(method):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "__init__"
            ):
                return {kw.arg: kw.value for kw in node.keywords}
        for node in ast.walk(method):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "forward"
            ):
                return {kw.arg: kw.value for kw in node.keywords}
        self.fail(f"{class_name}.{method_name} has no super call")

    def _eval_flag(self, value, *, is_sail, shifted):
        # Minimal allowlisted interpreter for the flag expression (Name, Call,
        # Attribute, BoolOp); avoids eval of source while still exercising it.
        names = {
            "get_platform": lambda: Platform(is_sail=is_sail),
            "self": SimpleNamespace(hc_pre_from_prev_sublayer=shifted),
            "config": SimpleNamespace(hc_pre_from_prev_sublayer=shifted),
        }

        def interpret(node):
            if isinstance(node, ast.Name):
                return names[node.id]
            if isinstance(node, ast.BoolOp):
                operands = [interpret(v) for v in node.values]
                if isinstance(node.op, ast.And):
                    return all(operands)
                if isinstance(node.op, ast.Or):
                    return any(operands)
                raise AssertionError(f"unexpected boolean op: {ast.dump(node.op)}")
            if isinstance(node, ast.Call):
                self.assertEqual(node.args, [], "flag call takes no args")
                self.assertEqual(node.keywords, [], "flag call takes no kwargs")
                return interpret(node.func)()
            if isinstance(node, ast.Attribute):
                return getattr(interpret(node.value), node.attr)
            raise AssertionError(f"unexpected flag expression node: {ast.dump(node)}")

        return interpret(value)

    def _assert_sail_gated(self, class_name, method_name, kwarg, owner):
        value = self._super_kwargs(class_name, method_name)[kwarg]
        self.assertIsInstance(value, ast.BoolOp, ast.dump(value))
        self.assertIsInstance(value.op, ast.And)
        self.assertEqual(len(value.values), 2, ast.dump(value))
        platform_gate = [
            operand
            for operand in value.values
            if isinstance(operand, ast.Attribute)
            and operand.attr == "is_sail"
            and isinstance(operand.value, ast.Call)
            and isinstance(operand.value.func, ast.Name)
            and operand.value.func.id == "get_platform"
        ]
        shift_gate = [
            operand
            for operand in value.values
            if isinstance(operand, ast.Attribute)
            and operand.attr == "hc_pre_from_prev_sublayer"
            and isinstance(operand.value, ast.Name)
            and operand.value.id == owner
        ]
        self.assertEqual(len(platform_gate), 1, ast.dump(value))
        self.assertEqual(len(shift_gate), 1, ast.dump(value))
        # Truth table: the fused boundary is reserved for SAIL shifted drafts.
        for is_sail in (False, True):
            for shifted in (False, True):
                with self.subTest(is_sail=is_sail, shifted=shifted):
                    self.assertIs(
                        self._eval_flag(value, is_sail=is_sail, shifted=shifted),
                        is_sail and shifted,
                    )

    def test_stage_mixin_gates_boundary_fusion_on_sail_and_shift(self):
        self._assert_sail_gated(
            "DSparkV4StageMixin", "__init__", "boundary_mhc_fusions", "config"
        )

    def test_cuda_stage_gates_cross_layer_fusion_on_sail_and_shift(self):
        self._assert_sail_gated(
            "DSparkV4CudaStage", "forward", "allow_cross_layer_fusion", "self"
        )


if __name__ == "__main__":
    unittest.main()
