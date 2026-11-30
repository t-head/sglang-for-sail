"""CPU-only tests of the actual pre-kernel PPU MoE dispatch statements.

Importing the complete module probes device capability and imports PPU kernels.
Compile its unmodified function prefix instead, stopping before quantization;
metadata stubs never allocate tensors or import Torch/Triton/device libraries.
"""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "python/sglang/srt/layers/moe/moe_runner/ppu_deepgemm_moe.py"
ENVIRON = ROOT / "python/sglang/srt/environ.py"
FUSED = "SGLANG_SAIL_DEEPGEMM_MOE_TP_FUSED"
EXACT = "SGLANG_SAIL_DEEPGEMM_MOE_TP_FUSED_BF16_8192_ONLY"


def dispatch_prefix():
    module = ast.parse(SOURCE.read_text())
    function = next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == "deep_moe_impl_fused"
    )
    stop = next(
        index
        for index, node in enumerate(function.body)
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Name)
        and node.test.id == "use_mxfp4_w4a8"
    )
    function.body = function.body[:stop] + [
        ast.Return(value=ast.Name(id="use_fused_path", ctx=ast.Load()))
    ]
    tree = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            function,
        ],
        type_ignores=[],
    )
    return compile(ast.fix_missing_locations(tree), str(SOURCE), "exec")


class TestDeepGemmExact8192Dispatch(CustomTestCase):
    def run_dispatch(
        self, rows, *, fused=True, exact=True, dtypes=None, packed=65536, **quant
    ):
        envs = SimpleNamespace(
            **{
                name: SimpleNamespace(get=lambda value=value: value)
                for name, value in ((FUSED, fused), (EXACT, exact))
            }
        )
        namespace = {
            "envs": envs,
            "torch": SimpleNamespace(bfloat16="bf16", uint8="uint8"),
            "compute_aligned_M": lambda *args: packed,
        }
        exec(dispatch_prefix(), namespace)  # noqa: S102 - compile only this repository's dispatch prefix
        hidden_dtype, w1_dtype, w2_dtype = dtypes or ("bf16",) * 3
        return namespace["deep_moe_impl_fused"](
            SimpleNamespace(shape=(rows, 4096), dtype=hidden_dtype),
            SimpleNamespace(shape=(256, 512, 4096), dtype=w1_dtype),
            SimpleNamespace(shape=(256, 4096, 256), dtype=w2_dtype),
            None,
            None,
            None,
            SimpleNamespace(shape=(rows, 8)),
            **quant,
        )

    def test_exact_selector_is_opt_in_and_respects_global_switch(self):
        tree = ast.parse(ENVIRON.read_text())
        declarations = {
            target.id: node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            for target in node.targets
            if isinstance(target, ast.Name) and target.id in (FUSED, EXACT)
        }
        self.assertEqual(set(declarations), {FUSED, EXACT})
        self.assertEqual(declarations[EXACT].func.id, "EnvBool")
        self.assertIs(declarations[EXACT].args[0].value, False)
        for exact in (False, True):
            self.assertFalse(self.run_dispatch(8192, fused=False, exact=exact))

    def test_exact_original_rows_preserve_decode_and_both_boundaries(self):
        rows = (
            0,
            1,
            12,
            13,
            23,
            24,
            25,
            26,
            32,
            80,
            96,
            97,
            8128,
            8191,
            8192,
            8193,
            8256,
            16384,
        )
        for count in rows:
            with self.subTest(rows=count):
                self.assertEqual(self.run_dispatch(count), count == 8192)
        # Expert packing reaching8192 must not enable a smaller original input.
        self.assertFalse(self.run_dispatch(1024, packed=8192))
        self.assertTrue(self.run_dispatch(8192, packed=65536))

    def test_selector_off_preserves_existing_global_flag_behavior(self):
        for rows in (23, 8192, 8193):
            for fused in (False, True):
                self.assertEqual(
                    self.run_dispatch(rows, fused=fused, exact=False), fused
                )
                self.assertEqual(
                    self.run_dispatch(rows, fused=fused, exact=False, use_fp8=True),
                    fused,
                )

    def test_exact_shape_is_restricted_to_unquantized_bf16(self):
        for index in range(3):
            dtypes = ["bf16"] * 3
            dtypes[index] = "fp16"
            self.assertFalse(self.run_dispatch(8192, dtypes=dtypes))
        for flag in (
            "use_fp8",
            "use_int8",
            "use_mxfp4",
            "use_mxfp4_w4a8",
            "use_int4_w4a16",
            "use_mxfp4_w4a16",
        ):
            with self.subTest(flag=flag):
                self.assertFalse(self.run_dispatch(8192, **{flag: True}))


if __name__ == "__main__":
    unittest.main()
