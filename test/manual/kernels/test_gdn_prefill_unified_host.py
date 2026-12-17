"""Wrapper contracts without torch/Triton; not device compilation or numerics."""

import ast
import math
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[3]
ATTENTION = ROOT / "python/sglang/kernels/ops/attention"


class TensorMetadata:
    def __init__(
        self, shape, dtype="bf16", device="cuda:0", strides=None, storage=None
    ):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self.device = device
        self.is_cuda = device.startswith("cuda:")
        pitch = 1
        packed = []
        for size in reversed(shape):
            packed.insert(0, pitch)
            pitch *= max(size, 1)
        self._strides = tuple(packed if strides is None else strides)
        self._packed = self._strides == tuple(packed)
        self.storage = object() if storage is None else storage

    def stride(self, dim=None):
        return self._strides if dim is None else self._strides[dim]

    def numel(self):
        return math.prod(self.shape)

    def is_contiguous(self):
        return self._packed

    def data_ptr(self):
        return 8

    def new_empty(self, shape):
        return TensorMetadata(shape, self.dtype, self.device)


class LaunchBoundary:
    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append((grid, args, kwargs))

        return launch


def load_wrapper():
    path = ATTENTION / "gdn_conv_gates_prefix_unified.py"
    tree = ast.parse(path.read_text())
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in ("_validate_inputs", "_grid", "gdn_conv_gates_prefix_unified")
    ]
    allocations = []

    def empty(shape, *, device, dtype):
        allocations.append(shape)
        return TensorMetadata(shape, dtype, device)

    torch = SimpleNamespace(
        bfloat16="bf16",
        float32="fp32",
        int32="int32",
        int64="int64",
        bool="bool",
        empty=empty,
        empty_like=lambda x: empty(x.shape, device=x.device, dtype=x.dtype),
        cuda=SimpleNamespace(
            device=lambda device: nullcontext(),
            get_device_properties=Mock(
                return_value=SimpleNamespace(multi_processor_count=39)
            ),
        ),
        _C=SimpleNamespace(_is_alias_of=lambda a, b: a.storage is b.storage),
    )
    launch = LaunchBoundary()
    namespace = {
        "torch": torch,
        "triton": SimpleNamespace(cdiv=lambda n, d: (n + d - 1) // d),
        "gdn_conv_gates_prefix_unified_cu_kernel": launch,
    }
    exec(
        compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"),
        namespace,
    )
    return namespace["gdn_conv_gates_prefix_unified"], allocations, launch


def inputs(tokens=129, chunks=3, requests=2):
    return dict(
        mixed_qkv=TensorMetadata((tokens, 512), strides=(544, 1)),
        a=TensorMetadata((tokens, 2), strides=(544, 1)),
        b=TensorMetadata((tokens, 2), strides=(544, 1)),
        conv_weight=TensorMetadata((512, 4), strides=(16, 2)),
        A_log=TensorMetadata((2,), "fp32", strides=(2,)),
        dt_bias=TensorMetadata((2,), strides=(2,)),
        conv_state=TensorMetadata((4, 512, 3), strides=(6144, 6, 2)),
        cu_seqlens=TensorMetadata((requests + 1,), "int64"),
        cache_indices=TensorMetadata((requests,), "int64"),
        has_initial_state=TensorMetadata((requests,), "bool"),
        chunk_indices=TensorMetadata((chunks, 2), "int64"),
        q_heads=1,
        k_heads=1,
        v_heads=2,
    )


class TestUnifiedWrapper(unittest.TestCase):
    def test_scan64_layout_and_strided_inputs(self):
        wrapper, _, launch = load_wrapper()
        kwargs = inputs()
        outputs = wrapper(**kwargs)
        self.assertEqual(
            [x.shape for x in outputs],
            [
                (1, 129, 1, 128),
                (1, 129, 1, 128),
                (1, 129, 2, 128),
                (1, 129, 2),
                (1, 129, 2),
            ],
        )
        self.assertEqual([x.dtype for x in outputs], ["bf16"] * 3 + ["fp32"] * 2)
        self.assertTrue(all(x.is_contiguous() for x in outputs))
        _, args, constants = launch.calls[0]
        self.assertFalse(constants["PLA_MODE"])
        self.assertIs(args[0], kwargs["mixed_qkv"])
        self.assertEqual(args[11:16], outputs)
        self.assertIs(args[6], kwargs["conv_state"])

    def test_grid_uses_input_device_sm_count(self):
        for device, tile in (("cuda:0", 4), ("cuda:1", 8)):
            with self.subTest(device=device):
                wrapper, _, launch = load_wrapper()
                properties = wrapper.__globals__["torch"].cuda.get_device_properties
                properties.side_effect = lambda device: SimpleNamespace(
                    multi_processor_count={"cuda:0": 5, "cuda:1": 4}[device]
                )
                kwargs = inputs(tokens=512, chunks=8)
                for value in kwargs.values():
                    if isinstance(value, TensorMetadata):
                        value.device = device
                wrapper(**kwargs)
                self.assertEqual(launch.calls[0][2]["TILE"], tile)
                properties.assert_called_once_with(device)

    def test_short_grid_splits_scale_with_sm_count(self):
        for num_sms, splits, ctas in ((4, 2, 36), (8, 4, 68), (39, 16, 260)):
            with self.subTest(num_sms=num_sms):
                wrapper, _, launch = load_wrapper()
                properties = wrapper.__globals__["torch"].cuda.get_device_properties
                properties.return_value.multi_processor_count = num_sms
                wrapper(**inputs(tokens=32, chunks=8, requests=8))
                grid, _, constants = launch.calls[0]
                self.assertEqual(constants["TILE"], 4)
                self.assertEqual(constants["NQK"], splits)
                self.assertEqual(constants["NV"], splits)
                self.assertEqual(grid, (ctas,))

    def test_empty_plan_does_not_launch(self):
        for tokens in (0, 17):
            wrapper, _, launch = load_wrapper()
            outputs = wrapper(**inputs(tokens, 0))
            self.assertTrue(all(x.shape[1] == tokens for x in outputs))
            self.assertFalse(launch.calls)

    def test_invalid_mode_precedes_allocations(self):
        for mode in (True, False, 0, 16, 128, 32.0, "64", None):
            wrapper, allocations, launch = load_wrapper()
            with self.assertRaisesRegex(ValueError, "prefix_chunk_size"):
                wrapper(**inputs(), prefix_chunk_size=mode)
            self.assertFalse(allocations)
            self.assertFalse(launch.calls)

    def test_invalid_metadata_precedes_launch(self):
        mutations = (
            ("a", TensorMetadata((129, 2), device="cuda:1"), ValueError),
            ("conv_state", TensorMetadata((4, 512, 3), "fp32"), TypeError),
            ("A_log", TensorMetadata((2,), "bf16"), TypeError),
            ("chunk_indices", TensorMetadata((3, 3), "int32"), ValueError),
            ("mixed_qkv", TensorMetadata((129, 512), strides=(511, 1)), ValueError),
            ("conv_state", TensorMetadata((4, 512, 3), strides=(1, 6, 2)), ValueError),
            ("cu_seqlens", TensorMetadata((3,), "int64", strides=(2,)), ValueError),
        )
        for name, value, error in mutations:
            with self.subTest(name=name):
                wrapper, allocations, launch = load_wrapper()
                kwargs = inputs()
                kwargs[name] = value
                with self.assertRaises(error):
                    wrapper(**kwargs)
                self.assertFalse(allocations)
                self.assertFalse(launch.calls)

    def test_state_alias_rejected(self):
        for name in (
            "mixed_qkv",
            "a",
            "b",
            "conv_weight",
            "A_log",
            "dt_bias",
            "cu_seqlens",
            "cache_indices",
            "has_initial_state",
            "chunk_indices",
        ):
            wrapper, allocations, launch = load_wrapper()
            kwargs = inputs()
            kwargs[name].storage = kwargs["conv_state"].storage
            with self.assertRaisesRegex(ValueError, "alias"):
                wrapper(**kwargs)
            self.assertFalse(allocations)
            self.assertFalse(launch.calls)

    def test_all_new_targets_are_lazy_triton_specs(self):
        path = ATTENTION / "__init__.py"
        tree = ast.parse(path.read_text())
        expected = {
            "gdn_conv_gates_prefix_unified": "gdn_conv_gates_prefix_unified",
            "gdn_chunk_output_gated_rmsnorm": "gdn_chunk_output_gated_rmsnorm",
            "gdn_chunk_kkt_solve_wu": "fla.gdn_chunk_kkt_solve_wu",
        }
        specs = []
        body = []
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "_TRITON_KERNELS"
                for t in node.targets
            ):
                body.append(node)
            elif (
                isinstance(node, ast.For)
                and ast.unparse(node.iter) == "_TRITON_KERNELS"
            ):
                body.append(node)
            elif (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Call)
                and ast.unparse(node.value.func) == "register_kernel"
            ):
                spec = node.value.args[0]
                if any(
                    kw.arg == "op"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value in {f"attention.{name}" for name in expected}
                    for kw in spec.keywords
                ):
                    body.append(node)
        namespace = dict(
            register_kernel=specs.append,
            KernelSpec=SimpleNamespace,
            KernelBackend=SimpleNamespace(TRITON="triton"),
            CUDA_ONLY="cuda",
        )
        exec(
            compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"),
            namespace,
        )
        for name, module in expected.items():
            matches = [spec for spec in specs if spec.op == f"attention.{name}"]
            self.assertEqual(len(matches), 1)
            self.assertEqual(matches[0].backend, "triton")
            self.assertEqual(
                matches[0].target, f"sglang.kernels.ops.attention.{module}:{name}"
            )
            target_path = ATTENTION / f"{module.replace('.', '/')}.py"
            public_functions = {
                node.name
                for node in ast.parse(target_path.read_text()).body
                if isinstance(node, ast.FunctionDef)
            }
            self.assertIn(name, public_functions)


if __name__ == "__main__":
    unittest.main()
