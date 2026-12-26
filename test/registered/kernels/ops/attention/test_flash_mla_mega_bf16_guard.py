"""Regression tests for the CUDA MegaAttention decode BF16 guard.

The CUDA FlashMLA kernels (both legacy and current sets) only emit FP8
block-scaled output: ``num_per_channels`` must be 32 or 4096. The shared
dispatch keeps the ``bf16_output`` keyword, but the CUDA entry point must
reject it with a clear unsupported-mode error instead of silently forwarding
``num_per_channels=0``; BF16 decode is provided by the SAIL replacement only.

The function is extracted via AST and executed against a fake ``_mega`` so the
guard is exercised on CPU CI without the flash_mla wheel or a GPU.
"""

import ast
import inspect
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Optional, Tuple
from unittest.mock import Mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_REPO_ROOT = Path(__file__).resolve().parents[5]
_INTERFACE_PATH = "python/sglang/kernels/ops/attention/flash_mla_interface.py"


def _load_decode_fn(mega):
    tree = ast.parse(
        (_REPO_ROOT / _INTERFACE_PATH).read_text(), filename=_INTERFACE_PATH
    )
    func = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "flash_mla_mega_decode"
    )
    fixed_params = next(
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id == "_MEGA_FIXED_PARAMS"
            for t in node.targets
        )
    )
    namespace = {
        "torch": torch,
        "Optional": Optional,
        "Tuple": Tuple,
        "_mega": mega,
        "_mega_import_error": None,
        "_MEGA_IMPORT_ERROR": ImportError("no MegaAttention"),
    }
    module = ast.Module(body=[fixed_params, func], type_ignores=[])
    exec(
        compile(ast.fix_missing_locations(module), _INTERFACE_PATH, "exec"),
        namespace,
    )
    return namespace["flash_mla_mega_decode"], namespace["_MEGA_FIXED_PARAMS"]


class TestMegaDecodeBf16Guard(unittest.TestCase):
    def setUp(self):
        self.mega = SimpleNamespace(decode=Mock(return_value=("out", "sf", "lse")))
        self.decode, self.fixed_params = _load_decode_fn(self.mega)
        self.args = dict(
            q=torch.zeros(1, 64, 512),
            kv=torch.zeros(1, 256, 1, 528, dtype=torch.uint8),
            indices=torch.zeros(1, 192, dtype=torch.int32),
            positions=torch.zeros(1, dtype=torch.int32),
            cos_sin_cache=torch.zeros(1, 64),
            softmax_scale=512**-0.5,
        )

    def test_bf16_output_raises_unsupported_mode_error(self):
        with self.assertRaises(NotImplementedError) as ctx:
            self.decode(**self.args, bf16_output=True)
        message = str(ctx.exception)
        self.assertIn("bf16_output=True", message)
        self.assertIn("SAIL", message)
        self.mega.decode.assert_not_called()

    def test_fp8_default_forwards_num_per_channels_32(self):
        result = self.decode(**self.args)
        self.assertEqual(result, ("out", "sf", "lse"))
        self.mega.decode.assert_called_once()
        kwargs = self.mega.decode.call_args.kwargs
        self.assertEqual(kwargs["num_per_channels"], 32)
        self.assertEqual(self.fixed_params["num_per_channels"], 32)
        self.assertNotIn("bf16_output", kwargs)

    def test_bf16_output_keyword_kept_for_shared_dispatch(self):
        param = inspect.signature(self.decode).parameters["bf16_output"]
        self.assertIs(param.kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertIs(param.default, False)
        self.decode(**self.args, bf16_output=False)
        self.assertEqual(self.mega.decode.call_args.kwargs["num_per_channels"], 32)


if __name__ == "__main__":
    unittest.main()
