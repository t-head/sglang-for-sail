"""CPU unit tests for PPU standalone speculative verify sampling JIT routing and host guards."""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import types
import unittest
from types import SimpleNamespace
from unittest import mock

try:
    from sglang.test.ci.ci_register import register_cpu_ci
except ImportError:
    register_cpu_ci = lambda *args, **kwargs: None

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

ROOT = pathlib.Path(__file__).resolve().parents[4]
PPU_CUH = ROOT / "python/sglang/kernels/jit/csrc/speculative/ppu_sampling.cuh"
SAMPLING_PY = ROOT / "python/sglang/kernels/ops/speculative/sampling.py"


def _load_sampling_module_isolated():
    """Load sampling.py directly without requiring torch/GPU or heavy sglang imports."""
    fake_modules = {}

    def _pkg(name):
        m = types.ModuleType(name)
        fake_modules[name] = m
        return m

    _pkg("sglang")
    _pkg("sglang.kernels")
    _pkg("sglang.kernels.jit")
    jit_utils = _pkg("sglang.kernels.jit.utils")
    jit_utils.cache_once = lambda fn: fn
    jit_utils.load_jit = mock.MagicMock()
    jit_common = _pkg("sglang.kernels.jit.utils.common")
    jit_common.is_sail_runtime = mock.MagicMock(return_value=False)
    klog = _pkg("sglang.kernels.kernel_api_logging")
    klog.debug_kernel_api = lambda fn: fn

    spec = importlib.util.spec_from_file_location("_test_ppu_sampling_mod", SAMPLING_PY)
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, fake_modules):
        spec.loader.exec_module(mod)
    return mod


class TestPpuSpeculativeSampling(unittest.TestCase):
    def test_ppu_sampling_cuh_has_no_flashinfer_or_cub_includes(self):
        src = PPU_CUH.read_text(encoding="utf-8")
        self.assertNotIn("flashinfer", src)
        self.assertNotIn("cub/cub.cuh", src)
        self.assertIn("struct PpuSpecSampling", src)
        self.assertIn("tree_speculative_sampling_target_only", src)
        self.assertIn("ppu_tree_speculative_sampling_target_only_kernel", src)

    def test_ppu_sampling_cuh_enforces_tensor_matcher_and_threshold_acc_clamp(self):
        src = PPU_CUH.read_text(encoding="utf-8")
        # Must validate all 11 TensorViews via TensorMatcher (dtype, shape, contiguity, kDLCUDA)
        self.assertIn("TensorMatcher({batch_size, draft_tokens})", src)
        self.assertIn(".with_dtype<int64_t>()", src)
        self.assertIn(".with_device<kDLCUDA>(device)", src)
        self.assertIn("TensorMatcher({batch_size, spec_tokens})", src)
        self.assertIn(
            "TensorMatcher({batch_size.unwrap() * draft_tokens.unwrap()})", src
        )
        self.assertIn("TensorMatcher({batch_size, draft_tokens, vocab_size})", src)
        self.assertIn(
            "CHECK_HOST(threshold_single >= 0 && threshold_single <= 1);", src
        )
        self.assertIn("CHECK_HOST(threshold_acc >= 0 && threshold_acc <= 1);", src)
        # Must clamp threshold_acc >= 1e-9f to match upstream speculative/sampling.cuh
        self.assertIn("std::max(static_cast<float>(threshold_acc), 1e-9f)", src)

    def test_sampling_py_uses_relative_cuh_path_and_sail_dispatch(self):
        src = SAMPLING_PY.read_text(encoding="utf-8")
        self.assertIn('cuda_files=["speculative/ppu_sampling.cuh"]', src)
        self.assertIn("if is_sail_runtime():", src)
        self.assertIn("ppu_speculative_sampling_v1", src)

    def test_dispatch_routes_sail_to_ppu_module_and_cuda_to_flashinfer(self):
        mod = _load_sampling_module_isolated()

        for deterministic in (True, False):
            for vocab_size, expected_vec in ((154880, 4), (154882, 2), (154883, 1)):
                fake_ppu_mod = SimpleNamespace(sample=mock.MagicMock())
                fake_cuda_mod = SimpleNamespace(sample=mock.MagicMock())
                fake_probs = SimpleNamespace(shape=(2, 6, vocab_size))
                args = (
                    "pred",
                    "acc_idx",
                    "acc_num",
                    "cand",
                    "ret_idx",
                    "ret_next",
                    "ret_sib",
                    "u1",
                    "u2",
                    fake_probs,
                    "draft_probs",
                    1.0,
                    0.0,
                    deterministic,
                )

                with (
                    mock.patch.object(mod, "is_sail_runtime", return_value=True),
                    mock.patch.object(
                        mod, "_jit_ppu_sampling_module", return_value=fake_ppu_mod
                    ) as m_ppu,
                    mock.patch.object(
                        mod, "_jit_sampling_module", return_value=fake_cuda_mod
                    ) as m_cuda,
                ):
                    mod.tree_speculative_sampling_target_only(*args)
                    m_ppu.assert_called_once_with()
                    m_cuda.assert_not_called()
                    fake_ppu_mod.sample.assert_called_once_with(*args[:-1])

                with (
                    mock.patch.object(mod, "is_sail_runtime", return_value=False),
                    mock.patch.object(
                        mod, "_jit_ppu_sampling_module", return_value=fake_ppu_mod
                    ) as m_ppu,
                    mock.patch.object(
                        mod, "_jit_sampling_module", return_value=fake_cuda_mod
                    ) as m_cuda,
                ):
                    mod.tree_speculative_sampling_target_only(*args)
                    m_ppu.assert_not_called()
                    m_cuda.assert_called_once_with(expected_vec, deterministic)
                    fake_cuda_mod.sample.assert_called_once_with(*args[:-1])


if __name__ == "__main__":
    unittest.main()
