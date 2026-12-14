"""CPU routing, parameter and scale-layout regressions for masked MXFP4 OAI."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, patch

import torch

from sglang.kernels.ops.activation import silu_mul_quant as ops
from sglang.srt.layers.moe.moe_runner import deep_gemm as runner_module
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_NON_FINITE_ALPHAS = (float("nan"), float("inf"), float("-inf"))


def _inputs(masked=True):
    rows, hidden, experts, input_dim = 3, 128, 2, 8
    shape = (experts, rows, input_dim) if masked else (rows, input_dim)
    inputs = SimpleNamespace(
        hidden_states=torch.zeros(shape, dtype=torch.uint8),
        hidden_states_scale=torch.zeros(1, dtype=torch.uint16),
        m_indices=torch.zeros(rows, dtype=torch.int32),
        masked_m=torch.tensor([2, 0], dtype=torch.int32),
        expected_m=1,
    )
    weights = SimpleNamespace(
        w13_weight=torch.zeros(experts, 2 * hidden, input_dim // 2),
        w13_scale=None,
        w2_weight=torch.zeros(experts, 2 * input_dim, hidden // 2),
        w2_scale=None,
        b13=None,
        b2=None,
    )
    state = {
        "all_tokens": rows,
        "hidden_states_device": torch.device("cpu"),
        "hidden_states_dtype": torch.bfloat16,
        "hidden_states_shape": shape,
        "m_rows": None,
    }
    runner = SimpleNamespace(
        config=SimpleNamespace(
            activation="silu",
            gemm1_alpha=1.702,
            gemm1_beta=1.0,
            gemm1_clamp_limit=7.0,
            gate_up_interleaved=False,
        ),
        swiglu_limit=None,
        _apply_situ_and_mul=Mock(),
    )
    return runner, inputs, weights, state


class TestMaskedMXFP4OAI(CustomTestCase):
    def _run(self, runner, inputs, weights, state):
        return runner_module.DeepGemmRunnerCore._run_masked_fp4_gemm(
            runner, inputs, weights, state
        )

    def test_masked_dispatch_and_expert_local_scales(self):
        runner, inputs, weights, state = _inputs()
        payload = torch.zeros(2, 3, 64, dtype=torch.uint8)
        scales = torch.zeros(2, 4, 3, dtype=torch.uint16)[:, :2, :]
        with (
            patch.object(runner_module, "_is_sail", True),
            patch.object(runner_module, "dispose_tensor"),
            patch.object(
                runner_module.deep_gemm_wrapper, "grouped_gemm_nt_f4f4bf16_masked"
            ) as gemm,
            patch.object(
                ops,
                "silu_and_mul_masked_post_quant_mxfp4",
                return_value=(payload, scales),
            ) as fused,
            patch.object(runner_module, "_apply_oai_swiglu") as separate,
        ):
            self._run(runner, inputs, weights, state)
        fused.assert_called_once()
        self.assertEqual(fused.call_args.args[0].shape, (2, 3, 256))
        self.assertIs(fused.call_args.args[1], inputs.masked_m)
        self.assertEqual(
            fused.call_args.kwargs,
            dict(
                swiglu_limit=None,
                expected_m=1,
                gemm1_alpha=1.702,
                gemm1_clamp_limit=7.0,
            ),
        )
        self.assertEqual(gemm.call_count, 2)
        lhs = gemm.call_args.args[0]
        self.assertIs(lhs[0], payload)
        self.assertEqual(lhs[1].shape, (2, 3, 2))
        self.assertEqual(lhs[1].stride(), (12, 1, 3))
        self.assertEqual(lhs[1].data_ptr(), scales.data_ptr())
        self.assertIs(gemm.call_args.args[4], inputs.masked_m)
        self.assertEqual(gemm.call_args.args[5], inputs.expected_m)
        separate.assert_not_called()

    def test_unsupported_oai_rejected_before_gemm(self):
        for sail, interleaved, error in (
            (False, False, "only supported on SAIL"),
            (True, True, "only supports the"),
        ):
            runner, inputs, weights, state = _inputs()
            runner.config.gate_up_interleaved = interleaved
            with (
                self.subTest(sail=sail, interleaved=interleaved),
                patch.object(runner_module, "_is_sail", sail),
                patch.object(
                    runner_module.deep_gemm_wrapper,
                    "grouped_gemm_nt_f4f4bf16_masked",
                ) as gemm,
                self.assertRaisesRegex(NotImplementedError, error),
            ):
                self._run(runner, inputs, weights, state)
            gemm.assert_not_called()

    def test_invalid_oai_limits_rejected_before_gemm(self):
        """Invalid clamp parameters must fail before GEMM consumes the inputs."""
        for clamp, swiglu in (
            (None, None),
            (7.0, 8.0),
            (-0.5, None),
            (float("nan"), None),
        ):
            runner, inputs, weights, state = _inputs()
            runner.config.gemm1_clamp_limit = clamp
            runner.swiglu_limit = swiglu
            with (
                self.subTest(clamp=clamp, swiglu=swiglu),
                patch.object(runner_module, "_is_sail", True),
                patch.object(
                    runner_module.deep_gemm_wrapper,
                    "grouped_gemm_nt_f4f4bf16_masked",
                ) as gemm,
                self.assertRaisesRegex(ValueError, "OAI requires"),
            ):
                self._run(runner, inputs, weights, state)
            gemm.assert_not_called()

    def test_non_finite_oai_alpha_rejected_before_gemm(self):
        """Reject invalid alpha before the first GEMM consumes the inputs."""
        for alpha in _NON_FINITE_ALPHAS:
            runner, inputs, weights, state = _inputs()
            runner.config.gemm1_alpha = alpha
            with (
                self.subTest(alpha=alpha),
                patch.object(runner_module, "_is_sail", True),
                patch.object(
                    runner_module.deep_gemm_wrapper,
                    "grouped_gemm_nt_f4f4bf16_masked",
                ) as gemm,
                self.assertRaisesRegex(ValueError, "finite gemm1_alpha"),
            ):
                self._run(runner, inputs, weights, state)
            gemm.assert_not_called()

    def test_unsupported_oai_beta_rejected_before_gemm(self):
        """Unsupported beta must not silently use the kernel's fixed +1."""
        for beta in (0.0, 2.0):
            runner, inputs, weights, state = _inputs()
            runner.config.gemm1_beta = beta
            with (
                self.subTest(beta=beta),
                patch.object(runner_module, "_is_sail", True),
                patch.object(
                    runner_module.deep_gemm_wrapper,
                    "grouped_gemm_nt_f4f4bf16_masked",
                ) as gemm,
                self.assertRaisesRegex(ValueError, "only supports gemm1_beta"),
            ):
                self._run(runner, inputs, weights, state)
            gemm.assert_not_called()

    def test_masked_clamp_without_alpha_rejected_before_gemm(self):
        """SAIL masked MXFP4 must not silently ignore a post-SiLU clamp request."""
        for clamp in (0.0, 7.0):
            runner, inputs, weights, state = _inputs()
            runner.config.gemm1_alpha = None
            runner.config.gemm1_clamp_limit = clamp
            with (
                self.subTest(clamp=clamp),
                patch.object(runner_module, "_is_sail", True),
                patch.object(
                    runner_module.deep_gemm_wrapper,
                    "grouped_gemm_nt_f4f4bf16_masked",
                ) as gemm,
                self.assertRaisesRegex(ValueError, "requires gemm1_alpha"),
            ):
                self._run(runner, inputs, weights, state)
            gemm.assert_not_called()

    def test_default_beta_and_zero_clamp_reach_down_gemm(self):
        """Default OAI beta and zero clamp must preserve the full GEMM path."""
        for beta, clamp in ((None, 7.0), (1.0, 7.0), (None, 0.0), (1.0, 0.0)):
            runner, inputs, weights, state = _inputs()
            runner.config.gemm1_beta = beta
            runner.config.gemm1_clamp_limit = clamp

            def gemm(lhs, rhs, bias, output, *args):
                output.fill_(2.0)

            with (
                self.subTest(beta=beta, clamp=clamp),
                patch.object(runner_module, "_is_sail", True),
                patch.object(runner_module, "dispose_tensor"),
                patch.object(
                    runner_module.deep_gemm_wrapper,
                    "grouped_gemm_nt_f4f4bf16_masked",
                    side_effect=gemm,
                ),
                patch.object(
                    ops,
                    "silu_and_mul_masked_post_quant_mxfp4",
                    return_value=(
                        torch.zeros(2, 3, 64, dtype=torch.uint8),
                        torch.zeros(2, 2, 3, dtype=torch.uint16),
                    ),
                ) as fused,
            ):
                result = self._run(runner, inputs, weights, state)
            torch.testing.assert_close(
                result, torch.full((2, 3, 16), 2.0, dtype=torch.bfloat16)
            )
            self.assertEqual(fused.call_args.kwargs["gemm1_clamp_limit"], clamp)

    def test_situ_keeps_dedicated_activation(self):
        for alpha in (None, 1.702):
            runner, inputs, weights, state = _inputs()
            runner.config.activation = "situ"
            runner.config.gemm1_alpha = alpha
            runner.config.gemm1_beta = 0.0
            with (
                self.subTest(alpha=alpha),
                patch.object(runner_module, "_is_sail", True),
                patch.object(runner_module, "dispose_tensor"),
                patch.object(
                    runner_module.deep_gemm_wrapper, "grouped_gemm_nt_f4f4bf16_masked"
                ),
                patch.object(ops, "silu_and_mul_masked_post_quant_mxfp4") as fused,
            ):
                self._run(runner, inputs, weights, state)
            runner._apply_situ_and_mul.assert_called_once()
            self.assertIs(
                runner._apply_situ_and_mul.call_args.kwargs["masked_m"], inputs.masked_m
            )
            fused.assert_not_called()

    def test_plain_and_clamped_silu_do_not_enable_oai(self):
        for limit in (None, 8.0):
            runner, inputs, weights, state = _inputs()
            runner.config.gemm1_alpha = None
            runner.config.gemm1_beta = 0.0
            runner.config.gemm1_clamp_limit = None
            runner.swiglu_limit = limit
            with (
                self.subTest(limit=limit),
                patch.object(runner_module, "_is_sail", True),
                patch.object(runner_module, "dispose_tensor"),
                patch.object(
                    runner_module.deep_gemm_wrapper,
                    "grouped_gemm_nt_f4f4bf16_masked",
                ),
                patch.object(
                    ops,
                    "silu_and_mul_masked_post_quant_mxfp4",
                    return_value=(
                        torch.zeros(2, 3, 64, dtype=torch.uint8),
                        torch.zeros(2, 2, 3, dtype=torch.uint16),
                    ),
                ) as fused,
            ):
                self._run(runner, inputs, weights, state)
            self.assertIsNone(fused.call_args.kwargs["gemm1_alpha"])
            self.assertEqual(fused.call_args.kwargs["swiglu_limit"], limit)

    def test_contiguous_oai_keeps_bf16_reference_for_both_layouts(self):
        from sglang.srt.layers.quantization import ppu_mxfp4_utils as quant

        gate = torch.linspace(-10, 10, 3 * 128).reshape(3, 128).bfloat16()
        up = (gate.flip(-1) * 2).bfloat16()
        clipped_gate = gate.float().clamp(max=7.0)
        expected = (
            clipped_gate
            * torch.sigmoid(clipped_gate * 1.702)
            * (up.float().clamp(-7.0, 7.0) + 1)
        ).bfloat16()
        for interleaved in (False, True):
            runner, inputs, weights, state = _inputs(masked=False)
            runner.config.gate_up_interleaved = interleaved
            gateup = (
                torch.stack((gate, up), dim=-1).flatten(-2)
                if interleaved
                else torch.cat((gate, up), dim=-1)
            )

            def gemm(lhs, rhs, bias, output, *args):
                if output.shape[-1] == 256:
                    output.copy_(gateup)
                else:
                    output.zero_()

            with (
                self.subTest(interleaved=interleaved),
                patch.object(runner_module, "_is_sail", True),
                patch.dict(
                    "sys.modules",
                    {"deep_gemm": SimpleNamespace(preprocess_mxfp4_scales=lambda x: x)},
                ),
                patch.object(runner_module, "dispose_tensor"),
                patch.object(
                    runner_module.deep_gemm_wrapper,
                    "grouped_gemm_nt_f4f4bf16_nopad",
                    side_effect=gemm,
                ),
                patch.object(
                    quant,
                    "downcast_to_mxfp4",
                    return_value=(
                        torch.zeros(3, 64, dtype=torch.uint8),
                        torch.zeros(2, 3, dtype=torch.uint16).t(),
                    ),
                ) as downcast,
                patch.object(ops, "silu_and_mul_masked_post_quant_mxfp4") as masked,
                patch.object(ops, "silu_and_mul_post_quant_mxfp4") as plain,
            ):
                runner_module.DeepGemmRunnerCore._run_fp4_contiguous_gemm(
                    runner, inputs, weights, state
                )
            downcast.assert_called_once()
            torch.testing.assert_close(
                downcast.call_args.args[0], expected, rtol=0, atol=0
            )
            self.assertEqual(downcast.call_args.kwargs["axis"], 1)
            masked.assert_not_called()
            plain.assert_not_called()

    def test_wrapper_passes_runtime_parameters_and_padded_scale(self):
        x = torch.zeros(2, 3, 132, dtype=torch.bfloat16)
        masks = torch.tensor([2, 0], dtype=torch.int32)
        for kwargs, specialization, runtime in (
            ({}, (False, False), (0.0, 1, 0.0, 0.0)),
            ({"swiglu_limit": 8.0}, (True, False), (8.0, 1, 0.0, 0.0)),
            (
                {"gemm1_alpha": 1.702, "gemm1_clamp_limit": 7.0},
                (False, True),
                (0.0, 1, 1.702, 7.0),
            ),
            (
                {"gemm1_alpha": 1.702, "gemm1_clamp_limit": 0.0},
                (False, True),
                (0.0, 1, 1.702, 0.0),
            ),
        ):
            with (
                self.subTest(kwargs=kwargs),
                patch.object(
                    torch.Tensor,
                    "is_cuda",
                    new_callable=PropertyMock,
                    return_value=True,
                ),
                patch.object(ops, "_jit_ep_module") as jit,
            ):
                q, s = ops.silu_and_mul_masked_post_quant_mxfp4(
                    x, masks, expected_m=1, **kwargs
                )
            jit.assert_called_once_with(*specialization)
            args = jit.return_value.run.call_args.args
            self.assertIs(args[0], x)
            self.assertIs(args[3], masks)
            self.assertEqual(args[4:], runtime)
            self.assertEqual(q.shape, (2, 3, 33))
            self.assertEqual(s.shape, (2, 2, 3))
            self.assertEqual(s.stride(), (12, 3, 1))
            self.assertEqual(args[2].shape, (2, 4, 3))

    def test_wrapper_rejects_invalid_oai_parameters(self):
        """Invalid parameters must not fall back to SiLU, even for empty inputs."""
        for experts, rows in ((0, 3), (1, 0), (1, 1)):
            x = torch.zeros(experts, rows, 128, dtype=torch.bfloat16)
            masks = torch.full((experts,), rows, dtype=torch.int32)
            for kwargs, error in (
                (dict(gemm1_alpha=1.702), "OAI requires"),
                (
                    dict(gemm1_alpha=1.702, gemm1_clamp_limit=7.0, swiglu_limit=8.0),
                    "OAI requires",
                ),
                (
                    dict(gemm1_alpha=1.702, gemm1_clamp_limit=-0.5),
                    "non-negative gemm1_clamp_limit",
                ),
                (
                    dict(gemm1_alpha=1.702, gemm1_clamp_limit=float("nan")),
                    "non-negative gemm1_clamp_limit",
                ),
                *(
                    (
                        dict(gemm1_alpha=alpha, gemm1_clamp_limit=7.0),
                        "finite gemm1_alpha",
                    )
                    for alpha in _NON_FINITE_ALPHAS
                ),
                (dict(gemm1_clamp_limit=7.0), "requires gemm1_alpha"),
                (dict(gemm1_clamp_limit=0.0), "requires gemm1_alpha"),
            ):
                with (
                    self.subTest(experts=experts, rows=rows, kwargs=kwargs),
                    patch.object(
                        torch.Tensor,
                        "is_cuda",
                        new_callable=PropertyMock,
                        return_value=True,
                    ),
                    patch.object(ops, "_jit_ep_module") as jit,
                    self.assertRaisesRegex(ValueError, error),
                ):
                    ops.silu_and_mul_masked_post_quant_mxfp4(x, masks, **kwargs)
                jit.assert_not_called()

    def test_jit_specialization_and_cache_keys(self):
        from sglang.kernels.jit.utils import cache_once

        cached = cache_once(ops._jit_ep_module.__wrapped__)
        with (
            patch.object(ops, "is_sail_runtime", return_value=True),
            patch.object(ops, "load_jit", side_effect=[Mock(), Mock(), Mock()]) as load,
        ):
            modules = []
            for clamp, alpha in ((False, False), (True, False), (False, True)):
                module = cached(clamp, alpha)
                self.assertIs(cached(clamp, alpha), module)
                modules.append(module)
                strings = tuple(
                    "true" if value else "false" for value in (clamp, alpha)
                )
                self.assertEqual(
                    load.call_args.args,
                    ("silu_and_mul_masked_post_quant_mxfp4", *strings),
                )
                self.assertEqual(
                    load.call_args.kwargs["cuda_wrappers"],
                    [("run", f"SiluMulMxfp4EP<256,{strings[0]},{strings[1]}>::run")],
                )
            self.assertEqual(load.call_count, 3)
            self.assertEqual(len({id(module) for module in modules}), 3)


if __name__ == "__main__":
    unittest.main()
