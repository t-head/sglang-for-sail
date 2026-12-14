"""Masked MXFP4 OAI accuracy, GEMM integration and activation/graph regressions."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.kernels.jit.utils.common import is_sail_runtime
from sglang.kernels.ops.activation.silu_mul_quant import (
    _jit_ep_module,
    silu_and_mul_masked_post_quant_mxfp4,
)
from sglang.srt.utils.device import get_device_sm
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=120, suite="extra-test-1-gpu-ppu")

_SHAPES = [
    (1, 1, 2),
    (4, 33, 66),
    (4, 67, 1536),
    (4, 37, 2048),
    (8, 131, 3072),
    (4, 33, 640),
    (8, 257, 512),
]
_OAI = dict(gemm1_alpha=1.702, gemm1_clamp_limit=7.0)


def _activation_cpu(x, kwargs):
    gate, up = x.cpu().float().chunk(2, -1)
    if kwargs.get("gemm1_alpha") is not None:
        limit = kwargs["gemm1_clamp_limit"]
        gate = gate.clamp(max=limit)
        up = up.clamp(-limit, limit)
        return (
            (gate * torch.sigmoid(gate * kwargs["gemm1_alpha"]) * (up + 1))
            .bfloat16()
            .float()
        )
    limit = kwargs.get("swiglu_limit")
    if limit is not None:
        limit = torch.tensor(limit, dtype=torch.bfloat16).float().item()
        gate = gate.clamp(max=limit)
        up = up.clamp(-limit, limit)
        return gate * torch.sigmoid(gate) * up
    return ((gate * torch.sigmoid(gate)).bfloat16() * up.bfloat16()).float()


def _quantize_cpu(prod):
    """Independent E2M1 round-to-nearest-even and per-32-element E8M0 reference."""
    h = prod.shape[-1]
    padded = F.pad(prod, (0, (-h) % 64))
    groups = padded.reshape(*prod.shape[:-1], -1, 32)
    scale = torch.pow(
        2.0, torch.ceil(torch.log2(groups.abs().amax(-1).clamp_min(1e-10) / 6.0))
    )
    scaled = (groups / scale.unsqueeze(-1)).flatten(-2)[..., :h]
    boundaries = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    magnitude = scaled.abs().contiguous()
    codes = torch.bucketize(magnitude, boundaries)
    at_tie = magnitude == boundaries[codes.clamp(max=6)]
    codes += (at_tie & (codes % 2 == 1)).long()
    codes = (codes | (torch.signbit(scaled).long() << 3)).to(torch.uint8)
    payload = codes[..., ::2] | (codes[..., 1::2] << 4)
    exponent = (torch.log2(scale) + 127).to(torch.int32)
    exponent[..., torch.arange(exponent.shape[-1]) * 32 >= h] = 0
    packed = exponent[..., ::2] | (exponent[..., 1::2] << 8)
    return payload, packed


def _dequantize_cpu(payload, packed, h):
    lut = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ]
    )
    codes = torch.stack((payload & 15, payload >> 4), -1).flatten(-2).long()
    exponent = torch.stack((packed & 255, packed >> 8), -1).flatten(-2)
    scale = torch.pow(2.0, exponent.float() - 127).repeat_interleave(32, -1)[..., :h]
    return lut[codes] * scale


def _assert_bitexact(a, b, masks):
    for e, m in enumerate(masks):
        torch.testing.assert_close(a[0][e, :m], b[0][e, :m], rtol=0, atol=0)
        torch.testing.assert_close(
            a[1][e, :, :m].int(), b[1][e, :, :m].int(), rtol=0, atol=0
        )


@unittest.skipUnless(
    is_sail_runtime() and get_device_sm() != 80,
    "Masked MXFP4 conversion requires SAIL with MXFP4 support",
)
class TestMaskedMXFP4(CustomTestCase):
    def _check_accuracy(self, x, masks, kwargs, *, check_quantization_rms=True):
        mm = torch.tensor(masks, dtype=torch.int32, device="cuda")
        q, s = silu_and_mul_masked_post_quant_mxfp4(x, mm, **kwargs)
        e, t, two_h = x.shape
        h = two_h // 2
        self.assertEqual(q.shape, (e, t, h // 2))
        self.assertEqual(s.shape, (e, (h + 63) // 64, t))
        self.assertEqual(q.dtype, torch.uint8)
        self.assertEqual(s.dtype, torch.uint16)
        self.assertEqual(s.stride(), (4 * ((h + 255) // 256) * t, t, 1))
        prod = _activation_cpu(x, kwargs)
        rq, rs = _quantize_cpu(prod)
        q_cpu, s_cpu = q.cpu(), s.cpu().int().permute(0, 2, 1)
        diffs = total = scale_diffs = scale_total = 0
        max_rms = 0.0
        for expert, m in enumerate(masks):
            if not m:
                continue
            out_q, out_s = q_cpu[expert, :m], s_cpu[expert, :m]
            diffs += int((out_q != rq[expert, :m]).sum())
            total += out_q.numel()
            scale_diffs += int((out_s != rs[expert, :m]).sum())
            scale_total += out_s.numel()
            deq = _dequantize_cpu(out_q, out_s, h)
            ref = prod[expert, :m]
            rms = (
                (deq - ref).square().mean() / ref.square().mean().clamp_min(1e-20)
            ).sqrt()
            max_rms = max(max_rms, float(rms))
        # Allow rare sigmoid BF16 rounding-boundary differences, not bitexactness.
        self.assertLess(diffs / total, 0.005)
        self.assertLess(scale_diffs / scale_total, 0.001)
        if check_quantization_rms:
            self.assertLess(max_rms, 0.15)
        print(
            json.dumps(
                dict(
                    shape=list(x.shape),
                    activation=kwargs,
                    payload_diff_ratio=diffs / total,
                    scale_diff_ratio=scale_diffs / scale_total,
                    max_relative_rms=max_rms,
                )
            ),
            flush=True,
        )
        return q, s

    def test_oai_accuracy_shapes_and_launch_hint(self):
        for e, t, h in _SHAPES:
            torch.manual_seed(42)
            x = (
                torch.randn(e, t, 2 * h, device="cuda", dtype=torch.bfloat16) * 8
            ).contiguous()
            masks = [t] if e == 1 else [0, 1, t // 2, t] * (e // 4)
            mm = torch.tensor(masks, dtype=torch.int32, device="cuda")
            with self.subTest(shape=(e, t, h)):
                baseline = self._check_accuracy(x, masks, _OAI)
                for expected in (0, 1, 16, t, t * 2):
                    _assert_bitexact(
                        baseline,
                        silu_and_mul_masked_post_quant_mxfp4(
                            x, mm, expected_m=expected, **_OAI
                        ),
                        masks,
                    )

    def test_real_grouped_gemm_oai_down_gemm(self):
        import deep_gemm

        from sglang.srt.hardware_backend.sail.deep_gemm import (
            entrypoint as sail_entrypoint,
        )
        from sglang.srt.hardware_backend.sail.moe.deepgemm_ep import (
            SailDeepGemmEpRunnerCore,
        )
        from sglang.srt.runtime_context import get_context

        def prepare(value):
            payload, packed = _quantize_cpu(value.float())
            raw_scale = (
                torch.stack((packed & 255, packed >> 8), -1)
                .flatten(-2)
                .to(torch.uint8)
                .cuda()
            )
            scales = deep_gemm.preprocess_mxfp4_scales(raw_scale)
            return (payload.cuda(), scales), _dequantize_cpu(
                payload, packed, value.shape[-1]
            )

        def relative_rms(actual, expected):
            return float(
                (actual.float() - expected).norm() / expected.norm().clamp_min(1e-20)
            )

        # Padded hidden scales and token tails must survive both real GEMMs.
        for e, t, k, h in ((4, 33, 256, 128), (4, 67, 512, 640), (4, 131, 512, 1536)):
            with self.subTest(shape=(e, t, k, h)):
                torch.manual_seed(49)
                x, x_ref = prepare(torch.randn(e, t, k).bfloat16())
                w13, w13_ref = prepare((torch.randn(e, 2 * h, k) / k**0.5).bfloat16())
                w2, w2_ref = prepare((torch.randn(e, k, h) / h**0.5).bfloat16())
                masks = [0, 1, t // 2, t]
                mm = torch.tensor(masks, dtype=torch.int32, device="cuda")
                first = torch.empty(e, t, 2 * h, dtype=torch.bfloat16, device="cuda")
                runner = SimpleNamespace()
                runner.config = SimpleNamespace(
                    activation="silu",
                    gate_up_interleaved=False,
                    gemm1_beta=1.0,
                    **_OAI,
                )
                runner.swiglu_limit = None
                inputs = SimpleNamespace(
                    hidden_states=x[0],
                    hidden_states_scale=x[1],
                    masked_m=mm,
                    expected_m=1,
                )
                weights = SimpleNamespace(
                    w13_weight=w13[0],
                    w13_scale=w13[1],
                    w2_weight=w2[0],
                    w2_scale=w2[1],
                    b13=None,
                    b2=None,
                )
                with (
                    get_context().override_server_args(model_path="dummy"),
                    patch(
                        "sglang.srt.layers.deep_gemm_wrapper.compile_utils."
                        "_ENABLE_JIT_DEEPGEMM_PRECOMPILE",
                        False,
                    ),
                ):
                    sail_entrypoint.grouped_gemm_nt_f4f4bf16_masked(
                        x, w13, None, first, mm, 1
                    )
                    # Compare to the same quantized OAI baseline, not the
                    # distribution-dependent intrinsic FP4 quantization error.
                    q, s = silu_and_mul_masked_post_quant_mxfp4(first, mm, **_OAI)
                    rq, rs = _quantize_cpu(_activation_cpu(first, _OAI))
                    qc, sc = q.cpu(), s.cpu().int().permute(0, 2, 1)
                    payload_diff = scale_diff = payload_total = scale_total = 0
                    for expert, m in enumerate(masks):
                        payload_diff += int((qc[expert, :m] != rq[expert, :m]).sum())
                        scale_diff += int((sc[expert, :m] != rs[expert, :m]).sum())
                        payload_total += qc[expert, :m].numel()
                        scale_total += sc[expert, :m].numel()
                    self.assertLess(payload_diff / payload_total, 0.005)
                    self.assertLess(scale_diff / scale_total, 0.001)
                    # Independent CPU OAI + quantization, using the same BF16
                    # first GEMM, isolates the fused activation/down-scale path.
                    reference = torch.bmm(
                        _dequantize_cpu(rq, rs, h), w2_ref.transpose(1, 2)
                    )
                    actual = SailDeepGemmEpRunnerCore._run_masked_fp4_gemm(
                        runner,
                        inputs,
                        weights,
                        {"hidden_states_device": torch.device("cuda")},
                    ).cpu()
                first_ref = torch.bmm(x_ref, w13_ref.transpose(1, 2))
                first_cpu = first.cpu()
                first_error = down_error = 0.0
                for expert, m in enumerate(masks):
                    if not m:
                        continue
                    self.assertTrue(torch.isfinite(actual[expert, :m]).all())
                    first_error = max(
                        first_error,
                        relative_rms(first_cpu[expert, :m], first_ref[expert, :m]),
                    )
                    down_error = max(
                        down_error,
                        relative_rms(actual[expert, :m], reference[expert, :m]),
                    )
                self.assertLess(first_error, 0.01)
                self.assertLess(down_error, 0.02)
                print(
                    json.dumps(
                        dict(
                            integration_shape=[e, t, k, h],
                            masked_m=masks,
                            first_gemm_relative_rms=first_error,
                            payload_diff_ratio=payload_diff / payload_total,
                            scale_diff_ratio=scale_diff / scale_total,
                            oai_down_gemm_relative_rms=down_error,
                        )
                    ),
                    flush=True,
                )

    def test_oai_parameters_and_clamp_boundaries(self):
        """Zero clamp preserves negative gate outputs; padding must not alter scales."""
        for alpha, limit, h in (
            (1.0, 4.0, 128),
            (1.702, 7.0, 128),
            (2.5, 12.0, 128),
            (1.702, 0.0, 2),
            (1.702, 0.0, 66),
        ):
            points = torch.tensor(
                [-1.0, -limit, -20.0, -0.0, 0.0, 1.0, limit, 20.0],
                dtype=torch.bfloat16,
                device="cuda",
            )
            gate = points.repeat((h + 7) // 8)[:h].reshape(1, 1, h)
            up = gate.flip(-1)
            x = torch.cat((gate, up), -1).contiguous()
            with self.subTest(alpha=alpha, limit=limit, h=h):
                # Constructed boundaries check the quantizer oracle, not a
                # distribution-dependent RMS bound on intrinsic FP4 loss.
                self._check_accuracy(
                    x,
                    [1],
                    dict(gemm1_alpha=alpha, gemm1_clamp_limit=limit),
                    check_quantization_rms=False,
                )

    def test_plain_and_clamped_silu_accuracy(self):
        for limit in (None, 8.0):
            torch.manual_seed(43)
            x = torch.randn(4, 67, 2 * 640, device="cuda", dtype=torch.bfloat16) * 8
            with self.subTest(limit=limit):
                self._check_accuracy(x, [0, 1, 33, 67], dict(swiglu_limit=limit))

    def test_feature_is_distinct_from_plain_silu(self):
        x = (
            torch.cat((torch.ones(1, 1, 128), torch.zeros(1, 1, 128)), -1)
            .cuda()
            .bfloat16()
        )
        masks = torch.ones(1, dtype=torch.int32, device="cuda")
        oai = self._check_accuracy(x, [1], _OAI)
        plain = silu_and_mul_masked_post_quant_mxfp4(x, masks)
        self.assertFalse(torch.equal(oai[0], plain[0]))
        self.assertGreater(
            _dequantize_cpu(oai[0].cpu(), oai[1].cpu().int().permute(0, 2, 1), 128)
            .abs()
            .sum(),
            0,
        )
        self.assertEqual(plain[0].count_nonzero().item(), 0)

    def test_masked_rows_remain_unwritten(self):
        e, t, h = 4, 33, 66
        torch.manual_seed(44)
        x = torch.randn(e, t, 2 * h, device="cuda", dtype=torch.bfloat16)
        masks = [0, 1, 17, t]
        mm = torch.tensor(masks, dtype=torch.int32, device="cuda")
        for kwargs in ({}, dict(swiglu_limit=8.0), _OAI):
            with self.subTest(activation=kwargs):
                baseline = silu_and_mul_masked_post_quant_mxfp4(x, mm, **kwargs)
                q = torch.full_like(baseline[0], 0xA5)
                s = torch.full((e, 4, t), 0xA5A5, dtype=torch.uint16, device="cuda")
                module = _jit_ep_module(
                    kwargs.get("swiglu_limit") is not None,
                    kwargs.get("gemm1_alpha") is not None,
                )
                module.run(
                    x,
                    q,
                    s,
                    mm,
                    kwargs.get("swiglu_limit", 0.0),
                    1,
                    kwargs.get("gemm1_alpha", 0.0),
                    kwargs.get("gemm1_clamp_limit", 0.0),
                )
                _assert_bitexact((q, s[:, :2]), baseline, masks)
                for expert, m in enumerate(masks):
                    self.assertTrue((q[expert, m:] == 0xA5).all().item())
                    self.assertTrue((s[expert, :, m:].int() == 0xA5A5).all().item())

    def test_cuda_graph_replay_updates_input_and_masks(self):
        e, t, h = 4, 67, 1536
        torch.manual_seed(45)
        x = torch.randn(e, t, 2 * h, device="cuda", dtype=torch.bfloat16) * 8
        mm = torch.tensor([0, 1, 33, t], dtype=torch.int32, device="cuda")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                silu_and_mul_masked_post_quant_mxfp4(x, mm, expected_m=1, **_OAI)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = silu_and_mul_masked_post_quant_mxfp4(x, mm, expected_m=1, **_OAI)
        for seed, masks in ((46, [t, 0, 3, 33]), (47, [0, t, 1, 0]), (48, [t] * e)):
            with self.subTest(seed=seed):
                torch.manual_seed(seed)
                x.copy_(torch.randn_like(x) * 8)
                mm.copy_(torch.tensor(masks, dtype=torch.int32, device="cuda"))
                graph.replay()
                eager = self._check_accuracy(x, masks, _OAI)
                _assert_bitexact(captured, eager, masks)

    def test_empty_inputs_and_invalid_oai_parameters(self):
        for e, t in ((0, 3), (2, 0)):
            x = torch.empty(e, t, 132, dtype=torch.bfloat16, device="cuda")
            mm = torch.zeros(e, dtype=torch.int32, device="cuda")
            q, s = silu_and_mul_masked_post_quant_mxfp4(x, mm, **_OAI)
            self.assertEqual(q.shape, (e, t, 33))
            self.assertEqual(s.shape, (e, 2, t))
        for e, t in ((0, 3), (2, 0), (1, 1)):
            x = torch.zeros(e, t, 128, dtype=torch.bfloat16, device="cuda")
            mm = torch.full((e,), t, dtype=torch.int32, device="cuda")
            for kwargs, error in (
                (dict(gemm1_alpha=1.702), "OAI requires"),
                (dict(swiglu_limit=8.0, **_OAI), "OAI requires"),
                (
                    dict(gemm1_alpha=1.702, gemm1_clamp_limit=-0.5),
                    "non-negative gemm1_clamp_limit",
                ),
                (
                    dict(gemm1_alpha=1.702, gemm1_clamp_limit=float("nan")),
                    "non-negative gemm1_clamp_limit",
                ),
                (dict(gemm1_clamp_limit=7.0), "requires gemm1_alpha"),
                (dict(gemm1_clamp_limit=0.0), "requires gemm1_alpha"),
            ):
                with (
                    self.subTest(shape=(e, t), kwargs=kwargs),
                    self.assertRaisesRegex(ValueError, error),
                ):
                    silu_and_mul_masked_post_quant_mxfp4(x, mm, **kwargs)


if __name__ == "__main__":
    unittest.main()
