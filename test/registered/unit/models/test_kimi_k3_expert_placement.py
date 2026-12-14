"""Kimi text and multimodal models expose the same initial expert layout."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.arg_groups.parallel_hook import handle_eplb_and_dispatch
from sglang.srt.configs.kimi_linear import KimiLinearConfig
from sglang.srt.layers.moe.topk import TopKOutputFormat
from sglang.srt.models import kimi_k3
from sglang.srt.models.kimi_k3 import (
    KimiK3ForConditionalGeneration,
    KimiK3LinearForCausalLM,
    KimiK3MoE,
)
from sglang.srt.runtime_context import get_context, get_exec
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _small_k3_config(**overrides) -> KimiLinearConfig:
    defaults = dict(
        num_hidden_layers=2,
        num_experts=16,
        num_experts_per_token=2,
        num_expert_group=1,
        topk_group=1,
        num_shared_experts=0,
    )
    defaults.update(overrides)
    return KimiLinearConfig(**defaults)


def _make_capture_experts(captured, *, quant_method=None):
    class _CaptureExperts(torch.nn.Module):
        should_fuse_routed_scaling_factor_in_topk = False
        runner_backend = None
        routing_method_type = None

        def __init__(self, **kwargs):
            super().__init__()
            self.quant_method = quant_method
            captured.update(kwargs)

    return _CaptureExperts


class TestKimiK3ExpertPlacement(CustomTestCase):
    def setUp(self):
        super().setUp()
        scope = get_context().override_server_args(
            enable_eplb=False,
            enable_eplb_async=False,
            ep_num_redundant_experts=0,
            init_expert_location="trivial",
        )
        scope.install()
        self.addCleanup(scope.restore)

    def test_text_and_multimodal_metadata(self):
        config = KimiLinearConfig(
            num_hidden_layers=93, num_experts=896, num_expert_group=1
        )
        with get_exec().moe.override(enable_eplb=False, ep_num_redundant_experts=0):
            text = KimiK3LinearForCausalLM.get_model_config_for_expert_location(config)
            multimodal = (
                KimiK3ForConditionalGeneration.get_model_config_for_expert_location(
                    SimpleNamespace(text_config=config)
                )
            )
        self.assertEqual(text, multimodal)
        self.assertEqual(
            (text.num_layers, text.num_logical_experts, text.num_groups), (93, 896, 1)
        )

    def test_get_moe_weights_filters_local_expert_parameters(self):
        moe = object.__new__(KimiK3MoE)
        local_w13 = torch.nn.Parameter(torch.randn(114, 16, 8))
        local_w2 = torch.nn.Parameter(torch.randn(114, 8, 8))
        global_scale = torch.nn.Parameter(torch.randn(114))
        global_scale._sglang_require_global_experts = True
        correction_bias = torch.nn.Parameter(torch.zeros(114))
        scalar_param = torch.nn.Parameter(torch.tensor(1.0))

        fake_experts = SimpleNamespace(
            num_local_experts=114,
            named_parameters=lambda: [
                ("w13_weight", local_w13),
                ("w2_weight", local_w2),
                ("global_scale", global_scale),
                ("correction_bias", correction_bias),
                ("scalar_param", scalar_param),
            ],
        )
        moe.experts = fake_experts
        weights = moe.get_moe_weights()
        self.assertEqual(len(weights), 2)
        self.assertFalse(weights[0].requires_grad)
        self.assertTrue(torch.equal(weights[0], local_w13.detach()))
        self.assertTrue(torch.equal(weights[1], local_w2.detach()))
        # Returned tensors must share storage with the parameters for in-place EPLB copies.
        weights[0][0].fill_(42.0)
        self.assertTrue(torch.all(local_w13.detach()[0] == 42.0))

    def test_multimodal_wrapper_forwards_routed_experts_weights(self):
        expected = {1: [torch.zeros(4, 2, 2)]}
        wrapper = object.__new__(KimiK3ForConditionalGeneration)
        wrapper.language_model = SimpleNamespace(
            routed_experts_weights_of_layer=expected
        )
        self.assertIs(wrapper.routed_experts_weights_of_layer, expected)

    def test_redundant_experts_included_in_moe_instantiation(self):
        config = _small_k3_config()
        for redundant, expected_redundant, expected_total in (
            (8, 8, 24),
            (None, 0, 16),
        ):
            with self.subTest(redundant=redundant):
                captured = {}
                with (
                    get_exec().moe.override(
                        enable_eplb=True, ep_num_redundant_experts=redundant
                    ),
                    patch(
                        "sglang.srt.models.kimi_k3.get_moe_impl_class",
                        return_value=_make_capture_experts(captured),
                    ),
                    patch("sglang.srt.models.kimi_k3.MoEGate"),
                    patch("sglang.srt.models.kimi_k3.TopK"),
                ):
                    moe = KimiK3MoE(config)
                self.assertEqual(moe.num_redundant_experts, expected_redundant)
                self.assertEqual(captured["num_experts"], expected_total)

    def test_rejects_async_eplb(self):
        config = _small_k3_config()
        with get_exec().moe.override(enable_eplb=True, enable_eplb_async=True):
            with self.assertRaisesRegex(ValueError, "--enable-eplb-async"):
                KimiK3MoE(config)

    def test_rejects_online_eplb_for_incompatible_mxfp4_layouts(self):
        config = _small_k3_config()
        cases = [
            (
                "ppu_deepgemm_w4a8",
                SimpleNamespace(use_deepgemm_mxfp4_w4a8=True),
                "PPU MXFP4 W4A8",
            ),
            (
                "ppu_megamoe_w4a8",
                SimpleNamespace(_mega_moe_mma_type="fp8xmxfp4"),
                "PPU MXFP4 W4A8",
            ),
            (
                "aiter_mxfp4",
                SimpleNamespace(use_aiter_moe=True),
                "AITER MXFP4",
            ),
        ]
        for label, quant_method, pattern in cases:
            with self.subTest(case=label):
                captured = {}
                with (
                    get_exec().moe.override(enable_eplb=True),
                    patch(
                        "sglang.srt.models.kimi_k3.get_moe_impl_class",
                        return_value=_make_capture_experts(
                            captured, quant_method=quant_method
                        ),
                    ),
                    patch("sglang.srt.models.kimi_k3.MoEGate"),
                    patch("sglang.srt.models.kimi_k3.TopK"),
                ):
                    with self.assertRaisesRegex(ValueError, pattern):
                        KimiK3MoE(config)

        # Static redundant experts without online EPLB remain allowed for W4A8
        # because each rank preprocesses its initial local experts together.
        captured = {}
        with (
            get_exec().moe.override(enable_eplb=False, ep_num_redundant_experts=4),
            patch(
                "sglang.srt.models.kimi_k3.get_moe_impl_class",
                return_value=_make_capture_experts(
                    captured,
                    quant_method=SimpleNamespace(use_deepgemm_mxfp4_w4a8=True),
                ),
            ),
            patch("sglang.srt.models.kimi_k3.MoEGate"),
            patch("sglang.srt.models.kimi_k3.TopK"),
        ):
            moe = KimiK3MoE(config)
        self.assertEqual(moe.num_redundant_experts, 4)
        self.assertEqual(captured["num_experts"], 20)

    def test_rejects_bypassed_topk_with_expert_placement_remapping(self):
        config = _small_k3_config(hidden_act="silu")
        for overrides in (
            dict(enable_eplb=True),
            dict(ep_num_redundant_experts=4),
            dict(init_expert_location="random"),
        ):
            with self.subTest(**overrides):
                captured = {}
                fake_topk = SimpleNamespace(
                    topk_config=SimpleNamespace(output_format=TopKOutputFormat.BYPASSED),
                    bind_runner_backend=lambda *args, **kwargs: None,
                )
                with (
                    get_exec().moe.override(**overrides),
                    patch(
                        "sglang.srt.models.kimi_k3.get_moe_impl_class",
                        return_value=_make_capture_experts(captured),
                    ),
                    patch("sglang.srt.models.kimi_k3.MoEGate"),
                    patch("sglang.srt.models.kimi_k3.TopK", return_value=fake_topk),
                ):
                    with self.assertRaisesRegex(ValueError, "bypassed TopK routing"):
                        KimiK3MoE(config)

    def test_handle_eplb_and_dispatch_selects_algorithm_for_redundant_experts(self):
        for moe_a2a_backend, expected in (
            ("none", "dynamic"),
            ("deepep", "static"),
        ):
            with self.subTest(moe_a2a_backend=moe_a2a_backend):
                args = ServerArgs(
                    model_path="dummy",
                    tp_size=2,
                    ep_size=2,
                    moe_a2a_backend=moe_a2a_backend,
                    ep_num_redundant_experts=8,
                )
                self.assertIsNone(resolved_view(args).ep_dispatch_algorithm)
                handle_eplb_and_dispatch(args)
                self.assertEqual(resolved_view(args).ep_dispatch_algorithm, expected)

    def test_causal_lm_initializer_builds_routed_experts_weights_mapping(self):
        config = _small_k3_config(num_hidden_layers=4)
        moe_l1 = object.__new__(KimiK3MoE)
        w13 = torch.nn.Parameter(torch.randn(8, 4, 2))
        w2 = torch.nn.Parameter(torch.randn(8, 2, 4))
        moe_l1.experts = SimpleNamespace(
            num_local_experts=8,
            named_parameters=lambda: [("w13_weight", w13), ("w2_weight", w2)],
        )
        moe_l3_out_of_stage = object.__new__(KimiK3MoE)
        moe_l3_out_of_stage.experts = SimpleNamespace(
            num_local_experts=8,
            named_parameters=lambda: [],
        )

        class _FakeLinearModel(torch.nn.Module):
            def __init__(self, *_args, **_kwargs):
                super().__init__()
                self.start_layer = 1
                self.end_layer = 3
                self.layers = [
                    SimpleNamespace(mlp=torch.nn.Identity()),
                    SimpleNamespace(mlp=moe_l1),
                    SimpleNamespace(mlp=torch.nn.Identity()),
                    SimpleNamespace(mlp=moe_l3_out_of_stage),
                ]

        fake_parallel = SimpleNamespace(
            pp_group=SimpleNamespace(is_last_rank=False),
            enable_dp_lm_head=False,
        )
        with (
            patch.object(kimi_k3, "_is_hip", True),
            patch.object(kimi_k3, "KimiK3LinearModel", _FakeLinearModel),
            patch.object(kimi_k3, "get_parallel", return_value=fake_parallel),
            patch.object(kimi_k3, "LogitsProcessor", return_value=torch.nn.Identity()),
        ):
            lm = KimiK3LinearForCausalLM(config)

        mapping = lm.routed_experts_weights_of_layer
        self.assertEqual(list(mapping.keys()), [1])
        self.assertEqual(len(mapping[1]), 2)
        self.assertTrue(torch.equal(mapping[1][0], w13.detach()))
        self.assertTrue(torch.equal(mapping[1][1], w2.detach()))


if __name__ == "__main__":
    unittest.main()
