"""GLM-5.3 / GLM-5.3-Flash mega gate admission, scoring pass-through and
routing-semantics parity (CPU-only).

Admission negatives guard every release condition so only the verified
sigmoid noaux_tc (single expert group) semantics are admitted. The parity
test compares the framework's pure-torch noaux_tc reference against the
DeepGEMM sigmoid epilogue formula and reports mismatch statistics instead
of a bare pass/fail.
"""

import sys
import unittest
from contextlib import ExitStack, contextmanager
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.kernels.ops.moe.mega_gate import bf16_mega_gate
from sglang.srt.layers.moe import mega_gate as mega_gate_runtime
from sglang.srt.layers.moe import topk as topk_module
from sglang.srt.layers.moe.topk import TopK, biased_grouped_topk_impl
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_model,
    get_parallel,
)

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

_NUM_EXPERTS = 256
_HIDDEN = 6144
_TOP_K = 8
_SCALING = 2.5


def _glm_moe(model_type="glm_moe_dsa"):
    bias = torch.zeros(_NUM_EXPERTS, dtype=torch.float32)
    with (
        get_context().override_server_args(),
        get_model().override(
            shared_experts=SharedExpertsConfig(num_fused_shared_experts=0)
        ),
    ):
        return SimpleNamespace(
            config=SimpleNamespace(
                model_type=model_type,
                hidden_size=_HIDDEN,
                num_experts_per_tok=_TOP_K,
                topk_method="noaux_tc",
                image_token_id=99,
            ),
            gate=SimpleNamespace(
                weight=torch.zeros((_NUM_EXPERTS, _HIDDEN), dtype=torch.bfloat16),
                e_score_correction_bias=bias,
                e_score_correction_bias_vl=None,
            ),
            topk=TopK(
                top_k=_TOP_K,
                layer_id=0,
                scoring_func="sigmoid",
                renormalize=True,
                use_grouped_topk=True,
                num_expert_group=1,
                topk_group=1,
                correction_bias=bias,
                routed_scaling_factor=_SCALING,
                apply_routed_scaling_factor_on_output=True,
            ),
            is_hash=False,
            num_fused_shared_experts=0,
            layer_id=0,
            routed_scaling_factor=_SCALING,
            routed_scaling_factor_fused_in_topk=True,
            mega_shared_l1_weights=None,
            mega_shared_l2_weights=None,
        )


def _glm_moe_real_flash():
    """MoE stand-in whose config is a real Glm5NextTextConfig instance --
    the config object Flash MoE layers actually receive (DeepseekV2MoE via
    Glm5NextMoE). Routing fields mirror the official zai-org/GLM-5.3-Flash
    text_config; gate/bias/TopK shapes are derived from that config."""
    from sglang.srt.configs.glm5_next import Glm5NextTextConfig

    config = Glm5NextTextConfig(
        n_routed_experts=288,
        num_experts_per_tok=8,
        hidden_size=4096,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        scoring_func="sigmoid",
        topk_method="noaux_tc",
        routed_scaling_factor=2.5,
        n_shared_experts=1,
    )
    num_experts = config.n_routed_experts
    hidden = config.hidden_size
    top_k = config.num_experts_per_tok
    bias = torch.zeros(num_experts, dtype=torch.float32)
    with (
        get_context().override_server_args(),
        get_model().override(
            shared_experts=SharedExpertsConfig(num_fused_shared_experts=0)
        ),
    ):
        return SimpleNamespace(
            config=config,
            gate=SimpleNamespace(
                weight=torch.zeros((num_experts, hidden), dtype=torch.bfloat16),
                e_score_correction_bias=bias,
                e_score_correction_bias_vl=None,
            ),
            topk=TopK(
                top_k=top_k,
                layer_id=0,
                scoring_func=config.scoring_func,
                renormalize=config.norm_topk_prob,
                use_grouped_topk=True,
                num_expert_group=config.n_group,
                topk_group=config.topk_group,
                correction_bias=bias,
                routed_scaling_factor=config.routed_scaling_factor,
                apply_routed_scaling_factor_on_output=True,
            ),
            is_hash=False,
            num_fused_shared_experts=0,
            layer_id=0,
            routed_scaling_factor=config.routed_scaling_factor,
            routed_scaling_factor_fused_in_topk=True,
            mega_shared_l1_weights=None,
            mega_shared_l2_weights=None,
        )


@contextmanager
def _glm_device_env(sm=89, sail=True):
    with (
        get_context().override_server_args(
            model_path="dummy", enable_deterministic_inference=False
        ),
        patch.object(mega_gate_runtime, "_device_sm", sm),
        patch.object(mega_gate_runtime, "_is_sail", sail),
        # v1.0.0 probe imports DeepGEMM; keep CPU admission tests independent
        # of the installed library by mirroring its SM arithmetic here.
        patch.object(
            mega_gate_runtime,
            "_sail_mega_gate_available",
            lambda: sm >= 89 and sm // 10 == 8,
        ),
    ):
        yield


class TestMegaGateGlmAdmission(CustomTestCase):
    def test_glm_models_admitted(self):
        supported = mega_gate_runtime.mega_gate_supported
        with _glm_device_env():
            for model_type in ("glm_moe_dsa", "glm5_next"):
                with self.subTest(model_type=model_type):
                    self.assertTrue(supported(_glm_moe(model_type)))
            # Flash MoE layers receive the text sub-config (model_type
            # glm5_next_text), not the outer glm5_next label: exercise the
            # real Glm5NextTextConfig class instead of a synthetic label.
            with self.subTest(model_type="glm5_next_text_real_config"):
                moe = _glm_moe_real_flash()
                self.assertEqual(moe.config.model_type, "glm5_next_text")
                self.assertTrue(supported(moe))

    def test_real_flash_text_config_guards_reject(self):
        supported = mega_gate_runtime.mega_gate_supported
        with _glm_device_env():
            # The release guards must also bind on the real config class.
            moe = _glm_moe_real_flash()
            moe.topk.topk_config.num_expert_group = 8
            self.assertFalse(supported(moe))
            moe = _glm_moe_real_flash()
            moe.topk.topk_config.renormalize = False
            self.assertFalse(supported(moe))
            moe = _glm_moe_real_flash()
            moe.num_fused_shared_experts = 1
            self.assertFalse(supported(moe))

    def test_grouped_degenerate_and_ungrouped_both_admitted(self):
        supported = mega_gate_runtime.mega_gate_supported
        with _glm_device_env():
            moe = _glm_moe()
            moe.topk.topk_config.use_grouped_topk = False
            self.assertTrue(supported(moe))
            moe.topk.topk_config.use_grouped_topk = True
            self.assertTrue(supported(moe))

    def test_every_guard_rejects(self):
        supported = mega_gate_runtime.mega_gate_supported
        with _glm_device_env():
            # Multi-group routing is not the verified global top-k semantics.
            moe = _glm_moe()
            moe.topk.topk_config.num_expert_group = 8
            self.assertFalse(supported(moe))
            moe = _glm_moe()
            moe.topk.topk_config.topk_group = 4
            self.assertFalse(supported(moe))
            # Non-sigmoid scoring.
            for scoring in ("softmax", "sqrtsoftplus", "relu"):
                moe = _glm_moe()
                moe.topk.topk_config.scoring_func = scoring
                self.assertFalse(supported(moe))
            # Without renormalization the fused weights would differ.
            moe = _glm_moe()
            moe.topk.topk_config.renormalize = False
            self.assertFalse(supported(moe))
            # Only noaux_tc is verified.
            for method in ("greedy", "group_limited_greedy", None):
                moe = _glm_moe()
                moe.config.topk_method = method
                self.assertFalse(supported(moe))
            # Other model types stay rejected.
            for model_type in ("deepseek_v32", "deepseek_v2", "glm4_moe", "qwen3_moe"):
                self.assertFalse(supported(_glm_moe(model_type)))
            # FP32 gate weights stay rejected (telechat case).
            moe = _glm_moe()
            moe.gate.weight = moe.gate.weight.float()
            self.assertFalse(supported(moe))
            # Shape guards.
            moe = _glm_moe()
            moe.gate.weight = torch.zeros((_NUM_EXPERTS, 6143), dtype=torch.bfloat16)
            self.assertFalse(supported(moe))
            moe = _glm_moe()
            moe.gate.weight = torch.zeros((254, _HIDDEN), dtype=torch.bfloat16)
            moe.gate.e_score_correction_bias = torch.zeros(254)
            self.assertFalse(supported(moe))
            moe = _glm_moe()
            moe.gate.weight = torch.zeros((516, _HIDDEN), dtype=torch.bfloat16)
            moe.gate.e_score_correction_bias = torch.zeros(516)
            self.assertFalse(supported(moe))
            # top_k mismatch / out of range.
            moe = _glm_moe()
            moe.topk.topk_config.top_k = _TOP_K + 1
            self.assertFalse(supported(moe))
            moe = _glm_moe()
            moe.config.num_experts_per_tok = 33
            moe.topk.topk_config.top_k = 33
            self.assertFalse(supported(moe))
            # Non-FP32 correction bias.
            moe = _glm_moe()
            moe.gate.e_score_correction_bias = torch.zeros(
                _NUM_EXPERTS, dtype=torch.bfloat16
            )
            self.assertFalse(supported(moe))
            # Fused shared experts / waterfill / deterministic.
            moe = _glm_moe()
            moe.num_fused_shared_experts = 1
            self.assertFalse(supported(moe))
            moe = _glm_moe()
            moe.topk.enable_waterfill = True
            self.assertFalse(supported(moe))
            moe = _glm_moe()
            with get_exec().deterministic.override(enable_deterministic_inference=True):
                self.assertFalse(supported(moe))
            # Custom routing / torch native.
            moe = _glm_moe()
            moe.topk.topk_config.custom_routing_function = lambda *a: None
            self.assertFalse(supported(moe))
            moe = _glm_moe()
            moe.topk.topk_config.torch_native = True
            self.assertFalse(supported(moe))
            # Shared topk slots.
            moe = _glm_moe()
            moe.topk.topk_config.shared_experts = SharedExpertsConfig(
                num_fused_shared_experts=1
            )
            self.assertFalse(supported(moe))

    def test_device_gate(self):
        supported = mega_gate_runtime.mega_gate_supported
        with _glm_device_env(sm=80, sail=True):
            self.assertFalse(supported(_glm_moe()))
        with _glm_device_env(sm=100, sail=False):
            # GLM admission is SAIL (PPU) only; non-SAIL keeps the
            # pre-existing deepseek_v41-only admission.
            for moe in (
                _glm_moe("glm_moe_dsa"),
                _glm_moe("glm5_next"),
                _glm_moe_real_flash(),
            ):
                self.assertFalse(supported(moe))
        with _glm_device_env(sm=90, sail=False):
            self.assertFalse(supported(_glm_moe()))

    def test_v41_admission_unchanged(self):
        supported = mega_gate_runtime.mega_gate_supported
        with _glm_device_env(sm=100, sail=False):
            moe = _glm_moe("deepseek_v41")
            moe.topk.topk_config.scoring_func = "sqrtsoftplus"
            moe.topk.topk_config.sqrtsoftplus_log1p = True
            moe.topk.topk_config.use_grouped_topk = False
            self.assertTrue(supported(moe))
            moe.topk.topk_config.sqrtsoftplus_log1p = False
            self.assertFalse(supported(moe))
            # GLM sigmoid semantics must not leak into the V4.1 branch.
            moe = _glm_moe("deepseek_v41")
            self.assertFalse(supported(moe))

    def test_should_use_mega_gate_decode_and_verify(self):
        moe = _glm_moe()
        moe.mega_gate_supported = True
        hidden = torch.zeros((16, _HIDDEN), dtype=torch.bfloat16)
        use = mega_gate_runtime.should_use_mega_gate
        with (
            _glm_device_env(),
            envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.override(True),
        ):
            self.assertTrue(
                use(moe, hidden, SimpleNamespace(forward_mode=ForwardMode.DECODE))
            )
            self.assertTrue(
                use(
                    moe,
                    hidden,
                    SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY),
                )
            )
            self.assertFalse(
                use(moe, hidden, SimpleNamespace(forward_mode=ForwardMode.EXTEND))
            )
        with envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.override(False):
            self.assertFalse(
                use(moe, hidden, SimpleNamespace(forward_mode=ForwardMode.DECODE))
            )


class TestMegaGateGlmScoringPassthrough(CustomTestCase):
    def _capturing_deep_gemm(self):
        deep_gemm = ModuleType("deep_gemm")

        def _fake(x, weight, top_k, **kwargs):
            ids = torch.arange(top_k, dtype=torch.int64).expand(x.shape[0], top_k)
            weights = torch.full((x.shape[0], top_k), _SCALING / top_k)
            if kwargs.get("out") is not None:
                kwargs["out"][0].copy_(ids)
                kwargs["out"][1].copy_(weights)
            return ids.clone(), weights.clone()

        deep_gemm.bf16_mega_gate = MagicMock(side_effect=_fake)
        return deep_gemm

    def test_wrapper_passes_scoring_func(self):
        deep_gemm = self._capturing_deep_gemm()
        x = torch.zeros((4, _HIDDEN), dtype=torch.bfloat16)
        w = torch.zeros((_NUM_EXPERTS, _HIDDEN), dtype=torch.bfloat16)
        with patch.dict(sys.modules, {"deep_gemm": deep_gemm}):
            bf16_mega_gate(
                x,
                w,
                _TOP_K,
                routed_scaling_factor=_SCALING,
                ep_rank=0,
                scoring_func="sigmoid",
            )
            self.assertEqual(
                deep_gemm.bf16_mega_gate.call_args.kwargs["scoring_func"], "sigmoid"
            )
            bf16_mega_gate(x, w, _TOP_K, routed_scaling_factor=_SCALING, ep_rank=0)
            self.assertEqual(
                deep_gemm.bf16_mega_gate.call_args.kwargs["scoring_func"],
                "sqrtsoftplus",
            )

    def test_run_mega_gate_passes_model_scoring(self):
        deep_gemm = self._capturing_deep_gemm()
        moe = _glm_moe()
        hidden = torch.ones((4, _HIDDEN), dtype=torch.bfloat16)
        with ExitStack() as stack:
            stack.enter_context(
                get_context().override_server_args(
                    model_path="dummy", enable_deterministic_inference=False
                )
            )
            stack.enter_context(get_parallel().override(moe_ep_rank=0))
            stack.enter_context(patch.dict(sys.modules, {"deep_gemm": deep_gemm}))
            stack.enter_context(patch.object(topk_module, "_is_cuda", True))
            stack.enter_context(
                patch.object(topk_module, "_can_fuse_padded_region", return_value=False)
            )
            stack.enter_context(
                patch.object(
                    moe.topk,
                    "routing_inputs",
                    return_value=(torch.tensor([4]), None),
                    create=True,
                )
            )
            routing = mega_gate_runtime.run_mega_gate(moe, hidden, None)
        self.assertEqual(
            deep_gemm.bf16_mega_gate.call_args.kwargs["scoring_func"], "sigmoid"
        )
        self.assertIsNotNone(routing.topk_ids)


def _mega_gate_sigmoid_reference(logits, bias, topk, scaling):
    """Pure-torch model of the DeepGEMM sigmoid epilogue: rank by score+bias
    (ties keep the smaller expert id), weights are the unbiased scores
    normalized over the selected sum (0-sum guarded to 1) times the scaling."""
    scores = logits.sigmoid()
    choice = scores + bias
    order = torch.argsort(-choice, dim=-1, stable=True)
    ids = order[:, :topk]
    weights = scores.gather(1, ids)
    total = weights.sum(dim=-1, keepdim=True)
    total = torch.where(total > 0, total, torch.ones_like(total))
    return ids, weights / total * scaling


class TestGlmRoutingSemanticsParity(CustomTestCase):
    """Requirement: mismatch statistics (ratio + typical logits samples),
    not a bare pass/fail. Compares the framework noaux_tc reference
    (biased_grouped_topk_impl, n_group=1) with the fused-gate epilogue
    formula on random, saturated and near-tie logits. Random/near-tie cases
    assert strict set equality; the saturated case asserts tie-set membership
    and weight/id self-consistency because exact-tie topk returns are
    torch-version/platform dependent."""

    def _compare(self, logits, bias, label, tie_aware=False):
        topk = _TOP_K
        ref_weights, ref_ids = biased_grouped_topk_impl(
            torch.zeros_like(logits),
            logits,
            bias,
            topk,
            True,
            num_expert_group=1,
            topk_group=1,
            routed_scaling_factor=_SCALING,
            apply_routed_scaling_factor_on_output=True,
        )
        ref_ids = ref_ids.to(torch.int64)
        mega_ids, mega_weights = _mega_gate_sigmoid_reference(
            logits, bias, topk, _SCALING
        )
        n = logits.shape[0]
        ref_sorted = ref_ids.sort(dim=-1).values
        mega_sorted = mega_ids.sort(dim=-1).values
        set_mismatch = (ref_sorted != mega_sorted).any(dim=-1)
        ordered_mismatch = (ref_ids != mega_ids).any(dim=-1)
        # Align weights by expert id for the diff (order may differ on ties).
        ref_by_id = torch.zeros(logits.shape[0], _NUM_EXPERTS).scatter_(
            1, ref_ids, ref_weights
        )
        mega_by_id = torch.zeros(logits.shape[0], _NUM_EXPERTS).scatter_(
            1, mega_ids, mega_weights
        )
        weight_diff = (ref_by_id - mega_by_id).abs()
        stats = {
            "label": label,
            "tokens": n,
            "id_set_mismatch_ratio": set_mismatch.float().mean().item(),
            "ordered_mismatch_ratio": ordered_mismatch.float().mean().item(),
            "weight_max_abs_diff": weight_diff.max().item(),
            "weight_mean_abs_diff": weight_diff.mean().item(),
        }
        print(f"[mega-gate-glm parity] {stats}")
        if set_mismatch.any():
            idx = set_mismatch.nonzero()[0, 0].item()
            print(
                "[mega-gate-glm parity] typical mismatch token",
                idx,
                "logits[:16]=",
                logits[idx, :16].tolist(),
                "ref_ids=",
                ref_ids[idx].tolist(),
                "mega_ids=",
                mega_ids[idx].tolist(),
            )
        if tie_aware:
            # Exact ties (e.g. saturated sigmoid scores) admit multiple valid
            # top-k sets; torch.topk tie returns are platform/version dependent.
            # Assert both selections are valid top-k members and each side's
            # weights are self-consistent with its own ids, and disclose the
            # tie-set/order statistics instead of failing on them.
            scores = logits.sigmoid()
            choice = scores + bias
            kth = choice.topk(topk, dim=-1).values[:, -1:]
            for ids in (ref_ids, mega_ids):
                self.assertTrue((choice.gather(1, ids) >= kth - 1e-6).all())
            for ids, weights in ((ref_ids, ref_weights), (mega_ids, mega_weights)):
                sel = scores.gather(1, ids)
                expected = sel / (sel.sum(dim=-1, keepdim=True) + 1e-20) * _SCALING
                torch.testing.assert_close(weights, expected, rtol=1e-5, atol=1e-6)
        return stats

    def test_random_logits_parity(self):
        torch.manual_seed(20261130)
        bias = torch.randn(_NUM_EXPERTS) * 0.1
        stats = self._compare(torch.randn(2048, _NUM_EXPERTS) * 3.0, bias, "random")
        self.assertEqual(stats["id_set_mismatch_ratio"], 0.0)
        self.assertLess(stats["weight_max_abs_diff"], 1e-5)

    def test_saturated_logits_tie_statistics(self):
        torch.manual_seed(20261130)
        bias = torch.zeros(_NUM_EXPERTS)
        logits = torch.randn(512, _NUM_EXPERTS) * 3.0
        logits[:, :64] += 30.0  # sigmoid saturates to 1.0 -> ties
        # On exact ties both selections are valid top-k sets; torch.topk tie
        # returns differ across torch versions/platforms (known semantics,
        # see commit Test notes). Assert tie-set membership + weight/id
        # self-consistency; disclose set/order statistics without failing.
        stats = self._compare(logits, bias, "saturated", tie_aware=True)
        # Guard against the tie path becoming vacuous: the synthetic case
        # must actually contain saturated scores.
        self.assertTrue((logits.sigmoid()[:, :64] == 1.0).all())

    def test_near_tie_logits_statistics(self):
        torch.manual_seed(20261130)
        bias = torch.randn(_NUM_EXPERTS) * 0.1
        base = torch.randn(256, 1) * 3.0
        logits = base + torch.randn(256, _NUM_EXPERTS) * 1e-6
        stats = self._compare(logits, bias, "near-tie")
        self.assertEqual(stats["id_set_mismatch_ratio"], 0.0)
        self.assertLess(stats["weight_max_abs_diff"], 1e-5)


if __name__ == "__main__":
    unittest.main()
