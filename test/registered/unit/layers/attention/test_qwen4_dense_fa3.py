"""Explicit Qwen4 dense-FA3 routing without changing QSA defaults."""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.qsa.config import use_dense_fa3
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, stage="base-a", runner_config="cpu")


class TestQwen4DenseFa3(CustomTestCase):
    def test_opt_in_requires_sail_and_both_fa3_backends(self):
        for enabled in (False, True):
            for sail in (False, True):
                for prefill, decode in (
                    ("fa3", "fa3"),
                    ("qsa", "qsa"),
                    ("fa3", "qsa"),
                    ("qsa", "fa3"),
                    ("triton", "triton"),
                ):
                    with (
                        self.subTest(
                            enabled=enabled, sail=sail, pair=(prefill, decode)
                        ),
                        envs.SGLANG_SAIL_QSA_FA3_DENSE_ATTN.override(enabled),
                        patch("sglang.srt.utils.device.is_sail", return_value=sail),
                    ):
                        self.assertEqual(
                            use_dense_fa3(prefill, decode),
                            enabled and sail and prefill == decode == "fa3",
                        )

    def test_hybrid_wrapper_preserves_dense_backend_only_when_enabled(self):
        from sglang.srt.layers.attention import attention_registry

        config = SimpleNamespace(
            indexer_n_heads=4,
            indexer_kv_heads=1,
            indexer_head_dim=128,
            indexer_budget=2048,
            indexer_compress_ratio=4,
        )
        runner = SimpleNamespace(
            model_config=SimpleNamespace(hf_config=config, hf_text_config=config),
            use_mla_backend=False,
            is_draft_worker=False,
            prefill_attention_backend_str="fa3",
            decode_attention_backend_str="fa3",
        )
        cfg = SimpleNamespace(full_attention_layer_ids=[3])
        for enabled in (False, True):
            dense, sparse, linear = object(), object(), object()
            with ExitStack() as stack:
                stack.enter_context(
                    envs.SGLANG_SAIL_QSA_FA3_DENSE_ATTN.override(enabled)
                )
                for name, value in {
                    "sglang.srt.utils.device.is_sail": True,
                    "sglang.srt.utils.is_blackwell": False,
                    "sglang.srt.utils.is_npu": False,
                    "sglang.srt.configs.model_config.is_minimax_sparse": False,
                    "sglang.srt.layers.attention.attention_registry.hybrid_gdn_config": cfg,
                    "sglang.srt.layers.attention.attention_registry.mambaish_config": cfg,
                    "sglang.kernels.ops.attention.fla.utils.check_environments": None,
                    "sglang.srt.layers.attention.linear.gdn_backend.flashinfer_gdn_prefill_default": None,
                    "sglang.srt.layers.attention.linear.utils.resolve_linear_attn_backends": None,
                    "sglang.srt.layers.attention.attention_registry._create_linear_attention_backend": linear,
                    "sglang.srt.layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend": sparse,
                }.items():
                    stack.enter_context(patch(name, return_value=value))
                wrapper = stack.enter_context(
                    patch(
                        "sglang.srt.layers.attention.hybrid_linear_attn_backend.HybridLinearAttnBackend"
                    )
                )
                attention_registry.attn_backend_wrapper(runner, dense)
                wrapper.assert_called_once_with(
                    dense if enabled else sparse, linear, [3]
                )

    def test_dense_skips_selection_but_sparse_still_selects(self):
        from sglang.srt.models.qwen4_exp import Qwen4ExpAttentionDecoderLayer

        for dense in (False, True):
            layer = Mock()
            layer.is_qsa = True
            layer.use_dense_fa3 = dense
            layer.alt_stream = None
            layer._prepare_qkv_gate.return_value = ("q", "k", "v", None)
            layer._compute_qsa_topk_indices.return_value = "selected"
            layer.attn.return_value = "attention"
            layer.o_proj.return_value = ("output", None)
            with patch(
                "sglang.srt.models.qwen4_exp._shards_rows_over_cp", return_value=False
            ):
                result = Qwen4ExpAttentionDecoderLayer.self_attention(
                    layer, "positions", "hidden", SimpleNamespace()
                )
            self.assertEqual(result, "output")
            if dense:
                layer._compute_qsa_topk_indices.assert_not_called()
                layer.attn.assert_called_once_with("q", "k", "v", unittest.mock.ANY)
            else:
                layer._compute_qsa_topk_indices.assert_called_once()
                self.assertEqual(
                    layer.attn.call_args.kwargs, {"topk_indices": "selected"}
                )

    def test_dense_draft_uses_normal_fa3_factory(self):
        from sglang.srt.hardware_backend.sail.attention.flashattention_backend import (
            SailFlashAttentionBackend,
            SailFlashAttentionMultiStepBackend,
        )
        from sglang.srt.runtime_context import get_context
        from sglang.srt.speculative.draft_utils import DraftBackendFactory

        config = SimpleNamespace()
        runner = SimpleNamespace(
            draft_attention_backend=None,
            model_config=SimpleNamespace(hf_config=config, hf_text_config=config),
            runner_ids=object(),
        )
        for draft_backend in (None, "fa3"):
            runner.draft_attention_backend = draft_backend
            with (
                self.subTest(draft_backend=draft_backend),
                envs.SGLANG_SAIL_QSA_FA3_DENSE_ATTN.override(True),
                patch("sglang.srt.utils.device.is_sail", return_value=True),
                patch("sglang.srt.speculative.draft_utils.is_sail", return_value=True),
                patch.object(SailFlashAttentionBackend, "__init__", return_value=None),
                get_context().override_server_args(
                    attention_backend="fa3",
                    speculative_attention_mode="prefill",
                ),
            ):
                factory = DraftBackendFactory(
                    runner, 1, 3, qsa_profile=SimpleNamespace()
                )
                self.assertIsNone(factory.qsa_profile)
                extend = factory.create_draft_extend_backend()
                decode = factory.create_decode_backend()
                self.assertIsInstance(extend, SailFlashAttentionBackend)
                self.assertIsInstance(decode, SailFlashAttentionMultiStepBackend)
                self.assertEqual(len(decode.attn_backends), 2)
                for backend in [extend, decode, *decode.attn_backends]:
                    self.assertEqual(backend.prefill_attention_backend_str, "fa3")
                    self.assertEqual(backend.decode_attention_backend_str, "fa3")

    def test_sparse_factory_does_not_read_runtime_config(self):
        from sglang.srt.speculative.draft_utils import DraftBackendFactory

        with (
            envs.SGLANG_SAIL_QSA_FA3_DENSE_ATTN.override(False),
            patch(
                "sglang.srt.speculative.draft_utils.attention_backends",
                side_effect=AssertionError("runtime config must not be read"),
            ) as backends,
        ):
            profile = SimpleNamespace()
            factory = DraftBackendFactory(
                SimpleNamespace(draft_attention_backend=None), 1, 3, qsa_profile=profile
            )
            self.assertIs(factory.qsa_profile, profile)
            backends.assert_not_called()

    def test_dense_rejects_conflicting_draft_backend(self):
        from sglang.srt.speculative.draft_utils import DraftBackendFactory

        with (
            envs.SGLANG_SAIL_QSA_FA3_DENSE_ATTN.override(True),
            patch("sglang.srt.utils.device.is_sail", return_value=True),
            patch(
                "sglang.srt.speculative.draft_utils.attention_backends",
                return_value=("fa3", "fa3"),
            ),
            self.assertRaisesRegex(ValueError, "FA3 draft backend") as error,
        ):
            DraftBackendFactory(
                SimpleNamespace(draft_attention_backend="qsa"),
                1,
                2,
                qsa_profile=SimpleNamespace(),
            )
        for text in (
            "SGLANG_SAIL_QSA_FA3_DENSE_ATTN=1",
            "--speculative-draft-attention-backend",
            "'qsa'",
            "Leave the flag unset or use fa3",
        ):
            self.assertIn(text, str(error.exception))


if __name__ == "__main__":
    unittest.main()
