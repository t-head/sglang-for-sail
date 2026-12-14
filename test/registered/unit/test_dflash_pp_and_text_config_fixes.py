"""CPU unit tests for multimodal text_config qk_rope_head_dim and DFlashWorkerV2 PP0 guards."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.arg_groups import platform_hook
from sglang.srt.arg_groups.model_override_base import ResolvedView
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestPlatformHookTextConfigAndDFlashPP0(CustomTestCase):
    def _make_view(self, hf_config, **overrides):
        fields = dict(
            attention_backend="dsa",
            prefill_attention_backend=None,
            decode_attention_backend=None,
            dsa_prefill_backend="flashmla_sparse_q8",
            dsa_decode_backend="flashmla_kv",
            kv_cache_dtype="fp8_e4m3",
            enable_mixed_chunk=False,
            enable_hisparse=False,
            enable_pdmux=False,
            speculative_draft_attention_backend=None,
            speculative_algorithm=None,
        )
        fields.update(overrides)
        record = SimpleNamespace(**fields)
        record._model_config = SimpleNamespace(hf_config=hf_config)
        return ResolvedView(record)

    def test_multimodal_text_config_qk_rope_head_dim(self):
        mm_cfg = SimpleNamespace(text_config=SimpleNamespace(qk_rope_head_dim=64))
        flat_none_text_cfg = SimpleNamespace(text_config=None, qk_rope_head_dim=64)
        bad_rope_cfg = SimpleNamespace(
            text_config=SimpleNamespace(qk_rope_head_dim=128)
        )
        plat = SimpleNamespace(is_sail=True, device_sm=89)

        with patch.object(platform_hook, "get_platform", return_value=plat):
            # Multimodal nested text_config keeps fp8_e4m3
            self.assertEqual(
                platform_hook._sail_flashmla_fp8_kv_cache_fallback(
                    self._make_view(mm_cfg)
                ),
                {},
            )
            # text_config=None falls back to top-level hf_config
            self.assertEqual(
                platform_hook._sail_flashmla_fp8_kv_cache_fallback(
                    self._make_view(flat_none_text_cfg)
                ),
                {},
            )
            # Non-64 rope width still falls back to auto
            self.assertEqual(
                platform_hook._sail_flashmla_fp8_kv_cache_fallback(
                    self._make_view(bad_rope_cfg)
                ),
                {"kv_cache_dtype": "auto"},
            )

    def test_dflash_worker_pp0_missing_info_dumper_guard(self):
        # Explicit None (non-draft PP stage early-return state): direct access
        # to self._info_dumper must not delegate through __getattr__ to target_worker.
        worker = object.__new__(DFlashWorkerV2)
        worker._target_worker = Mock(spec=[])
        worker._info_dumper = None
        self.assertIsNone(worker.dump_info_records())
        worker.clear_info_records()

        # Present dumper delegates normally
        fake_dumper = Mock()
        fake_dumper.dump.return_value = {"steps": 3}
        worker._info_dumper = fake_dumper
        out = worker.dump_info_records()
        self.assertEqual(out["steps"], 3)
        self.assertIn("simulate_acc_len", out)
        worker.clear_info_records()
        fake_dumper.clear.assert_called_once()


if __name__ == "__main__":
    unittest.main()
