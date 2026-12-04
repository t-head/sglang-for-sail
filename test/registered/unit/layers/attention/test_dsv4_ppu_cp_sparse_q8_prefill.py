import os
import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestPPUInterleaveSparseQ8Prefill(CustomTestCase):
    def setUp(self):
        super().setUp()
        from sglang.srt.layers.attention import deepseek_v4_backend as mod

        self.mod = mod
        self.backend = object.__new__(mod.DeepseekV4AttnBackend)
        self.backend.dsv4_prefill_backend = "flashmla_sparse_q8"
        self.backend.is_dsv41 = True
        self.backend.mega_attn = self.backend.trtllm_attn = False
        self.pool = self.backend.token_to_kv_pool = SimpleNamespace(request_window=None)
        self.metadata = self.backend.forward_metadata = SimpleNamespace(
            late_layer_tail=None
        )
        self.batch = SimpleNamespace(
            attn_cp_metadata=mod.InterleaveContextParallelMetadata(),
            forward_mode=ForwardMode.EXTEND,
            _original_forward_mode=None,
            tbo_parent_token_range=None,
        )
        self.parallel = SimpleNamespace(attn_dp_size=1)
        self.spec = SimpleNamespace(speculative_algorithm=None)
        self.platform = SimpleNamespace(is_sail=True, is_sm90=False, is_sm120=False)
        self.enterContext(mock.patch.dict(os.environ))
        os.environ.pop("SGLANG_DSV4_Q8KV8_PREFILL", None)
        self.enterContext(mod.envs.SGLANG_OPT_FLASHMLA_SPARSE_PREFILL.override(False))
        self.enterContext(
            mock.patch.multiple(
                mod,
                is_cp_active=mock.Mock(return_value=True),
                can_dsa_prefill_cp_interleave=mock.Mock(return_value=True),
                is_sail=mock.Mock(return_value=True),
                get_platform=mock.Mock(return_value=self.platform),
                get_spec=mock.Mock(return_value=self.spec),
                get_parallel=mock.Mock(return_value=self.parallel),
                is_in_tc_piecewise_cuda_graph=mock.Mock(return_value=False),
                is_in_breakable_cuda_graph=mock.Mock(return_value=False),
                get_tc_piecewise_forward_context=mock.Mock(return_value=None),
            )
        )
        self.enterContext(
            mock.patch.object(
                mod, "_q8kv8_ppu_supported", mod._q8kv8_ppu_supported.__wrapped__
            )
        )
        self.enterContext(
            mock.patch.object(
                mod.torch.cuda, "get_device_capability", return_value=(8, 9)
            )
        )
        self.enterContext(
            mock.patch.object(
                mod.torch.cuda, "is_current_stream_capturing", return_value=False
            )
        )

    def selected(self, rows=None):
        if rows is None:
            rows = self.mod._LARGE_INDEXER_QUERY_THRESHOLD + 1
        return self.backend._use_sparse_prefill(self.batch, num_qo_tokens=rows)

    def test_eager_interleave_q8_and_threshold(self):
        threshold = self.mod._LARGE_INDEXER_QUERY_THRESHOLD
        self.assertTrue(self.selected(threshold + 1))
        self.assertFalse(self.selected(threshold))
        with self.mod.envs.SGLANG_OPT_FLASHMLA_SPARSE_PREFILL.override(True):
            self.assertTrue(self.selected(threshold))

    def test_ineligible_routes_stay_paged(self):
        mod = self.mod
        for obj, field, replacement in (
            (self.platform, "is_sail", False),
            (self.backend, "is_dsv41", False),
            (self.pool, "request_window", object()),
            (self.batch, "attn_cp_metadata", object()),
            (self.batch.attn_cp_metadata, "local_index", object()),
            (self.metadata, "late_layer_tail", object()),
            (self.parallel, "attn_dp_size", 2),
            (self.spec, "speculative_algorithm", "DSPARK"),
            (self.batch, "forward_mode", ForwardMode.MIXED),
            (self.batch, "forward_mode", ForwardMode.DECODE),
            (self.batch, "forward_mode", ForwardMode.TARGET_VERIFY),
            (self.batch, "_original_forward_mode", ForwardMode.DECODE),
            (self.batch, "tbo_parent_token_range", (0, 32)),
            (mod, "can_dsa_prefill_cp_interleave", mock.Mock(return_value=False)),
            (mod.torch.cuda, "get_device_capability", mock.Mock(return_value=(8, 0))),
            (mod, "is_in_breakable_cuda_graph", mock.Mock(return_value=True)),
            (mod, "is_in_tc_piecewise_cuda_graph", mock.Mock(return_value=True)),
            (
                mod,
                "get_tc_piecewise_forward_context",
                mock.Mock(return_value=SimpleNamespace(full_graph=True)),
            ),
            (
                mod.torch.cuda,
                "is_current_stream_capturing",
                mock.Mock(return_value=True),
            ),
        ):
            with (
                self.subTest(field=field, replacement=replacement),
                mock.patch.object(obj, field, replacement),
            ):
                self.assertFalse(self.selected())

    def test_mega_and_trtllm_keep_their_existing_routes(self):
        for backend in ("mega_attn", "trtllm_attn"):
            with (
                self.subTest(backend=backend),
                mock.patch.object(self.backend, backend, True),
            ):
                self.assertFalse(self.selected())

    def test_ordinary_non_cp_and_bf16_are_preserved(self):
        with (
            mock.patch.object(self.mod, "is_cp_active", return_value=False),
            mock.patch.object(self.parallel, "attn_dp_size", 4),
        ):
            self.assertTrue(self.selected())
        with mock.patch.object(self.backend, "dsv4_prefill_backend", "auto"):
            self.assertTrue(self.selected())
            with self.mod.envs.SGLANG_DSV4_Q8KV8_PREFILL.override(True):
                self.assertFalse(self.selected())


if __name__ == "__main__":
    unittest.main()
