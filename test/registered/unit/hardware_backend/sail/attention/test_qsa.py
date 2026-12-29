"""Dispatch and fallback contracts for the optional SAIL FA3 QSA interface."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail.attention import qsa
from sglang.srt.hardware_backend.sail.attention.qwen_sparse_attn_backend import (
    SailQwenSparseAttnBackend,
)
from sglang.srt.layers.attention import attention_registry
from sglang.srt.layers.attention.qsa.config import QSAProfile
from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
    QwenSparseAttnBackend,
)
from sglang.srt.speculative.draft_utils import DraftBackendFactory
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=5, suite="extra-test-1-gpu-ppu")


class TestSailFA3QSA(CustomTestCase):
    def test_resolver_checks_both_interfaces(self):
        def native(qsa_allow_aiu=False):
            pass

        wrapper = SimpleNamespace(flash_attn_with_kvcache=native)
        fwd = SimpleNamespace(_schemas={"": "fwd(bool qsa_allow_aiu)"})
        resolve = qsa._resolve_fa3_qsa.__wrapped__
        with (
            patch.object(qsa.importlib, "import_module", side_effect=[wrapper]) as load,
            patch.object(torch.ops, "flash_attn_3", SimpleNamespace(fwd=fwd)),
        ):
            self.assertIs(resolve(), native)
            load.side_effect = [ImportError(), wrapper]
            self.assertIs(resolve(), native)

            # The alternate wrapper would register the same operators again.
            # Supplying a single result makes an extra import fail the test.
            load.side_effect = [SimpleNamespace(flash_attn_with_kvcache=lambda: None)]
            self.assertIsNone(resolve())
            load.side_effect = [wrapper]
            fwd._schemas = {"": "fwd()"}
            self.assertIsNone(resolve())

    def test_opt_in_is_sail_only(self):
        for sail, enabled in ((False, True), (True, False), (True, True)):
            with (
                self.subTest(enabled=enabled, sail=sail),
                envs.SGLANG_SAIL_QSA_FA3_SPARSE_ATTN.override(enabled),
                patch.object(attention_registry, "_is_sail", sail),
                patch.object(qsa, "_resolve_fa3_qsa") as resolve,
            ):
                backend = attention_registry.create_qsa_backend(None)
                if not sail:
                    self.assertIs(type(backend), QwenSparseAttnBackend)
                else:
                    self.assertIsInstance(backend, SailQwenSparseAttnBackend)
                    self.assertEqual(backend._sail_qsa is not None, enabled)
                if not (sail and enabled):
                    resolve.assert_not_called()

    def test_draft_extend_and_decode_use_sail_backend(self):
        factory = DraftBackendFactory(
            SimpleNamespace(draft_attention_backend=None),
            topk=1,
            speculative_num_steps=3,
            qsa_profile=QSAProfile(
                n_heads=4, kv_heads=1, head_dim=128, budget=2048, compress_ratio=4
            ),
        )
        with (
            patch.object(attention_registry, "_is_sail", True),
            envs.SGLANG_SAIL_QSA_FA3_SPARSE_ATTN.override(True),
            patch.object(qsa, "_resolve_fa3_qsa"),
        ):
            extend = factory.create_draft_extend_backend()
            decode = factory.create_decode_backend()
        self.assertEqual(len(decode.attn_backends), 2)
        for backend in [extend, *decode.attn_backends]:
            self.assertIsInstance(backend, SailQwenSparseAttnBackend)
            self.assertIsInstance(backend._sail_qsa, qsa.SailFA3QSA)

    def test_sparse_slots_and_fallback(self):
        native = Mock(side_effect=lambda **kw: kw["q"])
        with patch.object(qsa, "_resolve_fa3_qsa", return_value=native):
            op = qsa.SailFA3QSA()
        metadata = SimpleNamespace(
            sequence_lengths=torch.tensor([3, 2], dtype=torch.int32),
            token_to_batch_idx=torch.tensor([0, 0, 1]),
            token_slot_table=torch.tensor([[8, 5, 2], [3, 9, 7]]),
            is_cuda_graph=False,
        )
        indices = torch.tensor([[1, -1], [2, 0], [1, 2]])
        q = torch.ones(3, 6, 256, dtype=torch.bfloat16)
        kv = torch.zeros(10, 1, 256, dtype=q.dtype)

        def compact(
            req_to_token, req_indices, indices, seq_lens, page_table, cache_seqlens
        ):
            page_table.zero_()
            for row, req in enumerate(req_indices):
                idx = indices[row]
                valid = idx[(idx >= 0) & (idx < seq_lens[row])]
                page_table[row, : len(valid)] = req_to_token[req, valid]
                cache_seqlens[row] = len(valid)

        def run(query, cache):
            with patch.object(qsa, "qwen_sparse_fa3_page_table_triton", compact):
                return op(query, cache, cache, 0.0625, metadata, indices, prefill=True)

        for invariant in (True, False):
            with (
                self.subTest(invariant=invariant),
                patch.object(
                    qsa, "is_batch_invariant_mode_enabled", return_value=invariant
                ),
            ):
                torch.testing.assert_close(run(q, kv), q.flatten(1))
                self.assertEqual(native.call_args.kwargs["num_splits"], int(invariant))
        args = native.call_args.kwargs
        self.assertEqual(args["page_table"].tolist(), [[[5, 0]], [[2, 8]], [[9, 0]]])
        self.assertEqual(args["k_cache"].shape, (10, 1, 1, 256))
        self.assertEqual(args["cu_seqlens_q"].dtype, torch.int32)
        self.assertEqual(args["cu_seqlens_q"].tolist(), [0, 1, 2, 3])
        self.assertEqual(args["cache_seqlens"].tolist(), [1, 2, 1])
        self.assertFalse(args["qsa_allow_aiu"])
        self.assertTrue(args["causal"])
        native.reset_mock()
        self.assertIsNone(run(q, kv.to(torch.float8_e4m3fn)))
        self.assertIsNone(run(q[..., :128], kv[..., :128]))
        self.assertIsNone(run(q[:, :1].expand(-1, 33, -1), kv))
        self.assertIsNone(run(q[:, :5], kv.expand(-1, 2, -1)))
        native.assert_not_called()
        native.side_effect = RuntimeError("kernel failure")
        with self.assertRaisesRegex(RuntimeError, "kernel failure"):
            run(q, kv)
        native.side_effect = RuntimeError("QSA is not compiled in")
        self.assertIsNone(run(q, kv))
        self.assertIsNone(run(q, kv))
        self.assertEqual(native.call_count, 2)


if __name__ == "__main__":
    unittest.main()
