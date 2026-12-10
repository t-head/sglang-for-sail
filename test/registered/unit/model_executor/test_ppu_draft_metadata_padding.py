import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.attention.dsa import utils as dsa_utils
from sglang.srt.layers.cp import base as cp_base
from sglang.srt.layers.cp.utils import is_cp_active
from sglang.srt.layers.dp_attention import DpPaddingMode
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner import eager_runner as er
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestPPUDraftMetadataPadding(CustomTestCase):
    def run_decode(self, *, sail=True, draft=True, replan=True):
        fb = ForwardBatch(
            forward_mode=ForwardMode.DECODE,
            batch_size=1,
            input_ids=torch.zeros(1, dtype=torch.long),
            req_pool_indices=torch.zeros(1, dtype=torch.long),
            seq_lens=torch.ones(1, dtype=torch.long),
            out_cache_loc=torch.zeros(1, dtype=torch.long),
            seq_lens_sum=1,
        )
        fb.mark_forward_metadata_ready(replan_equivalent=replan)
        fb.batch_size = 8
        fb.input_ids = torch.zeros(8, dtype=torch.long)
        fb.positions = torch.zeros(8, dtype=torch.long)
        fb.req_pool_indices = torch.zeros(8, dtype=torch.long)
        fb.seq_lens = torch.ones(8, dtype=torch.long)
        active = SimpleNamespace(init_forward_metadata=Mock())
        default = SimpleNamespace(init_forward_metadata=Mock())
        output = object()
        model = SimpleNamespace(forward=Mock(return_value=output))
        mr = SimpleNamespace(
            is_draft_worker=draft,
            attn_backend=default,
            model=model,
            _pp_kwargs=lambda _: {},
            device_timer=None,
        )
        runner = SimpleNamespace(
            model_runner=mr,
            enable_pdmux=False,
            load_batch=lambda batch, _: batch,
            _resolve_decode_pdmux=lambda: (default, contextlib.nullcontext()),
        )
        with (
            patch.object(er, "_is_sail", sail),
            patch.object(er, "device_timer_ctx", lambda *_: contextlib.nullcontext()),
            forward_context(ForwardContext(attn_backend=active)),
        ):
            result = er.EagerRunner._execute_decode(runner, fb)
        self.assertIs(result, output)
        return fb, active.init_forward_metadata, default.init_forward_metadata

    def test_ppu_draft_replans_active_step_after_padding(self):
        fb, active, default = self.run_decode()
        active.assert_called_once_with(fb)
        self.assertEqual(active.call_args.args[0].seq_lens.shape[0], 8)
        default.assert_not_called()

    def test_non_ppu_keeps_default_backend(self):
        fb, active, default = self.run_decode(sail=False)
        default.assert_called_once_with(fb)
        active.assert_not_called()

    def test_target_keeps_default_backend(self):
        fb, active, default = self.run_decode(draft=False)
        default.assert_called_once_with(fb)
        active.assert_not_called()

    def test_non_equivalent_wrapper_plan_is_preserved(self):
        _, active, default = self.run_decode(replan=False)
        active.assert_not_called()
        default.assert_not_called()

    def _run_dsa_extend(self, *, draft=True, boundary=False, sharing=False):
        tokens, padded_tokens = 4001, 4032
        fb = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=1,
            input_ids=torch.arange(tokens),
            positions=torch.arange(tokens),
            req_pool_indices=torch.tensor([0]),
            seq_lens=torch.tensor([tokens]),
            seq_lens_sum=tokens,
            out_cache_loc=torch.arange(tokens),
            extend_seq_lens=torch.tensor([tokens]),
            extend_seq_lens_cpu=[tokens],
            extend_prefix_lens_cpu=[0],
            global_num_tokens_cpu=[padded_tokens],
            dp_padding_mode=DpPaddingMode.MAX_LEN,
        )
        backend = SimpleNamespace()

        def plan(batch):
            # Exercise the real DSA row-selection and padding decisions at the
            # backend boundary without launching attention kernels.
            backend.cp_active = is_cp_active(batch)
            backend.interleave = dsa_utils.can_dsa_prefill_cp_interleave(batch)
            rows = torch.arange(1, tokens + 1, dtype=torch.int32)
            if backend.interleave:
                rows = cp_base.get_cp_strategy().shard_local_tokens(rows)
            backend.rows = dsa_utils.pad_dsa_cache_seqlens(batch, rows)

        backend.init_forward_metadata = plan
        backend.resolve_prefill_shared_read_ends = lambda _: None
        model = SimpleNamespace(forward=lambda *a, **kw: backend.rows)
        if boundary:
            model.prepare_cp_inputs = lambda *a, **kw: None
        mr = SimpleNamespace(
            is_draft_worker=draft,
            attn_backend=backend,
            model=model,
            _extend_forward_kwargs=lambda *a: {},
            device_timer=None,
            device="cpu",
        )
        runner = SimpleNamespace(
            model_runner=mr,
            load_batch=lambda batch, _: batch,
            # The CP model boundary needs device collectives; metadata planning
            # above is real, while the model body is replaced with its result.
            _execute_extend_cp=lambda batch, kwargs: backend.rows,
        )
        with (
            get_context().override_server_args(
                tp_size=16,
                attn_cp_size=16,
                enable_prefill_cp=True,
                cp_strategy="interleave",
                device="cpu",
            ),
            get_parallel().override(
                attn_cp_rank=0,
                attn_dcp_size=1,
                enable_cp_tp_group_sharing=sharing,
            ),
            patch.object(cp_base, "_STRATEGY", None),
            # Only checkpoint architecture discovery is stubbed. CP topology,
            # strategy eligibility, runner fallback and DSA padding run normally.
            patch.object(
                dsa_utils,
                "process_model_config",
                return_value=SimpleNamespace(
                    # Real DSA configs carry index_topk; is_deepseek_dsa() requires it.
                    hf_config=SimpleNamespace(
                        architectures=["GlmMoeDsaForCausalLM"], index_topk=2048
                    )
                ),
            ),
            patch.object(er, "device_timer_ctx", lambda *_: contextlib.nullcontext()),
            forward_context(ForwardContext(attn_backend=backend)),
        ):
            self.assertTrue(is_cp_active(fb))
            result = er.EagerRunner._execute_extend(runner, fb)
            self.assertEqual(get_parallel().attn_cp_size, 16)
            self.assertIsNotNone(cp_base.get_cp_strategy())
        return fb, backend, result

    def test_long_draft_prefill_keeps_full_dsa_rows(self):
        """CP16 target topology must not shard an unsharded EAGLE prefill draft.

        Aone89970182 crashed on missing CP metadata; a null guard alone also
        leaves incorrect CP row selection and padding on this same path.
        """
        fb, backend, rows = self._run_dsa_extend()
        self.assertIsNone(fb.attn_cp_metadata)
        self.assertFalse(backend.cp_active)
        self.assertFalse(backend.interleave)
        self.assertEqual(rows.shape[0], 4032)
        torch.testing.assert_close(rows[:4001], torch.arange(1, 4002, dtype=rows.dtype))
        self.assertEqual(rows[4001:].count_nonzero().item(), 0)

    def test_target_and_cp_capable_drafts_keep_local_dsa_rows(self):
        for options in ({"draft": False}, {"boundary": True}, {"sharing": True}):
            with self.subTest(**options):
                fb, backend, rows = self._run_dsa_extend(**options)
                self.assertIsNotNone(fb.attn_cp_metadata)
                self.assertTrue(backend.cp_active)
                self.assertTrue(backend.interleave)
                self.assertEqual(rows.shape[0], 256)
                expected = torch.arange(1, 4002, 16, dtype=rows.dtype)
                torch.testing.assert_close(rows[: expected.numel()], expected)
                self.assertEqual(rows[expected.numel() :].count_nonzero().item(), 0)


if __name__ == "__main__":
    unittest.main()
