import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.utils.device import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=5, suite="extra-test-1-gpu-ppu")


@unittest.skipUnless(is_sail(), "PPU MegaAttention dispatch")
class TestDSV4MegaCPDispatch(CustomTestCase):
    def setUp(self):
        from sglang.srt.layers.attention import deepseek_v4_backend as mod
        from sglang.srt.layers.attention.deepseek_v4_mega_backend import (
            DeepseekV4MegaAttnBackend,
        )

        class MegaBackend(DeepseekV4MegaAttnBackend):
            def __init__(self):
                self.mtp_enabled = False
                self.trtllm_attn = False
                self.is_dsv41 = True
                self.is_dspark_draft = False
                self._init_native_fp8()
                self.dsv4_prefill_backend = "auto"
                self.token_to_kv_pool = pool

        pool = mock.Mock(spec=mod.DeepSeekV4TokenToKVPool, request_window=None)
        pool.uniform_fp8 = False
        pool.get_swa_key_buffer_radix.return_value = torch.zeros((1, 528))
        pool.get_swa_key_page_size.return_value = 1
        pool.get_swa_key_bytes_per_token.return_value = 528
        pool.get_extra_key_buffer.return_value = torch.zeros((1, 288))
        pool.get_extra_key_page_size.return_value = 1
        pool.get_extra_key_bytes_per_token.return_value = 288
        self.attn = MegaBackend()
        core = mock.Mock(spec=mod.DSV4AttnMetadata)
        core.swa_page_indices = torch.zeros((1, 128), dtype=torch.int32)
        core.swa_topk_lengths = torch.ones(1, dtype=torch.int32)
        core.sparse_page_indices.return_value = torch.zeros((1, 512), dtype=torch.int32)
        core.sparse_topk_lengths.return_value = torch.ones(1, dtype=torch.int32)
        core.positions = torch.tensor([17], dtype=torch.int32)
        self.attn.forward_metadata = SimpleNamespace(
            core_attn_metadata=core, late_layer_tail=None
        )
        self.batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            seq_lens_cpu=torch.tensor([8192]),
            attn_cp_metadata=mod.InterleaveContextParallelMetadata(),
        )
        self.platform = SimpleNamespace(is_sm90=False, is_sm120=False)
        self.sail = True
        self.cp_active = True
        self.interleave = True
        self.enterContext(
            mock.patch.multiple(
                mod,
                get_platform=mock.Mock(return_value=self.platform),
                get_parallel=mock.Mock(return_value=SimpleNamespace(attn_tp_size=1)),
                is_sail=lambda: self.sail,
                is_cp_active=lambda _: self.cp_active,
                can_dsa_prefill_cp_interleave=lambda _: self.interleave,
            )
        )
        self.enterContext(envs.SGLANG_OPT_FLASHMLA_SPARSE_PREFILL.override(True))
        self.enterContext(envs.SGLANG_DSV4_Q8KV8_PREFILL.override(False))
        self.attn._forward_prefill_sparse = mock.Mock(return_value=("sparse", "scale"))
        self.attn._forward_mega_decode = mock.Mock(return_value=("paged", "scale"))

    def _forward(self, rows, ratio=1):
        return self.attn.forward(
            q=torch.zeros((1, 64, 512), dtype=torch.bfloat16).expand(rows, -1, -1),
            k=None,
            v=None,
            layer=SimpleNamespace(layer_id=0),
            forward_batch=self.batch,
            compress_ratio=ratio,
            save_kv_cache=False,
            attn_sink=torch.zeros(64),
            cos_sin_cache=torch.zeros((1, 64)),
        )

    def test_ppu_interleave_cp_uses_sparse_mega_prefill(self):
        """MegaAttention used to disable sparse prefill for PPU interleave CP."""
        self.assertEqual(self._forward(8192 // 8), ("sparse", "scale"))
        self.assertEqual(self._forward(128), ("sparse", "scale"))
        # The same short append reaches the paged threshold with 32K context.
        self.batch.seq_lens_cpu = torch.tensor([32768])
        self.assertEqual(self._forward(128), ("paged", "scale"))
        self.assertEqual(self._forward(128, ratio=0), ("sparse", "scale"))

    def test_unsupported_cp_routes_remain_paged(self):
        self.assertEqual(self._forward(1), ("sparse", "scale"))
        for target, field, value in (
            (self.attn.token_to_kv_pool, "request_window", mock.Mock()),
            (self.batch.attn_cp_metadata, "local_index", torch.tensor([0])),
            (self.attn.forward_metadata, "late_layer_tail", object()),
            (self, "interleave", False),
            (self.batch, "forward_mode", ForwardMode.DECODE),
            (self.batch, "forward_mode", ForwardMode.TARGET_VERIFY),
        ):
            with (
                self.subTest(field=field, value=value),
                mock.patch.object(target, field, value),
            ):
                self.assertEqual(self._forward(1), ("paged", "scale"))

        self.assertEqual(self._forward(1), ("sparse", "scale"))
        with envs.SGLANG_DSV4_Q8KV8_PREFILL.override(True):
            self.assertEqual(self._forward(1), ("paged", "scale"))
        with envs.SGLANG_OPT_FLASHMLA_SPARSE_PREFILL.override(False):
            self.assertEqual(self._forward(1), ("paged", "scale"))
        with mock.patch.object(self, "sail", False):
            self.platform.is_sm90 = True
            self.assertEqual(self._forward(1), ("paged", "scale"))
            self.cp_active = False
            self.assertEqual(self._forward(1), ("sparse", "scale"))


if __name__ == "__main__":
    unittest.main()
