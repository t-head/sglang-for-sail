"""Unit tests for the DSA dual-graph capture gate and host-only selector on PPU/Sail.

Verifies two invariants that prevent per-step device readback sync under
overlap + EAGLE speculative decode while preserving K-only decode graphs for
plain short-context DSA decode on PPU/Sail and ROCm:
1. ``create_attention_graph_variants`` only enables dense/sparse dual graphs
   for decode/idle capture modes (not ``TARGET_VERIFY`` or ``DLLM_EXTEND``).
2. ``DsaGraphVariants.select`` reads only the CPU ``seq_lens_cpu`` mirror and
   falls back to ``DSA_SPARSE`` without ever calling ``seq_lens.max().item()``.

This is a CPU-only logic regression: no device, model weights, or server.
Run directly:
    python3 test/ppu/unit/layers/attention/test_dsa_graph_variants_gate.py -v
Or with pytest (no special env vars):
    python3 -m pytest test/ppu/unit/layers/attention/ -q
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

# Import the patched modules before any patch is active: model_config binds
# sglang.srt.utils helpers at import time, and importing it inside a patch
# window would permanently capture the mocks for the whole pytest process.
import sglang.srt.configs.model_config  # noqa: F401
import sglang.srt.utils  # noqa: F401
from sglang.srt.layers.attention.graph_variants import (
    DSA_DENSE,
    DSA_SPARSE,
    DsaGraphVariants,
    create_attention_graph_variants,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.test_utils import CustomTestCase

_HF_CONFIG = SimpleNamespace()


class _ForbidMaxTensor:
    def __init__(self, device_type="cuda"):
        self.device = SimpleNamespace(type=device_type)

    def numel(self):
        return 1

    def max(self):
        raise AssertionError("device tensor max() must not be called in select()")


class TestDsaGraphVariantsGate(CustomTestCase):
    def _create(
        self,
        *,
        is_hip,
        is_sail,
        is_dsa=True,
        kpool=1,
        topk=64,
        capture_forward_mode=ForwardMode.DECODE,
    ):
        # create_attention_graph_variants imports these helpers at call time,
        # so patching the source modules controls every branch of the gate.
        with (
            patch("sglang.srt.utils.is_hip", return_value=is_hip),
            patch("sglang.srt.utils.is_sail", return_value=is_sail),
            patch(
                "sglang.srt.configs.model_config.is_deepseek_dsa",
                return_value=is_dsa,
            ),
            patch(
                "sglang.srt.configs.model_config.get_dsa_index_kpool",
                return_value=kpool,
            ),
            patch(
                "sglang.srt.configs.model_config.get_dsa_index_topk",
                return_value=topk,
            ),
        ):
            return create_attention_graph_variants(
                _HF_CONFIG, capture_forward_mode=capture_forward_mode
            )

    def test_sail_and_hip_enable_dual_graph_for_decode(self):
        for is_hip, is_sail in ((False, True), (True, False)):
            with self.subTest(is_hip=is_hip, is_sail=is_sail):
                variants = self._create(
                    is_hip=is_hip,
                    is_sail=is_sail,
                    capture_forward_mode=ForwardMode.DECODE,
                )
                self.assertIsInstance(variants, DsaGraphVariants)
                self.assertEqual(variants.index_topk, 64)
                self.assertEqual(variants.capture_labels, (DSA_DENSE, DSA_SPARSE))

    def test_non_decode_capture_modes_disable_dual_graph(self):
        # EAGLE uses TARGET_VERIFY, where Indexer._should_skip_logits_computation
        # always returns False; dual graphs must not be created there.
        for is_hip, is_sail in ((False, True), (True, False)):
            for mode in (ForwardMode.TARGET_VERIFY, ForwardMode.DLLM_EXTEND):
                with self.subTest(is_hip=is_hip, is_sail=is_sail, mode=mode):
                    self.assertIsNone(
                        self._create(
                            is_hip=is_hip,
                            is_sail=is_sail,
                            capture_forward_mode=mode,
                        )
                    )

    def test_kpool_above_one_and_non_dsa_stay_disabled(self):
        for is_hip, is_sail in ((False, True), (True, False)):
            self.assertIsNone(self._create(is_hip=is_hip, is_sail=is_sail, kpool=2))
            self.assertIsNone(
                self._create(is_hip=is_hip, is_sail=is_sail, is_dsa=False)
            )
        self.assertIsNone(self._create(is_hip=False, is_sail=False))

    def test_select_reads_only_cpu_mirror_and_never_syncs_device(self):
        variants = DsaGraphVariants(index_topk=2048)

        self.assertEqual(
            variants.select(
                SimpleNamespace(
                    seq_lens_cpu=torch.tensor([16, 2048], dtype=torch.int64),
                    seq_lens=_ForbidMaxTensor(),
                )
            ),
            DSA_DENSE,
        )
        self.assertEqual(
            variants.select(
                SimpleNamespace(
                    seq_lens_cpu=torch.tensor([16, 2049], dtype=torch.int64),
                    seq_lens=_ForbidMaxTensor(),
                )
            ),
            DSA_SPARSE,
        )
        # Overlap + speculative decode sets seq_lens_cpu=None: must return sparse
        # directly without invoking seq_lens.max().item().
        self.assertEqual(
            variants.select(
                SimpleNamespace(seq_lens_cpu=None, seq_lens=_ForbidMaxTensor())
            ),
            DSA_SPARSE,
        )
        # Empty or non-CPU seq_lens_cpu also falls back safely without D2H sync.
        self.assertEqual(
            variants.select(
                SimpleNamespace(
                    seq_lens_cpu=torch.empty((0,), dtype=torch.int64),
                    seq_lens=_ForbidMaxTensor(),
                )
            ),
            DSA_SPARSE,
        )
        self.assertEqual(
            variants.select(
                SimpleNamespace(
                    seq_lens_cpu=_ForbidMaxTensor(device_type="cuda"),
                    seq_lens=_ForbidMaxTensor(),
                )
            ),
            DSA_SPARSE,
        )


if __name__ == "__main__":
    unittest.main()
