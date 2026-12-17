import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.graph_variants import (
    DSA_DENSE,
    DSA_SPARSE,
    create_attention_graph_variants,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, stage="base-a", runner_config="cpu")


class TestSailDsaGraphVariants(CustomTestCase):
    def test_plain_decode_uses_host_lengths_and_verify_captures_once(self):
        hf_config = SimpleNamespace(
            architectures=["DeepseekV32ForCausalLM"], index_topk=2048
        )

        class Batch:
            seq_lens_cpu = None

            @property
            def seq_lens(self):
                raise AssertionError("SAIL graph selection read device lengths")

        for is_sail in (True, False):
            with (
                self.subTest(is_sail=is_sail),
                envs.SGLANG_SAIL_BF16_INDEXER.override(False),
                patch(
                    "sglang.srt.runtime_context.get_platform",
                    return_value=SimpleNamespace(is_sail=is_sail),
                ),
                patch("sglang.srt.utils.is_hip", return_value=not is_sail),
            ):
                legacy_graphs = create_attention_graph_variants(hf_config)
                self.assertEqual(legacy_graphs.capture_labels, (DSA_DENSE, DSA_SPARSE))
                if is_sail:
                    self.assertEqual(legacy_graphs.select(Batch()), DSA_SPARSE)
                verify_graphs = create_attention_graph_variants(
                    hf_config, ForwardMode.TARGET_VERIFY
                )
                if is_sail:
                    self.assertIsNone(verify_graphs)
                else:
                    self.assertEqual(
                        verify_graphs.capture_labels, (DSA_DENSE, DSA_SPARSE)
                    )
                    self.assertEqual(
                        verify_graphs.select(
                            SimpleNamespace(
                                seq_lens_cpu=None, seq_lens=torch.tensor([128])
                            )
                        ),
                        DSA_DENSE,
                    )
                for mode in (ForwardMode.DECODE, ForwardMode.IDLE):
                    graphs = create_attention_graph_variants(hf_config, mode)
                    self.assertEqual(graphs.capture_labels, (DSA_DENSE, DSA_SPARSE))
                    batch = Batch()
                    if is_sail:
                        self.assertEqual(graphs.select(batch), DSA_SPARSE)
                        batch.seq_lens_cpu = torch.empty(1, device="meta")
                        self.assertEqual(graphs.select(batch), DSA_SPARSE)
                    batch.seq_lens_cpu = torch.tensor([128, 2048])
                    self.assertEqual(graphs.select(batch), DSA_DENSE)
                    batch.seq_lens_cpu = torch.tensor([128, 2049])
                    self.assertEqual(graphs.select(batch), DSA_SPARSE)


if __name__ == "__main__":
    unittest.main()
