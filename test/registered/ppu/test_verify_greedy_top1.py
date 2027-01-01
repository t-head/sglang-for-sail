"""Verify the numerical contract of the optional greedy PPU head."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from sglang.kernels.ops.gemm.verify_greedy_top1_native import K, M, N
from sglang.kernels.ops.sampling import argmax as sampling_argmax
from sglang.srt.layers import verify_greedy_top1
from sglang.srt.utils import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=45, suite="extra-test-1-gpu-ppu")


@unittest.skipUnless(torch.cuda.is_available() and is_sail(), "requires a PPU device")
class TestVerifyGreedyTop1(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        if torch.cuda.get_device_properties(0).multi_processor_count not in (36, 39):
            raise unittest.SkipTest("requires a supported CU count")
        artifact = verify_greedy_top1.ARTIFACT
        if not artifact.is_file():
            sdk = Path(os.environ.get("PPU_SDK", "/usr/local/PPU_SDK"))
            if not (sdk / "bin/hgcc").is_file():
                raise unittest.SkipTest(
                    "requires the prebuilt Verify head or the PPU SDK"
                )
            temporary = tempfile.TemporaryDirectory()
            cls.addClassCleanup(temporary.cleanup)
            artifact = Path(temporary.name) / artifact.name
            root = Path(__file__).resolve().parents[3]
            subprocess.run(
                [
                    sys.executable,
                    str(root / "scripts/build_ppu_verify_head_top1.py"),
                    "--output",
                    str(artifact),
                ],
                check=True,
            )
        cls.artifact = artifact

    @torch.inference_mode()
    def test_alternating_dense_and_greedy_graph(self):
        device = torch.device("cuda", 0)
        torch.manual_seed(813)
        hidden = torch.randn((M, K), dtype=torch.bfloat16, device=device)
        weight = torch.randn((N, K), dtype=torch.bfloat16, device=device)
        with patch.object(verify_greedy_top1, "ARTIFACT", self.artifact):
            head = verify_greedy_top1.GreedyHead(device)

        head.execute(hidden, weight)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            logits, token_ids = head.execute(hidden, weight)

        for case in ("finite", "tie", "nan", "infinity"):
            with self.subTest(case=case):
                if case != "finite":
                    hidden.fill_(1)
                    weight.zero_()
                    weight[7:9].fill_(1)
                if case == "nan":
                    weight[11, 0] = float("nan")
                if case == "infinity":
                    weight[19, 0] = float("inf")

                head.omit.zero_()
                graph.replay()
                expected = logits.argmax(1)
                expected_native = sampling_argmax(logits)

                head.omit.fill_(1)
                graph.replay()
                torch.testing.assert_close(token_ids[0], expected_native)
                torch.testing.assert_close(token_ids[1], expected)

                head.omit.zero_()
                graph.replay()
                torch.testing.assert_close(logits.argmax(1), expected)


if __name__ == "__main__":
    unittest.main()
