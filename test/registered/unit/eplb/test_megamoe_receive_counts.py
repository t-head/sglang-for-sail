import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.eplb import expert_distribution as dist
from sglang.srt.utils import Withable
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestMegaMoEReceiveCounts(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.metadata = SimpleNamespace(
            num_layers=2, num_physical_experts=6, num_local_physical_experts=2
        )
        self.gatherers = []
        self.recorders = []
        for rank in range(3):
            with patch.object(dist, "get_device", return_value="cpu"):
                gatherer = dist._SelectExpertsSinglePassGatherer(self.metadata, rank)

            class Recorder(dist._ExpertDistributionRecorderReal):
                def __init__(self):
                    pass

            recorder = Recorder()
            recorder._single_pass_gatherers = {"primary": gatherer}

            class Stats(dist._StatAccumulator):
                def __init__(self):
                    pass

            recorder._accumulator = Stats()
            recorder._current_debug_name = Withable()
            recorder._current_layer_idx = Withable()
            recorder._recording = recorder._record_current_pass = True
            recorder._disable_all = False
            self.gatherers.append(gatherer)
            self.recorders.append(recorder)
        guard = patch.object(
            dist, "megamoe_prefill_only_recorder_enabled", return_value=False
        )
        guard.start()
        self.addCleanup(guard.stop)

    def receive_counts(self, rank, num_experts=6):
        return self.recorders[rank].with_local_expert_recv_counts(
            num_experts=num_experts, ep_rank=rank, ep_size=len(self.recorders)
        )

    def test_receive_counts_match_sender_histogram_with_padding_and_empty_sender(self):
        ids = [
            torch.tensor([0, 3, 5, -1]),
            torch.tensor([3, 4, 3, -1]),
            torch.empty(0, dtype=torch.long),
        ]
        for rank, gatherer in enumerate(self.gatherers):
            gatherer.on_select_experts(1, ids[rank])
        reference = sum(g.collect()["global_physical_count"] for g in self.gatherers)
        for g in self.gatherers:
            g.reset()

        for rank, counts in enumerate(([1, 0], [0, 3], [1, 1])):
            recorder = self.recorders[rank]
            with recorder.with_current_layer(1), self.receive_counts(rank) as row:
                recorder.on_select_experts(ids[rank])
                row.add_(torch.tensor(counts, dtype=torch.int32))
            self.assertFalse(recorder._disable_all)
            local = self.gatherers[rank].collect()["global_physical_count"]
            expected = torch.zeros_like(local)
            expected[1, 2 * rank : 2 * rank + 2] = torch.tensor(counts)
            torch.testing.assert_close(local, expected)
        actual = sum(g.collect()["global_physical_count"] for g in self.gatherers)
        torch.testing.assert_close(actual, reference)

    def test_recording_and_capture_share_the_same_row(self):
        recorder = self.recorders[0]
        with recorder.with_current_layer(0):
            with self.receive_counts(0) as eager:
                address = eager.data_ptr()
            recorder._recording = False
            with patch.object(torch, "get_device_module") as device_module:
                capture = device_module.return_value.is_current_stream_capturing
                capture.return_value = False
                with self.receive_counts(0) as paused:
                    self.assertIsNone(paused)
                capture.return_value = True
                with self.receive_counts(0) as captured:
                    self.assertEqual(captured.data_ptr(), address)

    def test_incompatible_width_and_detailed_mode_preserve_sender_recording(self):
        recorder = self.recorders[1]
        with recorder.with_current_layer(1):
            with self.receive_counts(1, num_experts=9) as counts:
                self.assertIsNone(counts)
                self.assertFalse(recorder._disable_all)

            class Details(dist._DetailAccumulator):
                def __init__(self):
                    pass

            recorder._accumulator = Details()
            with self.receive_counts(1) as counts:
                self.assertIsNone(counts)
                self.assertFalse(recorder._disable_all)


if __name__ == "__main__":
    unittest.main()
