import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.hardware_backend.sail.attention import kda_flashkda
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestSailKdaIndexedPrefill(CustomTestCase):
    def test_indexed_prefill_reuses_host_offsets_and_updates_only_live_slots(self):
        query = torch.ones((1, 5, 1, 2), dtype=torch.bfloat16)
        offsets = torch.tensor([0, 3, 5], dtype=torch.int32)
        slots = torch.tensor([1, 3], dtype=torch.int32)
        metadata = SimpleNamespace(pla_prefill_host_offsets=None)
        pool = torch.zeros((4, 1, 2, 2))
        kernel = kda_flashkda.SailFlashKDAKernel()
        launches = []

        def prefill(**kwargs):
            launches.append(kwargs)
            kwargs["out"].copy_(kwargs["v"])
            if "state_pool" in kwargs:
                self.assertIs(kwargs["state_pool"], pool)
                kwargs["state_pool"][kwargs["state_indices"]] += 1
            else:
                kwargs["final_state"].copy_(kwargs["initial_state"] + 1)

        def extend(req_slots, seq_lens=(3, 2), forward_metadata=metadata):
            return kernel.extend(
                query,
                query,
                query,
                query,
                torch.zeros((1, 5, 1)),
                ssm_states=pool,
                cache_indices=slots,
                query_start_loc=offsets,
                A_log=torch.zeros(1),
                lower_bound=-5.0,
                beta_is_raw=True,
                extend_seq_lens_cpu=seq_lens,
                req_pool_indices_cpu=req_slots,
                forward_metadata=forward_metadata,
            )

        with (
            patch.object(kda_flashkda.sail_kda, "pla_enabled", return_value=True),
            patch.object(
                kda_flashkda.sail_kda, "supports_indexed_prefill", return_value=True
            ) as supports_indexed,
            patch.object(kda_flashkda.sail_kda, "prefill", side_effect=prefill),
        ):
            torch.testing.assert_close(extend(slots), query)
            torch.testing.assert_close(extend(slots, seq_lens=None), query)
            self.assertEqual(launches[0]["raw_cu_seqlens"], (0, 3, 5))
            self.assertIs(launches[0]["raw_cu_seqlens"], launches[1]["raw_cu_seqlens"])
            duplicate = SimpleNamespace(pla_prefill_host_offsets=None)
            extend(torch.tensor([1, 1]), forward_metadata=duplicate)
            self.assertIn("initial_state", launches[-1])
            self.assertIsNone(duplicate.pla_prefill_host_offsets)
            supports_indexed.return_value = False
            extend(slots)
            self.assertIn("initial_state", launches[-1])

        self.assertEqual(pool[:, 0, 0, 0].tolist(), [0.0, 4.0, 0.0, 4.0])


if __name__ == "__main__":
    unittest.main()
