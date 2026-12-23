"""CPU coverage for input preparation in the one-batch benchmark."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.benchmark import one_batch
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestOneBatchPrefill(CustomTestCase):
    def test_materializes_staged_ids_after_mlp_sync(self):
        ids = torch.tensor([11, 12, 13])
        batch = SimpleNamespace(device="cpu", input_ids=None)

        def prepare_for_extend():
            batch.prefill_input_ids_cpu = ids

        def check_sync(prepared, _):
            self.assertIs(prepared.prefill_input_ids_cpu, ids)
            self.assertIsNone(prepared.input_ids)

        batch.prepare_for_extend = prepare_for_extend
        with patch.object(
            one_batch, "_maybe_prepare_mlp_sync_batch", side_effect=check_sync
        ) as sync:
            one_batch._prepare_prefill_batch(batch, None)

        sync.assert_called_once_with(batch, None)
        torch.testing.assert_close(batch.input_ids, ids)
        self.assertIsNone(batch.prefill_input_ids_cpu)

    def test_preserves_existing_input_ids(self):
        ids = torch.tensor([21, 22])
        batch = SimpleNamespace(
            device="cpu",
            prepare_for_extend=lambda: None,
            input_ids=ids,
            prefill_input_ids_cpu=torch.tensor([31, 32]),
        )
        with patch.object(one_batch, "require_mlp_sync", return_value=False):
            one_batch._prepare_prefill_batch(batch, None)

        self.assertIs(batch.input_ids, ids)


if __name__ == "__main__":
    unittest.main()
