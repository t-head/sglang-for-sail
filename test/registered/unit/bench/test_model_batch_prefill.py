"""Check model_batch warmups without loading a model."""

import unittest
from unittest.mock import patch

from sglang.benchmark import model_batch
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, stage="base-a", runner_config="cpu")


class TestModelBatchBenchmark(CustomTestCase):
    def test_warmup_per_shape(self):
        args = model_batch.ModelBatchArgs(input_len=(4, 8, 8), output_len=(1,))
        for enabled, expected in [
            (False, [4, 4, 8, 8]),
            (True, [4, 4, 8, 8, 8]),
        ]:
            with self.subTest(enabled=enabled):
                with (
                    envs.SGLANG_BENCHMARK_WARMUP_PER_SHAPE.override(enabled),
                    patch.object(
                        model_batch,
                        "prepare_synthetic_inputs_for_latency_test",
                        side_effect=lambda *args, **kwargs: object(),
                    ),
                    patch.object(
                        model_batch,
                        "latency_test_run_once",
                        side_effect=range(len(expected)),
                    ) as run,
                ):
                    results = model_batch._run_latency_sweep(
                        args, None, lambda *_: None, 0, []
                    )

                calls = run.call_args_list
                self.assertEqual([call.args[5] for call in calls], expected)
                self.assertEqual(len({call.args[3] for call in calls}), len(expected))
                self.assertEqual(results, [1, 3, 4] if enabled else [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
