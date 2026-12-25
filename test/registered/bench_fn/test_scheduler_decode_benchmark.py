import gc
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sglang.benchmark import scheduler_decode as runner
from sglang.benchmark.scheduler_decode import (
    initialize_run,
    run_coordinator,
    summarize,
    validate_engine_args,
)
from sglang.srt.managers.scheduler_components import decode_benchmark as bench
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestSchedulerDecodeBenchmark(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.config = bench.DecodeBenchmarkConfig(
            run_dir=str(Path(self.directory.name) / "run"),
            ranks=2,
            batch_size=2,
            prefix_tokens=32,
            suffix_tokens=4,
            warmup_steps=2,
            measure_steps=2,
        )
        initialize_run(self.config, leader=True, wait_seconds=1)
        self.scheduler = SimpleNamespace(
            model_config=SimpleNamespace(vocab_size=129280),
            is_generation=True,
            uocr_runtime=None,
            waiting_queue=[],
        )
        self.bench = bench.SchedulerDecodeBenchmark(self.scheduler, self.config, rank=0)
        self.addCleanup(self.bench.close)

    def test_local_warmup_and_distinct_suffixes(self):
        def fake_request(config, rank, rid, tokens, vocab_size, *, warm=False):
            return SimpleNamespace(rid=rid, tokens=tokens, warm=warm)

        def poll():
            self.bench.next_poll = 0
            return self.bench.poll()

        with patch.object(bench, "make_request", side_effect=fake_request):
            self.assertEqual(poll(), [])
            for i in (1, 2):
                (self.config.directory / f"warm-{i}").touch()
                (warm,) = poll()
                self.assertTrue(warm.warm)
                self.assertEqual(len(warm.tokens), 32 + 512)
            (self.config.directory / "submit").touch()
            self.assertEqual(poll(), [])  # Wait for this rank's warm completion.
            warm.finished = lambda: True
            warm.finished_reason = SimpleNamespace(to_json=lambda: {"type": "length"})
            warm.cached_tokens = 32
            warm.output_ids_through_stop = [1000]
            self.bench.record_warm_completion(warm)
            a, b = poll()
            self.assertFalse(a.warm or b.warm)
            self.assertEqual(a.tokens[:32], b.tokens[:32])
            self.assertNotEqual(a.tokens[32:], b.tokens[32:])
            self.assertEqual(len(a.tokens), 36)
            self.assertEqual(poll(), [])

    def test_full_batch_gate_and_gc_overlap(self):
        self.bench.submitted = True
        row = SimpleNamespace(
            rid=f"{bench.DECODE_RID}0",
            return_logprob=True,
            logprob=SimpleNamespace(top_logprobs_num=5),
            cached_tokens=32,
        )
        batch = SimpleNamespace(reqs=[row, row])
        self.bench.record_step(SimpleNamespace(reqs=[row]), 0.0, 0.06)
        self.assertFalse((self.config.directory / "full-0.json").exists())
        self.bench.record_step(batch, 1.0, 0.06)
        self.bench.record_step(batch, 2.0, 0.06)
        self.assertTrue((self.config.directory / "settled-0.json").exists())
        self.bench.measure = True
        self.bench.record_step(batch, 3.0, 0.5)  # Dropped boundary interval.
        self.bench.gc_events.append((4.01, 4.02))
        self.bench.record_step(batch, 4.0, 0.06)
        self.bench.record_step(batch, 5.0, 0.12)
        result = json.loads((self.config.directory / "timing-0.json").read_text())
        result2 = {"rank": 1, "samples": [[0.06, 0], [0.06, 0]]}
        summary = summarize(self.config, [result, result2], 50, 56, 3.25)
        self.assertAlmostEqual(summary["step_ms"], 75)
        self.assertEqual(summary["slow_rank_steps"], 1)
        self.assertEqual(summary["slow_steps_with_local_gc"], 0)
        self.assertAlmostEqual(summary["max_local_gc_overlap_ms"], 10)
        self.assertEqual(summary["full_batch_s"], 50)
        self.assertEqual(summary["measurement_gate_s"], 56)

    def test_cache_miss_and_nonlocal_output_fail(self):
        self.bench.submitted = True
        row = SimpleNamespace(
            rid=f"{bench.DECODE_RID}0",
            return_logprob=True,
            logprob=SimpleNamespace(top_logprobs_num=5),
            cached_tokens=31,
        )
        with self.assertRaisesRegex(RuntimeError, "cached tokens"):
            self.bench.record_step(SimpleNamespace(reqs=[row, row]), 1.0, 0.06)
        for rid in (f"{bench.DECODE_RID}0", f"{bench.WARM_RID}1:0"):
            self.bench.consume_output(SimpleNamespace(rids=[rid]))
        with self.assertRaisesRegex(RuntimeError, "non-benchmark request"):
            self.bench.consume_output(SimpleNamespace(rids=["online"]))

    def test_private_run_and_engine_guards(self):
        initialize_run(self.config, leader=False, wait_seconds=1)
        with self.assertRaises(FileExistsError):
            initialize_run(self.config, leader=True, wait_seconds=1)
        args = SimpleNamespace(
            dp_size=1,
            pp_size=1,
            attn_cp_size=1,
            attn_dp_size=2,
            tp_size=2,
            disaggregation_mode="null",
            disable_radix_cache=False,
            sleep_on_idle=False,
            grpc_port=None,
            encoder_only=False,
            use_ray=False,
            tokenizer_worker_num=1,
            preferred_sampling_params=None,
            decode_log_interval=1,
        )
        validate_engine_args(args)
        args.tp_size = 4
        with self.assertRaisesRegex(ValueError, "attention TP=1"):
            validate_engine_args(args)

    def test_workload_never_submitted_after_warm_cache_miss(self):
        paths = self.config.directory
        with patch(
            "sglang.benchmark.scheduler_decode.read_ranks",
            side_effect=[[], [{"cached_tokens": 0}], [{"cached_tokens": 31}]],
        ):
            with self.assertRaisesRegex(RuntimeError, "shared prefix"):
                run_coordinator(self.config, 1, None)
        self.assertTrue((paths / "warm-1").is_file() and (paths / "warm-2").is_file())
        self.assertFalse((paths / "submit").exists())

    def test_sweep_workload_and_manifest(self):
        for invalid in ([2], [4, 4], [0], [-1]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                replace(self.config, additional_batches=invalid)
        with self.assertRaisesRegex(ValueError, "same workload"):
            initialize_run(
                replace(self.config, additional_batches=[4]),
                leader=False,
                wait_seconds=1,
            )
        self.assertEqual(self.config.stages(), (self.config,))

    def test_sweep_does_not_advance_on_incomplete_drain(self):
        config = replace(
            self.config,
            run_dir=str(self.config.directory / "sweep"),
            additional_batches=[4],
        )
        initialize_run(config, leader=True, wait_seconds=1)
        first, second = config.stages()
        with (
            patch.object(runner, "run_coordinator") as measure,
            patch.object(
                runner, "read_ranks", side_effect=[TimeoutError("drained"), []]
            ),
        ):
            with self.assertRaisesRegex(TimeoutError, "drained"):
                runner.run_stages(config, 1, None)
        measure.assert_called_once_with(first, 1, None)
        self.assertTrue((first.directory / "abort").exists())
        self.assertFalse((first.directory / "advance").exists())
        self.assertFalse((second.directory / "warm-1").exists())
        self.assertFalse((config.directory / "result.json").exists())
        self.assertTrue((config.directory / "shutdown").exists())

    def test_sweep_rejects_extra_suffix_hits_even_on_one_request(self):
        config = replace(self.config, additional_batches=[4], top_logprobs=0)
        worker = bench.SchedulerDecodeBenchmark(self.scheduler, config, 0)
        self.addCleanup(worker.close)
        worker.submitted = True
        rows = [
            SimpleNamespace(
                rid=f"{bench.DECODE_RID}0:0:{i}",
                cached_tokens=32 + i,
                return_logprob=False,
                logprob=None,
            )
            for i in range(2)
        ]
        with self.assertRaisesRegex(RuntimeError, "cached suffix"):
            worker.record_step(SimpleNamespace(reqs=rows), 1, 0.01)

    def test_six_stages_on_same_schedulers(self):
        from sglang.srt.managers.io_struct import AbortReq, ShutdownReq

        sizes = [8, 16, 32, 64, 128, 256]
        config = replace(
            self.config,
            run_dir=str(self.config.directory / "sweep"),
            batch_size=sizes[0],
            additional_batches=sizes[1:],
            top_logprobs=0,
        )
        initialize_run(config, leader=True, wait_seconds=1)
        initialize_run(config, leader=False, wait_seconds=1)
        before = len(gc.callbacks)
        workers = [
            bench.SchedulerDecodeBenchmark(self.scheduler, config, r) for r in range(2)
        ]
        for worker in workers:
            self.addCleanup(worker.close)
            worker.emit("ready")
        read = runner.read_ranks
        batches = {}
        suffixes = set()
        prefix = bench.synthetic_tokens(config, 12345, config.prefix_tokens)

        def poll(worker):
            worker.next_poll = 0
            return worker.poll()

        # Drive both schedulers at each coordinator barrier without launching an engine.
        def drive(stage, phase, *, seconds):
            for w in workers:
                if phase == "ready":
                    poll(w)
                    self.assertEqual(w.config, stage)
                    self.assertEqual(w.samples, [])
                    self.assertFalse(w.measure or w.aborted or w.drained)
                    self.assertEqual(len(gc.callbacks), before + len(workers))
                elif phase.startswith("prefix-"):
                    (warm,) = poll(w)
                    self.assertEqual(warm.input_ids[:32], prefix)
                    w.record_warm_completion(
                        SimpleNamespace(
                            rid=warm.rid,
                            finished=lambda: True,
                            output_ids_through_stop=[1],
                            finished_reason=SimpleNamespace(
                                to_json=lambda: {"type": "length"}
                            ),
                            cached_tokens=32,
                        )
                    )
                elif phase == "full":
                    requests = poll(w)
                    self.assertEqual(len(requests), stage.batch_size)
                    for req in requests:
                        self.assertEqual(req.input_ids[:32], prefix)
                        suffix = tuple(req.input_ids[32:])
                        self.assertNotIn(suffix, suffixes)
                        suffixes.add(suffix)
                    batch = SimpleNamespace(
                        reqs=[
                            SimpleNamespace(
                                rid=req.rid,
                                cached_tokens=32,
                                return_logprob=req.return_logprob,
                                logprob=None,
                            )
                            for req in requests
                        ]
                    )
                    batches[w.rank] = batch
                    w.record_step(batch, 1, 0.1)
                elif phase == "settled":
                    w.record_step(batches[w.rank], 2, 0.1)
                elif phase == "timing":
                    poll(w)
                    for t, dt in enumerate((0.5, 0.01, 0.01), 3):
                        w.record_step(batches[w.rank], t, dt)
                elif phase == "drained":
                    self.assertIsInstance(poll(w)[0], AbortReq)
                    self.scheduler.is_fully_idle = lambda: False
                    poll(w)
                    self.assertFalse(w.drained)
                    self.scheduler.is_fully_idle = lambda: True
                    poll(w)
                    self.assertTrue(w.drained)
                elif phase == "exited":
                    self.assertIsInstance(poll(w)[0], ShutdownReq)
                    w.close()
                    w.emit("exited")
            return read(stage, phase, seconds=seconds)

        with patch.object(runner, "read_ranks", side_effect=drive):
            runner.run_stages(config, 1, 3.25)
        self.assertEqual(len(gc.callbacks), before)
        rows = json.loads((config.directory / "result.json").read_text())["batches"]
        self.assertEqual([r["batch_per_rank"] for r in rows], sizes)
        for stage, row in zip(config.stages(), rows):
            self.assertEqual(
                json.loads((stage.directory / "result.json").read_text()), row
            )
            self.assertAlmostEqual(row["step_ms"], 10)
            self.assertEqual(row["steps_per_rank"], 2)


if __name__ == "__main__":
    unittest.main()
