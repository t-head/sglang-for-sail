import gc
import importlib.util
import json
import sys
import tempfile
import unittest
from array import array
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sglang.benchmark import scheduler_decode as runner
from sglang.srt.managers.scheduler_components import decode_benchmark as bench
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class MemoryControl:
    def __init__(self, *args, **kwargs):
        self.commands = {}
        self.events = {}

    def emit(self, stage, name, row):
        self.events[stage, name] = row

    def command(self, stage, name):
        return self.commands.get((stage, name))

    def has_emitted(self, stage, name):
        return (stage, name) in self.events

    def flush(self):
        pass

    def close(self):
        pass


class TestSchedulerDecodeBenchmark(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.config = bench.DecodeBenchmarkConfig(
            run_dir=str(Path(self.directory.name) / "run"),
            ranks=2,
            control_address="localhost:12345",
            control_session="a" * 32,
            batch_size=2,
            prefix_tokens=32,
            suffix_tokens=4,
            warmup_steps=2,
            measure_steps=2,
        )
        runner.initialize_run(self.config)
        self.scheduler = SimpleNamespace(
            model_config=SimpleNamespace(vocab_size=1024),
            tokenizer=None,
            is_generation=True,
            uocr_runtime=None,
            waiting_queue=[],
            _create_generation_req=lambda: SimpleNamespace(
                rid=bench.DECODE_RID + "0", skip_radix_cache_insert=False
            ),
        )
        self.prompt = array("q", range(36))
        self.identity = dict(
            protocol=bench.PROTOCOL,
            seed=0,
            base_seed=0,
            vocab_size=1024,
            allowed_sha256="allowed",
            token_count=36,
            prompt_sha256="rank0",
        )
        with (
            patch.object(
                bench,
                "rank_input",
                return_value=(self.prompt, self.prompt[:33], self.identity),
            ),
            patch.object(bench, "ControlClient", MemoryControl),
        ):
            self.worker = bench.SchedulerDecodeBenchmark(self.scheduler, self.config, 0)
        self.addCleanup(self.worker.close)

    def row(self, **fields):
        values = dict(
            rid=bench.DECODE_RID + "0",
            return_logprob=True,
            logprob=SimpleNamespace(top_logprobs_num=5),
            cached_tokens=32,
            skip_radix_cache_insert=True,
            origin_input_ids=self.prompt,
        )
        return SimpleNamespace(**(values | fields))

    def test_full_batch_gate_and_gc_overlap(self):
        self.worker.submitted = True
        batch = SimpleNamespace(reqs=[self.row(), self.row()])
        self.worker.record_step(SimpleNamespace(reqs=[self.row()]), 0, 0.06)
        self.assertIsNone(self.worker.first_full)
        self.worker.record_step(batch, 1, 0.06)
        self.worker.record_step(batch, 2, 0.06)
        self.assertTrue((self.config.directory / "settled-0.json").exists())
        self.worker.measure = True
        self.worker.record_step(batch, 3, 0.5)
        self.worker.gc_events.append((4.01, 4.02))
        self.worker.record_step(batch, 4, 0.06)
        self.worker.record_step(batch, 5, 0.12)
        result = json.loads((self.config.directory / "timing-0.json").read_text())
        other = dict(rank=1, samples=[[0.06, 0], [0.06, 0]])
        summary = runner.summarize(self.config, [result, other], 50, 56, 3.25)
        self.assertAlmostEqual(summary["step_ms"], 75)
        self.assertEqual(summary["slow_rank_steps"], 1)
        self.assertEqual(summary["slow_steps_with_local_gc"], 0)
        self.assertAlmostEqual(summary["max_local_gc_overlap_ms"], 10)
        self.assertEqual(
            (summary["full_batch_s"], summary["measurement_gate_s"]), (50, 56)
        )
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            runner.summarize(self.config, [dict(rank=0, samples=[]), other], 0, 0, None)

    def test_cache_identity_and_logprob_guards(self):
        self.worker.submitted = True
        for change in (
            dict(cached_tokens=31),
            dict(cached_tokens=33),
            dict(skip_radix_cache_insert=False),
            dict(origin_input_ids=array("q", [99])),
            dict(return_logprob=False),
            dict(rid="online"),
        ):
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                self.worker.record_step(
                    SimpleNamespace(reqs=[self.row(**change)] * 2), 1, 0.06
                )
        self.worker.config = replace(self.config, top_logprobs=0)
        self.worker.record_step(
            SimpleNamespace(reqs=[self.row(return_logprob=False, logprob=None)] * 2),
            1,
            0.06,
        )
        with self.assertRaisesRegex(RuntimeError, "lost the full"):
            self.worker.record_step(SimpleNamespace(reqs=[]), 2, 0.06)

    def test_request_factory_and_idempotent_cleanup(self):
        factory = self.worker._factory
        self.assertTrue(self.scheduler._create_generation_req().skip_radix_cache_insert)
        self.worker.close()
        self.worker.close()
        self.assertIs(self.scheduler._create_generation_req, factory)
        self.assertNotIn(self.worker.gc_callback, gc.callbacks)
        for rid in (bench.DECODE_RID + "0", bench.WARM_RID + "0"):
            self.worker.consume_output(SimpleNamespace(rids=[rid]))
        with self.assertRaises(RuntimeError):
            self.worker.consume_output(SimpleNamespace(rids=["online"]))

    def test_private_directory_and_workload_validation(self):
        with self.assertRaises(FileExistsError):
            runner.initialize_run(self.config)
        for fields in (
            dict(batch_size=0),
            dict(additional_batches=[2]),
            dict(trace_batches=[4]),
            dict(control_session="bad"),
            dict(control_address="localhost"),
            dict(expected_input_sha256="bad"),
            dict(seed=-1),
            dict(trace_steps=0),
            dict(trace_dir="relative"),
            dict(profile_only=True, trace_batches=[2]),
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                replace(self.config, **fields)
        self.config.directory.chmod(0o777)
        with self.assertRaises(ValueError):
            runner.check_private_directory(self.config.directory)

    def test_input_manifest_rejects_changed_seed_or_trace_input(self):
        full = [
            dict(
                rank=i,
                cached_tokens=32,
                input=dict(self.identity, seed=i, prompt_sha256=f"rank{i}"),
            )
            for i in range(2)
        ]
        inputs = runner.verify_inputs(self.config, full, None)
        self.assertEqual(runner.verify_inputs(self.config, full, inputs), inputs)
        digest = runner.input_digest(inputs, 32)
        runner.verify_inputs(
            replace(self.config, expected_input_sha256=digest), full, None
        )
        with self.assertRaisesRegex(RuntimeError, "expected input"):
            runner.verify_inputs(
                replace(self.config, expected_input_sha256="0" * 64), full, None
            )
        with self.assertRaisesRegex(RuntimeError, "Timing/trace"):
            runner.verify_inputs(self.config, full, [])
        full[1]["input"]["seed"] = 99
        with self.assertRaisesRegex(RuntimeError, "seed"):
            runner.verify_inputs(self.config, full, None)

    def test_sweep_does_not_advance_on_incomplete_drain(self):
        config = replace(
            self.config,
            run_dir=str(self.config.directory / "sweep"),
            additional_batches=[4],
        )
        runner.initialize_run(config)
        control = SimpleNamespace(
            output_root=config.directory, publish=lambda *args: None
        )
        with (
            patch.object(runner, "run_coordinator") as measure,
            patch.object(
                runner, "read_ranks", side_effect=[TimeoutError("drained"), []]
            ),
        ):
            with self.assertRaisesRegex(TimeoutError, "drained"):
                runner.run_stages(config, 1, None, control)
        measure.assert_called_once()
        first, second = config.stages()
        self.assertTrue((first.directory / "abort").exists())
        self.assertFalse((first.directory / "advance").exists())
        self.assertFalse((second.directory / "warm-1").exists())
        self.assertTrue((config.directory / "shutdown").exists())

    def test_cache_miss_prevents_submission(self):
        with patch.object(
            runner,
            "read_ranks",
            side_effect=[[], [dict(cached_tokens=0)], [dict(cached_tokens=31)]],
        ):
            with self.assertRaisesRegex(RuntimeError, "shared prefix"):
                runner.run_coordinator(
                    self.config,
                    1,
                    None,
                    self.config.directory / "input-manifest.json",
                    SimpleNamespace(
                        output_root=self.config.directory, publish=lambda *args: None
                    ),
                )
        self.assertFalse((self.config.directory / "submit").exists())

    def test_synchronized_trace_uses_same_target_and_no_timing_window(self):
        config = replace(self.config, profile_stage=True, profile_lead_steps=20)
        published = []
        control = SimpleNamespace(
            output_root=config.directory, publish=lambda *args: published.append(args)
        )
        ready = [dict(rank=0, forward_ct=10), dict(rank=1, forward_ct=12)]
        captured = [
            dict(rank=i, start_forward=32, steps=3, bytes=10, filename=f"rank{i}.gz")
            for i in range(2)
        ]
        with patch.object(runner, "read_ranks", side_effect=[ready, captured]):
            runner.capture_trace(config, 1, "input-hash", control)
        self.assertEqual(published, [(".", "profile-start", {"forward_ct": 32})])
        manifest = json.loads((config.directory / "profile-manifest.json").read_text())
        self.assertEqual([row["input_sha256"] for row in manifest], ["input-hash"] * 2)
        self.assertNotIn("input_sha256", captured[0])
        self.assertFalse((config.directory / "measure").exists())

    def test_worker_profiles_asynchronously_and_rejects_missed_target(self):
        config = replace(self.config, profile_stage=True)
        self.worker.config = config
        calls = []
        self.scheduler.forward_ct = 10
        self.scheduler.profiler_manager = SimpleNamespace(
            _profile=lambda req: calls.append(req) or SimpleNamespace(success=True)
        )
        with patch.dict(
            sys.modules,
            {
                "sglang.srt.managers.io_struct": SimpleNamespace(
                    ProfileReq=lambda **kw: SimpleNamespace(**kw)
                )
            },
        ):
            self.worker.advance_profile()
            self.assertEqual(calls, [])
            self.worker.control.commands[".", "profile-start"] = {"forward_ct": 20}
            self.worker.advance_profile()
            self.assertEqual((calls[0].start_step, calls[0].num_steps), (20, 3))
            trace = Path(calls[0].output_dir) / "rank00-test.trace.json.gz"
            trace.write_bytes(b"test trace")
            self.scheduler.forward_ct = 24
            self.worker.advance_profile()
            self.assertTrue(self.worker.capture_complete)
            self.assertEqual(
                self.worker.control.events[".", "profiled"]["start_forward"], 20
            )
            self.worker.capture_step = None
            with self.assertRaisesRegex(RuntimeError, "Missed synchronized"):
                self.worker.advance_profile()

    def test_resident_requests_use_fresh_stages_and_preserve_results(self):
        config = replace(self.config, keep_engine=True)
        root = config.directory
        queued = root / "resident-requests"
        stages = []
        # Seed requests as an operator would, after the runner creates its queue.
        original_mkdir = Path.mkdir

        def mkdir(path, *args, **kwargs):
            original_mkdir(path, *args, **kwargs)
            if path == queued:
                for name in ("01", "02"):
                    (queued / f"{name}.json").write_text(json.dumps({"batch": 2}))

        def capture(stage, *args):
            stages.append(stage.directory.name)
            if len(stages) == 2:
                (root / "release-engine").touch()

        control = SimpleNamespace(output_root=root, publish=lambda *args: None)
        with (
            patch.object(Path, "mkdir", mkdir),
            patch.object(runner, "run_coordinator", side_effect=capture),
            patch.object(runner, "read_ranks", return_value=[]),
        ):
            runner.resident_loop(config, 1, 3.25, 1, control)
        self.assertEqual(stages, ["resident-0001-b2", "resident-0002-b2"])
        self.assertEqual(len(list(queued.glob("*.done"))), 2)
        self.assertFalse(list(queued.glob("*.json")))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "CPU PyTorch is required")
    def test_native_cpu_draw_excludes_added_tokens_and_reuses_input(self):
        tokenizer = SimpleNamespace(added_tokens_decoder={0: "special", 3: "special"})
        prompt, warm, identity = bench.rank_input(32, tokenizer, 1, 32, 4)
        self.assertEqual(
            (prompt, warm, identity), bench.rank_input(32, tokenizer, 1, 32, 4)
        )
        self.assertTrue(set(prompt).isdisjoint({0, 3}))
        self.assertEqual(prompt[:32], warm[:32])
        self.assertNotEqual(prompt[32], warm[32])
        self.assertNotEqual(prompt, bench.rank_input(32, tokenizer, 0, 32, 4)[0])


if __name__ == "__main__":
    unittest.main()
