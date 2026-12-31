"""Regression tests for SDK-owned iteration ranges around whole scheduler batches.

This fixture needs a shared NVTX stack, unlike the scheduler wall-time tests:
SDK pop/push operations must affect the very same stack as stage ranges.
"""

import ast
import unittest
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.model_executor.runner_utils import nvtx_profile
from sglang.srt.observability.scheduler_stage_metrics import (
    SCHEDULER_STAGE_RUN_BATCH,
    scheduler_stage_method,
)
from sglang.srt.utils import nvtx_utils
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

_ROOT = Path(__file__).resolve().parents[5]


def _method_node(relative_path, class_name, method_name):
    module = ast.parse((_ROOT / relative_path).read_text())
    cls = next(
        node
        for node in module.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    return next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == method_name
    )


class _SdkNvtxStack:
    def __init__(self):
        self.stack = []
        self.events = []
        self.kernel_ranges = []
        self.pushed = False

    def push(self, label):
        self.stack.append(label)
        self.events.append(("push", label))

    def pop(self):
        label = self.stack.pop()
        self.events.append(("pop", label))
        return label

    def prof_iter(self, iteration):
        # model_prof first pops its previous range, then opens this iteration.
        if self.pushed:
            self.pop()
            self.pushed = False
        self.push(f"[prof_range]: iter {iteration}")
        self.pushed = True

    @contextmanager
    def annotate(self, label, **kwargs):
        self.push(label)
        try:
            yield
        finally:
            self.pop()

    def kernel(self, name):
        self.kernel_ranges.append((name, tuple(self.stack)))
        return name


class TestNvtxBatchIteration(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.sdk = _SdkNvtxStack()
        self.capture = False
        self.profiler = nvtx_profile.RunnerNvtxProfiler(is_draft_worker=False)
        for scope in (
            patch.object(nvtx_profile, "_ENABLED", True),
            patch.object(nvtx_profile, "_prof_iter", self.sdk.prof_iter),
            patch.object(nvtx_profile, "range_push", self.sdk.push, create=True),
            patch.object(nvtx_profile, "range_pop", self.sdk.pop, create=True),
            patch.object(nvtx_profile, "get_is_capture_mode", lambda: self.capture),
            patch(
                "sglang.srt.utils.nvtx_utils._nvtx_module",
                SimpleNamespace(annotate=self.sdk.annotate),
            ),
            patch(
                "sglang.srt.observability.scheduler_stage_metrics.scheduler_nvtx_method",
                partial(nvtx_utils.profile_method, nvtx_enabled=True),
            ),
        ):
            scope.start()
            self.addCleanup(scope.stop)

        # Apply the real production decorator list, so order/placement regressions
        # fail without importing or constructing the GPU-heavy Scheduler.
        node = _method_node(
            "python/sglang/srt/managers/scheduler.py", "Scheduler", "run_batch"
        )

        def run_batch(scheduler, batch, *args, **kwargs):
            return batch(scheduler, *args, **kwargs)

        namespace = {
            **vars(nvtx_profile),
            "scheduler_stage_method": scheduler_stage_method,
            "SCHEDULER_STAGE_RUN_BATCH": SCHEDULER_STAGE_RUN_BATCH,
        }
        for decorator in reversed(node.decorator_list):
            expression = ast.Expression(decorator)
            run_batch = eval(compile(expression, "scheduler.py", "eval"), namespace)(
                run_batch
            )
        scheduler_type = type("SchedulerBoundary", (), {"run_batch": run_batch})
        self.scheduler = scheduler_type()
        self.scheduler.scheduler_stage_metrics = None
        self.scheduler.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(nvtx_profiler=self.profiler)
        )

    def _run_batch(self, fn, *, has_global_work=None, **kwargs):
        fn.nvtx_has_global_work = has_global_work
        return self.scheduler.run_batch(fn, **kwargs)

    def _forward(self, name, *, prefill=False, profiler=None):
        profiler = self.profiler if profiler is None else profiler
        batch = SimpleNamespace(
            batch_size=1,
            extend_seq_lens_cpu=[4] if prefill else None,
            forward_mode=SimpleNamespace(is_extend_without_speculative=lambda: prefill),
        )
        with profiler.forward_range(batch, 1):
            with profiler.range("forward_extend" if prefill else "decode_cudagraph"):
                return self.sdk.kernel(name)

    def test_sdk_iteration_range_is_not_closed_by_helper(self):
        """SDK state and the actual NVTX stack must agree after each iteration."""
        for iteration in range(2):
            nvtx_profile._profile_iteration(iteration)
            with self.profiler.range("model"):
                self.sdk.kernel("target")
            self.assertEqual(self.sdk.stack, [f"[prof_range]: iter {iteration}"])
        self.assertEqual(
            self.sdk.kernel_ranges,
            [
                ("target", (f"[prof_range]: iter {iteration}", "model"))
                for iteration in range(2)
            ],
        )

    def test_two_batches_keep_sdk_range_open_through_model_kernels(self):
        """Temporary helper push/pop used to close the SDK range before forward."""
        for iteration in range(2):
            result = self._run_batch(lambda scheduler: self._forward("target"))
            self.assertEqual(result, "target")
            self.assertEqual(self.sdk.stack, [f"[prof_range]: iter {iteration}"])
        self.assertEqual(self.profiler.iteration, 2)
        self.assertEqual(
            self.sdk.kernel_ranges,
            [
                (
                    "target",
                    (
                        f"[prof_range]: iter {iteration}",
                        "scheduler.run_batch",
                        "total bs=1, P bs=0, forward_pass_id=1",
                        "decode_cudagraph",
                    ),
                )
                for iteration in range(2)
            ],
        )
        self.assertEqual(
            [event for event in self.sdk.events if event[1].startswith("[prof_range]")],
            [
                ("push", "[prof_range]: iter 0"),
                ("pop", "[prof_range]: iter 0"),
                ("push", "[prof_range]: iter 1"),
            ],
        )

    def test_mtp_prefill_and_decode_share_one_iteration_per_batch(self):
        """Draft-before-target and draft-extend must not swap SDK ranges or IDs."""
        draft_profiler = nvtx_profile.RunnerNvtxProfiler(is_draft_worker=True)
        test = self

        class MtpBoundary:
            target_worker = test.scheduler.tp_worker

            @nvtx_profile.profile_mtp_stage("mtp_draft_decode")
            def draft(self):
                test._forward("draft", profiler=draft_profiler)

            @nvtx_profile.profile_mtp_stage("mtp_target_verify")
            def verify(self):
                test._forward("verify")

            @nvtx_profile.profile_mtp_stage("mtp_draft_extend_prefill")
            def extend_prefill(self):
                test._forward("extend_prefill", prefill=True, profiler=draft_profiler)

            @nvtx_profile.profile_mtp_stage("mtp_draft_extend_decode")
            def extend_decode(self):
                test._forward("extend_decode", profiler=draft_profiler)

        worker = MtpBoundary()

        def prefill(scheduler):
            self._forward("target_prefill", prefill=True)
            worker.extend_prefill()

        def decode(scheduler):
            worker.draft()
            worker.verify()
            worker.extend_decode()

        self._run_batch(prefill)
        self._run_batch(decode)
        self.assertEqual(self.profiler.iteration, 2)
        self.assertEqual(draft_profiler.iteration, 0)
        self.assertEqual(self.sdk.stack, ["[prof_range]: iter 1"])
        expected = [
            ("target_prefill", 0, None),
            ("extend_prefill", 0, "mtp_draft_extend_prefill"),
            ("draft", 1, "mtp_draft_decode"),
            ("verify", 1, "mtp_target_verify"),
            ("extend_decode", 1, "mtp_draft_extend_decode"),
        ]
        for (name, ranges), (expected_name, iteration, stage) in zip(
            self.sdk.kernel_ranges, expected, strict=True
        ):
            self.assertEqual(name, expected_name)
            self.assertEqual(ranges[0], f"[prof_range]: iter {iteration}")
            self.assertEqual(ranges[1], "scheduler.run_batch")
            self.assertEqual(sum(r.startswith("[prof_range]") for r in ranges), 1)
            if stage is not None:
                self.assertEqual(ranges[2], stage)

    def test_recursive_prebuilt_reuses_iteration_and_unknown_metadata_advances(self):
        """Nested calls reuse the iteration; top-level batches count if activity is unknown."""
        proxy = object()

        def idle(scheduler, pp_proxy_tensors=None):
            self.assertIs(pp_proxy_tensors, proxy)
            return self._forward("idle")

        result = self._run_batch(
            lambda scheduler: self._run_batch(idle, pp_proxy_tensors=proxy)
        )
        self.assertEqual(result, "idle")
        self.assertEqual(self.profiler.iteration, 1)
        self.assertEqual(
            self.sdk.kernel_ranges[0][1][:3],
            ("[prof_range]: iter 0", "scheduler.run_batch", "scheduler.run_batch"),
        )
        self.assertEqual(self._run_batch(lambda scheduler: "prebuilt"), "prebuilt")
        self.assertEqual(self.profiler.iteration, 2)
        self.assertEqual(len(self.sdk.kernel_ranges), 1)
        self.assertEqual(self.sdk.stack, ["[prof_range]: iter 1"])

    def test_global_idle_batches_do_not_consume_profile_window(self):
        """Globally idle batches still run without consuming the profiling window."""
        completed = []
        for _ in range(3043):
            self._run_batch(
                lambda scheduler: completed.append("idle"), has_global_work=False
            )
        self.assertEqual(len(completed), 3043)
        self.assertEqual(self.profiler.iteration, 0)
        self.assertFalse(self.sdk.pushed)
        self.assertEqual(self.sdk.stack, [])
        self.assertFalse(
            any(label.startswith("[prof_range]") for _, label in self.sdk.events)
        )
        self.assertFalse(nvtx_profile._BATCH_ACTIVE.get())
        self._run_batch(lambda scheduler: self._forward("first_business"))
        self.assertEqual(self.profiler.iteration, 1)
        self.assertEqual(self.sdk.kernel_ranges[-1][1][0], "[prof_range]: iter 0")

    def test_peer_active_and_unknown_metadata_still_advance(self):
        """Count locally idle batches when peers are active or activity is unknown."""
        for iteration, has_work in enumerate((True, None)):

            def idle(scheduler):
                return self._forward("idle_participation")

            idle.global_num_tokens = [0]
            idle.reqs = []
            idle.forward_mode = SimpleNamespace(is_idle=lambda: True)
            self.assertEqual(
                self._run_batch(idle, has_global_work=has_work), "idle_participation"
            )
            self.assertEqual(self.profiler.iteration, iteration + 1)
            self.assertEqual(self.sdk.stack, [f"[prof_range]: iter {iteration}"])

    def test_global_idle_keeps_sdk_range_until_next_active_batch(self):
        """Skipping idle batches must not close or replace the SDK-owned range."""
        self._run_batch(lambda scheduler: self._forward("before_idle"))
        sdk_events = [
            event for event in self.sdk.events if event[1].startswith("[prof_range]")
        ]
        self.assertEqual(
            self._run_batch(lambda scheduler: "idle", has_global_work=False), "idle"
        )
        self.assertEqual(self.profiler.iteration, 1)
        self.assertEqual(self.sdk.stack, ["[prof_range]: iter 0"])
        self.assertEqual(
            [event for event in self.sdk.events if event[1].startswith("[prof_range]")],
            sdk_events,
        )
        self._run_batch(lambda scheduler: self._forward("after_idle"))
        self.assertEqual(self.profiler.iteration, 2)
        self.assertEqual(self.sdk.kernel_ranges[-1][1][0], "[prof_range]: iter 1")

    def test_filtered_prebuilt_keeps_reentry_guard_and_recovers_on_error(self):
        """Nested calls must not open a new SDK range when the outer batch is idle."""

        def prebuilt(scheduler):
            self._run_batch(lambda scheduler: self._forward("inner_idle"))
            raise RuntimeError("idle failed")

        with self.assertRaisesRegex(RuntimeError, "idle failed"):
            self._run_batch(prebuilt, has_global_work=False)
        self.assertEqual(self.profiler.iteration, 0)
        self.assertEqual(self.sdk.stack, [])
        self.assertFalse(self.sdk.pushed)
        self.assertFalse(nvtx_profile._BATCH_ACTIVE.get())
        self.assertFalse(
            any(
                label.startswith("[prof_range]")
                for label in self.sdk.kernel_ranges[0][1]
            )
        )
        self._run_batch(lambda scheduler: self._forward("recovered"))
        self.assertEqual(self.profiler.iteration, 1)
        self.assertEqual(self.sdk.kernel_ranges[-1][1][0], "[prof_range]: iter 0")

    def test_batch_exception_restores_reentry_without_popping_sdk_range(self):
        def fail(scheduler):
            self._forward("before_failure")
            raise RuntimeError("batch failed")

        with self.assertRaisesRegex(RuntimeError, "batch failed"):
            self._run_batch(fail)
        self.assertEqual(self.sdk.stack, ["[prof_range]: iter 0"])
        self.assertFalse(nvtx_profile._BATCH_ACTIVE.get())
        self._run_batch(lambda scheduler: self._forward("after_failure"))
        self.assertEqual(self.profiler.iteration, 2)
        self.assertEqual(self.sdk.kernel_ranges[-1][1][0], "[prof_range]: iter 1")

    def test_sdk_exception_also_restores_reentry(self):
        def fail(iteration):
            self.sdk.prof_iter(iteration)
            raise RuntimeError("SDK failed")

        with patch.object(nvtx_profile, "_prof_iter", fail):
            with self.assertRaisesRegex(RuntimeError, "SDK failed"):
                self._run_batch(lambda scheduler: self._forward("unreachable"))
        self.assertEqual(self.sdk.kernel_ranges, [])
        self.assertEqual(self.sdk.stack, ["[prof_range]: iter 0"])
        self.assertFalse(nvtx_profile._BATCH_ACTIVE.get())
        self._run_batch(lambda scheduler: self._forward("recovered"))
        self.assertEqual(self.profiler.iteration, 1)
        self.assertEqual(self.sdk.kernel_ranges[-1][1][0], "[prof_range]: iter 0")

    def test_capture_does_not_swap_live_iteration_or_advance_counter(self):
        self._run_batch(lambda scheduler: self._forward("before_capture"))
        self.capture = True
        self._run_batch(lambda scheduler: self._forward("capture"))
        self.assertEqual(self.profiler.iteration, 1)
        self.assertEqual(self.sdk.stack, ["[prof_range]: iter 0"])
        self.capture = False
        self._run_batch(lambda scheduler: self._forward("after_capture"))
        self.assertEqual(self.profiler.iteration, 2)
        self.assertEqual(
            [ranges[0] for _, ranges in self.sdk.kernel_ranges],
            ["[prof_range]: iter 0", "[prof_range]: iter 0", "[prof_range]: iter 1"],
        )

    def test_disabled_or_missing_sdk_returns_original_function(self):
        def run_batch(self, batch):
            return batch

        for attribute, value in (("_ENABLED", False), ("_prof_iter", None)):
            with self.subTest(attribute=attribute):
                with patch.object(nvtx_profile, attribute, value):
                    self.assertIs(
                        nvtx_profile.profile_batch_iteration(run_batch), run_batch
                    )

    def test_standalone_model_batch_advances_once_and_skips_known_idle(self):
        model_runner = SimpleNamespace(nvtx_profiler=self.profiler)
        nvtx_profile.profile_model_batch_iteration(model_runner)
        nvtx_profile.profile_model_batch_iteration(
            model_runner, SimpleNamespace(nvtx_has_global_work=False)
        )
        self.assertEqual(self.profiler.iteration, 1)
        self.assertEqual(self.sdk.stack, ["[prof_range]: iter 0"])

    def test_benchmark_counts_once_per_extend_and_decode(self):
        from sglang.test.test_utils import maybe_stub_sgl_kernel

        maybe_stub_sgl_kernel()
        from sglang.benchmark import model_batch

        runner = MagicMock(nvtx_profiler=self.profiler)
        batch = MagicMock(nvtx_has_global_work=True)
        spec = MagicMock(_model_runner=runner)
        spec._forward.return_value = (None, None, batch)
        with (
            patch.object(model_batch, "get_schedule"),
            patch.object(model_batch.ScheduleBatch, "init_new", return_value=batch),
            patch.object(model_batch, "_maybe_prepare_mlp_sync_batch"),
            patch.object(model_batch.ForwardBatch, "init_new"),
        ):
            model_batch.extend([], runner)
            self.assertEqual(self.sdk.stack, ["[prof_range]: iter 0"])
            model_batch.decode(MagicMock(), batch, runner)
            self.assertEqual(self.sdk.stack, ["[prof_range]: iter 1"])
            model_batch._SpecBenchRunner.extend(spec, [])
            self.assertEqual(self.sdk.stack, ["[prof_range]: iter 2"])
            model_batch._SpecBenchRunner.decode(spec, MagicMock(), batch)
            self.assertEqual(self.sdk.stack, ["[prof_range]: iter 3"])
            self.assertEqual(self.profiler.iteration, 4)

    def test_model_forward_does_not_advance_batch_iteration(self):
        """Leaving the old runner call would swap ranges again inside target forward."""
        node = _method_node(
            "python/sglang/srt/model_executor/model_runner.py",
            "ModelRunner",
            "_forward_raw",
        )
        calls = [
            ast.unparse(call.func)
            for call in ast.walk(node)
            if isinstance(call, ast.Call)
        ]
        self.assertNotIn("self.nvtx_profiler.before_forward", calls)


if __name__ == "__main__":
    unittest.main()
