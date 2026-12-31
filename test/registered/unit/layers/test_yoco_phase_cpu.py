"""CPU simulation of the fixed eight-peer admission collective."""

import ast
import runpy
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

YocoPhase = runpy.run_path(
    str(
        Path(__file__).resolve().parents[4] / "python/sglang/srt/managers/yoco_phase.py"
    )
)["YocoPhase"]


class TestPhase(CustomTestCase):
    def setUp(self):
        self.pool = ThreadPoolExecutor(8)
        self.addCleanup(self.pool.shutdown)
        self.barrier = Barrier(8, timeout=5)
        self.calls = [0] * 8
        self.kinds = [None] * 8
        self.phases = [YocoPhase(lambda k, r=r: self.reduce(r, k)) for r in range(8)]
        self.requests = [
            SimpleNamespace(full_untruncated_fill_ids=range(131072), rank=r)
            for r in range(8)
        ]

    def reduce(self, r, k):
        self.calls[r] += 1
        self.kinds[r] = k
        self.barrier.wait()
        counts = [self.kinds.count(i) for i in range(4)]
        self.barrier.wait()
        return counts

    def step(self, row, retiring=None):
        def rank(r):
            phase, req, c = self.phases[r], self.requests[r], row[r]
            phase.begin(
                [req] if c == "N" else [],
                c != "D" and (c != "N" or retiring is not False),
                retiring=c == "N" and retiring is True,
            )
            hold = False
            if c == "N":
                hold = phase.fresh(req, 126976, 2048, True)
            elif c == "F":
                self.assertFalse(phase.vote(phase.FINAL))
            elif c == "X":
                self.assertFalse(phase.fresh(req, 126977, 2048, True))
            phase.finish(c == "I")
            return "-" if hold else c

        before = self.calls.copy()
        result = "".join(self.pool.map(rank, range(8)))
        self.assertEqual(self.calls, [i + 1 for i in before])
        return result

    def test_first_and_drain(self):
        for n in (3, 5):
            self.step("I" * 8)
            self.assertEqual(
                self.step("N" * n + "I" * (8 - n)), "-" * n + "I" * (8 - n)
            )
            self.assertEqual(self.step("N" * 8), "N" * 8)
            self.assertEqual(self.step("F" * 8), "F" * 8)
            self.assertEqual(self.step("NIIIIIII"), "NIIIIIII")
            self.assertEqual(self.step("FIIIIIII"), "FIIIIIII")

    def test_mixed_and_veto(self):
        for mask in range(1, 255):
            row = "".join("N" if mask >> r & 1 else "F" for r in range(8))
            self.assertEqual(self.step(row), row.replace("N", "-"))
            self.assertEqual(self.step(row), row)
            self.step("I" * 8)
        for veto in "DXP":
            row = "NNFFFFF" + veto
            self.assertEqual(self.step(row), row)

    def test_overlap(self):
        # Run the production predicates, without importing the GPU scheduler.
        root = Path(__file__).resolve().parents[4] / "python/sglang/srt/managers"
        methods = {}
        for file, cls, wanted in (
            ("scheduler", "Scheduler", {"_yoco_no_decode", "_reqs_finishing_inflight"}),
            ("schedule_batch", "Req", {"next_output_finishes_by_length"}),
        ):
            tree = ast.parse((root / (file + ".py")).read_text())
            owner = next(
                n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls
            )
            for node in owner.body:
                if isinstance(node, ast.FunctionDef) and node.name in wanted:
                    exec(  # noqa: S102 - selected repository methods only
                        "from __future__ import annotations\n" + ast.unparse(node),
                        methods,
                    )
        scheduler = type("SchedulerStub", (), methods)()
        scheduler.enable_skip_finishing_decode = True
        req = type("ReqStub", (), methods)()
        req.output_ids = []
        req.sampling_params = SimpleNamespace(max_new_tokens=1)
        req.inflight_steps = 1
        req.beam_group = None
        batch = SimpleNamespace(
            reqs=[req], is_empty=lambda: False, is_prefill_only=False
        )
        self.assertTrue(scheduler._yoco_no_decode(batch))
        for phase in self.phases:
            phase.log_interval = 100
        self.assertEqual(
            self.step("FFFFNNNN", scheduler._yoco_no_decode(batch)), "FFFF----"
        )
        self.assertEqual(self.step("NNNNNNNN"), "NNNNNNNN")
        self.assertEqual(self.phases[4].stats["retiring"], 1)
        self.assertEqual(self.phases[4].stats["hold_skew"], 1)
        req.inflight_steps = 0
        self.assertFalse(scheduler._yoco_no_decode(batch))
        self.assertEqual(self.step("FFFFNNNN", False), "FFFFNNNN")
        self.assertEqual(self.phases[4].stats["busy"], 1)
        req.inflight_steps = 1
        req.beam_group = object()
        self.assertFalse(scheduler._yoco_no_decode(batch))
        req.beam_group = None
        req.sampling_params.max_new_tokens = 2
        self.assertFalse(scheduler._yoco_no_decode(batch))
        req.output_ids = [1]
        self.assertTrue(scheduler._yoco_no_decode(batch))
        batch.reqs.append(SimpleNamespace(inflight_steps=0))
        self.assertFalse(scheduler._yoco_no_decode(batch))
        batch.reqs.pop()
        scheduler.enable_skip_finishing_decode = False
        self.assertFalse(scheduler._yoco_no_decode(batch))

    def test_multi_tick_and_idle(self):
        self.assertEqual(self.step("FFFNNIII"), "FFF--III")
        self.assertEqual(self.step("FFFNNNNI"), "FFFNNNNI")
        self.assertEqual(self.step("IIIFFFFI"), "IIIFFFFI")
        self.assertEqual(self.step("NNNIIIII"), "NNNIIIII")
        self.assertEqual(self.step("FFFIIIII"), "FFFIIIII")

    def test_cancel_and_reentry(self):
        self.assertEqual(self.step("NNNFFFFF"), "---FFFFF")
        self.assertEqual(self.step("IIINNNNN"), "IIINNNNN")
        self.assertEqual(self.step("FFFNNNNN"), "FFF-----")


if __name__ == "__main__":
    unittest.main()
