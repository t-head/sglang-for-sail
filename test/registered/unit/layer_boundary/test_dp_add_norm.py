"""DpAddNormFusion hands a finalize only from an FFN output already complete on
this rank's rows; a sum or a scatter back to local rows stays with the exit."""

from types import SimpleNamespace

from sglang.srt.layers.layer_boundary.fusions.dp_add_norm import DpAddNormFusion
from sglang.srt.layers.layer_boundary.layout import SumGroup
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _plan(group=None, returns_over_dp=False, terminal=False):
    steps = SimpleNamespace(
        output=SimpleNamespace(group=group), returns_over_dp=returns_over_dp
    )
    return SimpleNamespace(terminal=terminal, path_for=lambda fb: steps)


def _batch(mode=ForwardMode.DECODE):
    return SimpleNamespace(forward_mode=mode, can_run_tbo=False)


class TestDpAddNormDeferral(CustomTestCase):
    def setUp(self):
        self.fusion = DpAddNormFusion(hidden_size=6144)
        self.fusion.supported = True

    def test_complete_local_output_hands_off(self):
        self.assertTrue(self.fusion.can_defer_finalize(_plan(), _batch()))
        self.assertTrue(
            self.fusion.can_defer_finalize(_plan(), _batch(ForwardMode.TARGET_VERIFY))
        )

    def test_owed_sum_or_dp_scatter_stays_with_the_exit(self):
        for plan in (_plan(group=SumGroup.TP), _plan(returns_over_dp=True)):
            self.assertFalse(self.fusion.can_defer_finalize(plan, _batch()))

    def test_prefill_and_terminal_do_not_hand_off(self):
        self.assertFalse(
            self.fusion.can_defer_finalize(_plan(), _batch(ForwardMode.EXTEND))
        )
        self.assertFalse(self.fusion.can_defer_finalize(_plan(terminal=True), _batch()))


if __name__ == "__main__":
    import unittest

    unittest.main()
