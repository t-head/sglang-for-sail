"""CPU checks for the platform guards of the multimem symmetric-memory all-gather.

SAIL/PPU and gfx950 have no multicast, so ``MultimemAllGatherer`` must never
lazily build the symm-mem state on them (the rendezvous collective would hang
TP>1 warmup). The gatherer must resolve to the NCCL fallback path instead.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from sglang.srt.distributed.device_communicators import triton_symm_mem_ag
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestMultimemAllGathererPlatformGuards(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(
            patch.object(
                triton_symm_mem_ag,
                "get_platform",
                return_value=SimpleNamespace(is_cuda=True),
            )
        )

    def _make(self, enabled: bool = True):
        return triton_symm_mem_ag.MultimemAllGatherer(
            max_tokens=128, enabled=enabled, skip_entry_sync=True
        )

    def test_sail_disables_multimem(self):
        with patch.object(triton_symm_mem_ag, "is_sail", return_value=True):
            gatherer = self._make(enabled=True)
        self.assertIsNone(gatherer._state)

    def test_sail_disabled_even_when_enabled(self):
        # enabled=True plus SAIL must still short-circuit to the NCCL path.
        with patch.object(triton_symm_mem_ag, "is_sail", return_value=True):
            gatherer = self._make(enabled=True)
        self.assertIsNone(gatherer._state)

    def test_gfx95_disables_multimem(self):
        with (
            patch.object(triton_symm_mem_ag, "is_sail", return_value=False),
            patch.object(triton_symm_mem_ag, "is_gfx95_supported", return_value=True),
        ):
            gatherer = self._make(enabled=True)
        self.assertIsNone(gatherer._state)

    def test_unsupported_platform_stays_disabled(self):
        with (
            patch.object(triton_symm_mem_ag, "is_sail", return_value=True),
            patch.object(triton_symm_mem_ag, "is_gfx95_supported", return_value=True),
        ):
            gatherer = self._make(enabled=True)
        self.assertIsNone(gatherer._state)

    def test_supported_platform_initializes_lazy_state(self):
        tp_group = SimpleNamespace(world_size=1, cpu_group=None)
        with (
            patch.object(triton_symm_mem_ag, "is_sail", return_value=False),
            patch.object(triton_symm_mem_ag, "is_gfx95_supported", return_value=False),
            get_parallel().override(nnodes=1, tp_group=tp_group),
        ):
            gatherer = self._make(enabled=True)
        self.assertIs(gatherer._state, triton_symm_mem_ag.MultimemAllGatherer._UNINIT)

    def test_enabled_false_disables_even_on_supported_platform(self):
        with (
            patch.object(triton_symm_mem_ag, "is_sail", return_value=False),
            patch.object(triton_symm_mem_ag, "is_gfx95_supported", return_value=False),
        ):
            gatherer = self._make(enabled=False)
        self.assertIsNone(gatherer._state)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
