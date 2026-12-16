"""CPU coverage of the PPU MegaMoE launch order, compatibility and recovery."""

import ast
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


def load_helpers():
    src = Path(__file__).resolve().parents[4] / "python/sglang/srt/layers/moe/mega_moe.py"
    tree = ast.parse(src.read_text())
    names = {"_run_prefill_overlap", "_use_prefill_overlap"}
    tree.body = [node for node in tree.body if getattr(node, "name", "") in names]
    scope = {}
    exec(compile(tree, str(src), "exec"), scope)
    return scope


class TestPrefillOverlap(unittest.TestCase):
    def setUp(self):
        self.scope = load_helpers()
        self.dg = Mock()
        self.dg.get_num_sms.return_value = 39
        self.cuda = Mock()
        self.cuda.stream.return_value = nullcontext()
        self.cuda.get_device_properties.return_value.multi_processor_count = 39
        self.env = Mock()
        self.env.SGLANG_ENABLE_MEGAMOE_PREFILL_OVERLAP.get.return_value = True
        self.env.SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS.get.return_value = 0
        self.scope.update(
            torch=SimpleNamespace(cuda=self.cuda),
            _is_sail=True,
            _device_sm=89,
            envs=self.env,
            get_is_capture_mode=lambda: False,
            get_dp_global_num_tokens=lambda: [4096] * 8,
            _mega_moe_mma_type=lambda _: "mxf4xmxf4",
        )
        self.moe = Mock(mega_shared_l1_weights=None, num_fused_shared_experts=0)
        self.moe.config.hidden_size = 5120
        self.moe.config.moe_intermediate_size = 2304
        self.batch = Mock()
        self.batch.forward_mode.is_extend_without_speculative.return_value = True

    def enabled(self):
        ctx = SimpleNamespace(get_parallel=lambda: Mock(attn_cp_size=1, attn_tp_size=1))
        modules = {"deep_gemm": self.dg, "sglang.srt.runtime_context": ctx}
        with patch.dict(sys.modules, modules):
            return self.scope["_use_prefill_overlap"](self.moe, Mock(), self.batch)

    def test_global_counts(self):
        for counts, expected in (
            ([4096] * 8, True),
            ([1024, 2048], True),
            (None, False),
            ([0, 4096], False),
            ([1024] * 8, False),
            ([4096, 4097], False),
        ):
            self.scope["get_dp_global_num_tokens"] = lambda: counts
            self.assertEqual(self.enabled(), expected)

    def test_fallback(self):
        self.env.SGLANG_ENABLE_MEGAMOE_PREFILL_OVERLAP.get.return_value = False
        self.assertFalse(self.enabled())
        self.env.SGLANG_ENABLE_MEGAMOE_PREFILL_OVERLAP.get.return_value = True
        self.batch.forward_mode.is_extend_without_speculative.return_value = False
        self.assertFalse(self.enabled())
        self.batch.forward_mode.is_extend_without_speculative.return_value = True
        self.dg.get_num_sms.return_value = 30
        self.assertFalse(self.enabled())
        self.dg.get_num_sms.return_value = 39
        del self.dg.set_mega_moe_phase_config
        self.assertFalse(self.enabled())

    def test_order_and_recovery(self):
        for fail in (False, True):
            events = []
            self.dg.set_mega_moe_phase_config.side_effect = lambda p, n: events.append((p, n))
            alt = Mock()
            alt.wait_stream.side_effect = lambda _: events.append("fork")
            self.cuda.current_stream().wait_stream.side_effect = lambda _: events.append("join")

            def shared():
                events.append("shared")
                if fail:
                    raise RuntimeError("shared failed")

            with self.assertRaisesRegex(RuntimeError, "shared failed") if fail else nullcontext():
                self.scope["_run_prefill_overlap"](
                    self.dg, lambda: events.append("run"), shared, alt
                )
            self.dg.set_num_sms.assert_not_called()
            expected = [
                (7, 0), "run", "fork", (8, 39), "run", (0, 0), "shared", "join",
            ]
            if not fail:
                expected.extend([(4, 0), "run"])
            self.assertEqual(events, expected + [(0, 0)])


if __name__ == "__main__":
    unittest.main()
