"""CPU regressions for the PPU MegaMHC per-token FP8 / MXFP4 direct-write path.

The production functions are executed through an AST-isolated namespace so the
data-flow guards (capability probe, gate predicate, SymmBuffer direct write and
the ``mega_moe_pre_dispatch`` fallback) are checked without a PPU or DeepGEMM.
Hardware acceptance stays in test/registered/ppu/.
"""

import ast
import runpy
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import NamedTuple, Optional
from unittest.mock import Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")

SRC = Path(__file__).resolve().parents[4] / "python/sglang"
MHC_MEGA = SRC / "kernels/ops/layernorm/mhc_mega.py"
MEGA_GATE = SRC / "srt/layers/moe/mega_gate.py"
MEGA_MOE = SRC / "srt/layers/moe/mega_moe.py"

ENV_NS = runpy.run_path(str(SRC / "srt/environ.py"))
MEGA_MOE_INPUT_TAG = "_mega_moe_input_in_buffer"


def load_definitions(path, names, namespace):
    nodes = [
        n
        for n in ast.parse(path.read_text(encoding="utf-8")).body
        if getattr(n, "name", None) in names
    ]
    assert {n.name for n in nodes} == set(names)
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            *nodes,
        ],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace


class Tensor:
    """Shape/dtype view; slicing produces the same kind of fake."""

    def __init__(self, shape, dtype="bf16", device="cuda:0", contiguous=True):
        self.shape, self.dtype, self.device = tuple(shape), dtype, device
        self.is_cuda = device.startswith("cuda")
        self.ndim = len(shape)
        self.contiguous_flag = contiguous

    def is_contiguous(self):
        return self.contiguous_flag

    def contiguous(self):
        return self

    def to(self, dtype):
        return Tensor(self.shape, dtype, self.device)

    def new_empty(self, shape, dtype=None, device=None):
        return Tensor(shape, dtype or self.dtype, device or self.device)

    def __getitem__(self, index):
        if not isinstance(index, tuple):
            index = (index,)
        out = []
        for dim, selection in enumerate(index):
            if isinstance(selection, slice):
                start, stop, step = selection.indices(self.shape[dim])
                out.append(len(range(start, stop, step)))
        out.extend(self.shape[len(index) :])
        return Tensor(tuple(out), self.dtype, self.device)


TORCH = SimpleNamespace(
    Tensor=Tensor,
    bfloat16="bf16",
    float32="fp32",
    float8_e4m3fn="fp8",
    uint8="uint8",
    uint16="uint16",
    int64="int64",
    int32="int32",
    empty=lambda shape, **kw: Tensor(shape, kw.get("dtype"), kw.get("device")),
    empty_like=lambda t, **kw: Tensor(t.shape, kw.get("dtype", t.dtype), t.device),
)


class FakeMode:
    def __init__(self, **flags):
        self._idle = flags.get("idle", False)
        self._decode = flags.get("decode", False)
        self._extend = flags.get("extend", False)

    def is_idle(self):
        return self._idle

    def is_decode(self):
        return self._decode

    def is_extend(self):
        return self._extend


def forward_batch(**flags):
    return SimpleNamespace(forward_mode=FakeMode(**flags))


class TestMegaGatePrefillPredicate(CustomTestCase):
    def setUp(self):
        self.ns = {
            "torch": TORCH,
            "envs": ENV_NS["envs"],
            "_is_sail": True,
            "_FALLBACK_MSG": "",
            "print_info_once": lambda *args: None,
            "get_forward": lambda: SimpleNamespace(sp_active=False),
        }
        load_definitions(MEGA_GATE, ["should_use_mega_gate"], self.ns)
        self.moe = SimpleNamespace(mega_gate_supported=True)
        self.env = ENV_NS["envs"].SGLANG_OPT_DEEPGEMM_MEGA_GATE

    def test_prefill_decode_verify_mixed_are_all_admitted(self):
        with self.env.override(True):
            for flags, rows, expected in (
                ({"decode": True}, 64, True),
                ({"extend": True}, 4096, True),
                ({"extend": True}, 16384, True),
                ({"extend": True}, 0, False),
                ({"extend": True}, 16385, False),
                ({"idle": True}, 1, False),
                ({}, 1, False),
            ):
                with self.subTest(flags=flags, rows=rows):
                    self.assertEqual(
                        self.ns["should_use_mega_gate"](
                            self.moe, Tensor((rows, 5120)), forward_batch(**flags)
                        ),
                        expected,
                    )

    def test_deepgemm_row_limit_caps_configured_capacity(self):
        gate = ENV_NS["envs"]
        max_rows = 1 << 20
        with (
            self.env.override(True),
            gate.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                max_rows + 1
            ),
        ):
            for rows, expected in ((max_rows, True), (max_rows + 1, False)):
                with self.subTest(rows=rows):
                    self.assertEqual(
                        self.ns["should_use_mega_gate"](
                            self.moe, Tensor((rows, 5120)), forward_batch(extend=True)
                        ),
                        expected,
                    )

    def test_gate_gate_off_sp_and_capability_close_the_path(self):
        with self.env.override(False):
            self.assertFalse(
                self.ns["should_use_mega_gate"](
                    self.moe, Tensor((64, 5120)), forward_batch(decode=True)
                )
            )
        with self.env.override(True):
            self.assertFalse(
                self.ns["should_use_mega_gate"](
                    SimpleNamespace(mega_gate_supported=False),
                    Tensor((64, 5120)),
                    forward_batch(decode=True),
                )
            )
            self.ns["get_forward"] = lambda: SimpleNamespace(sp_active=True)
            self.assertFalse(
                self.ns["should_use_mega_gate"](
                    self.moe, Tensor((64, 5120)), forward_batch(decode=True)
                )
            )


class BufFake:
    def __init__(self, capacity=16, hidden=5120, ranks=2, topk=8):
        self.num_max_tokens_per_rank = capacity
        self.num_topk = topk
        self.hidden = hidden
        self.intermediate_hidden = 2304
        self.mma_type = "fp4xfp4"
        self.x = Tensor((capacity, hidden // 2), "uint8")
        self.x_sf = Tensor((2, ranks, capacity, hidden // 64), "uint16")
        self.topk_idx = Tensor((capacity, topk), "int64")
        self.topk_weights = Tensor((capacity, topk), "fp32")
        self.group = SimpleNamespace(size=lambda: ranks)


def runtime_context_stub():
    runtime = ModuleType("sglang.srt.runtime_context")
    runtime.get_parallel = lambda: SimpleNamespace()
    srt = sys.modules.get("sglang.srt")
    if srt is None:
        srt = ModuleType("sglang.srt")
        srt.__path__ = [str(SRC / "srt")]
    return {"sglang.srt": srt, runtime.__name__: runtime}


def mega_moe_namespace():
    ns = {
        "torch": TORCH,
        "envs": ENV_NS["envs"],
        "NamedTuple": NamedTuple,
        "Optional": Optional,
        "MEGA_MOE_INPUT_TAG": MEGA_MOE_INPUT_TAG,
        "PPU_MHC_ROUTED_MXFP4_TAG": "_ppu_mhc_routed_mxfp4",
        "envs": ENV_NS["envs"],
        "_is_sail": True,
        "_device_sm": 89,
        "SM80_INT8_MMA_TYPE": "int8",
        "logger": SimpleNamespace(warning=lambda *args: None),
        "should_use_mega_gate": lambda *args: True,
        "_mega_moe_mma_type": lambda experts: "mxf4xmxf4",
        "is_mega_moe_experts_ready": lambda experts: True,
        "get_moe_a2a_backend": lambda: SimpleNamespace(is_megamoe=lambda: True),
        "get_parallel": lambda: SimpleNamespace(attn_tp_size=1),
        "_mega_moe_global_tokens_hint": lambda buf: None,
        "_configure_mega_moe_deep_gemm_num_sms": lambda deep_gemm: nullcontext(),
        "_ppu_mega_moe_mma_type": lambda mma_type: (
            "fp4xfp4" if mma_type == "mxf4xmxf4" else mma_type
        ),
        "run_sm90_mega_routed": Mock(),
    }
    load_definitions(
        MEGA_MOE,
        [
            "MegaMoeInput",
            "MegaMoeFp4Input",
            "_mega_moe_input_in_buffer",
            "mega_moe_input_target",
            "_run_mega_routed",
            "run_mega_routed_experts",
        ],
        ns,
    )
    ns["_mega_moe_buffer"] = lambda moe: moe.buf
    return ns


class TestMegaMoeDirectWrite(CustomTestCase):
    def setUp(self):
        self.ns = mega_moe_namespace()
        flag = self.ns["envs"].SGLANG_OPT_DSV41_MEGA_MHC_ROUTED_MXFP4
        enabled = flag.override(True)
        enabled.__enter__()
        self.addCleanup(enabled.__exit__, None, None, None)
        self.buf = BufFake()
        self.moe = SimpleNamespace(
            buf=self.buf,
            experts=SimpleNamespace(
                _mega_moe_nvfp4=False,
                mega_l1_weights=("l1", "l1_sf"),
                mega_l2_weights=("l2", "l2_sf"),
            ),
            mega_shared_l1_weights=None,
            mega_shared_l2_weights=None,
            config=SimpleNamespace(
                hidden_size=5120,
                moe_intermediate_size=2304,
                num_experts_per_tok=8,
            ),
            num_fused_shared_experts=0,
            routed_scaling_factor=1.0,
            routed_scaling_factor_fused_in_topk=False,
        )
        self.moe.experts.moe_runner_config = SimpleNamespace(swiglu_limit=None)

    def _target(self, rows=8, capabilities=True, capacity=16, tag=None):
        mhc = ModuleType("sglang.kernels.ops.layernorm.mhc_mega")
        mhc.mega_mhc_capabilities = lambda: (
            capabilities,
            capabilities,
        )
        hidden = Tensor((rows, 5120))
        if tag is not None:
            setattr(hidden, MEGA_MOE_INPUT_TAG, tag)
        self.buf.num_max_tokens_per_rank = capacity
        with patch.dict(sys.modules, {mhc.__name__: mhc}):
            return self.ns["mega_moe_input_target"](
                self.moe, hidden, forward_batch(decode=True)
            )

    def test_target_writes_routed_mxfp4_into_the_symm_buffer(self):
        target = self._target(rows=8)
        self.assertIsNotNone(target)
        self.assertEqual(target.y_fp4.shape, (8, 2560))
        self.assertEqual(target.y_fp4_sf.shape, (8, 80))
        self.assertIs(target.buf, self.buf)
        rows = Tensor((8, 5120))
        target.mark(rows)
        self.assertEqual(getattr(rows, MEGA_MOE_INPUT_TAG), (self.buf, 8))
        self.assertTrue(self.ns["_mega_moe_input_in_buffer"](rows, self.buf, 8))
        self.assertFalse(self.ns["_mega_moe_input_in_buffer"](rows, self.buf, 4))
        self.assertFalse(self.ns["_mega_moe_input_in_buffer"](rows, object(), 8))

    def test_target_declines_old_wheel_empty_rank_and_oversize(self):
        self.assertIsNone(self._target(rows=8, capabilities=False))
        self.assertIsNone(self._target(rows=0))
        self.assertIsNone(self._target(rows=32, capacity=16))

    def test_target_rejects_foreign_backend_before_probing_mma(self):
        probe = Mock()
        self.ns["_mega_moe_mma_type"] = probe
        self.ns["get_moe_a2a_backend"] = lambda: SimpleNamespace(
            is_megamoe=lambda: False
        )
        # Packed-only experts expose no w13_weight, so any probe would raise.
        self.moe.experts = SimpleNamespace()
        target = self.ns["mega_moe_input_target"](
            self.moe, Tensor((8, 5120)), forward_batch(decode=True)
        )
        self.assertIsNone(target)
        probe.assert_not_called()

    def test_target_rejects_unprepared_experts_before_probing_mma(self):
        probe = Mock()
        self.ns["_mega_moe_mma_type"] = probe
        self.ns["is_mega_moe_experts_ready"] = lambda experts: False
        self.moe.experts = SimpleNamespace()
        target = self.ns["mega_moe_input_target"](
            self.moe, Tensor((8, 5120)), forward_batch(decode=True)
        )
        self.assertIsNone(target)
        probe.assert_not_called()

    def test_target_declines_attention_tp_gt_one(self):
        self.ns["get_parallel"] = lambda: SimpleNamespace(attn_tp_size=2)
        self.assertIsNone(self._target(rows=8))

    def test_target_obeys_routed_mxfp4_switch(self):
        flag = self.ns["envs"].SGLANG_OPT_DSV41_MEGA_MHC_ROUTED_MXFP4
        with flag.override(False):
            self.assertIsNone(self._target(rows=8))
        with flag.override(True):
            self.assertIsNotNone(self._target(rows=8))

    def test_target_accepts_attention_tp_one(self):
        self.ns["get_parallel"] = lambda: SimpleNamespace(attn_tp_size=1)
        self.assertIsNotNone(self._target(rows=8))

    def test_gate_buf_follows_the_routed_activation_tag(self):
        run_gate = Mock(
            side_effect=lambda moe, hidden, ids, gate_buf, batch: SimpleNamespace(
                in_buffer=gate_buf is not None,
                topk_ids=None,
                topk_weights=None,
                routed_scaling_factor=1.0,
            )
        )
        self.ns["run_mega_gate"] = run_gate
        self.ns["run_mega_routed_experts"] = Mock(return_value="y")
        deep_gemm = ModuleType("deep_gemm")
        tagged = Tensor((8, 5120))
        setattr(tagged, MEGA_MOE_INPUT_TAG, (self.buf, 8))
        untagged = Tensor((8, 5120))
        for hidden, expected_buf in ((tagged, self.buf), (untagged, None)):
            run_gate.reset_mock()
            with patch.dict(sys.modules, {"deep_gemm": deep_gemm}):
                self.ns["_run_mega_routed"](
                    self.moe, hidden, forward_batch(decode=True), None, 8
                )
            self.assertIs(run_gate.call_args.args[3], expected_buf)
            kwargs = self.ns["run_mega_routed_experts"].call_args.kwargs
            self.assertEqual(kwargs["routing_in_buffer"], expected_buf is not None)

    def _experts_call(self, *, routing_in_buffer, tagged, num_tokens=8):
        deep_gemm = ModuleType("deep_gemm")
        deep_gemm.mega_moe_pre_dispatch = Mock()
        deep_gemm.fp4_fp4_mega_moe = Mock()
        hidden = Tensor((num_tokens, 5120))
        if tagged:
            setattr(hidden, MEGA_MOE_INPUT_TAG, (self.buf, num_tokens))
        topk_ids = Tensor((num_tokens, 8), "int64")
        topk_weights = Tensor((num_tokens, 8), "fp32")
        modules = {"deep_gemm": deep_gemm, **runtime_context_stub()}
        with patch.dict(sys.modules, modules):
            self.ns["run_mega_routed_experts"](
                self.moe.experts,
                hidden,
                topk_ids,
                topk_weights,
                hidden_size=5120,
                intermediate_size=2304,
                top_k=8,
                num_tokens=num_tokens,
                routed_scaling_factor=1.0,
                routing_in_buffer=routing_in_buffer,
                buf=self.buf,
            )
        return deep_gemm

    def test_both_hits_skip_pre_dispatch_and_call_the_kernel_once(self):
        deep_gemm = self._experts_call(routing_in_buffer=True, tagged=True)
        deep_gemm.mega_moe_pre_dispatch.assert_not_called()
        deep_gemm.fp4_fp4_mega_moe.assert_called_once()
        kwargs = deep_gemm.fp4_fp4_mega_moe.call_args.kwargs
        self.assertEqual(kwargs["recipe"], (1, 1, 32))
        self.assertIs(deep_gemm.fp4_fp4_mega_moe.call_args.args[3], self.buf)

    def test_fallback_runs_pre_dispatch_exactly_once_and_still_calls_the_kernel(self):
        deep_gemm = self._experts_call(routing_in_buffer=False, tagged=False)
        deep_gemm.mega_moe_pre_dispatch.assert_called_once()
        pre = deep_gemm.mega_moe_pre_dispatch.call_args.kwargs
        self.assertEqual(pre["mma_type"], "fp4xfp4")
        self.assertEqual(pre["group_size"], 32)
        deep_gemm.fp4_fp4_mega_moe.assert_called_once()

    def test_routing_in_buffer_without_activation_is_rejected(self):
        with self.assertRaises(AssertionError):
            self._experts_call(routing_in_buffer=True, tagged=False)

    def test_empty_rank_still_participates_in_the_ep_collective(self):
        deep_gemm = self._experts_call(
            routing_in_buffer=False, tagged=False, num_tokens=0
        )
        deep_gemm.mega_moe_pre_dispatch.assert_called_once()
        deep_gemm.fp4_fp4_mega_moe.assert_called_once()


if __name__ == "__main__":
    unittest.main()
