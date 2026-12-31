"""CPU checks for the stream dependencies of the opt-in Verify schedule."""

import ast
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


@pytest.fixture
def schedule():
    source = (
        Path(__file__).resolve().parents[5] / "python/sglang/srt/layers/moe/mega_moe.py"
    )
    tree = ast.parse(source.read_text())
    selected = {
        "_should_start_shared_gate_up_first",
        "forward_mega_moe",
    }
    # Reuse the actual dispatch without importing GPU operators on CPU CI.
    module = ast.Module(
        body=[
            *ast.parse("from __future__ import annotations").body,
            *(
                node
                for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name in selected
            ),
        ],
        type_ignores=[],
    )
    stages = []

    class Stream:
        def __init__(self, name):
            self.name = name

        def wait_stream(self, other):
            stages.append((self.name, "wait_stream", other.name))

        def wait_event(self, event):
            assert event.recorded
            stages.append((self.name, "wait_event"))

    class Event:
        recorded = False

        def record(self):
            self.recorded = True
            stages.append(("main", "record_after_gate_up"))

    class Routed:
        def add_(self, shared):
            assert shared == "shared"
            stages.append(("main", "add"))

    def launch_shared(hidden, gate_up_done=None):
        stages.append(("main", "gate_up"))
        if gate_up_done is not None:
            gate_up_done.record()
        stages.append(("main", "swiglu_down"))
        return "shared"

    def launch_routed(*args, **kwargs):
        stages.append(("routed", "gate_l1_l2"))
        return Routed()

    options = SimpleNamespace(
        enabled=True, capture=True, mega_gate=True, shared_fp8=True, mma="mxf4xmxf4"
    )
    main, routed = Stream("main"), Stream("routed")
    scope = {
        "torch": SimpleNamespace(
            cuda=SimpleNamespace(
                Event=Event,
                current_stream=lambda: main,
                stream=lambda stream: nullcontext(),
            )
        ),
        "_is_sail": True,
        "_device_sm": 89,
        "_use_amd_flydsl_mega_moe": lambda: False,
        "get_is_capture_mode": lambda: options.capture,
        "mega_moe_mma_type": lambda experts: options.mma,
        "_mega_moe_mma_type": lambda experts: options.mma,
        "SM80_INT8_MMA_TYPE": "s8xs8",
        "should_use_mega_gate": lambda *args: options.mega_gate,
        "envs": SimpleNamespace(
            SGLANG_EXPERIMENT_PPU_VERIFY_SHARED_GATE_UP_FIRST=SimpleNamespace(
                get=lambda: options.enabled
            )
        ),
        "nullcontext": nullcontext,
        "_run_mega_routed": launch_routed,
        "_record_mega_moe_recv_counts": lambda moe: nullcontext(),
    }
    exec(compile(module, str(source), "exec"), scope)

    forward_batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_target_verify=lambda: True),
        spec_algorithm=SimpleNamespace(is_dspark=lambda: True),
        batch_size=256,
    )
    moe = SimpleNamespace(
        mega_shared_l1_weights=None,
        num_fused_shared_experts=0,
        alt_stream=routed,
        experts=object(),
        topk=SimpleNamespace(is_draft=False),
        shared_experts=SimpleNamespace(),
        accepts_ppu_mhc_shared_fp8_input=lambda: options.shared_fp8,
        _forward_shared_experts=launch_shared,
    )
    hidden = SimpleNamespace(shape=(1024, 5120))
    return SimpleNamespace(
        run=lambda: scope["forward_mega_moe"](moe, hidden, forward_batch),
        options=options,
        scope=scope,
        stages=stages,
        moe=moe,
        batch=forward_batch,
        hidden=hidden,
    )


@pytest.mark.parametrize("batch", [8, 16, 32, 64, 128, 256])
def test_shared_gate_up_forks_early_and_joins_before_add(schedule, batch):
    schedule.hidden.shape = (4 * batch, 5120)
    schedule.batch.batch_size = batch
    schedule.run()
    assert schedule.stages == [
        ("main", "gate_up"),
        ("main", "record_after_gate_up"),
        ("main", "swiglu_down"),
        ("routed", "wait_event"),
        ("routed", "gate_l1_l2"),
        ("main", "wait_stream", "routed"),
        ("main", "add"),
    ]


@pytest.mark.parametrize(
    "scenario",
    [
        "disabled",
        "prefill",
        "draft",
        "not_dspark",
        "regular_router",
        "unquantized_shared",
        "other_platform",
        "eager",
    ],
)
def test_ineligible_shapes_keep_existing_dependencies(schedule, scenario):
    if scenario == "disabled":
        schedule.options.enabled = False
    elif scenario == "prefill":
        schedule.batch.forward_mode.is_target_verify = lambda: False
    elif scenario == "draft":
        schedule.moe.topk.is_draft = True
    elif scenario == "not_dspark":
        schedule.batch.spec_algorithm.is_dspark = lambda: False
    elif scenario == "regular_router":
        schedule.options.mega_gate = False
    elif scenario == "unquantized_shared":
        schedule.options.shared_fp8 = False
    elif scenario == "other_platform":
        schedule.scope["_is_sail"] = False
    elif scenario == "eager":
        schedule.options.capture = False
    schedule.run()
    if scenario == "eager":
        assert schedule.stages == [
            ("main", "gate_up"),
            ("main", "swiglu_down"),
            ("routed", "gate_l1_l2"),
            ("main", "add"),
        ]
    else:
        assert schedule.stages == [
            ("routed", "wait_stream", "main"),
            ("main", "gate_up"),
            ("main", "swiglu_down"),
            ("routed", "gate_l1_l2"),
            ("main", "wait_stream", "routed"),
            ("main", "add"),
        ]
