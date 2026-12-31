"""CPU-only dispatch checks for SAIL prefill shared experts."""

import ast
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


@pytest.fixture(scope="module")
def schedule():
    # Load just the host policy without importing the accelerator backends.
    root = Path(__file__).resolve().parents[5]
    path = root / "python/sglang/srt/layers/moe/mega_moe.py"
    tree = ast.parse(path.read_text())
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_shared_schedule"
    ]
    parallel = Mock(attn_dp_size=8, attn_cp_size=1, attn_tp_size=1)
    parallel.moe_ep_group.device_group.size.return_value = 8
    cuda = Mock()
    cuda.is_current_stream_capturing.return_value = False
    cuda.get_device_properties.return_value.multi_processor_count = 39
    runtime = Mock()
    runtime.features.enable_decoder_swa_bounded_replay = True
    namespace = {
        "_is_sail": True,
        "_device_sm": 89,
        "get_exec": lambda: runtime,
        "get_parallel": lambda: parallel,
        "get_is_capture_mode": lambda: False,
        "is_dsa_enable_prefill_cp": lambda: False,
        "_mega_moe_mma_type": lambda experts: "mxf4xmxf4",
        "_mega_moe_max_num_sms": lambda: None,
        "torch": SimpleNamespace(cuda=cuda),
    }
    exec(compile(tree, str(path), "exec"), namespace)  # noqa: S102
    return namespace["_shared_schedule"]


@pytest.mark.parametrize(
    "counts,front,tail",
    [
        ([0], None, None),
        ([140], "tail", "tail"),
        ([280], "tail", "tail"),
        ([560], "tail", "tail"),
        ([561], "front", "tail"),
        ([1024], "front", "tail"),
        ([2048], "front", "tail"),
        ([4096], "front", None),
        ([4097], None, None),
        ([8192], None, None),
        ([560, 561], "front", "tail"),
        ([2048, 4096], "front", None),
        ([2048, 8192], None, None),
        ([560, 0], None, None),
        ([-1, 561], None, None),
    ],
)
def test_shared_schedule(schedule, monkeypatch, counts, front, tail):
    deep_gemm = Mock()
    deep_gemm.get_num_sms.return_value = 39
    monkeypatch.setitem(sys.modules, "deep_gemm", deep_gemm)
    moe = SimpleNamespace(
        config=SimpleNamespace(
            model_type="deepseek_v41",
            hidden_size=5120,
            kv_source_layer_ids=[1, 3],
            num_hidden_layers=5,
        ),
        experts=object(),
        num_fused_shared_experts=0,
        mega_shared_l1_weights=None,
    )
    batch = Mock(global_num_tokens_cpu=counts * (8 // len(counts)))
    batch.forward_mode.is_extend_or_draft_extend_or_mixed.return_value = True
    moe.layer_id = 3
    assert schedule(moe, batch) == tail
    moe.layer_id = 2
    assert schedule(moe, batch) == front

    fallback = None if front == "front" else front
    deep_gemm.get_num_sms.return_value = 36
    assert schedule(moe, batch) == fallback
    deep_gemm.get_num_sms.return_value = 39
    deep_gemm.set_mega_moe_phase_config = None
    assert schedule(moe, batch) == fallback
