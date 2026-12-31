"""Host geometry checks for bounded replay of a chunked prompt."""

import ast
from pathlib import Path
from typing import Optional

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


@pytest.fixture
def tail_helpers():
    path = (
        Path(__file__).resolve().parents[4]
        / "python/sglang/kernels/ops/attention/dsv4/attn_metadata_kernels.py"
    )
    tree = ast.parse(path.read_text())
    names = {
        "late_layer_tail_lens",
        "late_layer_tail_layout",
        "_whole_extend_tail_layout",
    }
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    namespace = {
        "Optional": Optional,
        "torch": torch,
        "async_h2d_tensor": lambda tensor, device: tensor.to(device),
    }
    exec(compile(tree, str(path), "exec"), namespace)  # noqa: S102
    return namespace


@pytest.mark.parametrize(
    "remaining,expected,floor",
    [
        (2048, 1, 126848),
        (128, 1, 126848),
        (127, 1, 126975),
        (64, 64, 126912),
        (0, 128, 126848),
    ],
)
def test_chunk_tail(tail_helpers, remaining, expected, floor):
    rows, lens, floors = tail_helpers["late_layer_tail_layout"](
        extend_lens_cpu=[2048],
        seq_lens_cpu=[126976],
        tail_len=128,
        device=torch.device("cpu"),
        remaining_lens_cpu=[remaining],
    )
    assert lens == [expected]
    assert rows.tolist() == list(range(2048 - expected, 2048))
    assert floors.tolist() == [floor] * expected


def test_mixed_requests_and_full_reader(tail_helpers):
    rows, lens, floors = tail_helpers["late_layer_tail_layout"](
        extend_lens_cpu=[2048, 7, 4],
        seq_lens_cpu=[126976, 100, 20],
        tail_len=128,
        device=torch.device("cpu"),
        whole_extend=[False, False, True],
        remaining_lens_cpu=[2048, 124, 800],
    )
    assert lens == [1, 4, 4]
    assert rows.tolist() == [2047, 2051, 2052, 2053, 2054, 2055, 2056, 2057, 2058]
    assert floors.tolist() == [126848] + [96] * 4 + [0] * 4
    assert tail_helpers["late_layer_tail_lens"]([0, 2048], 128, None, [0, 2048]) == [
        0,
        1,
    ]


def test_remaining_policy_guards():
    from types import SimpleNamespace

    path = (
        Path(__file__).resolve().parents[4]
        / "python/sglang/srt/layers/attention/deepseek_v4_backend.py"
    )
    tree = ast.parse(path.read_text())
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "late_layer_chunk_remaining"
    ]
    mode = SimpleNamespace(EXTEND="extend")
    group = SimpleNamespace(device_group=SimpleNamespace(size=lambda: 8))
    parallel = SimpleNamespace(
        attn_cp_size=1, attn_dp_size=8, attn_tp_size=1, moe_ep_group=group
    )
    namespace = {
        "ForwardBatch": object,
        "ForwardMode": mode,
        "Optional": Optional,
        "List": list,
        "_is_sail": True,
        "get_parallel": lambda: parallel,
    }
    exec(compile(tree, str(path), "exec"), namespace)  # noqa: S102
    policy = namespace["late_layer_chunk_remaining"]
    batch = SimpleNamespace(
        forward_mode=mode.EXTEND,
        _original_forward_mode=None,
        can_run_dp_prefill_cuda_graph=False,
        orig_seq_lens_cpu=[129024, 128, 128],
        seq_lens_cpu=torch.tensor([126976, 127, 128]),
        extend_seq_lens_cpu=[2048, 100, 128],
    )
    assert policy(batch) == [2048, 1, 0]
    batch.can_run_dp_prefill_cuda_graph = True
    assert policy(batch) is None
    batch.can_run_dp_prefill_cuda_graph = False
    parallel.attn_cp_size = 4
    assert policy(batch) is None
    parallel.attn_cp_size = 1
    batch.orig_seq_lens_cpu = None
    assert policy(batch) is None
