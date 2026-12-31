"""CPU coverage of compact paged SWA slots."""

import ast
from pathlib import Path

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


@pytest.fixture
def helpers():
    root = Path(__file__).resolve().parents[4]
    path = root / "python/sglang/srt/layers/attention/dsv4/sparse_prefill_utils.py"
    tree = ast.parse(path.read_text())
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_compact_paged_swa"
    ]
    namespace = {
        "torch": torch,
        "async_h2d": lambda data, **kwargs: torch.tensor(data, **kwargs),
    }
    exec(compile(tree, str(path), "exec"), namespace)  # noqa: S102
    return namespace


def test_compact_swa(helpers):
    slots = torch.tensor(
        [
            [7, 6, -1, -1],
            [8, 7, 6, -1],
            [9, 8, 7, 6],
            [31, -1, -1, -1],
            [32, 31, -1, -1],
        ],
        dtype=torch.int32,
    )
    valid = slots >= 0
    compact, inverse = helpers["_compact_paged_swa"](
        slots.masked_fill(~valid, 0), valid, [3, 0, 2]
    )
    assert compact.numel() == 11
    assert (inverse[~valid] == -1).all()
    assert torch.equal(compact[inverse[valid].long()], slots[valid])


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
