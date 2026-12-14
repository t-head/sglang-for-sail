import ast
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, stage="base-a", runner_config="cpu")

_SRC = Path(__file__).resolve().parents[5] / "python/sglang"


def _load_functions(path, names, namespace):
    namespace.update(torch=torch)
    path = _SRC / path
    nodes = [
        node
        for node in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert {node.name for node in nodes} == set(names)
    tree = ast.Module(
        body=[ast.parse("from __future__ import annotations").body[0], *nodes],
        type_ignores=[],
    )
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace


@pytest.mark.parametrize(
    "has_fused,strided_pages,abort_on_nan,use_fused",
    [
        (True, False, False, True),
        (True, False, True, True),
        (False, False, False, False),
        (True, True, False, False),
    ],
)
def test_release_paged_api_uses_one_fused_or_legacy_wheel_entry(
    has_fused, strided_pages, abort_on_nan, use_fused
):
    scores = torch.empty((2, 16), dtype=torch.bfloat16)
    aligned = torch.empty((2, 512), dtype=torch.bfloat16)[:, :16]
    pages = torch.zeros((2, 4 if strided_pages else 2), dtype=torch.int32)
    if strided_pages:
        pages = pages[:, ::2]
    lengths = torch.tensor([16, 0, 13, 0], dtype=torch.int64)[::2]
    output = torch.empty((2, 4), dtype=torch.int32)
    fused = Mock(return_value=output)
    legacy = Mock(return_value=output)
    align = Mock(return_value=aligned)
    ns = _load_functions(
        "kernels/ops/attention/deep_select.py",
        {
            "topk_page_transform",
            "try_fused_ppu_page_transform",
            "_fused_page_layout_supported",
            "_use_wheel",
        },
        {
            "_wheel_available": lambda: True,
            "_wheel_fused_page_transform": lambda: fused if has_fused else None,
            "_wheel_scores": align,
            "_wheel_page_transform": legacy,
        },
    )
    assert (
        ns["topk_page_transform"](
            scores,
            4,
            page_table=pages,
            page_size=8,
            end=lengths,
            output_idx=output,
            abort_when_nan_found=abort_on_nan,
        )
        is output
    )
    if use_fused:
        legacy.assert_not_called()
        align.assert_called_once_with(scores)
        assert fused.call_count == 1
        args, kwargs = fused.call_args
        assert args[0] is aligned
        assert kwargs["output_idx"] is output
        assert kwargs["abort_when_nan_found"] == abort_on_nan
        assert kwargs["end"].is_contiguous()
        torch.testing.assert_close(kwargs["end"], lengths.to(torch.int32))
    else:
        fused.assert_not_called()
        align.assert_not_called()
        legacy.assert_called_once()


@pytest.mark.parametrize("k", [1025, 2048])
def test_810e_unsupported_bucket_skips_both_wheel_entries(k):
    lookup = Mock()
    fallback = Mock()
    ns = _load_functions(
        "kernels/ops/attention/deep_select.py",
        {"topk_page_transform", "try_fused_ppu_page_transform", "_use_wheel"},
        {
            "_wheel_available": lambda: True,
            "current_arch": lambda: SimpleNamespace(
                is_sm=lambda a, b: (a, b) == (8, 0)
            ),
            "_wheel_fused_page_transform": lookup,
            "is_deep_select_supported": lambda: False,
            "_paged_fp32": fallback,
        },
    )
    scores = torch.empty((1, 2048), dtype=torch.bfloat16)
    pages = torch.zeros((1, 256), dtype=torch.int32)
    assert (
        ns["try_fused_ppu_page_transform"](scores, k, page_table=pages, page_size=8)
        is None
    )
    assert (
        ns["topk_page_transform"](scores, k, page_table=pages, page_size=8)
        is fallback.return_value
    )
    lookup.assert_not_called()
    fallback.assert_called_once()


@pytest.mark.parametrize(
    "wheel_available,opt_in",
    [(True, True), (True, False), (False, True), (False, False)],
)
def test_dsv41_dispatch_prefers_wheel_and_only_opts_into_v2_without_it(
    monkeypatch, wheel_available, opt_in
):
    wheel = SimpleNamespace(
        _wheel_available=lambda: wheel_available,
        topk_page_transform=Mock(),
        topk=Mock(),
    )
    attention = ModuleType("sglang.kernels.ops.attention")
    attention.deep_select = wheel
    monkeypatch.setitem(sys.modules, attention.__name__, attention)
    paged, paged_v2, ragged_v2, sparse, sparse_v2 = (Mock() for _ in range(5))
    common = {
        "is_sail": lambda: True,
        "envs": SimpleNamespace(
            SGLANG_OPT_DSV41_TOPK_V2=SimpleNamespace(get=lambda: opt_in)
        ),
    }
    full = _load_functions(
        "srt/layers/attention/dsv4/indexer.py",
        {"topk_transform_paged_bf16_dsv41"},
        dict(
            common,
            topk_transform_paged_bf16=paged,
            topk_transform_paged_bf16_v2=paged_v2,
        ),
    )
    ragged = _load_functions(
        "srt/layers/attention/dsv4/v41_indexer/scoring.py",
        {"topk_ragged"},
        dict(common, topk_transform_ragged_v2=ragged_v2),
    )
    sparse_table = _load_functions(
        "srt/layers/attention/dsv4/v41_indexer/sparse_table.py",
        {"_run_sparse_topk"},
        dict(
            common,
            deep_select=wheel,
            CANDIDATE_BLOCK_SIZE=8,
            topk_transform_sparse=sparse,
            topk_transform_sparse_bf16_v2=sparse_v2,
        ),
    )
    scores = torch.empty((2, 16), dtype=torch.bfloat16)
    lengths = torch.tensor([16, 11], dtype=torch.int32)
    offsets = torch.tensor([4, 20], dtype=torch.int32)
    blocks = torch.zeros((2, 2), dtype=torch.int32)
    out = torch.empty((2, 4), dtype=torch.int32)
    full["topk_transform_paged_bf16_dsv41"](scores, lengths, blocks, out, 8)
    ragged["topk_ragged"](scores, lengths, out=out, offsets=offsets)
    sparse_table["_run_sparse_topk"](scores, lengths, blocks, out)
    use_v2 = not wheel_available and opt_in
    assert paged_v2.call_count == ragged_v2.call_count == sparse_v2.call_count == use_v2
    assert paged.call_count == wheel.topk.call_count == (not use_v2)
    assert wheel.topk_page_transform.call_count == wheel_available
    assert sparse.call_count == (not wheel_available and not opt_in)
    if not use_v2:
        assert wheel.topk.call_args.kwargs["output_idx_offset"] is offsets


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
