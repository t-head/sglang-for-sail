"""DeepSelect entry points against the torch reference, on the PPU wheel.

``deep_select.topk`` and ``deep_select.topk_page_transform`` are the upstream
DeepSelect API; on PPU their backend is the precompiled wheel instead of the
JIT. These tests pin that replacement: the selection must equal the torch
reference, including the page-table transform, ragged offsets, unaligned row
strides and the fp32 fallback used when no backend exists.

Selection happens in bf16, so the reference is taken on the bf16-rounded
scores; rows hold distinct bf16 values, so the selected sets are unambiguous.
"""

from __future__ import annotations

import pytest
import torch

import sglang.kernels.ops.attention.deep_select as ds
from sglang.srt.hardware_backend.sail.dsv4 import deep_select as sail_ds
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=60, suite="extra-test-1-gpu-ppu")


def _wheel_present() -> bool:
    return ds._wheel_available()


pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and sail_ds.wheel_available()),
    reason="requires the deep_select wheel on a CUDA-compatible device",
)


def _distinct_bf16_rows(
    rows: int, width: int, device: torch.device, seed: int = 0
) -> torch.Tensor:
    # Every finite bf16 bit pattern is a distinct value; sample without
    # replacement so a row has no ties at the top-k boundary.
    bits = torch.arange(1 << 16, dtype=torch.int32, device=device).to(torch.int16)
    values = bits.view(torch.bfloat16)
    values = values[torch.isfinite(values)]
    gen = torch.Generator(device=device).manual_seed(seed)
    picks = torch.stack(
        [
            torch.randperm(values.numel(), generator=gen, device=device)[:width]
            for _ in range(rows)
        ]
    )
    return values[picks]


def _reference_page(scores, seq_lens, page_tables, k, page_size):
    rows = scores.shape[0]
    device = scores.device
    raw = torch.full((rows, k), -1, dtype=torch.int32, device=device)
    for row in range(rows):
        n = int(seq_lens[row])
        if n > 0:
            take = min(k, n)
            raw[row, :take] = torch.topk(
                scores[row, :n], take, sorted=False
            ).indices.to(torch.int32)
    cols = raw.to(torch.int64).clamp_min(0)
    slots = page_tables.gather(1, cols // page_size) * page_size + cols % page_size
    return torch.where(raw >= 0, slots, torch.full_like(slots, -1)).to(torch.int32)


@pytest.mark.parametrize("wheel", [True, False], ids=["deepselect", "jit"])
def test_v900_two_level_replay(monkeypatch: pytest.MonkeyPatch, wheel: bool) -> None:
    if not sail_ds.supports_v900_topk(512, paged=True):
        pytest.skip("requires the V900 paged wheel")
    from deep_select import interface

    from sglang.kernels.ops.attention.dsv4 import candidate_blocks, topk

    if not wheel:
        monkeypatch.setattr(sail_ds, "wheel_available", lambda: False)
    monkeypatch.delenv("SGLANG_OPT_USE_TOPK_V2", raising=False)
    calls = []

    def track(name):
        original = getattr(interface, name)

        def wrapped(scores, k, **kwargs):
            calls.append((name, k))
            return original(scores, k, **kwargs)

        monkeypatch.setattr(interface, name, wrapped)

    track("topk")
    track("topk_page_transform")
    from sglang.kernels.ops.attention.dsv4.candidate_table import sort_candidate_blocks

    device = torch.device("cuda")
    # 4097 possible blocks, with only the prefix live in each row.
    scores = _distinct_bf16_rows(6, 32776, device)
    scores[-1, ::8] = torch.inf
    lens = torch.tensor(
        [0, 341, 16384, 16385, 32775, 16385], dtype=torch.int32, device=device
    )
    table = torch.stack(
        [torch.randperm(257, dtype=torch.int32, device=device) for _ in range(6)]
    )
    storage = torch.full((6, 520), -7, device=device, dtype=torch.int32)
    out = storage[:, :512]
    offsets = torch.arange(8, device=device)

    def run():
        counts, valid = candidate_blocks.candidate_row_lens(lens, 2048)
        ids = candidate_blocks.amax_topk_blocks(scores, lens, counts, 2048)
        blocks = ids.clone()
        pages = sort_candidate_blocks(blocks, lens, table, 128)
        # Gather the same logical positions as the sparse consumer. Mask
        # unused entries before using INT32_MAX as an address.
        safe = torch.where(blocks < counts[:, None], blocks, 0).long()
        cols = (safe[:, :, None] * 8 + offsets).flatten(1)
        sparse = scores.gather(1, cols)
        topk.topk_transform_sparse(sparse, valid, pages, out)
        return ids, blocks, pages, valid

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    expected_calls = [("topk", 2048), ("topk_page_transform", 512)]
    if not wheel:
        expected_calls = []
    assert calls == expected_calls
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        result = run()
    assert calls == expected_calls * 2
    host = scores.cpu().float()
    for _ in range(2):
        graph.replay()
        ids, blocks, pages, valid = (x.cpu() for x in result)
        for row, length in enumerate(lens.tolist()):
            n = (length + 7) // 8
            take = min(n, 2048)
            selected = ids[row, :take].long().sort().values
            assert selected.unique().numel() == take
            assert ((selected >= 0) & (selected < n)).all()
            assert (ids[row, take:] == -1).all()
            if n:
                assert selected[-1] == n - 1
                keys = host[row].view(-1, 8)[:n].amax(-1)
                keys[-1] = torch.inf
                assert torch.equal(
                    keys[selected].sort(descending=True).values, keys.topk(take).values
                )
            mapping = table[row].cpu().long()
            expected_pages = mapping[selected // 16] * 16 + selected % 16
            assert torch.equal(blocks[row, :take], selected)
            assert torch.equal(pages[row, :take], expected_pages)
            for buf in (blocks, pages):
                assert (buf[row, take:] == torch.iinfo(torch.int32).max).all()
            tokens = (selected[:, None] * 8 + torch.arange(8)).flatten()
            tokens = tokens[tokens < length]
            assert valid[row] == len(tokens)
            slots = mapping[tokens // 128] * 128 + tokens % 128
            k = min(512, len(tokens))
            chosen = out[row, :k].cpu().long()
            assert chosen.unique().numel() == k
            assert torch.isin(chosen, slots).all()
            logical = mapping.argsort()[chosen // 128] * 128 + chosen % 128
            assert torch.equal(
                host[row, logical].sort(descending=True).values,
                host[row, tokens].topk(k).values,
            )
            assert (out[row, k:] == -1).all()
        assert (storage[:, 512:] == -7).all()
        lens[:-1].copy_(lens[:-1].roll(1))
        table.copy_(table.roll(1, 0))

    def fused():
        return candidate_blocks.select_decode_blocks(scores, lens, 2048, table, 128)

    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fused()
    torch.cuda.current_stream().wait_stream(stream)
    fused_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(fused_graph, stream=stream):
        fused_result = fused()
    for _ in range(2):
        lens[:-1].copy_(lens[:-1].roll(1))
        table.copy_(table.roll(1, 0))
        graph.replay()
        fused_graph.replay()
        # The final row has > k infinities. Its tied ids can vary across
        # wheel calls, but the newest block and valid length must agree.
        for actual, expected in zip(fused_result[:2], result[1:3]):
            assert torch.equal(actual[:-1], expected[:-1])
        assert torch.equal(fused_result[2], result[3])
        assert fused_result[0][-1, -1].item() == 2048

    # Force an allowed selector result which omits the latest of 2049 tied keys.
    def omit_newest(x, k, **kw):
        return None, torch.arange(k, dtype=torch.int32, device=device)[None, :]

    def omit_newest_v1(keys, counts, pages, ids, page_size):
        ids.copy_(torch.arange(2048, dtype=torch.int32, device=device))

    monkeypatch.setattr(interface, "topk", omit_newest)
    monkeypatch.setattr(candidate_blocks, "topk_transform_paged", omit_newest_v1)
    fixed = candidate_blocks.amax_topk_blocks(
        scores[-1:], lens[-1:], (lens[-1:] + 7) // 8, 2048
    )
    assert fixed.unique().numel() == 2048
    assert (fixed == 2048).any()
    blocks, pages, valid = candidate_blocks.select_decode_blocks(
        scores[-1:], lens[-1:], 2048, table[-1:], 128
    )
    expected = fixed.clone()
    expected_pages = sort_candidate_blocks(expected, lens[-1:], table[-1:], 128)
    assert torch.equal(blocks, expected)
    assert torch.equal(pages, expected_pages)
    assert valid.item() == 16377


@pytest.mark.parametrize("rows,width", [(120, 524288), (128, 507904), (128, 524288)])
def test_v900_wide_decode_amax_replay(rows: int, width: int) -> None:
    if not sail_ds.supports_v900_topk(2048):
        pytest.skip("requires the V900 BF16 selector")
    from sglang.kernels.ops.attention.dsv4.candidate_blocks import _jit_block_amax_module

    # Exercise the wide launch boundary with a padded score stride.
    scores = torch.randn(rows, width + 8, device="cuda", dtype=torch.bfloat16)
    scores = scores[:, :width]
    lengths = torch.tensor(
        [0, 1, 8, 16383, 16384, 16385, 131073, width], device="cuda", dtype=torch.int32
    ).repeat(rows // 8)
    keys = scores.new_full((rows, width // 8), -123)
    counts, valid = torch.empty_like(lengths), torch.empty_like(lengths)
    module = _jit_block_amax_module(scores.dtype, keys.dtype)

    def run():
        module.with_lens(scores, lengths, keys, counts, valid, 2048)

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    # Replay must use the new lengths, including rows that become empty.
    lengths.copy_(lengths.roll(1))
    keys.fill_(-123)
    counts.fill_(-1)
    valid.fill_(-1)
    graph.replay()

    expected_counts = (lengths + 7) // 8
    assert torch.equal(counts, expected_counts)
    assert torch.equal(valid, lengths - (expected_counts - 2048).clamp_min(0) * 8)
    expected = scores.reshape(rows, -1, 8).amax(-1)
    columns = torch.arange(width // 8, device="cuda")[None, :]
    expected.masked_fill_(columns == expected_counts[:, None] - 1, float("inf"))
    expected.masked_fill_(columns >= expected_counts[:, None], -123)
    assert torch.equal(keys, expected)


def test_two_level_nonstandard_k() -> None:
    if not sail_ds.supports_v900_topk(64, paged=True):
        pytest.skip("requires the V900 paged wheel")
    from sglang.kernels.ops.attention.dsv4 import candidate_blocks, topk

    scores = _distinct_bf16_rows(2, 1024, torch.device("cuda"))
    lengths = torch.tensor([1024, 41], dtype=torch.int32, device="cuda")
    counts, valid = candidate_blocks.candidate_row_lens(lengths, 100)
    ids = candidate_blocks.amax_topk_blocks(scores, lengths, counts, 100)
    keys = scores[0].view(-1, 8).amax(-1)
    keys[-1] = torch.inf
    assert torch.equal(
        ids[0].long().sort().values, keys.topk(100).indices.sort().values
    )
    assert (ids[1, 6:] == -1).all()
    pages = torch.arange(100, device="cuda", dtype=torch.int32).repeat(2, 1)
    out = torch.empty((2, 64), dtype=torch.int32, device="cuda")
    sparse = scores[:, :800]
    topk.topk_transform_sparse(sparse, valid, pages, out)
    ref = _reference_page(sparse, valid, pages, 64, 8)
    assert torch.equal(out.sort().values, ref.sort().values)


def test_two_level_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    from sglang.kernels.ops.attention.dsv4 import candidate_blocks, topk

    monkeypatch.delenv("SGLANG_OPT_USE_TOPK_V2", raising=False)
    monkeypatch.setattr(sail_ds, "wheel_available", lambda: False)
    calls = []
    monkeypatch.setattr(
        candidate_blocks, "amax8_varlen", lambda *a, **kw: calls.append(kw["out"].dtype)
    )
    monkeypatch.setattr(
        candidate_blocks, "topk_transform_paged", lambda *a: calls.append("paged")
    )
    monkeypatch.setattr(
        topk, "topk_transform_bf16_small", lambda *a: calls.append("small")
    )
    scores = torch.empty(2, 16384, dtype=torch.bfloat16)
    lens = torch.tensor([0, 16384], dtype=torch.int32)
    blocks = candidate_blocks.amax_topk_blocks(scores, lens, lens // 8, 2048)
    out = torch.empty(2, 512, dtype=torch.int32)
    topk.topk_transform_sparse(scores, lens, blocks, out)
    assert calls == [torch.float32, "paged", "small"]


@pytest.mark.parametrize("k", [64, 100, 512, 2048])
def test_page_transform_matches_torch(k: int) -> None:
    device, rows, width, page_size = torch.device("cuda"), 7, 4096, 64
    scores = _distinct_bf16_rows(rows, width, device)
    seq_lens = torch.tensor(
        [4096, 3000, 2048, 100, 1, 0, 4096], dtype=torch.int32, device=device
    )
    page_tables = torch.randint(
        0, 32, (rows, width // page_size), device=device, dtype=torch.int32
    )

    expected = _reference_page(scores, seq_lens, page_tables, k, page_size)
    got = ds.topk_page_transform(
        scores, k, page_table=page_tables, page_size=page_size, end=seq_lens
    )
    torch.testing.assert_close(got.sort(dim=-1).values, expected.sort(dim=-1).values)


@pytest.mark.parametrize("width", [4000, 4096])
def test_page_transform_unaligned_row_stride(width: int, monkeypatch) -> None:
    # Fused paging accepts 4000 BF16 columns without ordinary TopK row padding.
    from deep_select import interface

    fused = getattr(interface, "topk_page_transform", None)
    if fused is not None:

        def check_input(input, *args, **kwargs):
            assert input is scores
            return fused(input, *args, **kwargs)

        monkeypatch.setattr(interface, "topk_page_transform", check_input)
    device, rows, k, page_size = torch.device("cuda"), 3, 128, 64
    scores = _distinct_bf16_rows(rows, width, device, seed=2)
    seq_lens = torch.tensor([width, width - 1, 7], dtype=torch.int32, device=device)
    page_tables = torch.randint(
        0, 8, (rows, width // page_size + 1), device=device, dtype=torch.int32
    )

    expected = _reference_page(scores, seq_lens, page_tables, k, page_size)
    got = ds.topk_page_transform(
        scores, k, page_table=page_tables, page_size=page_size, end=seq_lens
    )
    torch.testing.assert_close(got.sort(dim=-1).values, expected.sort(dim=-1).values)


@pytest.mark.parametrize("legacy_wheel", [False, True])
def test_page_transform_out_stride_and_custom_fill(
    monkeypatch: pytest.MonkeyPatch, legacy_wheel: bool
) -> None:
    if legacy_wheel:
        # Exercise the Triton slot mapping even on wheels with fused page lookup.
        from deep_select import interface

        monkeypatch.delattr(interface, "topk_page_transform", raising=False)

    scores = _distinct_bf16_rows(3, 4096, torch.device("cuda"), seed=3)
    lens = torch.tensor([0, 17, 4096], device="cuda", dtype=torch.int32)
    table = torch.arange(3 * 70, dtype=torch.int32, device="cuda").view(3, 70)[:, :64]
    storage = torch.full((3, 104), -9, dtype=torch.int32, device="cuda")
    out = storage[:, :100]
    expected = _reference_page(scores, lens, table, 100, 64)
    expected.masked_fill_(expected < 0, -7)
    got = ds.topk_page_transform(
        scores,
        100,
        page_table=table,
        page_size=64,
        end=lens,
        output_idx=out,
        idx_oob_fill_value=-7,
    )
    assert got is out
    assert torch.all(storage[:, 100:] == -9)
    torch.testing.assert_close(got.sort(dim=-1).values, expected.sort(dim=-1).values)


@pytest.mark.parametrize("k,stride", [(512, 512), (100, 104), (100, 100)])
def test_topk_output_reuse(monkeypatch, k, stride):
    """Reuse aligned rows even for odd-sized tiles, preserving padding."""
    from deep_select import interface

    scores = _distinct_bf16_rows(3, 1024, torch.device("cuda"))
    storage = torch.full((3, stride), -9, device="cuda", dtype=torch.int32)
    out = storage[:, :k]
    original = interface.topk

    def check_output(*args, **kwargs):
        assert kwargs["output_idx"] is (out if stride % 8 == 0 else None)
        return original(*args, **kwargs)

    monkeypatch.setattr(interface, "topk", check_output)
    _, indices = ds.topk(scores, k, output_idx=out)
    assert indices is out
    assert torch.all(storage[:, k:] == -9)
    expected = scores.float().topk(k).indices.int()
    torch.testing.assert_close(indices.sort().values, expected.sort().values)


@pytest.mark.parametrize("k", [512, 2048])
def test_sparse_fp32_preserves_near_ties(k):
    """Scores distinct in FP32 can tie in BF16 across the selection boundary."""
    from sglang.kernels.ops.attention.dsv4.topk import topk_transform_sparse

    scores = 1 + torch.arange(4096, device="cuda", dtype=torch.float32) * 5e-7
    scores = scores.repeat(3, 1)
    lens = torch.tensor([4096, 13, 0], dtype=torch.int32, device="cuda")
    blocks = torch.arange(511, -1, -1, device="cuda", dtype=torch.int32).repeat(3, 1)
    storage = torch.full((3, k + 8), -9, device="cuda", dtype=torch.int32)
    expected = _reference_page(scores, lens, blocks, k, 8)
    original = scores.clone()
    topk_transform_sparse(scores, lens, blocks, storage[:, :k])
    torch.testing.assert_close(storage[:, :k].sort().values, expected.sort().values)
    assert torch.all(storage[:, k:] == -9)
    torch.testing.assert_close(scores, original)


def test_sparse_fp32_rejects_unsupported_k():
    from sglang.kernels.ops.attention.dsv4.topk import topk_transform_sparse

    scores = torch.zeros((1, 4096), device="cuda")
    lens = torch.tensor([4096], device="cuda", dtype=torch.int32)
    blocks = torch.arange(512, device="cuda", dtype=torch.int32).view(1, -1)
    out = torch.empty((1, 2049), device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="1 <= k <= 2048"):
        topk_transform_sparse(scores, lens, blocks, out)


def test_wheel_rejects_fp32_scores() -> None:
    device = torch.device("cuda")
    scores = torch.randn(4, 1024, device=device, dtype=torch.float32)
    page_table = torch.zeros((4, 16), dtype=torch.int32, device=device)
    with pytest.raises(TypeError, match="bf16 scores only"):
        ds.topk(scores, 64)
    with pytest.raises(TypeError, match="bf16 scores only"):
        ds.topk_page_transform(scores, 64, page_table=page_table, page_size=64)


def test_ragged_offsets_match_reference() -> None:
    # Prefill contract: row i takes the top-k of its first lens[i] columns and
    # writes the position plus its request base, -1 past the valid count.
    device, rows, width, k = torch.device("cuda"), 5, 2500, 100
    scores = _distinct_bf16_rows(rows, width, device, seed=5)
    lens = torch.tensor([2500, 1800, 0, 1, 700], dtype=torch.int32, device=device)
    offsets = torch.tensor([0, 100000, 7, 3, 42], dtype=torch.int32, device=device)

    columns = torch.arange(width, device=device)
    masked = scores.masked_fill(columns[None, :] >= lens[:, None], -torch.inf)
    picked = masked.topk(k, dim=-1, sorted=False).indices
    reach = picked < lens[:, None]
    expected = (
        torch.where(reach, picked + offsets[:, None], -1)
        .to(torch.int32)
        .sort(dim=-1)
        .values
    )

    out = torch.empty((rows, k), dtype=torch.int32, device=device)
    ds.topk(
        scores,
        k,
        end=lens,
        output_idx=out,
        output_idx_offset=offsets,
        idx_oob_fill_value=-1,
    )
    torch.testing.assert_close(out.sort(dim=-1).values, expected)


def test_fp32_fallback_without_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    # SAIL without the wheel must use the FP32 path even on an SM90 device.
    monkeypatch.setattr(sail_ds, "wheel_available", lambda: False)
    device, rows, width, k = torch.device("cuda"), 4, 2048, 64
    scores = _distinct_bf16_rows(rows, width, device, seed=7)
    lens = torch.tensor([2048, 900, 3, 0], dtype=torch.int32, device=device)
    offsets = torch.tensor([0, 5000, 11, 2], dtype=torch.int32, device=device)

    columns = torch.arange(width, device=device)
    masked = scores.masked_fill(columns[None, :] >= lens[:, None], -torch.inf)
    picked = masked.topk(k, dim=-1, sorted=False).indices
    reach = picked < lens[:, None]
    expected = (
        torch.where(reach, picked + offsets[:, None], -1)
        .to(torch.int32)
        .sort(dim=-1)
        .values
    )

    out = torch.empty((rows, k), dtype=torch.int32, device=device)
    ds.topk(
        scores,
        k,
        end=lens,
        output_idx=out,
        output_idx_offset=offsets,
        idx_oob_fill_value=-1,
    )
    torch.testing.assert_close(out.sort(dim=-1).values, expected)


def test_page_transform_uses_fused_wheel_and_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from deep_select import interface as wheel

    device, rows, width, k, page_size = torch.device("cuda"), 5, 4096, 128, 64
    scores = _distinct_bf16_rows(rows, width, device, seed=11)
    seq_lens = torch.tensor([4096, 2048, 128, 17, 0], dtype=torch.int32, device=device)
    page_tables = torch.randint(
        0, 32, (rows, width // page_size), device=device, dtype=torch.int32
    )
    expected = _reference_page(scores, seq_lens, page_tables, k, page_size)

    fused = getattr(wheel, "topk_page_transform", None)
    if fused is not None:
        calls = {"fused": 0, "fallback": 0}
        orig_fallback = ds._wheel_page_transform

        def spy_fused(*args, **kwargs):
            calls["fused"] += 1
            return fused(*args, **kwargs)

        def spy_fallback(*args, **kwargs):
            calls["fallback"] += 1
            return orig_fallback(*args, **kwargs)

        monkeypatch.setattr(wheel, "topk_page_transform", spy_fused)
        monkeypatch.setattr(ds, "_wheel_page_transform", spy_fallback)

        out = torch.full((rows, k), -999, dtype=torch.int32, device=device)
        got = ds.topk_page_transform(
            scores,
            k,
            page_table=page_tables,
            page_size=page_size,
            end=seq_lens,
            sorted_index=True,
            output_idx=out,
        )
        assert got.data_ptr() == out.data_ptr()
        assert calls == {"fused": 1, "fallback": 0}
        torch.testing.assert_close(
            got.sort(dim=-1).values, expected.sort(dim=-1).values
        )

    # Simulate an older wheel that does not expose topk_page_transform.
    monkeypatch.setattr(wheel, "topk_page_transform", None, raising=False)
    got_fb = ds.topk_page_transform(
        scores, k, page_table=page_tables, page_size=page_size, end=seq_lens
    )
    torch.testing.assert_close(got_fb.sort(dim=-1).values, expected.sort(dim=-1).values)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
