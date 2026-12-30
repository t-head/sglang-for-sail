"""Device parity for the source publisher and physical-union consumer."""

from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.attention.dsv4.ordered_block_topk_sail import (
    _ordered_block_module,
)
from sglang.kernels.ops.attention.dsv4.physical_union_sail import (
    physical_union_logits,
    physical_union_topk,
    prepare_physical_union,
)
from sglang.kernels.ops.attention.dsv4.sampled_topk_sail import topk_transform_sampled
from sglang.kernels.ops.attention.dsv4.source_topk_sail import prepare_source_topk
from sglang.kernels.ops.attention.dsv4.topk import topk_transform_sparse
from sglang.srt.utils import is_sail
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=45, suite="extra-test-1-gpu-ppu")
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sail(), reason="SAIL only"
)


def check_topk(scores, slots, length, page_size, pages):
    # Match values, not tie ordering. Never accept a repeated physical slot.
    live = slots[slots != -1].long()
    assert live.numel() == min(length, 512)
    assert live.unique().numel() == live.numel()
    if not length:
        return
    reverse = {int(p): i for i, p in enumerate(pages.tolist())}
    logical = torch.tensor(
        [reverse[v // page_size] * page_size + v % page_size for v in live.tolist()]
    )
    assert logical.max() < length
    expected = scores[:length].float().topk(live.numel()).values
    assert torch.equal(scores[logical].float().sort(descending=True).values, expected)


@pytest.mark.parametrize(
    "width,ordered", [(32768, False), (131072, True), (147456, False), (147456, True)]
)
def test_source_topk(width, ordered):
    lens = [0, 7, 517, width - 5, width]
    rows = len(lens)
    lengths = torch.tensor(lens, dtype=torch.int32, device="cuda")
    pages = torch.arange(width // 128, 0, -1, dtype=torch.int32, device="cuda").repeat(
        rows, 1
    )
    scores = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
    scores[-1].fill_(1)

    def select():
        compact, physical, counts, blocks, published = prepare_source_topk(
            scores, lengths, pages, 128, ordered_blocks=ordered
        )
        output = lengths.new_empty((rows, 512))
        topk_transform_sparse(compact, counts, physical, output)
        return output, physical, counts, blocks, published

    select()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = select()
    for _ in range(2):
        graph.replay()
        output, physical, counts, blocks, published = [v.cpu() for v in result]
        for row, n in enumerate(lengths.tolist()):
            page = pages[row].cpu()
            x = scores[row].cpu()
            check_topk(x, output[row], n, 128, page)
            last = max(n - 1, 0) // 8
            count = min(2047, last)
            assert published[row] == 8 * count + n - 8 * last
            assert counts[row] == 8 * min(last, physical.shape[1] - 1) + n - 8 * last
            if n:
                ids = blocks[row, : count + 1].long()
                assert ids[-1] == last and ids.unique().numel() == count + 1
                assert (ids >= 0).all() and (ids <= last).all()
                maxima = x[: last * 8].view(last, 8).float().amax(1)
                assert torch.equal(
                    maxima[ids[:-1]].sort().values, maxima.topk(count).values.flip(0)
                )
                if physical.shape[1] == 2048:
                    assert torch.equal(
                        physical[row, : count + 1], page[ids // 16] * 16 + ids % 16
                    )
                if ordered:
                    assert (ids[1:] > ids[:-1]).all()
        scores.normal_()
        pages.add_(17)
        lengths.copy_(lengths.flip(0))


def test_ordered_blocks_mixed_retry_replay():
    # 1.0 is the tied boundary (ordered BF16 key 0xbf80). Exercise estimates
    # below, inside and above its window in the same launch, bypassing prediction.
    rows, width = 256, 18432
    scores = torch.ones((rows, width), dtype=torch.bfloat16, device="cuda")
    scores[:, ::16] = 2
    counts = torch.full((rows,), width - 1, dtype=torch.int32, device="cuda")
    low = counts.new_tensor([0, 0xBF78, 0xC100, 0xBF78]).repeat(rows // 4)
    output = counts.new_empty((rows, 2048))
    select = _ordered_block_module().select
    select(scores, counts, low, output[:, :2047])
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        select(scores, counts, low, output[:, :2047])
    for step in range(8):
        n = width - 1 - step * 17
        counts.fill_(n)
        low.copy_(low.roll(1))
        scores.copy_(scores.roll(1, dims=1))
        ref = scores[0, :n].cpu().float().argsort(descending=True, stable=True)[:2047]
        expected = ref.sort().values.to(counts).expand(rows, -1)
        output.fill_(-1)
        graph.replay()
        assert torch.equal(output[:, :2047], expected)


def test_sampled_repair_and_physical_union():
    # Non-overlap, full overlap, and an empty / partial group.
    blocks = (
        torch.arange(8192, device="cuda", dtype=torch.int32)
        .view(4, 2048)
        .repeat(256, 1)
    )
    blocks[4:8].copy_(blocks[0].expand(4, -1))
    lengths = blocks.new_full((1024,), 16384)
    lengths[8:12] = blocks.new_tensor([0, 5, 128, 999])
    scores = torch.randn(1024, 65536, device="cuda", dtype=torch.bfloat16)
    output = blocks.new_empty((1024, 512))

    def run():
        physical, inverse, groups, _, _ = prepare_physical_union(blocks, lengths, 512)
        topk_transform_sampled(
            scores, lengths, blocks, output, 8, union_inverse=inverse
        )
        return physical, inverse, groups

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = run()
    for _ in range(2):
        graph.replay()
        physical, inverse, groups = [x.cpu() for x in result]
        for group in range(3):
            start = group * 4
            union = set()
            for row in range(start, start + 4):
                n = lengths[row].item()
                count = (n + 7) // 8
                indices = inverse[row, :count].long()
                assert (indices >= 0).all() and (inverse[row, count:] == -1).all()
                pages = blocks[row].cpu()
                union.update(pages[:count].tolist())
                assert torch.equal(physical[group, indices], pages[:count])
                logical = scores[row].cpu().view(-1, 8)[indices].flatten()
                check_topk(logical, output[row].cpu(), n, 8, pages)
            assert (groups[start : start + 4] == len(union) * 8).all()
            assert set(physical[group, : len(union)].tolist()) == union
        scores.normal_()
        blocks.copy_(blocks.flip(1))
        lengths[8:12].copy_(lengths[8:12].flip(0))


def test_physical_union_score_replay():
    import deep_gemm

    if not hasattr(deep_gemm, "fp4_physical_union_mqa_logits"):
        pytest.skip("DeepGEMM does not provide the physical-union scorer")

    # Blocks 0 and 16384 collide in the 14-bit hash table. The four rows
    # share both blocks but read them in different orders, with causal tails.
    rows, pages = 1024, 1025
    blocks = torch.arange(2048, device="cuda", dtype=torch.int32).repeat(rows, 1)
    blocks[:, :4] = blocks.new_tensor(
        [[0, 16384, 1, 16385], [16384, 1, 0, 2], [0, 1, 16384, 3], [1, 0, 2, 16384]]
    ).repeat(rows // 4, 1)
    lengths = blocks.new_tensor([513, 514, 515, 516]).repeat(rows // 4)
    # Unit E2M1 Q, one live head, unit UE8M0 scales. Every token has
    # 128 identical K components (0.5, 1, 1.5), so scores are exact.
    data = SimpleNamespace(
        q_fp4=torch.full((rows, 1, 32, 64), 0x22, dtype=torch.int8, device="cuda"),
        q_sf=blocks.new_full((rows, 1, 32), 0x7F7F7F7F),
        weights=torch.zeros((rows, 32), dtype=torch.bfloat16, device="cuda"),
        k_cache=torch.full((pages, 128, 1, 68), 127, dtype=torch.uint8, device="cuda"),
    )
    data.weights[:, 0] = lengths % 4 + 1
    codes = torch.arange(pages * 128, device="cuda") % 3 + 1
    packed = data.k_cache.view(pages, -1)[:, : 128 * 64].view(pages, 128, 64)
    packed.copy_((codes * 0x11).view(pages, 128, 1))
    output = blocks.new_empty((rows, 512))

    def run():
        meta = prepare_physical_union(blocks, lengths, pages)
        physical_union_topk(data, meta, lengths, blocks, output)
        return physical_union_logits(data, meta, lengths)

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        scores = run()
    for _ in range(2):
        graph.replay()
        for row in range(4):
            n = lengths[row].item()
            ids = blocks[row].cpu()
            pos = torch.arange(n)
            tokens = ids[pos // 8] * 8 + pos % 8
            expected = (tokens % 3 + 1) * 64 * data.weights[row, 0].item()
            actual = scores[row].cpu()
            assert torch.equal(actual[:n].float(), expected)
            assert actual[n:].isneginf().all()
            check_topk(expected, output[row].cpu(), n, 8, ids)
        blocks[:, :4].copy_(blocks[:, :4].flip(1))
        lengths.add_(8)
        data.weights[:, 0].mul_(2)


@pytest.mark.parametrize("indirect", [False, True])
def test_sampled_cutoff_and_repair(indirect):
    # Make all 256 sampled positions low, forcing >4096 candidates and repair.
    n = 16384
    lens = [n, n, 0, 7, 517, n]
    rows = len(lens)
    data = torch.ones((rows, n), device="cuda", dtype=torch.bfloat16)
    idx = torch.arange(256, device="cuda")
    group = idx // 8
    data[0, group * 512 + (group * 73 + 19) % 505 + idx % 8] = -1
    data[1].zero_()
    data[2:].copy_(
        torch.arange(n, device="cuda", dtype=torch.float32).expand(rows - 2, -1)
    )
    pages = torch.arange(2048, 0, -1, device="cuda", dtype=torch.int32).repeat(rows, 1)
    scores, inverse = data, None
    if indirect:
        inverse = pages + 2047
        scores = data.new_full((rows, 65536), float("inf"))
        scores[:, n : 2 * n].copy_(data.view(rows, -1, 8).flip(1).flatten(1))
    output = pages.new_empty((rows, 512))
    topk_transform_sampled(
        scores, pages.new_tensor(lens), pages, output, 8, union_inverse=inverse
    )
    for row, length in enumerate(lens):
        check_topk(data[row].cpu(), output[row].cpu(), length, 8, pages[row].cpu())


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
