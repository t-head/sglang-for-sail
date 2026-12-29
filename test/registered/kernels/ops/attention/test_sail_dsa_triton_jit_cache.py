"""Changing batch size or context layout used to compile a new binary per launch."""

import sys
from collections import defaultdict

import pytest
import torch
import triton

from sglang.kernels.ops.attention.dsa.sail import topk
from sglang.kernels.ops.kvcache.sail import dsa as kv
from sglang.kernels.ops.quantization.sail import dsa as quant
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=30, suite="extra-test-1-gpu-ppu")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires CUDA/SAIL GPU",
)

ROWS = (0, 1, 7, 8, 9, 15, 16, 17, 63, 64, 65, 190, 513, 1024, 4097)


def _fresh_cache(monkeypatch, kernel):
    # Isolate this static configuration from other tests in the same process.
    assert hasattr(kernel, "device_caches") and hasattr(kernel, "create_binder"), (
        "unexpected Triton JIT cache interface"
    )
    monkeypatch.setattr(kernel, "device_caches", defaultdict(kernel.create_binder))
    return kernel.device_caches[torch.cuda.current_device()][0]


@pytest.mark.parametrize("page", [64, 128])
@pytest.mark.parametrize("dcp,dcp_rank", [(1, 0), (8, 0), (8, 3)])
@pytest.mark.parametrize("scale_bytes", [0, 4])
def test_index_rows(monkeypatch, page, dcp, dcp_rank, scale_bytes):
    store = _fresh_cache(monkeypatch, kv._store_rows)
    gather = _fresh_cache(monkeypatch, kv._gather_rows)
    for n in ROWS:
        slots = torch.arange(n, device="cuda")
        owned_loc = slots * dcp + dcp_rank
        loc = owned_loc.clone()
        loc[1::5] = -1
        if dcp > 1:
            loc[2::5] = slots[2::5] * dcp + ((dcp_rank + 1) % dcp)
        keys = torch.randint(256, (n, 128), device="cuda", dtype=torch.uint8)
        scales = torch.randint(256, (n, scale_bytes), device="cuda", dtype=torch.uint8)
        cache = keys.new_full((triton.cdiv(n, page), page * (128 + scale_bytes)), 23)
        kv.store_index_rows(
            keys,
            scales if scale_bytes else None,
            cache,
            loc,
            page_size=page,
            dcp_size=dcp,
            dcp_rank=dcp_rank,
        )
        actual = kv.gather_index_rows(
            cache, slots.flip(0), page_size=page, key_bytes=128, scale_bytes=scale_bytes
        )
        for expected, result in zip((keys, scales), actual):
            expected[loc != owned_loc] = 23
            assert torch.equal(result, expected.flip(0))
    assert len(store) == len(gather) == 1


@pytest.mark.parametrize(
    "floor,page,dcp,dcp_rank",
    [(False, 0, 1, 0), (True, 0, 1, 0), (True, 64, 1, 0), (True, 128, 8, 3)],
)
def test_mxfp4_rows(monkeypatch, floor, page, dcp, dcp_rank):
    cache = _fresh_cache(monkeypatch, quant._mxfp4_quant)
    for n in ROWS:
        row_ids = torch.arange(n, device="cuda")
        # Vary row magnitude (1 or 2) and sign across rows to catch row mix-ups.
        row_gain = torch.where(row_ids % 2 == 0, 1.0, 2.0).to(torch.bfloat16)
        row_sign = torch.where(row_ids % 3 == 0, -1.0, 1.0).to(torch.bfloat16)
        x = (row_gain * row_sign)[:, None].expand(n, 128).clone()
        x[:, :32] = 0
        x[:, 32:64] = -x[:, 32:64]
        # +/-1 at scale 2^-2 encodes as 6/14; +/-2 at scale 2^-1 encodes the same.
        pos_byte = torch.where(row_sign > 0, 0x66, 0xEE).to(torch.uint8)
        neg_byte = torch.where(row_sign > 0, 0xEE, 0x66).to(torch.uint8)
        expected_packed = pos_byte[:, None].expand(n, 64).clone()
        expected_packed[:, :16] = 0
        expected_packed[:, 16:32] = neg_byte[:, None]
        exp_byte = torch.where(row_ids % 2 == 0, 0x7D, 0x7E).to(torch.int32)
        zero_exp = 112 if floor else 0
        expected_scales = (
            (exp_byte << 24) | (exp_byte << 16) | (exp_byte << 8) | zero_exp
        )
        if page:
            slots = row_ids
            owned_loc = slots * dcp + dcp_rank
            loc = owned_loc.clone()
            loc[1::5] = -1
            if dcp > 1:
                loc[2::5] = slots[2::5] * dcp + ((dcp_rank + 1) % dcp)
            pages = torch.full(
                (triton.cdiv(n, page), page * 68), 23, device="cuda", dtype=torch.uint8
            )
            kv.quantize_store_mxfp4(
                x, pages, loc, page_size=page, dcp_size=dcp, dcp_rank=dcp_rank
            )
            packed_u8, scales_u8 = kv.gather_index_rows(
                pages, slots, page_size=page, key_bytes=64, scale_bytes=4
            )
            skipped = loc != owned_loc
            expected_packed[skipped] = 23
            expected_scales_u8 = (
                expected_scales.to(torch.int32).view(torch.uint8).reshape(n, 4).clone()
            )
            expected_scales_u8[skipped] = 23
            assert torch.equal(packed_u8, expected_packed)
            assert torch.equal(scales_u8, expected_scales_u8)
        else:
            packed, scales = quant.quantize_mxfp4(x, floor_amax=floor)
            assert torch.equal(packed.view(torch.uint8), expected_packed)
            assert torch.equal(scales, expected_scales)
    assert len(cache) == 1


def _check_replay(launch, args, out, expected, sentinel):
    launch(*args)
    assert torch.equal(out, expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch(*args)
    out.fill_(sentinel)
    graph.replay()
    assert torch.equal(out, expected)


@pytest.mark.parametrize("has_starts", [False, True])
def test_ragged_strides(monkeypatch, has_starts):
    cache = _fresh_cache(monkeypatch, topk._pack_ragged_scores)
    starts = (
        torch.tensor([0, 1, 3], device="cuda", dtype=torch.int32)
        if has_starts
        else None
    )
    for width, step in [(16, 1), (17, 2), (65, 16), (1025, 1)]:
        scores = torch.randn(
            (3, (width + 3) * step), device="cuda", dtype=torch.bfloat16
        )[:, ::step]
        lengths = torch.tensor([8, width - 1, width], device="cuda", dtype=torch.int32)
        out = scores.new_full((3, width + 7), -1)
        args = (
            scores,
            lengths,
            starts,
            out,
            *scores.stride(),
            out.stride(0),
            has_starts,
            8,
            1024,
        )
        expected = torch.full_like(out, -1)
        for row, start, length in [(1, 1, width - 1), (2, 3, width)]:
            offset = start if has_starts else 0
            expected[row, :length] = scores[row, offset : offset + length]
        launch = topk._pack_ragged_scores[(3, triton.cdiv(width, 1024))]
        _check_replay(launch, args, out, expected, -1)
    assert len(cache) == 1


@pytest.mark.parametrize("k", [4, 1025])
def test_request_strides(monkeypatch, k):
    cache = _fresh_cache(monkeypatch, topk._gather_slots_from_requests)
    for width, count in [(1, 1), (16, 3), (17, 16), (1025, 7)]:
        table = torch.arange(count * width, device="cuda", dtype=torch.int32).view(
            count, width
        )
        owners = table.new_tensor([count - 1, -1, count, 0])
        cols = table.new_zeros((4, max(k, width) + 4))
        cols[:, :4] = table.new_tensor([0, width - 1, -1, width])
        if k > 4:
            cols[:, k - 1] = width - 1
        out = table.new_full((4, max(k, width) + 5), -2)
        args = (
            cols,
            table,
            owners,
            out,
            k,
            width,
            count,
            cols.stride(0),
            table.stride(0),
            out.stride(0),
            1024,
        )
        expected = torch.full_like(out, -2)
        expected[:, :k] = -1
        for row, owner in ((0, count - 1), (3, 0)):
            valid_cols = cols[row, :k]
            in_bounds = (valid_cols >= 0) & (valid_cols < width)
            expected[row, :k] = torch.where(
                in_bounds, table[owner, valid_cols.clamp(0, width - 1)], -1
            )
        launch = topk._gather_slots_from_requests[(4, triton.cdiv(k, 1024))]
        _check_replay(launch, args, out, expected, -2)
    assert len(cache) == 1


def test_graph_replay():
    x = torch.ones((17, 128), dtype=torch.bfloat16, device="cuda")
    slots = torch.arange(17, device="cuda")
    cache = torch.empty((1, 64 * 68), device="cuda", dtype=torch.uint8)

    def round_trip():
        packed, scales = quant.quantize_mxfp4(x)
        kv.store_index_rows(packed, scales, cache, slots, page_size=64)
        return kv.gather_index_rows(
            cache, slots, page_size=64, key_bytes=64, scale_bytes=4
        )

    round_trip()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = round_trip()
    # Change both sign and magnitude so both packed nibbles and E8M0 scales update.
    x.mul_(-2)
    graph.replay()
    packed, scales = quant.quantize_mxfp4(x)
    assert torch.equal(actual[0], packed.view(torch.uint8))
    assert torch.equal(actual[1], scales.view(torch.uint8).reshape(17, 4))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
