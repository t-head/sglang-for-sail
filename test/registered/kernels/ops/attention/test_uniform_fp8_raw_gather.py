"""Compare all E4M3 encodings with the original conversion on SAIL."""

import pytest
import torch

from sglang.kernels.ops.attention.dsv4.dequant_k_cache import (
    _gather_uniform_fp8,
    dequantize_k_cache_paged_dsv4,
)
from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.srt.utils import is_sail
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=10, suite="extra-test-1-gpu-ppu")


@pytest.mark.skipif(not torch.cuda.is_available() or not is_sail(), reason="SAIL only")
@pytest.mark.parametrize("rows", [1, 3, 129, 32769])
@pytest.mark.parametrize("stride, offset", [(512, 0), (520, 4), (513, 1)])
@pytest.mark.parametrize("nan_codes", [False, True])
def test_gather_exact_fp8(rows, stride, offset, nan_codes):
    device = "cuda"
    dtype = torch.float8_e4m3fn
    codes = torch.arange(256, dtype=torch.int32, device=device).to(torch.uint8)
    if not nan_codes:
        codes = torch.where((codes & 127) == 127, 0, codes)
    cache = codes.repeat(8).reshape(1, 2048).contiguous()
    ids = (torch.arange(rows, device=device) % 4).to(torch.int32)
    backing = torch.full(
        (rows * stride + offset,), 42, dtype=torch.uint8, device=device
    )
    out = backing.as_strided((rows, 1, 512), (stride, 512, 1), offset).view(dtype)
    expected = torch.empty((rows, 1, 512), dtype=dtype, device=device)
    _gather_uniform_fp8[(rows,)](
        cache.view(dtype),
        ids,
        expected,
        expected.stride(0),
        num_warps=4,
    )
    dequantize_k_cache_paged_dsv4(cache, ids, 4, out=out, layout=KVLayout.UNIFORM_FP8)
    torch.testing.assert_close(
        out.view(torch.uint8), expected.view(torch.uint8), rtol=0, atol=0
    )
    if stride > 512:
        padding = backing.as_strided(
            (rows - 1, stride - 512), (stride, 1), offset + 512
        )
        assert (padding == 42).all()


@pytest.mark.skipif(not torch.cuda.is_available() or not is_sail(), reason="SAIL only")
@pytest.mark.parametrize(
    "lengths",
    [
        [128],
        [3, 0, 2],
        [128] * 4,
        [128] * 4 + [1],
        [128] * 8,
        [0] * 60 + [5, 0, 1],
        [3] + [0] * 62 + [3],
        [3] + [0] * 63 + [3],
    ],
)
def test_compact_paged_swa(lengths):
    from sglang.srt.layers.attention.dsv4.sparse_prefill_utils import (
        SparsePrefillChunkCache,
    )

    n = sum(lengths)
    seq = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    req = torch.arange(len(lengths), dtype=torch.int32, device="cuda")
    pos = torch.cat(
        [torch.arange(i, dtype=torch.int32, device="cuda") for i in lengths]
    )
    col = torch.arange(128, device="cuda")
    # Give multi-request rows disjoint history slots, including windows
    # that start before the first new token of each nonempty request.
    prefix = 127 if len(lengths) > 1 else 0
    pos += prefix
    lens = (pos + 1).clamp_max(128)
    valid = col < lens[:, None]
    slots = (req.repeat_interleave(seq) * 3000 + pos + 17)[:, None] - col
    slots = slots.int().masked_fill(~valid, -1)
    cache = SparsePrefillChunkCache.build(
        seq + prefix,
        seq,
        seq,
        pos,
        req,
        None,
        None,
        128,
        256,
        n,
        max(lengths) + prefix,
        n,
        paged_swa=(slots, lens),
        seq_lens_cpu=[x + prefix for x in lengths],
        query_lens_cpu=lengths,
        compact_paged_swa=True,
    )
    expected = sum(i + 127 for i in lengths if i) if len(lengths) <= 64 else n * 128
    assert cache.swa_token_ids.numel() == expected
    assert (cache.swa_indices[~valid] == -1).all()
    assert torch.equal(
        cache.swa_token_ids[cache.swa_indices[valid].long()], slots[valid]
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
