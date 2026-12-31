"""Compare all E4M3 encodings with the original conversion on SAIL."""

import pytest
import torch

from sglang.kernels.ops.attention.dsv4.dequant_k_cache import (
    _gather_uniform_fp8_to_e4m3,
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
    _gather_uniform_fp8_to_e4m3[(rows,)](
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
def test_bf16_gather_strided_ids():
    from sglang.kernels.ops.attention.dsv4.dequant_k_cache import (
        dequantize_k_cache_paged_v41,
    )

    cache = (
        torch.arange(8, device="cuda")
        .float()[:, None]
        .expand(8, 512)
        .contiguous()
        .to(torch.float8_e4m3fn)
    )
    ids = torch.tensor([7, 2, 4, 0, 3, 6], device="cuda", dtype=torch.int32)[::2]
    out = dequantize_k_cache_paged_v41(
        cache.view(2, -1), ids, 4, layout=KVLayout.UNIFORM_FP8
    )
    assert torch.equal(out[:, 0], cache.bfloat16()[ids.long()])


@pytest.mark.skipif(not torch.cuda.is_available() or not is_sail(), reason="SAIL only")
def test_uniform_request_window_store():
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
    from sglang.srt.mem_cache.dsv41_request_window import (
        RequestWindowSpec,
        window_layout,
    )
    from sglang.srt.mem_cache.kv.memory.request_window import RequestWindowMemory

    spec = RequestWindowSpec.create(
        num_slots=2,
        layers=1,
        page_size=64,
        capacity=256,
        workspace_rows=512,
        kv_layout=KVLayout.UNIFORM_FP8,
    )
    window = RequestWindowMemory(spec, dtype=torch.uint8, device="cuda").view
    pool = object.__new__(DeepSeekV4TokenToKVPool)
    pool.uniform_fp8, pool.request_window, pool.swa_kv_pool, pool._stage_start = (
        True,
        window,
        None,
        2,
    )
    assert pool.get_swa_key_bytes_per_token() == 512
    pos = torch.arange(64, device="cuda")
    layout = window_layout(
        torch.ones_like(pos), pos, zero_row=window.zero_row, capacity=256, num_groups=1
    )
    window.activate(layout)
    values = torch.ones((64, 512), device="cuda", dtype=torch.bfloat16)
    values[1::2].neg_()
    pool.set_swa_key_buffer_radix_fused_norm_rope(
        2,
        layout.write_loc,
        values,
        values[0],
        1e-6,
        torch.ones(64, 32, device="cuda", dtype=torch.complex64),
        pos,
    )
    window.commit(0)
    expected = values.to(torch.float8_e4m3fn).view(torch.uint8)
    assert torch.equal(window.state.kv_buffer[0].view(-1, 512)[256:320], expected)
    pos = pos + 64
    next_layout = window_layout(
        torch.ones_like(pos), pos, zero_row=window.zero_row, capacity=256, num_groups=1
    )
    window.activate(next_layout)
    workspace = pool.get_swa_raw_buffer(2).view(-1, 512)
    valid = next_layout.history_valid
    assert torch.equal(
        workspace[next_layout.history_loc[valid].long()],
        expected[next_layout.history_pos[valid].long()],
    )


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
def test_compact_paged_swa(lengths, monkeypatch):
    from unittest.mock import Mock

    from sglang.srt.layers.attention.dsv4 import sparse_prefill_utils as utils

    compact = Mock(wraps=utils.compact_paged_swa_indices)
    monkeypatch.setattr(utils, "compact_paged_swa_indices", compact)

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
    cache = utils.SparsePrefillChunkCache.build(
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
        swa_first=True,
        compact_paged_swa=True,
    )
    # Above 64 requests this small table still uses the scatter-reduce fallback.
    assert compact.call_count == int(len(lengths) <= 64)
    expected = sum(i + 127 for i in lengths if i)
    assert cache.swa_token_ids.numel() == expected
    assert (cache.swa_indices[~valid] == -1).all()
    assert torch.equal(
        cache.swa_token_ids[cache.swa_indices[valid].long()], slots[valid]
    )


@pytest.mark.skipif(not torch.cuda.is_available() or not is_sail(), reason="SAIL only")
def test_paged_compaction_unpadded():
    from sglang.srt.layers.attention.dsv4.sparse_prefill_utils import (
        SparsePrefillChunkCache,
    )

    rows, width = 16, 128
    pos = torch.arange(120, 120 + rows, dtype=torch.int32, device="cuda")
    slots = (
        pos[:, None] - torch.arange(width, dtype=torch.int32, device="cuda")
    ).contiguous()
    lens = (pos - 12).clamp(max=width)
    slots[:, 9] = -1
    slots[0, 0] = -1

    def build(compact):
        return SparsePrefillChunkCache.build(
            seq_lens=pos.new_tensor([136]),
            extend_seq_lens=pos.new_tensor([rows]),
            query_lens=pos.new_tensor([rows]),
            query_pos=pos,
            req_pool_indices=None,
            req_to_token=None,
            full_to_swa=None,
            swa_window_size=width,
            swa_page_size=256,
            num_qo_tokens=rows,
            max_seq_len=136,
            total_swa=0,
            paged_swa=(slots, lens),
            query_lens_cpu=[rows],
            compact_paged_swa=compact,
        )

    plain, packed = build(False), build(True)
    assert packed.swa_token_ids.numel() == rows + width - 1
    live = plain.swa_indices >= 0
    assert torch.equal(live, packed.swa_indices >= 0)
    assert torch.equal(
        plain.swa_token_ids[plain.swa_indices[live].long()],
        packed.swa_token_ids[packed.swa_indices[live].long()],
    )
    expected = (
        torch.arange(rows, device="cuda")[:, None]
        + width
        - 1
        - torch.arange(width, device="cuda")
    )
    assert torch.equal(packed.swa_indices[live], expected[live])
    assert torch.equal(plain.c0_combined_lens, packed.c0_combined_lens)


@pytest.mark.skipif(not torch.cuda.is_available() or not is_sail(), reason="SAIL only")
def test_snapshot_replay_reads_current_indices(monkeypatch):
    from types import SimpleNamespace

    from sglang.kernels.ops.attention import flash_mla_interface as api
    from sglang.srt.environ import envs
    from sglang.srt.hardware_backend.sail.attention import flash_mla as sail
    from sglang.srt.layers.attention.deepseek_v4_mega_backend import (
        DeepseekV4MegaAttnBackend,
    )
    from sglang.srt.model_executor.forward_mode import ForwardMode

    if not getattr(sail._load_mega(), "NATIVE_FP8_PREPARED_ROWS", False):
        pytest.skip("FlashMLA built without prepared rows")
    monkeypatch.setattr(api, "flash_mla_mega_decode", sail.flash_mla_mega_decode)
    backend = object.__new__(DeepseekV4MegaAttnBackend)
    backend.softmax_scale = 512**-0.5
    backend.token_to_kv_pool = SimpleNamespace(uniform_fp8=True)
    backend.forward_metadata = object()
    backend._swa_interleaved = False
    config = SimpleNamespace(index_source_layer_ids=[0])
    backend.model_runner = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=config)
    )
    rows = 32

    def cache():
        return (torch.randn(4, 128, 1, 512, device="cuda") * 0.25).to(
            torch.float8_e4m3fn
        )

    ids = torch.arange(128, device="cuda", dtype=torch.int32).repeat(rows, 1)
    lengths = ids.new_full((rows,), 128)
    args = dict(
        q=torch.randn(rows, 64, 512, device="cuda", dtype=torch.bfloat16),
        swa_k_cache=cache(),
        extra_k_cache=cache(),
        swa_page_indices=ids,
        extra_indices=ids.clone(),
        swa_topk_lengths=lengths,
        extra_topk_lengths=lengths.clone(),
        positions=ids[:, 0].contiguous(),
        attn_sink=torch.zeros(64, device="cuda"),
        cos_sin_cache=torch.cat(
            (torch.ones(1, 32, device="cuda"), torch.zeros(1, 32, device="cuda")), 1
        ),
        forward_batch=SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY),
        compress_ratio=1,
    )

    def compute(layer):
        return backend._forward_mega_decode(layer_id=layer, **args)

    with envs.SGLANG_OPT_DSV41_MEGA_FP8.override(True):
        compute(0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            compute(0)
            snapshot = backend._native_verify_rows[2]
            actual = compute(1)
            assert backend._native_verify_rows[2] is snapshot
        previous = None
        for _ in range(2):
            graph.replay()
            expected = compute(0)
            for got, ref in zip(actual, expected):
                assert torch.equal(got.view(torch.uint8), ref.view(torch.uint8))
            if previous is not None:
                assert not torch.equal(previous, actual[0].view(torch.uint8))
            previous = actual[0].view(torch.uint8).clone()
            ids.add_(128)
            args["extra_indices"].add_(256)
            lengths.fill_(76)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
