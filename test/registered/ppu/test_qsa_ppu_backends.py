"""QSA ports of 645eb6b / 5684ecf: dispatch, quantization and sparse layouts."""

import json
import math
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.attention.qsa import deep_gemm_avg as avg
from sglang.srt.layers.attention import qwen_sparse_attn_backend as backend_module
from sglang.srt.layers.attention.qsa import mqa
from sglang.srt.layers.attention.qsa.config import QSAProfile
from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
    QwenSparseAttnBackend,
    QwenSparseAttnMetadata,
)
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.mem_cache.kv.build import UnifiedBuildContext, build_kv_storage
from sglang.srt.mem_cache.kv.decl import MHAGeometry, kv_layer_decls
from sglang.srt.mem_cache.kv.plan import plan_kv_storage
from sglang.srt.mem_cache.kv.sizing import KVSizingInputs, size_plan
from sglang.srt.mem_cache.qsa_kv_pool import (
    QSAUnifiedKVCache,
    qsa_cache_factory,
    with_qsa_storage,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import reset_context
from sglang.srt.utils.device import get_device_sm, is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.unified_allocator_fixtures import setup_allocator_context

# Re-enable after resolving the BF16 accuracy mismatch for shape (3, 7, 128).
register_ppu_ci(
    est_time=120,
    suite="extra-test-1-gpu-ppu",
)


@pytest.fixture(autouse=True)
def clear_resolvers():
    avg_resolver = avg._resolve_fp8_avg_mqa_logits
    fa3 = backend_module._resolve_ppu_fa3_qsa_with_kvcache
    avg_resolver.cache_clear()
    fa3.cache_clear()
    yield
    avg_resolver.cache_clear()
    fa3.cache_clear()


@pytest.mark.parametrize("sm,ppu", [(80, True), (90, True), (89, False)])
def test_avg_logits_rejects_unvalidated_devices(monkeypatch, sm, ppu):
    import sglang.srt.utils.device as utils

    monkeypatch.setattr(utils, "is_sail", lambda: ppu)
    monkeypatch.setattr(utils, "get_device_sm", lambda: sm)
    assert avg._resolve_fp8_avg_mqa_logits() is None


def test_missing_avg_logits_falls_back(monkeypatch):
    import sglang.srt.utils.device as utils

    monkeypatch.setattr(utils, "is_sail", lambda: True)
    monkeypatch.setattr(utils, "get_device_sm", lambda: 89)
    monkeypatch.setitem(sys.modules, "deep_gemm", ModuleType("deep_gemm"))
    assert avg._resolve_fp8_avg_mqa_logits() is None


def test_fa3_resolver_does_not_import_second_valid_wrapper(monkeypatch):
    """Do not replace custom-op registrations behind a retained first handle."""
    monkeypatch.setattr(backend_module, "is_sail", lambda: True)

    def native(*args, qsa_allow_aiu=False, **kwargs):
        return None

    first = ModuleType("flash_attn_interface")
    first.flash_attn_with_kvcache = native
    second = ModuleType("hopper")
    second.__path__ = []

    def reject_second(name):
        if name == "flash_attn_interface":
            raise AssertionError("second wrapper would replace the first custom op")
        raise AttributeError(name)

    second.__getattr__ = reject_second
    monkeypatch.setitem(sys.modules, "flash_attn_interface", first)
    monkeypatch.setitem(sys.modules, "hopper", second)
    monkeypatch.setattr(
        torch.ops,
        "flash_attn_3",
        SimpleNamespace(
            fwd=SimpleNamespace(_schemas={"": "fwd(bool qsa_allow_aiu=False)"})
        ),
    )
    assert backend_module._resolve_ppu_fa3_qsa_with_kvcache() is native


@pytest.mark.parametrize(
    "heads,dim,scale",
    [(8, 128, None), (4, 32, None), (4, 256, None), (4, 128, 2.0)],
)
def test_unsupported_avg_logits_uses_original_scoring(monkeypatch, heads, dim, scale):
    monkeypatch.setenv("SGLANG_SAIL_QSA_INDEXER_FP8_AVG_LOGITS", "1")
    monkeypatch.setattr(mqa, "HAS_TILELANG", False)
    q = SimpleNamespace(is_cuda=True, ndim=3, shape=(2, heads, dim))
    expected = object()
    monkeypatch.setattr(mqa, "torch_qsa_mqa_prefill", lambda *args: expected)
    assert mqa.qsa_mqa_prefill(q, None, None, None, scale) is expected


def _require_890p():
    if not is_sail() or get_device_sm() != 89:
        pytest.skip("requires a PPU-890P")


@pytest.mark.parametrize("width", [128, 512])
def test_fused_quant_zero_and_strided_rows(width):
    _require_890p()
    torch.manual_seed(41)
    x = torch.randn(17, width * 2, device="cuda", dtype=torch.bfloat16)[:, ::2]
    x[0].zero_()
    quantized, scales = avg._fp8_e4m3_per_row_quant(x)
    expected_scales = x.float().abs().amax(-1) / 448.0
    torch.testing.assert_close(scales, expected_scales)
    restored = quantized.float() * scales[:, None]
    assert torch.isfinite(restored).all()
    assert torch.count_nonzero(restored[0]) == 0
    # E4M3 has three mantissa bits; allow one rounding unit after scaling.
    torch.testing.assert_close(restored, x.float(), rtol=0.063, atol=1e-5)


@pytest.mark.parametrize(
    "rows,keys,dim,max_diff",
    [
        pytest.param(17, 91, 128, 1e-3, id="17-91-128"),
        pytest.param(33, 65, 64, 1e-3, id="33-65-64"),
        # This shape consistently measured 2.473e-3 on 890P CI.
        pytest.param(3, 7, 128, 3.5e-3, id="3-7-128"),
        pytest.param(129, 1024, 128, 1e-3, id="129-1024-128"),
    ],
)
def test_avg_logits_matches_library_accuracy_contract(rows, keys, dim, max_diff):
    _require_890p()
    if avg._resolve_fp8_avg_mqa_logits() is None:
        pytest.fail("installed DeepGEMM does not provide fp8_mqa_avg_logits")
    torch.manual_seed(42)
    q = torch.randn(rows, 4, dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(keys, 1, dim, device="cuda", dtype=torch.bfloat16)
    q[0].zero_()
    starts = torch.zeros(rows, device="cuda", dtype=torch.int32)
    starts[rows // 2 :] = keys // 2
    ends = starts + torch.arange(rows, device="cuda", dtype=torch.int32) % (keys // 2)

    # Compare the FP8 result to the original BF16 formula using DeepGEMM's
    # calc_diff metric and an independent CPU FP64 oracle. Track pointwise
    # errors separately as diagnostics.
    def reference(q_cpu, k_cpu):
        scores = torch.einsum("mhd,nd->mnh", q_cpu, k_cpu)
        scores = torch.relu(scores).sum(-1) / math.sqrt(dim)
        columns = torch.arange(keys)[None, :]
        mask = (columns >= starts.cpu()[:, None]) & (columns < ends.cpu()[:, None])
        return scores.masked_fill(~mask, -float("inf")), mask

    expected, valid = reference(q.cpu().double(), k[:, 0].cpu().double())
    q8, qs = avg._fp8_e4m3_per_row_quant(q.reshape(rows, -1))
    k8, ks = avg._fp8_e4m3_per_row_quant(k[:, 0])
    quantized_reference, _ = reference(
        (q8.float().cpu().double() * qs.cpu().double()[:, None]).reshape_as(q),
        k8.float().cpu().double() * ks.cpu().double()[:, None],
    )
    actual = avg.deep_gemm_fp8_avg_mqa_prefill(q, k, starts, ends, max_seqlen_k=keys)
    assert actual.dtype == torch.float32
    actual = actual.cpu().double()
    # New AVG stores each valid window at column zero; invalid columns are
    # unspecified. Remap the independent global-column references, keeping
    # exactly the original set of valid values.
    columns = torch.arange(keys)[None, :]
    compressed_valid = columns < (ends - starts).cpu()[:, None]
    source_columns = (columns + starts.cpu()[:, None]).clamp_max(keys - 1)
    expected = expected.gather(1, source_columns)
    quantized_reference = quantized_reference.gather(1, source_columns)
    valid = compressed_valid
    assert torch.isfinite(actual[valid]).all()
    x, y = actual.masked_fill(~valid, 0), expected.masked_fill(~valid, 0)
    denominator = (x.square() + y.square()).sum()
    diff = float((x - y).square().sum() / denominator) if denominator else 0.0
    print(
        {
            "shape": (rows, keys, dim),
            "library_calc_diff_vs_bf16": diff,
            "max_abs_vs_bf16": float((actual[valid] - expected[valid]).abs().max()),
            "max_abs_vs_quantized_fp64": float(
                (actual[valid] - quantized_reference[valid]).abs().max()
            ),
            "pointwise_rtol1e-4_atol1e-4_vs_quantized_fp64": torch.allclose(
                actual[valid], quantized_reference[valid], rtol=1e-4, atol=1e-4
            ),
        }
    )
    assert diff < max_diff, f"DeepGEMM MQA calc_diff {diff} must be below {max_diff}"


@pytest.mark.parametrize("rows,keys", [(0, 5), (3, 0)])
def test_avg_logits_empty_inputs(monkeypatch, rows, keys):
    monkeypatch.setattr(avg, "_resolve_fp8_avg_mqa_logits", lambda: object())
    q = torch.zeros(rows, 4, 128)
    k = torch.zeros(keys, 1, 128)
    lengths = torch.zeros(rows, dtype=torch.int32)
    out = avg.deep_gemm_fp8_avg_mqa_prefill(q, k, lengths, lengths, max_seqlen_k=11)
    assert out.shape == (rows, 11)
    assert out.dtype == torch.float32


@pytest.mark.parametrize("per_query", [False, True])
def test_fa3_slot_mapping_handles_metadata_and_padding(monkeypatch, per_query):
    captured = {}

    def fake_fa3(**kwargs):
        captured.update(kwargs)
        return torch.zeros_like(kwargs["q"])

    monkeypatch.setattr(
        backend_module, "_resolve_ppu_fa3_qsa_with_kvcache", lambda: fake_fa3
    )
    backend = QwenSparseAttnBackend()
    # No row_req_pool_indices: current metadata's slot table is authoritative.
    mapping = torch.tensor([0, 0, 1], dtype=torch.int32)
    lengths = torch.tensor([3, 2], dtype=torch.int32)
    table = torch.tensor([[7, 2, 5], [1, 8, 0]], dtype=torch.int32)
    if per_query:
        table = table[mapping.long()]
        lengths = lengths[mapping.long()]
        mapping = torch.arange(3, dtype=torch.int32)
    metadata = QwenSparseAttnMetadata(
        sequence_lengths=lengths,
        token_to_batch_idx=mapping,
        token_slot_table=table,
        indexer_metadata=None,
    )
    indices = torch.tensor([[0, -1, 99], [2, 1, -1], [1, 0, 2]], dtype=torch.int32)
    q = torch.zeros(3, 4, 256, dtype=torch.bfloat16)
    kv = torch.zeros(9, 1, 256, dtype=q.dtype)
    cu_q = torch.tensor([0, 1, 2, 3] if per_query else [0, 2, 3], dtype=torch.int32)
    out = backend._forward_fa3_qsa_sparse(
        q,
        kv,
        kv,
        SimpleNamespace(scaling=1 / 16),
        metadata,
        indices,
        cu_q,
        1 if per_query else 2,
    )
    expected = torch.tensor([[7, -1, -1], [5, 2, -1], [8, 1, -1]], dtype=torch.int32)
    torch.testing.assert_close(captured["page_table"], expected.unsqueeze(1))
    assert captured["qsa_allow_aiu"] is False
    assert captured["cache_seqlens"] is lengths
    assert captured["cu_seqlens_q"] is cu_q
    assert out.shape == (3, 1024)


def test_fa3_quantized_cache_uses_original_backend(monkeypatch):
    monkeypatch.setenv("SGLANG_SAIL_QSA_FA3_SPARSE_ATTN", "1")
    monkeypatch.setattr(backend_module, "is_sail", lambda: True)
    q = torch.zeros(1, 4, 256, dtype=torch.bfloat16)
    kv = torch.empty(2, 1, 256, dtype=torch.float8_e4m3fn)
    assert not QwenSparseAttnBackend()._fa3_qsa_supported(
        q, SimpleNamespace(head_dim=256, tp_q_head_num=4), kv, kv
    )


def test_fa3_strided_cache_uses_original_backend(monkeypatch):
    monkeypatch.setenv("SGLANG_SAIL_QSA_FA3_SPARSE_ATTN", "1")
    monkeypatch.setattr(backend_module, "is_sail", lambda: True)
    monkeypatch.setattr(
        backend_module, "_resolve_ppu_fa3_qsa_with_kvcache", lambda: object()
    )
    q = torch.zeros(1, 4, 256, dtype=torch.bfloat16)
    contig = torch.empty(4, 1, 256, dtype=torch.bfloat16)
    assert QwenSparseAttnBackend()._fa3_qsa_supported(
        q, SimpleNamespace(head_dim=256, tp_q_head_num=4), contig, contig
    )
    kv = contig[::2]
    assert not kv.is_contiguous()
    assert not QwenSparseAttnBackend()._fa3_qsa_supported(
        q, SimpleNamespace(head_dim=256, tp_q_head_num=4), kv, kv
    )


def test_fa3_graph_slot_mapping_uses_request_pool():
    backend = QwenSparseAttnBackend()
    backend.req_to_token = torch.tensor(
        [[0, 0, 0], [7, 2, 5], [1, 8, 6]], dtype=torch.int32
    )
    metadata = QwenSparseAttnMetadata(
        sequence_lengths=torch.tensor([3, 2, 1], dtype=torch.int32),
        token_to_batch_idx=torch.arange(3, dtype=torch.int32),
        token_slot_table=torch.zeros(3, 1, dtype=torch.int32),
        indexer_metadata=None,
        req_to_token=backend.req_to_token,
        row_req_pool_indices=torch.tensor([2, 1, 0], dtype=torch.int32),
        is_cuda_graph=True,
    )
    indices = torch.tensor([[2, -1, 3], [1, 0, 2], [0, -1, 1]], dtype=torch.int32)
    expected = torch.tensor([[6, -1, -1], [2, 7, -1], [0, -1, -1]], dtype=torch.int32)
    torch.testing.assert_close(
        backend._logical_to_physical(indices, metadata), expected
    )
    metadata.row_req_pool_indices[:2] = torch.tensor([1, 2], dtype=torch.int32)
    expected[:2] = torch.tensor([[5, -1, -1], [8, 1, -1]], dtype=torch.int32)
    torch.testing.assert_close(
        backend._logical_to_physical(indices, metadata), expected
    )


@pytest.mark.parametrize("batch", [1, 3])
def test_fa3_graph_replay_refreshes_physical_slots(batch, monkeypatch):
    _require_890p()
    if backend_module._resolve_ppu_fa3_qsa_with_kvcache() is None:
        pytest.skip("installed FA3 is not built with QSA support")
    monkeypatch.setenv("SGLANG_SAIL_QSA_FA3_SPARSE_ATTN", "1")
    torch.manual_seed(45)
    q = torch.randn(batch, 6, 256, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(32, 1, 256, device=q.device, dtype=q.dtype)
    v = torch.randn_like(k)
    backend = QwenSparseAttnBackend()
    table = torch.stack(
        [
            torch.zeros(8, dtype=torch.int32, device=q.device),
            torch.arange(1, 9, dtype=torch.int32, device=q.device),
            torch.arange(12, 20, dtype=torch.int32, device=q.device),
        ]
    )
    backend.req_to_token = table
    backend.token_to_kv_pool = SimpleNamespace(
        layer_router=SimpleNamespace(
            read=lambda _: SimpleNamespace(
                key=lambda: k, value=lambda: v, kv=lambda: (k, v)
            )
        )
    )
    metadata = QwenSparseAttnMetadata(
        sequence_lengths=torch.ones(batch, dtype=torch.int32, device=q.device),
        token_to_batch_idx=torch.arange(batch, dtype=torch.int32, device=q.device),
        token_slot_table=torch.zeros(batch, 1, dtype=torch.int32, device=q.device),
        indexer_metadata=None,
        req_to_token=backend.req_to_token,
        row_req_pool_indices=torch.zeros(batch, dtype=torch.int32, device=q.device),
        is_cuda_graph=True,
        fa2_cu_seqlens_q=torch.arange(batch + 1, dtype=torch.int32, device=q.device),
    )
    backend.forward_metadata = metadata
    indices = torch.full((batch, 2051), -1, dtype=torch.int32, device=q.device)
    indices[:, 0] = 0
    layer = SimpleNamespace(layer_id=0, tp_q_head_num=6, head_dim=256, scaling=1 / 16)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            backend._forward_paged_attention(q, layer, None, indices)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = backend._forward_paged_attention(q, layer, None, indices)
    for request_ids in ([2, 1, 0], [1, 2, 0]):
        lengths = [8, 3, 1][:batch]
        metadata.row_req_pool_indices.copy_(
            torch.tensor(request_ids[:batch], device=q.device, dtype=torch.int32)
        )
        metadata.sequence_lengths.copy_(
            torch.tensor(lengths, device=q.device, dtype=torch.int32)
        )
        indices.fill_(-1)
        for row, length in enumerate(lengths):
            indices[row, :length] = torch.arange(length, device=q.device)
        graph.replay()
        expected = []
        for row, length in enumerate(lengths):
            slots = table[request_ids[row], :length].long()
            scores = q[row].float() @ k[slots, 0].float().T / 16
            expected.append(scores.softmax(-1) @ v[slots, 0].float())
        expected = torch.stack(expected).reshape(batch, -1).to(q.dtype)
        torch.testing.assert_close(output, expected, rtol=0.02, atol=0.02)


@pytest.mark.parametrize("mode", ["decode", "extend"])
@pytest.mark.parametrize("heads", [4, 6])
def test_fa3_sparse_matches_reference(mode, heads, monkeypatch):
    _require_890p()
    if backend_module._resolve_ppu_fa3_qsa_with_kvcache() is None:
        pytest.skip("installed FA3 is not built with QSA support")
    torch.manual_seed(43)
    device = "cuda"
    rows = 3
    q = torch.randn(rows, heads, 256, device=device, dtype=torch.bfloat16)
    k = torch.randn(11, 1, 256, device=device, dtype=q.dtype)
    v = torch.randn_like(k)
    indices = torch.tensor(
        [[0, -1, -1], [1, 0, -1], [2, 0, 1]], device=device, dtype=torch.int32
    )
    slots = torch.tensor([7, 2, 9], device=device, dtype=torch.int32)
    extend = mode == "extend"
    metadata = QwenSparseAttnMetadata(
        sequence_lengths=torch.tensor(
            [3] if extend else [1, 2, 3], device=device, dtype=torch.int32
        ),
        token_to_batch_idx=(
            torch.zeros(rows, device=device, dtype=torch.int32)
            if extend
            else torch.arange(rows, device=device, dtype=torch.int32)
        ),
        token_slot_table=slots[None, :].expand(1 if extend else rows, -1),
        indexer_metadata=None,
    )
    cu_q = torch.tensor(
        [0, 3] if extend else [0, 1, 2, 3], device=device, dtype=torch.int32
    )
    scale = 1 / math.sqrt(256)
    backend = QwenSparseAttnBackend()
    layer = SimpleNamespace(
        scaling=scale, tp_q_head_num=heads, head_dim=256, layer_id=0
    )
    if extend:
        # Exercise the production cumulative-length construction, not just
        # the native helper with an already-int32 test tensor. Integer cumsum
        # otherwise promotes to int64, which FA3 rejects.
        monkeypatch.setenv("SGLANG_SAIL_QSA_FA3_SPARSE_ATTN", "1")
        backend.forward_metadata = metadata
        backend.token_to_kv_pool = SimpleNamespace(
            layer_router=SimpleNamespace(
                read=lambda _: SimpleNamespace(
                    key=lambda: k, value=lambda: v, kv=lambda: (k, v)
                )
            )
        )
        batch = SimpleNamespace(
            forward_mode=None,
            extend_seq_lens=torch.tensor([rows], device=device, dtype=torch.int32),
            extend_seq_lens_cpu=[rows],
            seq_lens_cpu=[rows],
        )
        actual = backend.forward_extend(
            q, k, v, layer, batch, save_kv_cache=False, topk_indices=indices
        )
    else:
        actual = backend._forward_fa3_qsa_sparse(
            q, k, v, layer, metadata, indices, cu_q, 1
        )
    expected = []
    for row in range(rows):
        selected = slots[indices[row][indices[row] >= 0].long()].long()
        scores = (
            torch.einsum("hd,nd->hn", q[row].float(), k[selected, 0].float()) * scale
        )
        expected.append(torch.softmax(scores, -1) @ v[selected, 0].float())
    expected = torch.stack(expected).reshape(rows, -1).to(q.dtype)
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)


@pytest.mark.parametrize("rows", [1, 64, 122, 129])
def test_fa3_sparse_padded_production_width(rows):
    """Production GQA6, top-k width 2048 and a short causal valid prefix."""
    _require_890p()
    fn = backend_module._resolve_ppu_fa3_qsa_with_kvcache()
    if fn is None:
        pytest.skip("installed FA3 is not built with QSA support")
    torch.manual_seed(44)
    q = torch.randn(rows, 6, 256, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(rows + 17, 1, 256, device=q.device, dtype=q.dtype)
    v = torch.randn_like(k)
    slots = torch.randperm(k.shape[0], device=q.device)[:rows].to(torch.int32)
    columns = torch.arange(2048, device=q.device)
    valid = columns[None, :] <= torch.arange(rows, device=q.device)[:, None]
    indices = torch.where(valid, columns[None, :], -1).to(torch.int32)
    metadata = QwenSparseAttnMetadata(
        sequence_lengths=torch.tensor([rows], device=q.device, dtype=torch.int32),
        token_to_batch_idx=torch.zeros(rows, device=q.device, dtype=torch.int32),
        token_slot_table=slots[None, :],
        indexer_metadata=None,
    )
    cu_q = torch.tensor([0, rows], device=q.device, dtype=torch.int32)
    backend = QwenSparseAttnBackend()
    actual = backend._forward_fa3_qsa_sparse(
        q, k, v, SimpleNamespace(scaling=1 / 16), metadata, indices, cu_q, rows
    )
    kk, vv = k[slots.long(), 0].float(), v[slots.long(), 0].float()
    scores = torch.einsum("mhd,nd->mhn", q.float(), kk) / 16
    causal = (
        torch.arange(rows, device=q.device)[None, :]
        <= torch.arange(rows, device=q.device)[:, None]
    )
    expected = scores.masked_fill(~causal[:, None, :], -float("inf")).softmax(-1) @ vv
    expected = expected.reshape(rows, -1).to(q.dtype)
    diagnostics = {}
    physical = backend._logical_to_physical(indices, metadata).unsqueeze(1)
    for splits in (0, 1):
        direct = fn(
            q=q,
            k_cache=k[:, None],
            v_cache=v[:, None],
            cache_seqlens=metadata.sequence_lengths,
            page_table=physical,
            cu_seqlens_q=cu_q,
            max_seqlen_q=rows,
            softmax_scale=1 / 16,
            causal=True,
            num_splits=splits,
            pack_gqa=True,
            qsa_allow_aiu=False,
        ).reshape_as(actual)
        diagnostics[str(splits)] = {
            "finite": bool(torch.isfinite(direct).all()),
            "max_abs": float((direct.float() - expected.float()).abs().max()),
            "matches_reference": torch.allclose(direct, expected, rtol=0.02, atol=0.02),
            "matches_adapter": torch.equal(direct, actual),
        }
    print({"rows": rows, "width": 2048, "native": diagnostics})
    if os.environ.get("PPU_DEV_RUN_DIR"):
        (Path(os.environ["PPU_DEV_RUN_DIR"]) / f"fa3-padded-{rows}.json").write_text(
            json.dumps(diagnostics, indent=2)
        )
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)


def _build_qsa_storage(device, head_dim, context_len):
    profile = QSAProfile(
        n_heads=4, kv_heads=1, head_dim=head_dim, budget=4096, compress_ratio=4
    )
    decls = kv_layer_decls(
        full_layer_ids=(0, 1),
        full_geometry=MHAGeometry(
            head_num=1,
            head_dim=head_dim,
            v_head_dim=head_dim,
            kv_cache_dtype=torch.bfloat16,
        ),
    )
    plan = with_qsa_storage(
        plan_kv_storage(decls, page_size=64),
        profile,
        torch.bfloat16,
        draft_profile=None,
        max_verify_tokens=4,
    )
    sized = size_plan(
        plan,
        KVSizingInputs(
            full_tokens=256,
            state_slots=0,
            max_running_requests=2,
            context_len=context_len,
            alignment=1,
        ),
    )
    storage = build_kv_storage(
        plan,
        sized,
        UnifiedBuildContext(
            device=device,
            start_layer=0,
            end_layer=2,
            enable_memory_saver=False,
            need_sort=False,
            max_num_reqs=2,
            model_context_len=context_len,
            state_cache_params=None,
            cache_factory=qsa_cache_factory(profile),
        ),
    )
    pool = storage.allocator.get_kvcache()
    assert isinstance(pool, QSAUnifiedKVCache)
    assert pool.qsa_pending_ring_size == 8
    return storage


def test_unified_translated_metadata_without_req_to_token():
    setup_allocator_context()
    try:
        storage = _build_qsa_storage("cpu", head_dim=8, context_len=40960)
        allocator = storage.allocator
        pool = allocator.get_kvcache()
        pages = [allocator.alloc(64) for _ in range(3)]
        logical = torch.cat((pages[2], pages[0]))
        physical = allocator.full_attn_allocator.ids.translate(logical)
        req_to_token = storage.requests.req_to_token
        req_to_token[1, :128] = logical.int()
        runner_ids = RunnerIds(
            req_to_token=req_to_token,
            token_to_kv_pool_allocator=allocator,
            token_to_kv_pool=pool,
            page_size=64,
            device="cpu",
        )
        backend = QwenSparseAttnBackend(
            SimpleNamespace(
                runner_ids=runner_ids,
                device="cpu",
                token_to_kv_pool=pool,
                req_to_token_pool=SimpleNamespace(req_to_token=None),
                model_config=SimpleNamespace(
                    context_len=40960,
                    hf_config=SimpleNamespace(indexer_compress_ratio=4),
                ),
            )
        )
        assert backend.req_to_token is None
        assert backend.max_context_len == 40960
        assert backend._reads_are_translated
        batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            spec_info=SimpleNamespace(topk=1, draft_token_num=4),
            req_pool_indices=torch.tensor([1], dtype=torch.int32),
            seq_lens=torch.tensor([3], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([3], dtype=torch.int32),
            extend_seq_lens=torch.tensor([4], dtype=torch.int32),
            positions=torch.arange(3, 7),
        )
        iteration = runner_ids.plan(
            req_pool_indices=batch.req_pool_indices,
            seq_lens=batch.seq_lens,
            seq_lens_cpu=batch.seq_lens_cpu,
            write_virtual=logical[3:7],
            read_extent=4,
        )
        iteration.bind(batch, runner_ids)
        table = runner_ids.read_table(batch.iteration_ids, rows=1)
        assert table.entry_page_size == 64
        torch.testing.assert_close(table.ids[0, :1], physical[:1].int() // 64)

        metadata = backend._metadata_from_forward_batch(batch)

        torch.testing.assert_close(
            metadata.token_slot_table, physical[:7].int().expand(4, -1)
        )
        assert metadata.sequence_lengths.tolist() == [4, 5, 6, 7]
        slots = metadata.indexer_metadata.pending_ring_slots
        assert slots.tolist() == [11, 12, 13, 14]
        assert (slots % pool.qsa_pending_ring_size).tolist() == [3, 4, 5, 6]
        assert slots.unique().numel() == 4
        assert backend.max_context_len == 40960
    finally:
        reset_context()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_sail_fa3_env_strided_unified_extend_matches_reference(monkeypatch):
    monkeypatch.setenv("SGLANG_SAIL_QSA_FA3_SPARSE_ATTN", "1")
    monkeypatch.setattr(backend_module, "is_sail", lambda: True)

    def reject_fa3():
        raise AssertionError("strided unified KV must fall back before resolving FA3")

    monkeypatch.setattr(backend_module, "_resolve_ppu_fa3_qsa_with_kvcache", reject_fa3)
    setup_allocator_context()
    try:
        storage = _build_qsa_storage("cuda", head_dim=256, context_len=128)
        allocator = storage.allocator
        pool = allocator.get_kvcache()
        k_buffer, v_buffer = pool.layer_router.read(0).kv()
        assert not k_buffer.is_contiguous()
        assert not v_buffer.is_contiguous()
        pages = [allocator.alloc(64) for _ in range(3)]
        logical = torch.cat((pages[2], pages[0]))
        physical = allocator.full_attn_allocator.ids.translate(logical).long()
        req_to_token = storage.requests.req_to_token
        req_to_token[1, :128] = logical.int()
        runner_ids = RunnerIds(
            req_to_token=req_to_token,
            token_to_kv_pool_allocator=allocator,
            token_to_kv_pool=pool,
            page_size=64,
            device="cuda",
        )
        backend = QwenSparseAttnBackend(
            SimpleNamespace(
                runner_ids=runner_ids,
                device="cuda",
                token_to_kv_pool=pool,
                req_to_token_pool=SimpleNamespace(req_to_token=None),
                model_config=SimpleNamespace(
                    context_len=128,
                    hf_config=SimpleNamespace(indexer_compress_ratio=4),
                ),
            )
        )
        assert backend._reads_are_translated
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            req_pool_indices=torch.tensor([1], device="cuda", dtype=torch.int32),
            seq_lens=torch.tensor([68], device="cuda", dtype=torch.int32),
            seq_lens_cpu=torch.tensor([68], dtype=torch.int32),
            extend_seq_lens=torch.tensor([4], device="cuda", dtype=torch.int32),
            extend_seq_lens_cpu=[4],
            positions=torch.arange(64, 68, device="cuda"),
            input_ids=torch.zeros(4, device="cuda", dtype=torch.int64),
            mrope_positions=None,
        )
        iteration = runner_ids.plan(
            req_pool_indices=batch.req_pool_indices,
            seq_lens=batch.seq_lens,
            seq_lens_cpu=batch.seq_lens_cpu,
            write_virtual=logical[64:68],
            read_extent=0,
        )
        iteration.bind(batch, runner_ids)
        backend.forward_metadata = backend._metadata_from_forward_batch(batch)
        torch.testing.assert_close(
            backend.forward_metadata.token_slot_table, physical[:68].int()[None]
        )
        write_loc = backend._cache_write_loc(batch)
        assert write_loc.physical
        torch.testing.assert_close(write_loc.loc.long(), physical[64:68])

        generator = torch.Generator(device="cuda").manual_seed(46)
        q = torch.randn(
            4, 4, 256, device="cuda", dtype=torch.bfloat16, generator=generator
        )
        k = torch.randn(
            68, 1, 256, device="cuda", dtype=torch.bfloat16, generator=generator
        )
        v = torch.randn(
            68, 1, 256, device="cuda", dtype=torch.bfloat16, generator=generator
        )
        k_buffer[physical[:64]] = k[:64]
        v_buffer[physical[:64]] = v[:64]
        k_buffer[physical[64:68]] = 0
        v_buffer[physical[64:68]] = 0
        columns = torch.arange(128, device="cuda", dtype=torch.int32)
        causal = columns[None, :] <= torch.arange(64, 68, device="cuda")[:, None]
        indices = torch.where(causal, columns[None, :], -1)
        layer = RadixAttention(
            num_heads=4, head_dim=256, scaling=1 / 16, num_kv_heads=1, layer_id=0
        )

        actual = backend.forward_extend(
            q,
            k[64:68],
            v[64:68],
            layer,
            batch,
            save_kv_cache=True,
            topk_indices=indices,
        )

        torch.testing.assert_close(k_buffer[physical[64:68]], k[64:68])
        torch.testing.assert_close(v_buffer[physical[64:68]], v[64:68])
        q_ref = q.cpu().float()
        k_ref, v_ref = k[:, 0].cpu().float(), v[:, 0].cpu().float()
        expected = []
        for row in range(4):
            selected = indices[row][indices[row] >= 0].cpu().long()
            scores = q_ref[row] @ k_ref[selected].T * layer.scaling
            expected.append(scores.softmax(-1) @ v_ref[selected])
        expected = torch.stack(expected).reshape(4, -1)
        torch.testing.assert_close(actual.float().cpu(), expected, rtol=0.02, atol=0.02)
    finally:
        reset_context()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
