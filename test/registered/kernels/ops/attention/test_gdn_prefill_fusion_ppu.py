"""PPU scan64 fusion numerics, state and static Graph replay regression without PLA."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=240, suite="extra-test-1-gpu-ppu")

torch = pytest.importorskip("torch")
from sglang.srt.utils.device import is_sail

if not is_sail() or not torch.cuda.is_available():
    pytest.skip("SAIL PPU is required", allow_module_level=True)

from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule
from sglang.kernels.ops.attention.fla.chunk_fwd import chunk_gated_delta_rule_fwd_intra
from sglang.kernels.ops.attention.fla.cumsum import chunk_local_cumsum
from sglang.kernels.ops.attention.fla.gdn_chunk_kkt_solve_wu import (
    gdn_chunk_kkt_solve_wu,
)
from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd
from sglang.kernels.ops.attention.fla.layernorm_gated import rms_norm_gated
from sglang.kernels.ops.attention.gdn_conv_gates_prefix_unified import (
    gdn_conv_gates_prefix_unified,
)
from sglang.kernels.ops.attention.linear.fused_gdn_gating import fused_gdn_gating
from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn
from sglang.srt.environ import envs
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
)
from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
from sglang.srt.layers.attention.linear.gdn_prefill_graph import GDNPrefillGraphMetadata
from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_utils.prefill_graph import prefill_graph_scope

LENGTHS = [[1], [31], [32], [33], [63], [64], [65], [0, 1, 2, 0, 65], [3, 65, 1]]


def inputs(lengths, q_heads=2, v_heads=4):
    torch.manual_seed(42)
    tokens = sum(lengths)
    channels = (2 * q_heads + v_heads) * 128
    projection = torch.randn(
        tokens, channels + 2 * v_heads + 16, device="cuda", dtype=torch.bfloat16
    )
    weight_storage = torch.randn(channels * 2, 8, device="cuda", dtype=torch.bfloat16)
    conv_storage = torch.randn(
        2 * (len(lengths) + 2), channels * 2, 6, device="cuda", dtype=torch.bfloat16
    )
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)
    return SimpleNamespace(
        lengths=lengths,
        q_heads=q_heads,
        v_heads=v_heads,
        x=projection[:, :channels],
        a=projection[:, channels : channels + v_heads],
        b=projection[:, channels + v_heads : channels + 2 * v_heads],
        weight=weight_storage[::2, ::2],
        A_log=torch.full((v_heads,), -3.0, device="cuda", dtype=torch.float32),
        dt_bias=torch.randn(v_heads, device="cuda", dtype=torch.bfloat16),
        conv_storage=conv_storage,
        cu=torch.tensor(cu, device="cuda", dtype=torch.int32),
        slots=torch.arange(len(lengths), 0, -1, device="cuda", dtype=torch.int64),
        history=torch.tensor(
            [i % 2 == 0 for i in range(len(lengths))], device="cuda", dtype=torch.bool
        ),
        chunks=torch.tensor(
            [
                (i, j)
                for i, length in enumerate(lengths)
                for j in range((length + 63) // 64)
            ],
            device="cuda",
            dtype=torch.int32,
        ).reshape(-1, 2),
    )


def conv_view(storage):
    return storage[::2, ::2, ::2]


def native_inputs(data, state):
    y = causal_conv1d_fn(
        data.x.transpose(0, 1),
        data.weight,
        None,
        conv_states=state,
        query_start_loc=data.cu,
        cache_indices=data.slots,
        has_initial_state=data.history,
        seq_lens_cpu=data.lengths,
        activation="silu",
        validate_data=False,
    ).transpose(0, 1)
    q, k, v = y.split([data.q_heads * 128, data.q_heads * 128, data.v_heads * 128], -1)
    q = q.reshape(1, len(data.x), data.q_heads, 128)
    k = k.reshape_as(q)
    v = v.reshape(1, len(data.x), data.v_heads, 128)
    g, beta = fused_gdn_gating(data.A_log, data.a, data.b, data.dt_bias)
    return q, k, v, beta, g


def fused_inputs(data, state):
    return gdn_conv_gates_prefix_unified(
        data.x,
        data.a,
        data.b,
        data.weight,
        data.A_log,
        data.dt_bias,
        conv_state=state,
        cu_seqlens=data.cu,
        cache_indices=data.slots,
        has_initial_state=data.history,
        chunk_indices=data.chunks,
        q_heads=data.q_heads,
        k_heads=data.q_heads,
        v_heads=data.v_heads,
        prefix_chunk_size=64,
    )


def scan(g, data):
    return chunk_local_cumsum(
        g, chunk_size=64, cu_seqlens=data.cu, chunk_indices=data.chunks
    )


def close(actual, expected, atol=2e-3, rtol=1e-2):
    torch.testing.assert_close(actual.float(), expected.float(), atol=atol, rtol=rtol)


@pytest.mark.parametrize("lengths", LENGTHS)
def test_conv_gates_prefix_and_history(lengths):
    data = inputs(lengths)
    readonly = [
        data.x,
        data.a,
        data.b,
        data.weight,
        data.A_log,
        data.dt_bias,
        data.cu,
        data.slots,
        data.history,
        data.chunks,
    ]
    snapshots = [tensor.clone() for tensor in readonly]
    native_storage, fused_storage = data.conv_storage.clone(), data.conv_storage.clone()
    q, k, v, beta, g = native_inputs(data, conv_view(native_storage))
    actual = fused_inputs(data, conv_view(fused_storage))
    expected = (
        l2norm_fwd(q.contiguous()),
        l2norm_fwd(k.contiguous()),
        v.contiguous(),
        beta,
        scan(g, data),
    )
    for i, (got, want) in enumerate(zip(actual, expected)):
        close(got, want, atol=2e-2 if i == 2 else 2e-3)
    torch.testing.assert_close(actual[3], beta, atol=0, rtol=0)
    close(actual[4], expected[4], atol=2e-5, rtol=2e-5)
    assert torch.equal(fused_storage, native_storage)
    written = torch.zeros_like(fused_storage, dtype=torch.bool)
    for seq, length in enumerate(lengths):
        if length:
            written[2 * (len(lengths) - seq), ::2, ::2] = True
    assert torch.equal(fused_storage[~written], data.conv_storage[~written])
    for tensor, snapshot in zip(readonly, snapshots):
        assert torch.equal(tensor, snapshot)


@pytest.mark.parametrize("q_heads,v_heads", [(2, 4), (4, 4), (16, 48)])
def test_kkt_solve_wu_matches_original_bf16_boundaries(q_heads, v_heads):
    data = inputs([1, 17, 63, 65], q_heads, v_heads)
    k = l2norm_fwd(
        torch.randn(1, len(data.x), q_heads, 128, device="cuda", dtype=torch.bfloat16)
    )
    v = torch.randn(1, len(data.x), v_heads, 128, device="cuda", dtype=torch.bfloat16)
    beta = torch.rand(1, len(data.x), v_heads, device="cuda").bfloat16().float()
    g = scan(-torch.rand_like(beta) * 0.05, data)
    w, u, _ = chunk_gated_delta_rule_fwd_intra(
        k, v, g, beta, cu_seqlens=data.cu, chunk_indices=data.chunks
    )
    fused_w, fused_u = gdn_chunk_kkt_solve_wu(
        k, v, g, beta, cu_seqlens=data.cu, chunk_indices=data.chunks
    )
    close(fused_w, w)
    close(fused_u, u, atol=1e-2)


def prefill(data, conv_state, ssm_state, conv, wu, output_norm=None, out=None):
    q, k, v, beta, g = (
        fused_inputs(data, conv_state) if conv else native_inputs(data, conv_state)
    )
    common = dict(
        initial_state=ssm_state,
        initial_state_indices=data.slots,
        cu_seqlens=data.cu,
        chunk_indices=data.chunks,
    )
    return chunk_gated_delta_rule(
        q,
        k,
        v,
        g,
        beta,
        use_qk_l2norm_in_kernel=not conv,
        g_is_cumsum=conv,
        use_fused_kkt_wu=wu,
        output_norm=output_norm,
        norm_out=out,
        **common,
    )


@pytest.mark.parametrize(
    "conv,wu,norm",
    [(bool(a), bool(b), bool(c)) for a in range(2) for b in range(2) for c in range(2)],
)
@pytest.mark.parametrize("lengths", [[1], [31, 32, 33, 63, 64, 65], [0, 1, 2, 0, 65]])
def test_full_chain_and_final_state(lengths, conv, wu, norm):
    data = inputs(lengths)
    state = (
        torch.randn(2 * (len(lengths) + 2), data.v_heads, 128, 128, device="cuda")
        * 0.01
    )
    actual_storage, ref_storage = state.clone(), state.clone()
    actual_state, ref_state = actual_storage[::2], ref_storage[::2]
    actual_conv, ref_conv = data.conv_storage.clone(), data.conv_storage.clone()
    z = torch.randn(
        len(data.x), data.v_heads + 1, 128, device="cuda", dtype=torch.bfloat16
    )[:, 1:]
    weight = torch.randn(128, device="cuda", dtype=z.dtype)
    raw, _, ref_h = prefill(data, conv_view(ref_conv), ref_state, False, False)
    expected = (
        rms_norm_gated(
            x=raw.reshape(-1, 128),
            weight=weight,
            bias=None,
            z=z,
            eps=1e-6,
            is_rms_norm=True,
            activation="sigmoid",
        ).view_as(raw)
        if norm
        else raw
    )
    norm_args = (z, weight, 1e-6) if norm else None
    actual, _, h = prefill(
        data, conv_view(actual_conv), actual_state, conv, wu, norm_args
    )
    close(actual, expected, atol=2e-2)
    close(h, ref_h, atol=2e-2)
    close(actual_state, ref_state, atol=2e-2)
    assert torch.equal(actual_conv, ref_conv)
    unused = torch.ones(len(state), device="cuda", dtype=torch.bool)
    unused[data.slots * 2] = False
    assert torch.equal(actual_storage[unused], state[unused])


@pytest.mark.parametrize("conv", [False, True])
@pytest.mark.parametrize("wu", [False, True])
@pytest.mark.parametrize(
    "lengths,q_heads,v_heads",
    [
        ([1], 2, 4),
        ([32], 2, 4),
        ([0, 31, 33, 64, 65], 2, 4),
        ([24], 8, 24),
        ([2048], 4, 12),
        ([2049], 4, 12),
    ],
)
def test_output_norm_matches_separate_norm_and_preserves_output_storage(
    lengths, q_heads, v_heads, conv, wu
):
    data = inputs(lengths, q_heads, v_heads)
    state = torch.randn(len(lengths) + 2, v_heads, 128, 128, device="cuda") * 0.01
    ref_state = state.clone()
    ref_conv = data.conv_storage.clone()
    z = torch.randn(len(data.x), v_heads + 1, 128, device="cuda", dtype=torch.bfloat16)[
        :, 1:
    ]
    weight = torch.randn(128, device="cuda", dtype=z.dtype)
    raw, _, _ = prefill(data, conv_view(ref_conv), ref_state, conv, wu)
    expected = rms_norm_gated(
        x=raw.reshape(-1, 128),
        weight=weight,
        bias=None,
        z=z,
        eps=1e-6,
        is_rms_norm=True,
        activation="sigmoid",
    ).view_as(raw)
    buffer = z.new_full((len(data.x) + 3, v_heads * 128), float("nan"))
    actual, _, _ = prefill(
        data,
        conv_view(data.conv_storage),
        state,
        conv,
        wu,
        (z, weight, 1e-6),
        buffer[: len(data.x)],
    )
    assert actual.data_ptr() == buffer.data_ptr()
    assert torch.isnan(buffer[len(data.x) :]).all()
    error = actual.float() - expected.float()
    print(
        f"Chunk output norm fusion max_abs={error.abs().max().item():.6g}, "
        f"rms={error.square().mean().sqrt().item():.6g}"
    )
    close(actual, expected, atol=1e-2, rtol=1e-2)
    assert torch.equal(state, ref_state)
    assert torch.equal(data.conv_storage, ref_conv)


@pytest.fixture
def static_graph_fusion_env(norm):
    with (
        envs.SGLANG_ENABLE_GDN_PREFILL_CHUNK_OUTPUT_NORM_FUSION.override(norm),
        envs.SGLANG_SAIL_PLA_CUDA.override(False),
    ):
        yield


@pytest.mark.parametrize(
    "conv,wu,norm",
    [(bool(a), bool(b), bool(c)) for a in range(2) for b in range(2) for c in range(2)],
)
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("capacity", [64, 160])
def test_static_graph_replay_keeps_conv_wu_and_ignores_output_norm(
    static_graph_fusion_env, conv, wu, norm, state_dtype, capacity
):
    """Static Graph fuses conv/WU; output norm flags do not change output or state."""
    long_chunk, tail = (33, 29) if capacity == 64 else (65, 63)
    data = inputs([long_chunk, 1, tail])
    channels = data.x.shape[1]
    projection = torch.zeros(
        capacity, channels + 2 * data.v_heads, device="cuda", dtype=torch.bfloat16
    )
    projection[:, :channels][: len(data.x)].copy_(data.x)
    projection[: len(data.x), channels : channels + data.v_heads].copy_(data.a)
    projection[: len(data.x), channels + data.v_heads :].copy_(data.b)
    x = projection[:, :channels]
    a = projection[:, channels : channels + data.v_heads]
    b = projection[:, channels + data.v_heads :]
    meta = GDNPrefillGraphMetadata.allocate(
        num_tokens=capacity,
        max_seqs_cap=128,
        track=False,
        cache_index_dtype=torch.int64,
        device=torch.device("cuda"),
    )
    meta.fill(
        extend_seq_lens=data.lengths,
        cache_indices=data.slots,
        extend_prefix_lens=data.history.long(),
        track_rows=None,
    )
    conv_storage = data.conv_storage.clone()
    initial_state = (
        torch.randn(10, data.v_heads, 128, 128, device="cuda", dtype=state_dtype) * 0.01
    )
    state = initial_state.clone()

    class Linear(GDNAttnBackend):
        def __init__(self):
            self.prefill_graph_metadata = meta

    linear = Linear()
    linear.fuse_prefill_conv_gates = conv
    linear.fuse_prefill_kkt_wu = wu
    linear.fuse_prefill_chunk_output_norm = norm
    linear.state_layer_cache = lambda _: SimpleNamespace(
        conv=[conv_view(conv_storage)], temporal=state[::2]
    )
    kernel = TritonGDNKernel()
    linear.kernel_dispatcher = SimpleNamespace(
        extend_kernel=kernel, extend=kernel.extend
    )

    class Hybrid(HybridLinearAttnBackend):
        def __init__(self):
            self.linear_attn_backend = linear

    backend = Hybrid()
    backend._is_full_attn = lambda *args: False
    layer = RadixLinearAttention(
        0,
        data.q_heads,
        data.q_heads,
        data.v_heads,
        128,
        128,
        128,
        conv_weights=data.weight,
        A_log=data.A_log,
        dt_bias=data.dt_bias,
    )
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        logical_forward_mode=ForwardMode.EXTEND,
        global_num_token_non_padded_cpu=capacity,
        out_cache_loc=torch.arange(capacity, device="cuda"),
    )

    assert linear._prefill_fusion_options(
        layer, batch, x, a, b, graph_metadata=meta
    ) == (conv, wu, False)
    assert not linear.can_fuse_chunk_output_norm(layer, batch, x, a, b, None)

    def run():
        return layer(batch, x, a, b)

    with (
        prefill_graph_scope(full_graph=False),
        patch(
            "sglang.srt.layers.radix_linear_attention.is_in_breakable_cuda_graph",
            return_value=True,
        ),
        patch(
            "sglang.srt.layers.radix_linear_attention.get_attn_backend",
            return_value=backend,
        ),
    ):
        for _ in range(3):
            run()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = run()
    addresses = [
        meta.packed.data_ptr(),
        meta.chunk_indices.data_ptr(),
        meta.chunk_offsets.data_ptr(),
        meta.cache_indices.data_ptr(),
        meta.has_initial_state.data_ptr(),
        output.data_ptr(),
    ]
    for lengths, slots, history in [
        ([tail, 1, long_chunk], [2, 3, 1], [True, False, True]),
        ([1, 0, 1], [3, 1, 2], [False, True, False]),
        ([0, 0, 0], [1, 3, 2], [False, False, False]),
        ([1, long_chunk, 0], [3, 2, 1], [True, False, True]),
        ([capacity, 0, 0], [2, 3, 1], [True, False, True]),
        ([0, capacity, 0], [3, 2, 1], [False, True, False]),
    ]:
        fresh = inputs(lengths)
        fresh.weight, fresh.A_log, fresh.dt_bias = data.weight, data.A_log, data.dt_bias
        total = sum(lengths)
        fresh.slots = torch.tensor(slots, device="cuda", dtype=torch.int64)
        fresh.history = torch.tensor(history, device="cuda", dtype=torch.bool)
        projection.zero_()
        x[:total].copy_(fresh.x)
        a[:total].copy_(fresh.a)
        b[:total].copy_(fresh.b)
        meta.fill(
            extend_seq_lens=lengths,
            cache_indices=fresh.slots,
            extend_prefix_lens=fresh.history.long(),
            track_rows=None,
        )
        conv_storage.copy_(data.conv_storage)
        state.copy_(initial_state)
        expected_conv, expected_state = data.conv_storage.clone(), initial_state.clone()
        expected = torch.zeros_like(output)
        if total:
            raw, _, _ = prefill(
                fresh, conv_view(expected_conv), expected_state[::2], False, False
            )
            expected[:, :total].copy_(raw)
        # Keep capture-time CPU counts; only device tables drive captured replay.
        graph.replay()
        torch.cuda.synchronize()
        close(output, expected, atol=2e-2, rtol=2e-2)
        assert torch.isfinite(output).all()
        assert torch.equal(output[:, total:], expected[:, total:])
        assert torch.equal(conv_storage, expected_conv)
        close(state, expected_state, atol=2e-2, rtol=2e-2)
        assert addresses == [
            meta.packed.data_ptr(),
            meta.chunk_indices.data_ptr(),
            meta.chunk_offsets.data_ptr(),
            meta.cache_indices.data_ptr(),
            meta.has_initial_state.data_ptr(),
            output.data_ptr(),
        ]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
