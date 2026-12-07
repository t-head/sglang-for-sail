# SPDX-License-Identifier: Apache-2.0
"""TC03 GDN Mega Fusion parity through the SGLang Decode and Verify paths."""

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.utils.device import is_sail
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=60, suite="extra-test-1-gpu-ppu")

BATCH, STATE_POOL, SNAPSHOT_POOL = 3, 5, 4
HEADS, VALUE_HEADS, WIDTH = 1, 3, 128
CHANNELS = (2 * HEADS + VALUE_HEADS) * WIDTH
SLOTS = (1, 3, 0)


@pytest.fixture
def fusion(monkeypatch):
    if not is_sail() or torch.cuda.get_device_capability() != (9, 0):
        if envs.SGLANG_SAIL_GDN_MEGA_FUSION_CUDA.get():
            pytest.fail("GDN mega fusion validation requires TC03 PPU")
        pytest.skip("GDN mega fusion requires TC03 PPU")

    # Missing native support is an error on TC03, regardless of the serving flag.
    from pla.decode import gdn

    from sglang.srt.model_executor.cuda_graph_config import (
        Backend,
        CudaGraphConfig,
        PhaseConfig,
    )
    from sglang.srt.runtime_context import get_context

    assert gdn.GDN_MEGA_FUSION_API_VERSION == 1
    assert gdn.gdn_mega_fusion_is_available()
    assert hasattr(gdn.GdnMegaFusionProjectionLayout, "ProjectedQkvzBa")
    launch = gdn.gdn_mega_fusion_forward_out
    calls = []

    def record(**kwargs):
        status = launch(**kwargs)
        assert status == gdn.GdnMegaFusionLaunchResult.Launched
        calls.append((kwargs["mode"], kwargs["projection_layout"]))
        return status

    monkeypatch.setattr(gdn, "gdn_mega_fusion_forward_out", record)
    torch.manual_seed(42)
    with (
        torch.inference_mode(),
        envs.SGLANG_SAIL_PLA_CUDA.override(True),
        get_context().override_server_args(
            linear_attn_backend="triton",
            cuda_graph_config=CudaGraphConfig(
                decode=PhaseConfig(backend=Backend.FULL, max_bs=BATCH)
            ),
        ),
    ):
        yield gdn, calls


def _sample(*shape, dtype=torch.bfloat16):
    return torch.randn(shape, device="cuda", dtype=dtype) * 0.125


def _device_int(values):
    return torch.tensor(values, dtype=torch.int32, device="cuda")


def _initial_state():
    return (
        _sample(1, STATE_POOL, CHANNELS, 3),
        _sample(1, STATE_POOL, VALUE_HEADS, WIDTH, WIDTH, dtype=torch.float32),
    )


def _layer():
    return SimpleNamespace(
        layer_id=0,
        bias=None,
        activation="silu",
        head_q_dim=WIDTH,
        head_k_dim=WIDTH,
        head_v_dim=WIDTH,
        num_q_heads=HEADS,
        num_k_heads=HEADS,
        num_v_heads=VALUE_HEADS,
        q_dim=HEADS * WIDTH,
        k_dim=HEADS * WIDTH,
        v_dim=VALUE_HEADS * WIDTH,
        A_log=_sample(VALUE_HEADS, dtype=torch.float32),
        dt_bias=_sample(VALUE_HEADS),
        conv_weights=_sample(CHANNELS, 4),
    )


def _backend(*, enabled, steps, initial, use_graph):
    from sglang.srt.layers.attention.linear.gdn_backend import (
        GDNAttnBackend,
        GDNKernelDispatcher,
        _GdnMegaFusionScratch,
    )
    from sglang.srt.layers.attention.linear.utils import LinearAttnKernelBackend
    from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
    from sglang.srt.mem_cache.memory_pool import MambaPool
    from sglang.srt.model_executor.forward_mode import ForwardMode

    conv, temporal = (tensor.clone() for tensor in initial)
    storage = (conv, temporal)
    if steps == 1:
        cache = MambaPool.State(conv=[conv], temporal=temporal)
        mode = ForwardMode.DECODE
    else:
        mode = ForwardMode.TARGET_VERIFY
        pool = object.__new__(MambaPool)
        pool.device = "cuda"
        windows, logical_windows = pool._allocate_deduplicated_conv_window(
            conv_shape=(CHANNELS, 3),
            num_mamba_layers=1,
            spec_state_size=SNAPSHOT_POOL - 1,
            speculative_num_draft_tokens=steps,
            conv_dtype=conv.dtype,
        )
        snapshots = temporal.new_zeros(
            (1, SNAPSHOT_POOL, steps, VALUE_HEADS, WIDTH, WIDTH)
        )
        cache = MambaPool.SpeculativeState(
            conv=[conv],
            temporal=temporal,
            intermediate_conv_window=[logical_windows],
            intermediate_ssm=snapshots,
        )
        storage += (windows, snapshots)

    rows = _device_int(range(BATCH))
    slots = _device_int(SLOTS)
    offsets = _device_int(range(0, BATCH * steps + 1, steps))
    batch = SimpleNamespace(
        batch_size=BATCH,
        forward_mode=mode,
        logical_forward_mode=mode,
        input_ids=rows.new_zeros((BATCH * steps,)),
        req_pool_indices=rows,
        spec_info=SimpleNamespace(draft_token_num=steps, ragged_verify_layout=None),
        tbo_parent_token_range=None,
        multi_item_delimiter_indices=None,
        mamba_track_mask=None,
    )
    backend = object.__new__(GDNAttnBackend)
    with envs.SGLANG_SAIL_GDN_MEGA_FUSION_CUDA.override(enabled):
        triton = LinearAttnKernelBackend.TRITON
        backend.kernel_dispatcher = GDNKernelDispatcher(triton, triton, triton)
    backend.state_pool = SimpleNamespace(
        mamba_cache=cache,
        enable_linear_replayssm=False,
        enable_linear_replayssm_spec=False,
        replayssm_is_kda=False,
        replayssm_cache_base=None,
        replayssm_spec_fold=False,
    )
    backend.req_to_token_pool = SimpleNamespace(size=SNAPSHOT_POOL - 1)
    backend.state_layer_cache = cache.at_layer_idx
    backend.topk = 1
    backend.mis_metadata = None
    backend.verify_intermediate_state_indices = rows
    backend._use_strided_target_verify_qkv = True
    backend._gdn_mega_graph_max_bs = BATCH
    backend._gdn_mega_graph_max_tokens = BATCH * steps
    backend._gdn_mega_graph_scratch = _GdnMegaFusionScratch()
    backend._gdn_mega_eager_scratch = _GdnMegaFusionScratch()
    backend._gdn_mega_warmup_slots = None
    backend.cached_cuda_graph_decode_query_start_loc = offsets
    backend.cached_cuda_graph_verify_query_start_loc = offsets
    backend.forward_metadata = ForwardMetadata(
        query_start_loc=offsets.clone(), mamba_cache_indices=slots
    )
    backend._prepare_gdn_mega_fusion(batch, graph=use_graph, in_capture=use_graph)
    assert (backend.forward_metadata.gdn_mega_fusion_buffers is not None) == enabled

    def reset():
        for target, source in zip(storage[:2], initial):
            target.copy_(source)
        for scratch in storage[2:]:
            scratch.zero_()

    return backend, batch, cache, reset


def _run(backend, batch, forward, reset, use_graph, steps):
    if not use_graph:
        return forward()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        forward()  # Compile fallback kernels and allocate fusion scratch.
    torch.cuda.current_stream().wait_stream(stream)
    reset()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        backend.init_forward_metadata_in_graph(batch)
        out = forward()
    metadata = backend.forward_metadata
    metadata.query_start_loc[-1] = (BATCH - 1) * steps
    readers = backend._gdn_mega_graph_scratch.readers
    for slot_ids in ((1, 3, -1), (4, 2, -1)):
        reset()
        metadata.mamba_cache_indices.copy_(_device_int(slot_ids))
        if readers is not None:
            readers.fill_(11)
        graph.replay()
        if readers is not None:
            assert torch.count_nonzero(readers) == 0
    torch.cuda.synchronize()
    return out


@pytest.mark.parametrize("use_graph", [False, True])
def test_packed_decode_parity(fusion, use_graph):
    api, calls = fusion
    initial, layer = _initial_state(), _layer()
    qkv = _sample(BATCH, CHANNELS)
    a, b = (_sample(BATCH, VALUE_HEADS) for _ in range(2))
    results = []
    for enabled in (False, True):
        backend, batch, cache, reset = _backend(
            enabled=enabled, steps=1, initial=initial, use_graph=use_graph
        )
        out = _run(
            backend,
            batch,
            lambda: backend.forward_decode(layer, batch, qkv, a, b),
            reset,
            use_graph,
            1,
        ).reshape(BATCH, VALUE_HEADS, WIDTH)
        results.append((out, cache.conv[0], cache.temporal))

    assert calls == [
        (api.GdnMegaFusionMode.Decode, api.GdnMegaFusionProjectionLayout.PackedQkv)
    ] * (2 if use_graph else 1)
    (reference, ref_conv, ref_ssm), (out, conv, ssm) = results
    active = BATCH - int(use_graph)
    torch.testing.assert_close(out[:active], reference[:active], atol=0.002, rtol=0.01)
    assert torch.equal(conv.view(torch.uint8), ref_conv.view(torch.uint8))
    torch.testing.assert_close(ssm, ref_ssm, atol=0.002, rtol=0.01)
    if use_graph:
        assert torch.count_nonzero(out[active:]) == 0


@pytest.mark.parametrize("use_graph", [False, True])
def test_qwen35_multirow_decode_parity(fusion, monkeypatch, use_graph):
    from sglang.kernels.ops.attention.fla.layernorm_gated import RMSNorm
    from sglang.srt.models import qwen3_5

    api, calls = fusion
    monkeypatch.setattr(qwen3_5, "_gdn_decode_fused_proj_conv", True)
    layer = _layer()
    initial = _initial_state()
    # QKVZ and BA have independent row pitches. The Z view is 3D and strided.
    projected_width = CHANNELS + layer.v_dim
    qkvz = _sample(BATCH, projected_width + 4)[:, :projected_width]
    ba = _sample(BATCH, 2 * VALUE_HEADS + 3)[:, : 2 * VALUE_HEADS]
    norm = RMSNorm(WIDTH, device="cuda", dtype=torch.bfloat16).eval()

    class RowProjection(torch.nn.Linear):
        def forward(self, x):
            return super().forward(x), None

    out_proj = RowProjection(
        layer.v_dim, 64, bias=False, device="cuda", dtype=torch.bfloat16
    )
    results = []
    for enabled in (False, True):
        backend, batch, cache, reset = _backend(
            enabled=enabled, steps=1, initial=initial, use_graph=use_graph
        )
        module = object.__new__(qwen3_5.Qwen3_5GatedDeltaNet)
        torch.nn.Module.__init__(module)
        module.num_k_heads, module.num_v_heads = HEADS, VALUE_HEADS
        module.attn_tp_size = 1
        module.norm, module.out_proj = norm, out_proj
        module._forward_input_proj = lambda _: (qkvz, ba)

        def attention(batch, **kwargs):
            out, z = backend.forward_decode(layer, batch, **kwargs)
            if enabled:
                assert z.shape == (BATCH, VALUE_HEADS, WIDTH)
                assert z.stride() == (qkvz.stride(0), WIDTH, 1)
                assert z.data_ptr() == qkvz[:, CHANNELS:].data_ptr()
            return out, z

        module.attn = attention
        out = _run(backend, batch, lambda: module(qkvz, batch), reset, use_graph, 1)
        assert out.shape == (BATCH, 64)
        results.append((out, cache.conv[0], cache.temporal))

    assert calls == [
        (
            api.GdnMegaFusionMode.Decode,
            api.GdnMegaFusionProjectionLayout.ProjectedQkvzBa,
        )
    ] * (2 if use_graph else 1)
    (reference, ref_conv, ref_ssm), (out, conv, ssm) = results
    active = BATCH - int(use_graph)
    torch.testing.assert_close(out[:active], reference[:active], atol=0.002, rtol=0.01)
    assert torch.equal(conv.view(torch.uint8), ref_conv.view(torch.uint8))
    torch.testing.assert_close(ssm, ref_ssm, atol=0.002, rtol=0.01)
    if use_graph:
        assert torch.count_nonzero(out[active:]) == 0


@pytest.mark.parametrize("steps", [3, 4, 5])
@pytest.mark.parametrize("use_graph", [False, True])
def test_verify_forward_extend_and_commit_parity(fusion, steps, use_graph):
    from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
        scatter_mamba_states_after_mtp_verify,
    )

    api, calls = fusion
    layer = _layer()
    initial = _initial_state()
    qkv = _sample(BATCH * steps, CHANNELS)
    a, b = (_sample(BATCH * steps, VALUE_HEADS) for _ in range(2))
    active = BATCH - int(use_graph)
    accepted = _device_int([0, steps - 2, steps - 1][:active])
    results = []
    for enabled in (False, True):
        backend, batch, cache, reset = _backend(
            enabled=enabled, steps=steps, initial=initial, use_graph=use_graph
        )
        out = _run(
            backend,
            batch,
            lambda: backend.forward_extend(layer, batch, qkv, a, b),
            reset,
            use_graph,
            steps,
        ).reshape(BATCH, steps, VALUE_HEADS, WIDTH)
        windows = cache.intermediate_conv_window[0][0]
        snapshots = cache.intermediate_ssm[0]
        if enabled:
            assert torch.equal(
                cache.conv[0].view(torch.uint8), initial[0].view(torch.uint8)
            )
            assert torch.equal(cache.temporal, initial[1])
            assert backend._gdn_mega_graph_scratch.readers is None
            assert backend._gdn_mega_eager_scratch.readers is None
            assert torch.count_nonzero(windows[active:]) == 0
            assert torch.count_nonzero(snapshots[active:]) == 0
            assert torch.count_nonzero(out[active:]) == 0

        scatter_mamba_states_after_mtp_verify(
            cache,
            backend.forward_metadata.mamba_cache_indices[:active],
            accepted,
            None,
            None,
        )
        results.append((out[:active], windows[:active], snapshots[:active], cache))

    assert calls == [
        (api.GdnMegaFusionMode.Verify, api.GdnMegaFusionProjectionLayout.PackedQkv)
    ] * (2 if use_graph else 1)
    (
        (reference, ref_windows, ref_snapshots, ref_cache),
        (out, windows, snapshots, cache),
    ) = results
    torch.testing.assert_close(out, reference, atol=0.002, rtol=0.01)
    # Dedupe views overlap across steps. Compare BF16 values for all live rows.
    assert torch.equal(windows, ref_windows)
    torch.testing.assert_close(snapshots, ref_snapshots, atol=0.002, rtol=0.01)
    assert torch.equal(
        cache.conv[0].view(torch.uint8), ref_cache.conv[0].view(torch.uint8)
    )
    torch.testing.assert_close(
        cache.temporal, ref_cache.temporal, atol=0.002, rtol=0.01
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
