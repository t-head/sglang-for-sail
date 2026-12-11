# SPDX-License-Identifier: Apache-2.0
"""CPU-only contracts for optional GDN mega fusion; no device stack required."""

from __future__ import annotations

import ast
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Optional
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ROOT = Path(__file__).resolve().parents[5]
BACKEND = ROOT / "python/sglang/srt/layers/attention/linear/gdn_backend.py"
METADATA = ROOT / "python/sglang/srt/layers/attention/mamba/mamba2_metadata.py"
PROJECTION = ROOT / "python/sglang/kernels/ops/attention/triton_gdn_fused_proj.py"
IDLE = object()


def load_nodes(path, names, context, owner=None):
    nodes = ast.parse(path.read_text()).body
    if owner is not None:
        nodes = next(
            n for n in nodes if isinstance(n, ast.ClassDef) and n.name == owner
        ).body
    nodes = [
        n
        for n in nodes
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names
    ]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), context)


def environment(master=True, enabled=True, tuple_decode=False):
    flag = lambda value: SimpleNamespace(get=lambda: value)
    context = dict(
        __name__=__name__,
        torch=torch,
        dataclass=dataclass,
        Optional=Optional,
        is_sail=lambda: True,
        rank0_log=Mock(),
        ForwardMode=SimpleNamespace(IDLE=IDLE),
        Backend=SimpleNamespace(FULL="full"),
        get_exec=lambda: SimpleNamespace(
            graph=SimpleNamespace(
                cuda_graph_config=SimpleNamespace(
                    decode=SimpleNamespace(backend="full")
                )
            )
        ),
        envs=SimpleNamespace(
            SGLANG_SAIL_PLA_CUDA=flag(master),
            SGLANG_SAIL_GDN_MEGA_FUSION_CUDA=flag(enabled),
            SGLANG_ENABLE_GDN_DECODE_FUSED_PROJ_CONV=flag(tuple_decode),
        ),
    )
    load_nodes(METADATA, {"GdnMegaFusionBuffers"}, context)
    load_nodes(BACKEND, {"_probe_gdn_mega_fusion", "_GdnMegaFusionScratch"}, context)
    load_nodes(PROJECTION, {"qwen3_5_gdn_prefill_projection_views"}, context)
    load_nodes(
        BACKEND,
        {
            "_prepare_gdn_mega_fusion",
            "_try_gdn_mega_fusion",
            "init_forward_metadata_in_graph",
            "forward_decode",
        },
        context,
        owner="GDNAttnBackend",
    )
    return context


def api():
    return SimpleNamespace(
        GDN_MEGA_FUSION_API_VERSION=1,
        gdn_mega_fusion_is_available=Mock(return_value=True),
        gdn_mega_fusion_forward_out=Mock(return_value=1),
        GdnMegaFusionMode=SimpleNamespace(Decode=0, Verify=1),
        GdnMegaFusionProjectionLayout=SimpleNamespace(PackedQkv=0),
        GdnMegaFusionTokenLayout=SimpleNamespace(FixedPhysicalRows=0),
        GdnMegaFusionLaunchResult=SimpleNamespace(Unsupported=0, Launched=1),
    )


def probe(context, value):
    pla = ModuleType("pla")
    pla.__path__ = []
    decode = ModuleType("pla.decode")
    decode.gdn = value
    with patch.dict(sys.modules, {"pla": pla, "pla.decode": decode}):
        return context["_probe_gdn_mega_fusion"]()


@pytest.mark.parametrize(
    "master,enabled", [(False, False), (False, True), (True, False)]
)
def test_switches_decline_without_symbol_probe(master, enabled):
    context, native = environment(master, enabled), api()
    assert probe(context, native) is None
    native.gdn_mega_fusion_is_available.assert_not_called()


def test_optional_api_probe_supports_old_wheels():
    context, native = environment(), api()
    assert probe(context, object()) is None
    assert probe(context, native) is native
    native.gdn_mega_fusion_is_available.assert_called_once_with()


def request(steps=1, tuple_decode=False, batch=2, h=1, hv=2):
    context, native = environment(tuple_decode=tuple_decode), api()
    channels = (2 * h + hv) * 128
    cache = SimpleNamespace(
        temporal=torch.zeros(1, 8, hv, 128, 128),
        conv=[torch.zeros(1, 8, channels, 3, dtype=torch.bfloat16)],
    )
    pool = SimpleNamespace(
        mamba_cache=cache,
        enable_linear_replayssm=False,
        enable_linear_replayssm_spec=False,
    )
    meta = SimpleNamespace(
        query_start_loc=torch.arange(0, batch * steps + 1, steps, dtype=torch.int32),
        mamba_cache_indices=torch.arange(batch, dtype=torch.int32),
        gdn_mega_fusion_buffers=None,
        has_mamba_track_mask=False,
        replayssm_write_pos=None,
        retrieve_parent_token=None,
        replayssm_force_flush=None,
    )
    backend = SimpleNamespace(
        forward_metadata=meta,
        topk=1,
        req_to_token_pool=SimpleNamespace(size=8, mamba_pool=pool),
        state_pool=pool,
        kernel_dispatcher=SimpleNamespace(pla_mega_fusion=native),
        _gdn_mega_graph_max_bs=8,
        _gdn_mega_graph_max_tokens=8 * steps,
        _gdn_mega_graph_scratch=context["_GdnMegaFusionScratch"](),
        _gdn_mega_eager_scratch=context["_GdnMegaFusionScratch"](),
        _gdn_mega_warmup_slots=None,
        cached_cuda_graph_decode_query_start_loc=torch.arange(9, dtype=torch.int32),
        cached_cuda_graph_verify_query_start_loc=torch.arange(
            0, 8 * steps + 1, steps, dtype=torch.int32
        ),
    )
    mode = SimpleNamespace(
        is_decode=lambda: steps == 1, is_target_verify=lambda: steps > 1
    )
    fb = SimpleNamespace(
        batch_size=batch,
        input_ids=torch.zeros(batch * steps),
        logical_forward_mode=mode,
        spec_info=SimpleNamespace(
            draft_token_num=steps,
            ragged_verify_layout=None,
            retrieve_next_token=torch.arange(steps),
            retrieve_next_sibling=torch.full((steps,), -1),
        ),
        multi_item_delimiter_indices=None,
        tbo_parent_token_range=None,
        mamba_track_mask=None,
        _original_batch_size=None,
        _original_num_tokens=None,
        _original_forward_mode=None,
    )
    layer = SimpleNamespace(
        layer_id=0,
        bias=None,
        activation="silu",
        head_q_dim=128,
        head_k_dim=128,
        head_v_dim=128,
        num_q_heads=h,
        num_k_heads=h,
        num_v_heads=hv,
        q_dim=h * 128,
        k_dim=h * 128,
        v_dim=hv * 128,
        A_log=torch.zeros(hv),
        dt_bias=torch.zeros(hv, dtype=torch.bfloat16),
        conv_weights=torch.zeros(channels, 4, dtype=torch.bfloat16),
    )
    args = dict(
        layer=layer,
        mixed_qkv=torch.zeros(batch * steps, channels, dtype=torch.bfloat16),
        a=torch.zeros(batch * steps, hv, dtype=torch.bfloat16),
        b=torch.zeros(batch * steps, hv, dtype=torch.bfloat16),
        conv_state=cache.conv[0][0],
        ssm_state=cache.temporal[0],
        slots=meta.mamba_cache_indices,
    )
    return context, backend, fb, native, args


def prepare(context, backend, fb, graph=False):
    context["_prepare_gdn_mega_fusion"](backend, fb, graph=graph, in_capture=graph)
    return backend.forward_metadata.gdn_mega_fusion_buffers


def call(context, backend, args, capturing=False):
    with patch.object(
        torch.cuda, "is_current_stream_capturing", return_value=capturing
    ):
        return context["_try_gdn_mega_fusion"](
            backend, buffers=backend.forward_metadata.gdn_mega_fusion_buffers, **args
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("_original_batch_size", 1),
        ("_original_num_tokens", 1),
        ("_original_forward_mode", IDLE),
        ("num_padding", 1),
    ],
)
def test_eager_padding_declines_before_allocation(field, value):
    context, backend, fb, native, _ = request()
    setattr(fb, field, value)
    with patch.object(torch, "empty", side_effect=AssertionError("padding allocation")):
        assert prepare(context, backend, fb) is None
    native.gdn_mega_fusion_forward_out.assert_not_called()


def test_tuple_decode_prepares_no_buffers_or_clear():
    context, backend, fb, native, args = request(tuple_decode=True)
    prepare(context, backend, fb, graph=True)
    args["mixed_qkv"] = (args["mixed_qkv"], args["a"])
    assert call(context, backend, args) is None
    with patch.object(torch.Tensor, "zero_", side_effect=AssertionError("tuple clear")):
        context["init_forward_metadata_in_graph"](backend, fb)
    scratch = backend._gdn_mega_graph_scratch
    assert scratch.output is scratch.readers is None
    native.gdn_mega_fusion_forward_out.assert_not_called()


@pytest.mark.parametrize("steps", [3, 4, 5])
def test_linear_eagle_traversal_is_eligible_and_verify_has_no_readers(steps):
    context, backend, fb, native, args = request(steps)
    buffers = prepare(context, backend, fb)
    assert buffers.query_start_loc is backend.forward_metadata.query_start_loc
    scratch = backend._gdn_mega_eager_scratch
    scratch.readers = torch.full((512,), 17, dtype=torch.int32)
    context["init_forward_metadata_in_graph"](backend, fb)
    assert call(context, backend, args) is not None
    assert native.gdn_mega_fusion_forward_out.call_args.kwargs["conv_readers"] is None
    assert torch.all(scratch.readers == 17)
    backend.topk = 2
    assert prepare(context, backend, fb) is None


@pytest.mark.parametrize("graph", [False, True])
def test_scratch_is_shared_across_layers_shapes_and_recapture(graph):
    context, backend, fb, native, args = request(3)
    prepare(context, backend, fb, graph)
    first = call(context, backend, args)
    scratch = (
        backend._gdn_mega_graph_scratch if graph else backend._gdn_mega_eager_scratch
    )
    storage = scratch.output
    first.fill_(3)
    for layer in range(24):
        prepare(context, backend, fb, graph)
        args["layer"].layer_id = layer
        with patch.object(
            torch, "empty", side_effect=AssertionError("scratch reallocation")
        ):
            current = call(context, backend, args, capturing=graph)
        assert current.data_ptr() == first.data_ptr()
        current.fill_(layer)
    assert scratch.output is storage and torch.all(first == 23)
    other = request(3)
    prepare(other[0], other[1], other[2], graph)
    assert call(other[0], other[1], other[4]).data_ptr() != first.data_ptr()


def test_decode_has_one_shared_reader_and_capture_preserves_slots():
    context, backend, fb, native, args = request()
    prepare(context, backend, fb, graph=True)
    call(context, backend, args)
    scratch = backend._gdn_mega_graph_scratch
    readers = scratch.readers
    assert torch.all(native.gdn_mega_fusion_forward_out.call_args.kwargs["slots"] == -1)
    for _ in range(4):
        prepare(context, backend, fb, graph=True)
        readers.fill_(11)
        context["init_forward_metadata_in_graph"](backend, fb)
        assert torch.all(readers == 11)
        with patch.object(
            torch, "empty", side_effect=AssertionError("capture allocation")
        ):
            assert call(context, backend, args, capturing=True) is not None
        assert torch.count_nonzero(readers[:128]) == 0
        with patch.object(
            torch.Tensor, "zero_", side_effect=AssertionError("duplicate graph clear")
        ):
            assert call(context, backend, args, capturing=True) is not None
        assert scratch.readers is readers
        assert (
            native.gdn_mega_fusion_forward_out.call_args.kwargs["slots"]
            is args["slots"]
        )


def test_decode_scratch_is_bounded_and_eager_growth_preserves_graph_storage():
    context, backend, fb, _, args = request(batch=1)
    backend.req_to_token_pool.size = 4096
    prepare(context, backend, fb)
    assert call(context, backend, args) is not None
    eager = backend._gdn_mega_eager_scratch
    assert eager.output.shape[1] == 1
    assert eager.readers.numel() == 64

    backend._gdn_mega_graph_max_bs = backend._gdn_mega_graph_max_tokens = 2
    prepare(context, backend, fb, graph=True)
    assert call(context, backend, args) is not None
    graph = backend._gdn_mega_graph_scratch
    assert graph.output.shape[1] == 2
    assert graph.readers.numel() == 128
    output_ptr, reader_ptr = graph.output.data_ptr(), graph.readers.data_ptr()

    fb.batch_size = 4
    fb.input_ids = torch.zeros(4)
    backend.forward_metadata.query_start_loc = torch.arange(5, dtype=torch.int32)
    args["slots"] = torch.arange(4, dtype=torch.int32)
    for name in ("mixed_qkv", "a", "b"):
        args[name] = args[name].repeat(4, 1)
    prepare(context, backend, fb)
    assert call(context, backend, args) is not None
    assert eager.output.shape[1] == 4
    assert eager.readers.numel() == 256
    assert (graph.output.data_ptr(), graph.readers.data_ptr()) == (
        output_ptr,
        reader_ptr,
    )


@pytest.mark.parametrize("kind", ["tuple", "fp16", "bias"])
def test_layer_fallback_does_not_allocate_scratch(kind):
    context, backend, fb, native, args = request()
    prepare(context, backend, fb)
    if kind == "tuple":
        args["mixed_qkv"] = (args["mixed_qkv"], args["a"])
    elif kind == "fp16":
        args["mixed_qkv"] = args["mixed_qkv"].half()
    else:
        args["layer"].bias = torch.ones(512)
    assert call(context, backend, args) is None
    scratch = backend._gdn_mega_eager_scratch
    assert scratch.output is scratch.readers is None
    native.gdn_mega_fusion_forward_out.assert_not_called()


@pytest.mark.parametrize("accepted", [False, True])
def test_decode_fallback_updates_convolution_once(accepted):
    context, backend, fb, _, args = request()
    prepare(context, backend, fb)
    conv, state = torch.zeros(1), torch.zeros(1)
    output = torch.zeros(1, 2, 2, 128)

    def old_conv(*a, **kw):
        conv.add_(1)
        return args["mixed_qkv"]

    def fused(**kw):
        if accepted:
            conv.add_(1)
            return output
        return None

    context.update(_is_hip=False, causal_conv1d_update=Mock(side_effect=old_conv))
    backend._try_gdn_mega_fusion = Mock(side_effect=fused)
    backend.state_layer_cache = lambda _: SimpleNamespace(
        conv=[conv],
        temporal=state,
        replayssm_d=None,
        replayssm_k=None,
        replayssm_g=None,
    )
    backend.kernel_dispatcher.supports_packed_decode = True
    backend.kernel_dispatcher.packed_decode = Mock(return_value=output)
    backend._track_mamba_state_decode = Mock()
    result = context["forward_decode"](
        backend, args["layer"], fb, args["mixed_qkv"], args["a"], args["b"]
    )
    assert result is output and conv.item() == 1
    assert context["causal_conv1d_update"].call_count == int(not accepted)


def test_runtime_errors_propagate_without_retry():
    context, backend, fb, native, args = request()
    prepare(context, backend, fb)
    native.gdn_mega_fusion_forward_out.side_effect = RuntimeError("launch failed")
    with pytest.raises(RuntimeError, match="launch failed"):
        call(context, backend, args)
    assert native.gdn_mega_fusion_forward_out.call_count == 1


@pytest.mark.parametrize("steps", [3, 4, 5])
@pytest.mark.parametrize("dedup", [False, True])
def test_verify_forwards_window_strides_and_separate_pools(steps, dedup):
    context, backend, fb, native, args = request(steps)
    prepare(context, backend, fb)
    snapshots = torch.zeros(3, steps, 2, 128, 128)
    if dedup:
        physical = torch.zeros(3, 512, steps + 2, dtype=torch.bfloat16)
        windows = physical.as_strided(
            (3, steps, 512, 3), (512 * (steps + 2), 1, steps + 2, 1)
        )
    else:
        windows = torch.zeros(3, steps, 512, 3, dtype=torch.bfloat16)
    args.update(
        verify_rows=torch.tensor([2, 1], dtype=torch.int32),
        ssm_snapshots=snapshots,
        conv_windows=windows,
    )
    assert call(context, backend, args) is not None
    forwarded = native.gdn_mega_fusion_forward_out.call_args.kwargs
    assert forwarded["ssm_snapshots"] is snapshots
    assert forwarded["conv_windows"] is windows
    assert forwarded["ssm_state"].shape[0] == 8
    assert forwarded["ssm_snapshots"].shape[0] == 3
    assert forwarded["conv_readers"] is None


def tuple_request(batch=1, h=4, hv=16):
    context, backend, fb, native, args = request(
        tuple_decode=True, batch=batch, h=h, hv=hv
    )
    layer = args["layer"]
    qkvz = torch.randn(batch, (2 * h + 2 * hv) * 128, dtype=torch.bfloat16)
    ba = torch.randn(batch, 2 * hv, dtype=torch.bfloat16)
    output = torch.zeros(1, batch, hv, 128, dtype=torch.bfloat16)
    views = context["qwen3_5_gdn_prefill_projection_views"]

    def tuple_conv(qkvz, ba, *unused, **kwargs):
        args["conv_state"].add_(1)
        return views(qkvz, ba, h, hv, 128, 128)

    def launched(**kwargs):
        args["conv_state"].add_(1)
        kwargs["out"].zero_()
        return native.GdnMegaFusionLaunchResult.Launched

    context.update(
        _is_hip=False,
        _fused_decode_proj_conv_logged=True,
        _fused_decode_log_layer_hits=False,
        _fused_decode_verify_real_tensors=False,
        can_use_fused_qkvzba_causal_conv1d_update_contiguous=Mock(
            return_value=(True, "")
        ),
        fused_qkvzba_causal_conv1d_update_contiguous=Mock(side_effect=tuple_conv),
        causal_conv1d_update=Mock(side_effect=AssertionError("double convolution")),
    )
    backend.state_layer_cache = lambda _: SimpleNamespace(
        conv=[args["conv_state"]],
        temporal=args["ssm_state"],
        replayssm_d=None,
        replayssm_k=None,
        replayssm_g=None,
    )
    backend._try_gdn_mega_fusion = lambda **kw: context["_try_gdn_mega_fusion"](
        backend, **kw
    )
    backend._track_mamba_state_decode = Mock()
    backend.kernel_dispatcher.supports_packed_decode = True
    backend.kernel_dispatcher.packed_decode = Mock(return_value=output)
    native.gdn_mega_fusion_forward_out.side_effect = launched

    def forward(capturing=False):
        with patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=capturing
        ):
            return context["forward_decode"](backend, layer, fb, (qkvz, ba), None, None)

    return context, backend, fb, native, args, qkvz, ba, forward


@pytest.mark.parametrize("h,hv", [(4, 16), (2, 16), (1, 8), (3, 9)])
def test_single_row_tuple_uses_zero_copy_views(h, hv):
    context, backend, fb, native, args, qkvz, ba, forward = tuple_request(h=h, hv=hv)
    prepare(context, backend, fb)
    output, z = forward()
    sent = native.gdn_mega_fusion_forward_out.call_args.kwargs
    assert sent["qkv"].data_ptr() == qkvz.data_ptr()
    assert sent["b"].data_ptr() == ba.data_ptr()
    assert sent["a"].data_ptr() == ba.data_ptr() + hv * ba.element_size()
    assert z.data_ptr() == qkvz.data_ptr() + (2 * h + hv) * 128 * qkvz.element_size()
    assert all(t.is_contiguous() for t in (sent["qkv"], sent["a"], sent["b"], z))
    assert output is sent["out"] and output.shape == (1, 1, hv, 128)
    assert torch.all(args["conv_state"] == 1)
    context["fused_qkvzba_causal_conv1d_update_contiguous"].assert_not_called()


def test_multirow_tuple_passes_strided_projections_and_z_view():
    context, backend, fb, native, args, qkvz, ba, forward = tuple_request(
        batch=2, h=2, hv=6
    )
    layouts = native.GdnMegaFusionProjectionLayout
    layouts.ProjectedQkvzBa = 1
    for tensor, padding in ((qkvz, 8), (ba, 4)):
        rows, width = tensor.shape
        backing = torch.randn(rows, width + padding, dtype=tensor.dtype)
        tensor.set_(backing.untyped_storage(), 0, tensor.shape, backing.stride())
        assert not tensor.is_contiguous()

    prepare(context, backend, fb)
    out, z = forward()
    sent = native.gdn_mega_fusion_forward_out.call_args.kwargs
    assert sent["projection_layout"] == layouts.ProjectedQkvzBa
    assert sent["qkv"] is sent["a"] is sent["b"] is None
    assert sent["projected_qkvz"] is qkvz and sent["projected_ba"] is ba
    assert out is sent["out"]
    assert z.data_ptr() == qkvz[:, (2 * 2 + 6) * 128 :].data_ptr()
    assert z.stride() == (qkvz.stride(0), 128, 1)
    assert torch.all(args["conv_state"] == 1)
    context["fused_qkvzba_causal_conv1d_update_contiguous"].assert_not_called()


@pytest.mark.parametrize(
    "kind",
    ["old_wheel", "bias", "unsupported", "projected_unsupported", "padding", "strided"],
)
def test_tuple_decline_preserves_original_path_without_eager_clear(kind):
    context, backend, fb, native, args, qkvz, ba, forward = tuple_request(
        batch=2 if kind in ("old_wheel", "projected_unsupported") else 1
    )
    if kind == "bias":
        args["layer"].bias = torch.zeros(qkvz.shape[1])
    elif kind in ("unsupported", "projected_unsupported"):
        if kind == "projected_unsupported":
            native.GdnMegaFusionProjectionLayout.ProjectedQkvzBa = 1
        native.gdn_mega_fusion_forward_out.side_effect = None
        native.gdn_mega_fusion_forward_out.return_value = 0
    elif kind == "padding":
        fb._original_batch_size = 0
    elif kind == "strided":
        # Preserve the shape while introducing holes between channel elements.
        backing = torch.empty(qkvz.shape[0], qkvz.shape[1] * 2, dtype=qkvz.dtype)
        qkvz.set_(backing.untyped_storage(), 0, qkvz.shape, (backing.shape[1], 2))
    prepare(context, backend, fb)
    if kind == "old_wheel":
        # A previous supported request left an allocated workspace.
        assert call(context, backend, args) is not None
        args["conv_state"].zero_()
        native.gdn_mega_fusion_forward_out.reset_mock()
    with patch.object(
        torch.Tensor, "zero_", side_effect=AssertionError("unused eager clear")
    ):
        _, z = forward()
    assert torch.all(args["conv_state"] == 1)
    assert z.shape == (fb.batch_size, 16, 128)
    assert native.gdn_mega_fusion_forward_out.call_count == int(
        kind in ("unsupported", "projected_unsupported")
    )
    context["fused_qkvzba_causal_conv1d_update_contiguous"].assert_called_once()


@pytest.mark.parametrize("batch", [1, 2])
def test_tuple_warmup_capture_and_error_propagation(batch):
    context, backend, fb, native, args, _, _, forward = tuple_request(batch=batch)
    native.GdnMegaFusionProjectionLayout.ProjectedQkvzBa = 1
    prepare(context, backend, fb, graph=True)
    forward()
    assert torch.all(native.gdn_mega_fusion_forward_out.call_args.kwargs["slots"] == -1)
    scratch = backend._gdn_mega_graph_scratch
    readers, output = scratch.readers, scratch.output
    readers.fill_(11)
    context["init_forward_metadata_in_graph"](backend, fb)
    with patch.object(torch, "empty", side_effect=AssertionError("capture allocation")):
        forward(capturing=True)
    assert torch.count_nonzero(readers[: batch * 4 * 64]) == 0
    assert native.gdn_mega_fusion_forward_out.call_args.kwargs["slots"] is args["slots"]
    assert scratch.readers is readers and scratch.output is output
    native.gdn_mega_fusion_forward_out.side_effect = RuntimeError("launch failed")
    with pytest.raises(RuntimeError, match="launch failed"):
        forward(capturing=True)
    context["fused_qkvzba_causal_conv1d_update_contiguous"].assert_not_called()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
