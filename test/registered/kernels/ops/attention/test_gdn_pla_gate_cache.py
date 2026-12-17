"""PLA fixed gate casts: loader refresh, graph lifetime and no replay casts."""

import gc
import json
import weakref
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.attention.fla.pla_gate_weights import get_pla_gate_weight
from sglang.srt.environ import envs
from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel
from sglang.srt.model_executor.model_runner_components import weight_updater
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.utils.device import is_sail
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=40, suite="extra-test-1-gpu-ppu")
pytestmark = pytest.mark.skipif(not is_sail(), reason="requires SAIL PLA")


def _end_weight_update(model, run_post_load):
    # A gate-only model has no quantization or model-specific post-load work.
    updater = SimpleNamespace(
        get_model=lambda: model,
        device=str(next(model.parameters()).device),
        weight_scope=nullcontext,
    )
    with (
        patch.object(weight_updater, "post_load_weights") as post_load,
        patch.object(weight_updater.DefaultModelLoader, "postprocess_weights"),
    ):
        weight_updater.WeightUpdater.end_weight_update(
            updater, run_post_load=run_post_load
        )
        assert post_load.call_count == int(run_post_load)


@pytest.mark.parametrize("run_post_load", [False, True])
@pytest.mark.parametrize("inference_mode", [False, True])
def test_loader_free_session_refreshes_cached_gate_copies(
    run_post_load, inference_mode
):
    model = torch.nn.Module()
    model.register_parameter("A_log", torch.nn.Parameter(torch.ones(48)))
    copies = {
        dtype: get_pla_gate_weight(model.A_log, dtype)
        for dtype in [torch.bfloat16, torch.float16]
    }
    version = model.A_log._version
    with torch.inference_mode(inference_mode):
        model.A_log.data.fill_(3.0)
        assert model.A_log._version == version
        _end_weight_update(model, run_post_load)
    for dtype, converted in copies.items():
        assert get_pla_gate_weight(model.A_log, dtype) is converted
        torch.testing.assert_close(converted, model.A_log.to(dtype), atol=0, rtol=0)


def test_fixed_parameter_copies_refresh_in_place_after_loader_write():
    weight = torch.nn.Parameter(torch.linspace(-2.03, 1.97, 48))
    copies = {
        dtype: get_pla_gate_weight(weight, dtype)
        for dtype in [torch.bfloat16, torch.float16]
    }
    original_version = weight._version
    updated = torch.linspace(-1.91, 2.09, 48)
    default_weight_loader(weight, updated)
    # The loader writes through .data, so version checks alone miss this update.
    assert weight._version == original_version
    assert weight.dtype == torch.float32
    torch.testing.assert_close(weight, updated, atol=0, rtol=0)
    for dtype, converted in copies.items():
        assert get_pla_gate_weight(weight, dtype) is converted
        torch.testing.assert_close(converted, updated.to(dtype), atol=0, rtol=0)


def test_mutable_tensors_and_parameter_version_changes():
    tensor = torch.linspace(-2.0, 2.0, 48)
    old = get_pla_gate_weight(tensor, torch.bfloat16)
    tensor.add_(0.5)
    new = get_pla_gate_weight(tensor, torch.bfloat16)
    assert not torch.equal(old, new)
    torch.testing.assert_close(new, tensor.bfloat16(), atol=0, rtol=0)
    assert get_pla_gate_weight(tensor, tensor.dtype) is tensor
    parameter = torch.nn.Parameter(tensor.clone())
    converted = get_pla_gate_weight(parameter, torch.bfloat16)
    with torch.no_grad():
        parameter.add_(0.5)
    assert get_pla_gate_weight(parameter, torch.bfloat16) is converted
    torch.testing.assert_close(converted, parameter.bfloat16(), atol=0, rtol=0)


def test_inference_parameter_loader_refresh():
    with torch.inference_mode():
        weight = torch.nn.Parameter(torch.ones(48))
        converted = get_pla_gate_weight(weight, torch.bfloat16)
        default_weight_loader(weight, torch.full_like(weight, 2.0))
        assert get_pla_gate_weight(weight, torch.bfloat16) is converted
        torch.testing.assert_close(converted, torch.full_like(converted, 2.0))


def test_inference_warmup_copy_refreshes_outside_inference_mode():
    weight = torch.nn.Parameter(torch.ones(48))
    with torch.inference_mode():
        converted = get_pla_gate_weight(weight, torch.bfloat16)
    default_weight_loader(weight, torch.full_like(weight, 3.0))
    assert get_pla_gate_weight(weight, torch.bfloat16) is converted
    torch.testing.assert_close(converted, torch.full_like(converted, 3.0))


def test_cache_does_not_retain_unloaded_parameter():
    weight = torch.nn.Parameter(torch.ones(48))
    converted = get_pla_gate_weight(weight, torch.bfloat16)
    reference = weakref.ref(converted)
    del converted, weight
    gc.collect()
    assert reference() is None


def test_cold_capture_does_not_publish_uninitialized_gate_copy():
    weight = torch.nn.Parameter(torch.arange(48, device="cuda", dtype=torch.float32))
    torch.cuda.synchronize()
    graphs, outputs = [], []
    for _ in range(2):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs.append(get_pla_gate_weight(weight, torch.bfloat16))
        graphs.append(graph)
    assert not getattr(weight, "_sglang_pla_gate_cast_cache", None)
    default_weight_loader(weight, torch.full_like(weight, 3.0))
    eager = get_pla_gate_weight(weight, torch.bfloat16)
    # Replay the second graph first: it must not depend on the first replay.
    for i in [1, 0]:
        graphs[i].replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(outputs[i], eager, atol=0, rtol=0)


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("update_mode", ["loader", "session"])
def test_graph_replay_has_no_gate_casts_and_observes_loaded_weights(
    state_dtype, update_mode, tmp_path
):
    torch.manual_seed(812)
    batch, hq, hv, dim = 4, 16, 48, 128
    packed = (
        torch.randn(batch, (2 * hq + hv) * dim, device="cuda", dtype=torch.bfloat16)
        * 0.2
    )
    b, a = torch.randn(batch, 2 * hv, device="cuda", dtype=packed.dtype).split(hv, -1)
    a_log = torch.nn.Parameter(torch.randn(hv, device="cuda") * 0.3 - 2)
    bias = torch.nn.Parameter(torch.randn(hv, device="cuda"))
    model = torch.nn.Module()
    model.register_parameter("A_log", a_log)
    model.register_parameter("dt_bias", bias)
    initial = (
        torch.randn(batch + 2, hv, dim, dim, device="cuda", dtype=state_dtype) * 0.02
    )
    slots = torch.arange(1, batch + 1, device="cuda", dtype=torch.int32)
    state, reference = initial.clone(), initial.clone()
    kernel = TritonGDNKernel()

    def call(pool):
        return kernel.packed_decode(
            packed,
            a,
            b,
            A_log=a_log,
            dt_bias=bias,
            scale=dim**-0.5,
            ssm_states=pool,
            cache_indices=slots,
            num_v_heads=hv,
            head_v_dim=dim,
        )

    with envs.SGLANG_SAIL_PLA_CUDA.override(True):
        for _ in range(3):
            call(state)
        cached = [get_pla_gate_weight(t, packed.dtype) for t in [a_log, bias]]
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = call(state)
        # Update after capture. The captured pointers must keep seeing new gates.
        updates = [torch.randn_like(a_log) * 0.3 - 1.5, torch.randn_like(bias)]
        if update_mode == "loader":
            for parameter, updated in zip([a_log, bias], updates):
                default_weight_loader(parameter, updated)
        else:
            for parameter, updated in zip([a_log, bias], updates):
                parameter.data.copy_(updated)
            _end_weight_update(model, run_post_load=True)
        for t, converted in zip([a_log, bias], cached):
            assert get_pla_gate_weight(t, packed.dtype) is converted
            torch.testing.assert_close(converted, t.to(packed.dtype), atol=0, rtol=0)
            assert t.dtype == torch.float32
        state.copy_(initial)
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as prof:
            for _ in range(8):
                graph.replay()
            torch.cuda.synchronize()
        trace = tmp_path / "gate-cache-replay.json"
        prof.export_chrome_trace(str(trace))
    with envs.SGLANG_SAIL_PLA_CUDA.override(False):
        for _ in range(8):
            expected = call(reference)
    torch.cuda.synchronize()
    torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.02)
    torch.testing.assert_close(state, reference, atol=0.003, rtol=0.02)
    torch.testing.assert_close(state[[0, -1]], initial[[0, -1]], atol=0, rtol=0)
    kernels = [
        e["name"]
        for e in json.loads(trace.read_text())["traceEvents"]
        if e.get("cat") == "kernel"
    ]
    assert (
        sum(
            n.startswith("void fused_sigmoid_gating_delta_kernel_packed<")
            for n in kernels
        )
        == 8
    )
    assert not any("bfloat16_copy_kernel_cuda" in n for n in kernels)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
