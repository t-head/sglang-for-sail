"""PPU Gated HC fusion outputs, cold capture, and CUDA graph replay."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from sglang.srt.utils.device import is_sail
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=180, suite="extra-test-1-gpu-ppu")


@pytest.fixture
def fused_hc():
    if not is_sail():
        pytest.skip("requires SAIL")
    from sglang.kernels.ops.gemm import hc_gated_mega
    from sglang.srt.layers.hyperconnection import _gated_hc_workspace

    if not hc_gated_mega.gated_hc_device_supported(torch.cuda.current_device()):
        pytest.skip("requires PPU SM89 with 39 SMs")

    def run(block, *args):
        workspace = _gated_hc_workspace(block.device, block.shape[0])
        return hc_gated_mega.run_gated_hc(block, *args, workspace=workspace)

    return run


def _inputs(rows):
    torch.manual_seed(37)

    def randn(*shape, std=1.0):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16) * std

    return (
        randn(rows, 2560, std=0.5),
        randn(rows, 10240, std=0.5),
        torch.rand((rows, 4), device="cuda", dtype=torch.float32) + 0.5,
        randn(10240, std=0.01),
        randn(320, 10240, std=0.015),
        randn(4, 10240, std=0.015),
        randn(10240, 320, std=0.025),
    )


def _reference(block, residual, old_gates, norm, down, gate, up):
    updated = (
        residual.float().unflatten(-1, (4, 2560))
        + block.float()[:, None] * old_gates[:, :, None]
    ).to(torch.bfloat16)
    x = updated.float()
    x = (x * (x.square().mean(dim=-1, keepdim=True) + 1e-6).rsqrt()).flatten(1)
    normed = (x * (1 + norm.float())).to(torch.bfloat16)
    hidden = F.linear(normed.float(), down.float()).to(torch.bfloat16)
    hidden = F.silu((hidden.float() / 4).to(torch.bfloat16).float()).to(torch.bfloat16)
    mix = F.linear(hidden.float(), up.float()).sigmoid() * normed.float()
    mixed = mix.unflatten(-1, (4, 2560)).mean(dim=-2).to(torch.bfloat16)
    gates = 2 * (F.linear(normed.float(), gate.float()) / 4).sigmoid()
    return updated.flatten(1), normed, mixed, gates


def _check(actual, args):
    assert actual is not None
    expected = _reference(*args)
    for observed, ref in zip(actual, expected):
        torch.testing.assert_close(observed, ref, rtol=0.02, atol=0.007)


@pytest.mark.parametrize("rows", [1, 32, 33, 64, 65, 117, 118, 128])
@torch.inference_mode()
def test_gated_hc_all_outputs(fused_hc, rows):
    args = _inputs(rows)
    owner = SimpleNamespace()
    for _ in range(2):
        _check(fused_hc(*args, owner), args)
        args[0].neg_()


@torch.inference_mode()
def test_gated_hc_cold_capture_fallback_and_warm_replay(fused_hc):
    args = _inputs(33)
    owner = SimpleNamespace()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    cold = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cold, stream=stream):
        assert fused_hc(*args, owner) is None
        # Capture a small operation even when the fused path declines.
        cold_output = args[0] + 1
    cold.replay()
    torch.testing.assert_close(cold_output, args[0] + 1)

    with torch.cuda.stream(stream):
        assert fused_hc(*args, owner) is not None
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual = fused_hc(*args, owner)
    for _ in range(3):
        args[0].neg_()
        args[1].mul_(0.75)
        graph.replay()
        _check(actual, args)


@torch.inference_mode()
def test_sail_combine_fallback_reuses_prepared_gates(fused_hc):
    from sglang.srt.layers.hyperconnection import (
        GatedResidual,
        HyperConnectionConfig,
        _HCPreparedMix,
    )

    mixer = GatedResidual(
        HyperConnectionConfig(hidden_size=2560), use_mix=False, use_combine=False
    )
    block = torch.randn((3, 5120), device="cuda", dtype=torch.bfloat16)[:, ::2]
    residual = torch.randn((3, 10240), device="cuda", dtype=torch.bfloat16)
    gates = torch.tensor([0.0, 0.5, 1.0, 2.0], device="cuda", dtype=torch.float32)
    gates = gates.repeat(3, 1)
    _, state = mixer.mix(
        residual, _HCPreparedMix(mixer, residual, residual, block, gates)
    )

    def combine():
        result, normalized = mixer.combine_and_normalize(block, state, None)
        assert normalized is None
        return result

    def reference():
        result = torch.addcmul(
            residual.float().view(3, 4, 2560),
            block.float()[:, None],
            gates[:, :, None],
        )
        return result.flatten(1).to(torch.bfloat16)

    torch.testing.assert_close(combine(), reference(), rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = combine()
    block.neg_()
    gates.mul_(0.5)
    graph.replay()
    torch.testing.assert_close(actual, reference(), rtol=0, atol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
