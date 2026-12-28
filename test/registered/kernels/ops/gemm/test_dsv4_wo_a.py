"""MXFP8 epilogues stay bitwise identical to FlashInfer's standalone quantizer."""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.gemm.dsv4_wo_a import (
    _quantize_partial,
    _wo_a_reduce,
    wo_a_bf16_small_batch,
    wo_a_bf16_small_batch_mxfp8,
)
from sglang.srt.runtime_context import get_platform
from sglang.test.ci.ci_register import register_cuda_ci, register_ppu_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="4-gpu-b200")
# backend-specific: SAIL wo_a BF16 batched decode GEMM and its draft-only
# routing only run on PPU; the Blackwell MXFP8 parity test skips there.
register_ppu_ci(est_time=30, suite="extra-test-1-gpu-ppu")

DEVICE = "cuda"

HIDDEN = 5120

STREAMS = 4


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.cuda is None
    or not get_platform().is_blackwell,
    reason="the MXFP8 reference quantizer is Blackwell-only",
)
def test_wo_a_partial_quant_matches_quantize():
    from flashinfer import mxfp8_quantize

    torch.manual_seed(0)
    for rows in range(2, 9):
        for magnitude in (0.0, 1e-37, 1e-7, 1.0, 448.0, 1e10):
            partial = torch.randn(8, rows, 2, 1024, device=DEVICE) * magnitude
            bf16 = torch.empty(rows, 2048, dtype=torch.bfloat16, device=DEVICE)
            _wo_a_reduce[(rows * 8,)](partial, bf16, rows * 2048, num_warps=4)
            expected_q, expected_s = mxfp8_quantize(bf16, True, alignment=32)
            actual_q, actual_s = _quantize_partial(partial)
            torch.testing.assert_close(
                actual_q.view(torch.uint8),
                expected_q.view(torch.uint8),
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(actual_s, expected_s, rtol=0, atol=0)

        x = torch.randn(rows, 64, 512, device=DEVICE, dtype=torch.bfloat16)[
            :, :16
        ].view(rows, 2, 4096)
        wo_a = torch.randn(2, 1024, 4096, device=DEVICE, dtype=torch.bfloat16) * 0.02
        bf16 = wo_a_bf16_small_batch(x, wo_a).flatten(1)
        q, s = wo_a_bf16_small_batch_mxfp8(x, wo_a)
        expected_q, expected_s = mxfp8_quantize(bf16, True, alignment=32)
        torch.testing.assert_close(
            q.view(torch.uint8), expected_q.view(torch.uint8), rtol=0, atol=0
        )
        torch.testing.assert_close(s, expected_s, rtol=0, atol=0)

    partial = torch.randn(8, 6, 2, 1024, device=DEVICE)
    _quantize_partial(partial)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        q, s = _quantize_partial(partial)
    for _ in range(3):
        partial.normal_()
        # The replay must regenerate scale padding as well as live rows.
        s.fill_(255)
        graph.replay()
        bf16 = torch.empty(6, 2048, dtype=torch.bfloat16, device=DEVICE)
        _wo_a_reduce[(48,)](partial, bf16, 6 * 2048, num_warps=4)
        eq, es = mxfp8_quantize(bf16, True, alignment=32)
        torch.testing.assert_close(
            q.view(torch.uint8), eq.view(torch.uint8), rtol=0, atol=0
        )
        torch.testing.assert_close(s, es, rtol=0, atol=0)


def _bmm_inputs(rows, *, strided=False, seed=0):
    torch.manual_seed(seed)
    g, r, d = 8, 1024, 4096
    if strided:
        base = torch.randn(rows, g, d + 64, device=DEVICE, dtype=torch.bfloat16)
        x = base[:, :, :d]
    else:
        x = torch.randn(rows, g, d, device=DEVICE, dtype=torch.bfloat16)
    weight = torch.randn(g, r, d, device=DEVICE, dtype=torch.bfloat16) * 0.02
    return x, weight


def _assert_bmm_close(actual, expected):
    error = actual.float() - expected.float()
    rel = (error.norm() / expected.float().norm().clamp_min(1e-9)).item()
    assert rel < 5e-3, rel
    assert torch.isfinite(actual).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("rows", [32, 128])
@pytest.mark.parametrize("strided", [False, True])
def test_wo_a_bf16_bmm_matches_einsum(rows, strided):
    from sglang.kernels.ops.gemm.dsv4_wo_a import wo_a_bf16_bmm_bf16_sail

    x, weight = _bmm_inputs(rows, strided=strided, seed=rows + strided)
    expected = torch.einsum("tgd,grd->tgr", x, weight)
    actual = wo_a_bf16_bmm_bf16_sail(x, weight)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert actual.is_contiguous()
    _assert_bmm_close(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("shape", [(4, 512, 2048), (4, 512, 192), (8, 512, 2048)])
@pytest.mark.parametrize("rows", [32, 96])
def test_wo_a_bf16_bmm_generalized_shapes(rows, shape):
    from sglang.kernels.ops.gemm.dsv4_wo_a import wo_a_bf16_bmm_bf16_sail

    g, r, d = shape
    torch.manual_seed(rows + g + r + d)
    x = torch.randn(rows, g, d, device=DEVICE, dtype=torch.bfloat16)
    weight = torch.randn(g, r, d, device=DEVICE, dtype=torch.bfloat16) * 0.02
    expected = torch.einsum("tgd,grd->tgr", x, weight)
    actual = wo_a_bf16_bmm_bf16_sail(x, weight)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert actual.is_contiguous()
    _assert_bmm_close(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_wo_a_bf16_bmm_graph_replay_follows_inputs():
    from sglang.kernels.ops.gemm.dsv4_wo_a import wo_a_bf16_bmm_bf16_sail

    rows = 96
    x, weight = _bmm_inputs(rows, strided=True, seed=7)
    x_static = x.clone()
    w_static = weight.clone()
    wo_a_bf16_bmm_bf16_sail(x_static, w_static)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = wo_a_bf16_bmm_bf16_sail(x_static, w_static)
    for seed in (11, 23):
        x2, w2 = _bmm_inputs(rows, strided=True, seed=seed)
        x_static.copy_(x2)
        w_static.copy_(w2)
        graph.replay()
        torch.cuda.synchronize()
        eager = wo_a_bf16_bmm_bf16_sail(x_static, w_static)
        assert torch.equal(out, eager)
        _assert_bmm_close(out, torch.einsum("tgd,grd->tgr", x_static, w_static))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_wo_a_bmm_routing_and_exception_fallback(monkeypatch):
    import sglang.kernels.ops.gemm.dsv4_wo_a as wo_mod
    from sglang.srt.environ import envs
    from sglang.srt.models import deepseek_v4 as dsv4

    monkeypatch.setattr(
        dsv4, "get_platform", lambda: SimpleNamespace(is_sail=True, device_sm=89)
    )
    monkeypatch.setattr(dsv4, "_cuda_sm_count", lambda: 39)
    monkeypatch.setattr(dsv4, "_wo_a_sail_bmm_disabled", False)
    with envs.SGLANG_OPT_SAIL_DSPARK_WO_A_BMM.override(True):
        for rows, selected in (
            (24, False),
            (32, False),
            (48, True),
            (64, True),
            (128, True),
            (192, False),
        ):
            x, weight = _bmm_inputs(rows, seed=rows)
            out = dsv4._sail_wo_a_bf16_bmm(x, weight)
            assert (out is not None) is selected, rows
            if out is not None:
                _assert_bmm_close(out, torch.einsum("tgd,grd->tgr", x, weight))

        # Dedicated draft flag gates the route: target calls stay on einsum.
        x, weight = _bmm_inputs(96, seed=31)
        draft = dsv4._apply_wo_a_bf16_matmul(
            x, weight, is_decode=False, fast_path=True, sail_draft_bmm=True
        )
        target = dsv4._apply_wo_a_bf16_matmul(
            x, weight, is_decode=False, fast_path=True
        )
        _assert_bmm_close(draft, torch.einsum("tgd,grd->tgr", x, weight))
        _assert_bmm_close(target, torch.einsum("tgd,grd->tgr", x, weight))

        # Routing aligns with the kernel tile contract (BK=64 / BN=128), and
        # requires enough output CTAs to fill the SMs.
        torch.manual_seed(37)
        x_g = torch.randn((64, 8, 192), device=DEVICE, dtype=torch.bfloat16)
        w_g = torch.randn((8, 1024, 192), device=DEVICE, dtype=torch.bfloat16) * 0.02
        out_g = dsv4._sail_wo_a_bf16_bmm(x_g, w_g)
        assert out_g is not None
        _assert_bmm_close(out_g, torch.einsum("tgd,grd->tgr", x_g, w_g))
        for rows, g, r, d in ((64, 4, 512, 2048), (96, 8, 512, 2048)):
            torch.manual_seed(rows + g)
            x_s = torch.randn((rows, g, d), device=DEVICE, dtype=torch.bfloat16)
            w_s = torch.randn((g, r, d), device=DEVICE, dtype=torch.bfloat16) * 0.02
            assert dsv4._sail_wo_a_bf16_bmm(x_s, w_s) is None

        # CPU tensors fall back without tripping the permanent disable flag.
        monkeypatch.setattr(dsv4, "_wo_a_sail_bmm_disabled", False)
        cpu_x = torch.randn((64, 8, 192), dtype=torch.bfloat16)
        cpu_w = torch.randn((8, 1024, 192), dtype=torch.bfloat16) * 0.02
        assert dsv4._sail_wo_a_bf16_bmm(cpu_x, cpu_w) is None
        assert dsv4._wo_a_sail_bmm_disabled is False

        # Raising kernel falls back to einsum and disables the route.
        monkeypatch.setattr(
            wo_mod,
            "wo_a_bf16_bmm_bf16_sail",
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        monkeypatch.setattr(dsv4, "_wo_a_sail_bmm_disabled", False)
        monkeypatch.setattr(dsv4.logger, "warning", lambda *a, **k: None)
        assert dsv4._sail_wo_a_bf16_bmm(x, weight) is None
        assert dsv4._wo_a_sail_bmm_disabled is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_wo_a_bmm_route_is_draft_only_on_kernel_failure(monkeypatch):
    import sglang.kernels.ops.gemm.dsv4_wo_a as wo_mod
    from sglang.srt.environ import envs
    from sglang.srt.models import deepseek_v4 as dsv4

    monkeypatch.setattr(
        dsv4, "get_platform", lambda: SimpleNamespace(is_sail=True, device_sm=89)
    )
    monkeypatch.setattr(dsv4, "_cuda_sm_count", lambda: 39)
    monkeypatch.setattr(dsv4, "_wo_a_sail_bmm_disabled", False)
    monkeypatch.setattr(dsv4.logger, "warning", lambda *a, **k: None)
    attempted = []

    def raising_kernel(x, weight):
        attempted.append((tuple(x.shape), tuple(weight.shape)))
        raise RuntimeError("boom")

    monkeypatch.setattr(wo_mod, "wo_a_bf16_bmm_bf16_sail", raising_kernel)
    x, weight = _bmm_inputs(96, seed=43)
    expected = torch.einsum("tgd,grd->tgr", x, weight)
    with envs.SGLANG_OPT_SAIL_DSPARK_WO_A_BMM.override(True):
        # Target-model call bypasses the draft-only route entirely.
        target = dsv4._apply_wo_a_bf16_matmul(
            x, weight, is_decode=False, fast_path=True
        )
        assert attempted == []
        assert dsv4._wo_a_sail_bmm_disabled is False
        _assert_bmm_close(target, expected)

        # Draft call attempts the new kernel, falls back to einsum, and sets
        # the permanent disable flag.
        draft = dsv4._apply_wo_a_bf16_matmul(
            x, weight, is_decode=False, fast_path=True, sail_draft_bmm=True
        )
        assert len(attempted) == 1
        assert dsv4._wo_a_sail_bmm_disabled is True
        _assert_bmm_close(draft, expected)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
