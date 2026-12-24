"""
Unit tests for the Triton port of the four fused norm kernels:

  - fused_norm_tanh_mul_add_triton
  - fused_norm_tanh_mul_add_norm_scale_triton
  - fused_norm_scale_shift_triton
  - fused_scale_residual_norm_scale_shift_triton

Each kernel is compared against an explicit fp32 PyTorch reference.
The references mirror the CuTeDSL kernels' numerics (fp32 reductions,
intermediate downcast at the boundary between the two norms in the
norm-twice variant).
"""

import sys
from typing import Optional, Tuple
from unittest.mock import patch

import pytest
import torch
from einops import rearrange
from torch import Tensor

from sglang.kernels.ops.diffusion.norm._norm_backend import use_triton_norm
from sglang.kernels.ops.diffusion.norm.norm_tanh_mul_add_norm_scale_triton import (
    fused_norm_tanh_mul_add_norm_scale_triton,
    fused_norm_tanh_mul_add_triton,
)
from sglang.kernels.ops.diffusion.norm.scale_residual_norm_triton import (
    fused_norm_scale_shift_triton,
    fused_scale_residual_norm_scale_shift_triton,
    validate_scale_shift,
)
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")
register_cuda_ci(est_time=120, stage="nightly", runner_config="1-gpu-large")

DEVICE = "cuda"


@pytest.mark.parametrize("backend", ["auto", "triton", "cutedsl"])
@pytest.mark.parametrize(
    "sail, sm, eligible",
    [
        (True, (8, 0), True),
        (True, (8, 9), True),
        (True, (9, 0), False),
        (False, (8, 0), False),
        (False, (8, 9), False),
        (False, (9, 0), False),
        (False, (10, 0), False),
    ],
)
def test_triton_norm_dispatch(backend, sail, sm, eligible):
    with (
        patch("sglang.srt.utils.is_sail", return_value=sail),
        patch.object(torch.cuda, "get_device_capability", return_value=sm) as get_sm,
        envs.SGLANG_DIFFUSION_NORM_BACKEND.override(backend),
    ):
        assert use_triton_norm() is (eligible and backend != "cutedsl")
        if not sail:
            get_sm.assert_not_called()


SHAPE_MAP = {
    "1": lambda B, S, F, D: (1,),
    "D": lambda B, S, F, D: (D,),
    "1D": lambda B, S, F, D: (1, D),
    "BD": lambda B, S, F, D: (B, D),
    "11D": lambda B, S, F, D: (1, 1, D),
    "B1D": lambda B, S, F, D: (B, 1, D),
    "1SD": lambda B, S, F, D: (1, S, D),
    "BSD": lambda B, S, F, D: (B, S, D),
    "BF1D": lambda B, S, F, D: (B, F, 1, D),
}

# Smaller / faster shapes than the cutedsl UT — Triton recompiles per BLOCK_N,
# so over-parametrizing here is expensive without buying coverage.
#
# D coverage note: the Triton backend has two kernel variants gated on
# _is_pow2(D) — pow2 D goes through the single-pass kernel, non-pow2 D
# through the tiled kernel. Keep at least one pow2 D in each list so both
# branches are exercised; 4096 is the canonical pow2 width for diffusion DiT.
SHAPES = [
    # (B, S, F, D)
    (1, 6, 1, 3072),  # Qwen-like           -> tiled
    (1, 1024, 8, 3072),  # Hunyuan-ish framed  -> tiled
    (4, 512, 16, 3072),  # framed              -> tiled
    (2, 256, 1, 1536),  # smaller D variant   -> tiled
    (1, 1024, 1, 4096),  # pow2 D              -> single-pass
]
# tanh series only supports 3D scale/shift (validate_3d), so it gets a smaller shape list.
SHAPES_3D_ONLY = [
    (1, 6, 1, 3072),  # -> tiled
    (2, 128, 1, 1536),  # -> tiled
    (1, 1024, 1, 3072),  # -> tiled
    (1, 256, 1, 4096),  # pow2 D -> single-pass
]

DTYPES = [torch.float16, torch.bfloat16, torch.float32]
NORM_TYPES = ["layer", "rms"]
AFFINE_MODES = ["D", "NAT"]
# Indexing modes accepted by scale_residual_* kernels (all of 1..4D broadcasts).
INDEX_MODES = ["BSD", "1", "1SD", "BD", "B1D", "D", "1D", "11D", "BF1D"]
# Indexing modes accepted by tanh kernels (3D only).
INDEX_MODES_3D = ["BSD", "1SD", "B1D", "11D"]


def _tol(dtype: torch.dtype) -> float:
    return 1e-5 if dtype == torch.float32 else 5e-2


@pytest.fixture(autouse=True)
def cuda_setup():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.cuda.manual_seed(0)


# ---------------------------------------------------------------------------
# Reference implementations
# ---------------------------------------------------------------------------


def _apply_scale_shift(y: Tensor, scale: Tensor, shift: Tensor) -> Tensor:
    """Compute y * (1 + scale) + shift, broadcasting scale/shift to y's layout."""
    if scale.ndim == 4:
        num_frame = scale.shape[1]
        return rearrange(
            rearrange(y, "b (f l) d -> b f l d", f=num_frame) * (1 + scale) + shift,
            "b f l d -> b (f l) d",
        )
    scale = rearrange(scale, "b d -> b 1 d") if scale.ndim == 2 else scale
    shift = rearrange(shift, "b d -> b 1 d") if shift.ndim == 2 else shift
    return y * (1 + scale) + shift


def _apply_tanh_scale_shift(y: Tensor, scale: Tensor, shift: Tensor) -> Tensor:
    """Compute y * tanh(scale) + shift."""
    return y * torch.tanh(scale) + shift


def _norm(
    x: Tensor,
    weight: Optional[Tensor],
    bias: Optional[Tensor],
    norm_type: str,
    eps: float,
) -> Tensor:
    if norm_type == "layer":
        return torch.layer_norm(x, x.shape[-1:], eps=eps, weight=weight, bias=bias)
    return torch.rms_norm(x, x.shape[-1:], eps=eps, weight=weight)


def fused_norm_tanh_mul_add_ref(
    x: Tensor,
    weight: Optional[Tensor],
    bias: Optional[Tensor],
    scale: Tensor,
    shift: Tensor,
    norm_type: str,
    eps: float,
) -> Tensor:
    out_dtype = x.dtype
    x, weight, bias, scale, shift = (
        v.float() if isinstance(v, Tensor) else v
        for v in [x, weight, bias, scale, shift]
    )
    norm = _norm(x, weight, bias, norm_type, eps)
    return _apply_tanh_scale_shift(norm, scale, shift).to(out_dtype)


def fused_norm_tanh_mul_add_norm_scale_ref(
    x: Tensor,
    weight: Optional[Tensor],
    bias: Optional[Tensor],
    scale: Tensor,
    shift: Tensor,
    weight2: Optional[Tensor],
    bias2: Optional[Tensor],
    scale2: Tensor,
    norm_type: str,
    eps: float,
) -> Tuple[Tensor, Tensor]:
    out_dtype = x.dtype
    # First norm — y is materialized in out_dtype (matches CuTeDSL: it stores
    # the first result to gmem in output dtype before doing norm2).
    y = fused_norm_tanh_mul_add_ref(x, weight, bias, scale, shift, norm_type, eps)

    # Second norm uses y already cast to out_dtype, then re-promotes for fp32 math.
    y_fp32 = y.float()
    w2 = weight2.float() if weight2 is not None else None
    b2 = bias2.float() if bias2 is not None else None
    sc2 = scale2.float()
    norm2 = _norm(y_fp32, w2, b2, norm_type, eps)
    y2 = norm2 * (1 + sc2)
    return y, y2.to(out_dtype)


def fused_norm_scale_shift_ref(
    x: Tensor,
    weight: Optional[Tensor],
    bias: Optional[Tensor],
    scale: Tensor,
    shift: Tensor,
    norm_type: str,
    eps: float,
) -> Tensor:
    out_dtype = x.dtype
    x, weight, bias, scale, shift = (
        v.float() if isinstance(v, Tensor) else v
        for v in [x, weight, bias, scale, shift]
    )
    norm = _norm(x, weight, bias, norm_type, eps)
    return _apply_scale_shift(norm, scale, shift).to(out_dtype)


def fused_scale_residual_norm_scale_shift_ref(
    residual: Tensor,
    x: Tensor,
    gate,
    weight: Optional[Tensor],
    bias: Optional[Tensor],
    scale: Tensor,
    shift: Tensor,
    norm_type: str,
    eps: float,
) -> Tuple[Tensor, Tensor]:
    out_dtype = x.dtype
    residual, x, gate, weight, bias, scale, shift = (
        v.float() if isinstance(v, Tensor) else v
        for v in [residual, x, gate, weight, bias, scale, shift]
    )
    if isinstance(gate, int):
        merged = residual + gate * x
    elif gate is None:
        merged = residual + x
    else:
        if gate.ndim == 4:
            num_frame = gate.shape[1]
            x_fld = rearrange(x, "b (f l) d -> b f l d", f=num_frame)
            merged = residual + rearrange(x_fld * gate, "b f l d -> b (f l) d")
        else:
            g = rearrange(gate, "b d -> b 1 d") if gate.ndim == 2 else gate
            merged = residual + g * x
    norm = _norm(merged, weight, bias, norm_type, eps)
    y = _apply_scale_shift(norm, scale, shift)
    return y.to(out_dtype), merged.to(out_dtype)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_tensor(
    index_mode: str, shape: Tuple[int, int, int, int], dtype: torch.dtype
) -> Optional[Tensor]:
    if index_mode == "NAT":
        return None
    return torch.randn(*SHAPE_MAP[index_mode](*shape), device=DEVICE, dtype=dtype)


# ---------------------------------------------------------------------------
# Drivers
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_norm_tanh_mul_add(
    shape=SHAPES_3D_ONLY[0],
    dtype=DTYPES[0],
    affine_dtype=DTYPES[0],
    scale_dtype=DTYPES[0],
    shift_dtype=DTYPES[0],
    norm_type=NORM_TYPES[0],
    affine_mode=AFFINE_MODES[0],
    scale_mode="BSD",
    shift_mode="BSD",
    eps=1e-5,
):
    x = _make_tensor("BSD", shape, dtype)
    weight = _make_tensor(affine_mode, shape, affine_dtype)
    bias = _make_tensor(affine_mode, shape, affine_dtype)
    scale = _make_tensor(scale_mode, shape, scale_dtype)
    shift = _make_tensor(shift_mode, shape, shift_dtype)
    y_dev = fused_norm_tanh_mul_add_triton(
        x, weight, bias, scale, shift, norm_type, eps
    )
    y_ref = fused_norm_tanh_mul_add_ref(x, weight, bias, scale, shift, norm_type, eps)
    torch.testing.assert_close(y_dev, y_ref, atol=_tol(dtype), rtol=_tol(dtype))


@torch.no_grad()
def run_norm_tanh_mul_add_norm_scale(
    shape=SHAPES_3D_ONLY[0],
    dtype=DTYPES[0],
    affine_dtype=DTYPES[0],
    scale_dtype=DTYPES[0],
    shift_dtype=DTYPES[0],
    norm_type=NORM_TYPES[0],
    affine_mode=AFFINE_MODES[0],
    scale_mode="BSD",
    shift_mode="BSD",
    scale2_mode="BSD",
    eps=1e-5,
):
    x = _make_tensor("BSD", shape, dtype)
    weight = _make_tensor(affine_mode, shape, affine_dtype)
    bias = _make_tensor(affine_mode, shape, affine_dtype)
    scale = _make_tensor(scale_mode, shape, scale_dtype)
    shift = _make_tensor(shift_mode, shape, shift_dtype)
    weight2 = _make_tensor(affine_mode, shape, affine_dtype)
    bias2 = _make_tensor(affine_mode, shape, affine_dtype)
    scale2 = _make_tensor(scale2_mode, shape, scale_dtype)
    y_dev, y2_dev = fused_norm_tanh_mul_add_norm_scale_triton(
        x, weight, bias, scale, shift, weight2, bias2, scale2, norm_type, eps
    )
    y_ref, y2_ref = fused_norm_tanh_mul_add_norm_scale_ref(
        x, weight, bias, scale, shift, weight2, bias2, scale2, norm_type, eps
    )
    torch.testing.assert_close(y_dev, y_ref, atol=_tol(dtype), rtol=_tol(dtype))
    torch.testing.assert_close(y2_dev, y2_ref, atol=_tol(dtype), rtol=_tol(dtype))


@torch.no_grad()
def run_norm_scale_shift(
    shape=SHAPES[0],
    dtype=DTYPES[0],
    affine_dtype=DTYPES[0],
    scale_dtype=DTYPES[0],
    shift_dtype=DTYPES[0],
    norm_type=NORM_TYPES[0],
    affine_mode=AFFINE_MODES[0],
    scale_mode="BSD",
    shift_mode="BSD",
    eps=1e-5,
):
    x = _make_tensor("BSD", shape, dtype)
    weight = _make_tensor(affine_mode, shape, affine_dtype)
    bias = _make_tensor(affine_mode, shape, affine_dtype)
    scale = _make_tensor(scale_mode, shape, scale_dtype)
    shift = _make_tensor(shift_mode, shape, shift_dtype)
    y_dev = fused_norm_scale_shift_triton(x, weight, bias, scale, shift, norm_type, eps)
    y_ref = fused_norm_scale_shift_ref(x, weight, bias, scale, shift, norm_type, eps)
    torch.testing.assert_close(y_dev, y_ref, atol=_tol(dtype), rtol=_tol(dtype))


@torch.no_grad()
def run_scale_resi_norm_scale_shift(
    shape=SHAPES[0],
    dtype=DTYPES[0],
    affine_dtype=DTYPES[0],
    scale_dtype=DTYPES[0],
    shift_dtype=DTYPES[0],
    norm_type=NORM_TYPES[0],
    affine_mode=AFFINE_MODES[0],
    gate_mode="B1D",
    scale_mode="BSD",
    shift_mode="BSD",
    eps=1e-5,
):
    residual = _make_tensor("BSD", shape, dtype)
    x = _make_tensor("BSD", shape, dtype)
    gate = _make_tensor(gate_mode, shape, dtype)
    weight = _make_tensor(affine_mode, shape, affine_dtype)
    bias = _make_tensor(affine_mode, shape, affine_dtype)
    scale = _make_tensor(scale_mode, shape, scale_dtype)
    shift = _make_tensor(shift_mode, shape, shift_dtype)
    y_dev, res_dev = fused_scale_residual_norm_scale_shift_triton(
        residual, x, gate, weight, bias, scale, shift, norm_type, eps
    )
    y_ref, res_ref = fused_scale_residual_norm_scale_shift_ref(
        residual, x, gate, weight, bias, scale, shift, norm_type, eps
    )
    torch.testing.assert_close(y_dev, y_ref, atol=_tol(dtype), rtol=_tol(dtype))
    torch.testing.assert_close(res_dev, res_ref, atol=_tol(dtype), rtol=_tol(dtype))


# ---------------------------------------------------------------------------
# Sanity test: validation helper is still exported correctly.
# ---------------------------------------------------------------------------


def test_validate_scale_shift_rejects_non_divisible_frames():
    with pytest.raises(ValueError, match=r"S\(10\) must be divisible by F\(4\)"):
        validate_scale_shift(
            torch.empty((1, 4, 1, 256), device=DEVICE, dtype=torch.float16),
            1,
            10,
            256,
        )


# ---------------------------------------------------------------------------
# Test classes: fused_norm_tanh_mul_add (single norm)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("norm_type", NORM_TYPES)
class TestFusedNormTanhMulAdd:
    @pytest.mark.parametrize("shape", SHAPES_3D_ONLY)
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_shape_dtype(self, shape, dtype, norm_type):
        run_norm_tanh_mul_add(shape=shape, dtype=dtype, norm_type=norm_type)

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_dtype_affine(self, dtype, norm_type):
        run_norm_tanh_mul_add(affine_dtype=dtype, norm_type=norm_type)

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_dtype_scale_shift(self, dtype, norm_type):
        run_norm_tanh_mul_add(scale_dtype=dtype, shift_dtype=dtype, norm_type=norm_type)

    @pytest.mark.parametrize("affine_mode", AFFINE_MODES)
    def test_affine_mode(self, affine_mode, norm_type):
        run_norm_tanh_mul_add(affine_mode=affine_mode, norm_type=norm_type)

    @pytest.mark.parametrize("index_mode", INDEX_MODES_3D)
    def test_index_mode(self, index_mode, norm_type):
        run_norm_tanh_mul_add(
            scale_mode=index_mode, shift_mode=index_mode, norm_type=norm_type
        )


# ---------------------------------------------------------------------------
# Test classes: fused_norm_tanh_mul_add_norm_scale (double norm)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("norm_type", NORM_TYPES)
class TestFusedNormTanhMulAddNormScale:
    @pytest.mark.parametrize("shape", SHAPES_3D_ONLY)
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_shape_dtype(self, shape, dtype, norm_type):
        run_norm_tanh_mul_add_norm_scale(shape=shape, dtype=dtype, norm_type=norm_type)

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_dtype_affine(self, dtype, norm_type):
        run_norm_tanh_mul_add_norm_scale(affine_dtype=dtype, norm_type=norm_type)

    @pytest.mark.parametrize("affine_mode", AFFINE_MODES)
    def test_affine_mode(self, affine_mode, norm_type):
        run_norm_tanh_mul_add_norm_scale(affine_mode=affine_mode, norm_type=norm_type)

    @pytest.mark.parametrize("index_mode", INDEX_MODES_3D)
    def test_index_mode(self, index_mode, norm_type):
        run_norm_tanh_mul_add_norm_scale(
            scale_mode=index_mode,
            shift_mode=index_mode,
            scale2_mode=index_mode,
            norm_type=norm_type,
        )


# ---------------------------------------------------------------------------
# Test classes: fused_norm_scale_shift (no residual / no gate)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("norm_type", NORM_TYPES)
class TestFusedNormScaleShift:
    @pytest.mark.parametrize("shape", SHAPES)
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_shape_dtype(self, shape, dtype, norm_type):
        run_norm_scale_shift(shape=shape, dtype=dtype, norm_type=norm_type)

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_dtype_affine(self, dtype, norm_type):
        run_norm_scale_shift(affine_dtype=dtype, norm_type=norm_type)

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_dtype_scale_shift(self, dtype, norm_type):
        run_norm_scale_shift(scale_dtype=dtype, shift_dtype=dtype, norm_type=norm_type)

    @pytest.mark.parametrize("affine_mode", AFFINE_MODES)
    def test_affine_mode(self, affine_mode, norm_type):
        run_norm_scale_shift(affine_mode=affine_mode, norm_type=norm_type)

    @pytest.mark.parametrize("index_mode", INDEX_MODES)
    def test_index_mode(self, index_mode, norm_type):
        run_norm_scale_shift(
            scale_mode=index_mode, shift_mode=index_mode, norm_type=norm_type
        )


# ---------------------------------------------------------------------------
# Test classes: fused_scale_residual_norm_scale_shift
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("norm_type", NORM_TYPES)
class TestFusedScaleResidualNormScaleShift:
    @pytest.mark.parametrize("shape", SHAPES)
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_shape_dtype(self, shape, dtype, norm_type):
        run_scale_resi_norm_scale_shift(shape=shape, dtype=dtype, norm_type=norm_type)

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_dtype_affine(self, dtype, norm_type):
        run_scale_resi_norm_scale_shift(affine_dtype=dtype, norm_type=norm_type)

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_dtype_scale_shift(self, dtype, norm_type):
        run_scale_resi_norm_scale_shift(
            scale_dtype=dtype, shift_dtype=dtype, norm_type=norm_type
        )

    @pytest.mark.parametrize("affine_mode", AFFINE_MODES)
    def test_affine_mode(self, affine_mode, norm_type):
        run_scale_resi_norm_scale_shift(affine_mode=affine_mode, norm_type=norm_type)

    @pytest.mark.parametrize("index_mode", INDEX_MODES)
    def test_scale_shift_index_mode(self, index_mode, norm_type):
        run_scale_resi_norm_scale_shift(
            scale_mode=index_mode, shift_mode=index_mode, norm_type=norm_type
        )

    @pytest.mark.parametrize("index_mode", INDEX_MODES)
    def test_gate_index_mode(self, index_mode, norm_type):
        run_scale_resi_norm_scale_shift(gate_mode=index_mode, norm_type=norm_type)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
