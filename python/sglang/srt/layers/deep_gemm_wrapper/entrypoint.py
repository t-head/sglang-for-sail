import logging
from contextlib import contextmanager
from typing import Any, Optional, Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.deep_gemm_wrapper import compile_utils
from sglang.srt.layers.deep_gemm_wrapper.configurer import (  # noqa: F401
    DEEPGEMM_BLACKWELL,
    DEEPGEMM_NEED_TMA_ALIGNED_SCALES,
    DEEPGEMM_SCALE_UE8M0,
    ENABLE_JIT_DEEPGEMM,
)
from sglang.srt.utils.device import get_device_sm, is_sail

logger = logging.getLogger(__name__)

if ENABLE_JIT_DEEPGEMM:
    import deep_gemm

    # PPU deep_gemm does not have get_mn_major_tma_aligned_tensor, using fake api here
    try:
        from deep_gemm.utils.layout import (
            get_mn_major_tma_aligned_tensor as _get_mn_major_tma_aligned_tensor,
        )

        def get_mn_major_tma_aligned_tensor(sf: torch.Tensor) -> torch.Tensor:
            """Transform ``sf`` into an MN-major, TMA-aligned layout for DeepGEMM.

            When ``sf`` is already in that layout, sgl-deep-gemm's fast path
            (<= 0.1.4.post1) returns a NON-OWNING ``torch::from_blob`` alias of
            ``sf`` across the TVM-FFI boundary. Callers rebind the result over
            their only reference (``x = get_mn_major_tma_aligned_tensor(x)``),
            which frees the storage while the GEMM still reads through the alias
            -- a use-after-free that surfaces as NaN logits or "pointer resides
            on host memory" during CUDA graph capture once the allocator reuses
            the block. Hand back ``sf`` itself in that case so ownership is
            preserved.
            """
            out = _get_mn_major_tma_aligned_tensor(sf)
            if out.data_ptr() == sf.data_ptr():
                assert out.shape == sf.shape and out.stride() == sf.stride()
                return sf
            return out

    except:

        def get_mn_major_tma_aligned_tensor(hidden_states_scale):
            return hidden_states_scale


def preprocess_mxfp4_scales(scales: torch.Tensor) -> torch.Tensor:
    """Convert raw E8M0 (uint8) MXFP4 scales into the uint16-packed,
    transposed-contiguous layout required by DeepGEMM FP4 GEMM kernels.

    Delegates to ``deep_gemm.preprocess_mxfp4_scales`` when available and
    falls back to the pure-PyTorch implementation
    (:func:`sglang.srt.layers.quantization.ppu_mxfp4_utils.preprocess_mxfp4_scales_torch`)
    with identical output semantics otherwise.
    """
    return compile_utils._preprocess_mxfp4_scales_impl(scales)


_SANITY_CHECK = envs.SGLANG_DEEPGEMM_SANITY_CHECK.get()


_is_sail = is_sail()
_device_sm = get_device_sm()  # cached: queried on the per-layer MoE hot path


def _int8_tuner_config(*args, **kwargs):
    # FP8 builds of DeepGemm may omit the optional INT8 tuner.
    from sglang.srt.layers import deep_gemm_tuner as tuner

    return tuner.get_deep_gemm_config(*args, **kwargs)


def try_deepgemm_bf16_linear(
    x: torch.Tensor, weight: torch.Tensor
) -> Optional[torch.Tensor]:
    """BF16 linear on PPU SM90, or None when the caller should use its fallback."""
    if not (
        ENABLE_JIT_DEEPGEMM
        and _is_sail
        and _device_sm == 90
        and x.is_cuda
        and x.device == weight.device
        and x.ndim == weight.ndim == 2
        and x.dtype == weight.dtype == torch.bfloat16
        and x.shape[1] == weight.shape[1]
        and x.stride(1) == weight.stride(1) == 1
        # TMA outer strides, including the contiguous output, align to 16 bytes.
        and x.stride(0) % 8 == 0
        and weight.stride(0) % 8 == 0
        and weight.shape[0] % 8 == 0
    ):
        return None

    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

    if is_batch_invariant_mode_enabled():
        return None
    gemm = getattr(deep_gemm, "bf16_gemm_nt", None)
    if not callable(gemm):
        return None
    out = torch.empty((x.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device)
    gemm(x, weight, out)
    return out


# TODO maybe rename these functions
def grouped_gemm_nt_f8f8bf16_masked(
    lhs: Tuple[torch.Tensor, torch.Tensor],
    rhs: Tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m: int,
    overlap_args: Optional[Any] = None,
    max_block_n: int = 256,
    recipe_a: Optional[Tuple[int, int]] = None,
    recipe_b: Optional[Tuple[int, int]] = None,
    configs: Tuple = None,
):
    num_groups, _, k = lhs[0].shape
    _, n, _ = rhs[0].shape
    kernel_type = compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_F8F8BF16_MASKED
    if _is_sail and lhs[1].shape[-1] == 1 and rhs[1].shape[-1] == 1:
        kernel_type = (
            compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_F8F8BF16_MASKED_CHANNEL
        )

    _sanity_check_input(lhs)
    _sanity_check_input(rhs)

    lhs = _ensure_cuda(lhs)
    rhs = _ensure_cuda(rhs)

    with compile_utils.deep_gemm_execution_hook(
        expected_m, n, k, num_groups, kernel_type
    ):
        with configure_deep_gemm_num_sms(
            overlap_args.num_sms if overlap_args is not None else None
        ):
            fp4_kwargs = {}
            if recipe_a is not None:
                fp4_kwargs["recipe_a"] = recipe_a
            if recipe_b is not None:
                fp4_kwargs["recipe_b"] = recipe_b

            if _is_sail and _device_sm == 90:
                if overlap_args is not None or configs is not None:
                    raise NotImplementedError(
                        "PPU 1.7 masked FP8 GEMM does not support overlap or configs"
                    )
                return deep_gemm.ppu0017_m_grouped_fp8_fp4_gemm_nt_masked(
                    lhs,
                    rhs,
                    out,
                    masked_m,
                    expected_m,
                    disable_ue8m0_cast=True,
                    **fp4_kwargs,
                )

            gemm_fn = (
                deep_gemm.m_grouped_fp8_fp4_gemm_nt_masked
                if _is_sail
                else deep_gemm.fp8_m_grouped_gemm_nt_masked
            )

            return gemm_fn(
                lhs,
                rhs,
                out,
                masked_m,
                expected_m,
                **fp4_kwargs,
                **(dict(disable_ue8m0_cast=True) if _is_sail else {}),
                **(
                    (
                        dict(
                            enable_overlap=True,
                            max_block_n=max_block_n,
                            signal=overlap_args.signal,
                        )
                        if not _is_sail  # PPU has different SBO arg name with upstream
                        else dict(
                            enable_sbo_overlap=True,
                            max_block_n=max_block_n,
                            signal=overlap_args.signal,
                        )
                    )
                    if overlap_args is not None
                    else {}
                ),
                **(
                    dict(
                        configs=configs,
                    )
                    if _is_sail and configs is not None
                    else {}
                ),
            )


def grouped_gemm_nt_f8f4bf16_masked_ue8m0(
    lhs: Tuple[torch.Tensor, torch.Tensor],
    rhs: Tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m: int,
    gran_k_a: int = 32,
    gran_k_b: int = 32,
):
    """PPU SM90 A8W4: FP8 activations x packed-FP4 weights, m-grouped masked.

    ``lhs`` is ``(fp8_e4m3 [G, max_m, K], scales)``: GEMM1 uses row-major
    power-of-two fp32 scales, while DeepGEMM activation supplies native packed
    int32 scales for GEMM2. Both describe group-32 activation quantization.
    ``rhs`` is ``(int8-packed-e2m1 [G, N, K // 2], scales)``. Weight scales
    may be row-major fp32 or native packed int32. DeepGEMM checks matching
    SFA/SFB dtypes before packing, so normalize mixed pairs at this boundary.

    The ``ppu0017_m_grouped_fp8_fp4_gemm_nt_masked`` path only reaches the
    A8W4 CUTLASS kernel when the transformed SFA comes back as ``int32``. The
    library produces that for ``gran_k in (16, 32)`` **and**
    ``disable_ue8m0_cast=False`` -- it then packs the caller's fp32 scales into
    its own UE8M0 tile layout. So unlike the f8f8 wrapper above, this one must
    not pass ``disable_ue8m0_cast=True``: that leaves SFA as fp32 and silently
    falls through to the FP8xFP8 masked kernel, which reads a packed-FP4 B one
    byte per element and computes garbage instead of raising.

    FP32 scale tensors must already be powers of two. The pack kernel extracts
    the fp32 exponent field verbatim (``values[i] >> 23``) rather than rounding
    up, so a non-power-of-two scale loses up to 2x of magnitude silently.
    Producers: ``per_token_group_quant_8bit_v2`` with ``scale_ue8m0=True`` for
    activations, and the checkpoint's E8M0 expert scales for weights.

    ``gran_k_a`` is fixed at 32 by the kernel: its SFA/SFB TMA descriptors are
    built with ``actual_k / 32`` hardcoded ("sfa/sfb's tile are fixed" in
    ``sm90_ppu_fp8_fp4_gemm_1d1d.hpp``), so a coarser activation granularity
    cannot be expressed even though ``recipe_a`` accepts one.

    No down-GEMM overlap: the underlying API is ``void`` and its pybind does not
    expose ``enable_sbo_overlap`` / ``max_block_n`` / ``signal``, so callers must
    not pass ``overlap_args`` on this path (the f8f8 wrapper above does, which
    would raise TypeError here). Always returns None.
    """
    assert _is_sail, "A8W4 m-grouped masked is a PPU-only deep_gemm path"
    assert _device_sm == 90, f"A8W4 m-grouped masked needs PPU SM90, got {_device_sm}"
    assert gran_k_a == 32 and gran_k_b == 32, (
        "the A8W4 kernel hardcodes a K granularity of 32 for both scale "
        f"tensors, got gran_k_a={gran_k_a} gran_k_b={gran_k_b}"
    )

    num_groups, _, k = lhs[0].shape
    _, n, _ = rhs[0].shape
    kernel_type = compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_F8F4BF16_MASKED_UE8M0

    _sanity_check_input(lhs)
    _sanity_check_input(rhs)

    lhs = _ensure_cuda(lhs)
    rhs = _ensure_cuda(rhs)

    # Native activation/weight scales must enter the masked API together.
    if lhs[1].dtype != rhs[1].dtype:
        if lhs[1].dtype != torch.int32:
            lhs = (
                lhs[0],
                deep_gemm.transform_sf_into_required_layout(
                    lhs[1], lhs[0].shape[1], k, (1, gran_k_a), num_groups=num_groups
                ),
            )
        if rhs[1].dtype != torch.int32:
            rhs = (
                rhs[0],
                deep_gemm.transform_sf_into_required_layout(
                    rhs[1], n, k, (1, gran_k_b), num_groups=num_groups
                ),
            )

    with compile_utils.deep_gemm_execution_hook(
        expected_m, n, k, num_groups, kernel_type
    ):
        with configure_deep_gemm_num_sms(None):
            return deep_gemm.ppu0017_m_grouped_fp8_fp4_gemm_nt_masked(
                lhs,
                rhs,
                out,
                masked_m,
                expected_m,
                # 2-tuple recipes: `transform_sf_pair_into_required_layout`
                # forwards them with `is_sfa=nullopt`, which is the only form
                # the 2-tuple branch of `transform_sf_into_required_layout`
                # accepts.
                recipe_a=(1, gran_k_a),
                recipe_b=(1, gran_k_b),
                disable_ue8m0_cast=False,
            )


def grouped_gemm_nt_f8f4bf16_nopad(
    lhs, rhs, out, m_indices, m_rows=None, inv_scale=1.0
):
    assert _is_sail and get_device_sm() >= 89, "W4A8 requires SAIL SM89+"
    m, k = lhs[0].shape
    e, n, _ = rhs[0].shape
    with compile_utils.deep_gemm_execution_hook(
        m,
        n,
        k,
        e,
        compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_F8F4BF16_NOPAD,
    ):
        deep_gemm.m_grouped_gemm_fp8_fp4_bf16_nt_nopad(
            lhs, rhs, out, m_indices, m_rows, inv_scale=inv_scale
        )


def grouped_gemm_nt_f8f4bf16_masked(lhs, rhs, out, masked_m, expected_m, inv_scale=1.0):
    assert _is_sail and get_device_sm() >= 89, "W4A8 requires SAIL SM89+"
    e, _, k = lhs[0].shape
    _, n, _ = rhs[0].shape
    with compile_utils.deep_gemm_execution_hook(
        expected_m,
        n,
        k,
        e,
        compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_F8F4BF16_MASKED,
    ):
        deep_gemm.m_grouped_gemm_fp8_fp4_bf16_nt_masked(
            lhs, rhs, out, masked_m, expected_m, inv_scale=inv_scale
        )


def grouped_gemm_nt_f8f4bf16_fused(
    lhs,
    rhs,
    out,
    m_rows,
    expert_ids_and_cumsum,
    sorted_token_ids,
    aligned_num_m_blocks,
    configs,
    inv_scale=1.0,
):
    assert _is_sail and get_device_sm() >= 89, "W4A8 requires SAIL SM89+"
    m, k = lhs[0].shape
    e, n, _ = rhs[0].shape
    with compile_utils.deep_gemm_execution_hook(
        m,
        n,
        k,
        e,
        compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_F8F4BF16_FUSED,
        topk=out.shape[0] // m if m else 1,
    ):
        deep_gemm.m_grouped_gemm_fp8_fp4_bf16_nt_fused(
            lhs,
            rhs,
            out,
            m_rows,
            expert_ids_and_cumsum,
            sorted_token_ids,
            aligned_num_m_blocks,
            configs,
            inv_scale=inv_scale,
        )


def _ensure_cuda(
    pair: Tuple[torch.Tensor, torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    return (
        pair[0].cuda() if not pair[0].is_cuda else pair[0],
        pair[1].cuda() if not pair[1].is_cuda else pair[1],
    )


def grouped_gemm_nt_bf16_masked(
    a: torch.Tensor,
    b: torch.Tensor,
    d: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m: int,
    overlap_args: Optional[Any] = None,
    max_block_n: int = 256,
    configs=None,
):
    num_groups, _, k = a.shape
    _, n, _ = b.shape
    kernel_type = compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_BF16_MASKED

    with compile_utils.deep_gemm_execution_hook(
        expected_m, n, k, num_groups, kernel_type
    ):
        if _is_sail and _device_sm == 90:
            if overlap_args is not None or configs is not None:
                raise NotImplementedError(
                    "PPU 1.7 masked BF16 GEMM does not support overlap or configs"
                )
            return deep_gemm.ppu0017_m_grouped_bf16_gemm_nt_masked(
                a, b, d, masked_m, expected_m
            )

        gemm_fn = (
            deep_gemm.m_grouped_bf16_gemm_nt_masked
            if _is_sail
            else deep_gemm.m_grouped_gemm_bf16_bf16_bf16_nt_masked
        )
        return gemm_fn(
            a,
            b,
            d,
            masked_m,
            expected_m,
            **(
                dict(
                    enable_sbo_overlap=True,
                    max_block_n=max_block_n,
                    signal=overlap_args.signal,
                )
                if overlap_args is not None
                else {}
            ),
            **(
                dict(
                    configs=configs,
                )
                if _is_sail and configs is not None
                else {}
            ),
        )


def grouped_gemm_nt_f8f8bf16_contig(
    lhs: Tuple[torch.Tensor, torch.Tensor],
    rhs: Tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    m_indices: torch.Tensor,
    recipe_a: Optional[Tuple[int, int]] = None,
    recipe_b: Optional[Tuple[int, int]] = None,
    configs: Tuple = None,
):
    m, k = lhs[0].shape
    num_groups, n, _ = rhs[0].shape
    kernel_type = compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_F8F8BF16_CONTIG
    if _is_sail and lhs[1].shape[-1] == 1 and rhs[1].shape[-1] == 1:
        kernel_type = (
            compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_F8F8BF16_CONTIG_CHANNEL
        )

    if m == 0:
        return

    _sanity_check_input(lhs)
    _sanity_check_input(rhs)

    fp4_kwargs = {}
    if recipe_a is not None:
        fp4_kwargs["recipe_a"] = recipe_a
    if recipe_b is not None:
        fp4_kwargs["recipe_b"] = recipe_b

    with compile_utils.deep_gemm_execution_hook(m, n, k, num_groups, kernel_type):
        # PPU deep_gemm renamed m_grouped_fp8_gemm_nt_contiguous to
        # m_grouped_fp8_fp4_gemm_nt_contiguous
        gemm_fn = (
            deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous
            if _is_sail
            else deep_gemm.m_grouped_fp8_gemm_nt_contiguous
        )
        gemm_fn(
            lhs,
            rhs,
            out,
            m_indices,
            **fp4_kwargs,
            **(dict(disable_ue8m0_cast=True) if _is_sail else {}),
            **(
                dict(
                    configs=configs,
                )
                if _is_sail and _device_sm != 90 and configs is not None
                else {}
            ),
        )


def grouped_gemm_nt_bf16_contig(
    a: torch.Tensor,
    b: torch.Tensor,
    d: torch.Tensor,
    m_indices: torch.Tensor,
    configs=None,
):
    m, k = a.shape
    num_groups, n, _ = b.shape
    kernel_type = compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_BF16_CONTIG

    with compile_utils.deep_gemm_execution_hook(m, n, k, num_groups, kernel_type):
        # PPU deep_gemm renamed m_grouped_gemm_bf16_bf16_bf16_nt_contiguous to
        # m_grouped_bf16_gemm_nt_contiguous
        gemm_fn = (
            deep_gemm.m_grouped_bf16_gemm_nt_contiguous
            if _is_sail
            else deep_gemm.m_grouped_gemm_bf16_bf16_bf16_nt_contiguous
        )
        gemm_fn(
            a,
            b,
            d,
            m_indices,
            **(
                dict(
                    configs=configs,
                )
                if _is_sail and _device_sm != 90 and configs is not None
                else {}
            ),
        )


def get_contiguous_layout_alignment(expected_m: int, num_groups: int) -> int:
    alignment = deep_gemm.get_mk_alignment_for_contiguous_layout()
    if isinstance(alignment, tuple):
        alignment = alignment[0]

    theoretical_alignment = getattr(
        deep_gemm, "get_theoretical_mk_alignment_for_contiguous_layout", None
    )
    if theoretical_alignment is None:
        return alignment

    per_group_m = (expected_m + num_groups - 1) // num_groups
    try:
        try:
            candidate = theoretical_alignment(per_group_m)
        except TypeError:
            candidate = theoretical_alignment(
                expected_m=expected_m, num_groups=num_groups
            )
    except Exception:
        return alignment
    return candidate if 0 < candidate <= alignment else alignment


@contextmanager
def contiguous_layout_alignment_scope(alignment: Optional[int]):
    if alignment is None:
        yield
        return

    getter = getattr(deep_gemm, "get_mk_alignment_for_contiguous_layout", None)
    setter = getattr(deep_gemm, "set_mk_alignment_for_contiguous_layout", None)
    if getter is None or setter is None:
        yield
        return

    previous = getter()
    if isinstance(previous, tuple):
        previous = previous[0]
    setter(alignment)
    try:
        yield
    finally:
        setter(previous)


def gemm_nt_f8f8bf16(
    lhs: Tuple[torch.Tensor, torch.Tensor],
    rhs: Tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    recipe: Optional[Tuple[int, int, int]] = None,
    configs: Tuple = None,
):
    m, k = lhs[0].shape
    n, _ = rhs[0].shape
    num_groups = 1
    if recipe == (1, 32, 32):
        kernel_type = compile_utils.DeepGemmKernelType.GEMM_NT_F8F8BF16_BLOCK32
    elif _is_sail and lhs[1].shape[-1] == 1 and rhs[1].shape[-1] == 1:
        kernel_type = compile_utils.DeepGemmKernelType.GEMM_NT_F8F8BF16_CHANNEL
    else:
        kernel_type = compile_utils.DeepGemmKernelType.GEMM_NT_F8F8BF16

    _sanity_check_input(lhs)
    _sanity_check_input(rhs)

    with compile_utils.deep_gemm_execution_hook(m, n, k, num_groups, kernel_type):
        if _is_sail:
            gemm_fn = (
                deep_gemm.ppu0017_fp8_fp4_gemm_nt
                if _device_sm == 90
                else deep_gemm.fp8_fp4_gemm_nt
            )
            # Block-32 recipes dispatch to the PPU 1D1D kernel, which only
            # consumes UE8M0-packed scales. DeepGEMM must pack the fp32
            # scales itself (the pack kernel bit-shifts the float exponent,
            # so scales must be exact powers of two), hence the cast stays
            # enabled there. 128-gran recipes keep the pre-packed contract.
            if recipe == (1, 32, 32) and rhs[1].dtype == torch.int:
                # A pre-packed int32 weight scale only reaches DeepGEMM's int32
                # passthrough through the A/B recipe pair: the 3-tuple gives the
                # weight gran_mn=32, and the passthrough requires gran_mn==1, so
                # the already-packed buffer fails the pre-transform shape check.
                # Both granularities are 32 here, so the same kernel is selected.
                gemm_fn(
                    lhs,
                    rhs,
                    out,
                    recipe_a=(1, 32),
                    recipe_b=(1, 32),
                    disable_ue8m0_cast=lhs[1].dtype == torch.int,
                )
            else:
                gemm_fn(
                    lhs,
                    rhs,
                    out,
                    **({"recipe": recipe} if recipe is not None else {}),
                    disable_ue8m0_cast=recipe != (1, 32, 32),
                )
        else:
            deep_gemm.fp8_gemm_nt(
                lhs,
                rhs,
                out,
                **({"recipe": recipe} if recipe is not None else {}),
                disable_ue8m0_cast=True,
            )


def gemm_nt_mxfp8_f8f8bf16(
    lhs: Tuple[torch.Tensor, torch.Tensor],
    rhs: Tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
):
    m, k = lhs[0].shape
    n, _ = rhs[0].shape
    num_groups = 1
    kernel_type = compile_utils.DeepGemmKernelType.GEMM_NT_F8F8BF16

    _sanity_check_input(lhs)
    _sanity_check_input(rhs)

    disable_cast = lhs[1].dtype == torch.int and rhs[1].dtype == torch.int

    with compile_utils.deep_gemm_execution_hook(m, n, k, num_groups, kernel_type):
        gemm_fn = (
            deep_gemm.ppu0017_fp8_fp4_gemm_nt
            if _is_sail and _device_sm == 90
            else deep_gemm.fp8_fp4_gemm_nt
        )
        gemm_fn(
            lhs,
            rhs,
            out,
            recipe_a=(1, 32),
            recipe_b=(1, 32),
            disable_ue8m0_cast=disable_cast,
        )


def gemm_nt_bf16bf16f32(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    out: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
):
    m, k = lhs.shape
    n, _ = rhs.shape
    num_groups = 1
    kernel_type = compile_utils.DeepGemmKernelType.GEMM_NT_BF16BF16F32

    with compile_utils.deep_gemm_execution_hook(m, n, k, num_groups, kernel_type):
        # accumulate mode: D = A @ B^T + C, passed via `c=`.
        # `out` and `bias` must be float32 when accumulating.
        deep_gemm.bf16_gemm_nt(
            lhs, rhs, out, **({"c": bias} if bias is not None else {})
        )


def gemm_nt_bf16bf16bf16(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    out: torch.Tensor,
    configs: Tuple = None,
    *,
    warmup_m_list: Optional[Tuple[int, ...]] = None,
):
    # Dense BF16 GEMM with K-major (nt) operands only, i.e. both `lhs` [m, k]
    # and `rhs` [n, k] must be contiguous.
    assert _is_sail, "only ppu deepgemm support gemm_nt_bf16bf16bf16"

    m, k = lhs.shape
    n, _ = rhs.shape

    if m == 0:
        return

    kernel_type = compile_utils.DeepGemmKernelType.GEMM_NT_BF16BF16BF16
    warmup_kwargs = {} if warmup_m_list is None else {"m_list": warmup_m_list}
    with compile_utils.deep_gemm_execution_hook(
        m, n, k, 1, kernel_type, **warmup_kwargs
    ):
        if configs is None or _device_sm == 90:
            deep_gemm.bf16_gemm_nt(lhs, rhs, out)
        else:
            deep_gemm.bf16_gemm_nt(lhs, rhs, out, configs=configs)


def tf32_hc_prenorm_gemm(
    x: torch.Tensor,
    fn: torch.Tensor,
    out: torch.Tensor,
    sqrsum: torch.Tensor,
    num_splits: Optional[int],
):
    if x.shape[0] == 0:
        return
    deep_gemm.tf32_hc_prenorm_gemm(x, fn, out, sqrsum, num_splits=num_splits)


def tf32_hc_prenorm_gemm_dual(
    x: torch.Tensor,
    fn: torch.Tensor,
    fn2: torch.Tensor,
    out: torch.Tensor,
    out2: torch.Tensor,
    sqrsum: torch.Tensor,
    num_splits: Optional[int],
):
    if x.shape[0] == 0:
        return
    deep_gemm.tf32_hc_prenorm_gemm_dual(
        x, fn, fn2, out, out2, sqrsum, num_splits=num_splits
    )


def _ppu17_nopad_routing(a: torch.Tensor, b: torch.Tensor, m_indices: torch.Tensor):
    """Rebuild fused routing metadata for a compact (nopad) expert-sorted A.

    PPU1.7 dropped the nopad kernels, so the compact layout is fed to the
    fused kernel as topk=1 routes: each A row is one route whose expert id is
    m_indices[row] (-1 for block-align padding). The fused kernel then skips
    the -1 rows, which reproduces the old m_rows bound, and scatters D back to
    the same row order.
    """
    topk_ids = m_indices.contiguous().view(-1, 1).to(torch.int32)
    return deep_gemm.ppu0017_moe_align_block_size(a, b, topk_ids)


def grouped_gemm_nt_f8f8bf16_nopad(
    lhs: Tuple[torch.Tensor, torch.Tensor],
    rhs: Tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    m_indices: torch.Tensor,
    m_rows: torch.Tensor = None,
    configs=None,
):
    assert _is_sail, "only ppu deepgemm support grouped_gemm_nt_f8f8bf16_nopad"

    m, k = lhs[0].shape
    num_groups, n, _ = rhs[0].shape
    kernel_type = compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_F8F8BF16_NOPAD
    if _is_sail and lhs[1].shape[-1] == 1 and rhs[1].shape[-1] == 1:
        kernel_type = (
            compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_F8F8BF16_NOPAD_CHANNEL
        )

    _sanity_check_input(lhs)
    _sanity_check_input(rhs)

    with compile_utils.deep_gemm_execution_hook(m, n, k, num_groups, kernel_type):
        if _is_sail and _device_sm == 90:
            # PPU1.7 has no nopad kernel; the fused one accepts the compact
            # expert-sorted A as topk=1 routes and gathers by the routing ids.
            # SFA stays raw per-token float, same as the old nopad contract.
            (
                block_m,
                expert_ids_and_cumsum,
                sorted_token_ids,
                aligned_num_m_blocks,
            ) = _ppu17_nopad_routing(lhs[0], rhs[0], m_indices)
            deep_gemm.ppu0017_m_grouped_fp8_fp4_gemm_nt_fused(
                lhs,
                rhs,
                out,
                sorted_token_ids,
                expert_ids_and_cumsum,
                aligned_num_m_blocks,
                block_m=block_m,
                topk=1,
                disable_ue8m0_cast=True,
            )
        else:
            deep_gemm.m_grouped_gemm_fp8_fp8_bf16_nt_nopad(
                lhs, rhs, out, m_indices, m_rows, configs
            )


# int8 implementation
def gemm_nt_i8i8bf16(
    lhs: Tuple[torch.Tensor, torch.Tensor],
    rhs: Tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    configs=None,
):
    assert _is_sail, "only ppu deepgemm support gemm_nt_i8i8bf16"

    m, k = lhs[0].shape
    n, _ = rhs[0].shape
    num_groups = 1
    kernel_type = compile_utils.DeepGemmKernelType.GEMM_NT_I8I8BF16

    with compile_utils.deep_gemm_execution_hook(m, n, k, num_groups, kernel_type):
        deep_gemm.gemm_int8_int8_bf16_nt(lhs, rhs, out, configs)


def grouped_gemm_nt_i8i8bf16_contig(
    lhs: Tuple[torch.Tensor, torch.Tensor],
    rhs: Tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    m_indices: torch.Tensor,
    configs=None,
):
    assert _is_sail, "only ppu deepgemm support grouped_gemm_nt_i8i8bf16_contig"

    m, k = lhs[0].shape
    num_groups, n, _ = rhs[0].shape
    kernel_type = compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_I8I8BF16_CONTIG

    with compile_utils.deep_gemm_execution_hook(m, n, k, num_groups, kernel_type):
        deep_gemm.m_grouped_gemm_int8_int8_bf16_nt_contiguous(
            lhs, rhs, out, m_indices, configs
        )


def grouped_gemm_nt_i8i8bf16_masked(
    lhs: Tuple[torch.Tensor, torch.Tensor],
    rhs: Tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m: int,
    overlap_args: Optional[Any] = None,
    max_block_n: int = 256,
    configs=None,
):
    assert _is_sail, "only ppu deepgemm support grouped_gemm_nt_i8i8bf16_masked"

    num_groups, _, k = lhs[0].shape
    _, n, _ = rhs[0].shape
    kernel_type = compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_I8I8BF16_MASKED

    with compile_utils.deep_gemm_execution_hook(
        expected_m, n, k, num_groups, kernel_type
    ):
        deep_gemm.m_grouped_gemm_int8_int8_bf16_nt_masked(
            lhs,
            rhs,
            out,
            masked_m,
            expected_m,
            configs,
            **(
                dict(
                    enable_sbo_overlap=True,
                    max_block_n=max_block_n,
                    signal=overlap_args.signal,
                )
                if overlap_args is not None
                else {}
            ),
        )


def grouped_gemm_nt_i8i8bf16_nopad(
    lhs: Tuple[torch.Tensor, torch.Tensor],
    rhs: Tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    m_indices: torch.Tensor,
    m_rows: torch.Tensor = None,
    configs=None,
):
    assert _is_sail, "only ppu deepgemm support grouped_gemm_nt_i8i8bf16_nopad"

    m, k = lhs[0].shape
    num_groups, n, _ = rhs[0].shape
    kernel_type = compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_I8I8BF16_NOPAD

    with compile_utils.deep_gemm_execution_hook(m, n, k, num_groups, kernel_type):
        deep_gemm.m_grouped_gemm_int8_int8_bf16_nt_nopad(
            lhs, rhs, out, m_indices, m_rows, configs
        )


def grouped_gemm_nt_i8i4bf16_nopad(
    lhs: Tuple[torch.Tensor, torch.Tensor],
    rhs: Tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    m_indices: torch.Tensor,
    m_rows: torch.Tensor = None,
    configs=None,
):
    """W4A8-Int8 nopad path: INT8 activations x packed INT4 weights -> BF16."""
    assert _is_sail, "only ppu deepgemm support grouped_gemm_nt_i8i4bf16_nopad"

    m, k = lhs[0].shape
    num_groups, n, _ = rhs[0].shape
    best_config = (
        configs
        if configs is not None
        else _int8_tuner_config(
            m, n, k, num_groups=num_groups, nopad=True, dtype="int8"
        )
    )
    kernel_type = compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_I8I4BF16_NOPAD

    with compile_utils.deep_gemm_execution_hook(m, n, k, num_groups, kernel_type):
        deep_gemm.m_grouped_gemm_int8_int4_bf16_nt_nopad(
            lhs, rhs, out, m_indices, m_rows, configs=best_config
        )


def grouped_gemm_nt_i8i4bf16_masked(
    lhs: Tuple[torch.Tensor, torch.Tensor],
    rhs: Tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m: int,
    overlap_args: Optional[Any] = None,
    max_block_n: int = 256,
    configs=None,
):
    """W4A8-Int8 masked path: INT8 activations x packed INT4 weights -> BF16."""
    assert _is_sail, "only ppu deepgemm support grouped_gemm_nt_i8i4bf16_masked"

    num_groups, _, k = lhs[0].shape
    _, n, _ = rhs[0].shape
    best_config = (
        configs
        if configs is not None
        else _int8_tuner_config(
            expected_m, n, k, num_groups=num_groups, dtype="int8"
        )
    )
    kernel_type = compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_I8I4BF16_MASKED

    with compile_utils.deep_gemm_execution_hook(
        expected_m, n, k, num_groups, kernel_type
    ):
        return deep_gemm.m_grouped_gemm_int8_int4_bf16_nt_masked(
            lhs,
            rhs,
            out,
            masked_m,
            expected_m,
            configs=best_config,
            **(
                dict(
                    enable_sbo_overlap=True,
                    max_block_n=max_block_n,
                    signal=overlap_args.signal,
                )
                if overlap_args is not None
                else {}
            ),
        )


def grouped_gemm_nt_bf16_nopad(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    out: torch.Tensor,
    m_indices: torch.Tensor,
    m_rows: torch.Tensor = None,
    configs=None,
):
    assert _is_sail, "only ppu deepgemm support grouped_gemm_nt_bf16_nopad"

    m, k = lhs.shape
    num_groups, n, _ = rhs.shape
    kernel_type = compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_BF16_NOPAD

    with compile_utils.deep_gemm_execution_hook(m, n, k, num_groups, kernel_type):
        deep_gemm.m_grouped_gemm_bf16_bf16_bf16_nt_nopad(
            lhs, rhs, out, m_indices, m_rows, configs
        )


# mxfp4 implementation
def _as_packed_fp4(t: torch.Tensor) -> torch.Tensor:
    """View a uint8 packed-FP4 payload as int8 (kPackedFP4) for PPU1.7 kernels.

    PPU1.7 DeepGemm asserts packed FP4 operands are torch::kInt8
    (csrc/utils/math.hpp: kPackedFP4 = torch::kInt8), while the MXFP4 path
    produces uint8 payloads.  The view is bit-identical and zero cost.
    """
    return t.view(torch.int8) if t.dtype == torch.uint8 else t


def gemm_nt_f4f4bf16(
    lhs: Tuple[torch.Tensor, torch.Tensor],
    rhs: Tuple[torch.Tensor, torch.Tensor],
    bias: Optional[torch.Tensor],
    out: torch.Tensor,
    configs=None,
):
    assert _is_sail, "only ppu deepgemm support gemm_nt_f4f4bf16"

    m, k = lhs[0].shape
    n, _ = rhs[0].shape
    num_groups = 1

    kernel_type = (
        compile_utils.DeepGemmKernelType.GEMM_NT_F4F4BF16
        if bias is None
        else compile_utils.DeepGemmKernelType.GEMM_NT_F4F4BF16_BIAS
    )

    with compile_utils.deep_gemm_execution_hook(m, n, k, num_groups, kernel_type):
        if _device_sm == 90:
            # PPU1.7: gemm_fp4_fp4_bf16_nt is not available;
            # route through ppu0017_fp8_fp4_gemm_nt for FP4xFP4.
            lhs_scale_fp32 = _unpack_mxfp4_scales_to_fp32(lhs[1])
            rhs_scale_fp32 = _unpack_mxfp4_scales_to_fp32(rhs[1])
            deep_gemm.ppu0017_fp8_fp4_gemm_nt(
                (_as_packed_fp4(lhs[0]), lhs_scale_fp32),
                (_as_packed_fp4(rhs[0]), rhs_scale_fp32),
                out,
                disable_ue8m0_cast=False,
            )
            if bias is not None:
                out.add_(bias)
        else:
            deep_gemm.gemm_fp4_fp4_bf16_nt(lhs, rhs, bias, out, configs)


def grouped_gemm_nt_f4f4bf16_masked(
    lhs: Tuple[torch.Tensor, torch.Tensor],
    rhs: Tuple[torch.Tensor, torch.Tensor],
    bias: Optional[torch.Tensor],
    out: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m: int,
    overlap_args: Optional[Any] = None,
    max_block_n: int = 256,
    configs=None,
):
    assert _is_sail, "only ppu deepgemm support grouped_gemm_nt_f4f4bf16_masked"

    num_groups, _, k = lhs[0].shape
    _, n, _ = rhs[0].shape
    kernel_type = (
        compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_F4F4BF16_MASKED
        if bias is None
        else compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_F4F4BF16_MASKED_BIAS
    )

    with compile_utils.deep_gemm_execution_hook(
        expected_m, n, k, num_groups, kernel_type
    ):
        if _device_sm == 90:
            # SM90 weights are prepared once at load time. Only SFA from
            # legacy input/special activation quantizers can require packing.
            assert rhs[1].dtype == torch.int32, "SM90 FP4 weights must be preprocessed"
            act_scales = _sm90_mxfp4_activation_scales(
                lhs[1], lhs[0].shape[1], k * 2, num_groups
            )
            with configure_deep_gemm_num_sms(
                overlap_args.num_sms if overlap_args is not None else None
            ):
                deep_gemm.ppu0017_m_grouped_fp8_fp4_gemm_nt_masked(
                    (_as_packed_fp4(lhs[0]), act_scales),
                    (_as_packed_fp4(rhs[0]), rhs[1]),
                    out,
                    masked_m,
                    expected_m,
                    recipe_a=(1, 32),
                    recipe_b=(1, 32),
                    disable_ue8m0_cast=False,
                )
            # The fp8_fp4 masked kernel has no bias epilogue; emulate post-hoc.
            if bias is not None:
                # bias: [G, N] fp32; out: [G, M, N] bf16
                out.add_(bias.unsqueeze(1))
        else:
            with configure_deep_gemm_num_sms(
                overlap_args.num_sms if overlap_args is not None else None
            ):
                return deep_gemm.m_grouped_gemm_fp4_fp4_bf16_nt_masked(
                    lhs,
                    rhs,
                    bias,
                    out,
                    masked_m,
                    expected_m,
                    configs,
                    **(
                        dict(
                            enable_sbo_overlap=True,
                            max_block_n=max_block_n,
                            signal=overlap_args.signal,
                        )
                        if overlap_args is not None
                        else {}
                    ),
                )


def _unpack_mxfp4_scales_to_fp32(
    scales: torch.Tensor,
) -> torch.Tensor:
    """Convert E8M0 MXFP4 scales to fp32 at 1x32 granularity.

    Input: uint8 tensor of shape [..., S] (raw E8M0, one byte per 32-element
           group, e.g. an SM89-style scatter that relocates scales as bytes),
           or uint16 tensor of shape [..., S//2] (pair-packed, output of
           preprocess_mxfp4_scales, possibly transposed-contiguous).
    Output: fp32 tensor of shape [..., S] contiguous, where S = logical_k // 32.

    Each uint16 packs two adjacent E8M0 exponent bytes (lo = even group, hi = odd
    group).  E8M0 → fp32 is exact: fp32_bits = byte_val << 23.
    """
    if scales.dtype == torch.uint8:
        s_bytes = scales.contiguous()
    else:
        assert scales.dtype == torch.uint16, f"unexpected scale dtype {scales.dtype}"
        s = scales.contiguous()
        leading = s.shape[:-1]
        # Unpack uint16 pairs → individual E8M0 bytes (little-endian: lo then hi)
        s_bytes = s.view(torch.uint8).reshape(*leading, -1)  # [..., S]
    # E8M0 biased exponent → fp32 power-of-two
    s_fp32 = (s_bytes.to(torch.int32) << 23).view(torch.float32)
    return s_fp32


def _sm90_mxfp4_activation_scales(scales, m, logical_k, num_groups=None):
    """Preserve native SFA; pack SGLang input/special-activation scales only."""
    if scales.dtype == torch.int32:
        return scales
    # uint8 (raw scatter) and uint16 (pair-packed) inputs share the same
    # pipeline: decode E8M0 to fp32, then pack into the mn-major int32 GEMM
    # layout here. The PPU masked standard-dispatch scatter already emits
    # that layout (PACK_UE8M0_SAIL) and takes the passthrough above.
    return deep_gemm.transform_sf_into_required_layout(
        _unpack_mxfp4_scales_to_fp32(scales),
        m,
        logical_k,
        (1, 32),
        num_groups=num_groups,
    )


def grouped_gemm_nt_f4f4bf16_nopad(
    lhs: Tuple[torch.Tensor, torch.Tensor],
    rhs: Tuple[torch.Tensor, torch.Tensor],
    bias: Optional[torch.Tensor],
    out: torch.Tensor,
    m_indices: torch.Tensor,
    m_rows: torch.Tensor = None,
    configs=None,
):
    assert _is_sail, "only ppu deepgemm support grouped_gemm_nt_f4f4bf16_nopad"

    m, k = lhs[0].shape
    num_groups, n, _ = rhs[0].shape

    kernel_type = (
        compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_F4F4BF16_NOPAD
        if bias is None
        else compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_F4F4BF16_NOPAD_BIAS
    )

    with compile_utils.deep_gemm_execution_hook(m, n, k, num_groups, kernel_type):
        if _device_sm == 90:
            # PPU1.7 has no FP4 nopad kernel; feed the compact expert-sorted A
            # to the fused kernel as topk=1 routes. Its FP4 branch
            # (csrc/apis/gemm.hpp) gathers A and SFA by the routing ids, so SFA
            # stays raw token-order at the true 1x32 granularity -- the old
            # per-expert 128-row padding is no longer part of the contract.
            # recipe_a and recipe_b must be passed together, mirroring the
            # fused wrapper above.
            act_scale_fp32 = _unpack_mxfp4_scales_to_fp32(lhs[1])  # [m, logical_k//32]
            a_q = _as_packed_fp4(lhs[0])
            b_q = _as_packed_fp4(rhs[0])
            # SM90 weights are prepared once at load time.
            assert rhs[1].dtype == torch.int32, "SM90 FP4 weights must be preprocessed"
            (
                block_m,
                expert_ids_and_cumsum,
                sorted_token_ids,
                aligned_num_m_blocks,
            ) = _ppu17_nopad_routing(a_q, b_q, m_indices)
            deep_gemm.ppu0017_m_grouped_fp8_fp4_gemm_nt_fused(
                (a_q, act_scale_fp32),
                (b_q, rhs[1]),
                out,
                sorted_token_ids,
                expert_ids_and_cumsum,
                aligned_num_m_blocks,
                block_m=block_m,
                topk=1,
                recipe_a=(1, 32),
                recipe_b=(1, 32),
                disable_ue8m0_cast=False,
            )
            # The fused call carries no bias here; emulate post-hoc to keep the
            # nopad contract (per-expert bias added on the compact route rows).
            if bias is not None:
                out.add_(bias[m_indices])
        else:
            deep_gemm.m_grouped_gemm_fp4_fp4_bf16_nt_nopad(
                lhs, rhs, bias, out, m_indices, m_rows, configs
            )


def _get_w4a16_weight_shape(weight: torch.Tensor) -> Tuple[int, int, int]:
    if weight.dtype == torch.uint8:
        # W4FA16 MMA: [E, N, K/2], two FP4 values per byte.
        num_groups, n, packed_k = weight.shape
        return num_groups, n, packed_k * 2
    return weight.shape[0], weight.shape[2] // 2, weight.shape[1] * 16


def grouped_gemm_nt_bf16i4bf16_masked(
    lhs: torch.Tensor,
    rhs: Tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m: int,
    overlap_args: Optional[Any] = None,
    max_block_n: int = 256,
    configs=None,
):
    # lhs: shape [e, m, k], dtype bf16
    # rhs[0]: shape [e, k//16, n*2], dtype int32 (packed int4 weights)
    # rhs[1]: shape [e, k//group_size, n], dtype bf16 (scales)
    # where group_size is the quantization group size for int4 weights

    assert _is_sail, "only ppu deepgemm support grouped_gemm_nt_bf16i4bf16_masked"

    num_groups, _, k = lhs.shape
    _, n, _ = _get_w4a16_weight_shape(rhs[0])

    kernel_type = (
        compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_BF16I4BF16_MMA_MASKED
        if rhs[0].dtype == torch.uint8
        else compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_BF16I4BF16_MASKED
    )

    with compile_utils.deep_gemm_execution_hook(
        expected_m, n, k, num_groups, kernel_type
    ):
        deep_gemm.m_grouped_gemm_w4a16_masked(
            lhs,
            rhs,
            out,
            masked_m,
            expected_m,
            configs,
            **(
                dict(
                    enable_sbo_overlap=True,
                    max_block_n=max_block_n,
                    signal=overlap_args.signal,
                )
                if overlap_args is not None
                else {}
            ),
        )


def grouped_gemm_nt_bf16i4bf16_nopad(
    lhs: torch.Tensor,
    rhs: Tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    m_indices: torch.Tensor,
    m_rows: Optional[torch.Tensor] = None,
    configs=None,
):
    # lhs: shape [m, k], dtype bf16
    # rhs[0]: shape [e, k//16, n*2], dtype int32 (packed int4 weights)
    # rhs[1]: shape [e, k//group_size, n], dtype bf16 (scales)
    # where group_size is the quantization group size for int4 weights

    assert _is_sail, "only ppu deepgemm support grouped_gemm_nt_bf16i4bf16_nopad"

    m, k = lhs.shape
    num_groups, n, _ = _get_w4a16_weight_shape(rhs[0])

    kernel_type = (
        compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_BF16I4BF16_MMA_NOPAD
        if rhs[0].dtype == torch.uint8
        else compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_BF16I4BF16_NOPAD
    )

    with compile_utils.deep_gemm_execution_hook(m, n, k, num_groups, kernel_type):
        deep_gemm.m_grouped_gemm_w4a16_nopad(
            lhs,
            rhs,
            out,
            m_indices,
            m_rows,
            configs,
        )


def grouped_gemm_nt_bf16i4bf16_fused(
    lhs: torch.Tensor,
    rhs: Tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    m_rows: torch.Tensor,
    expert_ids_and_cumsum: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    aligned_num_m_blocks: torch.Tensor,
    configs: Tuple,
):
    assert _is_sail, f"only ppu deepgemm support {__name__}"

    m, k = lhs.shape
    num_groups, n, _ = _get_w4a16_weight_shape(rhs[0])
    if rhs[0].dtype == torch.uint8:
        kernel_type = (
            compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_BF16I4BF16_MMA_FUSED
        )
    elif rhs[1].dtype == torch.uint8:
        kernel_type = (
            compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_BF16I4BF16_VALU_FUSED
        )
    else:
        kernel_type = compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_BF16I4BF16_FUSED

    with compile_utils.deep_gemm_execution_hook(m, n, k, num_groups, kernel_type):
        deep_gemm.m_grouped_gemm_w4a16_fused(
            lhs,
            rhs,
            out,
            m_rows,
            expert_ids_and_cumsum,
            sorted_token_ids,
            aligned_num_m_blocks,
            configs,
        )


# fused variants (PPU1.7 FP8 gathers inputs and scatters routing slots)
# PPU1.7 FP8 receives BM; PPU1.5 retains its config tuple.


def grouped_gemm_nt_bf16bf16bf16_fused(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    out: torch.Tensor,
    m_rows: torch.Tensor,
    expert_ids_and_cumsum: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    aligned_num_m_blocks: torch.Tensor,
    configs: Tuple,
):
    assert _is_sail, f"only ppu deepgemm support {__name__}"
    assert isinstance(configs, tuple), (
        "configs is required for fused variants (provided by moe_align_block_size)"
    )

    m, k = lhs.shape
    num_groups, n, _ = rhs.shape
    kernel_type = compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_BF16_FUSED

    with compile_utils.deep_gemm_execution_hook(m, n, k, num_groups, kernel_type):
        deep_gemm.m_grouped_gemm_bf16_bf16_bf16_nt_fused(
            lhs,
            rhs,
            out,
            m_rows,
            expert_ids_and_cumsum,
            sorted_token_ids,
            aligned_num_m_blocks,
            configs,
        )


def grouped_gemm_nt_i8i8bf16_fused(
    lhs: Tuple[torch.Tensor, torch.Tensor],
    rhs: Tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    m_rows: torch.Tensor,
    expert_ids_and_cumsum: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    aligned_num_m_blocks: torch.Tensor,
    configs: Tuple,
):
    assert _is_sail, f"only ppu deepgemm support {__name__}"
    assert isinstance(configs, tuple), (
        "configs is required for fused variants (provided by moe_align_block_size)"
    )

    m, k = lhs[0].shape
    num_groups, n, _ = rhs[0].shape
    kernel_type = compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_I8I8BF16_FUSED

    with compile_utils.deep_gemm_execution_hook(m, n, k, num_groups, kernel_type):
        deep_gemm.m_grouped_gemm_int8_int8_bf16_nt_fused(
            lhs,
            rhs,
            out,
            m_rows,
            expert_ids_and_cumsum,
            sorted_token_ids,
            aligned_num_m_blocks,
            configs,
        )


if _is_sail and _device_sm == 90:
    # PPU1.7: align returns BM; each GEMM selects its other kernel parameters.
    def grouped_gemm_nt_f8f8bf16_fused(
        lhs: Tuple[torch.Tensor, torch.Tensor],
        rhs: Tuple[torch.Tensor, torch.Tensor],
        out: torch.Tensor,
        sorted_token_ids: torch.Tensor,
        expert_ids_and_cumsum: torch.Tensor,
        aligned_num_m_blocks: torch.Tensor,
        block_m: int,
        topk: int,
        bias: Optional[torch.Tensor] = None,
    ):
        m, k = lhs[0].shape
        num_groups, n, _ = rhs[0].shape
        kernel_type = compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_F8F8BF16_FUSED
        with compile_utils.deep_gemm_execution_hook(
            m,
            n,
            k,
            num_groups,
            kernel_type,
            topk=topk,
            block_m=block_m,
            with_bias=bias is not None,
        ):
            deep_gemm.ppu0017_m_grouped_fp8_fp4_gemm_nt_fused(
                lhs,
                rhs,
                out,
                sorted_token_ids,
                expert_ids_and_cumsum,
                aligned_num_m_blocks,
                block_m=block_m,
                topk=topk,
                bias=bias,
                disable_ue8m0_cast=True,
            )

    def moe_align_block_size(
        A: torch.Tensor,
        B: torch.Tensor,
        topk_ids: torch.Tensor,
        perchannel_quant: bool = False,
    ):
        assert not perchannel_quant, (
            "PPU1.7 moe_align_block_size does not support perchannel_quant"
        )
        if A.dtype == torch.uint8:
            A, B = _as_packed_fp4(A), _as_packed_fp4(B)
        return deep_gemm.ppu0017_moe_align_block_size(A, B, topk_ids)

    def grouped_gemm_nt_f4f4bf16_fused(
        lhs: Tuple[torch.Tensor, torch.Tensor],
        rhs: Tuple[torch.Tensor, torch.Tensor],
        out: torch.Tensor,
        sorted_token_ids: torch.Tensor,
        expert_ids_and_cumsum: torch.Tensor,
        aligned_num_m_blocks: torch.Tensor,
        block_m: int,
        topk: int,
        bias: Optional[torch.Tensor] = None,
    ):
        m, k = lhs[0].shape
        num_groups, n, _ = rhs[0].shape
        kernel_type = compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_F4F4BF16_FUSED
        with compile_utils.deep_gemm_execution_hook(
            m,
            n,
            k,
            num_groups,
            kernel_type,
            topk=topk,
            block_m=block_m,
            with_bias=bias is not None,
        ):
            # DeepGEMM dense activation with use_k_major_sf=True already
            # supplies the fused SFA layout. GEMM1 and special activations
            # send raw uint8 E8M0 [m, S] or pair-packed uint16 [m, S//2]
            # scales; both repack into the same little-endian int32 tiles
            # -- four adjacent E8M0 group bytes per int32, group 4i lowest
            # -- so a logical-order reshape + bitcast serves both dtypes.
            if lhs[1].dtype == torch.int32:
                assert lhs[1].is_contiguous()
                assert tuple(lhs[1].shape) == (m, (k * 2 + 127) // 128)
                act_scales = lhs[1]
            else:
                assert lhs[1].dtype in (torch.uint8, torch.uint16)
                act_scales = lhs[1].reshape(-1).view(torch.int32).view(m, -1)
            assert rhs[1].dtype == torch.int32, "SM90 FP4 weights must be preprocessed"
            deep_gemm.ppu0017_m_grouped_fp8_fp4_gemm_nt_fused(
                (_as_packed_fp4(lhs[0]), act_scales),
                (_as_packed_fp4(rhs[0]), rhs[1]),
                out,
                sorted_token_ids,
                expert_ids_and_cumsum,
                aligned_num_m_blocks,
                block_m=block_m,
                topk=topk,
                bias=bias,
                recipe_a=(1, 32),
                recipe_b=(1, 32),
                disable_ue8m0_cast=False,
            )

    def grouped_gemm_nt_bf16bf16bf16_fused(
        lhs: Tuple[torch.Tensor, Optional[torch.Tensor]],
        rhs: Tuple[torch.Tensor, Optional[torch.Tensor]],
        out: torch.Tensor,
        sorted_token_ids: torch.Tensor,
        expert_ids_and_cumsum: torch.Tensor,
        aligned_num_m_blocks: torch.Tensor,
        block_m: int,
        topk: int,
        bias: Optional[torch.Tensor] = None,
    ):
        # Unquant bf16 rides the arch-9 fused MoE kernel; the scale slots stay
        # in the signature so the runner shares the FP8/FP4 call shape.
        assert lhs[1] is None and rhs[1] is None, "bf16 fused MoE has no scales"
        a, b = lhs[0], rhs[0]
        m, k = a.shape
        num_groups, n, bk = b.shape
        k_aligned = (max(k, bk) + 63) // 64 * 64
        if k != k_aligned:
            a = torch.nn.functional.pad(a, (0, k_aligned - k))
        if bk != k_aligned:
            b = torch.nn.functional.pad(b, (0, k_aligned - bk))
        kernel_type = compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_BF16_FUSED
        with compile_utils.deep_gemm_execution_hook(
            m,
            n,
            k_aligned,
            num_groups,
            kernel_type,
            topk=topk,
            block_m=block_m,
            with_bias=bias is not None,
        ):
            deep_gemm.ppu0017_m_grouped_bf16_gemm_nt_fused(
                a,
                b,
                out,
                sorted_token_ids,
                expert_ids_and_cumsum,
                aligned_num_m_blocks,
                block_m=block_m,
                topk=topk,
                bias=bias,
            )

else:
    # PPU1.5 retains the config-tuple interface.
    def grouped_gemm_nt_f8f8bf16_fused(
        lhs: Tuple[torch.Tensor, torch.Tensor],
        rhs: Tuple[torch.Tensor, torch.Tensor],
        out: torch.Tensor,
        m_rows: torch.Tensor,
        expert_ids_and_cumsum: torch.Tensor,
        sorted_token_ids: torch.Tensor,
        aligned_num_m_blocks: torch.Tensor,
        configs: Tuple,
    ):
        assert _is_sail, f"only ppu deepgemm support {__name__}"
        m, k = lhs[0].shape
        num_groups, n, _ = rhs[0].shape
        kernel_type = compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_F8F8BF16_FUSED
        if lhs[1].shape[-1] == 1 and rhs[1].shape[-1] == 1:
            kernel_type = (
                compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_F8F8BF16_FUSED_CHANNEL
            )
        with compile_utils.deep_gemm_execution_hook(m, n, k, num_groups, kernel_type):
            deep_gemm.m_grouped_gemm_fp8_fp8_bf16_nt_fused(
                lhs,
                rhs,
                out,
                m_rows,
                expert_ids_and_cumsum,
                sorted_token_ids,
                aligned_num_m_blocks,
                configs,
            )

    def moe_align_block_size(
        A: torch.Tensor,
        B: torch.Tensor,
        topk_ids: torch.Tensor,
        perchannel_quant: bool = False,
        configs=None,
    ):
        assert _is_sail, f"only ppu deepgemm support {__name__}"
        return deep_gemm.moe_align_block_size(
            A, B, topk_ids, perchannel_quant=perchannel_quant, config=configs
        )

    def grouped_gemm_nt_f4f4bf16_fused(
        lhs: Tuple[torch.Tensor, torch.Tensor],
        rhs: Tuple[torch.Tensor, torch.Tensor],
        out: torch.Tensor,
        m_rows: torch.Tensor,
        expert_ids_and_cumsum: torch.Tensor,
        sorted_token_ids: torch.Tensor,
        aligned_num_m_blocks: torch.Tensor,
        configs: Tuple,
    ):
        assert _is_sail, f"only ppu deepgemm support {__name__}"

        m, k = lhs[0].shape
        num_groups, n, _ = rhs[0].shape
        kernel_type = compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_F4F4BF16_FUSED

        with compile_utils.deep_gemm_execution_hook(m, n, k, num_groups, kernel_type):
            deep_gemm.m_grouped_gemm_fp4_fp4_bf16_nt_fused(
                lhs,
                rhs,
                out,
                m_rows,
                expert_ids_and_cumsum,
                sorted_token_ids,
                aligned_num_m_blocks,
                configs,
            )


def update_deep_gemm_config(gpu_id: int):
    # deep_gemm.set_pdl can initialize CUDA state, so run it only after the
    # scheduler/TP worker has been forked and assigned a GPU.
    if envs.SGLANG_DEEPGEMM_PDL.get() and hasattr(deep_gemm, "set_pdl"):
        deep_gemm.set_pdl(True)

    compile_utils.update_deep_gemm_config(gpu_id)


@contextmanager
def configure_deep_gemm_num_sms(num_sms):
    if num_sms is None or not ENABLE_JIT_DEEPGEMM:
        yield
    else:
        original_num_sms = deep_gemm.get_num_sms()
        deep_gemm.set_num_sms(num_sms)
        try:
            yield
        finally:
            deep_gemm.set_num_sms(original_num_sms)


def _sanity_check_input(x_fp8: Tuple[torch.Tensor, torch.Tensor]):
    if not _SANITY_CHECK:
        return

    x, x_scale = x_fp8

    if x_scale.dtype == torch.int:
        return
    if not DEEPGEMM_SCALE_UE8M0:
        return

    from sglang.srt.layers.quantization.fp8_utils import ceil_to_ue8m0

    x_scale_ceil = ceil_to_ue8m0(x_scale)
    assert torch.all(x_scale == x_scale_ceil), f"{x_scale=} {x_scale_ceil=}"
