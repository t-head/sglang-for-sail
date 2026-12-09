"""SAIL Triton kernel for the 7168-wide Kimi-K3 attention residual."""

import torch
import triton
import triton.language as tl


@triton.jit
def _aggregate_sm8x_kernel(
    prefix_ptr,
    delta_ptr,
    prefix_out_ptr,
    bank_ptr,
    cw_ptr,
    out_weight_ptr,
    out_ptr,
    stride_pm: tl.constexpr,
    stride_dm: tl.constexpr,
    stride_bm: tl.constexpr,
    stride_bb: tl.constexpr,
    stride_om: tl.constexpr,
    NVB: tl.constexpr,
    EPS: tl.constexpr,
    HAS_DELTA: tl.constexpr,
    WRITE_BANK: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    offs_h = tl.max_contiguous(tl.arange(0, BLOCK_H), BLOCK_H)
    mask_h = offs_h < H

    if NVB == 0:
        updated_prefix = tl.load(
            prefix_ptr + pid_t * stride_pm + offs_h, mask=mask_h, other=0.0
        ).to(tl.float32)
        if HAS_DELTA:
            delta = tl.load(
                delta_ptr + pid_t * stride_dm + offs_h, mask=mask_h, other=0.0
            ).to(tl.float32)
            updated_prefix = updated_prefix + delta
            updated_prefix = updated_prefix.to(prefix_ptr.dtype.element_ty).to(
                tl.float32
            )
            tl.store(
                prefix_out_ptr + pid_t * stride_pm + offs_h,
                updated_prefix,
                mask=mask_h,
            )
        if WRITE_BANK:
            tl.store(bank_ptr + pid_t * stride_bm + offs_h, updated_prefix, mask=mask_h)
        mixed = updated_prefix
    else:
        cw = tl.load(cw_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        max_score = tl.full((), -float("inf"), tl.float32)
        denom = tl.zeros((), tl.float32)
        mixed = tl.zeros([BLOCK_H], tl.float32)

        if BLOCK_ROWS == 1:
            for row in tl.static_range(0, NVB):
                values = tl.load(
                    bank_ptr + pid_t * stride_bm + row * stride_bb + offs_h,
                    mask=mask_h,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                inv_rms = tl.rsqrt(tl.sum(values * values, axis=0) * (1.0 / H) + EPS)
                score = tl.sum(values * cw, axis=0) * inv_rms
                new_max = tl.maximum(max_score, score)
                old_scale = tl.exp(max_score - new_max)
                scale = tl.exp(score - new_max)
                denom = denom * old_scale + scale
                mixed = mixed * old_scale + scale * values
                max_score = new_max

            updated_prefix = tl.load(
                prefix_ptr + pid_t * stride_pm + offs_h,
                mask=mask_h,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            if HAS_DELTA:
                delta = tl.load(
                    delta_ptr + pid_t * stride_dm + offs_h,
                    mask=mask_h,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                # Keep the eager prefix-add rounding before scoring or storing.
                updated_prefix = updated_prefix + delta
                updated_prefix = updated_prefix.to(prefix_ptr.dtype.element_ty).to(
                    tl.float32
                )
                tl.store(
                    prefix_out_ptr + pid_t * stride_pm + offs_h,
                    updated_prefix,
                    mask=mask_h,
                )
            if WRITE_BANK:
                tl.store(
                    bank_ptr + pid_t * stride_bm + NVB * stride_bb + offs_h,
                    updated_prefix,
                    mask=mask_h,
                )

            inv_rms = tl.rsqrt(
                tl.sum(updated_prefix * updated_prefix, axis=0) * (1.0 / H) + EPS
            )
            score = tl.sum(updated_prefix * cw, axis=0) * inv_rms
            new_max = tl.maximum(max_score, score)
            old_scale = tl.exp(max_score - new_max)
            scale = tl.exp(score - new_max)
            denom = denom * old_scale + scale
            mixed = mixed * old_scale + scale * updated_prefix
        else:
            updated_prefix = tl.load(
                prefix_ptr + pid_t * stride_pm + offs_h, mask=mask_h, other=0.0
            ).to(tl.float32)
            if HAS_DELTA:
                delta = tl.load(
                    delta_ptr + pid_t * stride_dm + offs_h, mask=mask_h, other=0.0
                ).to(tl.float32)
                updated_prefix = updated_prefix + delta
                updated_prefix = updated_prefix.to(prefix_ptr.dtype.element_ty).to(
                    tl.float32
                )
                tl.store(
                    prefix_out_ptr + pid_t * stride_pm + offs_h,
                    updated_prefix,
                    mask=mask_h,
                )
                tl.debug_barrier()
                prefix_source_ptr = prefix_out_ptr
            else:
                prefix_source_ptr = prefix_ptr
            if WRITE_BANK:
                tl.store(
                    bank_ptr + pid_t * stride_bm + NVB * stride_bb + offs_h,
                    updated_prefix,
                    mask=mask_h,
                )

            for row0 in tl.static_range(0, NVB + 1, BLOCK_ROWS):
                offs_r = row0 + tl.arange(0, BLOCK_ROWS)
                row_mask = offs_r <= NVB
                is_prefix = offs_r == NVB
                bank_ptrs = (
                    bank_ptr
                    + pid_t * stride_bm
                    + offs_r[:, None] * stride_bb
                    + offs_h[None, :]
                )
                prefix_ptrs = (
                    prefix_source_ptr
                    + pid_t * stride_pm
                    + offs_r[:, None] * 0
                    + offs_h[None, :]
                )
                values = tl.load(
                    tl.where(is_prefix[:, None], prefix_ptrs, bank_ptrs),
                    mask=row_mask[:, None] & mask_h[None, :],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                inv_rms = tl.rsqrt(tl.sum(values * values, axis=1) * (1.0 / H) + EPS)
                scores = tl.sum(values * cw[None, :], axis=1) * inv_rms
                scores = tl.where(row_mask, scores, -float("inf"))

                new_max = tl.maximum(max_score, tl.max(scores, axis=0))
                old_scale = tl.exp(max_score - new_max)
                scales = tl.exp(scores - new_max)
                denom = denom * old_scale + tl.sum(scales, axis=0)
                mixed = mixed * old_scale + tl.sum(scales[:, None] * values, axis=0)
                max_score = new_max

        mixed = mixed / denom

    out_inv_rms = tl.rsqrt(tl.sum(mixed * mixed, axis=0) * (1.0 / H) + EPS)
    out_weight = tl.load(out_weight_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)
    tl.store(
        out_ptr + pid_t * stride_om + offs_h,
        mixed * out_inv_rms * out_weight,
        mask=mask_h,
    )


def attn_res_fused_sm8x(
    prefix_sum: torch.Tensor,
    bank: torch.Tensor,
    nvb: int,
    cw: torch.Tensor,
    out_weight: torch.Tensor,
    eps: float,
    delta: torch.Tensor | None = None,
    write_bank_row: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Aggregate, normalize and optionally snapshot a 7168-wide SM8x prefix."""
    assert prefix_sum.shape[1] == 7168
    assert bank.ndim == 3 and bank.shape[0] == prefix_sum.shape[0]
    assert bank.shape[2] == prefix_sum.shape[1]
    assert 0 <= nvb <= bank.shape[1]
    assert not write_bank_row or nvb < bank.shape[1]
    assert delta is None or delta.shape == prefix_sum.shape
    assert prefix_sum.is_contiguous() and bank.is_contiguous()
    assert delta is None or delta.is_contiguous()
    if prefix_sum.shape[0] == 0:
        return torch.empty_like(prefix_sum), prefix_sum
    T, H = prefix_sum.shape
    out = torch.empty_like(prefix_sum)
    prefix = torch.empty_like(prefix_sum) if delta is not None else prefix_sum
    block_rows = 1 if T >= 256 or nvb <= 1 else 4
    num_warps = 8 if block_rows > 1 else 4
    if T >= 256 and (nvb >= 4 or nvb == 1):
        num_warps = 8
    _aggregate_sm8x_kernel[(T,)](
        prefix_sum,
        prefix_sum if delta is None else delta,
        prefix,
        bank,
        cw,
        out_weight,
        out,
        prefix_sum.stride(0),
        0 if delta is None else delta.stride(0),
        bank.stride(0),
        bank.stride(1),
        out.stride(0),
        NVB=nvb,
        EPS=eps,
        HAS_DELTA=delta is not None,
        WRITE_BANK=write_bank_row,
        BLOCK_ROWS=block_rows,
        H=H,
        BLOCK_H=triton.next_power_of_2(H),
        num_warps=num_warps,
        num_stages=2,
    )
    return out, prefix
