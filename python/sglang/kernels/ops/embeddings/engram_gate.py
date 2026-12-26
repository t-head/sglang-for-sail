"""Fused FP32 Engram gate with a single final cast to the activation dtype."""

from typing import Optional

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.environ import envs
from sglang.srt.utils.device import get_device_sm, is_sail


@cache_once
def _engram_gate_sail_module():
    flags = []
    if is_sail() and get_device_sm() >= 89:
        flags = ["-DSGL_DSV4_ENGRAM_GATE_SAIL"]
    return load_jit(
        "engram_gate_sail",
        extra_cuda_cflags=flags,
        cuda_files=["deepseek_v4/engram_gate_sail.cuh"],
        cuda_wrappers=[("gate", "sglang::EngramGateSail::run")],
    )


@cache_once
def _engram_post_gate_sail_module():
    flags = []
    if is_sail() and get_device_sm() >= 89:
        flags = ["-DSGL_DSV4_ENGRAM_POST_GATE_SAIL"]
    return load_jit(
        "engram_post_gate_sail",
        extra_cuda_cflags=flags,
        cuda_files=["deepseek_v4/engram_post_gate_sail.cuh"],
        cuda_wrappers=[("post_gate", "sglang::EngramPostGateSail::run")],
    )


def _sail_smem_budget() -> int:
    # The C++ launchers cap the opt-in request at 240 KiB; mirror that cap here
    # so devices with a smaller opt-in limit fall back instead of erroring.
    return min(current_arch().smem_per_block_optin, 240 * 1024)


def _engram_gate_sail_available(x: torch.Tensor, hc: int, d: int) -> bool:
    if not (is_sail() and get_device_sm() >= 89):
        return False
    if d % 8 != 0 or hc > 32:
        return False
    x_bytes = ((hc * d * 2 + 15) // 16) * 16
    smem = x_bytes + (3 * hc * 8 + hc) * 4
    return smem <= _sail_smem_budget()


def engram_post_gate_available(
    x: torch.Tensor,
    y: torch.Tensor,
    shared: Optional[torch.Tensor],
) -> bool:
    """Whether the fused SAIL post+shared-add+Engram-gate kernel applies."""
    if not (
        envs.SGLANG_OPT_SAIL_ENGRAM_POST_GATE.get()
        and is_sail()
        and get_device_sm() >= 89
    ):
        return False
    if x.ndim != 3 or y.ndim != 2:
        return False
    t, hc, d = x.shape
    if hc < 1 or hc > 8 or d <= 0 or d % 8 != 0:
        return False
    if x.dtype != torch.bfloat16 or y.dtype != torch.bfloat16:
        return False
    if y.shape != (t, d) or not x.is_cuda or not y.is_cuda or x.device != y.device:
        return False
    if not (
        x.is_contiguous()
        and y.is_contiguous()
        and x.data_ptr() % 16 == 0
        and y.data_ptr() % 16 == 0
    ):
        return False
    if shared is not None and (
        shared.shape != (t, d)
        or shared.dtype != torch.bfloat16
        or shared.device != x.device
        or not shared.is_contiguous()
        or shared.data_ptr() % 16 != 0
    ):
        return False
    x_bytes = ((hc * d * 2 + 15) // 16) * 16
    smem = x_bytes + (3 * hc * 8 + hc + hc + hc * hc) * 4
    return smem <= _sail_smem_budget()


@triton.jit
def _engram_gate_kernel(
    X,
    KV,
    QW,
    KW,
    IDS,
    O,
    IMAGE_ID,
    D: tl.constexpr,
    HC: tl.constexpr,
    EPS: tl.constexpr,
    CLAMP: tl.constexpr,
    B: tl.constexpr,
    HAS_IDS: tl.constexpr,
):
    row = tl.program_id(0)
    token = row // HC
    hc = row % HC
    col = tl.arange(0, B)
    mask = col < D
    x = tl.load(X + row * D + col, mask, 0).to(tl.float32)
    key = tl.load(KV + token * (HC + 1) * D + hc * D + col, mask, 0).to(tl.float32)
    q_weight = tl.load(QW + hc * D + col, mask, 0).to(tl.float32)
    k_weight = tl.load(KW + hc * D + col, mask, 0).to(tl.float32)
    weight = q_weight * k_weight
    rstd = tl.rsqrt(tl.sum(x * x, 0) / D + EPS) * tl.rsqrt(
        tl.sum(key * key, 0) / D + EPS
    )
    dot = tl.sum((x * weight) * key, 0) * rstd * (D**-0.5)
    gate = tl.sigmoid(libdevice.copysign(tl.sqrt(tl.maximum(tl.abs(dot), CLAMP)), dot))
    value = tl.load(KV + token * (HC + 1) * D + HC * D + col, mask, 0).to(tl.float32)
    out = x + gate * value
    if HAS_IDS:
        out = tl.where(tl.load(IDS + token) == IMAGE_ID, x, out)
    tl.store(O + row * D + col, out, mask)


def fused_engram_gate(
    x: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    clamp_value: float,
    input_ids: Optional[torch.Tensor] = None,
    image_token_id: Optional[int] = None,
) -> torch.Tensor:
    """Rows whose ``input_ids`` entry is ``image_token_id`` keep ``x`` unchanged."""
    assert x.ndim == 3 and kv.ndim == 2
    t, hc, d = x.shape
    assert kv.shape == (t, (hc + 1) * d)
    assert q_weight.shape == k_weight.shape == (hc, d)
    assert input_ids is None or (
        input_ids.shape == (t,) and input_ids.is_cuda and image_token_id is not None
    )
    assert all(
        a.is_cuda and a.is_contiguous() and a.device == x.device
        for a in (x, kv, q_weight, k_weight)
    )
    assert all(
        a.dtype in (torch.bfloat16, torch.float32) for a in (x, kv, q_weight, k_weight)
    )
    if input_ids is not None:
        input_ids = input_ids.contiguous()
    out = torch.empty_like(x)
    if t:
        sail_fast = (
            x.dtype == torch.bfloat16
            and kv.dtype == torch.bfloat16
            and q_weight.dtype == torch.bfloat16
            and k_weight.dtype == torch.bfloat16
            and (input_ids is None or input_ids.dtype in (torch.int32, torch.int64))
            and x.data_ptr() % 16 == 0
            and kv.data_ptr() % 16 == 0
            and q_weight.data_ptr() % 16 == 0
            and k_weight.data_ptr() % 16 == 0
            and _engram_gate_sail_available(x, hc, d)
        )
        if sail_fast:
            ids = (
                input_ids
                if input_ids is not None
                else x.new_empty(0, dtype=torch.int32)
            )
            _engram_gate_sail_module().gate(
                x,
                kv,
                q_weight,
                k_weight,
                ids,
                out,
                float(eps),
                float(clamp_value),
                float(image_token_id if image_token_id is not None else 0),
            )
            return out
        _engram_gate_kernel[(t * hc,)](
            x,
            kv,
            q_weight,
            k_weight,
            input_ids,
            out,
            image_token_id,
            d,
            hc,
            eps,
            clamp_value,
            triton.next_power_of_2(d),
            input_ids is not None,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


def fused_engram_post_gate(
    x: torch.Tensor,
    y: torch.Tensor,
    shared: Optional[torch.Tensor],
    post_mix: torch.Tensor,
    comb: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    clamp_value: float,
    input_ids: Optional[torch.Tensor] = None,
    image_token_id: Optional[int] = None,
) -> torch.Tensor:
    """Fuse mHC post (+ deferred shared add) with the Engram gate on SAIL.

    ``x`` is the old residual ``[T, hc, dim]``, ``y`` the FFN output ``[T, dim]``,
    ``shared`` its optional replicated shared-expert output, and
    ``post_mix``/``comb`` the carried mHC update coefficients ``[T, hc]`` and
    ``[T, hc, hc]`` (``comb[..., j, h]`` weights old stream ``j`` into new
    stream ``h``). The post is rounded to bf16 before the gate reads it, so the
    output matches the separate post + gate sequence.
    """
    assert x.ndim == 3 and y.ndim == 2
    t, hc, d = x.shape
    assert y.shape == (t, d)
    assert shared is None or shared.shape == (t, d)
    assert post_mix.shape == (t, hc) and post_mix.dtype == torch.float32
    assert comb.shape == (t, hc, hc) and comb.dtype == torch.float32
    assert kv.shape == (t, (hc + 1) * d)
    assert q_weight.shape == k_weight.shape == (hc, d)
    assert input_ids is None or (
        input_ids.shape == (t,) and input_ids.is_cuda and image_token_id is not None
    )
    if input_ids is not None:
        input_ids = input_ids.contiguous()
    if not t:
        return torch.empty_like(x)
    post_mix = post_mix.contiguous()
    comb = comb.contiguous()
    sail_fast = (
        x.dtype == torch.bfloat16
        and y.dtype == torch.bfloat16
        and kv.dtype == torch.bfloat16
        and q_weight.dtype == torch.bfloat16
        and k_weight.dtype == torch.bfloat16
        and (input_ids is None or input_ids.dtype in (torch.int32, torch.int64))
        and y.is_contiguous()
        and kv.is_contiguous()
        and q_weight.is_contiguous()
        and k_weight.is_contiguous()
        and y.data_ptr() % 16 == 0
        and kv.data_ptr() % 16 == 0
        and q_weight.data_ptr() % 16 == 0
        and k_weight.data_ptr() % 16 == 0
        and engram_post_gate_available(x, y, shared)
    )
    if sail_fast:
        out = torch.empty_like(x)
        ids = input_ids if input_ids is not None else x.new_empty(0, dtype=torch.int32)
        shared_arg = shared if shared is not None else y.new_empty(0, dtype=y.dtype)
        _engram_post_gate_sail_module().post_gate(
            x,
            y,
            shared_arg,
            post_mix,
            comb,
            kv,
            q_weight,
            k_weight,
            ids,
            out,
            float(eps),
            float(clamp_value),
            float(image_token_id if image_token_id is not None else 0),
        )
        return out
    kv = kv.contiguous()
    q_weight = q_weight.contiguous()
    k_weight = k_weight.contiguous()
    y_total = y if shared is None else y + shared
    # Explicit post with the carried coefficients: the runtime-dispatched
    # mhc.post reads published server configuration, which a standalone call
    # of this registered op must not require.
    post_out = (
        post_mix.unsqueeze(-1) * y_total.unsqueeze(1)
        + (comb.unsqueeze(-1) * x.unsqueeze(2)).sum(dim=1)
    ).type_as(y_total)
    return fused_engram_gate(
        post_out,
        kv,
        q_weight,
        k_weight,
        eps,
        clamp_value,
        input_ids,
        image_token_id,
    )
