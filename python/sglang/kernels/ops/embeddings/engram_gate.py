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
    # The data_ptr() checks below are unsupported by Dynamo; decline fusion
    # under torch.compile so full-graph capture keeps the regular path.
    if torch.compiler.is_compiling():
        return False
    if not (
        envs.SGLANG_SAIL_OPT_ENGRAM_POST_GATE.get()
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


def can_fuse_second_engram_post_gate(x, y, shared, kv, q_weight, k_weight, ids):
    """Check the narrower, prefetched 256-row Verify contract."""
    if (
        x.shape != (256, 4, 5120)
        or kv is None
        or kv.shape != (256, 25600)
        or q_weight.shape != (4, 5120)
        or k_weight.shape != q_weight.shape
        or not engram_post_gate_available(x, y, shared)
        or get_device_sm() != 89
    ):
        return False
    if not all(
        t.dtype == torch.bfloat16
        and t.device == x.device
        and t.is_contiguous()
        and t.data_ptr() % 16 == 0
        for t in (kv, q_weight, k_weight)
    ):
        return False
    return ids is None or (
        ids.shape == (256,)
        and ids.device == x.device
        and ids.dtype in (torch.int32, torch.int64)
        and ids.is_contiguous()
    )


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


def _engram_gate_prepare(x, kv, q_weight, k_weight, input_ids, image_token_id):
    """Validate the gate operands and normalize ``input_ids``.

    Shared by both backend entry points and the dispatcher so each registered
    backend is independently callable with the same operand contract.
    """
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
    return t, hc, d, input_ids


def fused_engram_gate_triton(
    x: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    clamp_value: float,
    input_ids: Optional[torch.Tensor] = None,
    image_token_id: Optional[int] = None,
) -> torch.Tensor:
    """TRITON backend entry point: runs only the Triton gate, never the SAIL JIT."""
    t, hc, d, input_ids = _engram_gate_prepare(
        x, kv, q_weight, k_weight, input_ids, image_token_id
    )
    out = torch.empty_like(x)
    if t:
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


def fused_engram_gate_sail(
    x: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    clamp_value: float,
    input_ids: Optional[torch.Tensor] = None,
    image_token_id: Optional[int] = None,
) -> torch.Tensor:
    """JIT backend entry point: runs only the SAIL JIT gate (SAIL SM89+)."""
    t, hc, d, input_ids = _engram_gate_prepare(
        x, kv, q_weight, k_weight, input_ids, image_token_id
    )
    out = torch.empty_like(x)
    if t:
        ids = input_ids if input_ids is not None else x.new_empty(0, dtype=torch.int32)
        _engram_gate_sail_module().gate(
            x,
            kv,
            q_weight,
            k_weight,
            ids,
            out,
            float(eps),
            float(clamp_value),
            int(image_token_id if image_token_id is not None else 0),
        )
    return out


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
    """Public dispatcher: SAIL JIT on eligible SAIL SM89+ shapes, else Triton.

    Rows whose ``input_ids`` entry is ``image_token_id`` keep ``x`` unchanged.
    This auto-routing dispatcher is deliberately not a registered backend
    target; the TRITON and JIT entry points above are inventoried separately so
    backend selection reflects the implementation actually used.
    """
    t, hc, d, input_ids = _engram_gate_prepare(
        x, kv, q_weight, k_weight, input_ids, image_token_id
    )
    sail_fast = (
        t > 0
        # data_ptr() is unsupported by Dynamo; keep Triton under compile.
        and not torch.compiler.is_compiling()
        and x.dtype == torch.bfloat16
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
        return fused_engram_gate_sail(
            x, kv, q_weight, k_weight, eps, clamp_value, input_ids, image_token_id
        )
    return fused_engram_gate_triton(
        x, kv, q_weight, k_weight, eps, clamp_value, input_ids, image_token_id
    )


def _engram_post_gate_prepare(
    x, y, shared, post_mix, comb, kv, q_weight, k_weight, input_ids, image_token_id
):
    """Validate the post+gate operands and normalize the carried coefficients.

    Shared by both backend entry points and the dispatcher so each registered
    backend is independently callable with the same operand contract.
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
    post_mix = post_mix.contiguous()
    comb = comb.contiguous()
    return t, hc, d, input_ids, post_mix, comb


def fused_engram_post_gate_sail(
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
    """JIT backend entry point: runs only the SAIL fused post+gate (SAIL SM89+)."""
    t, hc, d, input_ids, post_mix, comb = _engram_post_gate_prepare(
        x, y, shared, post_mix, comb, kv, q_weight, k_weight, input_ids, image_token_id
    )
    out = torch.empty_like(x)
    if t:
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
            int(image_token_id if image_token_id is not None else 0),
        )
    return out


def _engram_gate_torch(
    x: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    clamp_value: float,
    input_ids: Optional[torch.Tensor] = None,
    image_token_id: Optional[int] = None,
) -> torch.Tensor:
    """Pure-torch Engram gate: never dispatches to the Triton or SAIL kernels.

    The explicit TORCH reference path, independent of the optimized gates so
    backend comparisons do not share the implementation under test.
    """
    t, hc, d = x.shape
    key, value = kv.split([hc * d, d], dim=-1)
    key = key.float().view(t, hc, d)
    weight = q_weight.float() * k_weight.float()
    xf = x.float()
    rstd = torch.rsqrt(xf.square().mean(-1) + eps) * torch.rsqrt(
        key.square().mean(-1) + eps
    )
    dot = (xf * weight * key).sum(-1) * rstd * (float(d) ** -0.5)
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(clamp_value).sqrt(), dot))
    out = (xf + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(x.dtype)
    if input_ids is not None:
        out = torch.where((input_ids == image_token_id)[:, None, None], x, out)
    return out


def _engram_post_gate_eager(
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
    input_ids: Optional[torch.Tensor],
    image_token_id: Optional[int],
    gate,
) -> torch.Tensor:
    """Eager mHC post followed by ``gate``; shared by the TORCH backend entry
    (pure-torch gate) and the dispatcher's fallback (auto-routing gate)."""
    t, hc, d, input_ids, post_mix, comb = _engram_post_gate_prepare(
        x, y, shared, post_mix, comb, kv, q_weight, k_weight, input_ids, image_token_id
    )
    if not t:
        return torch.empty_like(x)
    kv = kv.contiguous()
    q_weight = q_weight.contiguous()
    k_weight = k_weight.contiguous()
    y_total = y if shared is None else y + shared
    # Explicit post with the carried coefficients: the runtime-dispatched
    # mhc.post reads published server configuration, which a standalone call
    # of this registered op must not require. Accumulate each stream into the
    # FP32 post*y in stream order, exactly like the SAIL kernel: summing the
    # streams first would round differently under cancellation, and a
    # [T, hc, hc, d] temporary would multiply the activation footprint by hc.
    acc = post_mix.unsqueeze(-1) * y_total.unsqueeze(1).float()
    for j in range(hc):
        acc.addcmul_(comb[:, j, :].unsqueeze(-1), x[:, j, :].float().unsqueeze(1))
    post_out = acc.type_as(y_total)
    del acc
    # A transposed y (e.g. base.t() with hc=1) leaves post_out non-contiguous;
    # the optimized gate asserts contiguity, so materialize a dense layout first.
    post_out = post_out.contiguous()
    return gate(
        post_out,
        kv,
        q_weight,
        k_weight,
        eps,
        clamp_value,
        input_ids,
        image_token_id,
    )


def fused_engram_post_gate_torch(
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
    """TORCH backend entry point: eager mHC post + the pure-torch Engram gate.

    Runs no Triton or SAIL kernel, so selecting TORCH yields an independent
    reference for the fused implementation. The dispatcher's automatic
    fallback keeps the optimized gate instead (see ``fused_engram_post_gate``).
    """
    return _engram_post_gate_eager(
        x,
        y,
        shared,
        post_mix,
        comb,
        kv,
        q_weight,
        k_weight,
        eps,
        clamp_value,
        input_ids,
        image_token_id,
        gate=_engram_gate_torch,
    )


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
    """Public dispatcher: SAIL fused post+gate on eligible SAIL SM89+ shapes,
    else the eager torch post + gate fallback.

    ``x`` is the old residual ``[T, hc, dim]``, ``y`` the FFN output ``[T, dim]``,
    ``shared`` its optional replicated shared-expert output, and
    ``post_mix``/``comb`` the carried mHC update coefficients ``[T, hc]`` and
    ``[T, hc, hc]`` (``comb[..., j, h]`` weights old stream ``j`` into new
    stream ``h``). The post is rounded to bf16 before the gate reads it, so the
    output matches the separate post + gate sequence. This auto-routing
    dispatcher is deliberately not a registered backend target; the JIT and
    TORCH entry points above are inventoried separately.
    """
    t, hc, d, input_ids, post_mix, comb = _engram_post_gate_prepare(
        x, y, shared, post_mix, comb, kv, q_weight, k_weight, input_ids, image_token_id
    )
    sail_fast = (
        t > 0
        # data_ptr() is unsupported by Dynamo; keep the fallback under compile.
        and not torch.compiler.is_compiling()
        and x.dtype == torch.bfloat16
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
        return fused_engram_post_gate_sail(
            x,
            y,
            shared,
            post_mix,
            comb,
            kv,
            q_weight,
            k_weight,
            eps,
            clamp_value,
            input_ids,
            image_token_id,
        )
    # The automatic fallback keeps the optimized auto-routing gate; only the
    # explicit TORCH backend entry swaps in the pure-torch gate.
    return _engram_post_gate_eager(
        x,
        y,
        shared,
        post_mix,
        comb,
        kv,
        q_weight,
        k_weight,
        eps,
        clamp_value,
        input_ids,
        image_token_id,
        gate=fused_engram_gate,
    )
