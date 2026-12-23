"""OperatorsForge GDN ranges at resolved launches. Use host metadata only. No extra kernels, D2H or device sync."""

import os
from contextlib import nullcontext
from contextvars import ContextVar
from functools import wraps
from itertools import accumulate

import torch

from sglang.srt.environ import envs

_ENABLED = envs.SGLANG_PROFILE_NVTX.get()
_PLA_ENABLED = os.getenv("PPU_LIB_PERF_INSTRUMENT") == "1"
_NO_RANGE = nullcontext()
_LAYER = ContextVar("gdn_layer", default=None)
_VERIFY_OFFSETS = ContextVar("gdn_verify_offsets", default=None)


def _uniform_verify_offsets(batch):
    # Hybrid linear attention builds arange(0, tokens + 1, draft_token_num)
    # only for dense target verification. Graph padding and ragged layouts
    # can occupy the same physical number of rows.
    mode = getattr(batch, "forward_mode", None)
    padding = getattr(batch, "num_padding", None)
    if (
        not getattr(mode, "is_target_verify", lambda: False)()
        or getattr(batch, "ragged_verify_layout", True) is not None
        or (padding is not None and (type(padding) is not int or padding != 0))
    ):
        return None
    width = getattr(getattr(batch, "spec_info", None), "draft_token_num", None)
    count = getattr(batch, "batch_size", None)
    if type(width) is int and width > 0 and type(count) is int and count > 0:
        return range(0, count * width + 1, width)
    return None


def profile_gdn_layer(fn):
    """Expose convolution metadata to leaf dispatch without changing kernel ABIs."""
    if not (_ENABLED or _PLA_ENABLED):
        return fn

    @wraps(fn)
    def wrapped(self, layer, forward_batch, *args, **kwargs):
        verify = _VERIFY_OFFSETS.set(_uniform_verify_offsets(forward_batch))
        token = _LAYER.set(layer)
        try:
            return fn(self, layer, forward_batch, *args, **kwargs)
        finally:
            _LAYER.reset(token)
            _VERIFY_OFFSETS.reset(verify)

    return wrapped


def recurrent_range(
    q, state, batch, *, target_verify, cache_steps, ring, seqlen, is_kda
):
    if not _ENABLED or is_kda:
        return _NO_RANGE

    # Ring writes verify a uniform draft window without an intermediate buffer.
    # Keep this distinction separate from the kernel tuning predicate.
    if ring is not None:
        seqlen = q.shape[0] * q.shape[1] // batch if batch else None
    elif target_verify:
        seqlen = cache_steps
    return gdn_range(
        "verify" if target_verify or ring is not None else "decode",
        "triton",
        q,
        state,
        batch,
        impl="recurrent",
        seqlen=seqlen,
        ring=ring,
    )


_DTYPES = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}


def _pla_metadata(impl, layer, offsets):
    # PLA owns the range. Older wheels do not expose the host metadata hook.
    if not _PLA_ENABLED or layer is None:
        return _NO_RANGE
    try:
        from pla.gdn_nvtx import gdn_metadata
    except ImportError:
        return _NO_RANGE
    weights = getattr(layer, "conv_weights", None)
    activation = getattr(layer, "activation", None)
    if weights is None or not activation:
        return _NO_RANGE
    return gdn_metadata(impl, activation, weights.shape[-1], offsets)


def _operator_tag(op, impl, x, state, batch, heads, seqlen, offsets, ring, layer):
    """OperatorsForge FLA case. Commit alone has no standalone replay mode."""
    dtype = _DTYPES.get(x.dtype)
    ssm = _DTYPES.get(state.dtype)
    if not dtype or not ssm:
        return None
    if op in ("prefill", "draft_extend"):
        if offsets is None:
            return None
        # 200 is the corpus header convention, not a runtime sequence length.
        prefix = f"[P][{batch},200]gdn_attn:"
        suffix = ",cu_seqlens_q:[" + ",".join(map(str, offsets)) + "]"
    else:
        if seqlen is None:
            return None
        prefix = f"[D][{batch}]gdn_attn:seqlen_q:{seqlen},"
        suffix = ""
        if impl == "replayssm":
            mode = "verify_commit" if op == "verify" else "decode"
            suffix = f",replayssm_mode:{mode},replayssm_cache_len:{ring.shape[-2]}"
    hv, v, k = state.shape[-3:]
    weights = getattr(layer, "conv_weights", None)
    if weights is None or not getattr(layer, "activation", None):
        return None
    return (
        f"[GDN]:{prefix}head_dim_qk:{k},head_dim_v:{v},num_heads_qk:{heads},"
        f"num_heads_v:{hv},hidden_act:{layer.activation},conv_kdim:{weights.shape[-1]},"
        f"batch_size:{batch},dtype:{dtype},ssm_dtype:{ssm}{suffix}."
    )


def gdn_range(
    op,
    backend,
    x,
    state,
    batch,
    *,
    impl,
    heads=None,
    seqlen=None,
    offsets=None,
    lengths=None,
    ring=None,
    launch_mode=None,
    is_kda=False,
):
    if is_kda or state is None or launch_mode == "flush":
        return _NO_RANGE
    if op not in ("prefill", "decode", "verify"):
        return _NO_RANGE
    if not _ENABLED and not (_PLA_ENABLED and backend == "pla"):
        return _NO_RANGE
    if op == "verify":
        if impl == "replayssm" and launch_mode != "verify":
            return _NO_RANGE
        if not seqlen or batch <= 0:
            return _NO_RANGE
        offsets = _VERIFY_OFFSETS.get()
        if offsets != range(0, batch * seqlen + 1, seqlen):
            return _NO_RANGE
        rows = x.shape[0] * x.shape[1] if x.ndim == 4 else x.shape[0]
        if rows != batch * seqlen:
            return _NO_RANGE
        if backend == "pla" and impl == "recurrent":
            offsets = tuple(offsets)
    if backend == "pla":
        return _pla_metadata(impl, _LAYER.get(), offsets) if _PLA_ENABLED else _NO_RANGE
    if backend != "triton" or not x.is_cuda:
        return _NO_RANGE

    hv, v, k = state.shape[-3:]
    if heads is None:
        heads = x.shape[-2] if x.ndim >= 3 else (x.shape[-1] - hv * v) // (2 * k)
    if impl == "recurrent" and (
        not seqlen
        or batch <= 0
        or x.numel() != batch * seqlen * (heads * k if x.ndim >= 3 else x.shape[-1])
    ):
        return _NO_RANGE
    if op == "prefill":
        tokens = x.numel() // (heads * k)
        # A packed token count is not a per-request length. Ignore stale host mirrors.
        if isinstance(lengths, torch.Tensor) and lengths.device.type == "cpu":
            lengths = lengths.tolist()
        if (
            isinstance(lengths, (list, tuple))
            and len(lengths) == batch
            and all(isinstance(n, int) and n >= 0 for n in lengths)
            and sum(lengths) == tokens
        ):
            offsets = tuple(accumulate(lengths, initial=0))
    case = _operator_tag(
        op, impl, x, state, batch, heads, seqlen, offsets, ring, _LAYER.get()
    )
    return torch.get_device_module(x.device).nvtx.range(case) if case else _NO_RANGE
