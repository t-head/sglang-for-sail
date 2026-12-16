"""FW_GDN ranges at resolved launches. Never read device values for profiling."""

from contextlib import nullcontext
from contextvars import ContextVar
from functools import wraps
from itertools import accumulate

import torch

from sglang.srt.environ import envs

_ENABLED = envs.SGLANG_PROFILE_NVTX.get()
_NO_RANGE = nullcontext()
_LAYER = ContextVar("gdn_layer", default=None)


def profile_gdn_layer(fn):
    """Expose convolution metadata to leaf dispatch without changing kernel ABIs."""
    if not _ENABLED:
        return fn

    @wraps(fn)
    def wrapped(self, layer, forward_batch, *args, **kwargs):
        token = _LAYER.set((layer, forward_batch.forward_mode))
        try:
            return fn(self, layer, forward_batch, *args, **kwargs)
        finally:
            _LAYER.reset(token)

    return wrapped


def gdn_range(
    op,
    backend,
    x,
    state,
    batch,
    *,
    heads=None,
    seqlen=None,
    offsets=None,
    lengths=None,
    ring=None,
    commit_keys=None,
    scope=None,
    is_kda=False,
):
    if not _ENABLED or is_kda or state is None or not x.is_cuda:
        return _NO_RANGE

    # State is [..., HV, V, K]. Packed Q|K|V has no explicit head axis.
    hv, v, k = state.shape[-3:]
    if commit_keys is not None:
        heads = commit_keys.shape[-3]
    elif heads is None:
        heads = x.shape[-2] if x.ndim >= 3 else (x.shape[-1] - hv * v) // (2 * k)

    phase = "P" if op == "prefill" else "D"
    context = _LAYER.get()
    layer, mode = context if context is not None else (None, None)
    if phase == "P" and mode is not None and mode.is_draft_extend_v2():
        op = "draft_extend"
    spec = op in ("verify", "commit", "draft_extend")
    tag = (
        f"[FW_GDN] op:{op},type:{phase},spec:{int(spec)},backend:{backend}"
        f",batch_size:{batch},head_dim_qk:{k},head_dim_v:{v}"
        f",num_heads_qk:{heads},num_heads_v:{hv},dtype:{x.dtype},state_dtype:{state.dtype}"
    )
    if phase == "P":
        tokens = x.numel() // (heads * k)
        tag += f",num_tokens:{tokens}"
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
        if offsets is not None:
            seqlen = max((b - a for a, b in zip(offsets, offsets[1:])), default=0)
            if envs.SGLANG_PROFILE_NVTX_PRINT_SEQLEN.get():
                tag += f",cu_seqlens_q:{list(offsets)}"
    if seqlen is not None:
        tag += f",seqlen_q:{seqlen}"
    if ring is not None:
        tag += f",cache_len:{ring.shape[-2]}"
    if op == "commit":
        tag += f",num_layers:{state.shape[0]},dtype_source:d_cache"
    if scope is not None:
        tag += f",scope:{scope}"
    if layer is not None:
        if getattr(layer, "activation", None) is not None:
            tag += f",hidden_act:{layer.activation}"
        weight = getattr(layer, "conv_weights", None)
        if isinstance(weight, torch.Tensor):
            tag += f",conv_kdim:{weight.shape[-1]}"
    return torch.cuda.nvtx.range(tag)
