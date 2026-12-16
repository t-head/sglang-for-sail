"""FW_GDN ranges at resolved launches. Normal ranges use host metadata only. Cursor diagnostics opt into D2H."""

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import wraps
from itertools import accumulate

import torch

from sglang.srt.environ import envs

_ENABLED = envs.SGLANG_PROFILE_NVTX.get()
_CURSORS = envs.SGLANG_PROFILE_NVTX_GDN_CURSORS.get()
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


@contextmanager
def _nested_range(framework, case):
    with framework, case:
        yield


def _operator_tag(op, impl, x, state, batch, heads, seqlen, offsets, ring, layer):
    """OperatorsForge FLA case. Commit alone has no standalone replay mode."""
    dtype = _DTYPES.get(x.dtype)
    ssm = _DTYPES.get(state.dtype)
    if not dtype or not ssm:
        return None
    if op == "commit":
        return (
            f"[GDN_COMMIT] batch_size:{batch},num_layers:{state.shape[0]},"
            f"dtype:{dtype},ssm_dtype:{ssm},replayssm_cache_len:{ring.shape[-2]}"
        )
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
    commit_keys=None,
    scope=None,
    launch_mode=None,
    max_spec_len=None,
    fold_every_commit=None,
    track_enabled=None,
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
        f"[FW_GDN] op:{op},type:{phase},spec:{int(spec)},backend:{backend},impl:{impl}"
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
    if launch_mode is not None:
        tag += f",launch_mode:{launch_mode}"
    if max_spec_len is not None:
        tag += f",max_spec_len:{max_spec_len}"
    if fold_every_commit is not None:
        tag += f",fold_every_commit:{int(fold_every_commit)}"
    if track_enabled is not None:
        tag += f",track_enabled:{int(track_enabled)}"
    if layer is not None:
        if getattr(layer, "activation", None) is not None:
            tag += f",hidden_act:{layer.activation}"
        weight = getattr(layer, "conv_weights", None)
        if isinstance(weight, torch.Tensor):
            tag += f",conv_kdim:{weight.shape[-1]}"
    framework = torch.cuda.nvtx.range(tag)
    if backend == "triton":
        if launch_mode == "flush":
            return _nested_range(
                framework, torch.cuda.nvtx.range(f"[GDN_FLUSH] batch_size:{batch}")
            )
        case = _operator_tag(
            op, impl, x, state, batch, heads, seqlen, offsets, ring, layer
        )
        if case:
            return _nested_range(framework, torch.cuda.nvtx.range(case))
    return framework


def mark_gdn_cursors(
    backend,
    stage,
    state_indices,
    replay_indices,
    is_flush,
    write_pos,
    cache_base,
    null_block_id,
):
    """Diagnostic only. Sample outside the timed range, in active batch order."""
    if not (_ENABLED and _CURSORS) or not write_pos.is_cuda:
        return
    if torch.cuda.is_current_stream_capturing():
        return

    # A padded row can carry an invalid ring index. Filter before indexing.
    states = state_indices.tolist()
    slots = replay_indices[: len(states)].tolist()
    rows = [i for i, state in enumerate(states) if state > null_block_id]
    if not rows:
        return
    indices = [slots[i] for i in rows]
    # These are per-slot cursors, not per-layer state tensors.
    flush, pos, base = (t.cpu() for t in (is_flush, write_pos, cache_base))
    flags = flush[indices].tolist()
    torch.cuda.nvtx.mark(
        f"[FW_GDN] op:cursors,backend:{backend},impl:replayssm,stage:{stage}"
        f",active_rows:{len(rows)},flush_count:{sum(bool(flag) for flag in flags)}"
        f",rows:{rows},is_flush:{flags},write_pos:{pos[indices].tolist()}"
        f",cache_base:{base[indices].tolist()}"
    )
