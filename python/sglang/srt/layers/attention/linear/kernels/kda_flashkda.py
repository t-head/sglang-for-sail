from __future__ import annotations

import os
from numbers import Integral
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.layers.attention.linear.kernels.kernel_backend import (
    LinearAttnKernelBase,
)
from sglang.srt.utils import get_pla_op, is_sail, logger

if TYPE_CHECKING:
    from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata

_IS_SAIL = is_sail()
_SAIL_FLASHKDA_LOGGED = False

_pla_flashkda_fwd = _pla_fused_conv_forward = _pla_fused_conv_packed = (
    _pla_try_fused_conv_packed
) = None
if _IS_SAIL:
    try:
        from pla.prefill.flashkdapro import flashkda_fwd as _pla_flashkda_fwd
        from pla.prefill.flashkdapro._tc03 import (
            _forward_fused_conv1d_indexed as _pla_fused_conv_forward,
        )
        from pla.prefill.flashkdapro._tc03 import (
            _is_tc03_device,
            supports_fused_conv1d,
        )

        try:
            from pla.prefill.flashkdapro._tc03 import (
                _forward_fused_conv1d_packed as _pla_fused_conv_packed,
            )
        except ImportError:
            _pla_fused_conv_packed = None
        try:
            from pla.prefill.flashkdapro._tc03 import (
                _try_forward_fused_conv1d_packed as _pla_try_fused_conv_packed,
            )
        except ImportError:
            _pla_try_fused_conv_packed = None
    except ImportError:
        pass

_pla_tc03_load = _pla_tc03_max_chunks = _pla_tc03_choose = (
    _pla_tc03_validate_override
) = None
if _pla_fused_conv_forward is not None:
    try:
        from pla.prefill.flashkdapro._tc03 import _load as _pla_tc03_load
        from pla.prefill.flashkdapro._tc03 import _max_chunks as _pla_tc03_max_chunks
        from pla.prefill.flashkdapro._tc03 import choose as _pla_tc03_choose
        from pla.prefill.flashkdapro._tc03 import (
            validate_override as _pla_tc03_validate_override,
        )
    except ImportError:
        _pla_tc03_load = _pla_tc03_max_chunks = _pla_tc03_choose = (
            _pla_tc03_validate_override
        ) = None


def _log_sail_flashkda():
    global _SAIL_FLASHKDA_LOGGED
    _SAIL_FLASHKDA_LOGGED = True
    logger.info("USE PPU SAIL CUDA PLA kernel: flashkda_fwd (KDA prefill/extend)")


def _tc03_split_indexed(qkv, g, beta, a_log, dt_bias, state, slots, cu, raw, t, h):
    """Launch the checked native indexed route after split Conv1D."""
    if _pla_tc03_load is None:
        raise RuntimeError("PLA tc03 indexed kernel is unavailable")
    if not _SAIL_FLASHKDA_LOGGED:
        _log_sail_flashkda()

    q, k, v = qkv.view(t, 3, h, 128).unbind(1)
    g = g.view(t, h, 128)
    if beta.dtype != torch.bfloat16:
        beta = beta.to(torch.bfloat16)
    beta = beta.reshape(t, h)
    if a_log.ndim != 1:
        a_log = a_log.reshape(-1)
    if a_log.dtype != torch.float32:
        a_log = a_log.float()
    if dt_bias.ndim != 2 or dt_bias.shape[0] != h:
        dt_bias = dt_bias.reshape(h, -1)
    if dt_bias.dtype != torch.float32:
        dt_bias = dt_bias.float()

    scale = 128**-0.5
    impl, nseg = _pla_tc03_validate_override(
        os.getenv("PLA_FLASHKDA_TC03_IMPL", ""), os.getenv("PLA_FLASHKDA_TC03_NSEG")
    ) or _pla_tc03_choose(
        T=t,
        H=h,
        N=len(raw) - 1,
        mode="indexed_fp32" if state.dtype == torch.float32 else "indexed_bf16",
        scale=scale,
        lower_bound=-5.0,
        raw=raw,
    )
    out = v.new_empty((t, h, 128))
    entry = _pla_tc03_load(False)
    args = (
        q,
        k,
        v,
        g,
        beta,
        a_log,
        dt_bias,
        out,
        scale,
        -5.0,
        state,
        state,
        cu,
        impl,
        nseg,
        _pla_tc03_max_chunks(raw),
        slots,
        raw,
    )
    if torch.is_grad_enabled():
        with torch.no_grad():
            entry(*args)
    else:
        entry(*args)
    return out.unsqueeze(0)


def _prefill_history_mode(prefix_lens_cpu, n):
    if (
        not isinstance(prefix_lens_cpu, (list, tuple))
        or not n
        or len(prefix_lens_cpu) != n
        or any(type(x) is not int or x < 0 for x in prefix_lens_cpu)
    ):
        return 2
    if all(prefix_lens_cpu):
        return 1
    return 2 if any(prefix_lens_cpu) else 0


# FlashKDA chunk size. Sequences shorter than this fall back to Triton.
_FLASHKDA_CHUNK_SIZE = 64

# FlashKDA's max sequence length, Batches whose longest sequence exceeds this
# fall back to Triton for the whole batch.
_FLASHKDA_MAX_SEQ_LEN = 2048


def ppu_pla_prefill_gate_open() -> bool:
    """Whether KDA prefill/extend may run on the PPU SAIL PLA kernel.

    Same gate as the decode fast-path: SGLANG_SAIL_PLA_CUDA (SAIL PLA master
    gate; SGLANG_SAIL_FLA_CUDA is its deprecated alias), which defaults to True
    on PPU. Off-PPU this is always False -- other platforms use the external
    ``flash_kda`` package instead of PLA.
    """
    return get_pla_op("pla.prefill.flashkdapro", "flashkda_fwd") is not None


def _pla_host_offsets(
    seq_lens_cpu: Optional[list],
    query_start_loc: torch.Tensor,
    num_tokens: int,
) -> Optional[tuple[int, ...]]:
    """Build trusted offsets only from the current packed batch's CPU lengths."""
    if not isinstance(seq_lens_cpu, (list, tuple)) or not seq_lens_cpu:
        return None
    if len(seq_lens_cpu) + 1 != query_start_loc.numel():
        return None

    offsets = [0]
    for length in seq_lens_cpu:
        # Do not coerce tensor scalars (possibly on device) or fractional values.
        if not isinstance(length, Integral) or isinstance(length, bool) or length < 0:
            return None
        offsets.append(offsets[-1] + int(length))
    # KDAAttnBackend trims physical padding before calling this adapter. If CPU
    # metadata describes another slice/batch, retain the device-only path.
    if offsets[-1] != num_tokens:
        return None
    return tuple(offsets)


def _pla_prefill_offsets(
    query_start_loc,
    num_tokens,
    extend_seq_lens_cpu,
    req_pool_indices_cpu,
    pla_prefill_metadata,
):
    indexed = getattr(pla_prefill_metadata, "pla_prefill_host_offsets", None)
    if (
        indexed is not None
        and len(indexed) == query_start_loc.numel()
        and indexed[-1] == num_tokens
    ):
        return indexed, indexed

    raw = _pla_host_offsets(extend_seq_lens_cpu, query_start_loc, num_tokens)
    # Synthetic warmup/padding and repeated rows don't own distinct state slots.
    if (
        pla_prefill_metadata is not None
        and req_pool_indices_cpu is not None
        and req_pool_indices_cpu.device.type == "cpu"
        and raw is not None
        and all(length > 0 for length in extend_seq_lens_cpu)
    ):
        host_slots = req_pool_indices_cpu.tolist()
        if (
            len(set(host_slots)) == len(host_slots) == len(raw) - 1
            and min(host_slots) > 0
        ):
            pla_prefill_metadata.pla_prefill_host_offsets = raw
            return raw, raw
    return raw, None


def _load_flash_kda():
    """Import the optional ``flash_kda`` CUTLASS module."""
    try:
        import flash_kda
    except ImportError as e:
        raise ImportError(
            "The 'flashkda' KDA prefill backend requires the flash_kda module, "
            "which is not installed. Install it from source:\n"
            "    pip install git+https://github.com/MoonshotAI/FlashKDA.git"
        ) from e
    return flash_kda


def _triton_fallback(
    q,
    k,
    v,
    g,
    beta,
    ssm_states,
    cache_indices,
    query_start_loc,
    A_log=None,
    dt_bias=None,
    lower_bound=None,
    beta_is_raw=False,
    return_intermediate_states=False,
    track_state=None,
    track_chunk_idx=None,
):
    """Fall back to the Triton chunk_kda kernel (handles all preprocessing).

    `g` is the RAW gate; chunk_kda applies the gate activation internally when
    A_log is provided, so A_log/dt_bias/lower_bound must be threaded through too
    -- otherwise the fallback silently skips activation. chunk_kda updates the
    ssm state in-place via cache_indices and returns only the output tensor
    (or (output, h) when return_intermediate_states is set).
    """
    from sglang.kernels.ops.attention.fla.kda import chunk_kda

    return chunk_kda(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=ssm_states,
        initial_state_indices=cache_indices,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=query_start_loc,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=lower_bound,
        beta_is_raw=beta_is_raw,
        output_intermediate_states=return_intermediate_states,
        track_state=track_state,
        track_chunk_idx=track_chunk_idx,
    )


class FlashKDAKernel(LinearAttnKernelBase):
    """FlashKDA (MoonshotAI) fully-fused CUTLASS KDA prefill backend.

    Wraps the external ``flash_kda`` package (https://github.com/MoonshotAI/FlashKDA).

    FlashKDA fuses q/k L2 norm, beta sigmoid, and the KDA gate *inside* the
    kernel, so we pass RAW tensors plus ``A_log``/``dt_bias``/``lower_bound``.
    It is prefill-only, bf16, K == V == 128, HV == H (no GVA), and requires the
    safe (bounded) gate (``lower_bound`` set). The non-safe path and sequences
    outside [chunk_size, max_seq_len] fall back to Triton ``chunk_kda``.
    Requires an SM90+ GPU with the ``flash_kda`` package.
    """

    # Tracked batches always take the Triton fallback, which forwards the
    # fp32 snapshot arguments (see _triton_fallback).
    supports_track_state_snapshot: bool = True

    def decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        raise NotImplementedError("FlashKDAKernel only supports prefill (extend)")

    @staticmethod
    def fused_conv_offsets(kernel, batch, metadata, t, h, state_dtype, lower_bound):
        if _pla_fused_conv_forward is None:
            return None
        cu = metadata.query_start_loc
        if type(kernel) is FlashKDAKernel and ppu_pla_prefill_gate_open():
            _, raw = _pla_prefill_offsets(
                cu, t, batch.extend_seq_lens_cpu, batch.req_pool_indices_cpu, metadata
            )
        elif getattr(kernel, "_flashkda_fwd", None) is _pla_flashkda_fwd:
            raw = getattr(kernel, "_raw_cu_seqlens", None)
        else:
            return None
        if (
            raw
            and raw[-1] == t
            and cu.is_cuda
            and cu.is_contiguous()
            and _is_tc03_device(cu.device)
            and supports_fused_conv1d(
                t, h, cu.numel() - 1, lower_bound, state_dtype, raw
            )
        ):
            return raw
        return None

    def extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        A_log: Optional[torch.Tensor] = None,
        dt_bias: Optional[torch.Tensor] = None,
        lower_bound: Optional[float] = None,
        extend_seq_lens_cpu: Optional[list] = None,
        is_spec_decode: bool = False,
        beta_is_raw: bool = False,
        return_intermediate_states: bool = False,
        pla_prefill_capturing: Optional[bool] = None,
        **kwargs,
    ) -> torch.Tensor:
        # The fused kernel cannot expose per-chunk states (h), which the mamba
        # radix extra_buffer track path needs; route tracked batches through
        # the Triton chunk_kda fallback instead of silently skipping the
        # snapshot (that would corrupt prefix-cache restores).
        reason = None
        sail = False
        if return_intermediate_states:
            reason = (
                "the mamba track path needs per-chunk fp32 states "
                "(why=intermediate-states), which the fused kernel does not emit"
            )
        elif lower_bound is None:
            reason = "the fused kernel requires the safe (lower-bounded) KDA gate"
        elif is_spec_decode:
            reason = "draft-extend must stay rollback-able"
        else:
            sail = _IS_SAIL or is_sail()
            if sail:
                if not ppu_pla_prefill_gate_open():
                    reason = "PLA flashkda_fwd is unavailable or disabled"
            elif self._should_fall_back(
                lower_bound,
                is_spec_decode,
                query_start_loc,
                extend_seq_lens_cpu,
                sail=False,
            ):
                reason = (
                    "the batch's sequence lengths are outside the fused kernel window"
                )
        if reason is not None:
            logger.info_once(
                "KDA extend uses the community Triton chunk kernel: " + reason + "."
            )
            return _triton_fallback(
                q,
                k,
                v,
                g,
                beta,
                ssm_states,
                cache_indices,
                query_start_loc,
                A_log=A_log,
                dt_bias=dt_bias,
                lower_bound=lower_bound,
                beta_is_raw=beta_is_raw,
                return_intermediate_states=return_intermediate_states,
                track_state=kwargs.get("track_state"),
                track_chunk_idx=kwargs.get("track_chunk_idx"),
            )

        # Only reachable when return_intermediate_states is False (the True case
        # is served by the Triton fallback above), so honor the (out) vs (out, h)
        # return contract and hand back just the output tensor -- kda_nvidia and
        # kda_ptx do the same. Wrapping into (out, None) here made non-track
        # batches (track_ssm=False, which never unpack) receive a tuple and fail
        # on `.shape` downstream (o_norm / fused_norm_gate).
        return self._flashkda_extend(
            q,
            k,
            v,
            g,
            beta,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            A_log=A_log,
            dt_bias=dt_bias,
            lower_bound=lower_bound,
            beta_is_raw=beta_is_raw,
            extend_seq_lens_cpu=extend_seq_lens_cpu,
            req_pool_indices_cpu=kwargs.get("req_pool_indices_cpu"),
            pla_prefill_metadata=kwargs.get("pla_prefill_metadata"),
            sail=sail,
            pla_prefill_capturing=pla_prefill_capturing,
        )

    @staticmethod
    def _should_fall_back(
        lower_bound: Optional[float],
        is_spec_decode: bool,
        query_start_loc: torch.Tensor,
        extend_seq_lens_cpu: Optional[list],
        *,
        sail: Optional[bool] = None,
    ) -> bool:
        """Whether to use the Triton chunk_kda path instead of the fused kernel."""
        if lower_bound is None or is_spec_decode:
            return True
        if sail is None:
            sail = is_sail()
        if sail:
            return False
        # Short sequences (< chunk size) and long sequences (> the crossover
        # where Triton's chunked prefill wins) are faster on Triton. Read the
        # per-request lengths from the CPU-side extend_seq_lens to avoid a
        # GPU->CPU sync on every layer; derive from query_start_loc (one sync)
        # only if they are unavailable.
        if extend_seq_lens_cpu is not None:
            if torch.is_tensor(extend_seq_lens_cpu):
                lo = int(extend_seq_lens_cpu.min())
                hi = int(extend_seq_lens_cpu.max())
            else:
                lo = min(extend_seq_lens_cpu)
                hi = max(extend_seq_lens_cpu)
        else:
            seq_lens = query_start_loc[1:] - query_start_loc[:-1]
            lo_t, hi_t = torch.aminmax(seq_lens)
            lo, hi = int(lo_t), int(hi_t)
        return lo < _FLASHKDA_CHUNK_SIZE or hi > _FLASHKDA_MAX_SEQ_LEN

    def _flashkda_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        A_log: Optional[torch.Tensor] = None,
        dt_bias: Optional[torch.Tensor] = None,
        lower_bound: Optional[float] = None,
        beta_is_raw: bool = False,
        extend_seq_lens_cpu: Optional[list] = None,
        req_pool_indices_cpu: Optional[torch.Tensor] = None,
        pla_prefill_metadata: Optional[ForwardMetadata] = None,
        sail: Optional[bool] = None,
        pla_prefill_capturing: Optional[bool] = None,
    ) -> torch.Tensor:
        # Input shapes (varlen, B == 1, matching chunk_kda's contract):
        #   q, k = [1, packed_seq, H, K]   v = [1, packed_seq, HV, V]
        #   g    = [1, packed_seq, HV, K]  beta = [1, packed_seq, H]
        # flash_kda wants these 4D tensors directly and RAW (it fuses l2norm /
        # beta sigmoid / gate activation in-kernel).
        num_heads = q.shape[2]
        head_dim = q.shape[3]
        scale = head_dim**-0.5

        # FlashKDA applies sigmoid internally; invert only the already-activated
        # Kimi beta path.
        if not beta_is_raw:
            beta = torch.logit(beta.float().clamp_(1e-7, 1.0 - 1e-7))
        if beta.dtype != torch.bfloat16:
            beta = beta.to(torch.bfloat16)

        # flash_kda wants A_log [H] fp32 and dt_bias [H, K] fp32. The model
        # stores A_log as [1, 1, H, 1] and dt_bias as 1D [H*K].
        if A_log.ndim != 1:
            A_log = A_log.reshape(-1)
        if A_log.dtype != torch.float32:
            A_log = A_log.float()
        if dt_bias is not None:
            if dt_bias.ndim != 2 or dt_bias.shape[0] != num_heads:
                dt_bias = dt_bias.reshape(num_heads, -1)
            if dt_bias.dtype != torch.float32:
                dt_bias = dt_bias.float()

        if sail is None:
            sail = is_sail()
        if sail:
            return self._sail_flashkda_extend(
                q,
                k,
                v,
                g,
                beta,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                scale=scale,
                A_log=A_log,
                dt_bias=dt_bias,
                lower_bound=lower_bound,
                extend_seq_lens_cpu=extend_seq_lens_cpu,
                req_pool_indices_cpu=req_pool_indices_cpu,
                pla_prefill_metadata=pla_prefill_metadata,
                capturing=pla_prefill_capturing,
            )

        # cu_seqlens must be int64 for flash_kda (FLA casts to long).
        cu_seqlens = query_start_loc.to(torch.int64)

        # flash_kda varlen state is [N, H, V, K] -- the SAME layout as sglang's
        # KDA pool, so no transpose is needed. Advanced indexing copies, so the
        # final state is written back in-place below (matching chunk_kda).
        initial_state = ssm_states[cache_indices]

        out_buf = torch.empty_like(v)
        final_state = torch.empty_like(initial_state)

        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        g = g.contiguous()

        beta = beta.contiguous()
        A_log = A_log.contiguous()

        if dt_bias is not None:
            dt_bias = dt_bias.contiguous()

        initial_state = initial_state.contiguous()

        flash_kda = _load_flash_kda()
        flash_kda.fwd(
            q,
            k,
            v,
            g,
            beta,
            scale,
            out_buf,
            A_log,
            dt_bias,
            lower_bound,
            initial_state=initial_state,
            final_state=final_state,
            cu_seqlens=cu_seqlens,
        )

        ssm_states[cache_indices] = final_state

        # out_buf is already [1, packed_seq, HV, V].
        return out_buf

    @staticmethod
    def _sail_flashkda_extend(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        scale: float,
        A_log: torch.Tensor,
        dt_bias: Optional[torch.Tensor],
        lower_bound: Optional[float],
        extend_seq_lens_cpu: Optional[list] = None,
        req_pool_indices_cpu: Optional[torch.Tensor] = None,
        pla_prefill_metadata: Optional[ForwardMetadata] = None,
        capturing: Optional[bool] = None,
    ) -> torch.Tensor:
        flashkda_fwd = _pla_flashkda_fwd
        if flashkda_fwd is None:
            from pla.prefill.flashkdapro import flashkda_fwd

        if not _SAIL_FLASHKDA_LOGGED:
            _log_sail_flashkda()

        batch_size, seq_len, num_heads, head_dim = q.shape
        num_tokens = batch_size * seq_len
        beta = beta.reshape(num_tokens, num_heads)

        raw_offsets = indexed_offsets = None
        # Reuse the fused candidate's probe for this call only. Standalone or
        # ineligible calls still probe; capture uses device offsets and compact state.
        if capturing is None:
            capturing = (
                query_start_loc.is_cuda and torch.cuda.is_current_stream_capturing()
            )
        if not capturing:
            raw_offsets, indexed_offsets = _pla_prefill_offsets(
                query_start_loc,
                num_tokens,
                extend_seq_lens_cpu,
                req_pool_indices_cpu,
                pla_prefill_metadata,
            )

        use_indexed_state = (
            indexed_offsets is not None
            and ssm_states.is_contiguous()
            and cache_indices.dtype == torch.int32
            and cache_indices.is_contiguous()
            and cache_indices.numel() + 1 == len(indexed_offsets)
        )
        if use_indexed_state:
            state_kwargs = dict(state_pool=ssm_states, state_indices=cache_indices)
        else:
            initial_state = ssm_states[cache_indices].contiguous()
            final_state = torch.empty_like(initial_state)
            state_kwargs = dict(initial_state=initial_state, final_state=final_state)

        out_buf = v.new_empty(v.shape)
        flashkda_fwd(
            q=q.view(batch_size * seq_len, num_heads, head_dim),
            k=k.view(batch_size * seq_len, num_heads, head_dim),
            v=v.view(batch_size * seq_len, num_heads, head_dim),
            g=g.view(batch_size * seq_len, num_heads, head_dim),
            beta=beta,
            A_log=A_log,
            dt_bias=dt_bias,
            out=out_buf.view(batch_size * seq_len, num_heads, head_dim),
            scale=scale,
            lower_bound=lower_bound,
            cu_seqlens=query_start_loc,
            raw_cu_seqlens=raw_offsets,
            **state_kwargs,
        )

        if not use_indexed_state:
            ssm_states[cache_indices] = final_state

        # out_buf is already [1, packed_seq, HV, V].
        return out_buf
