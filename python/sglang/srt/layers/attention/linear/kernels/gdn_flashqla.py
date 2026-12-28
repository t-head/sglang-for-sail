"""PPU SAIL PLA FlashQLA kernel for GDN prefill/extend.

GDN is the "gated delta rule" family in PLA and lives in
``pla.prefill.flashqla`` (``chunk_gated_delta_rule_fwd``); the sibling
``pla.prefill.flashkdapro`` is Kimi Delta Attention only and must not be used
here. Decode/verify keep their own kernels -- this module only serves the
prefill (extend) phase that ``GDNKernelDispatcher`` routes to it.

Kernel contracts this adapter relies on (PLA 54a66fd6):

* ``q/k/v`` are ``[1, T, H, 128]`` fp16/bf16 and ``g``/``beta`` are
  ``[1, T, H]`` fp32 with ``g`` already in log space and ``beta`` already
  sigmoid-activated -- exactly what ``fused_gdn_gating`` returns.
* The indexed state pool is ``[slots, H, DV, DK]`` (v-last), which matches
  sglang's mamba temporal pool, so no transposition is needed.
* ``normalize_qk=True`` mirrors the Triton path's ``use_qk_l2norm_in_kernel``.
* The pool is updated in place, and per-chunk intermediate states are not
  produced (the kernel returns ``None`` for ``h``).
"""

from __future__ import annotations

import torch

from sglang.srt.layers.attention.linear.kernels.kernel_backend import (
    LinearAttnKernelBase,
)

# Head-dim is fixed at 128/128 by the PLA flashqla build.
PLA_HEAD_DIM = 128

# (H, Hg) pairs covered by the PLA production dispatch table; anything else is
# rejected by the PLA public API before any kernel launches.
SUPPORTED_HEAD_GROUPS = frozenset(
    {
        (128, 16),
        (64, 16),
        (64, 8),
        (48, 16),
        (32, 16),
        (32, 8),
        (32, 4),
        (24, 8),
        (16, 8),
        (16, 4),
        (16, 2),
        (12, 4),
        (8, 4),
        (8, 2),
        (6, 2),
        (4, 2),
    }
)


def flashqla_gdn_supports(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
    """Whether this batch's shapes are inside the PLA flashqla dispatch domain."""
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        return False
    if q.shape[-1] != PLA_HEAD_DIM or k.shape[-1] != PLA_HEAD_DIM:
        return False
    if v.shape[-1] != PLA_HEAD_DIM:
        return False
    return (int(v.shape[2]), int(k.shape[2])) in SUPPORTED_HEAD_GROUPS


class FlashQLAGDNKernel(LinearAttnKernelBase):
    """GDN prefill/extend on the PPU SAIL PLA flashqla kernels."""

    supports_prefill = True
    # PLA emits no per-chunk states; tracked batches are rerouted to the Triton
    # kernel inside GDNKernelDispatcher.extend, which does fill the snapshot.
    supports_track_state_snapshot = True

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
        raise NotImplementedError("FlashQLAGDNKernel only supports prefill (extend)")

    def __init__(self) -> None:
        from pla.prefill import flashqla

        self._fwd = flashqla.chunk_gated_delta_rule_fwd
        self._packed = getattr(flashqla, "gdn_prefill_packed_qkv_fwd", None)

    def try_packed(self, layer, qkv, a, b, states, indices, starts):
        """Consume the convolution output directly, before QKV split and gating."""
        heads = layer.num_v_heads
        if (
            self._packed is None
            or (heads, layer.num_k_heads) not in SUPPORTED_HEAD_GROUPS
            or layer.num_q_heads != layer.num_k_heads
            or qkv.ndim != 2
            or qkv.shape[0] == 0
            or qkv.shape[1] != (2 * layer.num_k_heads + heads) * PLA_HEAD_DIM
            or qkv.stride(1) != 1
            or qkv.stride(0) < qkv.shape[1]
            or qkv.dtype not in (torch.bfloat16, torch.float16)
            or any(
                t.shape != (qkv.shape[0], heads)
                or t.dtype != qkv.dtype
                or t.stride(1) != 1
                for t in (a, b)
            )
            or any(
                t.numel() != heads or t.dtype != torch.float32 or not t.is_contiguous()
                for t in (layer.A_log, layer.dt_bias)
            )
        ):
            return None
        _, _, output, _, _ = self._packed(
            qkv,
            a,
            b,
            layer.A_log.view(-1),
            layer.dt_bias.view(-1),
            starts.to(torch.int32).contiguous(),
            num_qk_heads=layer.num_k_heads,
            num_v_heads=heads,
            initial_state=states,
            initial_state_indices=indices.to(torch.int32).clamp(min=0).contiguous(),
            output_final_state=True,
        )
        return output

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
        **kwargs,
    ) -> tuple:
        if not flashqla_gdn_supports(q, k, v):
            raise NotImplementedError(
                "PLA flashqla GDN prefill does not cover this batch shape: "
                f"q={tuple(q.shape)} k={tuple(k.shape)} v={tuple(v.shape)}"
            )

        # -1 marks slots not yet assigned to a real sequence. PLA indexes the
        # pool without masking, so route padding rows to the reserved dummy
        # slot 0, same convention as the FlashInfer GDN path.
        state_indices = cache_indices.to(torch.int32).clamp(min=0).contiguous()
        cu_seqlens = query_start_loc.to(torch.int32).contiguous()

        # PLA rejects non-contiguous inputs. The fused qkv split already
        # returns contiguous tensors; the generic torch.split view does not.
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        g = g.contiguous()
        beta = beta.contiguous()

        _, _, out, _, last_state = self._fwd(
            q,
            k,
            v,
            g,
            beta,
            initial_state=ssm_states,
            initial_state_indices=state_indices,
            cu_seqlens=cu_seqlens,
            output_final_state=True,
            normalize_qk=True,
        )
        # PLA has no per-chunk state output; tracked batches are routed to
        # Triton by the dispatcher before they reach this kernel.
        return out, last_state, None
