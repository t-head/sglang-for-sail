from collections import OrderedDict
from typing import Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.linear.kernels.kernel_backend import (
    LinearAttnKernelBase,
)
from sglang.srt.utils import is_cpu, is_npu, is_xpu
from sglang.srt.utils.custom_op import register_custom_op
from sglang.srt.utils.device import is_sail

if not is_cpu():
    from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule
    from sglang.kernels.ops.attention.fla.fused_recurrent import (
        fused_recurrent_gated_delta_rule_packed_decode,
    )
    from sglang.kernels.ops.attention.linear.fused_recurrent_linear_replayssm import (
        fused_recurrent_linear_replayssm_decode,
    )
    from sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent import (
        fused_sigmoid_gating_delta_rule_update,
    )

if is_npu():
    from sgl_kernel_npu.operators.attention.gdn import (
        chunk_gated_delta_rule_npu,
    )
    from sgl_kernel_npu.operators.attention.gdn import (
        fused_gdn_decode as fused_sigmoid_gating_delta_rule_update,
    )

    chunk_gated_delta_rule = chunk_gated_delta_rule_npu
elif is_cpu():
    from sgl_kernel.mamba import chunk_gated_delta_rule_cpu

    chunk_gated_delta_rule = chunk_gated_delta_rule_cpu
    fused_sigmoid_gating_delta_rule_update = (
        torch.ops.sgl_kernel.fused_sigmoid_gating_delta_rule_update_cpu
    )
elif is_xpu():
    from sglang.srt.hardware_backend.xpu.kernels.fla.fused_sigmoid_gating_recurrent import (
        fused_sigmoid_gating_delta_rule_update,
    )


def _gdn_packed_decode(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    out: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    allow_pla: bool = True,
) -> None:
    fused_recurrent_gated_delta_rule_packed_decode(
        mixed_qkv=mixed_qkv,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        scale=scale,
        initial_state=initial_state,
        out=out,
        ssm_state_indices=ssm_state_indices,
        use_qk_l2norm_in_kernel=True,
        allow_pla=allow_pla,
    )


# Custom op for torch.compile, which then mutates the state in place, no pool
# clone. Eager callers use the function above directly.
_gdn_packed_decode_op = register_custom_op(
    _gdn_packed_decode,
    op_name="gdn_packed_decode",
    mutates_args=["initial_state", "out"],
)


class TritonGDNKernel(LinearAttnKernelBase):
    """Triton-based kernel for GDN (Gated Delta Network) linear attention."""

    supports_request_scratch = True

    supports_packed_decode: bool = not is_cpu() and not is_npu()
    supports_strided_target_verify_qkv: bool = True
    # The shared chunk kernel writes the fp32 track snapshot; without it, prefix-cache
    # checkpoints fall back to the per-chunk states, rounded to the activation dtype.
    supports_track_state_snapshot: bool = not is_cpu() and not is_npu() and not is_xpu()
    # The chunk kernel steps slots by the pool's stride(0) in int64.
    extend_honors_slot_pitch: bool = True

    def __init__(
        self,
        *,
        round_beta_to_input_dtype: bool = False,
        match_packed_verify: bool = False,
    ):
        self._match_packed_verify = match_packed_verify
        super().__init__()
        self._recurrent_kwargs = (
            {"round_beta_to_input_dtype": True} if round_beta_to_input_dtype else {}
        )
        self._triton_capture_signatures = OrderedDict()

    def _prepare_triton_capture(
        self, q, k, v, a, b, A_log, dt_bias, ssm_states, query_start_loc
    ):
        from sglang.kernels.ops.attention.fla.chunk import CHUNK_SIZE
        from sglang.kernels.ops.attention.fla.index import (
            prepare_chunk_indices,
            prepare_chunk_offsets,
        )

        # Populate the exact metadata cache keys used by direct capture. PLA's
        # own host plan does not populate these Triton caches.
        prepare_chunk_indices(query_start_loc, CHUNK_SIZE)
        prepare_chunk_offsets(query_start_loc, CHUNK_SIZE)
        output_chunk_size = min(CHUNK_SIZE, max(16, 1 << (q.shape[1] - 1).bit_length()))
        prepare_chunk_indices(query_start_loc, output_chunk_size)
        signature = (
            tuple(
                (t.device, t.dtype, tuple(t.shape), tuple(t.stride()))
                for t in (q, k, v, a, b)
            ),
            ssm_states.dtype,
            query_start_loc.numel(),
            query_start_loc.dtype,
        )
        if signature not in self._triton_capture_signatures:
            # Autotuning must also finish before capture. Use a scratch pool:
            # warmup must not apply the recurrence twice to the caller's state.
            from sglang.kernels.ops.attention.linear.fused_gdn_gating import (
                fused_gdn_gating,
            )

            # Only cold Triton preparation needs activated gates. Steady-state
            # packed PLA calls consume raw a/b and perform their own gating.
            g, beta = fused_gdn_gating(A_log, a, b, dt_bias)
            count = query_start_loc.numel() - 1
            scratch = ssm_states.new_zeros((count, *ssm_states.shape[1:]))
            slots = torch.arange(count, dtype=query_start_loc.dtype, device=q.device)
            chunk_gated_delta_rule(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                initial_state=scratch,
                initial_state_indices=slots,
                cu_seqlens=query_start_loc,
                head_first=False,
                use_qk_l2norm_in_kernel=True,
                inplace_update=True,
            )
            self._triton_capture_signatures[signature] = None
            if len(self._triton_capture_signatures) > 64:
                self._triton_capture_signatures.popitem(last=False)
        else:
            self._triton_capture_signatures.move_to_end(signature)

    def packed_prefill(
        self,
        packed_qkv,
        a,
        b,
        *,
        A_log,
        dt_bias,
        num_qk_heads,
        num_v_heads,
        ssm_states,
        cache_indices,
        query_start_loc,
        seq_lens_cpu,
        inplace_update=True,
        use_qk_l2norm_in_kernel=True,
        **kwargs,
    ):
        """Attempt PLA before SRT splits QKV or computes activated gates."""
        if not (
            envs.SGLANG_SAIL_PLA_CUDA.get()
            and is_sail()
            and packed_qkv.ndim == 2
            and packed_qkv.is_cuda
            and inplace_update
            and use_qk_l2norm_in_kernel
            and kwargs.get("out") is None
            and kwargs.get("output_indices") is None
            and kwargs.get("chunk_indices") is None
            and not kwargs.get("requires_intermediate_states", False)
            and not kwargs.get("needs_track_state", False)
            and kwargs.get("track_state") is None
            and not kwargs.get("num_state_checkpoints", 0)
            and query_start_loc.ndim == 1
            and cache_indices.ndim == 1
            and query_start_loc.numel() == cache_indices.numel() + 1
            and cache_indices.dtype in (torch.int32, torch.int64)
            and query_start_loc.dtype in (torch.int32, torch.int64)
            and cache_indices.device == packed_qkv.device
            and query_start_loc.device == packed_qkv.device
            and not torch.cuda.is_current_stream_capturing()
        ):
            return None
        from sglang.srt.layers.attention.linear.kernels.gdn_pla import (
            pla_direct_indices,
            pla_gdn_prefill,
            pla_gdn_prefill_supported,
            pla_host_offsets,
        )

        offsets = pla_host_offsets(seq_lens_cpu, query_start_loc, packed_qkv.shape[0])
        if offsets is None or not pla_gdn_prefill_supported(
            packed_qkv,
            a,
            b,
            A_log,
            dt_bias,
            ssm_states,
            num_qk_heads=num_qk_heads,
            num_v_heads=num_v_heads,
        ):
            return None
        # Alias the original post-conv buffer; never concatenate split copies.
        tokens = packed_qkv.shape[0]
        width_qk = num_qk_heads * 128
        q, k, v = packed_qkv.split((width_qk, width_qk, num_v_heads * 128), dim=-1)
        q = q.view(1, tokens, num_qk_heads, 128)
        k = k.view(1, tokens, num_qk_heads, 128)
        v = v.view(1, tokens, num_v_heads, 128)
        self._prepare_triton_capture(
            q, k, v, a, b, A_log, dt_bias, ssm_states, query_start_loc
        )
        return pla_gdn_prefill(
            packed_qkv,
            a,
            b,
            A_log=A_log,
            dt_bias=dt_bias,
            num_qk_heads=num_qk_heads,
            num_v_heads=num_v_heads,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            raw_cu_seqlens=offsets,
            direct_indices=pla_direct_indices(
                kwargs.get("pla_prefill_metadata"),
                kwargs.get("req_pool_indices_cpu"),
                offsets,
                cache_indices,
                ssm_states,
            ),
        )

    def packed_decode(
        self,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        scale: float,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        num_v_heads: int,
        head_v_dim: int,
        **kwargs,
    ) -> torch.Tensor:
        """Packed decode fast path: fuse QKV extraction + gating + recurrent
        update into a single Triton kernel, eliminating intermediate tensors
        and extra kernel launches.

        Args:
            mixed_qkv: [B, qkv_dim] packed projection output after conv1d.
            a, b: [B, HV] gating inputs.
            A_log: [HV] log-space decay parameter.
            dt_bias: [HV] time-step bias.
            scale: attention scale factor (typically head_k_dim ** -0.5).
            ssm_states: [num_slots, HV, V, K] full state pool.
            cache_indices: [B] per-request state slot indices.
            num_v_heads: number of value heads (after TP sharding).
            head_v_dim: dimension per value head.

        Returns:
            output tensor of shape [1, B, HV, V] matching the existing
            decode kernel output layout.
        """
        B = mixed_qkv.shape[0]
        # Packed kernel expects output shape [B, 1, HV, V]
        out = mixed_qkv.new_empty(B, 1, num_v_heads, head_v_dim)

        # GDN ReplaySSM buffered decode (slice 1a). Drop-in for the packed
        # decode: same args plus the three per-layer ring caches and the
        # per-row write cursor. When any ring tensor / cursor is None (flag
        # off) we fall through to the byte-identical legacy path below.
        replayssm_d = kwargs.get("replayssm_d")
        replayssm_k = kwargs.get("replayssm_k")
        replayssm_g = kwargs.get("replayssm_g")
        replayssm_write_pos = kwargs.get("replayssm_write_pos")
        # GDN ReplaySSM (slice 2b): optional per-row force-flush (radix track
        # boundary). None when radix tracking is off / flag off; the kernel
        # treats None as "no forced flush" (byte-identical to slice 1a/1b).
        replayssm_force_flush = kwargs.get("replayssm_force_flush")
        if (
            replayssm_d is not None
            and replayssm_k is not None
            and replayssm_g is not None
            and replayssm_write_pos is not None
        ):
            fused_recurrent_linear_replayssm_decode(
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                A_log=A_log,
                dt_bias=dt_bias,
                scale=scale,
                initial_state=ssm_states,
                d_cache=replayssm_d,
                k_cache=replayssm_k,
                g_cache=replayssm_g,
                out=out,
                ssm_state_indices=cache_indices,
                write_pos=replayssm_write_pos,
                force_flush=replayssm_force_flush,
                use_qk_l2norm_in_kernel=True,
            )
            return out.transpose(0, 1)

        packed_decode = (
            _gdn_packed_decode_op
            if torch.compiler.is_compiling()
            else _gdn_packed_decode
        )
        packed_decode(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            initial_state=ssm_states,
            out=out,
            ssm_state_indices=cache_indices,
            # Explicit verify precision must match the serial Triton path.
            allow_pla=not (self._match_packed_verify or self._recurrent_kwargs),
        )

        # Convert [B, 1, HV, V] → [1, B, HV, V] to match existing output
        # layout. transpose() returns a view — zero cost.
        return out.transpose(0, 1)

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
        return fused_sigmoid_gating_delta_rule_update(
            A_log=A_log,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            initial_state_source=ssm_states,
            initial_state_indices=cache_indices,
            cu_seqlens=query_start_loc,
            use_qk_l2norm_in_kernel=True,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            **self._recurrent_kwargs,
        )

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
        inplace_update: bool = True,
        use_qk_l2norm_in_kernel: bool = True,
        out: Optional[torch.Tensor] = None,
        output_indices: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> tuple:
        recurrent_state = ssm_states
        recurrent_state_indices_args = {"initial_state_indices": cache_indices}
        inplace_update_args = {"inplace_update": inplace_update}
        output_args = {}
        if (out is None) != (output_indices is None):
            raise ValueError("out and output_indices must be supplied together")
        if out is not None:
            if is_cpu() or is_npu() or is_xpu():
                raise NotImplementedError(
                    "mapped GDN MIS output requires the Triton chunk kernel"
                )
            output_args = {"out": out, "output_indices": output_indices}
        track_args = {}
        if self.supports_track_state_snapshot:
            track_args = {
                "track_state": kwargs.get("track_state"),
                "track_chunk_idx": kwargs.get("track_chunk_idx"),
            }
        if is_cpu():
            if not inplace_update:
                raise NotImplementedError(
                    "GDN multi-item scoring is not supported by the CPU chunk kernel"
                )
            inplace_update_args = {}
        elif is_npu():
            if not inplace_update:
                raise NotImplementedError(
                    "GDN multi-item scoring is not supported by the NPU chunk kernel"
                )
            recurrent_state = ssm_states[cache_indices]
            recurrent_state_indices_args = {}
            # The external NPU kernel does not expose the optional write-back
            # control. Its existing behavior is equivalent to True.
            inplace_update_args = {}

        graph_table_args = {}
        fusion_args = {}
        if (
            kwargs.get("g_is_cumsum", False)
            or kwargs.get("use_fused_kkt_wu", False)
            or kwargs.get("output_norm") is not None
        ):
            output_norm = kwargs.get("output_norm")
            norm_out = kwargs.get("linear_attn_output")
            if output_norm is None or norm_out is None or not norm_out.is_contiguous():
                norm_out = None
            else:
                norm_out = norm_out.view(q.shape[1], -1)
            graph_table_args = {
                "chunk_indices": kwargs["chunk_indices"],
                "chunk_offsets": kwargs.get("chunk_offsets"),
            }
            use_qk_l2norm_in_kernel = not kwargs.get("qk_normalized", False)
            fusion_args = {
                "g_is_cumsum": kwargs.get("g_is_cumsum", False),
                "use_fused_kkt_wu": kwargs.get("use_fused_kkt_wu", False),
                "output_norm": output_norm,
                "norm_out": norm_out,
            }
        elif kwargs.get("chunk_indices") is not None:
            # Static tables of a CUDA-graph captured prefill (gdn_prefill_graph.py).
            graph_table_args = {
                "chunk_indices": kwargs["chunk_indices"],
                "chunk_offsets": kwargs["chunk_offsets"],
            }

        return chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=recurrent_state,
            cu_seqlens=query_start_loc,
            head_first=False,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            **recurrent_state_indices_args,
            **inplace_update_args,
            **track_args,
            **graph_table_args,
            **output_args,
            **fusion_args,
        )

    def target_verify(
        self,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        intermediate_states_buffer: torch.Tensor,
        intermediate_state_indices: torch.Tensor,
        cache_steps: int,
        retrieve_parent_token: torch.Tensor,
        u_states_buffer: torch.Tensor = None,
        k_states_buffer: torch.Tensor = None,
        g_states_buffer: torch.Tensor = None,
        **kwargs,
    ) -> torch.Tensor:
        precision = self._recurrent_kwargs
        if (
            self._match_packed_verify
            and retrieve_parent_token is None
            and b.dtype == torch.bfloat16
            and ssm_states.dtype in (torch.bfloat16, torch.float32)
            and u_states_buffer is None
            and k_states_buffer is None
            and g_states_buffer is None
        ):
            if (
                is_sail()
                and q.shape[0] == 1
                and intermediate_states_buffer is not None
                and intermediate_states_buffer.ndim == 5
                and cache_steps is not None
                and cache_steps > 0
                and intermediate_states_buffer.shape[1] >= cache_steps
                and intermediate_state_indices is not None
                and intermediate_state_indices.is_contiguous()
                and query_start_loc is not None
                and query_start_loc.is_contiguous()
                and a.stride(-1) == b.stride(-1) == 1
                and q.dtype == k.dtype == v.dtype == torch.bfloat16
                and intermediate_states_buffer.dtype == ssm_states.dtype
            ):
                from sglang.kernels.ops.attention.fla.fused_recurrent import (
                    sail_packed_gdn_verify,
                )

                return sail_packed_gdn_verify(
                    q,
                    k,
                    v,
                    a,
                    b,
                    A_log,
                    dt_bias,
                    ssm_states,
                    cache_indices,
                    query_start_loc,
                    intermediate_states_buffer,
                    intermediate_state_indices,
                    cache_steps,
                )
            # Match the BF16 beta and per-token state stores of packed decode.
            precision = {
                "round_beta_to_input_dtype": True,
                "round_state_to_bf16": ssm_states.dtype == torch.bfloat16,
            }
        tuple_args = {}
        if (
            u_states_buffer is not None
            or k_states_buffer is not None
            or g_states_buffer is not None
        ):
            if is_cpu() or is_npu() or is_xpu():
                raise NotImplementedError(
                    "Lossless GDN verification is not supported on CPU, NPU, or XPU"
                )
            tuple_args = {
                "u_states_buffer": u_states_buffer,
                "k_states_buffer": k_states_buffer,
                "g_states_buffer": g_states_buffer,
            }
        return fused_sigmoid_gating_delta_rule_update(
            A_log=A_log,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            initial_state_source=ssm_states,
            initial_state_indices=cache_indices,
            cu_seqlens=query_start_loc,
            use_qk_l2norm_in_kernel=True,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            **precision,
            is_kda=False,
            # target_verify specific parameters
            disable_state_update=True,
            intermediate_states_buffer=intermediate_states_buffer,
            intermediate_state_indices=intermediate_state_indices,
            cache_steps=cache_steps,
            retrieve_parent_token=retrieve_parent_token,
            **tuple_args,
        )
