"""SAIL FlashKDA prefill: the PLA operator behind the FlashKDA interface."""

from __future__ import annotations

from typing import Optional

import torch

from sglang.srt.hardware_backend.sail.kernels import kda as sail_kda
from sglang.srt.hardware_backend.sail.kernels.gdn import pla_host_offsets
from sglang.srt.layers.attention.linear.kernels.kda_flashkda import FlashKDAKernel
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    is_in_breakable_cuda_graph,
)


class SailFlashKDAKernel(FlashKDAKernel):
    """FlashKDA prefill backend served by PLA.

    The chunked prefill contract stays the same as the community kernel; only
    the launch is replaced and the sequence-length window (which exists to pick
    between two NV implementations) is dropped, since the operator covers the
    whole range.
    """

    @staticmethod
    def _should_fall_back(
        lower_bound: Optional[float],
        is_spec_decode: bool,
        query_start_loc: torch.Tensor,
        extend_seq_lens_cpu: Optional[list],
    ) -> bool:
        if lower_bound is None or is_spec_decode:
            return True
        return not sail_kda.pla_enabled()

    def _launch_fused(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        out_buf: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: Optional[torch.Tensor],
        scale: float,
        lower_bound: Optional[float],
        initial_state: torch.Tensor,
        final_state: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> None:
        sail_kda.prefill(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            out=out_buf,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            lower_bound=lower_bound,
            initial_state=initial_state,
            final_state=final_state,
            cu_seqlens=cu_seqlens,
        )

    def _launch_extend(
        self,
        q,
        k,
        v,
        g,
        beta,
        A_log,
        dt_bias,
        scale,
        lower_bound,
        *,
        ssm_states,
        cache_indices,
        query_start_loc,
        extend_seq_lens_cpu=None,
        req_pool_indices_cpu=None,
        forward_metadata=None,
    ):
        offsets = None
        if not is_in_breakable_cuda_graph() and not (
            q.is_cuda and torch.cuda.is_current_stream_capturing()
        ):
            tokens = q.shape[0] * q.shape[1]
            if forward_metadata is not None:
                offsets = forward_metadata.pla_prefill_host_offsets
            if offsets is None:
                offsets = pla_host_offsets(extend_seq_lens_cpu, query_start_loc, tokens)
                if forward_metadata is not None:
                    forward_metadata.pla_prefill_host_offsets = offsets
            if offsets is not None and (
                offsets[-1] != tokens
                or len(offsets) != query_start_loc.numel()
                or len(offsets) != cache_indices.numel() + 1
            ):
                offsets = None

        if offsets is not None and sail_kda.supports_prefill_host_offsets():
            use_indexed_state = False
            if (
                forward_metadata is not None
                and req_pool_indices_cpu is not None
                and req_pool_indices_cpu.device.type == "cpu"
                and ssm_states.is_contiguous()
                and cache_indices.dtype == torch.int32
                and cache_indices.is_contiguous()
                and sail_kda.supports_indexed_prefill()
            ):
                use_indexed_state = forward_metadata.pla_prefill_indexed_state_eligible
                if use_indexed_state is None:
                    slots = req_pool_indices_cpu.tolist()
                    use_indexed_state = (
                        len(set(slots)) == len(slots) == len(offsets) - 1
                        and min(slots, default=0) > 0
                        and all(end > start for start, end in zip(offsets, offsets[1:]))
                    )
                    forward_metadata.pla_prefill_indexed_state_eligible = (
                        use_indexed_state
                    )

            if use_indexed_state:
                state_kwargs = dict(state_pool=ssm_states, state_indices=cache_indices)
            else:
                initial_state = ssm_states[cache_indices]
                final_state = torch.empty_like(
                    initial_state, memory_format=torch.contiguous_format
                )
                state_kwargs = dict(
                    initial_state=initial_state, final_state=final_state
                )

            out_buf = torch.empty_like(v, memory_format=torch.contiguous_format)
            sail_kda.prefill(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                out=out_buf,
                A_log=A_log,
                dt_bias=dt_bias,
                scale=scale,
                lower_bound=lower_bound,
                cu_seqlens=query_start_loc,
                raw_cu_seqlens=offsets,
                **state_kwargs,
            )
            if not use_indexed_state:
                ssm_states[cache_indices] = final_state
            return out_buf

        return super()._launch_extend(
            q,
            k,
            v,
            g,
            beta,
            A_log,
            dt_bias,
            scale,
            lower_bound,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
        )
