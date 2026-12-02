# SPDX-License-Identifier: Apache-2.0
"""Optional PLA fused convolution/GDN adapter. All eligibility checks are Host-only."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.utils import is_sail
from sglang.srt.utils.common import rank0_log


@dataclass
class GdnFusedBuffers:
    batch: int
    steps: int
    heads: int
    value_heads: int
    readers: torch.Tensor
    query_start_loc: torch.Tensor
    outputs: dict[int, torch.Tensor]
    capture_warmup_slots: Optional[torch.Tensor] = None


class PLAGdnFusedKernel:
    """One initialization probe, then one PLA call or an untouched fallback.

    PLA owns tile/resource selection. This adapter only checks semantics/layout;
    there are no model, TP, batch or measured-case routing rules.
    """

    def __init__(self):
        self.api = None
        self.forward_out = None
        master = envs.SGLANG_SAIL_PLA_CUDA.get()
        enabled = envs.SGLANG_SAIL_GDN_FUSED_CUDA.get()
        if is_sail() and master and enabled:
            try:
                from pla.decode import gdn

                if (getattr(gdn, "GDN_FUSED_API_VERSION", None) == 1
                        and callable(getattr(gdn, "gdn_fused_forward_out", None))
                        and callable(getattr(gdn, "gdn_fused_is_available", None))
                        and gdn.gdn_fused_is_available()):
                    self.api = gdn
                    self.forward_out = gdn.gdn_fused_forward_out
            except (ImportError, AttributeError):
                # Old PLA wheels are valid: keep the existing backend unchanged.
                pass
        if is_sail():
            rank0_log(
                f"GDN PLA fused: master={master}, enabled={enabled}, "
                f"available={self.available}, api={1 if self.available else None}"
            )

    @property
    def available(self) -> bool:
        return self.forward_out is not None

    @staticmethod
    def host_steps(forward_batch, metadata, pool, topk: int) -> Optional[int]:
        """Classify the layout from existing Host metadata; never inspect GPU values.

        Declaring fixed rows to PLA is a promise. Real ragged layouts, tree
        links, tracking, MIS, ReplaySSM and split/TBO ranges stay on the old path.
        GPU values contradicting this promise retain PLA's runtime guard/trap.
        """
        if (getattr(forward_batch, "multi_item_delimiter_indices", None) is not None
                or getattr(forward_batch, "tbo_parent_token_range", None) is not None
                or getattr(forward_batch, "mamba_track_mask", None) is not None
                or metadata.has_mamba_track_mask
                or getattr(metadata, "replayssm_write_pos", None) is not None
                or getattr(pool, "enable_linear_replayssm", False)
                or getattr(pool, "enable_linear_replayssm_spec", False)
                or any(getattr(metadata, name, None) is not None for name in
                       ("retrieve_parent_token", "retrieve_next_token", "retrieve_next_sibling"))):
            return None
        mode = forward_batch.logical_forward_mode
        if mode.is_decode():
            steps = 1
        elif mode.is_target_verify():
            spec = forward_batch.spec_info
            if (topk > 1 or spec is None
                    or getattr(spec, "ragged_verify_layout", None) is not None
                    or any(getattr(spec, name, None) is not None for name in
                           ("retrieve_parent_token", "retrieve_next_token", "retrieve_next_sibling"))):
                return None
            steps = spec.draft_token_num
            if steps not in (3, 4, 5):
                return None
        else:
            return None
        batch = forward_batch.batch_size
        if (batch <= 0 or metadata.query_start_loc is None
                or metadata.query_start_loc.numel() != batch + 1
                or forward_batch.input_ids.numel() != batch * steps):
            return None
        return steps

    @staticmethod
    def pool_geometry(pool, steps):
        """Only the already allocated dense FP32/BF16 pool is usable in v1."""
        cache = pool.mamba_cache
        state, conv = cache.temporal, cache.conv[0]
        if (state.dim() != 5 or state.shape[-2:] != (128, 128)
                or state.dtype != torch.float32 or not state.is_contiguous()
                or conv.dim() != 4 or conv.shape[-1] != 3
                or conv.dtype != torch.bfloat16 or not conv.is_contiguous()
                or state.device.type != "cuda" or conv.device != state.device
                or conv.shape[:2] != state.shape[:2]):
            return None
        hv, channels = state.shape[-3], conv.shape[-2]
        h = (channels - hv * 128) // 256
        if h <= 0 or hv % h or channels != (2 * h + hv) * 128:
            return None
        if steps != 1:
            snapshots = getattr(cache, "intermediate_ssm", None)
            window_list = getattr(cache, "intermediate_conv_window", None)
            if snapshots is None or not window_list:
                return None
            windows = window_list[0]
            if (snapshots.dim() != 6 or snapshots.dtype != torch.float32
                    or snapshots.shape[:2] != state.shape[:2]
                    or snapshots.shape[2] < steps or snapshots.shape[2] > 255
                    or snapshots.shape[3:] != state.shape[2:]
                    or not snapshots.is_contiguous() or snapshots.device != state.device
                    or windows.shape != (*snapshots.shape[:3], channels, 3)
                    or windows.dtype != torch.bfloat16 or not windows.is_contiguous()
                    or windows.device != state.device):
                # In particular, do not reinterpret upstream's overlapping,
                # deduplicated conv-window view as a dense snapshot buffer.
                return None
        return h, hv, state.device

    def allocate_readers(self, pool, max_physical_batch):
        geometry = self.pool_geometry(pool, 1)
        if not self.available or geometry is None:
            return None
        h, _, device = geometry
        # 64 covers Decode; Verify uses 32. Allocated outside capture.
        return torch.empty(max_physical_batch * h * 64, dtype=torch.int32, device=device)

    def prepare_buffers(self, pool, batch, steps, readers=None):
        geometry = self.pool_geometry(pool, steps)
        if not self.available or geometry is None:
            return None
        h, hv, device = geometry
        if readers is None:
            readers = self.allocate_readers(pool, batch)
        # Fused uses physical token rows. Upstream replay may compact padding
        # offsets; its -1 slots still describe the same padding. This independent
        # fixed table lets the frozen kernel zero padded output slices, without
        # modifying the old path's query_start_loc or copying QKV/gates/state.
        query_start_loc = torch.arange(0, batch * steps + 1, steps,
                                       dtype=torch.int32, device=device)
        outputs = {layer_id: torch.empty((1, batch * steps, hv, 128),
                                        dtype=torch.bfloat16, device=device)
                   for layer_id in pool.mamba_layer_ids}
        return GdnFusedBuffers(batch, steps, h, hv, readers, query_start_loc, outputs)

    def forward(self, *, buffers, layer, mixed_qkv, a, b, conv_state, ssm_state,
                slots, verify_rows=None, ssm_snapshots=None, conv_windows=None):
        if not self.available or buffers is None or not isinstance(mixed_qkv, torch.Tensor):
            return None
        out = buffers.outputs.get(layer.layer_id)
        if (out is None or mixed_qkv.shape != (buffers.batch * buffers.steps,
                                             (2 * buffers.heads + buffers.value_heads) * 128)
                or layer.num_q_heads != buffers.heads or layer.num_k_heads != buffers.heads
                or layer.num_v_heads != buffers.value_heads
                or (layer.head_q_dim, layer.head_k_dim, layer.head_v_dim) != (128, 128, 128)):
            return None
        api = self.api
        # Capture preparation may run warmups with repeated reserved slot 0.
        # Skip only those *executed* fused warmups using private padding slots.
        # Actual capture records the ORIGINAL metadata pointer (capture does
        # not execute kernels); replay prep refreshes it through the old path.
        # No shared metadata mutation and no per-replay copy node are needed.
        if buffers.capture_warmup_slots is not None and not torch.cuda.is_current_stream_capturing():
            slots = buffers.capture_warmup_slots
        # No catch/retry: after any attempted launch a runtime error must escape.
        result = self.forward_out(
            mode=api.GdnMode.Decode if buffers.steps == 1 else api.GdnMode.Verify,
            steps=buffers.steps, projection_layout=api.GdnProjectionLayout.PackedQkv,
            token_layout=api.GdnTokenLayout.FixedPhysicalRows,
            qkv=mixed_qkv, a=a, b=b, A_log=layer.A_log, dt_bias=layer.dt_bias,
            conv_weight=layer.conv_weights, conv_bias=layer.bias, activation=layer.activation,
            conv_state=conv_state, ssm_state=ssm_state, cu_seqlens=buffers.query_start_loc,
            slots=slots, verify_rows=verify_rows, ssm_snapshots=ssm_snapshots,
            conv_windows=conv_windows, out=out, conv_readers=buffers.readers,
        )
        if result == api.GdnFusedLaunchResult.Unsupported:
            return None
        if result != api.GdnFusedLaunchResult.Launched:
            raise RuntimeError(f"Unexpected PLA GDN fused result: {result}")
        return out
