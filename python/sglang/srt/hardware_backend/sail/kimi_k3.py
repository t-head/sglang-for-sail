# SPDX-License-Identifier: Apache-2.0
"""Kimi K3 PPU adapters for CP, MegaMoE and DFlash selector sampling."""

from __future__ import annotations

import logging
from itertools import accumulate
from typing import NamedTuple

import torch

from sglang.srt.environ import envs
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import (
    get_buffer,
    get_disagg,
    get_exec,
    get_forward,
    get_parallel,
    get_spec,
)

logger = logging.getLogger(__name__)


def _can_gather_last(batch) -> bool:
    from sglang.srt.layers.cp.interleave import InterleaveContextParallelMetadata

    meta = batch.attn_cp_metadata
    lengths = batch.extend_seq_lens_cpu
    return (
        batch.forward_mode == ForwardMode.EXTEND
        and batch._original_forward_mode != ForwardMode.IDLE
        and not batch.return_logprob
        and not batch.capture_hidden_mode.is_full()
        and batch.token_indices_to_pool is None
        and batch.multi_item_delimiter_indices is None
        # MegaMoE can set attn_tp_sequence_sharded even for a pure CP split.
        and get_parallel().attn_tp_size == 1
        and not get_forward().sp_active
        and isinstance(meta, InterleaveContextParallelMetadata)
        and meta.gather_index is None
        and meta.local_index is None
        and meta.graph_num_tokens is None
        and lengths is not None
        and len(lengths) == meta.bs > 0
        and min(lengths) > 0
        and sum(lengths) == meta.total_seq_lens
    )


def _gather_last(x, lengths, group):
    # Global row g belongs to rank g % size, at local row g // size.
    # Each output row has one writer, including on uneven CP splits.
    out = x.new_zeros((len(lengths), *x.shape[1:]))
    for dst, end in enumerate(accumulate(lengths)):
        src, owner = divmod(end - 1, group.world_size)
        if owner == group.rank_in_group:
            out[dst].copy_(x[src])
    return group.all_reduce(out)


def postprocess_cp_output(model, hidden_states, forward_batch, *, input_ids):
    """Called by the eager CP runner only when no auxiliary states are requested."""
    from sglang.srt.layers.cp.utils import cp_gather_after_forward
    from sglang.srt.layers.logits_processor import LogitsMetadata

    if not _can_gather_last(forward_batch):
        hidden_states = cp_gather_after_forward(
            hidden_states, forward_batch, torch.cuda.current_stream()
        )
        return model.logits_processor(
            input_ids, hidden_states, model.lm_head, forward_batch
        )

    lengths = forward_batch.extend_seq_lens_cpu
    hidden_states = _gather_last(hidden_states, lengths, get_parallel().attn_cp_group)
    # The processor indexes cumsum(lengths) - 1. Only its private metadata
    # describes one row per request. KV and scheduler metadata stay unchanged.
    metadata = LogitsMetadata.from_forward_batch(forward_batch)
    metadata.extend_seq_lens = torch.ones_like(metadata.extend_seq_lens)
    metadata.extend_seq_lens_cpu = [1] * len(lengths)
    return model.logits_processor(input_ids, hidden_states, model.lm_head, metadata)


# UltraEP parameters used by the CP16 prefill benchmark.
_REPLICAS_PER_RANK = 16
_MIN_TOKENS_PER_RANK = 512


def _import_ultra_ep_ppu():
    try:
        from ultra_ep import ppu
    except ImportError as exc:
        raise RuntimeError(
            "SGLANG_SAIL_ULTRA_EP_PPU=1 requires the optional `ultra_ep` "
            "package (`ultra_ep.ppu`) to be installed in this runtime image."
        ) from exc
    return ppu


def register_weights(experts) -> None:
    """Put each layer's masters in symmetric memory and share one replica pool."""
    ppu = _import_ultra_ep_ppu()

    moe = get_exec().moe
    spec_algorithm = get_spec().speculative_algorithm
    # A PD prefill target may build KV for the dense DFlash draft.
    pd_dflash_target = (
        get_disagg().disaggregation_mode == "prefill" and spec_algorithm == "DFLASH"
    )
    if (
        experts.moe_runner_config.activation != "situ"
        or moe.enable_eplb
        or moe.enable_eplb_async
        or moe.ep_dispatch_algorithm is not None
        or moe.ep_num_redundant_experts
        or moe.init_expert_location != "trivial"
        or moe.expert_distribution_recorder_mode is not None
        or get_exec().overlap.enable_two_batch_overlap
        or (spec_algorithm is not None and not pd_dflash_target)
        or getattr(experts, "num_fused_shared_experts", 0)
    ):
        raise ValueError(
            "PPU UltraEP prefill requires SiTU MegaMoE with ordinary contiguous "
            "expert ownership, separate shared experts and either no speculative "
            "draft or PD-prefill DFLASH with a dense draft"
        )

    group = get_parallel().moe_ep_group.device_group
    local_masters = int(experts.num_local_experts)
    replicas = _REPLICAS_PER_RANK
    if group.size() <= 1:
        raise ValueError("PPU UltraEP requires multiple EP ranks")
    if local_masters * group.size() != experts.num_experts:
        raise ValueError(
            "PPU UltraEP requires the same master expert count on every rank"
        )

    managers = get_buffer("ppu_mega_moe.ultra_ep_managers", dict)
    manager = managers.get(id(group))
    if manager is None:
        manager = ppu.Manager(
            group=group,
            num_local_master_experts=local_masters,
            num_local_redundant_experts=replicas,
        )
        manager._sglang_ep_size = int(group.size())
        managers[id(group)] = manager
        if group.rank() == 0:
            logger.info(
                "PPU UltraEP enabled for MegaMoE prefill: "
                "EP%d, %d masters and %d replicas per rank",
                group.size(),
                local_masters,
                replicas,
            )
    elif (
        manager.num_local_master_experts != local_masters
        or manager.num_local_redundant_experts != replicas
    ):
        raise ValueError("PPU UltraEP expert geometry must match across layers")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    alloc = ppu.allocate_symmetric_expert_tensors(
        group, (*experts.mega_l1_weights, *experts.mega_l2_weights), 0
    )
    w1, s1, w2, s2 = alloc.tensors
    experts.w13_weight.data, experts.w13_weight_scale.data = w1, s1
    experts.w2_weight.data, experts.w2_weight_scale.data = w2, s2
    experts.mega_l1_weights = (w1, s1)
    experts.mega_l2_weights = (w2, s2)
    manager.register_physical_weight_pool(
        experts.layer_id,
        ppu.PhysicalWeightPool(
            w1=w1,
            w1_scale=s1,
            w1_peer_base_ptrs=alloc.peer_base_ptrs,
            w2=w2,
            w2_scale=s2,
            w2_peer_base_ptrs=alloc.peer_base_ptrs,
            keepalive=(alloc.backing,),
        ),
    )

    replica = manager.replica_weight_pool()
    if replica is None:
        replica_alloc = ppu.allocate_local_expert_tensors(alloc.tensors, replicas)
        r1, rs1, r2, rs2 = replica_alloc.tensors
        manager.register_replica_weight_pool(
            ppu.ReplicaWeightPool(
                w1=r1,
                w1_scale=rs1,
                w2=r2,
                w2_scale=rs2,
                keepalive=(replica_alloc.backing,),
            )
        )
    else:
        replica_tensors = (replica.w1, replica.w1_scale, replica.w2, replica.w2_scale)
        for weight, template in zip(replica_tensors, alloc.tensors):
            if (
                weight.shape[1:] != template.shape[1:]
                or weight.stride() != template.stride()
                or weight.dtype != template.dtype
                or weight.device != template.device
            ):
                raise ValueError(
                    "PPU UltraEP layers must share the replica weight layout"
                )
    experts._ppu_mega_ultra_ep = manager


class _Placement(NamedTuple):
    ids: torch.Tensor
    buffer: object
    weights: dict
    ready: object


def _use_ultra_ep(batch, ep_size: int) -> bool:
    # Use a rank-invariant count. A local threshold could strand another
    # rank in the placement collective on a non-divisible CP split.
    if batch is None:
        return False
    if get_parallel().attn_dp_size == 1:
        # No DP synchronization means is_extend_in_batch may not be published.
        if batch.forward_mode != ForwardMode.EXTEND:
            return False
        tokens = batch.extend_num_tokens
    else:
        # Idle ranks join when a peer is prefilling. Never use a local count.
        if not batch.is_extend_in_batch or not batch.global_num_tokens_cpu:
            return False
        tokens = sum(batch.global_num_tokens_cpu)
    return tokens is not None and tokens >= ep_size * _MIN_TOKENS_PER_RANK


def prepare_prefill(experts, logical_ids, get_buffer_for_experts):
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
        is_in_breakable_cuda_graph,
    )

    manager = experts._ppu_mega_ultra_ep
    forward = get_forward()
    if (
        torch.cuda.is_current_stream_capturing()
        or is_in_breakable_cuda_graph()
        or not _use_ultra_ep(forward.forward_batch, manager._sglang_ep_size)
    ):
        return None

    buffer = get_buffer_for_experts(manager.num_global_physical_experts)
    replica = manager.replica_weight_pool()
    weights = {
        "l1_weights_replicas": (replica.w1, replica.w1_scale),
        "l2_weights_replicas": (replica.w2, replica.w2_scale),
    }
    # reroute may modify the input. Empty ranks also join both collectives.
    ids = logical_ids.to(dtype=torch.int64, copy=True).contiguous()
    manager.update_placement(experts.layer_id, ids)
    ready = manager.weight_sync(experts.layer_id, async_finish=True)
    try:
        routed = manager.reroute(experts.layer_id, ids)
        return _Placement(routed.contiguous(), buffer, weights, ready)
    except Exception:
        ready.current_stream_wait()
        raise


class SailDFlashVerify:
    """Sample unmodified TP8 vocabulary shards without materializing dense q."""

    def __init__(self, group, vocab_size):
        from sglang.kernels.ops.speculative.ppu_dflash_sampling import (
            Tier2NoSyncWorkspace,
        )

        self.group = group
        self.vocab_size = vocab_size
        self.workspace = Tier2NoSyncWorkspace()

    @classmethod
    def create(cls, processor, lm_head, group):
        # Restrict the initial port to a complete, evenly sharded vocabulary.
        # All ranks must agree before enabling deferred gather or a collective.
        if (
            processor is None
            or (
                envs.SGLANG_OPT_DFLASH_DEFER_PLAIN_GATHER.is_set()
                and not envs.SGLANG_OPT_DFLASH_DEFER_PLAIN_GATHER.get()
            )
            or group.world_size != 8
            or processor.final_logit_softcapping
            or processor.valid_vocab_limit != processor.vocab_size
            or getattr(lm_head, "org_vocab_size", None) != processor.vocab_size
            or getattr(lm_head, "num_embeddings_per_partition", 0) * group.world_size
            != processor.vocab_size
            or not processor.do_tensor_parallel_all_gather
            or processor.use_attn_tp_group
            or processor.do_tensor_parallel_all_gather_dp_attn
        ):
            return None
        processor.defer_plain_gather = True
        return cls(group, processor.vocab_size)

    def eligible(self, batch, output, candidates, sample):
        info = batch.sampling_info
        facts = info.facts
        # With a mixed bounded/unbounded batch max_top_k is unknown. The
        # radix path only implements full-vocab top-p, not 64 < k < vocab.
        if (
            batch.return_logprob
            or facts.all_greedy
            or facts.edits_logits
            or facts.seeded
            or facts.need_min_p
            or not (facts.need_top_p or facts.need_top_k)
            or (facts.need_top_k and not (0 < (facts.max_top_k or 0) <= 64))
            or info.sampling_mask_batch_indices is not None
            or info.sampling_support_logprobs_capture_indices is not None
        ):
            return False

        logits = output.next_token_logits
        layout = output.next_token_logits_layout
        bs, block = candidates.shape
        ids, q = sample
        width = self.vocab_size // self.group.world_size
        return (
            layout.group == "tp"
            and not layout.softcap
            and layout.vocab is not None
            and layout.vocab.vocab_size == self.vocab_size
            and layout.vocab.start == self.group.rank_in_group * width
            and layout.vocab.valid == width
            and logits.is_cuda
            and logits.dtype in (torch.bfloat16, torch.float16)
            and logits.is_contiguous()
            and logits.shape == (bs * block, width)
            and bs > 0
            and 2 <= block <= 8
            and ids.ndim == 3
            and ids.shape[:2] == (bs, block - 1)
            and 1 <= ids.shape[2] <= 256
            and q.shape == ids.shape
        )

    def accept(
        self, *, logits, sampling_info, candidates, sample, prefix_lens, outputs
    ):
        from sglang.kernels.ops.speculative.ppu_dflash_sampling import (
            tp_certified_topk_selector_accept_nosync,
        )
        from sglang.srt.sampling.verify_accept import BlockAccept

        ids, q = sample
        correct, lengths, bonus, tokens, new_lengths = outputs
        tp_certified_topk_selector_accept_nosync(
            local_logits=logits,
            vocab_start=self.group.rank_in_group * logits.shape[1],
            valid_columns=logits.shape[1],
            vocab_size=self.vocab_size,
            group=self.group,
            candidates=candidates,
            candidate_ids=ids,
            q_rows=q,
            sampling_info=sampling_info,
            workspace=self.workspace,
            prefix_lens=prefix_lens,
            accept_len_out=correct,
            commit_lens_out=lengths,
            bonus_out=bonus,
            out_tokens_out=tokens,
            new_seq_lens_out=new_lengths,
        )
        return BlockAccept(
            num_correct_drafts=correct,
            bonus_tokens=bonus,
            accept_lens=lengths,
            tokens=tokens,
            new_seq_lens=new_lengths,
            cap_trim_lens=torch.zeros_like(correct),
        )
