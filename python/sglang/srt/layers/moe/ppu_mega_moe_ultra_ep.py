"""Online UltraEP placement for the direct PPU SiTU MegaMoE prefill path."""

from __future__ import annotations

import logging
from typing import Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import (
    get_buffer,
    get_disagg,
    get_exec,
    get_flags,
    get_parallel,
    get_spec,
)

logger = logging.getLogger(__name__)


def _import_ultra_ep_ppu():
    try:
        from ultra_ep import ppu
    except ImportError as exc:
        raise RuntimeError(
            "SGLANG_SAIL_ULTRA_EP_PPU=1 requires the optional `ultra_ep` "
            "package (`ultra_ep.ppu`) to be installed in this runtime image."
        ) from exc
    return ppu


def register_weights(experts, *, activation: str) -> None:
    """Put each layer's masters in symmetric memory and share one replica pool."""
    ppu = _import_ultra_ep_ppu()

    moe = get_exec().moe
    spec_algorithm = get_spec().speculative_algorithm
    # PD prefill only uses DFlash to materialize prompt KV from target hiddens.
    # Its dense draft never registers experts. Reject any MoE draft build here:
    # target and draft layers must not share this manager / replica pool.
    pd_dflash_target = (
        get_disagg().disaggregation_mode == "prefill"
        and spec_algorithm == "DFLASH"
        and not get_flags().moe.in_speculative_scope
    )
    if (
        activation != "situ"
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
    replicas = int(envs.SGLANG_SAIL_ULTRA_EP_PPU_REDUNDANT_PER_RANK.get())
    if replicas <= 0 or group.size() <= 1:
        raise ValueError("PPU UltraEP requires positive replicas and multiple EP ranks")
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


_PREFILL_GLOBAL_TOKENS: Optional[int] = None


def set_prefill_global_tokens(global_tokens: Optional[int]) -> None:
    """Record the rank-invariant global prefill token count for the active step."""
    global _PREFILL_GLOBAL_TOKENS
    _PREFILL_GLOBAL_TOKENS = None if global_tokens is None else int(global_tokens)


def get_prefill_global_tokens() -> Optional[int]:
    return _PREFILL_GLOBAL_TOKENS


def _ultra_ep_min_tokens_per_rank() -> int:
    return max(0, int(envs.SGLANG_SAIL_ULTRA_EP_PPU_MIN_TOKENS_PER_RANK.get()))


def should_use_ultra_ep_for_prefill(
    manager,
    num_tokens_per_rank: int,
    *,
    global_tokens: Optional[int] = None,
) -> bool:
    """Gate online UltraEP solve/pull using a rank-invariant token count.

    On short extends (e.g. <= 4K across EP16 -> 256 tokens/rank), almost half
    of layers pull zero replicas yet the cross-node routing_generation_barrier
    and single-CTA placement_solve add ~51 ms critical-path latency. When
    bypassed, MegaMoE uses logical expert IDs [0..E-1] and permanent master
    weights only (zero replica pointers).

    Lockstep safety: all EP ranks MUST reach the exact same decision so
    collective placement/weight_sync barriers never diverge — even when CP
    shards differ by 1 token (`total % cp != 0`) or a DP rank has 0 tokens.
    """
    min_tokens = _ultra_ep_min_tokens_per_rank()
    if min_tokens <= 0:
        return True
    parallel = get_parallel()
    moe_ep_group = getattr(parallel, "moe_ep_group", None)
    dev_group = getattr(moe_ep_group, "device_group", None)
    group_size = (
        dev_group.size()
        if dev_group is not None and callable(getattr(dev_group, "size", None))
        else 0
    )
    ep_size = max(
        1,
        int(
            getattr(manager, "_sglang_ep_size", 0)
            or getattr(manager, "ep_size", 0)
            or group_size
            or getattr(parallel, "moe_ep_size", 1)
            or 1
        ),
    )

    resolved_global = (
        int(global_tokens) if global_tokens is not None else _PREFILL_GLOBAL_TOKENS
    )
    if resolved_global is None:
        from sglang.srt.layers.dp_attention import get_dp_global_num_tokens

        dp_counts = get_dp_global_num_tokens()
        if dp_counts:
            resolved_global = int(sum(dp_counts))

    if resolved_global is not None:
        threshold = min_tokens * ep_size
        if resolved_global < threshold:
            if manager.rank == 0 and not getattr(
                manager, "_sglang_prefill_bypass_logged", False
            ):
                logger.info(
                    "PPU UltraEP bypassed for short prefill extend: "
                    "global_tokens=%d < ep_size(%d) * "
                    "SGLANG_SAIL_ULTRA_EP_PPU_MIN_TOKENS_PER_RANK(%d) "
                    "(using static master experts, zero replica pull).",
                    resolved_global,
                    ep_size,
                    min_tokens,
                )
                manager._sglang_prefill_bypass_logged = True
            return False
        return True

    # Fallback when no global count is available: only bypass when shards are
    # guaranteed uniform across all EP ranks (single-DP, non-CP, non-SP).
    from sglang.srt.layers.attention.dsa.utils import is_dsa_enable_prefill_cp
    from sglang.srt.runtime_context import get_forward

    dp_size = max(
        int(getattr(parallel, "attn_dp_size", 1) or 1),
        int(getattr(parallel, "dp_size", 1) or 1),
    )
    if (
        (getattr(parallel, "enable_dp_attention", False) and dp_size > 1)
        or is_dsa_enable_prefill_cp()
        or bool(getattr(get_forward(), "sp_active", False))
    ):
        return True
    if num_tokens_per_rank < min_tokens:
        if manager.rank == 0 and not getattr(
            manager, "_sglang_prefill_bypass_logged", False
        ):
            logger.info(
                "PPU UltraEP bypassed for short prefill extend: "
                "local_tokens=%d < SGLANG_SAIL_ULTRA_EP_PPU_MIN_TOKENS_PER_RANK=%d "
                "(using static master experts, zero replica pull).",
                num_tokens_per_rank,
                min_tokens,
            )
            manager._sglang_prefill_bypass_logged = True
        return False
    return True


def prepare_prefill(experts, logical_ids: torch.Tensor):
    """Solve placement and start the replica pull before dispatch preparation."""
    manager = experts._ppu_mega_ultra_ep
    layer_id = experts.layer_id
    manager.update_placement(layer_id, logical_ids)
    event = manager.weight_sync(layer_id, async_finish=True)
    routed_ids = manager.reroute(layer_id, logical_ids)
    if manager.rank == 0 and not getattr(manager, "_sglang_prefill_routed", False):
        logger.info(
            "PPU UltraEP routed its first MegaMoE prefill batch: "
            "%d local tokens, %d physical experts",
            routed_ids.shape[0],
            manager.num_global_physical_experts,
        )
        manager._sglang_prefill_routed = True
    return routed_ids, event
