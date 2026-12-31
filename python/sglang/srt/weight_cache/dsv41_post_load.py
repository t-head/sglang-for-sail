# SPDX-License-Identifier: Apache-2.0
"""Experimental DSV4.1/SAIL cache state, kept separate from IPC admission.

The caller owns the imported tensors and peer mappings. This module handles
only model-local state before the first request and Graph capture.
"""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import contextmanager
from contextvars import ContextVar
from typing import NamedTuple

import torch

_VERSION = 1
STATE_ENTRY = "__dsv41_sail_weight_cache_v1__"
PAYLOAD_PREFIX = "__dsv41_sail_weight_tensor__/"
_engram_restore = ContextVar("dsv41_sail_engram_restore", default=None)
_TENSOR_ATTRS = frozenset(
    {
        "_ppu_b64",
        "_projected_joint_q_b",
        "_v41f_o_weight",
        "_v41f_qkv_weights",
        "mega_wo_a",
        "mega_cos_sin_cache",
        "mega_shared_l1_weights",
        "mega_shared_l2_weights",
    }
)
_FLAG_TYPES = {
    "_mega_moe_mma_type": str,
    "_mega_moe_weights_built": bool,
    "_mxfp4_backend": str,
    "ape_converted": bool,
    "mega_wq_b_permuted": bool,
    "k_scale_float": (float, type(None)),
    "v_scale_float": (float, type(None)),
}


def _wo_a_recipe(value):
    if not (
        isinstance(value, (list, tuple))
        and len(value) == 3
        and all(type(item) is int and item > 0 for item in value)
    ):
        raise ValueError("Invalid MegaAttention WO-A scale recipe")
    return tuple(value)


def _valid_flag(name, value):
    allowed = _FLAG_TYPES[name]
    return (
        type(value) in allowed if isinstance(allowed, tuple) else type(value) is allowed
    )


def cache_layout_id(model_config, quant_method, parallel, execution, algorithm):
    """Return an opt-in layout identity; don't extend generic MXFP4 support."""
    from sglang.srt.environ import envs

    if not envs.SGLANG_EXPERIMENT_PPU_DSV41_TARGET_WEIGHT_CACHE.get():
        return ""
    from sglang.srt.arg_groups.engram_config import (
        EngramLookup,
        EngramPlacement,
        EngramReplication,
    )
    from sglang.srt.platforms import current_platform

    cfg = model_config.hf_config
    moe = execution.moe
    engram = execution.offload.engram_config
    if not (
        current_platform.is_sail
        and algorithm == "DSPARK"
        and cfg.model_type == "deepseek_v41"
        and quant_method == "mxfp4"
        and parallel.tp_size > 1
        and parallel.pp_size == 1
        and parallel.dp_size == 1
        and parallel.attn_cp_size == 1
        and parallel.attn_tp_size == 1
        and moe.moe_a2a_backend == "megamoe"
        and moe.init_expert_location == "trivial"
        and not moe.enable_eplb
        and moe.elastic_ep_backend is None
        and engram is not None
        and engram.placement == EngramPlacement.GPU
        and engram.replication == EngramReplication.NONE
        and engram.lookup == EngramLookup.PEER_READ
    ):
        raise ValueError(
            "Experimental DSV4.1 cache requires SAIL DSpark, MXFP4 MegaMoE "
            "with static placement, and GPU peer-read Engram"
        )
    layout = {
        "version": _VERSION,
        "model": cfg.to_dict(),
        "nnodes": parallel.nnodes,
        "ep_num_redundant_experts": moe.ep_num_redundant_experts,
        "ep_dispatch_algorithm": moe.ep_dispatch_algorithm,
        "env": {
            key: value
            for key, value in os.environ.items()
            if key.startswith(
                ("SGLANG_OPT_", "SGLANG_SAIL_", "SGLANG_DSV4_", "DG_", "FLASHMLA_")
            )
        },
    }
    return hashlib.sha256(
        json.dumps(layout, sort_keys=True, default=str).encode()
    ).hexdigest()


def named_tensor_schema(tensor, is_param):
    return [*_layout(tensor), bool(is_param)]


def packet_q_b_project():
    import deep_gemm

    return getattr(deep_gemm, "fp8_gemm_nt_q_b", None)


def _layout(tensor):
    return [list(tensor.shape), list(tensor.stride()), str(tensor.dtype)]


def _resolve(model, path):
    return model.get_submodule(path) if path else model


def _parameter(model, path):
    owner, _, attr = path.rpartition(".")
    return _resolve(model, owner).get_parameter(attr)


def _class_name(module):
    cls = type(module)
    return f"{cls.__module__}.{cls.__qualname__}"


def export_post_load_state(model, *, packet_project=None):
    """Return a schema and separate tensor payloads, never functions/pointers."""
    modules, payloads, flags = {}, {}, {}

    def encode(value):
        if isinstance(value, torch.Tensor):
            if value.device.type == "meta":
                raise ValueError("Cannot export meta-backed derived weight")
            key = str(len(payloads))
            payloads[key] = value.detach()
            return {"tensor": key, "layout": _layout(value)}
        if type(value) in (tuple, list):
            return {type(value).__name__: [encode(item) for item in value]}
        if value is None:
            return None
        # Target uses plain tuples; refuse unknown NamedTuple types rather than
        # restoring them as tuples and silently changing kernel dispatch.
        raise ValueError(f"Unsupported derived weight type: {type(value).__name__}")

    for name, module in model.named_modules():
        attrs = {}
        for attr in _TENSOR_ATTRS:
            value = getattr(module, attr, None)
            if value is not None:
                attrs[attr] = encode(value)
        for attr in _FLAG_TYPES:
            if hasattr(module, attr):
                v = getattr(module, attr)
                if not _valid_flag(attr, v):
                    raise ValueError(f"Unexpected {attr} type on {name}")
                attrs[attr] = v
        if hasattr(module, "mega_wo_a_recipe"):
            attrs["mega_wo_a_recipe"] = list(_wo_a_recipe(module.mega_wo_a_recipe))
        if getattr(module, "mega_q_b_project", None) is not None:
            if module.mega_q_b_project is not packet_project:
                raise ValueError(f"Unknown packet Q-B API on {name}")
            attrs["mega_q_b_project"] = True
        if attrs:
            modules[name] = {"class": _class_name(module), "attrs": attrs}

    for name, parameter in model.named_parameters(remove_duplicate=False):
        if hasattr(parameter, "format_ue8m0"):
            if type(parameter.format_ue8m0) is not bool:
                raise ValueError(f"Unexpected scale layout flag on {name}")
            flags[name] = parameter.format_ue8m0
    return {"version": _VERSION, "modules": modules, "scale_flags": flags}, payloads


def restore_post_load_state(model, manifest, payloads, *, packet_project=None):
    """Validate the declared state before binding it; never repack IPC weights."""
    if manifest["version"] != _VERSION:
        raise ValueError("Unsupported DSV4.1 post-load state version")
    consumed = set()
    updates = []

    def decode(node):
        if node is None:
            return None
        if set(node) == {"tensor", "layout"}:
            key = node["tensor"]
            tensor = payloads[key]
            if tensor.device.type == "meta" or _layout(tensor) != node["layout"]:
                raise ValueError(f"Invalid derived weight layout for {key}")
            consumed.add(key)
            return tensor
        if set(node) == {"tuple"}:
            return tuple(decode(item) for item in node["tuple"])
        if set(node) == {"list"}:
            return [decode(item) for item in node["list"]]
        raise ValueError("Unsupported derived weight descriptor")

    for name, entry in manifest["modules"].items():
        module = _resolve(model, name)
        if _class_name(module) != entry["class"]:
            raise ValueError(f"Module class mismatch for {name}")
        for attr, value in entry["attrs"].items():
            if attr in _TENSOR_ATTRS:
                value = decode(value)
            elif attr == "mega_wo_a_recipe":
                value = _wo_a_recipe(value)
            elif attr == "mega_q_b_project":
                if value is not True or not callable(packet_project):
                    raise ValueError(
                        "Packet Q-B API unavailable in the importing process"
                    )
                value = packet_project
            elif attr not in _FLAG_TYPES or not _valid_flag(attr, value):
                raise ValueError(f"Unexpected post-load attribute: {name}.{attr}")
            updates.append((module, attr, value))

    for name, value in manifest["scale_flags"].items():
        if type(value) is not bool:
            raise ValueError(f"Invalid scale layout flag for {name}")
        updates.append((_parameter(model, name), "format_ue8m0", value))
    if consumed != set(payloads):
        raise ValueError("Unexpected derived weight payloads")
    for owner, attr, value in updates:
        setattr(owner, attr, value)


def reconnect_local_references(model):
    """Repair process-local aliases after parameter replacement."""
    layers = getattr(getattr(model, "model", None), "layers", ())
    for i, layer in enumerate(layers):
        attn = getattr(layer, "self_attn", None)
        if attn is not None and hasattr(attn, "freqs_cis"):
            indexer = getattr(attn, "indexer", None)
            idx_compressor = getattr(indexer, "compressor", None)
            for module in (getattr(attn, "compressor", None), indexer, idx_compressor):
                if hasattr(module, "freqs_cis"):
                    module.freqs_cis = attn.freqs_cis
            if hasattr(idx_compressor, "fp4_cos"):
                idx_compressor.fp4_cos = attn.cos_cache[:, 0, 0, :]
                idx_compressor.fp4_sin = attn.sin_cache[:, 0, 0, :]
        mlp = getattr(layer, "mlp", None)
        gate = getattr(mlp, "gate", None)
        experts = getattr(mlp, "experts", None)
        if getattr(experts, "_mega_moe_weights_built", False):
            # PPU MXFP4 stores the transformed pairs in these parameters and
            # exposes them through non-registered aliases for the routed kernels.
            experts.mega_l1_weights = (
                experts.w13_weight.data,
                experts.w13_weight_scale.data,
            )
            experts.mega_l2_weights = (
                experts.w2_weight.data,
                experts.w2_weight_scale.data,
            )
        config = getattr(getattr(mlp, "topk", None), "topk_config", None)
        if gate is not None and config is not None:
            config.correction_bias = gate.e_score_correction_bias
            config._correction_bias_cache_key = None
            config._correction_bias_dtype_cache = None
        # Rebuild small local norm buffers and HcSubLayer bindings, not the
        # post-load routine that can overwrite a shared packet weight.
        if hasattr(layer, "refresh_mhc_norm_weight_cache"):
            layer.refresh_mhc_norm_weight_cache()
        if hasattr(layer, "bind_next"):
            layer.bind_next(layers[i + 1] if i + 1 < len(layers) else None)


def export_engram_shards(model, state_tensors):
    """Keep VMM-backed Engram allocations out of PyTorch storage IPC."""
    layers = {}
    for name, module in model.named_modules():
        if not hasattr(module, "_weight_cache_engram_layer_id"):
            continue
        peer = module.peer
        if peer is None or not peer.ready:
            raise ValueError("Experimental DSV4.1 cache requires GPU peer-read Engram")
        publication = publish_peer_shard(peer, row_start=module.row_start)
        layer_id = str(module._weight_cache_engram_layer_id)
        if layer_id in layers:
            raise ValueError("Duplicate Engram layer in cache owner")
        layers[layer_id] = {
            "shard": list(publication.shard),
            "fabric_handle": publication.fabric_handle,
        }
        for attr in ("weight", "scale"):
            state_tensors.pop(f"{name}.{attr}")
    if not layers:
        raise ValueError("No GPU peer-read Engram layers in cache owner")
    return layers


@contextmanager
def engram_restore_scope(local_shards, group, device_id):
    """Exchange owner handles across current client ranks before construction."""
    import torch.distributed as dist

    gathered = [None] * group.world_size
    dist.all_gather_object(gathered, local_shards, group=group.cpu_group)
    if any(set(shards) != set(local_shards) for shards in gathered):
        raise ValueError("Engram cache owners published different layers")
    factory = {}
    for key in local_shards:
        factory[int(key)] = [
            EngramPeerPublication(
                PeerShard(*shards[key]["shard"]), shards[key]["fabric_handle"]
            )
            for shards in gathered
        ]
    token = _engram_restore.set((factory, group.rank_in_group, device_id))
    try:
        yield
        if factory:
            raise ValueError("Engram cache publication has unused layers")
    finally:
        _engram_restore.reset(token)


def fetch_target_state(fetch, group):
    """All ranks must attach to their local owners before mapping peer shards."""
    import torch.distributed as dist

    error = None
    result = None
    try:
        result = fetch()
        if result is None or STATE_ENTRY not in result["entries"]:
            raise RuntimeError("Missing local DSpark Target weight cache state")
    except Exception as exc:
        error = exc
    ready = [None] * group.world_size
    dist.all_gather_object(ready, error is None, group=group.cpu_group)
    failed = [rank for rank, attached in enumerate(ready) if not attached]
    if failed:
        raise RuntimeError(
            f"DSpark Target weight cache failed on TP ranks {failed}"
        ) from error
    return result


def restore_engram_peer(peer_type, layer_id, rows, dim, group, *, mxfp4, row_start):
    """Use client-local VA mappings instead of allocating a second table."""
    context = _engram_restore.get()
    if context is None:
        return None
    factory, local_rank, device_id = context
    publications = factory.pop(layer_id)
    if publications[local_rank].shard[:2] != (row_start, rows):
        raise ValueError("Engram cache owner/shared row slice mismatch")
    peer = peer_type.from_weight_cache(
        rows,
        dim,
        group,
        mxfp4=mxfp4,
        device_id=device_id,
        publications=publications,
        local_rank=local_rank,
    )
    return peer


class PeerShard(NamedTuple):
    row_start: int
    rows: int
    alloc_bytes: int


class EngramPeerPublication(NamedTuple):
    shard: PeerShard
    fabric_handle: bytes


def publish_peer_shard(peer, *, row_start):
    """Export the owner's physical allocation, never its virtual address."""
    from sglang.srt.utils.cuda_vmm_utils import _get_cuda_driver, check_drv

    drv = _get_cuda_driver()
    handle_type = drv.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
    exported = check_drv(
        drv.cuMemExportToShareableHandle(peer.handle, handle_type, 0),
        "cuMemExportToShareableHandle(Engram weight cache)",
    )
    return EngramPeerPublication(
        PeerShard(row_start, peer.rows, peer.size), bytes(exported.data)
    )


def map_published_shards(publications, *, device_id):
    """Map one owner generation on the client GPU without a physical copy.

    The caller must match the cache identity on all ranks before invoking
    this. A failed import rolls back all mappings built by this call.
    """
    from sglang.srt.utils.cuda_vmm_utils import (
        VmmReservation,
        _get_cuda_driver,
        check_drv,
        get_allocation_granularity,
        import_peer_handle,
    )

    if not publications or any(
        p.shard.alloc_bytes <= 0 or not p.fabric_handle for p in publications
    ):
        raise ValueError("Incomplete Engram owner publication")
    drv = _get_cuda_driver()
    mappings = []
    try:
        for rank, pub in enumerate(publications):
            handle = import_peer_handle(
                pub.fabric_handle, None, use_fabric=True, peer_rank=rank
            )
            try:
                prop = check_drv(
                    drv.cuMemGetAllocationPropertiesFromHandle(handle),
                    "cuMemGetAllocationPropertiesFromHandle(Engram weight cache)",
                )
                granularity = get_allocation_granularity(prop)
                size = pub.shard.alloc_bytes
                if granularity <= 0 or size % granularity:
                    raise ValueError(
                        "Engram allocation size is not aligned to the imported handle"
                    )
                mapping = VmmReservation(size, prop, device_id, alignment=granularity)
                mappings.append(mapping)
                mapping.map_existing(0, size, handle)
            finally:
                # Mapping holds a reference after the transient handle is released.
                check_drv(drv.cuMemRelease(handle), "cuMemRelease(Engram weight cache)")
    except BaseException as error:
        for mapping in reversed(mappings):
            try:
                mapping.close()
            except Exception as cleanup_error:
                error.add_note(f"Engram mapping rollback failed: {cleanup_error}")
        raise
    return mappings


def bind_peer_shard_views(
    peer, shards, mapped_bases, *, local_rank, scale_bytes_per_row
):
    """Bind the native lookup to mappings owned by the current process.

    The caller has to import each allocation, including the local one; owner
    virtual addresses are never valid inputs. Handles are not stored here.
    """
    if peer.ready:
        raise ValueError("Cannot rebind an active Engram peer lookup")
    if not shards or not (
        len(shards) == len(mapped_bases) and 0 <= local_rank < len(shards)
    ):
        raise ValueError("Incomplete Engram shard mapping")
    if scale_bytes_per_row <= 0:
        raise ValueError("Invalid Engram scale layout")
    local = shards[local_rank]
    if (peer.rows, peer.size) != (local.rows, local.alloc_bytes):
        raise ValueError("Local Engram shard mismatch")
    if mapped_bases[local_rank] != peer.base:
        raise ValueError("Engram local views are not backed by the mapped allocation")
    next_row = 0
    intervals = []
    for shard, base in zip(shards, mapped_bases):
        needed = shard.rows * (peer.row_bytes + scale_bytes_per_row)
        if (
            shard.row_start != next_row
            or shard.rows <= 0
            or needed > shard.alloc_bytes
            or base <= 0
            or base % 16
        ):
            raise ValueError("Invalid Engram shard layout")
        next_row += shard.rows
        intervals.append((base, base + shard.alloc_bytes))
    ordered = sorted(intervals)
    if any(right[0] < left[1] for left, right in zip(ordered, ordered[1:])):
        raise ValueError("Engram mappings overlap")

    peer._set_shards([(s.row_start, s.rows) for s in shards], list(mapped_bases))
