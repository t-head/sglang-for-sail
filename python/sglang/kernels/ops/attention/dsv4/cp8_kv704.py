"""CP8 interleave. All ranks must use the same flag, model and batch metadata."""

from contextlib import contextmanager, nullcontext

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.srt.layers.cp.interleave import (
    InterleaveContextParallelMetadata,
    attn_cp_interleave_gather,
)
from sglang.srt.layers.cp.utils import (
    InterleaveCPStrategy,
    cp_materialize_global_token_order,
    get_cp_strategy,
)

from .kv_layout import KVLayout
from .norm_rope import fused_k_norm_rope_flashmla
from .utils import make_name

_PHYSICAL = {4000: 504, 16000: 2000, 19968: 2496, 4096: 512}


@cache_once
def _module():
    # Full-chunk norm always uses the V41 warp kernel. A 500/512/2000-row
    # local batch would otherwise select the small-batch CTA reduction.
    args = make_cpp_args(
        torch.bfloat16,
        512,
        64,
        256,
        KVLayout.V41_NEW.cpp_name,
        is_arch_support_pdl(),
        True,
    )
    return load_jit(
        make_name("cp8_kv704"),
        *args,
        cuda_files=["deepseek_v4/main_norm_rope.cuh", "deepseek_v4/cp8_kv704.cuh"],
        cuda_wrappers=[
            ("forward", f"FusedKNormRopeFlashMLAKernel<{args}>::forward"),
            ("scatter", "cp8_kv704_scatter_forward"),
        ],
    )


def _rows(meta, pool, parallel):
    # Decide the collective format from global state only. A rank-local
    # tensor contract failure below must never silently switch collective.
    if not (
        parallel.attn_cp_size == 8
        and parallel.attn_dp_size == parallel.attn_tp_size == 1
        and parallel.tp_size == parallel.moe_ep_size == 8
        and isinstance(meta, InterleaveContextParallelMetadata)
        and meta.bs == 1
        and meta.gather_index is None
        and meta.local_index is None
        and isinstance(get_cp_strategy(), InterleaveCPStrategy)
        and pool.kv_layout is KVLayout.V41_NEW
        and pool.swa_page_size == 256
        and not pool.uniform_fp8
        and pool.request_window is None
    ):
        return 0
    rows = int(meta.total_seq_lens)
    physical = _PHYSICAL.get(rows)
    actual = meta.per_rank_actual_token
    logical = meta.per_rank_logical_token or actual
    if physical and actual == [physical] * 8 and logical == [rows // 8] * 8:
        return rows
    return 0


@cache_once
def _local_slots(device, n):
    return torch.arange(n, device=device, dtype=torch.int32)


def _buffer(x, n):
    return x.new_empty(((n + 255) // 256, 256 * 528), dtype=torch.uint8)


@contextmanager
def _cohort(device, layer_id, rows, phase):
    # Only for the diagnostic wave. Each local-only phase ends with a fixed
    # size vote. No CP rank can continue after a peer reports a mismatch.
    error = None
    try:
        yield
    except Exception as exc:
        error = exc
    state = torch.tensor(
        [[layer_id, rows, phase, int(error is None)]], dtype=torch.int32, device=device
    )
    votes = attn_cp_interleave_gather(state).tolist()
    if votes != [[layer_id, rows, phase, 1]] * 8:
        raise RuntimeError(
            f"CP8_KV704 rank disagreement or failure, votes={votes}"
        ) from error


def _reference(whole, weight, eps, cis, batch, rows, packed, slots, dst):
    # Full global BF16 arithmetic and global position order. Identity write
    # locations keep the reference independent of production cache contents.
    ref = _buffer(whole, rows)
    fused_k_norm_rope_flashmla(
        whole,
        weight,
        eps,
        cis,
        batch.positions[:rows],
        _local_slots(whole.device, rows),
        ref,
        256,
        KVLayout.V41_NEW,
    )
    ref = ref.view(-1, 528)[:rows]
    ordered = packed.view(8, rows // 8, 528).transpose(0, 1).reshape(rows, 528)
    if not torch.equal(ordered, ref):
        raise RuntimeError("CP8_KV704 packed collective differs from stock global norm")
    live = slots >= 0
    loc = slots[live].long()
    if loc.unique().numel() != loc.numel() or (loc >= dst.numel() // 528).any().item():
        raise RuntimeError("CP8_KV704 slot alias or out of range")
    return loc, ref[live]


def try_cp8_kv704(layer, kv, positions, batch, backend, pool, parallel, check):
    rows = _rows(batch.attn_cp_metadata, pool, parallel)
    if check:
        with _cohort(kv.device, layer.layer_id, rows, 0):
            pass
    if not rows:
        return False
    n = rows // 8
    m = _PHYSICAL[rows]
    with _cohort(kv.device, layer.layer_id, rows, 1) if check else nullcontext():
        if not (
            kv.shape == (m, 512)
            and kv.dtype == torch.bfloat16
            and kv.stride(1) == 1
            and kv.stride(0) % 8 == 0
            and kv.data_ptr() % 16 == 0
            and positions.shape == (m,)
            and positions.is_contiguous()
        ):
            raise RuntimeError("CP8_KV704 local KV or position shape/stride differs")
        mod = _module()
        weight = layer.kv_norm.weight.data
        cis = layer.freqs_cis
        local = _buffer(kv, n)
        if check and not torch.equal(
            positions[:n], batch.positions[parallel.attn_cp_rank : rows : 8]
        ):
            raise RuntimeError("CP8_KV704 local/global positions disagree")
        mod.forward(
            kv[:n],
            weight,
            torch.view_as_real(cis).flatten(-2),
            positions[:n],
            _local_slots(kv.device, n),
            local,
            layer.eps,
        )
        slots = backend.get_swa_out_cache_loc(batch)
        dst = pool.get_swa_raw_buffer(layer.layer_id)
    # All eight logical lengths are equal. Never send the last four padded
    # tokens at 4K, or the unused tail of the local allocation.
    packed = attn_cp_interleave_gather(local.view(-1, 528)[:n])
    if check:
        whole = cp_materialize_global_token_order(
            kv.contiguous(), batch, torch.cuda.current_stream()
        )
        with _cohort(kv.device, layer.layer_id, rows, 2):
            if (
                slots.shape != (rows,)
                or not slots.is_contiguous()
                or slots.dtype != torch.int32
            ):
                raise RuntimeError("CP8_KV704 invalid SWA slot tensor")
            loc, ref = _reference(
                whole, weight, layer.eps, cis, batch, rows, packed, slots, dst
            )
    with _cohort(kv.device, layer.layer_id, rows, 3) if check else nullcontext():
        mod.scatter(packed, slots, dst)
        if check and not torch.equal(dst.view(-1, 528).index_select(0, loc), ref):
            raise RuntimeError("CP8_KV704 SWA scatter differs from stock bytes")
    return True
