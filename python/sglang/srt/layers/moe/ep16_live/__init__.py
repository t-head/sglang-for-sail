"""Experimental single transition for an isolated E448 decode-only worker.
No placement files. Requires the trivial SGLang physical assignment.
Every main layer must use this same MegaMoE entry for the life of the worker.
"""

import os

import numpy as np
import torch
import torch.distributed as dist

from .adaptive import table
from .block import quota
from .calibrate import LIMIT, Windows, mix
from .exchange import swap
from .online import logical, plan
from .share import make
from .validate_move import check, evaluate

enabled = os.environ.get("DG_EP16_LIVE") == "1"
base = np.arange(448, dtype=np.int32) % 384
modules = {}
entries = {}
maps = {}

slot = None
wide = None
cal = Windows()
group = None
rank = None
row = None
_inline = os.getenv("DG_EP16_INLINE") == "1"
_validate_rows = os.getenv("DG_EP16_VALIDATE_ROWS") == "1"
_index_out = os.getenv("DG_EP16_INDEX_OUT") == "1"
late = os.getenv("DG_EP16_LATE") == "1"
done = False

# Private 64/128/256 service only. Full calibration is mandatory.
_extra_rows = {int(n) for n in os.getenv("DG_EP16_INLINE_ROWS", "").split(",") if n}
assert _extra_rows <= {32, 64, 128, 512, 1024}
_quota_rows = tuple(
    sorted({int(n) for n in os.getenv("DG_EP16_SCALED_ROWS", "").split(",") if n})
)
assert set(_quota_rows) <= (_extra_rows & {512, 1024})
if _quota_rows:
    if not (enabled and _inline and os.getenv("DG_EP16_FLEX") == "gated"):
        raise RuntimeError("Scaled EP16 rows require inline gated placement")
    from .shape_quota import scaled_quota
_shape_maps = {n: {} for n in _quota_rows}
_local31 = os.getenv("DG_EP31_LOCAL", "0")
assert _local31 in ("0", "1")
if _local31 == "1":
    if not (
        late
        and _quota_rows == (512, 1024)
        and os.getenv("DG_EP16_SWAP") == "4"
        and _validate_rows
    ):
        raise RuntimeError("Local EP16 placement requires validated joint maps")
    from .ep31_local import assign as assign31
    from .ep31_local import localquota as quota31
    from .ep31_local import move31

    _tile34 = os.getenv("DG_EP16_BALANCE34", "0")
    if _tile34 not in ("0", "1"):
        raise ValueError("DG_EP16_BALANCE34 must be 0 or 1")
    if _tile34 == "1":
        from .ep31_local import quota34 as quota31

_strata46 = os.getenv("DG_EP16_STRATA46", "0")
if _strata46 not in ("0", "1"):
    raise ValueError("DG_EP16_STRATA46 must be 0 or 1")
if _strata46 == "1":
    if _local31 != "1" or _tile34 != "1":
        raise RuntimeError(
            "STRATA46 requires EP16 local tile34 with validated joint maps"
        )
    from .ep31_local import assign46

_pull49 = os.getenv("DG_EP16_PULL49", "0")
if _pull49 not in ("0", "1"):
    raise ValueError("DG_EP16_PULL49 must be 0 or 1")
if _pull49 == "1":
    if not __debug__ or _local31 != "1" or _tile34 != "1":
        raise RuntimeError(
            "PULL49 requires fully validated EP16 local tile34 with joint maps"
        )
    from .ep16_pull49 import migrate as _migrate49
_pull49_started = False


def _plan_shape(totals, new, traffic, source, n):
    c = totals * (n / 256.0)
    part = (
        quota31(traffic, base, new, n) if _local31 == "1" else scaled_quota(c, new, 48)
    )
    assert np.isfinite(part).all() and part.min() >= 0
    lut = make(base, new, part, traffic, source)
    assert lut.shape == (256, 449) and (lut[:, 448] == -1).all()
    assert 0 <= lut[:, :448].min() and lut[:, :448].max() < 448
    assert np.array_equal(new[lut[:, :448]], np.broadcast_to(base, (256, 448)))
    return lut


def observe(experts, buf, n, kernel, dispatch, kwargs):
    global slot, group, rank, row, wide
    if not enabled or buf.num_experts != 448:
        return
    assert buf.num_topk == 6 and buf.group.size() == 16 and n <= 16384
    assert experts._ppu_mega_panels
    j = int(experts.layer_id)
    assert 0 <= j < 40
    ids = buf.topk_idx[:n]
    if slot is None:
        from sglang.srt.runtime_context import get_exec

        c = get_exec().moe
        assert not c.enable_eplb and c.ep_dispatch_algorithm == "dynamic"
        from sglang.srt.eplb.expert_location import get_global_expert_location_metadata

        meta = get_global_expert_location_metadata()
        assert np.array_equal(
            meta.physical_to_logical_map_cpu[:40].numpy(), np.tile(base, (40, 1))
        )
        group = buf.group
        rank = group.rank()
        assert dist.get_world_size() == 16 and dist.get_rank() == rank
        assert late and set(_quota_rows) == {512, 1024} and _validate_rows
        slot = ids.new_empty((40, 256, 6))
        wide = ids.new_empty((40, 1024, 6))
        row = torch.arange(16384, device=ids.device)[:, None] % 256
    if j not in modules:
        assert not done
        modules[j] = experts
        maps[j] = torch.from_numpy(table(base, base, rank)).to(
            device=ids.device, dtype=ids.dtype
        )
        for size in _quota_rows:
            _shape_maps[size][j] = maps[j].clone()
    assert modules[j] is experts
    if n in _extra_rows and _inline:
        # The fused dispatch stores original IDs for the two exact calibration shapes.
        assert "remap" not in kwargs and "snapshot" not in kwargs
        kwargs["remap"] = _shape_maps.get(n, maps)[j]
        if n == 1024:
            kwargs["snapshot"] = wide[j]
        return
    if n == 256:
        entries[j] = (buf, kernel, dispatch, kwargs.copy())
        if _inline:
            # Preserve validation kwargs above. evaluate() already maps the IDs.
            assert "remap" not in kwargs and "snapshot" not in kwargs
            kwargs.update(remap=maps[j], snapshot=slot[j])
            return
        slot[j].copy_(ids)
    # Same graph and storage addresses before and after the transition.
    if n == 256 and _index_out:
        torch.ops.aten.index.Tensor_out(maps[j], [row[:n], slot[j]], out=ids)
    elif n:
        ids.copy_(maps[j][row[:n], ids])


def move(pairs, old, new, rank, broadcast):
    # All reads precede local writes. A donor can itself be reassigned.
    pending = []
    for dst in np.flatnonzero(new != old):
        donor = int(np.flatnonzero(old == new[dst])[0])
        src, loc = divmod(donor, 28)
        for pair in pairs:
            for item in pair:
                assert item.ndim == 5 and item.shape[0] == 28
                tmp = (
                    item[loc].contiguous().clone()
                    if rank == src
                    else torch.empty_like(
                        item[loc], memory_format=torch.contiguous_format
                    )
                )
                broadcast(tmp, src)
                if rank == dst // 28:
                    pending.append((item[int(dst % 28)], tmp))
    for target, value in pending:
        target.copy_(value)


@torch.no_grad()
def after_replay(fb, pass_id):
    global done, _pull49_started
    if not enabled or done or slot is None:
        return
    if _pull49_started:
        raise RuntimeError("incomplete EP16 migration: stop all workers before replay")
    choice = cal.advance(fb.original_global_num_tokens_cpu, fb.batch_size, int(pass_id))
    if choice is None:
        return
    q, step = choice
    assert len(modules) == len(entries) == 40
    if step != LIMIT:
        cal.record(choice, (slot if q == 0 else wide).cpu().numpy())
        return
    if q == 0:
        return
    cal.validate(rank)
    torch.cuda.synchronize()
    ref = evaluate(modules, entries, maps, rank, slot.device)
    dist.barrier(group=group)
    parts = np.zeros((2, 40, 2, 448), dtype=np.int32)
    parts[:, :, rank // 8, :] = cal.counts
    counts = torch.from_numpy(parts).to(slot.device)
    dist.all_reduce(counts, group=group)
    node, jobs = mix(counts.cpu().numpy())
    hist = node.sum(1)
    assert (hist.sum(1) == 16 * 24576).all()
    budget = int(os.getenv("DG_EP16_SWAP", "0"))
    assert budget in (0, 4, 8, 16)
    mode = os.getenv("DG_EP16_FLEX", "off")
    assert mode in ("off", "gated", "all")
    if _local31 == "1":
        # Same two live windows, same host order, one migration. No token trace input.
        if _strata46 == "1":
            targets = np.stack(
                [assign46(s, b, base) for s, b in zip(jobs[256], jobs[1024])]
            )
        else:
            targets = np.stack([assign31(n, base, 44) for n in node])
    elif mode != "off":
        assert budget == 4
        from .policy import choose

        targets = []
        for c in hist:
            old, new, gain = choose(logical(c / 16, base), base)
            targets.append(new if mode == "all" or gain > 0.08 else old)
        targets = np.stack(targets)
    else:
        targets = np.stack([plan(logical(c / 16, base), base, 16) for c in hist])
        if budget:
            targets = np.stack(
                [swap(logical(c / 16, base), t, budget) for c, t in zip(hist, targets)]
            )
    agreed = torch.from_numpy(targets.copy()).to(slot.device)
    dist.broadcast(agreed, src=0, group=group)
    # A single vote *before* choosing the transport. A mixed flag would
    # otherwise interleave a broadcast with a peer snapshot collective.
    same = np.array_equal(targets, agreed.cpu().numpy())
    mode_vote = torch.tensor(
        [int(same), int(_pull49 == "1")], device=slot.device, dtype=torch.int32
    )
    dist.all_reduce(mode_vote, group=group)
    valid, selected = mode_vote.cpu().tolist()
    if valid != 16 or selected not in (0, 16):
        raise RuntimeError(
            "EP16 target or migration protocol disagreement: stop all workers"
        )

    def transfer(t, src):
        dist.broadcast(t.view(torch.uint8), src=src, group=group)

    pending = {}
    pending_shape = {}
    for j, new in enumerate(targets):
        totals = logical(jobs[256][j].sum(0) / 16, base)
        share31 = (
            quota31(jobs[256][j], base, new, 256)
            if _local31 == "1"
            else quota(totals, new, 48)
        )
        lut = make(base, new, share31, jobs[256][j], rank)
        assert lut.shape == (256, 449) and (lut[:, 448] == -1).all()
        assert np.all(new[lut[:, :448]] == base)
        pending[j] = torch.from_numpy(lut).to(device=slot.device, dtype=slot.dtype)
        # These buffers are identity maps until this single collective transition.
        # No graph can be replayed between activation and the final barrier.
        for size in _quota_rows:
            traffic = jobs[size][j]
            shape = _plan_shape(
                logical(traffic.sum(0) / 16, base), new, traffic, rank, size
            )
            pending_shape[size, j] = torch.from_numpy(shape)
    if _quota_rows:
        torch.cuda.synchronize()
    if _pull49 == "1":
        _pull49_started = True
        _migrate49(modules, base, targets, rank, group)
    else:
        for j, new in enumerate(targets):
            experts = modules[j]
            fn31 = move31 if _local31 == "1" else move
            fn31(
                (experts.mega_l1_weights, experts.mega_l2_weights),
                base,
                new,
                rank,
                transfer,
            )

    torch.cuda.synchronize()
    dist.barrier(group=group)
    out = evaluate(modules, entries, pending, rank, slot.device)
    _, _, ok = check(ref, out)
    passed = torch.tensor([int(ok)], device=slot.device, dtype=torch.int32)
    dist.all_reduce(passed, group=group)
    total = int(passed.item())
    assert total == 16, "EP16 migration changed projection outputs"

    def publish():
        for j in range(40):
            maps[j].copy_(pending[j])
        for (size, j), table_cpu in pending_shape.items():
            _shape_maps[size][j].copy_(table_cpu)

    if _pull49 != "1":
        publish()
    if _extra_rows and _validate_rows:
        from .verify_shapes import verify_shape

        for size in sorted(_extra_rows):
            if _pull49 == "1":
                staged = (
                    {j: pending_shape[size, j].to(slot.device) for j in range(40)}
                    if size in _quota_rows
                    else pending
                )
                passed = verify_shape(
                    modules, entries, pending, staged, rank, slot.device, size
                )
                del staged
            else:
                passed = verify_shape(
                    modules,
                    entries,
                    maps,
                    _shape_maps.get(size, maps),
                    rank,
                    slot.device,
                    size,
                )
            dist.all_reduce(passed, group=group)
            assert int(passed.item()) == 16, ("shape projection check", size)
    if _pull49 == "1":
        publish()
    torch.cuda.synchronize()
    dist.barrier(group=group)
    done = True
