"""One online EP32 placement transition for isolated, fixed-weight decode services.

A failed transition invalidates the entire group. Restore by restarting from the
unchanged checkpoint with the feature disabled. Never retry a partly moved model.
"""

import hashlib
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from .move import migrate
from .placement import BASE, logical, place, table

TRAIN = tuple(range(192, 493, 20))
HELD = (560, 640)
SHAPES = (32, 64, 128, 256, 512, 1024)
INLINE = os.environ.get("DG_EP32_INLINE") == "1"
state = "identity"
modules = {}
entries = {}
captures = set()
skipped = set()
draft = {}
steps = []
counts = np.zeros((40, 448), np.int32)
mapping = None
group = None
rank = None
root = None
slots = None
weights = None
row = None


def need(ok, why):
    if not ok:
        raise RuntimeError("EP32 fixed decode: " + str(why))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def initialize(buf):
    global mapping, group, rank, root, slots, weights, row
    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
    from sglang.srt.runtime_context import get_exec

    need(__debug__ and os.environ.get("DG_EP16_LIVE") != "1", "conflicting live mode")
    cfg = get_exec().moe
    need(
        not cfg.enable_eplb and cfg.ep_dispatch_algorithm == "dynamic",
        "requires static dynamic-dispatch placement",
    )
    meta = get_global_expert_location_metadata()
    need(
        np.array_equal(
            meta.physical_to_logical_map_cpu[:40].numpy(), np.tile(BASE, (40, 1))
        ),
        "nontrivial placement",
    )
    root = Path(os.environ["EP32_EVIDENCE"])
    need(
        root.is_absolute() and root.resolve() == Path.cwd().resolve(),
        "evidence directory",
    )
    group = buf.group
    rank = group.rank()
    need(
        group.size() == dist.get_world_size() == 32 and dist.get_rank() == rank, "group"
    )
    dev = buf.topk_idx.device
    need(buf.topk_idx.dtype == torch.int64, "index dtype")
    try:
        need(dev.index == rank % 8, "device/rank")
    except AttributeError as exc:
        raise RuntimeError("invalid local device") from exc
    slots = buf.topk_idx.new_empty((40, 256, 6))
    weights = buf.topk_weights.new_empty((40, 256, 6))
    row = torch.arange(16384, device=dev)[:, None] % 256
    mapping = torch.arange(449, device=dev).expand(40, 256, -1).contiguous()
    mapping[:, :, -1].fill_(-1)


def apply_ids(ids, lut, temp):
    # Negative entries and all out-of-range values use the -1 sentinel.
    n = len(ids)
    if n:
        torch.clamp(ids, min=-1, max=448, out=temp)
        torch.ops.aten.index.Tensor_out(lut, [row[:n], temp], out=ids)


def observe(experts, buf, n, kernel, dispatch, kwargs):
    if buf.num_experts == 128:
        # Keep a reference to draft tensors only to check storage separation.
        draft[id(experts)] = (
            experts,
            buf,
            kwargs.get("shared_l1_weights"),
            kwargs.get("shared_l2_weights"),
        )
        return
    need(buf.num_experts == 448 and buf.num_topk == 6 and 0 <= n <= 16384, "shape")
    need(buf.mma_type == "fp8xfp4" and experts._ppu_mega_panels, "weights")
    need("remap" not in kwargs and "snapshot" not in kwargs, "double remap")
    if mapping is None:
        initialize(buf)
    j = int(experts.layer_id)
    need(0 <= j < 40 and modules.setdefault(j, experts) is experts, "layer identity")
    need(buf.group is group, "group changed")
    if n == 256:
        entries[j] = (buf, kernel, dispatch, kwargs.copy())
        weights[j].copy_(buf.topk_weights[:n])
    if (
        n in SHAPES
        and torch.cuda.is_current_stream_capturing()
        and (j, n) not in captures
    ):
        captures.add((j, n))
    if INLINE and n in SHAPES:
        # entries[] copied kwargs before any map was attached. Projection tests
        # explicitly supply the table under test, including the identity phase.
        kwargs["remap"] = mapping[j]
        if n == 256:
            kwargs["snapshot"] = slots[j]
        return
    ids = buf.topk_idx[:n]
    apply_ids(ids, mapping[j], slots[j] if n == 256 else torch.empty_like(ids))


def after_replay(fb, pass_id):
    global state
    if state != "armed":
        return
    sizes = fb.original_global_num_tokens_cpu
    if (
        not isinstance(sizes, (list, tuple))
        or len(sizes) != 32
        or any(v != 64 for v in sizes)
    ):
        return
    need(fb.batch_size == 64 and (not steps or steps[-1] < pass_id), "step mismatch")
    steps.append(int(pass_id))
    step = len(steps)
    if step not in TRAIN + HELD:
        return
    ids = slots.cpu().numpy()
    w = weights.cpu().numpy()
    need(ids.min() >= 0 and ids.max() < 448, "invalid route in full batch")
    need(np.isfinite(w).all() and np.all(w != 0), "invalid or zero full-batch weight")
    need(
        np.all(np.diff(np.sort(BASE[ids], axis=-1), axis=-1) > 0),
        "duplicate logical Top6",
    )
    if step in TRAIN:
        for j in range(40):
            counts[j] += np.bincount(ids[j].ravel(), minlength=448)
    if step == HELD[-1]:
        need((counts.sum(1) == len(TRAIN) * 256 * 6).all(), "incomplete window")
        state = "waiting"


def vote(value, reason):
    t = torch.tensor([int(bool(value))], device=slots.device, dtype=torch.int32)
    dist.all_reduce(t, group=group)
    if reason is not None:
        need(int(t.item()) == 32, reason)
    return int(t.item()) == 32


def storage_signature():
    kinds = {}

    def track(kind, *items):
        for t in items:
            if isinstance(t, (tuple, list)):
                track(kind, *t)
            elif t is not None:
                s = t.untyped_storage()
                ptr = s.data_ptr()
                if s.nbytes():
                    need(
                        kinds.setdefault(ptr, (kind, s.nbytes())) == (kind, s.nbytes()),
                        ("overlap", kind),
                    )

    for j, mod in modules.items():
        buf, _, _, kw = entries[j]
        track("main", mod.mega_l1_weights, mod.mega_l2_weights)
        track("shared", kw["shared_l1_weights"], kw["shared_l2_weights"])
        track("scratch", buf.buffer)
    for mod, buf, w1, w2 in draft.values():
        track("draft", mod.mega_l1_weights, mod.mega_l2_weights, w1, w2)
        track("scratch", buf.buffer)
    track("tables", mapping, slots, weights, row)
    need(
        len(draft) > 0 and sum(k == "main" for k, n in kinds.values()) == 80,
        "draft/main storage count",
    )
    return kinds


def project(tables):
    """All real weights, all shapes and original expert IDs. Test sentinels separately."""
    rng = np.random.default_rng(4139 + rank)
    dev = slots.device
    signatures = []
    good = torch.ones((), dtype=torch.bool, device=dev)
    for n in SHAPES:
        x = torch.from_numpy(rng.standard_normal((n, 5120), dtype=np.float32)).to(
            device=dev, dtype=torch.bfloat16
        )
        ids = torch.from_numpy(((np.arange(n * 6) + rank * 13) % 448).reshape(n, 6)).to(
            dev
        )
        w = torch.full((n, 6), 1 / 6, dtype=torch.float32, device=dev)
        # Include fully empty and partially masked rows without changing the live batch.
        ids[-1].fill_(-1)
        ids[0, 0] = -1
        w.masked_fill_(ids < 0, 0)
        temp = torch.empty_like(ids)
        y = torch.empty((40, n, 5120), device=dev, dtype=torch.bfloat16)
        for j in range(40):
            mod = modules[j]
            buf, kernel, dispatch, kw = entries[j]
            dispatch(
                x,
                ids,
                w,
                buf.x,
                buf.x_sf,
                buf.topk_idx,
                buf.topk_weights,
                n,
                group_size=32,
                mma_type=buf.mma_type,
            )
            if INLINE:
                extra = {"remap": tables[j]}
                if n == 256:
                    extra["snapshot"] = temp
                kernel(
                    y[j], mod.mega_l1_weights, mod.mega_l2_weights, buf, **kw, **extra
                )
                if n == 256:
                    good &= (temp == ids).all()
            else:
                apply_ids(buf.topk_idx[:n], tables[j], temp)
                kernel(y[j], mod.mega_l1_weights, mod.mega_l2_weights, buf, **kw)
            good &= (buf.topk_idx[:n] == tables[j][row[:n], ids]).all()
        good &= torch.isfinite(y).all() & (y != 0).any()
        signatures.append(digest(y.view(torch.int16).cpu().numpy().tobytes()))
    vote(good.item(), "invalid projection")
    return signatures


def plan():
    # Training counts aggregated by the real source node. Never consult held IDs.
    parts = np.zeros((4, 40, 448), np.int32)
    parts[rank // 8] = counts
    c = torch.from_numpy(parts).to(slots.device)
    dist.all_reduce(c, group=group)
    x = c.cpu().numpy().transpose(1, 0, 2)
    need(np.all(x.sum(-1) == len(TRAIN) * 8 * 256 * 6), "training population")
    targets = np.empty((40, 448), np.int32)
    tables = np.empty((40, 256, 449), np.int64)
    for j in range(40):
        freq = logical(x[j] / len(TRAIN))
        new = place(freq, 256)
        lut = table(freq, new, 256)
        targets[j] = new
        tables[j] = lut[rank // 8]
    proof = torch.tensor(
        list(hashlib.sha256(targets.tobytes()).digest()),
        device=slots.device,
        dtype=torch.int32,
    )
    first = proof.clone()
    dist.broadcast(first, src=0, group=group)
    vote(torch.equal(proof, first), "placement disagreement")
    return targets, torch.from_numpy(tables).to(slots.device)


@torch.inference_mode()
def transition():
    global state
    state = "transition"
    torch.cuda.synchronize()
    dist.barrier(group=group)
    need(
        set(modules) == set(entries) == set(range(40)) and len(captures) == 240,
        "incomplete graph capture",
    )
    identity = storage_signature()
    seq = torch.tensor(steps, device=slots.device, dtype=torch.int64)
    first = seq.clone()
    dist.broadcast(first, src=0, group=group)
    vote(torch.equal(first, seq), "rank pass sequences")
    ref = project(mapping)
    targets, pending = plan()
    torch.cuda.synchronize()
    migrate(modules, BASE, targets, rank, group)
    checked = project(pending)
    vote(
        ref == checked and storage_signature() == identity,
        "projection mismatch or storage changed",
    )
    torch.cuda.synchronize()
    dist.barrier(group=group)
    address = mapping.data_ptr()
    mapping.copy_(pending)
    torch.cuda.synchronize()
    vote(
        mapping.data_ptr() == address and torch.equal(mapping, pending), "table publish"
    )
    dist.barrier(group=group)
    torch.cuda.synchronize()
    state = "active"


def idle(fully_idle):
    global state
    if mapping is None or state in ("active", "armed"):
        return
    if state == "identity":
        if fully_idle and (root / "ep32.arm").is_file():
            need(
                len(entries) == 40 and len(captures) == 240,
                "capture incomplete before calibration",
            )
            state = "armed"
        return
    need(state == "waiting", "invalid state")
    if vote(fully_idle, None):
        try:
            transition()
        except BaseException:
            state = "failed"
            raise
