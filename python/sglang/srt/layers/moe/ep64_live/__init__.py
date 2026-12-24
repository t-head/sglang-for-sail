"""One online EP64 placement transition for isolated, fixed-weight decode services.

A failed transition invalidates the entire group. Restore by restarting from the
unchanged checkpoint with the feature disabled. Never retry a partly moved model.
"""

import hashlib
import json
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
state = "identity"
FUSED = os.getenv("DG_EP64_FUSED_MAP") == "1"
if FUSED:
    from . import fused_map
modules = {}
entries = {}
captures = set()
frozen = {}
frozen_draft = {}
draft_graphs = set()
draft = {}
steps = []
samples = {}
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
        raise RuntimeError("EP64 fixed decode: " + str(why))


def initialize(buf):
    global mapping, group, rank, root, slots, weights, row
    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
    from sglang.srt.runtime_context import get_exec

    need(
        __debug__
        and all(
            os.environ.get(k) != "1"
            for k in ("DG_EP16_LIVE", "DG_EP32_LIVE", "DG_EP32_INLINE")
        ),
        "conflicting live mode",
    )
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
    root = Path(os.environ["EP64_EVIDENCE"])
    need(
        root.is_absolute() and root.resolve() == Path.cwd().resolve(),
        "evidence directory",
    )
    group = buf.group
    rank = group.rank()
    need(
        group.size() == dist.get_world_size() == 64 and dist.get_rank() == rank, "group"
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


def _identity(value):
    if isinstance(value, (list, tuple)):
        return tuple(_identity(t) for t in value)
    if isinstance(value, torch.Tensor):
        return (
            value.data_ptr(),
            value.storage_offset(),
            tuple(value.shape),
            value.stride(),
            value.dtype,
            value.device,
        )
    need(
        value is None or isinstance(value, (str, int, float, bool)), "non-static option"
    )
    return value


def _signature(experts, buf, kernel, dispatch, kw):
    params = tuple((k, _identity(v)) for k, v in sorted(kw.items()))
    return (
        id(experts),
        id(buf),
        id(buf.group),
        id(kernel),
        id(dispatch),
        params,
        _identity(
            (
                experts.mega_l1_weights,
                experts.mega_l2_weights,
                buf.topk_idx,
                buf.topk_weights,
                buf.x,
                buf.x_sf,
                buf.buffer,
            )
        ),
    )


def _contract(buf, n, kwargs):
    # M=0 must publish no row. An unfused implementation may allocate one dummy
    # row which still contains the previous replay's IDs. Never skip a collective.
    need(
        buf.group.size() == 64
        and (buf.num_experts, buf.num_topk) in ((448, 6), (128, 3)),
        "invalid routing geometry",
    )
    need(
        buf.mma_type == "fp8xfp4"
        and buf.num_max_tokens_per_rank == 16384
        and 0 <= n <= 1024,
        "EP64 decode rows or type",
    )
    need(
        buf.num_shared_experts == 1
        and kwargs.get("shared_l1_weights") is not None
        and kwargs.get("shared_l2_weights") is not None
        and "shared_input" not in kwargs,
        "EP64 requires fused shared weights and a true zero-row output",
    )
    need(
        "remap" not in kwargs
        and "snapshot" not in kwargs
        and kwargs["activation"] == "swiglu"
        and kwargs["recipe"] == (1, 1, 32)
        and kwargs["fast_math"] is True,
        "routing/kernel contract",
    )


def _graph_storage():
    return _identity((mapping, slots, weights, row))


def _all_graphs():
    expected = {(j, n) for j in range(40) for n in SHAPES}
    need(
        set(modules) == set(entries) == set(range(40))
        and captures == expected
        and set(frozen) == set(range(40)),
        "graph coverage",
    )
    need(
        draft and len(draft) == len(frozen_draft) and draft_graphs,
        "missing draft capture",
    )
    for j, mod in modules.items():
        need(
            frozen[j] == (_signature(mod, *entries[j]), _graph_storage()),
            ("graph changed", j),
        )
    for k, args in draft.items():
        need(frozen_draft[k] == _signature(*args), "draft changed")


def observe(experts, buf, n, kernel, dispatch, kwargs):
    _contract(buf, n, kwargs)
    capturing = torch.cuda.is_current_stream_capturing()
    if buf.num_experts == 128:
        k = id(experts)
        args = (experts, buf, kernel, dispatch, kwargs.copy())
        sig = _signature(*args)
        need(frozen_draft.setdefault(k, sig) == sig, "draft storage changed")
        draft.setdefault(k, args)
        if capturing and n not in draft_graphs:
            draft_graphs.add(n)
        return
    need(experts._ppu_mega_panels, "missing E448 panels")
    if mapping is None:
        initialize(buf)
    j = int(experts.layer_id)
    need(0 <= j < 40 and modules.setdefault(j, experts) is experts, "layer identity")
    need(buf.group is group, "group changed")
    args = (buf, kernel, dispatch, kwargs.copy())
    sig = (_signature(experts, *args), _graph_storage())
    need(frozen.setdefault(j, sig) == sig, ("main storage/launch changed", j, n))
    entries.setdefault(j, args)
    if n == 256 and not FUSED:
        weights[j].copy_(buf.topk_weights[:n])
    if capturing:
        need(n in SHAPES, ("unreviewed main graph", n))
        if (j, n) not in captures:
            captures.add((j, n))
    ids = buf.topk_idx[:n]
    if FUSED and n in SHAPES:
        fused_map.run(ids, mapping[j], buf.topk_weights[:n], slots[j], weights[j])
    else:
        apply_ids(ids, mapping[j], slots[j] if n == 256 else torch.empty_like(ids))


def after_replay(fb, pass_id):
    global state
    if state != "armed":
        return
    sizes = fb.original_global_num_tokens_cpu
    if (
        not isinstance(sizes, (list, tuple))
        or len(sizes) != 64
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
    else:
        samples["ids" + str(step)] = ids.astype(np.int16)
        samples["weights" + str(step)] = w.copy()
    if step == HELD[-1]:
        need((counts.sum(1) == len(TRAIN) * 256 * 6).all(), "incomplete window")
        state = "waiting"


def vote(value, reason):
    t = torch.tensor([int(bool(value))], device=slots.device, dtype=torch.int32)
    dist.all_reduce(t, group=group)
    if reason is not None:
        need(int(t.item()) == 64, reason)
    return int(t.item()) == 64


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
    for mod, buf, _, _, kw in draft.values():
        track(
            "draft",
            mod.mega_l1_weights,
            mod.mega_l2_weights,
            kw["shared_l1_weights"],
            kw["shared_l2_weights"],
        )
        track("scratch", buf.buffer)
    track("tables", mapping, slots, weights, row)
    need(
        len(draft) > 0 and sum(k == "main" for k, n in kinds.values()) == 80,
        "draft/main storage count",
    )
    return kinds


def _hash_projection(state, y):
    # Blocking copy finishes the layer before its output buffer can be reused.
    bits = y.view(torch.int16).cpu().numpy().view(np.uint16).reshape(-1)
    state.update(memoryview(bits).cast("B"))
    # BF16 magnitude is ordered as uint16. Include both signs and every NaN.
    peak = 0
    for i in range(0, bits.size, 262144):
        peak = max(
            peak, int(np.bitwise_and(bits[i : i + 262144], np.uint16(0x7FFF)).max())
        )
    return peak


def _held_probe(n, j):
    # Both untrained frames are read only after the complete plan was finalized.
    # M32/64/128 take disjoint rotating slices. M512/1024 use concatenated
    # frames with distinct offsets. These are correctness probes, never timings.
    q = np.arange(n)
    frame = (q // max(1, min(n // 2, 256)) + j + rank) % 2
    i = (q + 11 * j + 19 * rank + 61 * (q // 256)) % 256

    def read(key):
        a = samples[key + "560"][j, i]
        b = samples[key + "640"][j, i]
        return np.ascontiguousarray(np.where(frame[:, None] == 0, a, b))

    ids = read("ids").astype(np.int64)
    w = read("weights").astype(np.float32)
    need(
        ids.min() >= 0
        and ids.max() < 448
        and np.isfinite(w).all()
        and np.all(w != 0)
        and np.all(np.diff(np.sort(BASE[ids], axis=-1), axis=-1) > 0),
        "bad held probe",
    )
    return torch.from_numpy(ids).to(slots.device), torch.from_numpy(w).to(slots.device)


def project(tables, held=False):
    """All real weights, all shapes and original expert IDs. Test sentinels separately."""
    rng = np.random.default_rng(4139 + rank + int(held) * 701)
    dev = slots.device
    signatures = []
    valid = True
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
        y = torch.empty((n, 5120), device=dev, dtype=torch.bfloat16)
        state = hashlib.sha256()
        peak = 0
        for j in range(40):
            mod = modules[j]
            buf, kernel, dispatch, kw = entries[j]
            if held:
                ids, w = _held_probe(n, j)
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
            good &= (buf.topk_weights[:n] == w).all()
            if FUSED:
                fused_map.run(
                    buf.topk_idx[:n],
                    tables[j],
                    buf.topk_weights[:n],
                    slots[j],
                    weights[j],
                    verify=True,
                )
            else:
                apply_ids(buf.topk_idx[:n], tables[j], temp)
            good &= (buf.topk_idx[:n] == tables[j][row[:n], ids]).all()
            # Detect incomplete writes even if the preceding layer was valid.
            y.view(torch.int16).fill_(0x7FC1)
            kernel(y, mod.mega_l1_weights, mod.mega_l2_weights, buf, **kw)
            peak = max(peak, _hash_projection(state, y))
        # Keep the original finite-all and nonzero-any predicates per shape.
        valid &= 0 < peak < 0x7F80
        signatures.append(state.hexdigest())
        del y, x, ids, w, temp
    vote(bool(good.item()) and valid, "invalid projection")
    return signatures


def plan():
    # Training counts aggregated by the real source node. Never consult held IDs.
    parts = np.zeros((8, 40, 448), np.int32)
    parts[rank // 8] = counts
    c = torch.from_numpy(parts).to(slots.device)
    dist.all_reduce(c, group=group)
    x = c.cpu().numpy().transpose(1, 0, 2)
    need(np.all(x.sum(-1) == len(TRAIN) * 8 * 256 * 6), "training population")
    targets = np.empty((40, 448), np.int32)
    tables = np.empty((40, 256, 449), np.int64)
    all_lut = hashlib.sha256()
    for j in range(40):
        freq = logical(x[j] / len(TRAIN))
        new = place(freq, 256)
        lut = table(freq, new, 256)
        all_lut.update(memoryview(lut).cast("B"))
        targets[j] = new
        tables[j] = lut[rank // 8]
    proof = torch.tensor(
        list(hashlib.sha256(targets.tobytes() + all_lut.digest()).digest()),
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
    _all_graphs()
    # Refuse divergent bounds or publication modes before writing model weights.
    switches = (
        "DG_EP64_16K_MAX_ROWS",
        "DG_EP64_DRAFT_MAX_ROWS",
        "DG_EP64_PACK56",
        "DG_EP64_16K_PANELS",
        "DG_EP64_16K_PACKET",
        "DG_EP64_16K_QUEUE",
        "DG_EP64_LIVE",
        "DG_EP64_WO_A",
        "DG_EP64_FUSED_MAP",
        "DG_EP64_16K_DECODE_ONLY",
    )
    config = json.dumps({k: os.getenv(k) for k in switches}, sort_keys=True).encode()
    token = torch.tensor(
        list(hashlib.sha256(config).digest()), device=slots.device, dtype=torch.int32
    )
    first_token = token.clone()
    dist.broadcast(first_token, src=0, group=group)
    vote(torch.equal(token, first_token), "inconsistent rank switches")
    identity = storage_signature()
    seq = torch.tensor(steps, device=slots.device, dtype=torch.int64)
    first = seq.clone()
    dist.broadcast(first, src=0, group=group)
    vote(torch.equal(first, seq), "rank pass sequences")
    torch.cuda.synchronize()
    targets, pending = plan()
    torch.cuda.synchronize()
    ref = project(mapping)
    real_ref = project(mapping, held=True)
    migrate(modules, BASE, targets, rank, group)
    checked = project(pending)
    real_checked = project(pending, held=True)
    _all_graphs()
    vote(
        ref == checked and real_ref == real_checked and storage_signature() == identity,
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
        if fully_idle and (root / "ep64.arm").is_file():
            _all_graphs()
            state = "armed"
        return
    need(state == "waiting", "invalid state")
    if vote(fully_idle, None):
        try:
            transition()
        except BaseException:
            state = "failed"
            raise
