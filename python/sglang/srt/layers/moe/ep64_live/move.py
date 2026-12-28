"""EP64 E448. Call once, outside capture, between two fully quiesced replays.
On any exception stop the entire worker group. Do not replay or publish new tables.
"""

import numpy as np
import torch
import torch.distributed as dist

RANKS, LOCAL, EXPERTS, LOGICAL, LAYERS = 64, 7, 448, 384, 40
# Each 128-row half-panel contains 8192 weight bytes and 512 packed scale bytes.
SHAPES = ((18, 40), (20, 18))
WIDTHS = tuple(n * k * 2 * 2176 for n, k in SHAPES)
WORDS = LOCAL * sum(WIDTHS)
ROW_BYTES = 4 * sum(WIDTHS)


def _need(ok, reason):
    if not ok:
        raise RuntimeError("EP64 migration: " + reason)


def _array(value, shape):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    x = np.asarray(value)
    _need(x.dtype == np.int32 and x.shape == shape, "expected int32 " + str(shape))
    return x.copy(order="C")


def _plan(base, targets, rank):
    _need(0 <= rank < RANKS, "rank")
    old = _array(base, (EXPERTS,))
    new = _array(targets, (LAYERS, EXPERTS))
    _need(
        np.array_equal(old, np.arange(EXPERTS, dtype=np.int32) % LOGICAL),
        "noncanonical base",
    )
    _need(new.min() >= 0 and new.max() < LOGICAL, "target out of range")
    _need(
        all(np.bincount(row, minlength=LOGICAL).min() > 0 for row in new),
        "target drops a logical expert",
    )
    # Prefer a local duplicate. The independent check always reads the canonical copy.
    start = rank * LOCAL
    rows = new[:, start : start + LOCAL]
    donor = np.arange(LOGICAL, dtype=np.int32)
    for expert in range(EXPERTS - LOGICAL):
        donor[expert] = min(
            (expert, expert + LOGICAL),
            key=lambda slot: (
                slot // (8 * LOCAL) != rank // 8,
                slot // LOCAL != rank,
                slot,
            ),
        )
    moves = []
    for row in rows:
        moves.append(
            [
                (int(i), *divmod(int(donor[row[i]]), LOCAL))
                for i in np.flatnonzero(row != old[start : start + LOCAL])
            ]
        )
    return new, moves


def _panel(pair, shape):
    w, s = pair
    n, k = shape
    prefix = (LOCAL, n, k, 2)
    stride = (n * k * 2 * 8704, k * 2 * 8704, 2 * 8704, 8704, 1)
    words = stride[0] // 4
    _need(
        w.dtype == torch.int8 and s.dtype == torch.int32 and w.device == s.device,
        "panel dtype/device",
    )
    _need(
        tuple(w.shape) == prefix + (8192,) and tuple(s.shape) == prefix + (128,),
        "invalid panel dimensions",
    )
    _need(
        w.stride() == stride
        and s.stride() == tuple(i // 4 for i in stride[:-1]) + (1,),
        "invalid panel stride",
    )
    storage = w.untyped_storage()
    _need(
        storage.data_ptr() == s.untyped_storage().data_ptr()
        and w.storage_offset() == 0
        and s.storage_offset() == 2048
        and storage.nbytes() == LOCAL * words * 4
        and s.untyped_storage().nbytes() == storage.nbytes()
        and s.data_ptr() == w.data_ptr() + 8192,
        "invalid weight/scale packet alias",
    )
    # Enlarge only to the bounds of this exact interleaved storage, never a kernel workspace.
    return w.view(torch.int32).as_strided((LOCAL, words), (words, 1))


def _panels(modules, device):
    _need(set(modules) == set(range(LAYERS)), "need layers 0..39")
    result, spans = [], []
    for j in range(LAYERS):
        mod = modules[j]
        views = tuple(
            _panel(pair, shape)
            for pair, shape in zip((mod.mega_l1_weights, mod.mega_l2_weights), SHAPES)
        )
        for v in views:
            _need(
                v.device == device and v.is_contiguous(), "unexpected device or storage"
            )
            spans.append((v.data_ptr(), v.data_ptr() + v.numel() * 4))
        result.append(views)
    spans.sort()
    _need(all(a[1] <= b[0] for a, b in zip(spans, spans[1:])), "projections overlap")
    return result


def _split(buf):
    return tuple(
        t.view(LOCAL, w) for t, w in zip(buf.split([LOCAL * w for w in WIDTHS]), WIDTHS)
    )


def _peers(handle, storage, rank):
    ptrs = list(handle.buffer_ptrs)
    _need(
        len(ptrs) == RANKS and all(ptrs) and len(set(ptrs)) == RANKS,
        "invalid peer pointers",
    )
    _need(ptrs[rank] == storage.data_ptr(), "local snapshot pointer mismatch")
    ordered = sorted(ptrs)
    _need(
        all(a + WORDS * 4 <= b for a, b in zip(ordered, ordered[1:])),
        "peer snapshots overlap",
    )
    peers = []
    for r, ptr in enumerate(ptrs):
        b = handle.get_buffer(r, (WORDS,), torch.int32)
        _need(
            b.device == storage.device
            and b.data_ptr() == ptr
            and b.is_contiguous()
            and b.dtype == torch.int32
            and b.numel() == WORDS,
            "peer snapshot view mismatch",
        )
        peers.append(_split(b))
    return peers


def _compare(a, b, mask, flags, index):
    # Exact int32 equality covers all four bytes, including every scale byte.
    tmp = mask[: a.numel()]
    torch.ne(a, b, out=tmp)
    torch.any(tmp, out=flags[index])


def _snapshot(views, local, mask, flags):
    for p, (dst, src) in enumerate(zip(local, views)):
        dst.copy_(src)
        for i in range(LOCAL):
            _compare(dst[i], src[i], mask, flags, p * LOCAL + i)


def _replicas(peers, rank, mask, flags):
    # After immutable snapshots have been published, compare every redundant
    # physical packet to its original logical owner before this layer moves.
    flags.zero_()
    for i in range(LOCAL):
        slot = rank * LOCAL + i
        if slot >= LOGICAL:
            r, k = divmod(slot - LOGICAL, LOCAL)
            for p in range(2):
                _compare(peers[rank][p][i], peers[r][p][k], mask, flags, p * LOCAL + i)


def _pull(views, peers, moves, expected, mask, flags):
    for i, r, k in moves:
        for p, dst in enumerate(views):
            # Use peer loads, not a runtime DMA to a remote virtual address.
            torch.bitwise_or(peers[r][p][k], 0, out=dst[i])
    # Verify all local slots from original canonical IDs. Do not reuse the donor plan.
    for i, logical in enumerate(expected):
        canonical_rank, slot = divmod(int(logical), LOCAL)
        for p, dst in enumerate(views):
            _compare(dst[i], peers[canonical_rank][p][slot], mask, flags, p * LOCAL + i)


@torch.inference_mode()
def migrate(modules, base, targets, rank, group):
    """Return JSON scalars only. Publish tables only after success on every rank."""
    _need(group.size() == RANKS, "expected 64-rank group")
    device = torch.device("cuda", torch.cuda.current_device())
    ctrl = (
        torch.device("cpu")
        if "gloo" in str(dist.get_backend(group)).lower()
        else device
    )
    vote = torch.zeros(1, dtype=torch.int32, device=ctrl)

    def agreed(stage, fn, flags=None):
        # Fixed collective order on every rank, also for local validation failures.
        error = None
        result = None
        try:
            result = fn()
            if flags is not None:
                vote.copy_(flags.any().to(torch.int32).reshape(1))
            else:
                vote.zero_()
            torch.cuda.synchronize()
        except Exception as exc:
            error = exc
            torch.cuda.synchronize()
            vote.fill_(1)
        dist.all_reduce(vote, group=group)
        failures = int(vote.item())
        if failures:
            raise RuntimeError(
                f"EP64 migration failed at {stage} on {failures} ranks; stop all workers"
            ) from error
        return result

    def preflight():
        _need(
            rank == group.rank() and not torch.cuda.is_current_stream_capturing(),
            "rank or capture",
        )
        import torch.distributed._symmetric_memory as sm

        target, moves = _plan(base, targets, rank)
        panels = _panels(modules, device)
        _need(
            torch.cuda.mem_get_info()[0] >= WORDS * 4 + max(WIDTHS) + 2 * 1024 * 1024,
            "insufficient free memory",
        )
        target_ref = torch.from_numpy(target.copy()).to(ctrl)
        return sm, target, moves, panels, target_ref

    sm, target, moves, panels, target_ref = agreed("preflight", preflight)
    dist.broadcast(target_ref, src=dist.get_global_rank(group, 0), group=group)
    agreed(
        "target agreement",
        lambda: _need(
            np.array_equal(target_ref.cpu().numpy(), target), "target mismatch"
        ),
    )

    def allocate():
        return (
            torch.empty(max(WIDTHS), dtype=torch.bool, device=device),
            torch.empty(2 * LOCAL, dtype=torch.bool, device=device),
            sm.empty(WORDS, dtype=torch.int32, device="cuda"),
        )

    mask, flags, storage = agreed("allocation", allocate)

    def rendezvous():
        handle = sm.rendezvous(storage, group=group)
        return handle, _peers(handle, storage, rank)

    handle, peers = agreed("peer views", rendezvous)
    for layer in range(LAYERS):
        views = panels[layer]
        # Vote 1 publishes snapshots, 2 checks originals, 3 fences all peer
        # reads and exact comparisons before anyone can reuse the allocation.
        agreed(
            f"snapshot {layer}",
            lambda: _snapshot(views, peers[rank], mask, flags),
            flags,
        )
        agreed(f"replicas {layer}", lambda: _replicas(peers, rank, mask, flags), flags)
        expected = target[layer, rank * LOCAL : (rank + 1) * LOCAL]
        agreed(
            f"verify {layer}",
            lambda: _pull(views, peers, moves[layer], expected, mask, flags),
            flags,
        )
    # Keep peer mappings and snapshot storage alive through synchronization.
    torch.cuda.synchronize()
