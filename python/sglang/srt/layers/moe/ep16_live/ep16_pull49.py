"""One quiescent, opt-in EP16 E448 panel migration. Any error is fatal to the group.

All members must enter once in the same order, outside graph capture. No graph
replay, optimizer, or second reader may use these panels until publication.
See benchmark/ppu_v41/ep16/ep16_live.py for the production admission guard.
Adapted from the v025 ep32_live/move.py contract. No dependency on that package.
"""

import numpy as np
import torch
import torch.distributed as dist

RANKS, LOCAL, EXPERTS, LOGICAL, LAYERS = 16, 28, 448, 384, 40
SHAPES = ((18, 40), (20, 18))
WIDTHS = tuple(n * k * 2 * 2176 for n, k in SHAPES)  # int32 words in each projection
WORDS = LOCAL * sum(WIDTHS)
ROW_BYTES = 4 * sum(WIDTHS)
SNAPSHOT_BYTES = 4 * WORDS


def _need(ok, why):
    if not ok:
        raise RuntimeError("EP16 PULL49: " + why)


def _array(v, shape):
    if isinstance(v, torch.Tensor):
        v = v.detach().cpu().numpy()
    x = np.asarray(v)
    _need(x.dtype == np.int32 and x.shape == shape, "expected int32 " + str(shape))
    return x.copy(order="C")


def _plan(base, targets, rank):
    _need(0 <= rank < RANKS, "invalid group rank")
    old = _array(base, (EXPERTS,))
    t = _array(targets, (LAYERS, EXPERTS))
    _need(
        np.array_equal(old, np.arange(EXPERTS, dtype=np.int32) % LOGICAL),
        "base must be 384+64",
    )
    _need(t.min() >= 0 and t.max() < LOGICAL, "logical expert out of range")
    _need(
        all(np.bincount(row, minlength=LOGICAL).min() > 0 for row in t),
        "missing logical expert",
    )
    _need(
        np.all(np.diff(np.sort(t.reshape(LAYERS, RANKS, LOCAL), axis=2), axis=2) > 0),
        "two copies on a single rank",
    )
    src = np.arange(LOGICAL, dtype=np.int32)
    for j in range(EXPERTS - LOGICAL):
        src[j] = min(
            (j, j + LOGICAL),
            key=lambda k: (k // LOCAL != rank, k // LOCAL // 8 != rank // 8, k),
        )
    first = rank * LOCAL
    moves = [
        [
            (int(slot), *divmod(int(src[row[slot]]), LOCAL))
            for slot in np.flatnonzero(row != old[first : first + LOCAL])
        ]
        for row in t[:, first : first + LOCAL]
    ]
    return t, moves


def _panel(pair, shape):
    w, s = pair
    n, k = shape
    stride = (n * k * 2 * 8704, k * 2 * 8704, 2 * 8704, 8704, 1)
    prefix = (LOCAL, n, k, 2)
    _need(
        w.dtype == torch.int8 and s.dtype == torch.int32 and w.device == s.device,
        "panel dtype or device",
    )
    _need(
        tuple(w.shape) == prefix + (8192,) and tuple(s.shape) == prefix + (128,),
        "panel dimensions",
    )
    _need(
        w.stride() == stride
        and s.stride() == tuple(i // 4 for i in stride[:-1]) + (1,),
        "panel stride",
    )
    a, b = w.untyped_storage(), s.untyped_storage()
    _need(
        a.data_ptr() == b.data_ptr() == w.data_ptr()
        and w.data_ptr() != 0
        and w.data_ptr() % 16 == 0
        and w.storage_offset() == 0
        and s.storage_offset() == 2048
        and s.data_ptr() == w.data_ptr() + 8192
        and a.nbytes() == b.nbytes() == LOCAL * stride[0],
        "expected exact interleaved weight and SFA storage",
    )
    words = stride[0] // 4
    return w.view(torch.int32).as_strided((LOCAL, words), (words, 1))


def _panels(modules, device):
    _need(set(modules) == set(range(LAYERS)), "need exactly layers 0..39")
    arrays, spans = [], []
    for j in range(LAYERS):
        ex = modules[j]
        _need(
            getattr(ex, "layer_id", j) == j and getattr(ex, "_ppu_mega_panels", True),
            "layer or layout mismatch",
        )
        pairs = (ex.mega_l1_weights, ex.mega_l2_weights)
        views = tuple(_panel(v, shape) for v, shape in zip(pairs, SHAPES))
        for name, (w, _), v in zip(("w13_weight", "w2_weight"), pairs, views):
            _need(v.device == device and v.is_contiguous(), "projection device")
            if hasattr(ex, name):
                ref = getattr(ex, name)
                _need(
                    ref.data_ptr() == w.data_ptr()
                    and ref.shape == w.shape
                    and ref.stride() == w.stride()
                    and ref.dtype == w.dtype
                    and ref.device == device,
                    "stale weight alias",
                )
            spans.append((v.data_ptr(), v.data_ptr() + 4 * v.numel()))
        arrays.append(views)
    spans.sort()
    _need(
        all(a[1] <= b[0] for a, b in zip(spans, spans[1:])), "overlapping projections"
    )
    return arrays


def _split(t):
    return tuple(
        a.view(LOCAL, w) for a, w in zip(t.split([LOCAL * w for w in WIDTHS]), WIDTHS)
    )


def _peers(handle, storage, rank):
    # These are mappings in this process. Never compare VA values across hosts.
    ptr = list(handle.buffer_ptrs)
    _need(
        len(ptr) == RANKS
        and all(ptr)
        and len(set(ptr)) == RANKS
        and ptr[rank] == storage.data_ptr(),
        "incomplete or aliased snapshot peer map",
    )
    ordered = sorted(ptr)
    _need(
        all(a + SNAPSHOT_BYTES <= b for a, b in zip(ordered, ordered[1:])),
        "overlapping snapshot views",
    )
    peers = []
    for i, p in enumerate(ptr):
        v = handle.get_buffer(i, (WORDS,), torch.int32)
        _need(
            v.device == storage.device
            and v.data_ptr() == p
            and v.is_contiguous()
            and v.shape == (WORDS,)
            and v.dtype == torch.int32,
            "peer view mismatch",
        )
        peers.append(_split(v))
    return peers


def _equal(a, b, mask, flag):
    _need(
        a.numel() == b.numel() and a.numel() <= mask.numel(), "unexpected packet size"
    )
    tmp = mask[: a.numel()]
    torch.ne(a, b, out=tmp)
    torch.any(tmp, out=flag)


def _snapshot(views, local, mask, flags):
    for p, (src, dst) in enumerate(zip(views, local)):
        dst.copy_(src)
        for i in range(LOCAL):
            _equal(src[i], dst[i], mask, flags[p * LOCAL + i])


def _originals(peers, rank, mask, flags):
    # Compare *all* 64 initial replicas against their canonical copies while
    # the entire layer is immutable, including those dropped by the new plan.
    flags.zero_()
    for i in range(max(0, LOGICAL - rank * LOCAL), LOCAL):
        r, k = divmod(rank * LOCAL + i - LOGICAL, LOCAL)
        for p in range(2):
            _equal(peers[rank][p][i], peers[r][p][k], mask, flags[p * LOCAL + i])


def _pull(views, peers, moves):
    for i, r, k in moves:
        for p, dst in enumerate(views):
            # One peer-load kernel, including the shared K32 scale payload.
            torch.bitwise_or(peers[r][p][k], 0, out=dst[i])


def _verify(views, peers, expected, mask, flags):
    # Verify every slot against the canonical input, independently of _plan.
    for i, e in enumerate(expected):
        r, k = divmod(int(e), LOCAL)
        for p, dst in enumerate(views):
            _equal(dst[i], peers[r][p][k], mask, flags[p * LOCAL + i])


@torch.inference_mode()
def migrate(modules, base, targets, rank, group):
    """Migrate all layers. Never publish graph LUTs here."""
    _need(
        group.size() == RANKS and dist.get_world_size(group) == RANKS, "requires EP16"
    )
    device = torch.device("cuda", torch.cuda.current_device())
    ctrl = (
        torch.device("cpu")
        if "gloo" in str(dist.get_backend(group)).lower()
        else device
    )
    vote = torch.zeros(1, dtype=torch.int32, device=ctrl)

    def agreed(stage, fn, flags=None):
        result = error = None
        try:
            result = fn()
            if flags is None:
                vote.zero_()
            else:
                vote.copy_(flags.any().to(torch.int32).reshape(1))
            torch.cuda.synchronize()
        except Exception as exc:
            error = exc
            vote.fill_(1)
        dist.all_reduce(vote, group=group)
        failures = int(vote.item())
        if failures:
            raise RuntimeError(
                f"EP16 PULL49 failed at {stage} on {failures} ranks; stop all workers"
            ) from error
        return result

    def preflight():
        _need(
            rank == group.rank() == dist.get_rank(group) and 0 <= rank < RANKS,
            "rank mismatch",
        )
        _need(not torch.cuda.is_current_stream_capturing(), "graph capture active")
        import torch.distributed._symmetric_memory as sm

        target, moves = _plan(base, targets, rank)
        panels = _panels(modules, device)
        _need(
            torch.cuda.mem_get_info()[0]
            >= SNAPSHOT_BYTES + max(WIDTHS) + 2 * 1024 * 1024,
            "insufficient free memory",
        )
        return sm, target, moves, panels, torch.from_numpy(target.copy()).to(ctrl)

    sm, target, moves, panels, target_ref = agreed("preflight", preflight)
    dist.broadcast(target_ref, src=dist.get_global_rank(group, 0), group=group)
    agreed(
        "target agreement",
        lambda: _need(
            np.array_equal(target_ref.cpu().numpy(), target), "target disagreement"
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

    handle, peers = agreed("rendezvous", rendezvous)
    for j, views in enumerate(panels):
        agreed(
            f"snapshot {j}",
            lambda: _snapshot(views, peers[rank], mask, flags),
            flags,
        )
        agreed(
            f"originals {j}",
            lambda: _originals(peers, rank, mask, flags),
            flags,
        )
        expected = target[j, rank * LOCAL : (rank + 1) * LOCAL]

        def apply_verify():
            _pull(views, peers, moves[j])
            torch.cuda.synchronize()
            _verify(views, peers, expected, mask, flags)

        # Last vote fences all peer reads before anyone may reuse the snapshot.
        agreed(f"verify {j}", apply_verify, flags)
    # Keep peer mappings and snapshot storage alive through synchronization.
    torch.cuda.synchronize()
