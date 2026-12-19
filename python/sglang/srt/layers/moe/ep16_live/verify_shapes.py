"""Single transition guard. No profiling or validation inside a captured graph."""

import numpy as np
import torch


@torch.no_grad()
def verify_shape(modules, entries, original, replacement, rank, device, n):
    assert n in (32, 64, 128, 512, 1024) and len(entries) == 40
    rng = np.random.default_rng(1619 + rank)
    x = torch.from_numpy(rng.standard_normal((n, 5120), dtype=np.float32)).to(
        device=device, dtype=torch.bfloat16
    )
    ids = torch.from_numpy(((np.arange(n * 6) + rank * 13) % 448).reshape(n, 6)).to(
        device
    )
    # Exercise graph padding and the final row-key rollover when n exceeds 256.
    ids[-1, :] = -1
    weights = torch.from_numpy(np.full((n, 6), 1 / 6, dtype=np.float32)).to(device)
    weights[-1, :] = 0
    rows = torch.arange(n, device=device)[:, None] % 256
    y = torch.empty_like(x)
    fused = torch.empty_like(x)
    snap = torch.empty_like(ids) if n == 1024 else None
    good = torch.ones((), device=device, dtype=torch.bool)
    for j in range(40):
        experts = modules[j]
        buf, kernel, dispatch, kwargs = entries[j]
        assert "snapshot" not in kwargs and "remap" not in kwargs

        def prepare(physical):
            dispatch(
                x,
                physical.contiguous(),
                weights,
                buf.x,
                buf.x_sf,
                buf.topk_idx,
                buf.topk_weights,
                n,
                group_size=32,
                mma_type=buf.mma_type,
            )

        prepare(original[j][rows, ids])
        kernel(y, experts.mega_l1_weights, experts.mega_l2_weights, buf, **kwargs)
        prepare(ids)
        if snap is not None:
            snap.fill_(-2)
        kernel(
            fused,
            experts.mega_l1_weights,
            experts.mega_l2_weights,
            buf,
            remap=replacement[j],
            snapshot=snap,
            **kwargs,
        )
        if snap is not None:
            good &= (snap == ids).all()
        good &= (buf.topk_idx[:n] == replacement[j][rows, ids]).all()
        good &= (y.view(torch.uint8) == fused.view(torch.uint8)).all()
        good &= torch.isfinite(fused).all() & (fused != 0).any()
    return good.to(torch.int32)
