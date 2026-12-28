"""Isolated transition check. Exercise both projections of all 40 real layers."""

import os

import numpy as np
import torch


@torch.no_grad()
def evaluate(modules, entries, maps, rank, device):
    # 256*6 covers all 448 original physical IDs, including redundant copies.
    # Construct on CPU. Do not touch the model sampler's RNG state.
    rng = np.random.default_rng(1619 + rank)
    x = torch.from_numpy(rng.standard_normal((256, 5120), dtype=np.float32)).to(
        device=device, dtype=torch.bfloat16
    )
    ids = torch.from_numpy(((np.arange(1536) + rank * 13) % 448).reshape(256, 6)).to(
        device
    )
    weights = torch.from_numpy(np.full((256, 6), 1 / 6, dtype=np.float32)).to(device)
    rows = torch.arange(256, device=device)[:, None]
    ref = []
    for j in range(40):
        experts = modules[j]
        buf, kernel, dispatch, kwargs = entries[j]
        physical = maps[j][rows, ids]
        if os.getenv("DG_EP16_INDEX_OUT") == "1":
            direct = torch.empty_like(physical)
            torch.ops.aten.index.Tensor_out(
                maps[j], [rows, ids.to(maps[j].dtype)], out=direct
            )
            assert torch.equal(direct, physical)
            physical = direct
        dispatch(
            x,
            physical.contiguous(),
            weights,
            buf.x,
            buf.x_sf,
            buf.topk_idx,
            buf.topk_weights,
            256,
            group_size=32,
            mma_type=buf.mma_type,
        )
        y = torch.empty_like(x)
        kernel(y, experts.mega_l1_weights, experts.mega_l2_weights, buf, **kwargs)
        assert "snapshot" not in kwargs and "remap" not in kwargs
        dispatch(
            x,
            ids,
            weights,
            buf.x,
            buf.x_sf,
            buf.topk_idx,
            buf.topk_weights,
            256,
            group_size=32,
            mma_type=buf.mma_type,
        )
        snapshot = torch.empty_like(ids)
        fused = torch.empty_like(x)
        kernel(
            fused,
            experts.mega_l1_weights,
            experts.mega_l2_weights,
            buf,
            remap=maps[j],
            snapshot=snapshot,
            **kwargs,
        )
        assert torch.equal(snapshot, ids), ("inline snapshot", rank, j)
        assert torch.equal(buf.topk_idx[:256], physical), ("inline writeback", rank, j)
        assert torch.equal(y, fused), ("inline projection", rank, j)
        ref.append(fused)
    torch.cuda.synchronize()
    return torch.stack(ref)


def check(a, b):
    # CPU comparison avoids any further work on the graph streams.
    a, b = a.cpu().float().numpy(), b.cpu().float().numpy()
    diff = np.abs(a - b)
    return (
        int((a != b).sum()),
        float(diff.max()),
        bool(
            np.isfinite(a).all()
            and np.isfinite(b).all()
            and np.all(a == b)
            and np.any(a)
        ),
    )
