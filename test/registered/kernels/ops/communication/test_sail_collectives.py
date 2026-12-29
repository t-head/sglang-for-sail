# SPDX-License-Identifier: Apache-2.0
"""Check four-rank collectives through the v1.0.1 SGLang group coordinator."""

import tempfile
import unittest
from pathlib import Path

import torch
import torch.multiprocessing as mp

from sglang.srt.distributed import parallel_state
from sglang.srt.runtime_context import SpawnRanks, get_parallel, publish
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=90, suite="extra-test-4-gpu-ppu")

WORLD_SIZE = 4


def _verify_collectives(rank: int, rendezvous: str):
    torch.cuda.set_device(rank)
    publish(
        ServerArgs(
            model_path="dummy", tp_size=WORLD_SIZE, disable_custom_all_reduce=True
        ),
        role="test",
        ranks=SpawnRanks(world_rank=rank, gpu_id=rank),
    )
    parallel_state.init_distributed_environment(
        world_size=WORLD_SIZE,
        rank=rank,
        local_rank=rank,
        distributed_init_method=rendezvous,
        backend="nccl",
        timeout=180,
    )
    try:
        group = get_parallel().world_group
        for width, dtype in (
            (8, torch.float32),
            (6144, torch.float16),
            (16384, torch.bfloat16),
        ):
            # Small integers keep expected sums exact in every dtype. Distinct
            # rows and rank offsets expose both shard and rank ordering errors.
            rows = torch.arange(WORLD_SIZE, device="cuda")[:, None]
            columns = torch.arange(width, device="cuda") % 13
            base = (rows * 4 + columns).to(dtype)
            local = base + rank
            gathered = group.all_gather(local, dim=0)
            expected = torch.cat([base + peer for peer in range(WORLD_SIZE)])
            torch.testing.assert_close(gathered, expected, rtol=0, atol=0)

            total = base * WORLD_SIZE + sum(range(WORLD_SIZE))
            reduced = group.all_reduce(local.clone())
            torch.testing.assert_close(reduced, total, rtol=0, atol=0)
            shard = torch.empty_like(local[:1])
            group.reduce_scatter_tensor(shard, local)
            torch.testing.assert_close(shard, total[rank : rank + 1], rtol=0, atol=0)
    finally:
        parallel_state.destroy_distributed_environment()


class TestSailCollectives(CustomTestCase):
    def test_four_ranks(self):
        with tempfile.TemporaryDirectory() as tmp:
            rendezvous = (Path(tmp) / "store").as_uri()
            mp.spawn(_verify_collectives, args=(rendezvous,), nprocs=WORLD_SIZE)


if __name__ == "__main__":
    unittest.main()
