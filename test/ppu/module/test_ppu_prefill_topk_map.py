"""Same-operand PPU regressions for the opt-in prefill TopK map."""

import pytest
import torch
from sglang.kernels.ops.attention.dsa import ppu_prefill_topk_map
from sglang.srt.utils import get_device_sm, is_sail

pytestmark = pytest.mark.skipif(
    not is_sail() or get_device_sm() != 89,
    reason="Requires an M890 PPU",
)


@pytest.mark.parametrize(
    "rows,width,requests", [(4096, 131072, 2), (4097, 131072, 2), (8126, 114622, 1)]
)
def test_map_matches_rank_local_torch_mapping(rows, width, requests):
    generator = torch.Generator(device="cuda").manual_seed(261122)
    raw = torch.randint(
        -1, width, (rows, 2048), dtype=torch.int32, device="cuda", generator=generator
    )
    raw[0, :5] = torch.tensor(
        [-1, 0, width - 1, -7, 0], dtype=torch.int32, device="cuda"
    )
    raw[-1, -4:] = torch.tensor(
        [width - 1, 0, -1, -7], dtype=torch.int32, device="cuda"
    )
    owners = torch.arange(rows, device="cuda", dtype=torch.int32).remainder_(requests)
    storage = torch.empty((requests, width + 17), dtype=torch.int32, device="cuda")
    pages = storage[:, :width]
    columns = torch.arange(width, dtype=torch.int32, device="cuda")
    for rank in range(requests):
        pages[rank].copy_((columns * 73 + rank * 12347).remainder_(1222336))
    expected = pages[owners.long().unsqueeze(1), raw.clamp_min(0).long()]
    expected.masked_fill_(raw < 0, -1)
    actual = torch.empty_like(raw)
    assert ppu_prefill_topk_map.try_map_raw(raw, owners, pages, actual)
    assert torch.equal(actual, expected)
