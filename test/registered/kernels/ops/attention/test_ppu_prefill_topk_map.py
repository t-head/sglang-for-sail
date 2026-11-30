"""Same-operand PPU regressions for the opt-in prefill TopK map."""

import unittest

import torch
from sglang.kernels.ops.attention.dsa import ppu_prefill_topk_map
from sglang.srt.utils import get_device_sm, is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=30, suite="stage-a-test-1-gpu-ppu")


@unittest.skipUnless(is_sail() and get_device_sm() == 89, "Requires an M890 PPU")
class TestPPUPrefillTopKMap(CustomTestCase):
    def test_matches_rank_local_reference(self):
        for params in [(4096, 131072, 2), (4097, 131072, 2), (8126, 114622, 1)]:
            with self.subTest(shape=params):
                self._check_map(*params)

    def _check_map(self, rows, width, requests):
        generator = torch.Generator(device="cuda").manual_seed(261122)
        raw = torch.randint(
            -1,
            width,
            (rows, 2048),
            dtype=torch.int32,
            device="cuda",
            generator=generator,
        )
        raw[0, :5] = torch.tensor(
            [-1, 0, width - 1, -7, width], dtype=torch.int32, device="cuda"
        )
        raw[-1, -4:] = torch.tensor(
            [width - 1, 0, -1, -7], dtype=torch.int32, device="cuda"
        )
        owners = torch.arange(rows, device="cuda", dtype=torch.int32).remainder_(
            requests
        )
        owners[-2:] = torch.tensor([-1, requests], device=owners.device)
        storage = torch.empty((requests, width + 17), dtype=torch.int32, device="cuda")
        pages = storage[:, :width]
        columns = torch.arange(width, dtype=torch.int32, device="cuda")
        for rank in range(requests):
            pages[rank].copy_((columns * 73 + rank * 12347).remainder_(1222336))
        expected = pages[
            owners.clamp(0, requests - 1).long().unsqueeze(1),
            raw.clamp(0, width - 1).long(),
        ]
        invalid = (raw < 0) | (raw >= width)
        invalid |= ((owners < 0) | (owners >= requests)).unsqueeze(1)
        expected.masked_fill_(invalid, -1)
        actual = torch.empty_like(raw)
        assert ppu_prefill_topk_map.try_map_raw(raw, owners, pages, actual)
        self.assertTrue(torch.equal(actual, expected))
        ppu_prefill_topk_map.map_raw_in_chunks(raw, owners, pages, actual)
        self.assertTrue(torch.equal(actual, expected))


if __name__ == "__main__":
    unittest.main()
