"""PPU correctness tests for native BF16 paged Top-K over compact page tables."""

import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.attention.dsv4.topk import topk_transform_paged_v2_bf16
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
    DSATopKBackend,
    TopkTransformMethod,
)
from sglang.srt.utils import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=90, suite="extra-test-1-gpu-ppu")


def _device() -> torch.device:
    if not (is_sail() and torch.accelerator.is_available()):
        raise unittest.SkipTest("PPU accelerator is required")
    return torch.accelerator.current_accelerator()


def _bf16_ordered_keys(scores: torch.Tensor) -> torch.Tensor:
    raw = scores.view(torch.int16).int() & 0xFFFF
    keys = raw ^ torch.where((raw & 0x8000) != 0, 0xFFFF, 0x8000)
    return torch.where((raw & 0x7FFF) > 0x7F80, 0xFFFF, keys)


def _check_logical_selection(
    scores: torch.Tensor, lengths: torch.Tensor, indices: torch.Tensor
) -> None:
    idx = indices.long()
    valid = idx >= 0
    assert bool(((idx == -1) | (valid & (idx < lengths[:, None]))).all()), "bounds"
    assert torch.equal(valid.sum(1), lengths.clamp(max=indices.shape[1]).long()), "count"
    sorted_idx = idx.sort(1).values
    assert bool(
        ((sorted_idx[:, 1:] != sorted_idx[:, :-1]) | (sorted_idx[:, 1:] == -1)).all()
    ), "duplicate"

    keys = _bf16_ordered_keys(scores).float()
    pad = torch.arange(scores.shape[1], device=scores.device)[None, :] >= lengths[:, None]
    expected = keys.masked_fill(pad, -torch.inf).topk(indices.shape[1], dim=1).values
    expected = expected.sort(1).values
    actual = keys.gather(1, idx.clamp_min(0)).masked_fill(~valid, -torch.inf)
    assert torch.equal(actual.sort(1).values, expected), "ordered-key multiset mismatch"


def _make_unique_page_table(
    rows: int, num_pages: int, device: torch.device, seed: int = 0
) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(num_pages + 1024, generator=gen, dtype=torch.int32)
    base = perm[:num_pages].to(device)
    shifts = torch.arange(rows, dtype=torch.int32, device=device)[:, None]
    return base[
        (torch.arange(num_pages, device=device)[None, :] + shifts) % num_pages
    ].contiguous()


def _check_physical_selection(
    scores: torch.Tensor,
    lengths: torch.Tensor,
    page_table: torch.Tensor,
    page_size: int,
    phys_indices: torch.Tensor,
) -> None:
    rows, num_pages = page_table.shape
    pt1 = (
        page_table.unsqueeze(-1) * page_size
        + torch.arange(page_size, dtype=torch.int32, device=scores.device)
    ).reshape(rows, num_pages * page_size)
    logical = torch.full_like(phys_indices, -1)
    for r in range(rows):
        inv = {
            int(slot): pos
            for pos, slot in enumerate(pt1[r, : int(lengths[r])].tolist())
        }
        for j, slot in enumerate(phys_indices[r].tolist()):
            if slot == -1:
                continue
            assert slot in inv, f"row {r} slot {slot} not in valid physical slots"
            logical[r, j] = inv[slot]
    _check_logical_selection(scores, lengths, logical)


class TestTopKV2BF16(CustomTestCase):
    def test_variable_lengths_and_regimes(self):
        device = _device()
        lens_list = [
            0, 1, 17, 2047, 2048, 2049, 4096, 8191, 8192, 8193,
            16384, 16385, 32768, 65536, 131072,
        ]
        rows, width, topk = len(lens_list), 131072, 2048
        for page_size in (1, 16, 64):
            with self.subTest(page_size=page_size):
                torch.manual_seed(123 + page_size)
                scores = torch.randn((rows, width), dtype=torch.bfloat16, device=device)
                lengths = torch.tensor(lens_list, dtype=torch.int32, device=device)
                page_table = _make_unique_page_table(
                    rows, width // page_size, device, seed=page_size
                )

                out_logical = torch.empty((rows, topk), dtype=torch.int32, device=device)
                topk_transform_paged_v2_bf16(
                    scores, lengths, None, out_logical, page_size
                )
                torch.accelerator.synchronize()
                _check_logical_selection(scores, lengths, out_logical)

                out_phys = torch.empty((rows, topk), dtype=torch.int32, device=device)
                topk_transform_paged_v2_bf16(
                    scores, lengths, page_table, out_phys, page_size
                )
                torch.accelerator.synchronize()
                _check_physical_selection(scores, lengths, page_table, page_size, out_phys)

    def test_ties_special_values_and_padded_stride(self):
        device = _device()
        rows, width, stride, topk, page_size = 6, 32768, 32832, 2048, 64
        storage = torch.randn((rows, stride), dtype=torch.bfloat16, device=device)
        scores = storage[:, :width]
        scores[0].fill_(1.5)
        scores[1].fill_(0.0)
        scores[1, 1::2] = -0.0
        scores[1, :100] = 2.0
        scores[2].fill_(float("-inf"))
        scores[2, 10:20] = float("inf")
        scores[2, 30:35] = float("nan")
        scores[2, 100:500] = 3.0
        scores[3].fill_(-1.0)
        scores[3, :500] = 5.0
        scores[3, 500:12500] = 1.0
        lengths = torch.tensor(
            [32768, 32768, 32768, 32768, 123, 0], dtype=torch.int32, device=device
        )
        page_table = _make_unique_page_table(rows, width // page_size, device, seed=99)

        out_phys = torch.empty((rows, topk), dtype=torch.int32, device=device)
        topk_transform_paged_v2_bf16(scores, lengths, page_table, out_phys, page_size)
        torch.accelerator.synchronize()
        _check_physical_selection(scores, lengths, page_table, page_size, out_phys)

    def test_empty_batch_and_backend_parity(self):
        device = _device()
        torch.manual_seed(7)
        rows, width, topk, page_size = 16, 24576, 2048, 64
        scores = torch.randn((rows, width), dtype=torch.bfloat16, device=device)
        lengths = torch.linspace(500, width, rows, dtype=torch.int32, device=device)
        real_pt = _make_unique_page_table(rows, width // page_size, device, seed=7)
        pt1 = (
            real_pt.unsqueeze(-1) * page_size
            + torch.arange(page_size, dtype=torch.int32, device=device)
        ).reshape(rows, width).contiguous()
        cu_q = torch.arange(rows + 1, dtype=torch.int32, device=device)
        meta = SimpleNamespace(
            page_table_1=pt1,
            real_page_table=real_pt,
            page_size=page_size,
            token_to_batch_idx=None,
        )

        with (
            envs.SGLANG_DSA_FUSE_TOPK.override(True),
            envs.SGLANG_OPT_USE_TOPK_V2.override(False),
            envs.SGLANG_DSA_USE_DSV4_BF16_TOPK.override(True),
            envs.SGLANG_PPU_DSA_PAGED_TOPK_BF16.override(True),
        ):
            out_fast = DSATopKBackend.SGL_KERNEL.topk_transform(
                scores,
                lengths,
                topk,
                TopkTransformMethod.PAGED,
                meta,
                cu_seqlens_q_topk=cu_q,
            )
        torch.accelerator.synchronize()
        _check_physical_selection(scores, lengths, real_pt, page_size, out_fast)

        out_empty = torch.empty((0, topk), dtype=torch.int32, device=device)
        topk_transform_paged_v2_bf16(
            scores[:0], lengths[:0], real_pt[:0], out_empty, page_size
        )
        self.assertEqual(out_empty.shape, (0, topk))


if __name__ == "__main__":
    unittest.main()
