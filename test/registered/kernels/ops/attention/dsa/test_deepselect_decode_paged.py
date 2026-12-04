"""Decode PAGED top-k on the PPU wheel: selection plus one slot gather.

Pins ``topk_transform_paged_slots`` against a torch reference: physical
page_size=1 slot output, ``-1`` padding, multiple request owners, empty and
short rows, the topk contract bounds, the owner bounds guard, and the
unsupported-layout fallback. Also pins ``ds.topk_page_transform`` fused wheel
dispatch and older-wheel fallback.
"""

import unittest
from unittest.mock import patch

import torch

import sglang.kernels.ops.attention.deep_select as ds
from sglang.kernels.ops.attention.dsa.deep_select import topk_transform_paged_slots
from sglang.srt.utils import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=90, suite="extra-test-1-gpu-ppu")

_WHEEL_READY = is_sail() and torch.cuda.is_available() and ds._wheel_available()


def _distinct_rows(rows, width, device, seed):
    # Sample distinct finite bf16 values so the selected sets are unambiguous.
    bits = torch.arange(1 << 16, dtype=torch.int32, device=device).to(torch.int16)
    values = bits.view(torch.bfloat16)
    # +0.0 and -0.0 compare equal; drop zero so slot comparisons cannot flake
    # on a tie between two different columns.
    values = values[torch.isfinite(values) & (values != 0)]
    gen = torch.Generator(device=device).manual_seed(seed)
    picks = torch.stack(
        [
            torch.randperm(values.numel(), generator=gen, device=device)[:width]
            for _ in range(rows)
        ]
    )
    return values[picks]


def _reference(scores, lengths, topk, page_table, req_idx):
    rows = scores.shape[0]
    out = torch.full((rows, topk), -1, dtype=torch.int32, device=scores.device)
    for row in range(rows):
        n = int(lengths[row])
        if n <= 0:
            continue
        take = min(topk, n)
        cols = torch.topk(scores[row, :n], take, sorted=False).indices
        out[row, :take] = page_table[req_idx[row], cols]
    return out


def _reference_page(scores, seq_lens, page_tables, topk, page_size):
    rows = scores.shape[0]
    device = scores.device
    raw = torch.full((rows, topk), -1, dtype=torch.int32, device=device)
    for row in range(rows):
        n = int(seq_lens[row])
        if n > 0:
            take = min(topk, n)
            raw[row, :take] = torch.topk(
                scores[row, :n], take, sorted=False
            ).indices.to(torch.int32)
    cols = raw.to(torch.int64).clamp_min(0)
    slots = page_tables.gather(1, cols // page_size) * page_size + cols % page_size
    return torch.where(raw >= 0, slots, torch.full_like(slots, -1)).to(torch.int32)


@unittest.skipUnless(_WHEEL_READY, "requires the deep_select wheel on a PPU device")
class TestDeepSelectDecodePaged(CustomTestCase):
    def _check(self, rows, width, topk=2048, reqs=2):
        device = torch.device("cuda")
        scores = _distinct_rows(rows, width, device, seed=rows + width + topk)
        lengths = torch.tensor(
            [width if row % 3 else width // 2 for row in range(rows)],
            dtype=torch.int32,
            device=device,
        )
        lengths[0] = min(topk - 1, width)  # short row: partial -1 padding
        req_idx = (torch.arange(rows, device=device, dtype=torch.int32) % reqs).to(
            torch.int32
        )
        page_table = (
            torch.arange(reqs * width, dtype=torch.int32, device=device).reshape(
                reqs, width
            )
            + 1000
        )

        got = topk_transform_paged_slots(scores, lengths, topk, page_table, req_idx)
        self.assertIsNotNone(got)
        self.assertEqual(got.shape, (rows, topk))
        self.assertEqual(got.dtype, torch.int32)
        expected = _reference(scores, lengths, topk, page_table, req_idx)
        for row in range(rows):
            valid = got[row] != -1
            exp_valid = expected[row] != -1
            self.assertTrue(torch.equal(valid, exp_valid))
            self.assertTrue(
                torch.equal(
                    got[row][valid].sort().values,
                    expected[row][exp_valid].sort().values,
                )
            )
            if bool(valid.any()):
                self.assertTrue(
                    bool(
                        (
                            (got[row][valid] >= 1000)
                            & (got[row][valid] < 1000 + reqs * width)
                        ).all()
                    )
                )

    def test_matches_torch_reference(self):
        for rows, width in [(1, 8192), (5, 8192), (5, 32768), (32, 32768)]:
            with self.subTest(rows=rows, width=width):
                self._check(rows, width)

    def test_topk_contract_bounds(self):
        self._check(2, 8192, topk=1)
        self._check(2, 8192, topk=4096)

    def test_empty_rows(self):
        device = torch.device("cuda")
        scores = _distinct_rows(3, 8192, device, seed=7)
        lengths = torch.zeros(3, dtype=torch.int32, device=device)
        req_idx = torch.zeros(3, dtype=torch.int32, device=device)
        page_table = torch.arange(8192, dtype=torch.int32, device=device).unsqueeze(0)
        got = topk_transform_paged_slots(scores, lengths, 2048, page_table, req_idx)
        self.assertIsNotNone(got)
        self.assertTrue(bool((got == -1).all()))

    def test_unsupported_layout_returns_none(self):
        device = torch.device("cuda")
        # 8190 bf16 columns give a 16380 B row stride, not a multiple of the
        # wheel run, so the entry must decline instead of copying the matrix.
        scores = torch.zeros((2, 8190), dtype=torch.bfloat16, device=device)
        lengths = torch.full((2,), 8190, dtype=torch.int32, device=device)
        req_idx = torch.zeros(2, dtype=torch.int32, device=device)
        page_table = torch.zeros((1, 8190), dtype=torch.int32, device=device)
        self.assertIsNone(
            topk_transform_paged_slots(scores, lengths, 2048, page_table, req_idx)
        )

    def test_owner_bounds_guard(self):
        from sglang.srt.environ import envs
        from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
            _deepselect_decode_slots,
        )

        device = torch.device("cuda")
        scores = _distinct_rows(2, 8192, device, seed=11)
        lengths = torch.full((2,), 8192, dtype=torch.int32, device=device)
        page_table = torch.zeros((1, 8192), dtype=torch.int32, device=device)
        # Two owners but a single page-table row: the gather would read past
        # the table, so the dispatch must decline before reaching device code.
        cu = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
        with envs.SGLANG_DSA_DEEPSELECT_DECODE.override(True):
            self.assertIsNone(
                _deepselect_decode_slots(scores, lengths, 2048, page_table, cu)
            )

    def test_owner_index_out_of_range_is_masked(self):
        device = torch.device("cuda")
        scores = _distinct_rows(2, 8192, device, seed=13)
        lengths = torch.full((2,), 8192, dtype=torch.int32, device=device)
        # The second row names an owner the table does not have; the gather
        # must mask that row to -1 instead of reading past the table.
        req_idx = torch.tensor([0, 1], dtype=torch.int32, device=device)
        page_table = torch.arange(8192, dtype=torch.int32, device=device).unsqueeze(0)
        got = topk_transform_paged_slots(scores, lengths, 2048, page_table, req_idx)
        self.assertIsNotNone(got)
        self.assertTrue(bool((got[1] == -1).all()))
        self.assertTrue(bool((got[0] != -1).any()))

    def test_topk_page_transform_uses_fused_wheel_and_falls_back(self):
        from deep_select import interface as wheel

        device, rows, width, topk, page_size = torch.device("cuda"), 5, 4096, 128, 64
        scores = _distinct_rows(rows, width, device, seed=17)
        seq_lens = torch.tensor(
            [4096, 2048, 128, 17, 0], dtype=torch.int32, device=device
        )
        page_tables = torch.randint(
            0, 32, (rows, width // page_size), device=device, dtype=torch.int32
        )
        expected = _reference_page(scores, seq_lens, page_tables, topk, page_size)

        fused = getattr(wheel, "topk_page_transform", None)
        orig_fallback = ds._wheel_page_transform
        if fused is not None:
            calls = {"fused": 0, "fallback": 0}

            def spy_fused(*args, **kwargs):
                calls["fused"] += 1
                return fused(*args, **kwargs)

            def spy_fallback(*args, **kwargs):
                calls["fallback"] += 1
                return orig_fallback(*args, **kwargs)

            with (
                patch.object(wheel, "topk_page_transform", side_effect=spy_fused),
                patch.object(ds, "_wheel_page_transform", side_effect=spy_fallback),
            ):
                out = torch.full((rows, topk), -999, dtype=torch.int32, device=device)
                got = ds.topk_page_transform(
                    scores,
                    topk,
                    page_table=page_tables,
                    page_size=page_size,
                    end=seq_lens,
                    sorted_index=True,
                    output_idx=out,
                )
            self.assertEqual(got.data_ptr(), out.data_ptr())
            self.assertEqual(calls, {"fused": 1, "fallback": 0})
            self.assertTrue(
                torch.equal(got.sort(dim=-1).values, expected.sort(dim=-1).values)
            )

        # Simulate an older wheel that does not expose topk_page_transform.
        fb_calls = 0

        def spy_fb_only(*args, **kwargs):
            nonlocal fb_calls
            fb_calls += 1
            return orig_fallback(*args, **kwargs)

        with (
            patch.object(wheel, "topk_page_transform", None, create=True),
            patch.object(ds, "_wheel_page_transform", side_effect=spy_fb_only),
        ):
            got_fb = ds.topk_page_transform(
                scores,
                topk,
                page_table=page_tables,
                page_size=page_size,
                end=seq_lens,
            )
        self.assertEqual(fb_calls, 1)
        self.assertTrue(
            torch.equal(got_fb.sort(dim=-1).values, expected.sort(dim=-1).values)
        )


if __name__ == "__main__":
    unittest.main()
