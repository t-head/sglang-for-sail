# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for EngramEmbedding block-32 e8m0, per-channel f32, and int8 payload loads."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from sglang.srt.arg_groups.engram_config import (
    EngramConfig,
    EngramLookup,
    EngramPlacement,
    EngramReplication,
)
from sglang.srt.layers import engram as engram_mod
from sglang.srt.layers.engram import EngramEmbedding, _scale_region_bytes
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

DIM = 256
BLOCK = 32


class _FakeHostTable:
    """Stands in for _HostTable in CPU tests: no mmap, no pinning, no barrier."""

    def __init__(self, layout: str):
        self.replication = (
            EngramReplication.PER_NODE if layout == "shared" else EngramReplication.NONE
        )
        self.dirty = False
        self.finished = []

    def finish_load(self, label: str):
        self.finished.append(label)


def _engram(
    total_rows: int,
    row_start: int = 0,
    rows: int | None = None,
    host_layout: str | None = None,
) -> EngramEmbedding:
    rows = total_rows if rows is None else rows
    tp_size = total_rows // rows
    tp_rank = row_start // rows
    cfg = EngramConfig(
        placement=EngramPlacement.GPU,
        lookup=EngramLookup.ALL_REDUCE,
        replication=EngramReplication.NONE,
    )
    with (
        mock.patch.object(engram_mod, "resolve_engram_config", return_value=cfg),
        mock.patch.object(
            engram_mod,
            "get_parallel",
            return_value=SimpleNamespace(tp_size=tp_size, tp_rank=tp_rank),
        ),
    ):
        embed = EngramEmbedding(
            total_rows,
            DIM,
            layer_id=0,
            column_bounds=(0, total_rows),
        )
    embed.weight.data.zero_()
    embed.scale.data.view(torch.uint8).zero_()
    embed._scale_f32.zero_()
    if host_layout is not None:
        embed.host_table = _FakeHostTable(host_layout)
        if host_layout == "shared":
            embed.weight = nn.Parameter(
                torch.zeros(total_rows, DIM, dtype=torch.float8_e4m3fn),
                requires_grad=False,
            )
            scale_bytes = torch.zeros(
                _scale_region_bytes(total_rows, DIM), dtype=torch.uint8
            )
            embed.scale = nn.Parameter(
                scale_bytes[: total_rows * (DIM // BLOCK)]
                .view(torch.float8_e8m0fnu)
                .view(total_rows, DIM // BLOCK),
                requires_grad=False,
            )
            embed._scale_f32 = scale_bytes.view(torch.float32)[:total_rows]
    return embed


def _rows(embed: EngramEmbedding, ids: list[int]) -> torch.Tensor:
    return embed._owned_rows(torch.tensor(ids, dtype=torch.int64))


class TestEngramLoadRows(CustomTestCase):
    def test_block_scale_lookup(self):
        embed = _engram(4)
        embed.weight.data.copy_(torch.full((4, DIM), 2.0).to(torch.float8_e4m3fn))
        embed.scale.data.view(torch.uint8).fill_(127)  # e8m0 127 is 2**0
        out = _rows(embed, [0, 3, 4])
        self.assertEqual(out.dtype, torch.bfloat16)
        expected = torch.full((DIM,), 2.0, dtype=torch.bfloat16)
        self.assertTrue(torch.equal(out[0], expected))
        self.assertTrue(torch.equal(out[1], expected))
        self.assertTrue(torch.equal(out[2], torch.zeros(DIM, dtype=torch.bfloat16)))

    def test_per_channel_scale_load(self):
        embed = _engram(4)
        embed.weight.data.copy_(torch.full((4, DIM), 2.0).to(torch.float8_e4m3fn))
        embed._load_rows(embed.scale, torch.full((4, 1), 3.5))
        self.assertTrue(embed._per_channel_scale)
        self.assertTrue(torch.equal(embed._scale_f32, torch.full((4,), 3.5)))
        out = _rows(embed, [1])
        self.assertTrue(
            torch.equal(out[0], torch.full((DIM,), 7.0, dtype=torch.bfloat16))
        )

    def test_int8_payload_load(self):
        embed = _engram(4)
        embed._load_rows(embed.scale, torch.full((4, 1), 3.5))
        embed._load_rows(embed.weight, torch.full((4, DIM), 5, dtype=torch.int8))
        self.assertTrue(embed._int8_payload)
        out = _rows(embed, [0])
        self.assertTrue(
            torch.equal(out[0], torch.full((DIM,), 17.5, dtype=torch.bfloat16))
        )

    def test_staging_views_follow_active_scale_format(self):
        embed = _engram(4)
        w_view, s_view = embed.staging_views()
        self.assertEqual(w_view.shape, (4, DIM))
        self.assertEqual(s_view.shape, (4, DIM // BLOCK))

        embed._load_rows(embed.scale, torch.full((4, 1), 2.5))
        w_view, s_view = embed.staging_views()
        self.assertEqual(w_view.shape, (4, DIM))
        self.assertEqual(s_view.shape, (4, 4))

    def test_formats_coexist_across_tables(self):
        blockwise = _engram(4)
        blockwise.weight.data.copy_(torch.full((4, DIM), 2.0).to(torch.float8_e4m3fn))
        blockwise.scale.data.view(torch.uint8).fill_(127)
        channelwise = _engram(4)
        channelwise._load_rows(channelwise.scale, torch.full((4, 1), 3.5))
        channelwise._load_rows(
            channelwise.weight, torch.full((4, DIM), 2.0).to(torch.float8_e4m3fn)
        )
        self.assertFalse(blockwise._per_channel_scale)
        self.assertTrue(channelwise._per_channel_scale)
        self.assertTrue(
            torch.equal(
                _rows(blockwise, [0])[0],
                torch.full((DIM,), 2.0, dtype=torch.bfloat16),
            )
        )
        self.assertTrue(
            torch.equal(
                _rows(channelwise, [0])[0],
                torch.full((DIM,), 7.0, dtype=torch.bfloat16),
            )
        )

    def test_reload_switches_format(self):
        embed = _engram(4)
        embed._load_rows(embed.scale, torch.full((4, 1), 3.5))
        self.assertTrue(embed._per_channel_scale)
        blocks = torch.zeros(4, DIM // BLOCK, dtype=torch.uint8)
        embed._load_rows(embed.scale, blocks.view(torch.float8_e8m0fnu))
        self.assertFalse(embed._per_channel_scale)

    def test_unknown_layout_rejected(self):
        embed = _engram(4)
        with self.assertRaises(ValueError):
            embed._load_rows(embed.scale, torch.ones(4, 2))
        with self.assertRaises(ValueError):
            embed._load_rows(embed.weight, torch.ones(4, DIM))

    def test_scale_region_fits_both_formats(self):
        self.assertEqual(_scale_region_bytes(5, 256), 40)
        self.assertEqual(_scale_region_bytes(5, 64), 20)
        for rows in (0, 1, 3, 7):
            self.assertEqual(_scale_region_bytes(rows, 64) % 4, 0)

    def test_shared_layout_writes_only_own_rows(self):
        embed = _engram(8, row_start=4, rows=2, host_layout="shared")
        embed._load_rows(embed.scale, torch.full((8, 1), 0.5))
        embed._load_rows(
            embed.weight, torch.full((8, DIM), 3.0).to(torch.float8_e4m3fn)
        )
        self.assertTrue(embed._per_channel_scale)
        self.assertTrue(embed.host_table.dirty)
        self.assertTrue(torch.equal(embed._scale_f32[4:6], torch.full((2,), 0.5)))
        self.assertTrue(torch.equal(embed._scale_f32[:4], torch.zeros(4)))
        self.assertTrue(embed.weight.data[4:6].float().eq(3.0).all())
        self.assertTrue(embed.weight.data[:4].float().eq(0.0).all())
        embed.finish_load("layer 7")
        self.assertEqual(embed.host_table.finished, ["layer 7"])

    def test_per_rank_layout_keeps_block_scales(self):
        embed = _engram(8, row_start=4, rows=2, host_layout="per_rank")
        blocks = torch.full((8, DIM // BLOCK), 127, dtype=torch.uint8)
        embed._load_rows(embed.scale, blocks.view(torch.float8_e8m0fnu))
        self.assertFalse(embed._per_channel_scale)
        self.assertTrue(embed.scale.data.view(torch.uint8).eq(127).all())
        embed._load_rows(embed.scale, torch.full((8, 1), 0.25))
        self.assertTrue(embed._per_channel_scale)
        self.assertTrue(torch.equal(embed._scale_f32, torch.full((2,), 0.25)))

    def test_bf16_row_scale_is_widened(self):
        embed = _engram(4)
        embed._load_rows(embed.scale, torch.full((4,), 2.5, dtype=torch.bfloat16))
        self.assertTrue(embed._per_channel_scale)
        self.assertTrue(torch.equal(embed._scale_f32, torch.full((4,), 2.5)))

    def test_int8_payload_keeps_bytes_and_resets(self):
        embed = _engram(4)
        payload = torch.tensor([[-128, 127, 0, 1] * (DIM // 4)] * 4, dtype=torch.int8)
        embed._load_rows(embed.weight, payload)
        self.assertTrue(embed._int8_payload)
        self.assertTrue(torch.equal(embed.weight.data.view(torch.int8), payload))
        embed._load_rows(embed.weight, torch.zeros(4, DIM, dtype=torch.float8_e4m3fn))
        self.assertFalse(embed._int8_payload)


if __name__ == "__main__":
    unittest.main()
