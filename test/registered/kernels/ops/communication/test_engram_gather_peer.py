"""Peer-gather decode policy, shard ownership, and stable graph outputs."""

import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.communication import engram_gather_peer as peer_module
from sglang.test.ci.ci_register import register_cuda_ci, register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")
# backend-specific: SAIL forwards the SM80 byte-decoder/SM89 native-FP8 selector.
register_ppu_ci(est_time=30, suite="extra-test-1-gpu-ppu")

_DIM = 256
_BLOCK = 32
_ROWS = (7, 9, 11)
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _e4m3_value(bits):
    """Independent CPU oracle, without an FP8 device conversion."""
    if bits & 127 == 127:
        return float("nan")
    exponent, mantissa = (bits >> 3) & 15, bits & 7
    value = (
        mantissa / 512.0
        if exponent == 0
        else (1 + mantissa / 8.0) * 2 ** (exponent - 7)
    )
    return -value if bits & 128 else value


class TestEngramGatherPeer(CustomTestCase):
    def _check(self, mxfp4, decode_bytes):
        # Three independently allocated shards on one device exercise the peer
        # address/owner arithmetic. The model E2E supplies actual cross-rank maps.
        rows = sum(_ROWS)
        width = _DIM // 2 if mxfp4 else _DIM
        payload = (
            torch.arange(rows * width).view(rows, width)
            + 13 * torch.arange(rows)[:, None]
        ).to(torch.uint8)
        exps = torch.tensor([120, 123, 127, 129, 132, 134, 121, 130], dtype=torch.uint8)
        scales = torch.stack([exps.roll(i % 8) for i in range(rows)])
        if mxfp4:
            nibbles = torch.stack((payload & 15, payload >> 4), dim=-1).flatten(-2)
            magnitudes = torch.tensor(_E2M1)[(nibbles & 7).long()]
            values = torch.where(nibbles >= 8, -magnitudes, magnitudes)
        else:
            values = torch.tensor([_e4m3_value(i) for i in range(256)])[payload.long()]
        expected_table = (
            values * torch.exp2(scales.float() - 127).repeat_interleave(_BLOCK, dim=1)
        ).to(torch.bfloat16)
        expected_table = torch.where(expected_table == 0, 0.0, expected_table)

        weights, scale_shards, w_bases, s_bases, starts = [], [], [], [], []
        first = 0
        for size in _ROWS:
            weight = payload[first : first + size].cuda()
            scale = scales[first : first + size].cuda()
            weights.append(weight)
            scale_shards.append(scale)
            starts.append(first)
            w_bases.append(weight.data_ptr() - first * width)
            s_bases.append(scale.data_ptr() - first * (_DIM // _BLOCK))
            first += size
        starts.append(torch.iinfo(torch.int64).max)
        w_bases.append(0)
        s_bases.append(0)
        start_tensor = torch.tensor(starts, dtype=torch.int64, device="cuda")
        w_bias = torch.tensor(w_bases, dtype=torch.int64, device="cuda")
        s_bias = torch.tensor(s_bases, dtype=torch.int64, device="cuda")

        for dtype in (torch.int32, torch.int64):
            with self.subTest(mxfp4=mxfp4, decode_bytes=decode_bytes, dtype=dtype):
                # A ragged 11-column tile and a noncontiguous token stride.
                storage = torch.zeros(3, 16, dtype=dtype, device="cuda")
                ids = storage[:, :11]
                ids_cpu = (torch.arange(33).view(3, 11) * 7) % rows
                ids_cpu[0, :6] = torch.tensor([0, 6, 7, 15, 16, 26])
                ids.copy_(ids_cpu)
                out = torch.full(
                    (3, 11, _DIM), float("nan"), dtype=torch.bfloat16, device="cuda"
                )

                def launch():
                    peer_module.engram_gather_peer(
                        ids, out, w_bias, s_bias, start_tensor, _DIM, _BLOCK, mxfp4
                    )

                def check():
                    expected = expected_table[ids_cpu].cuda()
                    torch.testing.assert_close(
                        out, expected, rtol=0, atol=0, equal_nan=True
                    )
                    finite = torch.isfinite(expected)
                    self.assertTrue(
                        torch.equal(
                            out.view(torch.int16)[finite],
                            expected.view(torch.int16)[finite],
                        )
                    )

                with (
                    patch.object(peer_module, "is_sail", return_value=True),
                    patch.object(
                        peer_module,
                        "get_device_sm",
                        return_value=80 if decode_bytes else 89,
                    ),
                ):
                    # The validation script starts this test with an empty JIT cache.
                    launch()
                    check()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        launch()
                    address = out.data_ptr()
                    for shift in (1, 5):
                        ids_cpu = (ids_cpu + shift) % rows
                        ids.copy_(ids_cpu)
                        out.fill_(float("nan"))
                        graph.replay()
                        check()
                        self.assertEqual(out.data_ptr(), address)

    @patch.object(peer_module, "is_sail", new=lambda: True)
    def test_fp8_eight_shard_dispatch(self):
        # Cover the first and last row of every uneven shard in three full tiles.
        starts = (0, 3, 7, 12, 18, 25, 33, 42)
        ends = (*starts[1:], 52)
        boundary_ids = [i for a, b in zip(starts, ends) for i in (a, a + 1, b - 1)]
        start_tensor = torch.tensor(starts, dtype=torch.int64, device="cuda")
        rows = ends[-1]
        payload = (torch.arange(rows, dtype=torch.uint8) + 0x30)[:, None].repeat(
            1, _DIM
        )
        payload[:, 64:66] = torch.tensor([0, 128], dtype=torch.uint8)  # +/- zero
        # E8M0 byte 0 encodes 2**-127, and 255 encodes NaN. Vary the final
        # scale by row so incorrect scale addressing cannot pass unnoticed.
        scales = torch.tensor([0, 255, 127, 128, 125, 126, 130, 129], dtype=torch.uint8)
        scales = scales.repeat(rows, 1)
        scales[:, -1] = torch.arange(rows, dtype=torch.uint8) + 101

        def shards(table, offset):
            parts = []
            for a, b in zip(starts, ends):
                src = table[a:b]
                buf = torch.empty(
                    src.numel() + offset, dtype=torch.uint8, device="cuda"
                )
                parts.append(buf[offset:].view_as(src).copy_(src))
            return parts

        def biases(parts):
            ptrs = [p.data_ptr() - a * p.size(1) for p, a in zip(parts, starts)]
            return torch.tensor(ptrs, dtype=torch.int64, device="cuda")

        weights, sf = shards(payload, 0), shards(scales, 0)
        for dtype in (torch.int32, torch.int64):
            ids = torch.tensor([boundary_ids], dtype=dtype, device="cuda")
            ref = torch.empty((1, 24, _DIM), dtype=torch.bfloat16, device="cuda")
            peer_module.engram_gather_peer(
                ids, ref, biases(weights), biases(sf), start_tensor, _DIM, _BLOCK
            )
            self.assertTrue(torch.isnan(ref[..., 32:64]).all().item())
            self.assertEqual(
                ref[..., 64:66].view(torch.int16).count_nonzero().item(), 0
            )
            # The reference uses dynamic owner search and masked dequantization.
            for cols, w_offset, s_offset in (
                (24, 0, 0),
                (24, 0, 1),
                (24, 1, 0),
                (23, 0, 0),
            ):
                with self.subTest(
                    dtype=dtype, cols=cols, weight=w_offset, scale=s_offset
                ):
                    w = shards(payload, w_offset) if w_offset else weights
                    s = shards(scales, s_offset) if s_offset else sf
                    out = torch.empty(
                        (1, cols, _DIM), dtype=torch.bfloat16, device="cuda"
                    )
                    kernel = peer_module._engram_gather_peer_kernel
                    with patch.object(kernel, "run", wraps=kernel.run) as run:
                        peer_module.engram_gather_peer(
                            ids[:, :cols],
                            out,
                            biases(w),
                            biases(s),
                            start_tensor,
                            _DIM,
                            _BLOCK,
                            aligned_payload=w_offset == 0,
                            aligned_scales=s_offset == 0,
                            static_starts=starts,
                        )
                    args = run.call_args.kwargs
                    aligned = cols == 24 and not w_offset
                    self.assertEqual(args["ALIGNED_FP8"], aligned)
                    self.assertEqual(args["ALIGNED_SCALES"], aligned and not s_offset)
                    self.assertEqual(args["STATIC_STARTS"], starts if aligned else None)
                    self.assertTrue(
                        torch.equal(
                            out.view(torch.int16), ref[:, :cols].view(torch.int16)
                        )
                    )

    def test_refresh_peer_shards(self):
        from sglang.srt.layers.engram import _PeerShards

        # Bypass VMM allocation, but use the real setup and lookup on each remap.
        peer = _PeerShards.__new__(_PeerShards)
        peer.device_id = torch.cuda.current_device()
        peer.dim = peer.row_bytes = _DIM
        peer.mxfp4 = False
        eight = (2, 3, 4, 5, 6, 7, 8, 9)
        kernel = peer_module._engram_gather_peer_kernel
        for sizes, offset in ((eight, 0), (_ROWS, 0), (eight, 1), (eight, 0)):
            with self.subTest(shards=len(sizes), offset=offset):
                buffers, shards, boundary_ids = [], [], []
                start = 0
                for rank, rows in enumerate(sizes):
                    # Each shard stores payload followed by E8M0 scales. One
                    # misaligned allocation must disable the hint for all ranks.
                    pad = offset if rank == 1 else 0
                    raw = torch.full(
                        (rows * (_DIM + _DIM // _BLOCK) + pad,),
                        127,
                        dtype=torch.uint8,
                        device="cuda",
                    )[pad:]
                    raw[: rows * _DIM].view(rows, _DIM).copy_(
                        torch.arange(start, start + rows, device="cuda")[:, None] + 48
                    )
                    buffers.append(raw)
                    shards.append((start, rows))
                    boundary_ids.extend((start, start + rows - 1))
                    start += rows

                peer._set_shards(shards, [buf.data_ptr() for buf in buffers])
                starts = tuple(s for s, _ in shards) if len(sizes) == 8 else None
                self.assertEqual(peer._static_starts, starts)
                self.assertEqual(peer._aligned_payload, not offset)
                self.assertEqual(peer._aligned_scales, not offset)
                # Keep full tiles even with three ranks to isolate owner selection.
                ids = torch.tensor(
                    [boundary_ids + [0, 1] * (8 - len(sizes))], device="cuda"
                )
                ref = torch.empty(
                    (*ids.shape, _DIM), dtype=torch.bfloat16, device="cuda"
                )
                peer_module.engram_gather_peer(
                    ids, ref, peer.w_bias, peer.s_bias, peer.starts, _DIM, _BLOCK
                )
                with patch.object(kernel, "run", wraps=kernel.run) as run:
                    out = peer.lookup(ids)
                args = run.call_args.kwargs
                aligned = peer_module.is_sail() and not offset
                self.assertEqual(args["ALIGNED_FP8"], aligned)
                self.assertEqual(args["ALIGNED_SCALES"], aligned)
                self.assertEqual(args["STATIC_STARTS"], starts if aligned else None)
                self.assertTrue(
                    torch.equal(out.view(torch.int16), ref.view(torch.int16))
                )

    @patch.object(peer_module, "is_sail", new=lambda: True)
    def test_mxfp4_aligned_eight_shard_fallback(self):
        from sglang.srt.layers.engram import _PeerShards

        peer = _PeerShards.__new__(_PeerShards)
        peer.device_id = torch.cuda.current_device()
        peer.dim = _DIM
        peer.row_bytes = _DIM // 2
        peer.mxfp4 = True
        # Two packed rows per shard, followed by their unit E8M0 scales.
        # All FP8 fast-path conditions except the payload format hold.
        starts = tuple(range(0, 16, 2))
        buffers = torch.full(
            (8, 2 * (peer.row_bytes + _DIM // _BLOCK)),
            127,
            dtype=torch.uint8,
            device="cuda",
        )
        ids = torch.arange(16, device="cuda").view(1, 16)
        buffers[:, : 2 * peer.row_bytes].view(8, 2, peer.row_bytes).copy_(
            ids.view(8, 2, 1) + 0x20
        )
        peer._set_shards([(s, 2) for s in starts], [b.data_ptr() for b in buffers])
        self.assertTrue(peer._aligned_payload)
        self.assertTrue(peer._aligned_scales)
        self.assertEqual(peer._static_starts, starts)

        kernel = peer_module._engram_gather_peer_kernel
        launch = kernel.run

        def check_launch(*args, **kwargs):
            # Reject an unsafe FP8 read before launching on the packed rows.
            self.assertTrue(kwargs["MXFP4"])
            self.assertFalse(kwargs["ALIGNED_FP8"])
            self.assertFalse(kwargs["ALIGNED_SCALES"])
            self.assertIsNone(kwargs["STATIC_STARTS"])
            return launch(*args, **kwargs)

        with patch.object(kernel, "run", side_effect=check_launch) as run:
            out = peer.lookup(ids)
        run.assert_called_once()
        # Each byte stores the row ID in its low nibble and 1.0 in its high one.
        low = torch.tensor(_E2M1 + tuple(-v for v in _E2M1))
        low[8] = 0.0  # Lookup canonicalizes negative zero.
        pairs = torch.stack((low, torch.ones_like(low)), dim=1)
        expected = pairs.repeat(1, _DIM // 2).to(torch.bfloat16).unsqueeze(0)
        self.assertTrue(
            torch.equal(out.cpu().view(torch.int16), expected.view(torch.int16))
        )

    def test_fp8_native_decode(self):
        if peer_module.is_sail() and peer_module.get_device_sm() < 89:
            self.skipTest("Native FP8 decode is not supported on pre-SM89 SAIL")
        self._check(mxfp4=False, decode_bytes=False)

    def test_fp8_byte_decode(self):
        self._check(mxfp4=False, decode_bytes=True)

    def test_mxfp4_native_selector(self):
        self._check(mxfp4=True, decode_bytes=False)

    def test_mxfp4_byte_selector(self):
        self._check(mxfp4=True, decode_bytes=True)


if __name__ == "__main__":
    unittest.main()
