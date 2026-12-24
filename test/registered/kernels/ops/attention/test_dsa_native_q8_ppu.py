"""PPU NoPE precision, KPool tails and sampled long-row oracles with full finiteness checks."""

from __future__ import annotations

import itertools
import math
import os
import unittest

import torch

from sglang.srt.utils import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=120, suite="extra-test-1-gpu-ppu")

FP8 = torch.float8_e4m3fn
DIM = 512
SCALE = 1.0 / math.sqrt(256)
POOL_ROWS = 4099


def _make_backend(kpool, capacity, max_rows=0):
    from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend

    # Only the real method's buffer state is needed; no model/server or mocks.
    class Q8Backend(DeepseekSparseAttnBackend):
        def __init__(self):
            self._ppu_q8_buffers_eager = {}

    backend = Q8Backend()
    backend.dsa_index_kpool = kpool
    backend.flashmla_padding = 64
    backend._ppu_q8_topk_capacity = capacity
    backend._ppu_q8_max_num_tokens = max_rows
    backend._ppu_q8_buffers = {}
    backend._ppu_q8_buffers_eager = {}
    return backend


def _make_case(rows, heads, width, seed, *, strided=False):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q = (torch.randn(rows, heads, DIM, generator=gen, device="cuda") * 0.5).to(
        torch.bfloat16
    )
    kv = (torch.randn(POOL_ROWS, 1, DIM, generator=gen, device="cuda") * 0.5).to(
        torch.bfloat16
    )
    # A masked -1 must not become a contribution from reserved physical slot 0.
    kv[0].fill_(1.5)
    table = torch.randint(
        1, POOL_ROWS, (rows, width), generator=gen, dtype=torch.int32, device="cuda"
    )
    kind = torch.arange(rows, device="cuda") % 6
    table[kind != 0] = -1
    for column in (0, 1, 2):
        table[kind == 1, column] = 11 + column
    table[kind == 3, -1] = 19
    table[kind == 4, :2] = 23  # Duplicate IDs count twice, not once.
    for column in (31, 129, 2047):
        table[kind == 5, column] = 29 + column
    table[(kind == 1) | (kind == 4) | (kind == 5), -1] = 37
    if strided:
        storage = table.new_full((rows, width * 2), -1)
        storage[:, ::2] = table
        table = storage[:, ::2]
        q = q.transpose(0, 1).contiguous().transpose(0, 1)
    return q, kv, table


def _oracle(
    q,
    kv,
    table,
    lengths=None,
    sample_rows=None,
    *,
    probability_fp8=False,
    absolute_values=False,
):
    """Independent softmax/PV reference, including the native E4M3 probability ABI."""
    selected = list(range(q.shape[0])) if sample_rows is None else sample_rows
    q, kv = q.float(), kv[:, 0].float()
    results = []
    for start in range(0, len(selected), 8):
        rows = selected[start : start + 8]
        ids = table[rows].long()
        valid = ids >= 0
        if lengths is not None:
            valid &= (
                torch.arange(ids.shape[1], device=ids.device)[None, :]
                < lengths[rows, None]
            )
        keys = kv[ids.clamp_min(0)]
        logits = torch.bmm(q[rows], keys.transpose(1, 2)) * SCALE
        logits.masked_fill_(~valid[:, None, :], -torch.inf)
        # Empty selections have zero output, not softmax(-inf,...,-inf) NaNs.
        logits = torch.where(valid.any(-1)[:, None, None], logits, 0.0)
        if probability_fp8:
            logits_log2 = logits * math.log2(math.e)
            maximum = logits_log2.amax(-1, keepdim=True).ceil()
            probabilities = (torch.exp2(logits_log2 - maximum) * 448.0).masked_fill(
                ~valid[:, None, :], 0.0
            )
            probs = probabilities.to(FP8).float() / probabilities.sum(
                -1, keepdim=True
            ).clamp_min(1e-20)
        else:
            probs = torch.softmax(logits, dim=-1).masked_fill(~valid[:, None, :], 0.0)
        results.append(torch.bmm(probs, keys.abs() if absolute_values else keys))
    return torch.cat(results)


def _forward(backend, q, kv, table, lengths=None, **kwargs):
    return backend._forward_ppu_native_q8(
        q_nope=q,
        q_rope=q.new_empty((*q.shape[:2], 0)),
        kv_cache=kv,
        page_table_1=table,
        sm_scale=SCALE,
        v_head_dim=DIM,
        topk_length=lengths,
        **kwargs,
    )


class TestDSANativeQ8PPU(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        if not is_sail() or torch.cuda.get_device_capability() != (8, 9):
            message = "Native Q8 numerical tests require PPU0015 (SM89)"
            if os.environ.get("PPU_CI_BOARD") == "ZW-M890P":
                raise AssertionError(f"{message} on designated board")
            raise unittest.SkipTest(message)
        from sglang.kernels.ops.attention.ppu_flash_mla import (
            require_sparse_fp8_attention,
        )

        # Missing native FP8 support on the designated CI runner is a failure.
        require_sparse_fp8_attention()

    def _check(self, out, q, kv_bf16, table, *, lengths=None, sample_rows=None, label):
        self.assertEqual(tuple(out.shape), tuple(q.shape))
        self.assertTrue(torch.isfinite(out).all().item(), label)
        ref_q8 = _oracle(q.to(FP8), kv_bf16.to(FP8), table, lengths, sample_rows)
        ref_bf16 = _oracle(q, kv_bf16, table, lengths, sample_rows)
        ref_p8 = _oracle(
            q.to(FP8),
            kv_bf16.to(FP8),
            table,
            lengths,
            sample_rows,
            probability_fp8=True,
        )
        weighted_abs = _oracle(
            q.to(FP8),
            kv_bf16.to(FP8),
            table,
            lengths,
            sample_rows,
            absolute_values=True,
        )
        actual = out if sample_rows is None else out[sample_rows]
        error = (actual.float() - ref_q8).abs()
        numerical_error = (actual.float() - ref_p8).abs()
        loss = (ref_q8 - ref_bf16).abs()
        print(
            f"{label}: fp8_probability_vs_fp32_softmax max={error.max().item():.6g} "
            f"mae={error.mean().item():.6g}; "
            f"native_vs_fp8_probability_oracle max={numerical_error.max().item():.6g} "
            f"mae={numerical_error.mean().item():.6g}; "
            f"qkv_quantization_vs_original_bf16 max={loss.max().item():.6g} "
            f"mae={loss.mean().item():.6g}"
        )
        # E4M3 P rounding has relative unit 1/16; BF16 output rounding has unit 1/256.
        budget = weighted_abs / 16 + actual.float().abs() / 256 + 2e-5
        self.assertTrue((error <= budget).all().item(), label)
        self.assertLess(numerical_error.mean().item(), 1e-3, label)

    def test_heads_rows_topk_matrix(self):
        """Head padding, odd row counts, and 2051 -> 2176 table alignment."""
        for heads, rows, width in itertools.product(
            (1, 8, 16, 32, 64), (1, 17, 437), (2048, 2051, 2176)
        ):
            with self.subTest(heads=heads, rows=rows, width=width):
                kpool = width - 2048 + 1
                capacity = ((width + 127) // 128) * 128
                backend = _make_backend(kpool, capacity)
                q, kv, table = _make_case(
                    rows,
                    heads,
                    width,
                    seed=335 + heads + rows + width,
                    strided=heads in (8, 32),
                )
                # KPool must ignore a sequence-length vector that trims valid tails.
                lengths = torch.ones(rows, dtype=torch.int32, device="cuda")
                out = _forward(
                    backend,
                    q,
                    kv.to(FP8),
                    table,
                    lengths if kpool > 1 else None,
                )
                self._check(out, q, kv, table, label=f"H={heads} R={rows} K={width}")

    def test_single_selected_key_zero_query_is_exact(self):
        q, kv, table = _make_case(17, 8, 2051, seed=340)
        q.zero_()
        table.fill_(-1)
        table[:, -1] = 19
        kv_fp8 = kv.to(FP8)
        backend = _make_backend(4, 2176)
        out = _forward(backend, q, kv_fp8, table)
        expected = kv_fp8[19, 0].to(torch.bfloat16).expand_as(out)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)

    def test_short_length_vectors(self):
        """Missing metadata rows must be inferred; supplied rows must still clip."""
        q, kv, table = _make_case(17, 16, 2048, seed=336, strided=True)
        for values in ([], [1], [1, 64, 129], [2048] * 20):
            with self.subTest(lengths=values):
                # Also exercise noncontiguous metadata and excess metadata rows.
                storage = torch.zeros(2 * len(values), dtype=torch.int32, device="cuda")
                lengths = storage[::2]
                lengths.copy_(torch.tensor(values, dtype=torch.int32, device="cuda"))
                effective = torch.full((17,), 2048, dtype=torch.int32, device="cuda")
                count = min(len(values), 17)
                effective[:count] = lengths[:count]
                backend = _make_backend(1, 2048)
                out = _forward(backend, q, kv.to(FP8), table, lengths)
                self._check(
                    out,
                    q,
                    kv,
                    table,
                    lengths=effective,
                    label=f"short_length_count={len(values)}",
                )

    def test_graph_replay_and_changed_input_buffer_reuse(self):
        """Captured addresses survive replay; new Q/KV/holes/tails replace stale data."""
        rows, heads, width = 17, 8, 2051
        backend = _make_backend(4, 2176, max_rows=rows)
        q, kv_bf16, table = _make_case(rows, heads, width, seed=337, strided=True)
        kv = kv_bf16.to(FP8)

        eager_backend = _make_backend(4, 2176, max_rows=0)
        _forward(eager_backend, q, kv, table, reuse_buffers=True)
        eager_addresses = {
            key: buf.data_ptr()
            for key, buf in eager_backend._ppu_q8_buffers_eager.items()
        }
        eager_q, eager_kv, eager_table = _make_case(rows, heads, width, seed=341)
        eager_out = _forward(
            eager_backend,
            eager_q,
            eager_kv.to(FP8),
            eager_table,
            reuse_buffers=True,
        )
        self._check(
            eager_out,
            eager_q,
            eager_kv,
            eager_table,
            label="eager_decode_buffer_reuse",
        )
        self.assertEqual(eager_backend._ppu_q8_buffers, {})
        self.assertEqual(
            {
                key: buf.data_ptr()
                for key, buf in eager_backend._ppu_q8_buffers_eager.items()
            },
            eager_addresses,
        )

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            for _ in range(3):
                _forward(backend, q, kv, table, reuse_buffers=True)
            stream.synchronize()
            addresses = {
                key: buf.data_ptr() for key, buf in backend._ppu_q8_buffers.items()
            }
            with torch.cuda.graph(graph, stream=stream):
                captured_out = _forward(backend, q, kv, table, reuse_buffers=True)
        torch.cuda.current_stream().wait_stream(stream)
        first = None
        for seed in (338, 339, 340):
            new_q, new_kv, new_table = _make_case(rows, heads, width, seed)
            # Alternate an empty row and a tail-only row at the same address.
            new_table[0].fill_(-1)
            if seed % 2:
                new_table[0, -1] = 41
            q.copy_(new_q)
            kv_bf16.copy_(new_kv)
            kv.copy_(new_kv.to(FP8))
            table.copy_(new_table)
            graph.replay()
            torch.cuda.synchronize()
            self._check(
                captured_out, q, kv_bf16, table, label=f"graph_replay_seed={seed}"
            )
            if first is None:
                first = captured_out.clone()
            else:
                self.assertFalse(torch.equal(first, captured_out))

        # Same stream and padded width, but narrower real widths: stale columns
        # must be overwritten with -1, including after a wider, populated call.
        with torch.cuda.stream(stream):
            for real_width, real_rows in (
                (2176, 17),
                (2051, 1),
                (2051, 17),
                (2048, 17),
            ):
                q2, kv2, ids2 = _make_case(
                    real_rows, heads, real_width, seed=341 + real_width, strided=True
                )
                out = _forward(backend, q2, kv2.to(FP8), ids2, reuse_buffers=True)
                self._check(
                    out,
                    q2,
                    kv2,
                    ids2,
                    label=f"reuse_R={real_rows}_K={real_width}",
                )
            for key, address in addresses.items():
                self.assertEqual(backend._ppu_q8_buffers[key].data_ptr(), address)
            query = next(
                buf
                for key, buf in backend._ppu_q8_buffers.items()
                if key[0] == ("query", heads)
            )
            self.assertTrue(
                torch.equal(
                    query[:, :heads].contiguous().view(torch.uint8),
                    q2.to(FP8).contiguous().view(torch.uint8),
                )
            )
            self.assertTrue((query[:, heads:].view(torch.uint8) == 0).all().item())
        torch.cuda.current_stream().wait_stream(stream)

    def test_first_chunk_scan_and_query_cast_boundaries(self):
        """4096 scan threshold and 65536-row cast chunks must not lose any rows."""
        for rows in (4095, 4096, 65535, 65536, 65537):
            with self.subTest(rows=rows):
                gen = torch.Generator(device="cuda").manual_seed(335 + rows)
                q = (torch.randn(rows, 1, DIM, device="cuda", generator=gen) * 0.5).to(
                    torch.bfloat16
                )
                kv = (torch.randn(43, 1, DIM, device="cuda", generator=gen) * 0.5).to(
                    torch.bfloat16
                )
                # Broadcast a short selection to bound runtime and input memory.
                # Holes before IDs still distinguish count from last-valid-slot.
                one_row = torch.full((1, 2051), -1, dtype=torch.int32, device="cuda")
                one_row[0, [0, 3, 7]] = torch.tensor(
                    [11, 19, 37], dtype=torch.int32, device="cuda"
                )
                table = one_row.expand(rows, -1)
                backend = _make_backend(4, 2176)
                out = _forward(
                    backend,
                    q,
                    kv.to(FP8),
                    table,
                    first_prefill_chunk=True,
                )
                samples = sorted(
                    {
                        0,
                        1,
                        rows // 2,
                        rows - 2,
                        rows - 1,
                        *[
                            i
                            for i in (4094, 4095, 4096, 65534, 65535, 65536)
                            if i < rows
                        ],
                    }
                )
                self._check(
                    out, q, kv, table, sample_rows=samples, label=f"cast_rows={rows}"
                )
                del out, backend, q, kv, table

    def test_raw_fp8_nope_scatter_preserves_reserved_and_unwritten_slots(self):
        """512+0 is raw FP8, not packed 528/656-byte KV; empty RoPE is never read."""
        from sglang.kernels.ops.kvcache.mla_buffer import (
            set_mla_kv_buffer_triton_fp8_quant,
        )

        for reserved in (0, 7, -1):
            with self.subTest(reserved=reserved):
                gen = torch.Generator(device="cuda").manual_seed(342)
                source = (
                    torch.randn(9, 1, DIM + 32, generator=gen, device="cuda") * 8
                ).to(torch.bfloat16)
                nope = source[..., :DIM]  # Nontrivial row stride, contiguous channels.
                rope = source.new_empty((9, 1, 0))
                loc = torch.tensor([0, 7, 3, 19, 5, 11, 23, 2, 13], device="cuda")
                for dtype in (FP8, torch.uint8):
                    pool = torch.empty(29, 1, DIM, dtype=dtype, device="cuda")
                    pool.view(torch.uint8).fill_(0x35)
                    expected = pool.view(torch.uint8).clone()
                    converted = nope.to(FP8).contiguous().view(torch.uint8)
                    valid = loc != reserved
                    expected[loc[valid]] = converted[valid]
                    set_mla_kv_buffer_triton_fp8_quant(
                        pool, loc, nope, rope, FP8, reserved_skip_index=reserved
                    )
                    self.assertTrue(torch.equal(pool.view(torch.uint8), expected))
                    self.assertEqual(pool[0].numel() * pool.element_size(), DIM)

    def test_raw_fp8_rope576_prefill_decode_and_wide_topk_fallback(self):
        """Cover 512+64 RoPE prefill, <=2048 decode, >2048 fallback, and raw scatter."""
        from sglang.kernels.ops.kvcache.mla_buffer import (
            set_mla_kv_buffer_triton_fp8_quant,
        )

        rope_dim = 64
        flat_dim = DIM + rope_dim
        gen = torch.Generator(device="cuda").manual_seed(576)
        kv_bf16 = (
            torch.randn(POOL_ROWS, 1, flat_dim, generator=gen, device="cuda") * 0.25
        ).to(torch.bfloat16)
        kv_fp8 = kv_bf16.to(FP8)
        q_nope = (torch.randn(4, 16, DIM, generator=gen, device="cuda") * 0.25).to(
            torch.bfloat16
        )
        q_rope = (torch.randn(4, 16, rope_dim, generator=gen, device="cuda") * 0.25).to(
            torch.bfloat16
        )
        q_full = torch.cat((q_nope, q_rope), dim=-1)

        # Raw 576-byte scatter preserves unwritten slots.
        pool = torch.empty(29, 1, flat_dim, dtype=FP8, device="cuda")
        pool.view(torch.uint8).fill_(0x35)
        loc = torch.tensor([1, 3, 5, 7], device="cuda")
        set_mla_kv_buffer_triton_fp8_quant(
            pool,
            loc,
            kv_bf16[:4, :, :DIM].contiguous(),
            kv_bf16[:4, :, DIM:].contiguous(),
            FP8,
            reserved_skip_index=0,
        )
        self.assertTrue(
            torch.equal(pool[loc].view(torch.uint8), kv_fp8[:4].view(torch.uint8))
        )

        # Prefill, <=2048 decode (decode kernel), and >2048 decode (general fallback).
        for width, reuse, kpool, cap in (
            (128, False, 1, 2048),
            (128, True, 1, 2048),
            (2051, True, 4, 2176),
        ):
            with self.subTest(width=width, reuse=reuse):
                table = torch.full((4, width), -1, dtype=torch.int32, device="cuda")
                valid = torch.arange(32, dtype=torch.int32, device="cuda")
                table[:, :32] = valid.unsqueeze(0)
                backend = _make_backend(kpool, cap)
                out = backend._forward_ppu_native_q8(
                    q_nope=q_nope,
                    q_rope=q_rope,
                    kv_cache=kv_fp8,
                    page_table_1=table,
                    sm_scale=SCALE,
                    v_head_dim=DIM,
                    topk_length=None,
                    reuse_buffers=reuse,
                    first_prefill_chunk=not reuse,
                )
                self.assertEqual(out.shape, (4, 16, DIM))
                self.assertTrue(torch.isfinite(out).all())
                ids = table[:, :32].long()
                keys = kv_fp8[ids, 0].float()
                values = keys[..., :DIM]
                ref_scores = (
                    torch.einsum(
                        "bhd,bkd->bhk",
                        q_full.to(FP8).float(),
                        keys,
                    )
                    * SCALE
                )
                logits_log2 = ref_scores * math.log2(math.e)
                maximum = logits_log2.amax(-1, keepdim=True).ceil()
                probabilities = torch.exp2(logits_log2 - maximum) * 448.0
                ref_probs = probabilities.to(FP8).float() / probabilities.sum(
                    -1, keepdim=True
                ).clamp_min(1e-20)
                ref_out = torch.einsum("bhk,bkd->bhd", ref_probs, values)
                weighted_abs = torch.einsum("bhk,bkd->bhd", ref_probs, values.abs())
                error = (out.float() - ref_out).abs()
                budget = weighted_abs / 16 + out.float().abs() / 256 + 2e-5
                self.assertTrue((error <= budget).all().item())
                self.assertLess(error.mean().item(), 1e-3)

    def test_raw_fp8_rope576_graph_replay_both_sides_of_2048(self):
        """Capture 576-wide graphs at 2048 (decode) and 2051->2176 (prefill) and replay."""
        from unittest.mock import patch

        from sglang.kernels.ops import attention as attn_ops

        rows, heads, rope_dim = 4, 16, 64
        flat_dim = DIM + rope_dim
        orig_fwd = attn_ops.flash_mla_sparse_quantized_fwd
        orig_decode = attn_ops.flash_mla_sparse_quantized_decode_fwd

        for width, kpool, cap, expected_kernel in (
            (2048, 1, 2048, "decode"),
            (2051, 4, 2176, "prefill"),
        ):
            with self.subTest(width=width, expected_kernel=expected_kernel):
                gen = torch.Generator(device="cuda").manual_seed(600 + width)
                kv_fp8 = (
                    (
                        torch.randn(
                            POOL_ROWS, 1, flat_dim, generator=gen, device="cuda"
                        )
                        * 0.25
                    )
                    .to(torch.bfloat16)
                    .to(FP8)
                )
                q_nope = (
                    torch.randn(rows, heads, DIM, generator=gen, device="cuda") * 0.25
                ).to(torch.bfloat16)
                q_rope = (
                    torch.randn(rows, heads, rope_dim, generator=gen, device="cuda")
                    * 0.25
                ).to(torch.bfloat16)
                table = torch.full((rows, width), -1, dtype=torch.int32, device="cuda")
                table[:, :64] = torch.arange(
                    64, dtype=torch.int32, device="cuda"
                ).unsqueeze(0)

                backend = _make_backend(kpool, cap, max_rows=rows)
                calls = []

                def _spy_fwd(*args, **kwargs):
                    calls.append("prefill")
                    return orig_fwd(*args, **kwargs)

                def _spy_decode(*args, **kwargs):
                    calls.append("decode")
                    return orig_decode(*args, **kwargs)

                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                graph = torch.cuda.CUDAGraph()
                with (
                    patch.object(
                        attn_ops, "flash_mla_sparse_quantized_fwd", side_effect=_spy_fwd
                    ),
                    patch.object(
                        attn_ops,
                        "flash_mla_sparse_quantized_decode_fwd",
                        side_effect=_spy_decode,
                    ),
                    torch.cuda.stream(stream),
                ):
                    for _ in range(3):
                        backend._forward_ppu_native_q8(
                            q_nope=q_nope,
                            q_rope=q_rope,
                            kv_cache=kv_fp8,
                            page_table_1=table,
                            sm_scale=SCALE,
                            v_head_dim=DIM,
                            topk_length=None,
                            reuse_buffers=True,
                            first_prefill_chunk=False,
                        )
                    stream.synchronize()
                    calls.clear()
                    with torch.cuda.graph(graph, stream=stream):
                        captured_out = backend._forward_ppu_native_q8(
                            q_nope=q_nope,
                            q_rope=q_rope,
                            kv_cache=kv_fp8,
                            page_table_1=table,
                            sm_scale=SCALE,
                            v_head_dim=DIM,
                            topk_length=None,
                            reuse_buffers=True,
                            first_prefill_chunk=False,
                        )
                torch.cuda.current_stream().wait_stream(stream)
                self.assertEqual(calls, [expected_kernel])

                first = None
                for seed in (701, 702):
                    g = torch.Generator(device="cuda").manual_seed(seed + width)
                    q_nope.copy_(
                        (
                            torch.randn(rows, heads, DIM, generator=g, device="cuda")
                            * 0.25
                        ).to(torch.bfloat16)
                    )
                    q_rope.copy_(
                        (
                            torch.randn(
                                rows, heads, rope_dim, generator=g, device="cuda"
                            )
                            * 0.25
                        ).to(torch.bfloat16)
                    )
                    kv_fp8.copy_(
                        (
                            torch.randn(
                                POOL_ROWS, 1, flat_dim, generator=g, device="cuda"
                            )
                            * 0.25
                        )
                        .to(torch.bfloat16)
                        .to(FP8)
                    )
                    table.fill_(-1)
                    offset = 17 if seed % 2 else 33
                    table[:, :48] = (
                        torch.arange(48, dtype=torch.int32, device="cuda") + offset
                    ).unsqueeze(0)
                    if width > 2048:
                        table[:, -1] = 100 + offset
                    graph.replay()
                    torch.cuda.synchronize()

                    eager_out = backend._forward_ppu_native_q8(
                        q_nope=q_nope,
                        q_rope=q_rope,
                        kv_cache=kv_fp8,
                        page_table_1=table,
                        sm_scale=SCALE,
                        v_head_dim=DIM,
                        topk_length=None,
                        reuse_buffers=True,
                        first_prefill_chunk=False,
                    )
                    torch.testing.assert_close(captured_out, eager_out, atol=0, rtol=0)
                    if first is None:
                        first = captured_out.clone()
                    else:
                        self.assertFalse(torch.equal(first, captured_out))


if __name__ == "__main__":
    unittest.main()
