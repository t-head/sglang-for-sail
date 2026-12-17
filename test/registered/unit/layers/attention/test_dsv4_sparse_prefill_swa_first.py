"""CPU unit tests for SWA-first sparse-prefill combined indices.

``combine_topk_swa_indices`` runs through Triton's CPU interpreter so the
kernel's column ordering is exercised without a GPU. Tests cover exact layouts,
set equivalence with the default order, -1 holes, c0/c128/explicit SWA paths,
variable first chunks, full-width layout, cache plumbing, and the SAIL
MegaAttention platform gate.
"""

import os

os.environ["TRITON_INTERPRET"] = "1"

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.dsv4.sparse_prefill_kernels import (
    combine_topk_swa_indices,
)
from sglang.srt.layers.attention import deepseek_v4_backend as backend
from sglang.srt.layers.attention.deepseek_v4_mega_backend import (
    DeepseekV4MegaAttnBackend,
)
from sglang.srt.layers.attention.dsv4.sparse_prefill_utils import (
    SparsePrefillChunkCache,
    SparsePrefillKVBuffer,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

WINDOW = 128


def _width(topk, window):
    return ((topk + window + 127) // 128) * 128


def _reference(
    topk_indices,
    query_start_loc,
    query_pos,
    seq_lens,
    gather_lens,
    compressed_base,
    swa_base,
    window_size,
    compress_ratio,
    topk,
    swa_indices=None,
    swa_lengths=None,
    swa_first=False,
):
    num_tokens = topk_indices.shape[0]
    width = _width(topk, window_size)
    out = torch.full((num_tokens, width), -1, dtype=torch.int32)
    lens = torch.zeros(num_tokens, dtype=torch.int32)
    qsl = query_start_loc.tolist()
    base = qsl[0]
    for r in range(seq_lens.shape[0]):
        gather_start = int(seq_lens[r]) - int(gather_lens[r])
        for token in range(qsl[r] - base, qsl[r + 1] - base):
            pos = int(query_pos[token])
            topk_len = min((pos + 1) // compress_ratio, topk)
            if swa_indices is not None:
                swa_len = int(swa_lengths[token])
            else:
                swa_len = min(pos + 1, window_size)
            vals = topk_indices[token, :topk_len]
            mapped_topk = torch.where(
                vals >= 0,
                vals + int(compressed_base[r]),
                torch.full_like(vals, -1),
            )
            if swa_indices is not None:
                raw_swa = swa_indices[token, :swa_len]
                swa_vals = torch.where(
                    raw_swa >= 0,
                    raw_swa + int(swa_base[r]),
                    torch.full_like(raw_swa, -1),
                )
            else:
                swa_vals = torch.arange(swa_len, dtype=torch.int32) + (
                    int(swa_base[r]) + pos - swa_len + 1 - gather_start
                )
            if swa_first:
                out[token, :swa_len] = swa_vals
                out[token, swa_len : swa_len + topk_len] = mapped_topk
            else:
                out[token, :topk_len] = mapped_topk
                out[token, topk_len : topk_len + swa_len] = swa_vals
            lens[token] = topk_len + swa_len
    return out, lens


def _trailing_case(
    seq_lens,
    extend_lens,
    *,
    topk,
    compress_ratio,
    window=WINDOW,
    pad_rows=0,
    explicit_swa=False,
    seed=0,
):
    gen = torch.Generator().manual_seed(seed)
    query_pos = []
    for seq_len, extend_len in zip(seq_lens, extend_lens):
        query_pos.extend(range(seq_len - extend_len, seq_len))
    query_pos.extend([0] * pad_rows)
    num_tokens = len(query_pos)
    if topk == 0:
        topk_indices = torch.zeros((num_tokens, 1), dtype=torch.int32)
    else:
        topk_indices = torch.randint(
            0, 1 << 20, (num_tokens, topk), generator=gen, dtype=torch.int32
        )
    starts = [0]
    for extend_len in extend_lens:
        starts.append(starts[-1] + extend_len)
    gather_lens = [
        min(seq_len, extend_len + window - 1)
        for seq_len, extend_len in zip(seq_lens, extend_lens)
    ]
    case = dict(
        topk_indices=topk_indices,
        query_start_loc=torch.tensor(starts, dtype=torch.int32),
        query_pos=torch.tensor(query_pos, dtype=torch.int32),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
        gather_lens=torch.tensor(gather_lens, dtype=torch.int32),
        compressed_base=torch.tensor(
            [1000 * r for r in range(len(seq_lens))], dtype=torch.int32
        ),
        swa_base=torch.tensor(
            [5000 + 300 * r for r in range(len(seq_lens))], dtype=torch.int32
        ),
        window_size=window,
        compress_ratio=compress_ratio,
        topk=topk,
    )
    if explicit_swa:
        swa_indices = torch.arange(window, dtype=torch.int32).repeat(num_tokens, 1)
        # Exercise explicit replay floors and shorter per-row lengths.
        swa_indices[:, :3] = -1
        swa_lengths = torch.tensor(
            [min(int(pos) + 1, window) for pos in query_pos], dtype=torch.int32
        )
        if num_tokens > 1:
            swa_lengths[0] = max(0, int(swa_lengths[0]) - 2)
        case["swa_indices"] = swa_indices
        case["swa_lengths"] = swa_lengths
    return case


def _live(row, length):
    return sorted(int(v) for v in row[:length].tolist() if v >= 0)


class TestSwaFirstCombine(CustomTestCase):
    def _check_case(self, case, *, check_equivalence=True):
        got_swa, lens_swa = combine_topk_swa_indices(**case, swa_first=True)
        ref_swa, ref_lens_swa = _reference(**case, swa_first=True)
        torch.testing.assert_close(lens_swa, ref_lens_swa, rtol=0, atol=0)
        self.assertTrue(torch.equal(got_swa, ref_swa))
        for row in range(got_swa.shape[0]):
            length = int(lens_swa[row])
            self.assertTrue((got_swa[row, length:] == -1).all())
        if check_equivalence:
            got_topk, lens_topk = combine_topk_swa_indices(**case, swa_first=False)
            ref_topk, ref_lens_topk = _reference(**case, swa_first=False)
            torch.testing.assert_close(lens_topk, ref_lens_topk, rtol=0, atol=0)
            self.assertTrue(torch.equal(got_topk, ref_topk))
            torch.testing.assert_close(lens_swa, lens_topk, rtol=0, atol=0)
            for row in range(got_swa.shape[0]):
                length = int(lens_swa[row])
                self.assertEqual(
                    _live(got_swa[row], length), _live(got_topk[row], length)
                )
        return got_swa, lens_swa

    def test_swa_first_exact_layout_and_set_equivalence(self):
        cases = {
            "c4_first_chunk": (([96, 144], [3, 2]), dict(topk=64, compress_ratio=4)),
            "c2_variable": (([512, 1024], [2, 3]), dict(topk=128, compress_ratio=2)),
            "c1": (([300, 40], [4, 2]), dict(topk=64, compress_ratio=1)),
            "c128": (([384, 512], [2, 2]), dict(topk=64, compress_ratio=128)),
            "c0_swa_only": (([200, 50], [2, 2]), dict(topk=0, compress_ratio=4)),
            "explicit_swa": (
                ([200, 150], [3, 2]),
                dict(topk=64, compress_ratio=4, explicit_swa=True),
            ),
            "padded_rows": (
                ([96, 144], [3, 2]),
                dict(topk=64, compress_ratio=4, pad_rows=2),
            ),
        }
        for name, ((seq_lens, extend_lens), kwargs) in cases.items():
            with self.subTest(name=name):
                self._check_case(_trailing_case(seq_lens, extend_lens, **kwargs))

    def test_swa_first_preserves_minus_one_holes(self):
        case = _trailing_case([512, 640], [4, 4], topk=64, compress_ratio=4)
        topk_indices = case["topk_indices"]
        topk_indices[:, 0] = -1
        topk_indices[:, 5] = -1
        topk_indices[3, 10:20] = -1
        got_swa, lens_swa = self._check_case(case)
        got_topk, lens_topk = combine_topk_swa_indices(**case)
        torch.testing.assert_close(lens_swa, lens_topk, rtol=0, atol=0)
        # Every row scans 64 + WINDOW entries; holes are counted in the length
        # and stay -1 (never shifted by compressed_base).
        self.assertTrue((lens_swa == 64 + WINDOW).all())
        self.assertTrue((got_swa[:, :WINDOW].min() >= 0).all())
        self.assertTrue((got_swa[:, WINDOW] == -1).all())
        self.assertTrue((got_swa[:, WINDOW + 5] == -1).all())
        self.assertTrue((got_swa[3, WINDOW + 10 : WINDOW + 20] == -1).all())

    def test_swa_first_full_width_layout(self):
        case = _trailing_case([1025], [2], topk=512, compress_ratio=2)
        case["topk_indices"][0, 0] = -1
        case["topk_indices"][0, 511] = -1
        got_swa, lens_swa = self._check_case(case)
        self.assertEqual(got_swa.shape, (2, 640))
        self.assertTrue((lens_swa == 640).all())
        # SWA occupies the first window columns and is contiguous.
        swa_base = int(case["swa_base"][0])
        gather_start = int(case["seq_lens"][0] - case["gather_lens"][0])
        for row, pos in enumerate((1023, 1024)):
            start = swa_base + pos - WINDOW + 1 - gather_start
            expected_swa = torch.arange(start, start + WINDOW, dtype=torch.int32)
            torch.testing.assert_close(got_swa[row, :WINDOW], expected_swa)

    def test_cache_combine_paths_use_swa_first(self):
        for swa_first in (True, False):
            with self.subTest(swa_first=swa_first):
                cache = _build_small_cache(swa_first=swa_first)
                self.assertIs(cache.swa_first, swa_first)
                raw_indices = torch.arange(4 * 8, dtype=torch.int32).view(4, 8) % 132
                cache.ensure_compressed(
                    2,
                    torch.zeros((4, 1), dtype=torch.int32),
                    256,
                )
                got_idx, got_lens = cache.combine_compressed(2, raw_indices)
                gather = cache.compressed[2]
                exp_idx, exp_lens = combine_topk_swa_indices(
                    topk_indices=raw_indices,
                    query_start_loc=cache.query_start_loc,
                    query_pos=cache.query_pos,
                    seq_lens=cache.seq_lens,
                    gather_lens=cache.swa_gather_lens,
                    compressed_base=gather.compressed_base,
                    swa_base=gather.swa_base,
                    window_size=cache.swa_window_size,
                    compress_ratio=2,
                    topk=8,
                    swa_first=swa_first,
                )
                self.assertTrue(torch.equal(got_idx, exp_idx))
                torch.testing.assert_close(got_lens, exp_lens, rtol=0, atol=0)

                page_indices = torch.arange(4 * 2, dtype=torch.int32).view(4, 2)
                c128 = cache.ensure_c128(page_indices)
                exp_c128, exp_c128_lens = combine_topk_swa_indices(
                    topk_indices=torch.arange(2, dtype=torch.int32)[None]
                    .expand(4, -1)
                    .contiguous(),
                    query_start_loc=cache.query_start_loc,
                    query_pos=cache.query_pos,
                    seq_lens=cache.seq_lens,
                    gather_lens=cache.swa_gather_lens,
                    compressed_base=c128.compressed_base,
                    swa_base=c128.swa_base,
                    window_size=cache.swa_window_size,
                    compress_ratio=128,
                    topk=max(cache.max_seq_len // 128, 1),
                    swa_first=swa_first,
                )
                self.assertTrue(torch.equal(c128.combined_indices, exp_c128))
                torch.testing.assert_close(
                    c128.combined_lens, exp_c128_lens, rtol=0, atol=0
                )
                # c0 is precomputed in build with the same column order.
                exp_c0, exp_c0_lens = combine_topk_swa_indices(
                    topk_indices=torch.zeros((4, 1), dtype=torch.int32),
                    query_start_loc=cache.query_start_loc,
                    query_pos=cache.query_pos,
                    seq_lens=cache.seq_lens,
                    gather_lens=cache.swa_gather_lens,
                    compressed_base=torch.zeros(1, dtype=torch.int32),
                    swa_base=cache.swa_offsets[:-1].to(torch.int32),
                    window_size=cache.swa_window_size,
                    compress_ratio=1,
                    topk=0,
                    swa_first=swa_first,
                )
                self.assertTrue(torch.equal(cache.c0_combined_indices, exp_c0))
                torch.testing.assert_close(
                    cache.c0_combined_lens, exp_c0_lens, rtol=0, atol=0
                )

    def test_backend_gates_swa_first_on_sail_mega_attention(self):
        for is_sail in (True, False):
            for is_mega in (True, False):
                with self.subTest(is_sail=is_sail, is_mega=is_mega):
                    cache = _build_cache_via_backend(is_sail, is_mega)
                    self.assertIs(cache["swa_first"], is_sail and is_mega)


def _build_small_cache(*, swa_first):
    return SparsePrefillChunkCache.build(
        seq_lens=torch.tensor([264], dtype=torch.int32),
        extend_seq_lens=torch.tensor([4], dtype=torch.int32),
        query_lens=torch.tensor([4], dtype=torch.int32),
        query_pos=torch.tensor([260, 261, 262, 263], dtype=torch.int32),
        req_pool_indices=torch.tensor([0], dtype=torch.int32),
        req_to_token=torch.arange(264, dtype=torch.int32).view(1, 264),
        full_to_swa=torch.arange(264, dtype=torch.int64),
        swa_window_size=WINDOW,
        swa_page_size=256,
        num_qo_tokens=4,
        max_seq_len=264,
        total_swa=min(264, 4 + WINDOW - 1),
        request_window_layout=None,
        seq_lens_cpu=[264],
        query_lens_cpu=[4],
        swa_first=swa_first,
    )


def _build_cache_via_backend(is_sail, is_mega):
    cls = DeepseekV4MegaAttnBackend if is_mega else backend.DeepseekV4AttnBackend
    obj = object.__new__(cls)
    obj.sparse_prefill_kv_buffer = SparsePrefillKVBuffer(torch.device("cpu"))
    obj.forward_metadata = SimpleNamespace(late_layer_tail=None)
    obj.req_to_token = torch.arange(8, dtype=torch.int32).view(1, 8)
    obj.token_to_kv_pool = SimpleNamespace(
        full_to_swa_index_mapping=torch.arange(8, dtype=torch.int64),
        get_swa_key_page_size=lambda: 256,
    )
    batch = SimpleNamespace(
        seq_lens_cpu=torch.tensor([8]),
        seq_lens=torch.tensor([8], dtype=torch.int32),
        extend_seq_lens=torch.tensor([4], dtype=torch.int32),
        extend_seq_lens_cpu=[4],
        req_pool_indices=torch.tensor([0], dtype=torch.int32),
    )
    core = SimpleNamespace(
        request_window_layout=None,
        seq_lens_casual=torch.tensor([5, 6, 7, 8], dtype=torch.int32),
    )
    captured = {}

    def fake_build(**kwargs):
        captured.update(kwargs)
        return captured

    with (
        patch.object(
            backend,
            "get_platform",
            return_value=SimpleNamespace(is_sail=is_sail),
        ),
        patch.object(backend, "is_cp_active", return_value=False),
        patch.object(
            backend,
            "SparsePrefillChunkCache",
            SimpleNamespace(build=fake_build),
        ),
    ):
        obj._build_sparse_prefill_chunk_cache(batch, core, num_qo_tokens=4)
    return captured


if __name__ == "__main__":
    unittest.main()
