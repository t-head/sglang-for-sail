"""CPU unit tests for SWA-first sparse-prefill cache and backend plumbing.

Kernel layout/hole/full-width coverage lives in the registered attention kernel
test; the cache path here runs its CPU-interpreter check in a child process so
TRITON_INTERPRET never leaks into this process or collection.
"""

import os
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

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


def _check_cache_swa_first(swa_first):
    from sglang.srt.layers.attention.dsv4 import sparse_prefill_utils as utils

    calls = []

    def fake_combine(**kwargs):
        calls.append(kwargs)
        num_tokens = kwargs["topk_indices"].shape[0]
        width = ((kwargs["topk"] + kwargs["window_size"] + 127) // 128) * 128
        return (
            torch.zeros((num_tokens, width), dtype=torch.int32),
            torch.zeros((num_tokens,), dtype=torch.int32),
        )

    with patch.object(utils, "combine_topk_swa_indices", side_effect=fake_combine):
        cache = _build_small_cache(swa_first=swa_first)
        assert cache.swa_first is swa_first
        assert calls and calls[0]["swa_first"] is swa_first
        raw_indices = torch.arange(4 * 8, dtype=torch.int32).view(4, 8) % 132
        cache.ensure_compressed(2, torch.zeros((4, 1), dtype=torch.int32), 256)
        cache.combine_compressed(2, raw_indices)
        cache.ensure_c128(torch.arange(4 * 2, dtype=torch.int32).view(4, 2))
    assert len(calls) >= 3
    assert all(call["swa_first"] is swa_first for call in calls)


class TestSwaFirstCombine(CustomTestCase):
    def test_cache_combine_paths_use_swa_first(self):
        code = (
            "import importlib.util, sys\n"
            "spec = importlib.util.spec_from_file_location('_swa_first', sys.argv[1])\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(mod)\n"
            "for flag in (True, False):\n"
            "    mod._check_cache_swa_first(flag)\n"
            "print('SWA_CACHE_PLUMBING_PASS')\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code, __file__],
            env={**os.environ, "TRITON_INTERPRET": "1"},
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("SWA_CACHE_PLUMBING_PASS", result.stdout)

    def test_backend_gates_swa_first_on_sail_mega_attention(self):
        for is_sail in (True, False):
            for is_mega in (True, False):
                with self.subTest(is_sail=is_sail, is_mega=is_mega):
                    cache = _build_cache_via_backend(is_sail, is_mega)
                    self.assertIs(cache["swa_first"], is_sail and is_mega)
                    self.assertFalse(cache["compact_paged_swa"])
                    tail = _build_cache_via_backend(is_sail, is_mega, tail=True)
                    self.assertIs(tail["swa_first"], is_sail and is_mega)
                    self.assertIs(tail["compact_paged_swa"], is_sail and is_mega)

    def test_offsets_follow_runtime_context(self):
        from sglang.srt.layers.attention.dsv4.sparse_prefill_utils import _cached_zeros
        from sglang.srt.runtime_context import (
            reset_context,
            restore_context,
            snapshot_context,
        )

        self.addCleanup(restore_context, snapshot_context())
        reset_context()
        device = torch.device("cpu")
        offsets = _cached_zeros(device)
        self.assertIs(_cached_zeros(device), offsets)
        self.assertEqual(_cached_zeros(torch.device("meta")).device.type, "meta")
        self.assertEqual(offsets.dtype, torch.int32)
        self.assertEqual(offsets.tolist(), [0, 0])
        reset_context()
        self.assertIsNot(_cached_zeros(device), offsets)

    def test_only_dense_tail_compacts(self):
        for kw in (dict(pad=1), dict(cp=object()), dict(scatter=torch.arange(4))):
            with self.subTest(**kw):
                cache = _build_cache_via_backend(True, True, tail=True, **kw)
                self.assertTrue(cache["swa_first"])
                self.assertFalse(cache["compact_paged_swa"])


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


def _build_cache_via_backend(
    is_sail, is_mega, *, tail=False, pad=0, cp=None, scatter=None
):
    cls = DeepseekV4MegaAttnBackend if is_mega else backend.DeepseekV4AttnBackend

    class PrefillBackend(cls):
        def __init__(self):
            pass

    obj = PrefillBackend()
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
    if tail:
        obj.forward_metadata.late_layer_tail = SimpleNamespace(
            extend_seq_lens=batch.extend_seq_lens,
            extend_seq_lens_cpu=batch.extend_seq_lens_cpu,
            cp_metadata=cp,
            scatter_indices=scatter,
        )
        core.swa_page_indices = torch.zeros((4, WINDOW), dtype=torch.int32)
        core.swa_topk_lengths = batch.extend_seq_lens.expand(4)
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
        obj._build_sparse_prefill_chunk_cache(batch, core, num_qo_tokens=4 + pad)
    return captured


if __name__ == "__main__":
    unittest.main()
