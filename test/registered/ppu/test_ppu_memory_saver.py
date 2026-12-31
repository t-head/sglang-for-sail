# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Single-device PPU test for native SAIL HGGC VMM TorchMemorySaverAdapter."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.metadata import normal_decode_set_metadata
from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.managers.io_struct import ResumeMemoryOccupationReqInput
from sglang.srt.managers.scheduler_components.weight_updater import (
    SchedulerWeightUpdaterManager,
)
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.utils.device import is_sail
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=20, suite="extra-test-1-gpu-ppu")


@unittest.skipUnless(is_sail(), "Requires SAIL PPU hardware")
class TestPpuMemorySaver(CustomTestCase):
    def test_pause_resume_preserves_va_and_releases_device_memory(self) -> None:
        adapter = TorchMemorySaverAdapter.create(enable=True)
        self.assertTrue(adapter.enabled)

        numel = 32 * 1024 * 1024  # 128 MiB int32
        with adapter.region("weights", enable_cpu_backup=True):
            weights = torch.arange(numel, dtype=torch.int32, device="cuda")
            with adapter.disable():
                expected = torch.arange(numel, dtype=torch.int32, device="cuda")
                untracked = torch.full((1024,), 9.0, dtype=torch.float32, device="cuda")
        with adapter.region("kv_cache", enable_cpu_backup=False):
            kv = torch.full((numel,), 3.5, dtype=torch.float32, device="cuda")

        weights_ptr = weights.data_ptr()
        kv_ptr = kv.data_ptr()
        torch.cuda.synchronize()
        free_before_pause, _ = torch.cuda.mem_get_info()

        # Pause kv_cache only: weights stay readable and >=96 MiB is freed.
        adapter.pause("kv_cache")
        torch.cuda.synchronize()
        free_after_kv, _ = torch.cuda.mem_get_info()
        self.assertGreater(free_after_kv - free_before_pause, 96 * 1024 * 1024)
        self.assertTrue(torch.equal(weights, expected))

        # Pause weights as well: both regions release physical device memory,
        # while the disabled tensor stays readable on device.
        adapter.pause("weights")
        torch.cuda.synchronize()
        free_while_paused, _ = torch.cuda.mem_get_info()
        self.assertGreater(
            free_while_paused - free_before_pause,
            192 * 1024 * 1024,
            "Expected >=192 MiB freed while weights and kv_cache are paused",
        )
        self.assertAlmostEqual(float(untracked.mean().item()), 9.0)

        # Resume and verify VA stability, CPU backup integrity, and zero-filled
        # unbacked KV pages (even after churning physical pages with NaN bytes).
        for _ in range(2):
            with adapter.disable():
                dirty = torch.full(
                    (numel,), float("nan"), dtype=torch.float32, device="cuda"
                )
                torch.cuda.synchronize()
                del dirty
                torch.cuda.empty_cache()

            adapter.resume("weights")
            adapter.resume("kv_cache")
            self.assertEqual(weights.data_ptr(), weights_ptr)
            self.assertEqual(kv.data_ptr(), kv_ptr)
            self.assertTrue(torch.equal(weights, expected))
            self.assertEqual(int(torch.count_nonzero(kv).item()), 0)
            kv.fill_(4.25)
            torch.cuda.synchronize()
            self.assertAlmostEqual(float(kv[0].item()), 4.25)

            adapter.pause("kv_cache")
            adapter.pause("weights")
            torch.cuda.synchronize()

        adapter.resume("weights")
        adapter.resume("kv_cache")
        self.assertEqual(int(weights[123].item()), 123)

    def test_pause_resume_replays_padded_decode_metadata_graph(self) -> None:
        adapter = TorchMemorySaverAdapter.create(enable=True)
        self.assertTrue(adapter.enabled)

        batch_size = 4
        page_size = 16
        max_seq_pages = 4
        poison = 0x5A5A5A5A
        req_to_token_pool = ReqToTokenPool(
            size=64, max_context_len=64, device="cuda", enable_memory_saver=True
        )
        req_to_token_ptr = req_to_token_pool.req_to_token.data_ptr()
        req_to_token_pool.req_to_token[1, 0] = 32

        with adapter.disable():
            req_pool_indices = torch.tensor(
                [1, 0, 0, 0], dtype=torch.int64, device="cuda"
            )
            seq_lens = torch.tensor([16, 1, 1, 1], dtype=torch.int64, device="cuda")
            cache_seqlens_int32 = torch.empty(
                batch_size, dtype=torch.int32, device="cuda"
            )
            cu_seqlens_k = torch.empty(batch_size + 1, dtype=torch.int32, device="cuda")
            page_table = torch.full(
                (batch_size, max_seq_pages), -1, dtype=torch.int32, device="cuda"
            )

        def _run_metadata() -> None:
            normal_decode_set_metadata(
                cache_seqlens_int32,
                cu_seqlens_k,
                page_table,
                req_to_token_pool.req_to_token,
                req_pool_indices,
                max_seq_pages,
                seq_lens,
                seq_len_delta=0,
                page_size=page_size,
            )

        warmup_stream = torch.cuda.Stream()
        warmup_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup_stream):
            _run_metadata()
        torch.cuda.current_stream().wait_stream(warmup_stream)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with adapter.cuda_graph(graph):
            _run_metadata()
        page_table.fill_(-1)
        graph.replay()
        torch.cuda.synchronize()
        self.assertEqual(page_table[:, 0].tolist(), [2, 0, 0, 0])

        class _DirtyResumeAdapter:
            def resume(self, tag: str) -> None:
                adapter.resume(tag)
                # Simulate recycled HGGC physical pages retaining stale non-zero bytes.
                req_to_token_pool.req_to_token.fill_(poison)

        paused = False
        try:
            adapter.pause(GPU_MEMORY_TYPE_KV_CACHE)
            paused = True
            with adapter.disable():
                dirty = torch.full(
                    (1024 * 1024,), poison, dtype=torch.int32, device="cuda"
                )
                torch.cuda.synchronize()
                del dirty
                torch.cuda.empty_cache()

            with patch(
                "sglang.srt.managers.scheduler_components.weight_updater.get_parallel",
                return_value=SimpleNamespace(tp_group=SimpleNamespace(cpu_group=None)),
            ):
                updater = SchedulerWeightUpdaterManager(
                    tp_worker=SimpleNamespace(
                        model_runner=SimpleNamespace(
                            token_to_kv_pool=None,
                            req_to_token_pool=req_to_token_pool,
                        )
                    ),
                    draft_worker=None,
                    memory_saver_adapter=_DirtyResumeAdapter(),
                    flush_cache=lambda **_kw: True,
                    is_fully_idle=lambda: True,
                    offload_tags={GPU_MEMORY_TYPE_KV_CACHE},
                )
            updater.resume_memory_occupation(
                ResumeMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_KV_CACHE])
            )
            paused = False

            self.assertEqual(
                req_to_token_pool.req_to_token.data_ptr(), req_to_token_ptr
            )
            self.assertEqual(int(req_to_token_pool.req_to_token[2, 0].item()), poison)

            # Update only the live request row; padded row 0 must remain cleared.
            req_to_token_pool.req_to_token[1, 0] = 48
            page_table.fill_(-1)
            graph.replay()
            torch.cuda.synchronize()
            self.assertEqual(page_table[:, 0].tolist(), [3, 0, 0, 0])
        finally:
            if paused:
                adapter.resume(GPU_MEMORY_TYPE_KV_CACHE)
            graph.reset()
            torch.cuda.synchronize()


if __name__ == "__main__":
    unittest.main()
