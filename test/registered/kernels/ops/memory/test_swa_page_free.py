import itertools
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.memory.allocator import get_and_clear_swa_pages
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=10, stage="base-a-jit-kernel-unit", runner_config="amd")


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA or HIP")
class TestSwaPageFree(CustomTestCase):
    @staticmethod
    def make_test_allocator(page_size, mapping):
        allocator = SWATokenToKVPoolAllocator.__new__(SWATokenToKVPoolAllocator)
        allocator.page_size = page_size
        allocator.full_to_swa_index_mapping = mapping
        allocator.free_group = None
        allocator.full_attn_allocator = PagedTokenToKVPoolAllocator(
            1024 * page_size, page_size, torch.int64, "cuda", None, False
        )
        allocator.swa_attn_allocator = PagedTokenToKVPoolAllocator(
            1024 * page_size, page_size, torch.int64, "cuda", None, False
        )
        allocator.swa_attn_allocator.free_pages = torch.empty_like(
            allocator.swa_attn_allocator.free_pages[:0]
        )
        return allocator

    def test_grouped_decode_retirement_matches_sequential(self):
        page_size = 128
        source = torch.arange(513 * page_size + 1, device="cuda", dtype=torch.int64)
        source[-1] = -1
        for sizes in ([], [1], [1] * 64, [1, 3, 0, 2] * 16):
            with self.subTest(sizes=sizes[:4], requests=len(sizes)):
                # Leave holes between independently owned requests. Every
                # request's full and SWA pages are disjoint.
                segments = [
                    source[(1 + r * 8) * page_size : (1 + r * 8 + n) * page_size]
                    for r, n in enumerate(sizes)
                ]
                old, new = [
                    self.make_test_allocator(page_size, source.clone())
                    for _ in range(2)
                ]
                self.assertTrue(new.can_batch_decode_swa_retirement())
                with patch.object(
                    SWATokenToKVPoolAllocator,
                    "_free_swa_pages_cuda",
                    autospec=True,
                    side_effect=SWATokenToKVPoolAllocator._free_swa_pages_cuda,
                ) as resolve:
                    for allocator, grouped in ((old, False), (new, True)):
                        resolve.reset_mock()
                        allocator.free_group_begin()
                        with (
                            allocator.batch_decode_swa_retirement()
                            if grouped
                            else nullcontext()
                        ):
                            for segment in segments:
                                allocator.free_swa_segment(segment, start_pos=128)
                            if grouped:
                                self.assertEqual(resolve.call_count, 0)
                            self.assertEqual(
                                allocator.swa_attn_allocator.available_size(), 0
                            )
                        allocator.free_group_end()
                        self.assertEqual(
                            resolve.call_count,
                            int(any(sizes)) if grouped else sum(n > 0 for n in sizes),
                        )
                torch.testing.assert_close(
                    new.full_to_swa_index_mapping, old.full_to_swa_index_mapping
                )
                torch.testing.assert_close(
                    new.swa_attn_allocator.free_pages, old.swa_attn_allocator.free_pages
                )
                self.assertEqual(
                    new.swa_attn_allocator.available_size(), sum(sizes) * page_size
                )

    def test_scheduler_groups_only_supported_decode_retirement(self):
        from sglang.srt.environ import envs
        from sglang.srt.managers import schedule_batch
        from sglang.srt.model_executor.forward_mode import ForwardMode

        page = 256
        rows = torch.arange(4 * page, device="cuda")
        for mode, opt_in, release_lock, cp_size, expected_launches in (
            (ForwardMode.DECODE, True, False, 1, 1),
            (ForwardMode.DECODE, False, False, 1, 2),
            (ForwardMode.DECODE, True, True, 1, 2),
            (ForwardMode.DECODE, True, False, 2, 2),
            (ForwardMode.EXTEND, True, False, 1, 2),
        ):
            with self.subTest(
                mode=mode, opt_in=opt_in, release_lock=release_lock, cp_size=cp_size
            ):
                allocator = self.make_test_allocator(page, rows.clone())
                reqs = [
                    SimpleNamespace(
                        decode_batch_idx=1,
                        seqlen=1025,
                        kv=SimpleNamespace(holds_kv=True),
                        segment=rows[i * page : (i + 1) * page],
                    )
                    for i in (1, 3)
                ]
                batch = SimpleNamespace(
                    forward_mode=mode,
                    tree_cache=SimpleNamespace(
                        supports_swa=lambda: True,
                        supports_prefix_sharing=lambda: False,
                        window_sub_pools=lambda: ("swa",),
                        swa_retain_window=128,
                        release_swa_prefix_lock=lambda _: None,
                    ),
                    token_to_kv_pool_allocator=allocator,
                    _window_eviction_trigger=lambda _: (lambda _: True, 128),
                    _evict_swa=lambda req, _pos, **_: allocator.free_swa_segment(
                        req.segment, start_pos=256
                    ),
                    reqs=reqs,
                    prefix_lens=[1024] * len(reqs),
                    enable_overlap=False,
                )
                with (
                    envs.SGLANG_OPT_PPU_BATCH_SWA_RETIREMENT.override(opt_in),
                    envs.SGLANG_OPT_RELEASE_PREFILL_SWA.override(release_lock),
                    patch.object(
                        schedule_batch,
                        "get_parallel",
                        return_value=SimpleNamespace(attn_cp_size=cp_size),
                    ),
                    patch.object(
                        schedule_batch,
                        "get_platform",
                        return_value=SimpleNamespace(is_sail=True),
                    ),
                    patch.object(
                        allocator,
                        "_free_swa_pages_cuda",
                        wraps=allocator._free_swa_pages_cuda,
                    ) as resolve,
                ):
                    schedule_batch.ScheduleBatch.maybe_evict_swa(batch)
                self.assertEqual(resolve.call_count, expected_launches)
                self.assertEqual(
                    allocator.swa_attn_allocator.free_pages.tolist(), [1, 3]
                )

    def test_resolve_and_clear_matches_reference(self):
        generator = torch.Generator().manual_seed(0)
        for page_size, num_pages, dtype, stride in itertools.product(
            (1, 4, 64, 128),
            (0, 1, 3, 65, 257),
            (torch.int32, torch.int64),
            (1, 3),
        ):
            with self.subTest(
                page_size=page_size,
                num_pages=num_pages,
                dtype=dtype,
                stride=stride,
            ):
                pool_pages = 2 * num_pages + 3
                pages = (
                    torch.randperm(pool_pages - 1, generator=generator)[:num_pages] + 1
                )
                representatives = pages * page_size + (
                    torch.arange(num_pages) % page_size
                )
                mapping_cpu = torch.arange(pool_pages * page_size) + 7 * page_size
                if num_pages > 1:
                    mapping_cpu[representatives[num_pages // 2]] = 0

                expected_peers = mapping_cpu[representatives]
                expected_mapping = mapping_cpu.clone()
                for page in pages.tolist():
                    expected_mapping[page * page_size : (page + 1) * page_size] = 0

                indices = torch.empty(num_pages * stride, dtype=dtype, device="cuda")[
                    ::stride
                ]
                indices.copy_(representatives)
                mapping = mapping_cpu.cuda()
                swa_pages, peers_mapped, page_mappings_valid = get_and_clear_swa_pages(
                    indices, mapping, page_size
                )

                self.assertIsNone(page_mappings_valid)
                self.assertTrue(
                    torch.equal(swa_pages.cpu(), expected_peers // page_size)
                )
                self.assertTrue(torch.equal(peers_mapped.cpu(), expected_peers > 0))
                self.assertTrue(torch.equal(mapping.cpu(), expected_mapping))

    def test_int32_mapping_last_page_before_sentinel(self):
        for page_size, check_page_mappings in itertools.product((1, 16), (False, True)):
            with self.subTest(
                page_size=page_size, check_page_mappings=check_page_mappings
            ):
                mapping_cpu = torch.arange(5 * page_size + 1, dtype=torch.int32)
                mapping_cpu[-1] = -1
                representative = mapping_cpu.numel() - 2
                expected_mapping = mapping_cpu.clone()
                expected_mapping[4 * page_size : 5 * page_size] = 0
                mapping = mapping_cpu.cuda()

                swa_pages, peers_mapped, page_mappings_valid = get_and_clear_swa_pages(
                    torch.tensor([representative], dtype=torch.int32, device="cuda"),
                    mapping,
                    page_size,
                    check_page_mappings=check_page_mappings,
                )

                self.assertEqual(swa_pages.dtype, torch.int32)
                self.assertEqual(swa_pages.item(), 4)
                self.assertTrue(peers_mapped.item())
                if check_page_mappings:
                    self.assertTrue(page_mappings_valid.item())
                self.assertTrue(torch.equal(mapping.cpu(), expected_mapping))

    def test_debug_rejects_out_of_bounds(self):
        mapping = torch.arange(33, device="cuda")
        expected_mapping = mapping.clone()
        for representative in (-1, 32, 33):
            with self.subTest(representative=representative):
                with self.assertRaisesRegex(
                    AssertionError, "FULL page representative out of bounds"
                ):
                    get_and_clear_swa_pages(
                        torch.tensor([representative], device="cuda"), mapping, 4, True
                    )
                self.assertTrue(torch.equal(mapping, expected_mapping))

    def test_page_mapping_validation(self):
        page_size = 4
        full_page = 3
        representative = full_page * page_size + 1
        swa_page = 7
        base_mapping = torch.zeros(12 * page_size, dtype=torch.int64)
        base_mapping[full_page * page_size : (full_page + 1) * page_size] = (
            torch.arange(swa_page * page_size, (swa_page + 1) * page_size)
        )
        base_mapping[full_page * page_size] = 0

        mixed_peer = full_page * page_size + 3
        for name, updates, expected_page, expected_peer, expected_valid in (
            ("valid", (), swa_page, True, True),
            ("missing_representative", ((representative, 0),), 0, False, False),
            (
                "multiple_peer_pages",
                ((mixed_peer, base_mapping[mixed_peer] + page_size),),
                swa_page,
                True,
                False,
            ),
        ):
            with self.subTest(name=name):
                mapping = base_mapping.clone()
                for index, value in updates:
                    mapping[index] = value
                expected_mapping = mapping.clone()
                expected_mapping[
                    full_page * page_size : (full_page + 1) * page_size
                ] = 0
                mapping = mapping.cuda()

                swa_pages, peers_mapped, page_mappings_valid = get_and_clear_swa_pages(
                    torch.tensor([representative], device="cuda"),
                    mapping,
                    page_size,
                    check_page_mappings=True,
                )

                self.assertEqual(swa_pages.item(), expected_page)
                self.assertEqual(peers_mapped.item(), expected_peer)
                self.assertIsNotNone(page_mappings_valid)
                self.assertEqual(page_mappings_valid.item(), expected_valid)
                self.assertTrue(torch.equal(mapping.cpu(), expected_mapping))


if __name__ == "__main__":
    unittest.main()
