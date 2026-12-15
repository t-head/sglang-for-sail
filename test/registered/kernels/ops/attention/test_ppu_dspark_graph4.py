"""Native and Q64/KV4 Draft Graph4 replay with changing paged KV lengths."""

import os
import unittest
from types import SimpleNamespace

import torch
from sglang.srt.utils import get_device_sm, is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=180, suite="stage-a-test-1-gpu-ppu")


@unittest.skipUnless(
    torch.cuda.is_available() and is_sail() and get_device_sm() == 89,
    "requires an M890 PPU",
)
class TestPpuDsparkGraph4(CustomTestCase):
    def test_specialized_and_native_replay_match_with_live_lengths(self):
        library = os.environ.get("SGLANG_SAIL_DSPARK_DRAFT_Q64_KV4_LIBRARY")
        if not library:
            self.skipTest("the qualified Graph4 library was not supplied")

        import flashinfer
        from sglang.srt.layers.attention.flashinfer_backend import fast_prefill_plan
        from sglang.srt.layers.attention.flashinfer_dspark_q64_kv4 import (
            install_wrapper,
            load_module,
        )

        torch.manual_seed(470)
        batch_size, width, num_heads, kv_heads, dim = 4, 5, 16, 4, 128
        capacity = 8192
        query = torch.randn(
            (batch_size * width, num_heads, dim),
            dtype=torch.bfloat16,
            device="cuda",
        )
        kv = torch.randn(
            (capacity, 2, 1, kv_heads, dim), dtype=torch.bfloat16, device="cuda"
        ).to(torch.float8_e4m3fn)
        qo_host = torch.arange(batch_size + 1, dtype=torch.int32) * width
        qo_device = qo_host.cuda()
        last_page = torch.ones(batch_size, device="cuda", dtype=torch.int32)

        wrappers = [
            flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device="cuda"),
                "NHD",
                use_cuda_graph=True,
                qo_indptr_buf=torch.empty(
                    batch_size + 1, device="cuda", dtype=torch.int32
                ),
                paged_kv_indptr_buf=torch.empty(
                    batch_size + 1, device="cuda", dtype=torch.int32
                ),
                paged_kv_indices_buf=torch.empty(
                    capacity, device="cuda", dtype=torch.int32
                ),
                paged_kv_last_page_len_buf=last_page.clone(),
                backend="fa2",
            )
            for _ in range(2)
        ]

        def metadata(lengths):
            host_lengths = torch.tensor(lengths, dtype=torch.int32)
            host_indptr = torch.zeros(batch_size + 1, dtype=torch.int32)
            host_indptr[1:] = host_lengths.cumsum(0)
            indices = torch.randperm(capacity, device="cuda", dtype=torch.int32)[
                : int(host_indptr[-1])
            ]
            return host_lengths, host_indptr, host_indptr.cuda(), indices

        lengths, host_indptr, device_indptr, indices = metadata([6] * batch_size)
        for wrapper in wrappers:
            wrapper.plan(
                qo_device,
                device_indptr,
                indices,
                last_page,
                num_heads,
                kv_heads,
                dim,
                1,
                q_data_type=query.dtype,
                kv_data_type=kv.dtype,
            )
        capture_batch = SimpleNamespace(
            seq_lens_cpu=torch.ones(batch_size, dtype=torch.int64),
            spec_info=SimpleNamespace(num_tokens_per_req=width),
        )
        install_wrapper(wrappers[1], capture_batch, load_module(library))

        graphs, outputs = [], []
        for wrapper in wrappers:
            wrapper.run(query, kv)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = wrapper.run(query, kv)
            graphs.append(graph)
            outputs.append(output)

        for step, live_lengths in enumerate(
            ([6, 17, 129, 513], [65, 511, 7, 1024], [1025, 257, 7, 4097])
        ):
            with self.subTest(lengths=live_lengths):
                lengths, host_indptr, device_indptr, indices = metadata(live_lengths)
                query.normal_()
                kv.copy_(torch.randn_like(kv, dtype=torch.bfloat16).to(kv.dtype))
                for index, wrapper in enumerate(wrappers):
                    fast_prefill_plan(
                        wrapper,
                        qo_device,
                        device_indptr,
                        indices,
                        last_page,
                        num_heads,
                        kv_heads,
                        dim,
                        1,
                        q_data_type=query.dtype,
                        kv_data_type=kv.dtype,
                        qo_indptr_host=qo_host,
                        kv_indptr_host=host_indptr,
                        kv_lens_host=lengths,
                        max_q_len=width,
                        max_kv_len=max(live_lengths),
                        uniform_q_len=width if index else 0,
                    )
                order = (0, 1) if step % 2 == 0 else (1, 0)
                for index in order:
                    graphs[index].replay()
                torch.testing.assert_close(outputs[1], outputs[0], rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    unittest.main()
