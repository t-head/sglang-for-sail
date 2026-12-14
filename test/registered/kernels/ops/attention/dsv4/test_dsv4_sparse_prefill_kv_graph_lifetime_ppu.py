"""PPU capture-to-compaction regression for the sparse prefill workspace."""

import unittest
import weakref
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=35, suite="stage-a-test-1-gpu-ppu")


class TestSparsePrefillGraphLifetimePPU(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from sglang.srt.plugins import load_plugins

        load_plugins()

    def test_standard_capture(self):
        self._exercise_graph("standard")

    def test_breakable_capture(self):
        self._exercise_graph("breakable")

    def _exercise_graph(self, mode):
        from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
        from sglang.srt.layers.attention import deepseek_v4_backend as backend
        from sglang.srt.layers.attention.dsv4 import sparse_prefill_utils as helper

        self.assertTrue(backend.get_platform().is_ppu)
        dev = torch.device("cuda:0")
        layout = KVLayout.V41_NEW
        page_size = 256
        queries = 16
        a_rows, b_rows = 4096, 262144
        itemsize = torch.empty((), dtype=torch.bfloat16).element_size()
        c_rows = ((4 << 30) + helper.WORKSPACE_DIM * itemsize - 1) // (
            helper.WORKSPACE_DIM * itemsize
        )
        page = torch.empty(
            (1, layout.page_bytes(page_size)), dtype=torch.uint8, device=dev
        )
        entries = page.view(page_size, layout.bytes_per_token)
        col = torch.arange(512, device=dev, dtype=torch.int32)[None, :]
        row = torch.arange(page_size, device=dev, dtype=torch.int32)[:, None]
        entries[:, :512] = ((row * 13 + col * 7 + 11) % 17 + 38).to(torch.uint8)
        entries[:, 512:].fill_(127)
        b_page = page.clone()
        b_page.view(page_size, layout.bytes_per_token)[:, :512] = (
            (row * 13 + col * 7 + 19) % 17 + 38
        ).to(torch.uint8)
        pool = SimpleNamespace(
            get_swa_key_buffer_radix=lambda _: page,
            get_swa_key_layout=lambda: layout,
        )
        b_pool = SimpleNamespace(
            get_swa_key_buffer_radix=lambda _: b_page,
            get_swa_key_layout=lambda: layout,
        )
        indices = torch.full((queries, 128), -1, device=dev, dtype=torch.int32)
        indices[:, 0] = torch.arange(queries, device=dev, dtype=torch.int32)
        indices[:, 1] = 31
        indices[:, 2] = indices[:, 0]  # A duplicate must be preserved.
        lengths = torch.full((queries,), 3, device=dev, dtype=torch.int32)
        rng = torch.Generator(device=dev).manual_seed(31415)
        q = (
            torch.randn(
                (queries, 1, 64, 512), dtype=torch.bfloat16, device=dev, generator=rng
            )
            * 0.1
        )
        sink = torch.zeros(64, dtype=torch.float32, device=dev)
        caches = [
            SimpleNamespace(
                c0_combined_indices=indices,
                c0_combined_lens=lengths,
                swa_token_ids=torch.arange(
                    rows, device=dev, dtype=torch.int32
                ).remainder_(page_size),
                swa_page_size=page_size,
            )
            for rows in (a_rows, b_rows, c_rows)
        ]
        self.assertFalse(
            helper.should_compact_sparse_prefill_kv(b_rows, indices.numel())
        )
        self.assertTrue(
            helper.should_compact_sparse_prefill_kv(c_rows, indices.numel())
        )
        buffer = helper.SparsePrefillKVBuffer(dev)
        obj = SimpleNamespace(
            forward_metadata=SimpleNamespace(sparse_prefill_cache=caches[0]),
            sparse_prefill_kv_buffer=buffer,
            dsv4_prefill_backend="flashmla_sparse",
            head_dim_v=512,
            softmax_scale=512**-0.5,
        )

        def run(i, query=q):
            obj.forward_metadata.sparse_prefill_cache = caches[i]
            return backend.DeepseekV4AttnBackend._forward_prefill_sparse(
                obj, query, 0, 0, None, b_pool if i == 1 else pool, None, sink
            )

        def memory(stage):
            torch.cuda.synchronize()
            live = torch.cuda.memory_allocated(dev)
            peak = torch.cuda.max_memory_allocated(dev)
            print(
                f"graph={mode} stage={stage} memory_allocated={live} "
                f"max_memory_allocated={peak}",
                flush=True,
            )
            return live

        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream(dev))
        # Warm the ordinary BF16 path before graph capture; warmup must not pin A.
        with torch.cuda.stream(stream):
            expected = run(0).clone()
        stream.synchronize()
        self.assertFalse(buffer._graph_buffers)
        self.assertFalse(buffer._buffer_used_by_graph)
        self.assertTrue(torch.isfinite(expected).all().item())
        self.assertGreater(expected.abs().max().item(), 0)
        a_ref = weakref.ref(buffer._buffer)
        a_ptr = buffer._buffer.data_ptr()
        a_bytes = buffer._buffer.numel() * buffer._buffer.element_size()
        torch.cuda.reset_peak_memory_stats(dev)
        break_calls = 0
        self.assertIn(mode, ("standard", "breakable"))
        if mode == "standard":
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = run(0)
        else:
            from sglang.srt.model_executor.runner_backend_utils import (
                breakable_cuda_graph as bcg,
            )

            # As in the model, attention runs eagerly between two graph segments
            # and writes into a static tensor consumed by the second segment.
            static_query = q.clone()
            bridge = expected.clone()
            output = torch.empty_like(expected)
            stream.wait_stream(torch.cuda.current_stream(dev))

            @bcg.eager_on_graph(enable=True)
            def attention(src, dst):
                nonlocal break_calls
                self.assertFalse(torch.cuda.is_current_stream_capturing())
                break_calls += 1
                dst.copy_(run(0, src))

            graph = bcg.BreakableCUDAGraph()
            with bcg.BreakableCUDAGraphCapture(graph, stream=stream):
                static_query.copy_(q)
                attention(static_query, bridge)
                output.copy_(bridge)
            self.assertEqual(len(graph._segments), 2)
            self.assertEqual(break_calls, 1)
        after_capture = memory("after_capture")
        retained_count = int(mode == "standard")
        self.assertEqual(buffer._buffer_used_by_graph, bool(retained_count))
        self.assertEqual(len(buffer._graph_buffers), retained_count)
        self.assertIsNotNone(a_ref())
        if retained_count:
            self.assertIs(buffer._graph_buffers[0], a_ref())
            self.assertEqual(buffer._graph_buffers[0].data_ptr(), a_ptr)
        eager_output = run(1)
        self.assertFalse(torch.equal(eager_output, expected))
        del eager_output
        after_growth = memory("after_eager_growth")
        b_ref = weakref.ref(buffer._buffer)
        b_ptr = buffer._buffer.data_ptr()
        b_bytes = buffer._buffer.numel() * buffer._buffer.element_size()
        self.assertNotEqual(b_ptr, a_ptr)
        self.assertFalse(buffer._buffer_used_by_graph)
        self.assertEqual(len(buffer._graph_buffers), retained_count)
        if retained_count:
            self.assertIs(buffer._graph_buffers[0], a_ref())
            self.assertGreaterEqual(after_growth - after_capture, b_bytes)
        else:
            self.assertIsNone(a_ref())
            # Growth replaces A rather than adding B on top of it. Allow
            # 1 MiB for runtime rounding, less than A's 4 MiB allocation.
            self.assertAlmostEqual(
                after_growth - after_capture, b_bytes - a_bytes, delta=1 << 20
            )

        compacted = run(2)
        after_compact = memory("after_compaction")
        self.assertIsNone(buffer._buffer)
        self.assertIsNone(b_ref())
        self.assertEqual(len(buffer._graph_buffers), retained_count)
        if retained_count:
            self.assertIs(buffer._graph_buffers[0], a_ref())
            self.assertEqual(buffer._graph_buffers[0].data_ptr(), a_ptr)
        else:
            self.assertIsNone(a_ref())
        # The compacted result remains live; allow 1 MiB for it and runtime rounding.
        self.assertGreaterEqual(after_growth - after_compact, b_bytes - (1 << 20))
        torch.testing.assert_close(compacted, expected, atol=0, rtol=0)
        for _ in range(2):
            # Make a silently skipped replay fail even if a prior result was correct.
            output.zero_()
            stream.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()
            torch.testing.assert_close(output, expected, atol=0, rtol=0)
        memory("after_replay")
        self.assertIsNone(b_ref())
        self.assertEqual(len(buffer._graph_buffers), retained_count)
        if retained_count:
            self.assertEqual(buffer._graph_buffers[0].data_ptr(), a_ptr)
        if mode == "breakable":
            self.assertEqual(break_calls, 3)
            self.assertIsNone(a_ref())
            self.assertFalse(buffer._buffer_used_by_graph)


if __name__ == "__main__":
    unittest.main(verbosity=2)
