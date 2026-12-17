"""Single-PPU parity and contention probe; no server or collectives."""

import gc
import os
import statistics
import unittest
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang.kernels.jit.utils.common import is_sail_runtime
from sglang.srt.layers.attention.deepseek_v4_backend import (
    DeepseekV4AttnBackend,
    DSV4RawVerifyMetadata,
    _GraphBucket,
)
from sglang.srt.model_executor.cuda_graph_buffer_registry import (
    CudaGraphBufferRegistry,
    GraphSlot,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.model_executor.runner.early_verify_metadata import (
    PPU_VERIFY_BATCH_SIZES,
    EarlyVerifyMetadata,
    VerifyInputSources,
)
from sglang.srt.model_executor.runner_utils.capture_mode import model_capture_mode
from sglang.srt.runtime_context import get_parallel
from sglang.srt.speculative.dspark_components.dspark_draft_sampler import (
    VerifyIDsGraphOutput,
)
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=30, suite="extra-test-1-gpu-ppu")

WIDTH, CONTEXT, PAGE = 4, 128 * 1024, 256


def _gpu_graph(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    # The mock backend binds partials to itself. Collect any old graph-owning
    # fixture cycles before capture, where a graph destructor is not allowed.
    gc.collect()
    was_enabled = gc.isenabled()
    gc.disable()
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=stream):
            fn()
    finally:
        if was_enabled:
            gc.enable()
    return graph


def _probe_contended_draft(draft, prep, stage, complete, head):
    """Between-stage contention probe with fixed BF16 work, not model timing."""
    results = {False: [], True: []}
    for enabled in (False, True, True, False) * 20:
        start, end, joined = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        head.record()
        start.record()
        draft.replay()
        end.record()
        if enabled:
            stage()
            complete()
        else:
            prep.replay()
        joined.record()
        joined.synchronize()
        results[enabled].append((start.elapsed_time(end), start.elapsed_time(joined)))
    for enabled, samples in results.items():
        draft_ms, joined_ms = map(statistics.median, zip(*samples))
        print(
            f"overlap={enabled}: synthetic Draft {draft_ms:.4f} ms, Draft + metadata {joined_ms:.4f} ms"
        )


class TestDSV41EarlyVerifyB64(unittest.TestCase):
    def test_multi_bucket_verify_ids_graph_and_copy_fallback(self):
        if not is_sail_runtime() or torch.cuda.get_device_capability() != (8, 9):
            self.skipTest("Requires PPU sm89")
        buckets = PPU_VERIFY_BATCH_SIZES
        max_bs = max(buckets)
        ids = torch.empty(max_bs * WIDTH, device="cuda", dtype=torch.int64)
        runner = DecodeCudaGraphRunner.__new__(DecodeCudaGraphRunner)
        runner.max_bs = max_bs
        runner.capture_bs = list(buckets)
        runner.ppu_early_verify_bs = 64
        runner.captured_req_width = WIDTH
        runner._private_ppu_verify_ids = True
        runner.buffers = SimpleNamespace(input_ids=ids)
        routing = VerifyIDsGraphOutput(runner.dspark_verify_ids_output(max_bs, WIDTH))
        # Draft's anchor column is a strided view, not a packed vector.
        draft_input = torch.zeros((max_bs, WIDTH), device="cuda", dtype=torch.int64)
        tokens = torch.zeros((max_bs, WIDTH - 1), device="cuda", dtype=torch.int64)
        observed = torch.empty_like(ids)
        registry = CudaGraphBufferRegistry(
            device=ids.device, max_bs=max_bs, max_num_tokens=ids.numel()
        )
        registry.register_slot(
            GraphSlot("input_ids", lambda bs, n: (n,), torch.int64), bind=ids
        )
        writers = {
            bs: _gpu_graph(lambda bs=bs: routing.write(draft_input[:bs, 0], tokens))
            for bs in buckets
        }
        readers = {
            bs: _gpu_graph(
                lambda bs=bs: observed[: bs * WIDTH].copy_(ids[: bs * WIDTH])
            )
            for bs in buckets
        }
        # Interleave growing, shrinking, padded, and nonuniform-DP batches. The
        # same max-sized allocations and both graph sets live for the whole test.
        steps = [
            (8, 8, 8),
            (256, 256, 256),
            (32, 31, 32),
            (32, 32, 32),
            (128, 128, 127),
            (16, 16, 16),
            (64, 64, 64),
            (128, 128, 128),
            (256, 255, 256),
            (64, 64, 63),
            (8, 8, 8),
            (256, 256, 256),
        ]
        with patch(
            "sglang.srt.model_executor.runner.decode_cuda_graph_runner.get_parallel",
            return_value=SimpleNamespace(attn_dp_size=2),
        ):
            for i, (bucket, raw, peer) in enumerate(steps, 1):
                with self.subTest(bucket=bucket, raw=raw, peer=peer):
                    draft_input[:, 0] = torch.arange(max_bs, device="cuda") + i * 1000
                    tokens.copy_(
                        draft_input[:, :1] * 10 + torch.arange(3, device="cuda")
                    )
                    expected = torch.cat((draft_input[:raw, :1], tokens[:raw]), dim=1)
                    ids.fill_(-1)
                    routing.normal.fill_(-2)
                    batch = SimpleNamespace(
                        forward_mode=ForwardMode.DECODE,
                        can_run_decode_cuda_graph=True,
                        dp_spec_prefill_coordination_applied=False,
                        is_extend_in_batch=False,
                        seq_lens=torch.empty(raw),
                        global_num_tokens=[raw, peer],
                    )
                    direct = runner.want_ppu_verify_ids_in_place(batch)
                    self.assertEqual(direct, bucket == raw == peer)
                    routing.stage(direct)
                    writers[bucket].replay()
                    source = routing.read(raw).flatten()
                    skip = runner._verify_ids_already_in_place(source, raw * WIDTH)
                    self.assertEqual(skip, direct)
                    untouched = routing.normal if direct else ids
                    self.assertTrue(torch.all(untouched == (-2 if direct else -1)))
                    registry.fill_from(
                        SimpleNamespace(input_ids=source),
                        raw_bs=raw,
                        padded_bs=bucket,
                        raw_num_tokens=raw * WIDTH,
                        padded_num_tokens=bucket * WIDTH,
                        skip_slots=frozenset({"input_ids"} if skip else ()),
                    )
                    readers[bucket].replay()
                    self.assertTrue(
                        torch.equal(observed[: raw * WIDTH], expected.flatten())
                    )
                    self.assertTrue(
                        torch.all(observed[raw * WIDTH : bucket * WIDTH] == -1)
                    )

    def test_private_verify_ids_after_graph_replay(self):
        for bs in (8, 16, 32, 64, 128, 256):
            with self.subTest(bs=bs):
                self._check_private_verify_ids(bs)

    def _check_private_verify_ids(self, bs):
        if not is_sail_runtime() or torch.cuda.get_device_capability() != (8, 9):
            self.skipTest("Requires PPU sm89")
        runner = DecodeCudaGraphRunner.__new__(DecodeCudaGraphRunner)
        runner.max_bs = bs
        runner.captured_req_width = WIDTH
        runner._private_ppu_verify_ids = True
        runner.buffers = SimpleNamespace(
            input_ids=torch.empty(bs * WIDTH, device="cuda", dtype=torch.int64)
        )
        ids_out = runner.dspark_verify_ids_output(bs, WIDTH)
        self.assertIsNotNone(ids_out)
        self.assertIsNone(runner.dspark_verify_ids_output(bs // 2, WIDTH))
        self.assertIsNone(runner.dspark_verify_ids_output(bs, WIDTH - 1))
        anchors = torch.arange(bs, device="cuda", dtype=torch.int64)[:, None]
        drafts = (anchors * 10).repeat(1, WIDTH - 1)

        def write_ids():
            torch.cat((anchors, drafts), dim=1, out=ids_out)

        writer = _gpu_graph(write_ids)
        observed = torch.empty_like(ids_out)
        reader = _gpu_graph(
            lambda: observed.copy_(runner.buffers.input_ids.view_as(observed))
        )
        for step in range(3):
            anchors.add_(7)
            drafts.copy_(anchors * (step + 3))
            writer.replay()
            reader.replay()
            self.assertTrue(
                runner._verify_ids_already_in_place(ids_out.flatten(), bs * WIDTH)
            )
            self.assertFalse(
                runner._verify_ids_already_in_place(observed.flatten(), bs * WIDTH)
            )
            self.assertTrue(torch.equal(observed, torch.cat((anchors, drafts), dim=1)))

    def test_metadata_and_kv_slots_after_graph_replay(self):
        # This fixture builds the attention metadata without a model runner.
        with get_parallel().override(attn_cp_size=1, attn_cp_rank=0):
            for bs in PPU_VERIFY_BATCH_SIZES:
                with self.subTest(bs=bs):
                    self._check_metadata_and_kv_slots_after_graph_replay(bs)

    def _check_metadata_and_kv_slots_after_graph_replay(self, BS):
        if not is_sail_runtime() or torch.cuda.get_device_capability() != (8, 9):
            self.skipTest("Requires PPU sm89")
        ROWS, KEY = BS * WIDTH, (BS, "ppu_early_verify_b64")
        dev = "cuda"
        kw = dict(dtype=torch.int32, device=dev)
        stride = torch.arange(CONTEXT, **kw)
        req_to_token = torch.arange(BS + 7, **kw)[:, None] * PAGE + stride[None, :]
        full_to_swa = torch.arange(CONTEXT + (BS + 8) * PAGE, **kw) // 2
        backend = SimpleNamespace(
            _early_verify_metadata_ids=set(),
            _v41f_qkv_slots_enabled=False,
            cuda_graph_metadata_of_bucket_and_bs={_GraphBucket.TARGET_VERIFY: {}},
            online_c128_mtp=SimpleNamespace(state_slot_offset=lambda: 0),
            token_to_kv_pool=SimpleNamespace(
                request_window=None,
                swa_req_ring_size=None,
                full_to_swa_index_mapping=full_to_swa,
                translate_loc_from_full_to_swa=lambda loc: full_to_swa[loc.long()],
                get_index_k_page_size=lambda _: 128,
            ),
            _uses_small_attn_metadata=lambda *_: True,
            speculative_num_draft_tokens=WIDTH,
            req_to_token=req_to_token,
            MAX_SEQ_LEN_FOR_CAPTURE=CONTEXT,
            page_size=PAGE,
            present_ratios=(1, 2),
            low_ratios=(1, 2),
            has_c4=False,
            has_c128=False,
            trtllm_attn=False,
            is_dspark_draft=False,
            index_topk=512,
            index_head_dim=128,
            index_n_heads=32,
            dsa_topk_backend=SimpleNamespace(should_use_topk_v2=lambda: False),
            enable_deepseek_v4_fp4_indexer=False,
            cuda_int32_kwargs=kw,
        )
        for name in (
            "expand_extend_with_same_length",
            "make_core_attn_metadata",
            "init_forward_metadata_indexer",
            "make_forward_metadata_from_raw_verify",
            "_install_early_verify_metadata",
        ):
            setattr(
                backend, name, partial(getattr(DeepseekV4AttnBackend, name), backend)
            )

        registry = CudaGraphBufferRegistry(
            device=torch.device(dev), max_bs=BS, max_num_tokens=ROWS
        )
        for name in ("req_pool_indices", "seq_lens", "out_cache_loc", "positions"):
            per_request = name in ("req_pool_indices", "seq_lens")
            registry.register_slot(
                GraphSlot(
                    name,
                    (lambda bs, mt: (bs,)) if per_request else (lambda bs, mt: (mt,)),
                    torch.int32,
                    axis="bs" if per_request else "tokens",
                )
            )
        slots = {
            key: registry.get_slot(key).buffer
            for key in VerifyInputSources.__struct_fields__
        }
        extend_lens = torch.full((BS,), WIDTH, **kw)

        def raw(src):
            return DSV4RawVerifyMetadata(
                src["req_pool_indices"],
                src["seq_lens"],
                src["out_cache_loc"],
                extend_seq_lens=extend_lens,
            )

        rid = torch.arange(BS, **kw)
        qid = torch.arange(WIDTH, **kw)

        def source(step):
            owners = (rid * 11 + step * 5) % (BS + 7)
            lens = CONTEXT - 1536 + (rid * 13 + 37 * step) % 1024
            pos = (lens[:, None] + qid).flatten()
            loc = req_to_token[owners.repeat_interleave(WIDTH).long(), pos.long()]
            return dict(
                req_pool_indices=owners, seq_lens=lens, positions=pos, out_cache_loc=loc
            )

        def install():
            backend._install_early_verify_metadata(
                graph_key=BS,
                raw_metadata=raw(slots),
                out_cache_loc=slots["out_cache_loc"],
            )

        registry.copy_slots(source(0))
        install()
        captured = backend.forward_metadata
        prep = _gpu_graph(install)

        class Glue:
            def replay(self, key):
                assert key == KEY
                prep.replay()

        early = EarlyVerifyMetadata(device=dev, log_every=1000)
        head = torch.cuda.Event()
        src = source(0)

        def stage():
            early.stage(
                glue=Glue(),
                key=KEY,
                registry=registry,
                sources=VerifyInputSources(**src),
                after=head,
            )

        def complete():
            self.assertTrue(early.take(key=KEY, forward_batch=SimpleNamespace(**src)))

        def read_metadata(meta):
            core = meta.core_attn_metadata
            return (
                core.raw_out_loc,
                core.swa_out_cache_loc,
                core.page_table,
                core.seq_lens_casual,
                core.positions_casual,
                core.swa_page_indices,
                core.swa_topk_lengths,
                core.c1_out_loc,
                core.c2_out_loc,
                meta.c1_indexer_metadata.page_table,
                meta.c2_indexer_metadata.page_table,
                meta.c1_indexer_metadata.compressed_seq_lens,
                meta.c2_indexer_metadata.compressed_seq_lens,
                meta.c1_indexer_metadata.request_indices,
                meta.c2_indexer_metadata.request_indices,
                meta.c1_indexer_metadata.deep_gemm_metadata.indices,
                meta.c2_indexer_metadata.deep_gemm_metadata.indices,
            )

        captured_buffers = read_metadata(captured)
        observed = tuple(torch.empty_like(x) for x in captured_buffers)

        def consume():
            for dst, value in zip(observed, captured_buffers):
                dst.copy_(value)

        ref_slots = {key: value.clone() for key, value in src.items()}
        reference = ()

        def normal_prep():
            nonlocal reference
            backend.forward_metadata = raw(ref_slots)
            ref_batch = SimpleNamespace(
                **ref_slots,
                forward_mode=ForwardMode.TARGET_VERIFY,
                ragged_verify_layout=None,
                spec_info=SimpleNamespace(draft_token_num=WIDTH),
            )
            DeepseekV4AttnBackend.init_forward_metadata_in_graph(backend, ref_batch)
            reference = read_metadata(backend.forward_metadata)

        with model_capture_mode():
            normal_graph = _gpu_graph(normal_prep)
        consumer = _gpu_graph(consume)
        for step in (0, 1, 2, 0):
            src = source(step)
            for key, value in src.items():
                ref_slots[key].copy_(value)
            head.record()
            stage()
            complete()
            consumer.replay()
            normal_graph.replay()
            for i, (a, b) in enumerate(zip(observed, reference)):
                self.assertTrue(torch.equal(a, b), f"step={step}, metadata field {i}")
            self.assertTrue(torch.equal(observed[0], src["out_cache_loc"]))
            self.assertTrue(
                torch.equal(observed[1], full_to_swa[src["out_cache_loc"].long()])
            )

        # Timing is opt-in and happens only after checking the replay outputs.
        if os.environ.get("PPU_EARLY_VERIFY_B64_TIMING") == "1":
            a = torch.randn((BS, 4096), device=dev, dtype=torch.bfloat16)
            b = torch.randn((4096, 3072), device=dev, dtype=torch.bfloat16)
            out = torch.empty((BS, 3072), device=dev, dtype=torch.bfloat16)

            def draft_work():
                for _ in range(16):
                    torch.mm(a, b, out=out)

            draft = _gpu_graph(draft_work)
            _probe_contended_draft(draft, normal_graph, stage, complete, head)


if __name__ == "__main__":
    unittest.main()
