"""Accuracy of the PPU MegaAttention path of DeepSeek-V4.1 against a CPU fp32 reference.

Covers what the PPU path changes: wq_b rows permuted into the kernel's query
order, the per-token FP8 output of flash_mla_mega_prefill on both the generic
(SWA-only, top-k 128) and the hs64 (compressed, top-k 640) kernels, and wo_a run
as a per-token x per-channel FP8 einsum.
"""

import functools
import unittest
from contextlib import ExitStack
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.utils.device import get_device_sm, is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=120, suite="extra-test-1-gpu-ppu")

HEADS, HEAD_DIM, ROPE_DIM = 64, 512, 64
GROUPS, O_LORA_RANK, Q_LORA_RANK = 8, 1024, 1280
SWA_WINDOW, INDEX_TOPK = 128, 512
TOKENS, N_COMPRESSED, MAX_POS = 256, 8192, 16384
# (layer kind, attention top-k): SWA-only layers and compressed layers reach
# different MegaAttention kernels.
LAYER_KINDS = (("swa", SWA_WINDOW), ("compressed", SWA_WINDOW + INDEX_TOPK))
# Bounds against the fp32 reference: one FP8 e4m3 per-token quantization measures
# ~2.6% relative error, two (FP8 activation x FP8 weight) ~3.8%.
MIN_COS = 0.999
MAX_REL_ONE_FP8 = 3.5e-2
MAX_REL_TWO_FP8 = 5e-2


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(
        a.flatten().double(), b.flatten().double(), dim=0
    ).item()


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.double() - b.double()).norm() / b.double().norm()).item()


def _rope_cpu(x: torch.Tensor, freqs: torch.Tensor, inverse: bool) -> torch.Tensor:
    """Interleaved-pair RoPE on the last ROPE_DIM dims; ``freqs`` is [T, ROPE_DIM // 2]."""
    x = x.clone()
    rot = torch.view_as_complex(x[..., -ROPE_DIM:].reshape(*x.shape[:-1], -1, 2))
    rot = rot * (freqs.conj() if inverse else freqs)[:, None]
    x[..., -ROPE_DIM:] = torch.view_as_real(rot).flatten(-2)
    return x


def _attention_cpu(q, kv, indices, lens, positions, sink, freqs_cis, scale):
    """fp32 reference of RoPE(q) -> sparse attention with sink -> inverse RoPE."""
    q, kv = q.float().cpu(), kv.float().cpu()[:, 0]
    indices, lens = indices.cpu()[:, 0], lens.cpu()
    freqs = freqs_cis.cpu()[positions.cpu().long()]
    sink = sink.float().cpu()
    q = _rope_cpu(q, freqs, inverse=False)
    out = torch.empty_like(q)
    for t in range(q.shape[0]):
        k = kv[indices[t, : lens[t]].long()]
        logits = torch.cat([(q[t] @ k.T) * scale, sink[:, None]], dim=-1)
        out[t] = logits.softmax(-1)[:, :-1] @ k
    return _rope_cpu(out, freqs, inverse=True)


def _make_attention_inputs(topk: int, seed: int):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    n_comp = 0 if topk == SWA_WINDOW else N_COMPRESSED
    q = (torch.randn(TOKENS, HEADS, HEAD_DIM, device="cuda", generator=gen) / 4).to(
        torch.bfloat16
    )
    kv = (
        torch.randn(
            n_comp + SWA_WINDOW + TOKENS, 1, HEAD_DIM, device="cuda", generator=gen
        )
        / 4
    ).to(torch.bfloat16)
    # Workspace rows are [compressed | swa]: each query reads its SWA window plus
    # the indexer's top-k compressed rows.
    swa = (
        n_comp
        + torch.arange(TOKENS, device="cuda")[:, None]
        + torch.arange(1, SWA_WINDOW + 1, device="cuda")[None]
    )
    if topk > SWA_WINDOW:
        compressed = (
            torch.randint(
                0, n_comp, (TOKENS, topk - SWA_WINDOW), device="cuda", generator=gen
            )
            .sort(-1)
            .values
        )
        swa = torch.cat([compressed, swa], dim=-1)
    indices = swa.to(torch.int32).view(TOKENS, 1, topk).contiguous()
    lens = torch.full((TOKENS,), topk, device="cuda", dtype=torch.int32)
    positions = torch.arange(
        MAX_POS - TOKENS, MAX_POS, device="cuda", dtype=torch.int32
    )
    sink = torch.randn(HEADS, device="cuda", generator=gen) * 0.1
    return q, kv, indices, lens, positions, sink


@unittest.skipUnless(
    torch.cuda.is_available() and is_sail() and get_device_sm() == 89,
    "MegaAttention requires SAIL SM89 with per-token FP32 output scales",
)
class TestMegaAttentionPpu(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        # As at server startup: the SAIL platform registers the PPU FlashMLA
        # hooks and load_plugins applies them.
        import sglang.srt.platforms  # noqa: F401
        from sglang.srt.plugins import load_plugins

        load_plugins()

        inv = 1.0 / (10000 ** (torch.arange(0, ROPE_DIM, 2).double() / ROPE_DIM))
        angles = torch.arange(MAX_POS).double()[:, None] * inv[None]
        cls.freqs_cis = torch.polar(torch.ones_like(angles), angles).to(torch.complex64)
        # precompute_cos_sin_table's layout: [cos(32) | sin(32)] per position.
        cls.cos_sin = (
            torch.view_as_real(cls.freqs_cis)
            .transpose(1, 2)
            .reshape(MAX_POS, -1)
            .contiguous()
            .cuda()
        )
        cls.scale = HEAD_DIM**-0.5

    def _mega_attention(self, q, kv, indices, lens, positions, sink):
        from sglang.kernels.ops.attention.flash_mla_interface import (
            flash_mla_mega_prefill,
        )
        from sglang.srt.layers.attention.deepseek_v4_mega_backend import pack_query

        out_fp8, out_sf, _, _ = flash_mla_mega_prefill(
            pack_query(q, HEADS),
            kv,
            indices,
            positions,
            self.cos_sin,
            self.scale,
            attn_sink=sink,
            topk_length=lens,
        )
        return out_fp8, out_sf

    def test_wq_b_row_permutation(self):
        from sglang.srt.layers.attention.deepseek_v4_mega_backend import (
            interleave_query_rows,
        )
        from sglang.srt.layers.deep_gemm_wrapper import compile_utils
        from sglang.srt.layers.deep_gemm_wrapper.configurer import ENABLE_JIT_DEEPGEMM
        from sglang.srt.layers.quantization.w8a8_fp8 import (
            W8A8Fp8Config,
            W8A8Fp8LinearMethod,
        )

        if not ENABLE_JIT_DEEPGEMM:
            self.skipTest("PPU channelwise FP8 projection requires DeepGEMM")

        torch.manual_seed(0)
        out_rows = HEADS * HEAD_DIM
        weight = (torch.randn(out_rows, Q_LORA_RANK, device="cuda") / 8).to(
            torch.float8_e4m3fn
        )
        scale = torch.rand(out_rows, 1, device="cuda") * 1e-2 + 1e-3
        x = torch.randn(512, Q_LORA_RANK, device="cuda", dtype=torch.bfloat16)

        method = W8A8Fp8LinearMethod(W8A8Fp8Config(is_checkpoint_fp8_serialized=True))
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(weight.clone(), requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(scale.clone(), requires_grad=False)
        # As MQALayer.setup_mega_attention: rows and their scales together.
        for param in (layer.weight, layer.weight_scale):
            param.data.copy_(interleave_query_rows(param.data, HEADS))
        method.process_weights_after_loading(layer)
        # Use the PPU channelwise FP8 path and JIT only the shape under test.
        with (
            envs.SGLANG_SAIL_DEEPGEMM_DENSE.override(True),
            patch.object(compile_utils, "_ENABLE_JIT_DEEPGEMM_PRECOMPILE", False),
        ):
            actual = method.apply(layer, x).float().cpu()

        w_cpu = weight.float().cpu() * scale.cpu()
        expected = (x.float().cpu() @ w_cpu.T).view(-1, HEADS, 32, 16)
        # The kernel's query order: [32 tiles][heads][16].
        expected = expected.transpose(1, 2).reshape(-1, out_rows)
        self.assertGreater(_cos(actual, expected), MIN_COS)
        self.assertLess(_rel(actual, expected), MAX_REL_ONE_FP8)

    def test_attention_output(self):
        for kind, topk in LAYER_KINDS:
            with self.subTest(layer=kind):
                q, kv, indices, lens, positions, sink = _make_attention_inputs(
                    topk, seed=1
                )
                original_kv = kv.clone()
                out_fp8, out_sf = self._mega_attention(
                    q, kv, indices, lens, positions, sink
                )
                # CP prefill can reuse this BF16 compressed prefix across layers.
                self.assertTrue(
                    torch.equal(kv.view(torch.int16), original_kv.view(torch.int16))
                )
                self.assertEqual(out_fp8.dtype, torch.float8_e4m3fn)
                self.assertEqual(out_sf.dtype, torch.float32)
                self.assertEqual(out_sf.shape, (TOKENS, GROUPS, 1))
                # Dequantize, then undo the [16 tiles][8 heads][32] column order.
                actual = (out_fp8.float() * out_sf).cpu()
                actual = (
                    actual.view(TOKENS, GROUPS, HEAD_DIM // 32, HEADS // GROUPS, 32)
                    .transpose(2, 3)
                    .reshape(TOKENS, HEADS, HEAD_DIM)
                )
                expected = _attention_cpu(
                    q, kv, indices, lens, positions, sink, self.freqs_cis, self.scale
                )
                self.assertGreater(_cos(actual, expected), MIN_COS)
                self.assertLess(_rel(actual, expected), MAX_REL_ONE_FP8)

    def test_dspark_commit_skips_unaccepted_slots(self):
        from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
            DeepSeekV4TokenToKVPool,
            select_dsv4_kv_layout,
        )

        pool = object.__new__(DeepSeekV4TokenToKVPool)
        with (
            envs.SGLANG_OPT_DSV41_MEGA_FP8.override(True),
            envs.SGLANG_DSV4_KV_LAYOUT.override("auto"),
            envs.SGLANG_DSV4_COMPRESSED_KV_LAYOUT.override("auto"),
            patch(
                "sglang.srt.mem_cache.deepseek_v4_memory_pool.get_exec",
                return_value=SimpleNamespace(
                    kernel=SimpleNamespace(dsv4_attn_backend="flashmla_mega")
                ),
            ),
        ):
            pool.kv_layout, _ = select_dsv4_kv_layout(is_dspark_draft=True)
        pool.swa_page_size = 256
        pool.uniform_fp8 = pool.kv_layout.value == "uniform_fp8"
        self.assertEqual(pool.kv_layout.value, "v41_new")
        cache = torch.full(
            (2, pool.kv_layout.page_bytes(256)), 42, device="cuda", dtype=torch.uint8
        )
        pool.get_swa_raw_buffer = lambda _: cache
        pool.set_swa_key_buffer_radix_fused_norm_rope(
            0,
            torch.tensor([3, -1, -1], dtype=torch.int32, device="cuda"),
            torch.randn(3, HEAD_DIM, device="cuda", dtype=torch.bfloat16),
            torch.ones(HEAD_DIM, device="cuda", dtype=torch.bfloat16),
            1e-6,
            self.freqs_cis.cuda(),
            torch.arange(3, device="cuda"),
        )
        self.assertTrue((cache[0] != 42).any())
        self.assertTrue((cache[1] == 42).all())

    def test_native_fp8_attention(self):
        from sglang.kernels.ops.attention import flash_mla_interface as api
        from sglang.srt.layers.attention.deepseek_v4_mega_backend import pack_query

        if not api.supports_native_fp8_decode():
            self.skipTest("FlashMLA lacks native FP8 decode")
        fp8 = torch.float8_e4m3fn
        for _, width in LAYER_KINDS:
            q, kv, ids, lens, pos, sink = _make_attention_inputs(width, seed=3)
            kv = kv.to(fp8)
            # Decode needs page-aligned allocation. Both operations use the
            # same physical rows, including the compressed indices.
            pages = torch.zeros(
                (len(kv) + 255) // 256, 256, 1, HEAD_DIM, device="cuda", dtype=fp8
            )
            pages.flatten(0, 1)[: len(kv)].copy_(kv)
            expected = _attention_cpu(
                q, kv, ids, lens, pos, sink, self.freqs_cis, self.scale
            )
            rotated = (
                _rope_cpu(
                    q.float().cpu(), self.freqs_cis[pos.long().cpu()], inverse=False
                )
                .cuda()
                .to(fp8)
            )
            args = dict(attn_sink=sink, topk_length=lens, use_fp8_compute=True)
            for prefill in (False, True):
                if prefill and not api.supports_native_fp8_prefill():
                    continue
                supports_rotated = (
                    api.supports_native_fp8_rotated_prefill(width)
                    if prefill
                    else api.supports_native_fp8_rotated_query()
                )
                for query in (q, rotated) if supports_rotated else (q,):
                    with self.subTest(width=width, prefill=prefill, dtype=query.dtype):
                        call = (
                            api.flash_mla_mega_prefill
                            if prefill
                            else api.flash_mla_mega_decode
                        )
                        data, scales, *_ = call(
                            pack_query(query, HEADS),
                            kv if prefill else pages,
                            ids if prefill else ids[:, 0],
                            pos,
                            self.cos_sin,
                            self.scale,
                            **args,
                        )
                        self.assertEqual(data.dtype, fp8)
                        self.assertEqual(scales.dtype, torch.float32)
                        actual = (
                            (data.float() * scales)
                            .view(TOKENS, GROUPS, HEAD_DIM // 32, HEADS // GROUPS, 32)
                            .transpose(2, 3)
                            .reshape_as(q)
                            .cpu()
                        )
                        self.assertGreater(_cos(actual, expected), MIN_COS)
                        self.assertLess(_rel(actual, expected), MAX_REL_TWO_FP8)

    def test_native_q_packet_projection(self):
        import deep_gemm

        from sglang.kernels.ops.attention import flash_mla_interface as api
        from sglang.srt.layers.attention.deepseek_v4_mega_backend import (
            interleave_query_rows,
        )
        from sglang.srt.layers.quantization.w8a8_fp8 import (
            W8A8Fp8Config,
            W8A8Fp8LinearMethod,
        )
        from sglang.srt.models.deepseek_v4 import MQALayer

        if not (
            api.supports_native_fp8_rotated_query()
            or api.supports_native_fp8_rotated_prefill()
        ):
            self.skipTest("FlashMLA lacks rotated Q")
        torch.manual_seed(5)
        fp8 = torch.float8_e4m3fn
        rows = HEADS * HEAD_DIM
        weight = (torch.randn(rows, Q_LORA_RANK, device="cuda") * 32).to(fp8)
        scale = torch.rand(rows, 1, device="cuda") * 0.001 + 0.0001
        layer = torch.nn.Module()
        layer.params_dtype, layer.bias = torch.bfloat16, None
        layer.weight = torch.nn.Parameter(
            interleave_query_rows(weight, HEADS), requires_grad=False
        )
        layer.weight_scale = torch.nn.Parameter(
            interleave_query_rows(scale, HEADS), requires_grad=False
        )
        module = SimpleNamespace(
            wq_b=layer,
            n_local_heads=HEADS,
            head_dim=HEAD_DIM,
            q_head_norm=False,
            attn_tp_size=1,
            qk_rope_head_dim=ROPE_DIM,
            compress_ratio=2,
        )
        with envs.SGLANG_OPT_DSV41_MEGA_FP8.override(True):
            for name in ("prepare_q_b_packet_weights", "fp8_gemm_nt_q_b"):
                with patch.object(deep_gemm, name, None, create=True):
                    MQALayer._prepare_native_q_projection(module)
                    self.assertFalse(hasattr(layer, "mega_q_b_project"))
                    self.assertTrue(
                        torch.equal(
                            layer.weight.view(torch.uint8),
                            interleave_query_rows(weight, HEADS).view(torch.uint8),
                        )
                    )
                    self.assertTrue(
                        torch.equal(
                            layer.weight_scale, interleave_query_rows(scale, HEADS)
                        )
                    )
            if not all(
                hasattr(deep_gemm, k)
                for k in ("prepare_q_b_packet_weights", "fp8_gemm_nt_q_b")
            ):
                self.skipTest("DeepGEMM lacks Q packet projection")
            MQALayer._prepare_native_q_projection(module)
        self.assertTrue(hasattr(layer, "mega_q_b_project"))
        method = W8A8Fp8LinearMethod(W8A8Fp8Config(is_checkpoint_fp8_serialized=True))
        method.process_weights_after_loading(layer)
        self.assertEqual(layer.weight.shape, (Q_LORA_RANK, rows))
        pos = torch.arange(TOKENS, device="cuda", dtype=torch.int32)
        x = torch.randn(TOKENS, Q_LORA_RANK, device="cuda", dtype=torch.bfloat16)
        per_row = x.float().abs().amax(-1, keepdim=True) / 448
        ref_weight = weight.float() * scale
        for sf in (None, per_row, per_row.max()):
            inp = x if sf is None else ((x.float() / sf).to(fp8), sf)
            ref_x = x.float() if sf is None else inp[0].float() * sf
            expected = (ref_x @ ref_weight.T).view(TOKENS, HEADS, HEAD_DIM).cpu()
            for rotate in (False, True):
                if rotate:
                    result = method.project_mega_q(layer, inp, pos, self.cos_sin)
                    ref = _rope_cpu(expected, self.freqs_cis[:TOKENS], inverse=False)
                else:
                    result = method.apply(layer, inp)
                    ref = expected
                self.assertEqual(result.dtype, fp8 if rotate else torch.bfloat16)
                actual = (
                    result.float()
                    .view(TOKENS, 32, HEADS, 16)
                    .transpose(1, 2)
                    .reshape_as(ref)
                    .cpu()
                )
                self.assertGreater(_cos(actual, ref), MIN_COS)
                self.assertLess(_rel(actual, ref), MAX_REL_TWO_FP8)

    def test_verify_snapshot_refreshes_tables_on_replay(self):
        from flash_mla import fused_norm_rope_attn_rope_cast as mla

        from sglang.srt.layers.attention.deepseek_v4_mega_backend import (
            DeepseekV4MegaAttnBackend,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode

        if not getattr(mla, "NATIVE_FP8_PREPARED_ROWS", False):
            self.skipTest("FlashMLA lacks prepared sparse rows")
        torch.manual_seed(17)
        backend = object.__new__(DeepseekV4MegaAttnBackend)
        backend.native_fp8 = backend._swa_interleaved = True
        backend.softmax_scale = self.scale
        cfg = SimpleNamespace(index_source_layer_ids=[0, 2])
        backend.model_runner = SimpleNamespace(
            model_config=SimpleNamespace(hf_text_config=cfg)
        )
        backend.forward_metadata = SimpleNamespace()
        batch = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
        n = 1024
        fp8 = torch.float8_e4m3fn
        q = (torch.randn(n, HEADS, HEAD_DIM, device="cuda") / 4).to(fp8)
        sink = torch.randn(HEADS, device="cuda") / 10
        positions = torch.arange(n, device="cuda", dtype=torch.int32)
        caches = [
            (torch.randn(8, 256, 1, HEAD_DIM, device="cuda") / 4).to(fp8)
            for _ in range(4)
        ]
        swa, extra = [
            torch.randint(2048, (n, w), device="cuda", dtype=torch.int32)
            for w in (SWA_WINDOW, INDEX_TOPK)
        ]
        main_lens, extra_lens = [
            torch.full_like(positions, w) for w in (SWA_WINDOW, INDEX_TOPK)
        ]
        for table in (swa, extra, main_lens, extra_lens):
            table[-7:] = -1 if table.ndim == 2 else 0

        def forward():
            return [
                backend._forward_mega_decode(
                    q=q,
                    swa_k_cache=caches[2 * layer],
                    swa_page_indices=swa,
                    positions=positions,
                    cos_sin_cache=self.cos_sin,
                    attn_sink=sink,
                    swa_topk_lengths=main_lens,
                    extra_k_cache=caches[2 * layer + 1],
                    extra_indices=extra,
                    extra_topk_lengths=extra_lens,
                    forward_batch=batch,
                    layer_id=layer,
                    compress_ratio=2,
                )
                for layer in range(2)
            ]

        def check_replay():
            graph.replay()
            for captured, fresh in zip(outputs, forward()):
                for a, b in zip(captured, fresh):
                    self.assertTrue(
                        torch.equal(a.view(torch.uint8), b.view(torch.uint8))
                    )

        observe = backend._native_verify_sparse_rows
        snapshots = []

        def record(*args):
            rows = observe(*args)
            snapshots.append((rows, rows is not None and rows.tensor is not None))
            return rows

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                forward()
            graph = torch.cuda.CUDAGraph()
            with patch.object(backend, "_native_verify_sparse_rows", record):
                with torch.cuda.graph(graph, stream=stream):
                    outputs = forward()
            self.assertEqual([prepared for _, prepared in snapshots], [False, True])
            self.assertIs(snapshots[0][0], snapshots[1][0])
            check_replay()
            before = outputs[1][0].view(torch.uint8).clone()
            # Change active entries and unpad one row without replacing the tables.
            extra[:-7].add_(91).remainder_(2048)
            swa[-7].copy_(positions[:SWA_WINDOW])
            extra[-7].copy_(positions[:INDEX_TOPK])
            main_lens[-7], extra_lens[-7] = SWA_WINDOW, INDEX_TOPK
            check_replay()
            self.assertFalse(torch.equal(before, outputs[1][0].view(torch.uint8)))
        torch.cuda.current_stream().wait_stream(stream)

    def test_interleave_cp_sparse_prefill_matches_paged_attention(self):
        from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
        from sglang.srt.layers.attention import deepseek_v4_backend as backend
        from sglang.srt.layers.attention.deepseek_v4_mega_backend import (
            DeepseekV4MegaAttnBackend,
            pack_query,
        )
        from sglang.srt.layers.attention.dsa import utils as dsa_utils
        from sglang.srt.layers.attention.dsv4.sparse_prefill_utils import (
            SparsePrefillKVBuffer,
        )
        from sglang.srt.layers.cp import utils as cp_utils
        from sglang.srt.layers.cp.interleave import InterleaveCPStrategy
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.test.kernels.deepseek_v4 import dsv41_kv_quant_reference as tq

        device = torch.device("cuda")
        gen = torch.Generator(device=device).manual_seed(17)
        int32 = dict(device=device, dtype=torch.int32)
        page_size = 256
        cp_size, cp_rank = 8, 2
        strategy = InterleaveCPStrategy(cp_size)
        seq_lens, extend_lens = [267, 145], [35, 29]
        num_tokens = sum(extend_lens)
        req_ids = torch.arange(len(seq_lens), **int32)
        # The global chunk crosses a request boundary and a KV page boundary.
        # Both requests have a cached prefix, and physical pages are noncontiguous.
        pages = torch.tensor([[3, 1], [4, 2]], **int32)
        req_to_token = (
            pages[:, :, None] * page_size + torch.arange(page_size, **int32)
        ).flatten(1)
        row_requests = req_ids.repeat_interleave(torch.tensor(extend_lens, **int32))[
            cp_rank::cp_size
        ].contiguous()
        positions = torch.cat(
            [
                torch.arange(length - extend, length, **int32)
                for length, extend in zip(seq_lens, extend_lens, strict=True)
            ]
        )[cp_rank::cp_size].contiguous()
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            attn_cp_metadata=strategy.build_metadata(num_tokens, seq_lens, extend_lens),
            input_ids=torch.zeros(num_tokens, **int32),
            seq_lens_cpu=torch.tensor(seq_lens),
            seq_lens=torch.tensor(seq_lens, **int32),
            extend_seq_lens_cpu=extend_lens,
            extend_seq_lens=torch.tensor(extend_lens, **int32),
            req_pool_indices=req_ids,
        )
        swa_layout, extra_layout = KVLayout.V41_NEW, KVLayout.V41_FP4_NEW
        swa_mapping = torch.arange(5 * page_size, device=device)

        def kv_pages(size, layout, quantize):
            keys = (
                torch.randn(
                    5,
                    size,
                    HEAD_DIM,
                    device=device,
                    generator=gen,
                    dtype=torch.bfloat16,
                )
                / 4
            )
            return tq.interleave_pages(
                quantize(keys), size, layout.data_bytes, layout.scale_bytes
            )

        # Layers 2 and 3 each share compressed storage with an earlier layer.
        # Each layer has its own SWA and indexer output.
        extra = {
            ratio: kv_pages(
                page_size // ratio, extra_layout, tq.quantize_k_cache_v41_fp4
            )
            for ratio in (1, 2)
        }
        swa = [
            kv_pages(page_size, swa_layout, tq.quantize_k_cache_v41) for _ in range(4)
        ]
        pool = Mock(spec=backend.DeepSeekV4TokenToKVPool, request_window=None)
        pool.uniform_fp8 = False
        pool.full_to_swa_index_mapping = swa_mapping
        pool.get_swa_key_buffer_radix.side_effect = swa.__getitem__
        pool.get_swa_key_page_size.return_value = page_size
        pool.get_swa_key_bytes_per_token.return_value = swa_layout.bytes_per_token
        pool.get_swa_key_layout.return_value = swa_layout
        pool.get_extra_key_buffer.side_effect = lambda layer: extra[1 + layer % 2]
        pool.get_extra_key_page_size.side_effect = lambda layer: (
            page_size // (1 + layer % 2)
        )
        pool.get_extra_key_bytes_per_token.return_value = extra_layout.bytes_per_token
        pool.get_extra_key_layout.return_value = extra_layout
        pool.source_layer_of.side_effect = lambda layer: layer % 2

        core = backend.DSV4AttnMetadata(
            page_size=page_size,
            page_table=pages[row_requests.long()],
            raw_out_loc=req_to_token[row_requests.long(), positions.long()],
            cuda_int32_kwargs=int32,
            seq_lens_casual=positions + 1,
            positions_casual=positions,
            swa_page_indices=backend.BuildCausalSwaPageIndices.execute(
                req_to_token=req_to_token,
                full_to_swa_mapping=swa_mapping,
                req_pool_indices_repeated=row_requests,
                seq_lens_casual=positions + 1,
                swa_window=SWA_WINDOW,
                page_index_aligned_size=64,
            ),
            swa_topk_lengths=torch.full_like(positions, SWA_WINDOW),
            index_topk=INDEX_TOPK,
            present_ratios=(1, 2),
            low_ratios=(1, 2),
        )

        class MegaBackend(DeepseekV4MegaAttnBackend):
            def __init__(self):
                self.mtp_enabled = self.trtllm_attn = False
                self.is_dsv41 = self._swa_interleaved = True
                self.is_dspark_draft = False
                self._init_native_fp8()
                self.dsv4_prefill_backend = "auto"

        obj = MegaBackend()
        obj.softmax_scale = self.scale
        obj.req_to_token = req_to_token
        obj.token_to_kv_pool = pool
        obj.forward_metadata = backend.DSV4Metadata(core, indexer_metadata=None)
        obj.sparse_prefill_kv_buffer = SparsePrefillKVBuffer(device)
        obj.shared_compressed_prefill_workspaces = {
            ratio: SparsePrefillKVBuffer(device) for ratio in extra
        }
        q = pack_query(
            torch.randn(
                positions.numel(),
                HEADS,
                HEAD_DIM,
                device=device,
                generator=gen,
                dtype=torch.bfloat16,
            )
            / 4,
            HEADS,
        )
        sink = torch.zeros(HEADS, device=device)
        parallel = SimpleNamespace(
            attn_cp_rank=cp_rank, attn_cp_size=cp_size, attn_tp_size=1
        )
        compressed_positions = torch.arange(INDEX_TOPK, **int32)
        with (
            patch.object(cp_utils, "get_cp_strategy", return_value=strategy),
            patch.object(dsa_utils, "is_dsa_prefill_cp_interleave", return_value=True),
            patch.object(backend, "get_parallel", return_value=parallel),
            patch.object(
                backend,
                "dequantize_k_cache_paged_dsv4",
                wraps=backend.dequantize_k_cache_paged_dsv4,
            ) as gather,
            envs.SGLANG_DSV4_Q8KV8_PREFILL.override(False),
        ):
            for layer_id, ratio in enumerate((1, 2, 1, 2)):
                with self.subTest(layer=layer_id, ratio=ratio):
                    # Shift the consumer's top-k to ensure indices are rebuilt
                    # while its source layer's compressed KV is reused.
                    raw = compressed_positions[None, :] + layer_id
                    lengths = (positions + 1) // ratio - layer_id
                    valid = compressed_positions[None, :] < lengths[:, None]
                    slots = (
                        req_to_token[
                            row_requests.long()[:, None],
                            (raw * ratio).clamp_max(req_to_token.shape[1] - 1).long(),
                        ]
                        // ratio
                    )
                    core.set_sparse_topk(
                        ratio,
                        page_indices=slots.masked_fill(~valid, -1),
                        topk_lengths=lengths,
                        raw_indices=raw.expand_as(valid).masked_fill(~valid, -1),
                    )
                    args = dict(
                        q=q,
                        k=None,
                        v=None,
                        layer=SimpleNamespace(layer_id=layer_id),
                        forward_batch=batch,
                        compress_ratio=ratio,
                        save_kv_cache=False,
                        attn_sink=sink,
                        cos_sin_cache=self.cos_sin,
                    )
                    gather.reset_mock()
                    with envs.SGLANG_OPT_FLASHMLA_SPARSE_PREFILL.override(True):
                        sparse, sparse_scale = obj.forward(**args)
                    self.assertEqual(gather.call_count, 2 if layer_id < 2 else 1)
                    with envs.SGLANG_OPT_FLASHMLA_SPARSE_PREFILL.override(False):
                        paged, paged_scale = obj.forward(**args)
                    actual = (sparse.float() * sparse_scale).cpu()
                    expected = (paged.float() * paged_scale).cpu()
                    self.assertGreater(_cos(actual, expected), MIN_COS)
                    self.assertLess(_rel(actual, expected), MAX_REL_ONE_FP8)

    def test_wo_a_projection(self):
        from sglang.srt.layers.attention.deepseek_v4_mega_backend import (
            prepare_sail_wo_a,
        )
        from sglang.srt.models.deepseek_v4 import _fp8_wo_a_einsum

        gen = torch.Generator(device="cuda").manual_seed(2)
        wo_a = (
            torch.randn(
                GROUPS * O_LORA_RANK,
                HEADS // GROUPS * HEAD_DIM,
                device="cuda",
                generator=gen,
            )
            / 64
        ).to(torch.bfloat16)
        # As MQALayer.setup_mega_attention on PPU.
        w_fp8, w_scale = prepare_sail_wo_a(wo_a, None, GROUPS, O_LORA_RANK)
        transposed_w, transposed_scale = prepare_sail_wo_a(
            wo_a.t().contiguous(), None, GROUPS, O_LORA_RANK
        )
        self.assertTrue(
            torch.equal(transposed_w.view(torch.uint8), w_fp8.view(torch.uint8))
        )
        self.assertTrue(torch.equal(transposed_scale, w_scale))
        for kind, topk in LAYER_KINDS:
            with self.subTest(layer=kind):
                q, kv, indices, lens, positions, sink = _make_attention_inputs(
                    topk, seed=3
                )
                out_fp8, out_sf = self._mega_attention(
                    q, kv, indices, lens, positions, sink
                )
                actual = (
                    _fp8_wo_a_einsum(
                        out_fp8[:, :GROUPS],
                        out_sf[:, :GROUPS],
                        w_fp8,
                        w_scale,
                        recipe=(1, 1, wo_a.shape[-1]),
                    )
                    .float()
                    .cpu()
                )
                o = _attention_cpu(
                    q, kv, indices, lens, positions, sink, self.freqs_cis, self.scale
                ).view(TOKENS, GROUPS, -1)
                expected = torch.einsum(
                    "tgd,grd->tgr",
                    o,
                    wo_a.float().cpu().view(GROUPS, O_LORA_RANK, -1),
                )
                self.assertGreater(_cos(actual, expected), MIN_COS)
                self.assertLess(_rel(actual, expected), MAX_REL_TWO_FP8)
                print(
                    f"BF16 wo_a {kind}: cos={_cos(actual, expected):.8f}, rel={_rel(actual, expected):.8f}"
                )

    def test_checkpoint_fp8_wo_a_projection_and_graph_reload(self):
        from sglang.srt.models.deepseek_v4 import MQALayer, _fp8_wo_a_einsum

        torch.manual_seed(12)
        weight = (torch.randn(GROUPS * O_LORA_RANK, 4096, device="cuda") * 8).to(
            torch.float8_e4m3fn
        )
        scale = torch.rand(GROUPS * O_LORA_RANK, 1, device="cuda") * 0.01 + 0.001
        layer = SimpleNamespace(
            use_mega_attention=True,
            n_local_heads=HEADS,
            n_local_groups=GROUPS,
            o_lora_rank=O_LORA_RANK,
            wo_a=SimpleNamespace(weight=weight, weight_scale=scale),
            mega_wo_a=None,
            _wq_b_uses_flashinfer_mxfp8=lambda: False,
            _wq_b_is_ppu_per_channel_fp8=lambda: False,
        )
        MQALayer.setup_mega_attention(layer)
        for kind, topk in LAYER_KINDS:
            with self.subTest(layer=kind):
                q, kv, indices, lens, positions, sink = _make_attention_inputs(topk, 13)
                out_fp8, out_sf = self._mega_attention(
                    q, kv, indices, lens, positions, sink
                )

                def project():
                    return _fp8_wo_a_einsum(
                        out_fp8[:, :GROUPS],
                        out_sf[:, :GROUPS],
                        *layer.mega_wo_a,
                        recipe=layer.mega_wo_a_recipe,
                    )

                actual = project()
                attention = _attention_cpu(
                    q, kv, indices, lens, positions, sink, self.freqs_cis, self.scale
                ).view(TOKENS, GROUPS, -1)
                expected = torch.einsum(
                    "tgd,grd->tgr",
                    attention,
                    (weight.float() * scale).view(GROUPS, O_LORA_RANK, 4096).cpu(),
                )
                self.assertGreater(_cos(actual.cpu(), expected), MIN_COS)
                self.assertLess(_rel(actual.cpu(), expected), MAX_REL_ONE_FP8)
                print(
                    f"FP8 wo_a {kind}: cos={_cos(actual.cpu(), expected):.8f}, rel={_rel(actual.cpu(), expected):.8f}"
                )
                # Eager/Graph equality isolates replay from quantization error.
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = project()
                graph.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(actual, captured))
                pointers = tuple(t.data_ptr() for t in layer.mega_wo_a)
                layer.wo_a.weight = (
                    weight.t().contiguous() if kind == "swa" else weight.t()
                )
                layer.wo_a.weight_scale = scale * 0.5
                MQALayer.setup_mega_attention(layer)
                self.assertEqual(pointers, tuple(t.data_ptr() for t in layer.mega_wo_a))
                graph.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(project(), captured))
                self.assertGreater(_cos(captured.cpu(), expected * 0.5), MIN_COS)
                self.assertLess(_rel(captured.cpu(), expected * 0.5), MAX_REL_ONE_FP8)
                # Restore before testing the next attention kernel.
                layer.wo_a.weight = weight
                layer.wo_a.weight_scale = scale
                MQALayer.setup_mega_attention(layer)


@unittest.skipUnless(
    torch.cuda.is_available() and is_sail() and get_device_sm() == 89,
    "MegaAttention requires SAIL SM89 with per-token FP32 output scales",
)
class TestDSparkAttentionMegaPpu(CustomTestCase):
    """A whole per-channel FP8 ``DSparkAttention`` layer, driven through the real
    model load hooks and ``forward()``.

    The fused BF16 MegaAttention decode reads derived, non-parameter copies of
    wq_b (kernel query order) and wo_a (kernel WV order); the parameters stay
    canonical, so the legacy draft decode reads them directly. Both paths must
    produce the same hidden states and track an fp32 reference of the full
    projection chain.
    """

    HIDDEN = 2048
    PAGE_SIZE = 256
    PAGES_PER_REQ = 2
    NUM_REQS = 16
    SEQ_BASE = 300
    # The per-channel FP8 projection and the BF16 fused reordering together
    # measure up to ~1.25% against the canonical path. 2e-2 stays far tighter
    # than any real layout or RoPE regression, which destroys correlation.
    MAX_REL_MEGA = 2e-2
    # Four cascaded dynamic-FP8 GEMMs (wq_a, wq_b, wkv, wo_b) plus the FP8 KV
    # cache accumulate well past a single GEMM's error. This bound rejects
    # layout mistakes, which destroy correlation outright, not FP8 rounding.
    MIN_COS_CHAIN = 0.99
    MAX_REL_CHAIN = 0.15

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        import sglang.srt.platforms  # noqa: F401
        from sglang.srt.plugins import load_plugins

        load_plugins()

    def setUp(self):
        super().setUp()
        from sglang.srt.layers.deep_gemm_wrapper import compile_utils
        from sglang.srt.runtime_context import get_context, get_parallel

        stack = ExitStack()
        self.addCleanup(stack.close)
        override = get_context().override_server_args(dsv4_attn_backend="flashmla_mega")
        override.install()
        stack.callback(override.restore)
        stack.enter_context(
            get_parallel().override(
                tp_rank=0,
                tp_size=1,
                attn_tp_rank=0,
                attn_tp_size=1,
                attn_dp_rank=0,
                attn_dp_size=1,
                attn_cp_rank=0,
                attn_cp_size=1,
                enable_cp_decode_attn_tp=False,
                # RowParallelLinear reads tp_group even when its symmetric-memory
                # window is disabled; a single-rank layer has no group to build.
                tp_group=None,
            )
        )
        stack.enter_context(envs.SGLANG_SAIL_DSPARK_MEGA_ATTN.override(True))
        # "v4" (the process default) keeps block-split SWA rows, which disable
        # Mega in setup_mega_attention; SAIL's "auto" selects the interleaved
        # V4.1 rows the fused kernel reads.
        stack.enter_context(envs.SGLANG_DSV4_KV_LAYOUT.override("auto"))
        stack.enter_context(envs.SGLANG_SAIL_DEEPGEMM_DENSE.override(True))
        stack.enter_context(
            patch.object(compile_utils, "_ENABLE_JIT_DEEPGEMM_PRECOMPILE", False)
        )
        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        stack.callback(torch.set_default_dtype, prev_dtype)

    def _config(self):
        from sglang.srt.configs.deepseek_v4 import DeepSeekV4Config

        config = DeepSeekV4Config(
            architectures=["DeepseekV4ForCausalLMDSpark"],
            model_type="deepseek_v41",
            hidden_size=self.HIDDEN,
            num_attention_heads=HEADS,
            num_key_value_heads=1,
            q_lora_rank=Q_LORA_RANK,
            o_lora_rank=O_LORA_RANK,
            o_groups=GROUPS,
            qk_rope_head_dim=ROPE_DIM,
            q_head_norm=False,
            window_size=SWA_WINDOW,
            max_position_embeddings=MAX_POS,
            rope_theta=10000,
            rms_norm_eps=1e-6,
            quantization_config={},
            rope_scaling={},
            compress_ratios=[],
            kv_source_layer_ids=[],
            index_source_layer_ids=[],
            engram_layer_ids=[],
            engram_num_embeddings=[],
        )
        # MqaAttentionBase reads config.head_dim; the dataclass declares the
        # split dims only, so the fused width is set as an extra attribute the
        # way an HF config.json supplies it. It is not a constructor field.
        config.head_dim = HEAD_DIM
        return config

    def _attention(self, config, quant_config, *, mega: bool):
        from sglang.srt.models.deepseek_v4_dspark import DSparkAttention
        from sglang.srt.runtime_context import get_exec

        with torch.device("cuda"):
            if mega:
                return DSparkAttention(config, layer_id=0, quant_config=quant_config)
            # A deployment on the legacy attention backend builds the same layer
            # with the Mega gate off: no derived weights at all.
            with get_exec().kernel.override(dsv4_attn_backend="flashmla"):
                return DSparkAttention(config, layer_id=0, quant_config=quant_config)

    def _fill_weights(self, attn):
        gen = torch.Generator(device="cuda").manual_seed(20260101)

        def fp8(linear):
            rows, cols = linear.weight.shape
            w = torch.randn(
                rows, cols, device="cuda", generator=gen, dtype=torch.float32
            ) / (cols**0.5)
            scale = w.abs().amax(dim=1, keepdim=True) / 448.0
            linear.weight.data.copy_((w / scale).to(torch.float8_e4m3fn))
            linear.weight_scale.data.copy_(scale)

        for linear in (attn.wq_a, attn.wkv, attn.wq_b, attn.wo_b):
            fp8(linear)
        rows, cols = attn.wo_a.weight.shape
        attn.wo_a.weight.data.copy_(
            torch.randn(rows, cols, device="cuda", generator=gen, dtype=torch.bfloat16)
            / (cols**0.5)
        )
        for norm in (attn.q_norm, attn.kv_norm):
            norm.weight.data.copy_(
                1.0
                + 0.05
                * torch.randn(
                    norm.weight.numel(), device="cuda", generator=gen
                ).reshape(norm.weight.shape)
            )
        attn.attn_sink.data.copy_(
            0.1 * torch.randn(HEADS, device="cuda", generator=gen)
        )

    def _activation_gen(self):
        # The FP8 rounding error of a comparison depends on the activation, so
        # an unseeded draw makes the tight bounds flaky rather than reproducible.
        return torch.Generator(device="cuda").manual_seed(20260102)

    def _copy_weights(self, src, dst):
        src_params = dict(src.named_parameters())
        for name, param in dst.named_parameters():
            param.data.copy_(src_params[name].data)

    def _process_fp8_weights(self, attn):
        for linear in (attn.wq_a, attn.wkv, attn.wq_b, attn.wo_a, attn.wo_b):
            linear.quant_method.process_weights_after_loading(linear)

    def _load_hook(self, attn, hook):
        from sglang.srt.models.deepseek_v4_dspark import DeepseekV4ForCausalLMDSpark

        # post_load_weights / post_presharded_load walk the decoder stages; one
        # stage is enough to drive the real entry point over a single layer.
        # post_presharded_load delegates to self.post_load_weights, so the holder
        # needs the real bound method, not just the stage list.
        stage = SimpleNamespace(
            self_attn=attn, refresh_mhc_norm_weight_cache=lambda: None
        )
        holder = SimpleNamespace(stages=[stage])
        holder.post_load_weights = MethodType(
            DeepseekV4ForCausalLMDSpark.post_load_weights, holder
        )
        hook(holder)

    def _scenario(self, steps):
        from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
        from sglang.kernels.ops.attention.dsv4.norm_rope import (
            fused_k_norm_rope_flashmla,
        )
        from sglang.srt.layers.attention import deepseek_v4_backend as backend
        from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
            DeepSeekV4TokenToKVPool,
        )
        from sglang.test.kernels.deepseek_v4 import dsv41_kv_quant_reference as tq

        device = torch.device("cuda")
        gen = torch.Generator(device=device).manual_seed(4242)
        int32 = dict(device=device, dtype=torch.int32)
        ps, nreq = self.PAGE_SIZE, self.NUM_REQS
        npages = nreq * self.PAGES_PER_REQ
        layout = KVLayout.V41_NEW
        pages = torch.arange(npages, **int32).view(nreq, self.PAGES_PER_REQ)
        req_to_token = (pages[:, :, None] * ps + torch.arange(ps, **int32)).flatten(1)
        seq_lens = [self.SEQ_BASE + r for r in range(nreq)]
        row_requests = torch.arange(nreq, **int32).repeat_interleave(steps)
        positions = torch.cat(
            [torch.arange(length - steps, length, **int32) for length in seq_lens]
        )
        out_cache_loc = req_to_token[row_requests.long(), positions.long()]
        keys = (torch.randn(npages, ps, HEAD_DIM, device=device, generator=gen) / 4).to(
            torch.bfloat16
        )
        swa_buf = tq.interleave_pages(
            tq.quantize_k_cache_v41(keys), ps, layout.data_bytes, layout.scale_bytes
        )
        # Identity full->SWA map: the draft's SWA slots are the full-cache slots.
        full_to_swa = torch.arange(npages * ps, device=device)
        swa_page_indices = backend.BuildCausalSwaPageIndices.execute(
            req_to_token=req_to_token,
            full_to_swa_mapping=full_to_swa,
            req_pool_indices_repeated=row_requests,
            seq_lens_casual=positions + 1,
            swa_window=SWA_WINDOW,
            page_index_aligned_size=64,
        )
        core = backend.DSV4AttnMetadata(
            page_size=ps,
            page_table=pages[row_requests.long()],
            raw_out_loc=out_cache_loc,
            cuda_int32_kwargs=int32,
            seq_lens_casual=positions + 1,
            positions_casual=positions,
            swa_page_indices=swa_page_indices,
            swa_topk_lengths=torch.clamp(positions + 1, max=SWA_WINDOW),
            swa_out_cache_loc=out_cache_loc.to(torch.int32),
            index_topk=INDEX_TOPK,
            present_ratios=(),
        )
        core.init_flashmla_related()

        def store(
            *, layer_id, swa_loc, kv, kv_weight, eps, freqs_cis, positions, q=None
        ):
            fused_k_norm_rope_flashmla(
                kv=kv,
                kv_weight=kv_weight,
                eps=eps,
                freqs_cis=freqs_cis,
                positions=positions,
                out_loc=swa_loc,
                kvcache=swa_buf,
                page_size=ps,
                layout=layout,
                q=q,
            )

        pool = Mock(spec=DeepSeekV4TokenToKVPool, request_window=None)
        pool.uniform_fp8 = False
        pool.full_to_swa_index_mapping = full_to_swa
        pool.get_swa_key_buffer_radix.return_value = swa_buf
        pool.get_swa_key_page_size.return_value = ps
        pool.get_swa_key_bytes_per_token.return_value = layout.bytes_per_token
        pool.get_swa_key_layout.return_value = layout
        pool.translate_loc_from_full_to_swa.side_effect = lambda loc: full_to_swa[loc]
        pool.set_swa_key_buffer_radix_fused_norm_rope.side_effect = store
        return SimpleNamespace(
            req_to_token=req_to_token,
            positions=positions,
            out_cache_loc=out_cache_loc,
            swa_buf=swa_buf,
            swa_page_indices=swa_page_indices,
            swa_topk_lengths=torch.clamp(positions + 1, max=SWA_WINDOW),
            core=core,
            pool=pool,
            layout=layout,
        )

    def _backend(self, cls, sc):
        from sglang.kernels.ops.attention import flash_mla_interface
        from sglang.srt.layers.attention import deepseek_v4_backend as backend

        obj = object.__new__(cls)
        obj.mtp_enabled = obj.trtllm_attn = False
        obj.is_dsv41 = obj._swa_interleaved = True
        obj.is_dspark_draft = True
        if obj.mega_attn:
            obj._init_native_fp8()
        obj.dsv4_prefill_backend = "auto"
        obj.softmax_scale = HEAD_DIM**-0.5
        obj.head_dim_v = HEAD_DIM
        obj.req_to_token = sc.req_to_token
        obj.token_to_kv_pool = sc.pool
        obj.pre_kv_store_hook = None
        obj.forward_metadata = backend.DSV4Metadata(sc.core, indexer_metadata=None)
        obj._flash_mla_with_kvcache = functools.partial(
            flash_mla_interface.flash_mla_with_kvcache, use_legacy=False
        )
        obj._flashmla_split_kv_min_topk = flash_mla_interface.SPLIT_KV_MIN_TOPK
        return obj

    def _run(self, attn, obj, sc, mode, x):
        from sglang.srt.model_executor.forward_context import (
            ForwardContext,
            forward_context,
        )

        batch = SimpleNamespace(
            forward_mode=mode,
            out_cache_loc=sc.out_cache_loc,
            attn_cp_metadata=None,
        )
        with forward_context(ForwardContext(attn_backend=obj)):
            return attn.forward(sc.positions, x, batch)

    def _chain_reference(self, attn, sc, x):
        from sglang.test.kernels.deepseek_v4 import dsv41_kv_quant_reference as tq

        def deq(linear):
            # process_weights_after_loading leaves the FP8 weight as [K, N] and
            # the per-output-channel scale as [N, 1].
            return (
                linear.weight.float().t() * linear.weight_scale.float().reshape(-1, 1)
            ).cpu()

        q = x.float().cpu() @ deq(attn.wq_a).T
        q = q / (q.pow(2).mean(-1, keepdim=True) + attn.eps).sqrt()
        q = q * attn.q_norm.weight.float().cpu()
        q = (q @ deq(attn.wq_b).T).view(-1, HEADS, HEAD_DIM)
        # Read the KV the layer actually stored, so the reference shares the
        # kernel's RMSNorm + RoPE + per-32 FP8 quantization bit for bit.
        keys = tq.dequantize_k_cache_v41(
            tq.deinterleave_pages(
                sc.swa_buf,
                self.PAGE_SIZE,
                sc.layout.data_bytes,
                sc.layout.scale_bytes,
            ),
            self.PAGE_SIZE,
        ).reshape(-1, HEAD_DIM)
        o = _attention_cpu(
            q,
            keys.unsqueeze(1),
            sc.swa_page_indices.unsqueeze(1),
            sc.swa_topk_lengths,
            sc.positions,
            attn.attn_sink,
            attn.freqs_cis,
            HEAD_DIM**-0.5,
        )
        wo_a = attn.wo_a.weight.float().cpu().view(GROUPS, O_LORA_RANK, -1)
        y = torch.einsum(
            "tgd,grd->tgr", o.view(-1, GROUPS, HEADS * HEAD_DIM // GROUPS), wo_a
        )
        return y.reshape(y.shape[0], -1) @ deq(attn.wo_b).T

    def _require_mega_support(self):
        from sglang.srt.hardware_backend.sail.attention.flash_mla import (
            flash_mla_mega_supports_bf16_output,
        )
        from sglang.srt.layers.deep_gemm_wrapper.configurer import ENABLE_JIT_DEEPGEMM
        from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
            dsv4_swa_layout_interleaved,
        )

        # A runner expected to carry the fused path must not report a green
        # suite by skipping its coverage.
        require = bool(envs.SGLANG_TEST_REQUIRE_FLASHMLA_MEGA_BF16.get())

        def check(supported, message):
            if supported:
                return
            if require:
                self.fail(message)
            self.skipTest(message)

        check(ENABLE_JIT_DEEPGEMM, "PPU channelwise FP8 projection requires DeepGEMM")
        check(
            dsv4_swa_layout_interleaved(),
            "installed flash_mla does not read interleaved V4.1 rows",
        )
        check(
            flash_mla_mega_supports_bf16_output(),
            "Installed flash_mla wheel does not support BF16 MegaAttention output",
        )

    def _build_pair(self):
        from sglang.srt.layers.quantization.w8a8_fp8 import W8A8Fp8Config
        from sglang.srt.models.deepseek_v4_dspark import DeepseekV4ForCausalLMDSpark

        config = self._config()
        quant_config = W8A8Fp8Config(is_checkpoint_fp8_serialized=True)
        mega = self._attention(config, quant_config, mega=True)
        self.assertTrue(mega.mega_decode_enabled)
        self._fill_weights(mega)
        canonical = self._attention(config, quant_config, mega=False)
        self.assertFalse(canonical.mega_decode_enabled)
        self._copy_weights(mega, canonical)
        # The loader quantizes first and calls post_load_weights afterwards, so
        # setup sees the transposed (in, out) weight the quant method stores.
        self._process_fp8_weights(mega)
        self._process_fp8_weights(canonical)
        self._load_hook(mega, DeepseekV4ForCausalLMDSpark.post_load_weights)
        return mega, canonical

    def _assert_derived(self, mega, canonical):
        from sglang.srt.layers.attention.deepseek_v4_mega_backend import (
            interleave_output_columns,
            interleave_query_rows,
        )

        self.assertTrue(mega.mega_decode_enabled)
        self.assertTrue(mega._mega_decode_active())
        # Every parameter keeps the checkpoint layout: the derived copies are
        # plain attributes, so exports and remote transfers stay canonical.
        for name, param in mega.named_parameters():
            self.assertTrue(
                torch.equal(
                    param.data.view(torch.uint8),
                    dict(canonical.named_parameters())[name].data.view(torch.uint8),
                ),
                f"{name} was modified in place",
            )
        self.assertNotIn("mega_wq_b", dict(mega.named_parameters()))
        self.assertNotIn("mega_wo_a", dict(mega.named_buffers()))
        self.assertNotIn("mega_wo_a", mega.state_dict())
        weight, scale = mega.mega_wq_b
        rows = HEADS * HEAD_DIM
        self.assertEqual(tuple(weight.shape), (Q_LORA_RANK, rows))
        # The layout W8A8Fp8LinearMethod.apply hands to apply_fp8_linear.
        self.assertEqual(weight.stride(), (1, Q_LORA_RANK))
        canonical_w = canonical.wq_b.weight.data
        if canonical_w.shape == (Q_LORA_RANK, rows):
            canonical_w = canonical_w.t().contiguous()
        self.assertTrue(
            torch.equal(
                weight.t().contiguous().view(torch.uint8),
                interleave_query_rows(canonical_w, HEADS)
                .contiguous()
                .view(torch.uint8),
            )
        )
        self.assertTrue(
            torch.equal(
                scale,
                interleave_query_rows(canonical.wq_b.weight_scale.data, HEADS),
            )
        )
        self.assertTrue(
            torch.equal(
                mega.mega_wo_a,
                interleave_output_columns(
                    canonical.wo_a.weight.data.view(GROUPS, O_LORA_RANK, -1)
                ),
            )
        )

    def _spy_mega_decode(self, obj):
        """Pass the real fused decode through, recording what it returned.

        The numerical comparisons accept a legacy-attention output too, so the
        fused call itself must be observed, not inferred from the numbers.
        """
        calls = []
        original = obj._forward_mega_decode

        def spy(**kwargs):
            out = original(**kwargs)
            calls.append(out)
            return out

        obj._forward_mega_decode = spy
        return calls

    def _assert_fused_bf16_decode(self, calls):
        self.assertGreaterEqual(len(calls), 1, "the fused Mega decode never ran")
        for out in calls:
            self.assertIsInstance(out, torch.Tensor)
            self.assertEqual(out.dtype, torch.bfloat16)

    def test_per_channel_fp8_forward_matches_canonical_and_fp32(self):
        from sglang.srt.layers.attention.deepseek_v4_backend import (
            DeepseekV4AttnBackend,
        )
        from sglang.srt.layers.attention.deepseek_v4_mega_backend import (
            DeepseekV4MegaAttnBackend,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode

        self._require_mega_support()
        mega, canonical = self._build_pair()
        self._assert_derived(mega, canonical)

        for mode, steps in ((ForwardMode.DECODE, 1), (ForwardMode.TARGET_VERIFY, 4)):
            with self.subTest(mode=mode.name):
                sc = self._scenario(steps)
                x = torch.randn(
                    sc.positions.numel(),
                    self.HIDDEN,
                    device="cuda",
                    dtype=torch.bfloat16,
                    generator=self._activation_gen(),
                )
                mega_obj = self._backend(DeepseekV4MegaAttnBackend, sc)
                decode_calls = self._spy_mega_decode(mega_obj)
                fused = self._run(mega, mega_obj, sc, mode, x)
                self._assert_fused_bf16_decode(decode_calls)
                # The same layer on a non-Mega backend reads the canonical
                # parameters directly, with no un-permutation anywhere.
                fallback = self._run(
                    mega, self._backend(DeepseekV4AttnBackend, sc), sc, mode, x
                )
                reference = self._run(
                    canonical, self._backend(DeepseekV4AttnBackend, sc), sc, mode, x
                )
                expected = self._chain_reference(canonical, sc, x)
                for name, out in (
                    ("fused", fused),
                    ("fallback", fallback),
                    ("canonical", reference),
                ):
                    with self.subTest(path=name):
                        actual = out.float().cpu()
                        self.assertEqual(tuple(actual.shape), (x.shape[0], self.HIDDEN))
                        self.assertLess(
                            _rel(actual, reference.float().cpu()), self.MAX_REL_MEGA
                        )
                        self.assertGreater(_cos(actual, expected), self.MIN_COS_CHAIN)
                        self.assertLess(_rel(actual, expected), self.MAX_REL_CHAIN)

    def test_setup_is_idempotent_and_keeps_captured_addresses(self):
        from sglang.srt.layers.attention.deepseek_v4_mega_backend import (
            interleave_query_rows,
        )

        self._require_mega_support()
        mega, canonical = self._build_pair()
        pointers = (mega.mega_wo_a.data_ptr(), *(t.data_ptr() for t in mega.mega_wq_b))
        graph = torch.cuda.CUDAGraph()
        q = torch.randn(4, Q_LORA_RANK, device="cuda", dtype=torch.bfloat16)
        out = torch.empty(4, HEADS * HEAD_DIM, device="cuda", dtype=torch.bfloat16)

        def project():
            from sglang.srt.layers.quantization.fp8_utils import apply_fp8_linear

            out.copy_(
                apply_fp8_linear(
                    q,
                    *mega.mega_wq_b,
                    cutlass_fp8_supported=mega.wq_b.quant_method.cutlass_fp8_supported,
                )
            )

        project()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            project()
        graph.replay()
        torch.cuda.synchronize()
        captured = out.clone()

        # A weight reload writes new canonical rows and calls setup again. The
        # scale factor must not compensate the halved weights, or the effective
        # projection would be unchanged and replay could not observe a refresh.
        rows = HEADS * HEAD_DIM
        canonical.wq_b.weight.data.copy_(
            canonical.wq_b.weight.data.float().mul(0.5).to(torch.float8_e4m3fn)
        )
        canonical.wq_b.weight_scale.data.mul_(1.5)
        self._copy_weights(canonical, mega)
        mega.setup_mega_attention()
        self.assertEqual(
            pointers,
            (mega.mega_wo_a.data_ptr(), *(t.data_ptr() for t in mega.mega_wq_b)),
        )
        weight, scale = mega.mega_wq_b
        canonical_w = canonical.wq_b.weight.data
        if canonical_w.shape == (Q_LORA_RANK, rows):
            canonical_w = canonical_w.t().contiguous()
        self.assertTrue(
            torch.equal(
                weight.t().contiguous().view(torch.uint8),
                interleave_query_rows(canonical_w, HEADS)
                .contiguous()
                .view(torch.uint8),
            )
        )
        self.assertTrue(
            torch.equal(
                scale, interleave_query_rows(canonical.wq_b.weight_scale.data, HEADS)
            )
        )
        graph.replay()
        torch.cuda.synchronize()
        self.assertFalse(torch.equal(out, captured))

    def test_presharded_restore_rebuilds_the_derived_weights(self):
        from sglang.srt.layers.attention.deepseek_v4_backend import (
            DeepseekV4AttnBackend,
        )
        from sglang.srt.layers.attention.deepseek_v4_mega_backend import (
            DeepseekV4MegaAttnBackend,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.models.deepseek_v4_dspark import DeepseekV4ForCausalLMDSpark

        self._require_mega_support()
        mega, canonical = self._build_pair()
        restored = self._attention(self._config(), mega.quant_config, mega=True)
        # Quantize the destination first, as the real presharded loader does, so
        # both layers carry the transposed (in, out) weight before the copy.
        self._process_fp8_weights(restored)
        self._copy_weights(canonical, restored)
        self.assertIsNone(restored.mega_wo_a)
        self.assertIsNone(restored.mega_wq_b)
        self.assertFalse(restored._mega_decode_active())
        self._load_hook(restored, DeepseekV4ForCausalLMDSpark.post_presharded_load)
        self._assert_derived(restored, canonical)

        sc = self._scenario(1)
        x = torch.randn(
            sc.positions.numel(),
            self.HIDDEN,
            device="cuda",
            dtype=torch.bfloat16,
            generator=self._activation_gen(),
        )
        obj = self._backend(DeepseekV4AttnBackend, sc)
        expected = self._run(canonical, obj, sc, ForwardMode.DECODE, x).float().cpu()
        actual = self._run(restored, obj, sc, ForwardMode.DECODE, x).float().cpu()
        self.assertLess(_rel(actual, expected), self.MAX_REL_MEGA)
        mega_obj = self._backend(DeepseekV4MegaAttnBackend, sc)
        decode_calls = self._spy_mega_decode(mega_obj)
        fused = self._run(restored, mega_obj, sc, ForwardMode.DECODE, x).float().cpu()
        self._assert_fused_bf16_decode(decode_calls)
        self.assertLess(_rel(fused, expected), self.MAX_REL_MEGA)
        chain = self._chain_reference(canonical, sc, x)
        self.assertGreater(_cos(fused, chain), self.MIN_COS_CHAIN)
        self.assertLess(_rel(fused, chain), self.MAX_REL_CHAIN)


if __name__ == "__main__":
    unittest.main()
