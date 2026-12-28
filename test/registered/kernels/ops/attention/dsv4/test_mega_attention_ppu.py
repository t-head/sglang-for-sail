"""Accuracy of the PPU MegaAttention path of DeepSeek-V4.1 against a CPU fp32 reference.

Covers what the PPU path changes: wq_b rows permuted into the kernel's query
order, the per-token FP8 output of flash_mla_mega_prefill on both the generic
(SWA-only, top-k 128) and the hs64 (compressed, top-k 640) kernels, and wo_a run
as a per-token x per-channel FP8 einsum.
"""

import unittest
from types import SimpleNamespace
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

    def test_q8_projection_partial_reload(self):
        from sglang.srt.layers.quantization.w8a8_fp8 import (
            W8A8Fp8Config,
            W8A8Fp8LinearMethod,
        )
        from sglang.srt.models import deepseek_v4 as model

        method = W8A8Fp8LinearMethod(W8A8Fp8Config(is_checkpoint_fp8_serialized=True))
        config = SimpleNamespace(
            dsv4_prefill_backend=model.DSV4_MEGA_Q8_PREFILL_BACKEND
        )
        rows = HEADS * HEAD_DIM
        for mode in ("prefill", "decode"):
            linear = torch.nn.Module()
            linear.quant_method = method
            linear.weight = torch.nn.Parameter(
                torch.zeros(rows, 16, device="cuda", dtype=torch.float8_e4m3fn),
                requires_grad=False,
            )
            linear.weight_scale = torch.nn.Parameter(
                torch.ones(rows, 1, device="cuda"), requires_grad=False
            )
            layer = SimpleNamespace(
                use_mega_attention=True,
                n_local_heads=HEADS,
                head_dim=HEAD_DIM,
                n_local_groups=GROUPS,
                q_lora_rank=16,
                o_lora_rank=1,
                wq_b=linear,
                mega_wo_a=None,
                mega_q8_prefill=False,
                mega_wq_b_permuted=False,
                wo_a=SimpleNamespace(
                    weight=torch.ones(GROUPS, 4096, device="cuda", dtype=torch.bfloat16)
                ),
                _wq_b_uses_flashinfer_mxfp8=lambda: False,
            )
            layer._wq_b_is_ppu_per_channel_fp8 = lambda: (
                model.MQALayer._wq_b_is_ppu_per_channel_fp8(layer)
            )
            with (
                patch.object(
                    model, "get_exec", return_value=SimpleNamespace(kernel=config)
                ),
                patch.object(
                    model,
                    "get_disagg",
                    return_value=SimpleNamespace(disaggregation_mode=mode),
                ),
            ):
                model.MQALayer.setup_mega_attention(layer)
                method.process_weights_after_loading(linear)
                self.assertEqual(linear.weight.shape, (16, rows))
                model.MQALayer.setup_mega_attention(layer)
                self.assertEqual(layer.mega_q8_prefill, mode == "prefill")
                self.assertEqual(layer.mega_wq_b_permuted, mode == "decode")

    def test_q8_prefill_projected_outputs(self):
        from flash_mla import flash_mla_sparse_quantized_fwd

        from sglang.kernels.ops.attention.dsv4.mega_q8_prefill import (
            OrdinaryQ8PrefillOutput,
            flash_mla_mega_q8_prefill,
        )
        from sglang.srt.layers.attention.deepseek_v4_mega_backend import (
            interleave_output_columns,
        )

        q, kv, indices, lens, positions, sink = _make_attention_inputs(SWA_WINDOW, 17)
        # Padded positions use the identity rotation.
        positions[::17] = 0
        freq = self.freqs_cis[positions.cpu().long()]
        for heads in (64, 128):
            groups = heads // 8
            query = q.repeat(1, heads // HEADS, 1)
            args = dict(
                kv=kv,
                indices=indices,
                topk_length=lens,
                attn_sink=sink.repeat(heads // HEADS),
                sm_scale=self.scale,
            )
            rotated = _rope_cpu(query.cpu().float(), freq, False).bfloat16().cuda()
            ref, _, _ = flash_mla_sparse_quantized_fwd(
                q=rotated, quantization=None, d_v=HEAD_DIM, compute_aux=False, **args
            )
            reference = _rope_cpu(ref.float().cpu(), freq, True).reshape(
                TOKENS, groups, -1
            )
            weights = torch.randn(
                groups, 32, 4096, generator=torch.Generator().manual_seed(91)
            )
            expected = torch.einsum("tgd,grd->tgr", reference, weights)
            for ordinary in (True, False):
                with self.subTest(heads=heads, ordinary=ordinary):
                    output = flash_mla_mega_q8_prefill(
                        q=query.clone(),
                        positions=positions,
                        cos_sin_cache=self.cos_sin,
                        ordinary_output_layout=ordinary,
                        **args,
                    )
                    plain = ordinary and heads == 64
                    self.assertEqual(isinstance(output, OrdinaryQ8PrefillOutput), plain)
                    values, scales = output
                    projected = torch.einsum(
                        "tgd,grd->tgr",
                        values.float().cpu() * scales.cpu(),
                        weights if plain else interleave_output_columns(weights),
                    )
                    self.assertGreater(_cos(projected, expected), MIN_COS)
                    self.assertLess(_rel(projected, expected), MAX_REL_ONE_FP8)

    def test_full_graph_keeps_native_mega(self):
        from sglang.srt.models import deepseek_v4 as model

        modes = []
        layer = SimpleNamespace(
            mega_wq_b_permuted=False,
            mega_q8_prefill=True,
            _mega_core=lambda *a, **kw: modes.append(kw["mega_q_head_major"]),
        )
        batch = SimpleNamespace(
            forward_mode=model.ForwardMode.EXTEND,
            _original_forward_mode=None,
            tbo_parent_token_range=None,
        )
        q = torch.zeros((2, HEADS, HEAD_DIM), device="cuda", dtype=torch.bfloat16)
        backend = SimpleNamespace(packed_query_buffer=lambda **kw: torch.empty_like(q))
        with (
            patch.object(model, "is_cp_active", return_value=False),
            patch.object(model, "get_is_capture_mode", return_value=False),
            patch.object(model, "is_in_tc_piecewise_cuda_graph", return_value=False),
            patch.object(model, "is_in_breakable_cuda_graph", return_value=False),
            patch.object(model, "get_tc_piecewise_forward_context") as context,
        ):
            for context.return_value in (None, SimpleNamespace(full_graph=True)):
                model.MQALayer._forward_mega(layer, q, HEADS, None, batch, backend)
        self.assertEqual(modes, [True, False])

    def test_wq_b_row_permutation(self):
        from sglang.srt.environ import envs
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

    def test_q8_ordinary_output_jit_matches_separate_kernels(self):
        from sglang.kernels.ops.attention.dsv4.mega_q8_prefill import (
            _jit_mega_q8_ordinary_output_module,
        )
        from sglang.kernels.ops.attention.dsv4.norm_rope import fused_rope_inplace
        from sglang.kernels.ops.attention.dsv4.rope import (
            precompute_cos_sin_table,
            precompute_freqs_cis,
        )
        from sglang.kernels.ops.quantization.fp8_kernel import (
            sglang_per_token_quant_fp8,
        )

        rows = 17
        generator = torch.Generator().manual_seed(471121)
        data = (
            torch.randn(rows, HEADS, HEAD_DIM, generator=generator) * 0.08
        ).bfloat16()
        data[0, :8].zero_()
        data[0, 0, 0] = 0.03125
        data[0, 0, -64] = 0.00099945068359375
        data[0, 0, -63] = 0.00159454345703125
        data[0, 8:16].zero_()
        data[0, 8, 0] = -3e-13
        data[0, 16:24].zero_()
        data = data.cuda()
        positions = torch.arange(1, rows + 1, device="cuda")
        rope_args = (ROPE_DIM, 128, 0, 10000, 1.0, 32, 1)
        freqs = precompute_freqs_cis(*rope_args).cuda()
        table = precompute_cos_sin_table(*rope_args).cuda()

        reference = data.clone()
        fused_rope_inplace(
            reference[..., -ROPE_DIM:], None, freqs, positions, inverse=True
        )
        fp8, scale = sglang_per_token_quant_fp8(reference.reshape(rows * GROUPS, -1))
        result = torch.empty_like(fp8.reshape(rows, GROUPS, -1))
        result_scale = torch.empty_like(scale.reshape(rows, GROUPS, 1))
        _jit_mega_q8_ordinary_output_module().quantize_output(
            data, positions.to(torch.int32), table, result, result_scale
        )
        self.assertTrue(
            torch.equal(fp8.view(torch.uint8), result.view_as(fp8).view(torch.uint8))
        )
        self.assertTrue(
            torch.equal(
                scale.view(torch.int32), result_scale.view_as(scale).view(torch.int32)
            )
        )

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
        obj = object.__new__(DeepseekV4MegaAttnBackend)
        obj.mtp_enabled = obj.trtllm_attn = False
        obj.is_dsv41 = obj._swa_interleaved = True
        obj.dsv4_prefill_backend = "auto"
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


if __name__ == "__main__":
    unittest.main()
