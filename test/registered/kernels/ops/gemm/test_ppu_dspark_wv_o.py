"""PPU DSpark Draft Wv/O coverage on the same FP8 checkpoint layout as Verify."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8
from sglang.srt.layers.ppu_dspark_wv_o import (
    DRAFT_MEGA_ROWS,
    project_draft_mega_q_b,
    refresh_draft_mega_q_b,
    retain_draft_wv,
    try_draft_mega_528_wv_o,
    try_draft_mega_wv_o,
    try_draft_wv_o,
)
from sglang.srt.models.deepseek_v4 import _dequant_fp8_wo_a_streaming
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils.device import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=60, suite="extra-test-1-gpu-ppu")


@unittest.skipUnless(is_sail(), "requires PPU")
class TestDraftWvO(CustomTestCase):
    @torch.inference_mode()
    def test_draft_mega_528_switches_captured_batches(self):
        import deep_gemm

        from sglang.srt.hardware_backend.sail.attention.flash_mla import (
            flash_mla_mega_decode,
        )
        from sglang.srt.layers.attention.deepseek_v4_mega_backend import (
            pack_query,
        )

        if get_platform().device_sm != 89 or not callable(
            getattr(getattr(deep_gemm, "experimental", None), "v41f_wv_o_proj", None)
        ):
            self.skipTest("requires PPU1.5 and DeepGEMM Wv/O")
        torch.manual_seed(4398)
        dev, fp8 = "cuda", torch.float8_e4m3fn
        a = torch.randn(8192, 4096, device=dev).to(fp8)
        b = torch.randn(5120, 8192, device=dev).to(fp8)
        sa = torch.full((8192, 1), 0.01, device=dev)
        sb = torch.full((5120, 1), 0.01, device=dev)
        attn = SimpleNamespace(
            attn_tp_size=1,
            wo_a=SimpleNamespace(weight=torch.empty((), device=dev)),
            wo_b=SimpleNamespace(weight=b.t(), weight_scale=sb),
            draft_wv_fp8=None,
            draft_wv_scale=None,
            draft_mega_wv=None,
            _draft_mega_rows=DRAFT_MEGA_ROWS,
        )
        self.assertTrue(retain_draft_wv(attn, a, sa, pack_mega=True))

        backend = SimpleNamespace(is_dspark_draft=True, native_fp8=False)
        pool = SimpleNamespace(get_swa_key_bytes_per_token=lambda: 528)
        phase = torch.rand(896, 32, device=dev) * 6.283
        rope = torch.cat((phase.cos(), phase.sin()), dim=-1)
        sink = torch.randn(64, device=dev)
        codes = torch.randn(4, 256, 1, 512, device=dev).to(fp8).view(torch.uint8)
        scales = torch.full_like(codes[..., :16], 124)
        kv = torch.cat((codes, scales), dim=-1)
        kv_before = kv.clone()
        cols = torch.arange(192, device=dev, dtype=torch.int32)

        def build_case(rows):
            q = torch.randn(rows, 64, 512, device=dev, dtype=torch.bfloat16)
            q = pack_query(q, 64)
            pos = torch.arange(rows, device=dev, dtype=torch.int32)
            pages = (pos // 3) % 4 * 256
            ids = pages[:, None] + cols
            lengths = torch.full_like(pos, 131)
            mode = SimpleNamespace(is_target_verify=lambda: True)
            batch = SimpleNamespace(batch_size=rows // 3, forward_mode=mode)

            def attention(*, bf16_output):
                self.assertFalse(bf16_output)
                context, scale, _ = flash_mla_mega_decode(
                    q,
                    kv,
                    ids,
                    pos,
                    rope,
                    512**-0.5,
                    attn_sink=sink,
                    topk_length=lengths,
                )
                return context, scale

            def run():
                return try_draft_mega_528_wv_o(attn, backend, pool, batch, q, attention)

            return SimpleNamespace(
                run=run, batch=batch, pos=pos, ids=ids, lengths=lengths
            )

        self.assertIsNone(build_case(24).run())  # B8
        case = build_case(48)
        attn._draft_mega_rows = ()
        self.assertIsNone(case.run())
        attn._draft_mega_rows = DRAFT_MEGA_ROWS
        backend.is_dspark_draft = False
        self.assertIsNone(case.run())
        backend.is_dspark_draft = True
        case.batch.batch_size -= 1
        self.assertIsNone(case.run())
        case.batch.batch_size += 1
        with patch.object(deep_gemm, "experimental", None):
            self.assertIsNone(case.run())

        graphs = {}
        for rows in DRAFT_MEGA_ROWS:
            case = build_case(rows)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                self.assertIsNotNone(case.run())
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    output = case.run()
            torch.cuda.current_stream().wait_stream(stream)
            graph.replay()
            self.assertTrue(torch.equal(output, case.run()))
            graphs[rows] = (case, graph, output)
        for update, sweep in enumerate((DRAFT_MEGA_ROWS, DRAFT_MEGA_ROWS[::-1])):
            for rows in sweep:
                case, graph, output = graphs[rows]
                previous = output.clone()
                case.ids.add_(256).remainder_(1024)
                if update:
                    case.pos.add_(17)
                    case.lengths.sub_(13)
                graph.replay()
                self.assertFalse(torch.equal(output, previous))
                self.assertTrue(torch.equal(output, case.run()))
                self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(torch.equal(kv, kv_before))

    def test_streaming_checkpoint_pair_order(self):
        w = torch.ones(8, 16).to(torch.float8_e4m3fn)
        s = torch.full((8, 1), 0.25)
        name = "mtp.0.attn.wo_a.weight"
        pair = [(name, w), ("mtp.0.attn.wo_a.scale", s)]
        for weights in (pair, pair[::-1]):
            seen = []
            bf16 = list(
                _dequant_fp8_wo_a_streaming(
                    weights, on_pair=lambda *pair: seen.append(pair)
                )
            )
            self.assertEqual(len(seen), 1)
            self.assertEqual(seen[0][0], name)
            self.assertIs(seen[0][1], w)
            self.assertIs(seen[0][2], s)
            self.assertEqual(bf16[0][0], name)
            self.assertTrue(torch.equal(bf16[0][1], (w.float() * s).bfloat16()))

    @torch.inference_mode()
    def test_bf16_to_fused_projection_replay(self):
        import deep_gemm

        api = getattr(getattr(deep_gemm, "experimental", None), "v41f_wv_o_proj", None)
        if get_platform().device_sm != 89 or not callable(api):
            self.skipTest("requires PPU1.5 and the DeepGEMM Wv/O operator")
        torch.manual_seed(4397)
        dev = "cuda"
        fp8 = torch.float8_e4m3fn
        a = torch.randn(8192, 4096, device=dev).to(fp8)
        sa = torch.full((8192, 1), 0.01, device=dev)
        b = torch.randn(5120, 8192, device=dev).to(fp8)
        sb = torch.full((5120, 1), 0.01, device=dev)
        attn = SimpleNamespace(
            attn_tp_size=1,
            wo_a=SimpleNamespace(weight=torch.empty((), device=dev)),
            wo_b=SimpleNamespace(weight=b.t(), weight_scale=sb),
            draft_wv_fp8=None,
            draft_wv_scale=None,
        )
        ctx = torch.randn(192, 8, 4096, dtype=torch.bfloat16, device=dev)
        self.assertIsNone(try_draft_wv_o(attn, ctx))
        self.assertFalse(retain_draft_wv(attn, a, sa[:, :0]))
        self.assertTrue(retain_draft_wv(attn, a, sa))
        self.assertNotEqual(a.data_ptr(), attn.draft_wv_fp8.data_ptr())
        with patch.object(deep_gemm, "experimental", None):
            self.assertIsNone(try_draft_wv_o(attn, ctx))
        attn.attn_tp_size = 2
        self.assertIsNone(try_draft_wv_o(attn, ctx))
        attn.attn_tp_size = 1

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            try_draft_wv_o(attn, ctx)
            with torch.cuda.graph(graph, stream=stream):
                result = try_draft_wv_o(attn, ctx)
        torch.cuda.current_stream().wait_stream(stream)
        ptr = attn.draft_wv_scale.data_ptr()
        for factor in (1.0, 0.5, 2.0):
            ctx.mul_(factor)
            self.assertTrue(retain_draft_wv(attn, a, sa * factor))
            self.assertEqual(attn.draft_wv_scale.data_ptr(), ptr)
            graph.replay()
            x, sx = sglang_per_token_quant_fp8(ctx.view(-1, 4096))
            ref = torch.empty_like(result)
            api(
                (x.view_as(ctx), sx.view(192, 8, 1)),
                (a.view(8, 1024, 4096), (sa * factor).view(8, 1024, 1)),
                (b, sb),
                ref,
            )
            self.assertTrue(torch.equal(result, ref))
            self.assertTrue(torch.isfinite(result).all())

    @torch.inference_mode()
    def test_draft_mega_wv_o_replay(self):
        for bs in (16, 32, 64, 128, 256):
            with self.subTest(bs=bs):
                self._check_draft_mega_replay(bs)

    def _check_draft_mega_replay(self, bs):
        rows = 3 * bs
        import deep_gemm
        from flash_mla import fused_norm_rope_attn_rope_cast as mega

        from sglang.srt.layers.attention.deepseek_v4_backend import DSV4AttnMetadata

        if (
            get_platform().device_sm != 89
            or not getattr(mega, "NATIVE_FP8_CHANNELWISE_OUTPUT", False)
            or not callable(
                getattr(
                    getattr(deep_gemm, "experimental", None), "v41f_wv_o_proj", None
                )
            )
        ):
            self.skipTest("requires native MegaAttention and DeepGEMM Wv/O")
        torch.manual_seed(192131)
        dev, fp8 = "cuda", torch.float8_e4m3fn
        q = torch.randn(rows, 64, 512, device=dev, dtype=torch.bfloat16)
        q_packed = q.view(rows, 64, 32, 16).transpose(1, 2).contiguous().view_as(q)
        cache = torch.randn(bs, 256, 512, device=dev).to(fp8)
        pos = torch.arange(rows, device=dev)
        phase = torch.rand(rows + 17, 32, device=dev) * 6.283
        cos, sin = phase.cos(), phase.sin()
        rope = torch.cat((cos, sin), dim=-1)
        sink = torch.randn(64, device=dev)
        a = torch.randn(8192, 4096, device=dev).to(fp8)
        b = torch.randn(5120, 8192, device=dev).to(fp8)
        sa = torch.full((8192, 1), 0.01, device=dev)
        sb = torch.full((5120, 1), 0.01, device=dev)
        attn = SimpleNamespace(
            layer_id=0,
            attn_tp_size=1,
            wo_a=SimpleNamespace(weight=torch.empty((), device=dev)),
            wo_b=SimpleNamespace(weight=b.t(), weight_scale=sb),
            draft_wv_fp8=None,
            draft_wv_scale=None,
            draft_mega_rope=rope,
            draft_mega_wv=None,
            draft_mega_q_b=None,
            draft_mega_q_b_scale=None,
        )
        self.assertTrue(retain_draft_wv(attn, a, sa, pack_mega=True))
        qb = torch.randn(32768, 1280, device=dev).to(fp8)
        qs = torch.rand(32768, 1, device=dev)
        attn.wq_b = SimpleNamespace(weight=qb.t(), weight_scale=qs)
        refresh_draft_mega_q_b(attn)
        ptr = attn.draft_mega_q_b.data_ptr()
        for w, packed in (
            (qb.view(torch.uint8), attn.draft_mega_q_b.view(torch.uint8)),
            (qs, attn.draft_mega_q_b_scale),
        ):
            expected = w.view(64, 32, 16, -1).transpose(0, 1).reshape_as(w)
            self.assertTrue(torch.equal(expected, packed))
        refresh_draft_mega_q_b(attn)
        self.assertEqual(attn.draft_mega_q_b.data_ptr(), ptr)
        pool = SimpleNamespace(
            uniform_fp8=True,
            get_swa_key_page_size=lambda: 256,
            get_swa_key_bytes_per_token=lambda: 512,
            get_swa_key_buffer_radix=lambda _: cache.flatten(1),
        )
        activation = torch.randn(rows, 1280, device=dev, dtype=torch.bfloat16)
        self.assertIsNone(project_draft_mega_q_b(attn, activation[:-1]))
        packed_q = project_draft_mega_q_b(attn, activation)
        self.assertEqual(packed_q.shape, (rows, 32768))
        ids = (
            torch.arange(192, device=dev) + 256 * torch.arange(bs, device=dev)[:, None]
        )
        lengths = torch.full((rows,), 131, device=dev, dtype=torch.int32)
        core = object.__new__(DSV4AttnMetadata)
        core.swa_page_indices = ids.repeat_interleave(3, 0).to(torch.int32)
        core.swa_topk_lengths = lengths
        backend = SimpleNamespace(
            is_dspark_draft=False,
            softmax_scale=512**-0.5,
            forward_metadata=SimpleNamespace(core_attn_metadata=core),
        )

        def run():
            return try_draft_mega_wv_o(attn, backend, pool, q_packed, pos, sink)

        self.assertIsNone(run())
        backend.is_dspark_draft = True
        core.swa_topk_lengths = lengths[:-1]
        self.assertIsNone(run())
        core.swa_topk_lengths = lengths
        self.assertIsNotNone(run())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = run()
        for update in (False, True):
            if update:
                pos.add_(17)
                lengths[::3] = 89
                core.swa_page_indices[:, :131].add_(1)
            graph.replay()
            kv = cache.flatten(0, 1).float()[core.swa_page_indices.long()]
            qr = q.clone()
            from sglang.kernels.ops.attention.dsv4 import fused_rope_inplace

            fused_rope_inplace(
                qr[..., 448:], None, torch.complex(cos, sin), positions=pos
            )
            scores = (qr.to(fp8).float() @ kv.transpose(1, 2)) * backend.softmax_scale
            mask = torch.arange(192, device=dev)[None, :] >= lengths[:, None]
            scores.masked_fill_(mask[:, None, :], -torch.inf)
            normalizer = torch.logaddexp(scores.logsumexp(-1), sink[None, :])
            ctx = (scores - normalizer[..., None]).exp() @ kv
            tail = ctx[..., 448:].reshape(rows, 64, 32, 2)
            c, s = cos[pos, None, :], sin[pos, None, :]
            rot = torch.stack(
                (
                    tail[..., 0] * c + tail[..., 1] * s,
                    tail[..., 1] * c - tail[..., 0] * s,
                ),
                dim=-1,
            )
            ctx[..., 448:] = rot.flatten(-2)
            wv = (a.float() * sa).view(8, 1024, 4096)
            projected = torch.einsum("mgk,grk->mgr", ctx.view(rows, 8, 4096), wv)
            expected = projected.flatten(1) @ (b.float() * sb).T
            rel_l2 = (result.float() - expected).norm() / expected.norm()
            self.assertTrue(torch.isfinite(result).all())
            self.assertLess(rel_l2.item(), 0.075)


if __name__ == "__main__":
    unittest.main()
