"""PPU numerical and kernel-dispatch acceptance tests for the DSV4.1 Mega
Direct-WI decode path.

Requires SAIL SM89+ hardware. Each case runs ``_forward_mega_decode`` against the
unmodified SplitKV reference on the same realistically-quantized interleaved
caches, checks the outputs by magnitude-sensitive per-row relative error (not
just cosine) and asserts that the Direct WI kernel replaces ``get_mla_metadata``
for the shapes the unlock covers. The CPU-side gating and layout coverage lives
in ``test_dsv41_mega_direct_wi.py``.
"""

import unittest

import torch
import torch.nn.functional as F

from sglang.srt.layers.attention.deepseek_v4_mega_backend import (
    HEAD_DIM,
    DeepseekV4MegaAttnBackend,
)
from sglang.srt.utils.device import get_device_sm, is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.kernels.deepseek_v4.dsv41_kv_quant_reference import (
    interleave_pages,
    quantize_k_cache_v41,
    quantize_k_cache_v41_fp4,
)
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=60, suite="extra-test-1-gpu-ppu")

# Direct WI and SplitKV run the same math, so their fp8 outputs agree well below
# this per-row relative-L2 bound; it is still magnitude-sensitive (unlike cosine).
OUTPUT_REL_TOL = 2e-2


def paged_view(raw: torch.Tensor, page_size: int, bytes_per_token: int) -> torch.Tensor:
    return raw[:, : page_size * bytes_per_token].view(
        raw.shape[0], page_size, 1, bytes_per_token
    )


def _make_backend(
    max_packed_rows: int = 64, device: str = "cpu"
) -> DeepseekV4MegaAttnBackend:
    backend = DeepseekV4MegaAttnBackend.__new__(DeepseekV4MegaAttnBackend)
    backend.device = torch.device(device)
    backend.softmax_scale = 1.0 / (HEAD_DIM**0.5)
    backend._swa_interleaved = True
    backend.max_packed_query_rows = max_packed_rows
    backend._packed_query = None
    backend._sail_wi_step_epoch = 0
    backend._sail_dummy_extra_kv = None
    backend._sail_dummy_extra_indices = None
    backend._sail_dummy_extra_topk_lengths = None
    backend._sail_wi_swa_pad_buffers = {}
    backend._sail_wi_extra_pad_buffers = {}
    backend._sail_wi_col_pad_buffers = {}
    backend._sail_wi_query_scratch = {}
    backend._sail_wi_sm_count_cache = {}
    return backend


@unittest.skipUnless(
    torch.cuda.is_available() and is_sail() and get_device_sm() >= 89,
    "SAIL SM89+ PPU is required",
)
class TestDSV41MegaDirectWIPPU(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        import sglang.srt.hardware_backend.sail.attention.ops_hooks  # noqa: F401
        from sglang.srt.plugins.hook_registry import HookRegistry

        HookRegistry.apply_hooks()

        import sglang.kernels.ops.attention.flash_mla_interface  # noqa: F401
        from sglang.srt.hardware_backend.sail.attention.flash_mla import (
            flash_mla_mega_decode as sail_mega_decode,
        )
        from sglang.srt.runtime_context import get_platform

        cls.sail_mega_decode = staticmethod(sail_mega_decode)
        cls.get_platform = staticmethod(get_platform)
        cls.device = torch.device("cuda:0")
        torch.cuda.set_device(cls.device)
        gen = torch.Generator(device=cls.device).manual_seed(2026)
        cls.pages = 64
        page = 64

        # Real quantized interleaved caches built from normal-magnitude KV, so the
        # ue8m0 scales stay near 1 and the SWA contribution is not masked.
        swa = torch.randn((cls.pages, page, HEAD_DIM), generator=gen, device=cls.device)
        swa_split = quantize_k_cache_v41((swa / 4).bfloat16())
        cls.swa_kv = paged_view(interleave_pages(swa_split, page, 512, 16), page, 528)

        extra = torch.randn(
            (cls.pages, page, HEAD_DIM), generator=gen, device=cls.device
        )
        extra_split = quantize_k_cache_v41_fp4((extra / 4).bfloat16())
        cls.extra_kv = paged_view(
            interleave_pages(extra_split, page, 256, 32), page, 288
        )

        cls.cos_sin = torch.randn((4096, 64), generator=gen, device=cls.device).float()
        cls.sink = torch.randn((64,), generator=gen, device=cls.device) * 0.1

    def setUp(self):
        super().setUp()
        from sglang.srt.runtime_context import get_context

        ctx = get_context().override_server_args(model_path="dummy")
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)

    def _make_gpu_inputs(
        self,
        rows: int,
        *,
        extra_width: int | None = None,
        with_zero_len_row: bool = False,
    ):
        q = torch.randn((rows, 64, HEAD_DIM), dtype=torch.bfloat16, device=self.device)
        tlen = torch.randint(1, 129, (rows,), dtype=torch.int32, device=self.device)
        if with_zero_len_row:
            tlen[0] = 0
        idx = torch.full((rows, 128), -1, dtype=torch.int32, device=self.device)
        for r in range(rows):
            if tlen[r] > 0:
                idx[r, : tlen[r]] = torch.randint(
                    0,
                    self.pages * 64,
                    (int(tlen[r]),),
                    dtype=torch.int32,
                    device=self.device,
                )
        pos = torch.randint(0, 2048, (rows,), dtype=torch.int32, device=self.device)
        extra_kv = None
        extra_idx = None
        extra_len = None
        if extra_width is not None:
            extra_kv = self.extra_kv
            extra_len = torch.randint(
                0 if with_zero_len_row else 1,
                extra_width + 1,
                (rows,),
                dtype=torch.int32,
                device=self.device,
            )
            extra_idx = torch.full(
                (rows, extra_width), -1, dtype=torch.int32, device=self.device
            )
            for r in range(rows):
                if extra_len[r] > 0:
                    extra_idx[r, : extra_len[r]] = torch.randint(
                        0,
                        self.pages * 64,
                        (int(extra_len[r]),),
                        dtype=torch.int32,
                        device=self.device,
                    )
        return {
            "q": q,
            "swa_k_cache": self.swa_kv,
            "swa_page_indices": idx,
            "positions": pos,
            "cos_sin_cache": self.cos_sin,
            "attn_sink": self.sink,
            "swa_topk_lengths": tlen,
            "extra_k_cache": extra_kv,
            "extra_indices": extra_idx,
            "extra_topk_lengths": extra_len,
        }

    def _splitkv_ref(self, inp: dict):
        d, s, _ = self.sail_mega_decode(
            inp["q"],
            inp["swa_k_cache"],
            inp["swa_page_indices"],
            inp["positions"],
            inp["cos_sin_cache"],
            1.0 / (HEAD_DIM**0.5),
            attn_sink=inp["attn_sink"],
            topk_length=inp["swa_topk_lengths"],
            extra_kv=inp["extra_k_cache"],
            extra_indices=inp["extra_indices"],
            extra_topk_length=inp["extra_topk_lengths"],
            use_legacy=False,
        )
        return d, s

    @staticmethod
    def _unpack_mega_output(data: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        # PPU emits out_fp8 [n, wv, hidden] with one FP32 scale per token/WV group
        # [n, wv, 1], so the value is just data * scale (broadcast over hidden).
        out = data.float() * scale.float()
        return out.reshape(out.shape[0], -1)

    def _assert_close_outputs(self, ref_d, ref_s, out_d, out_s, *, label: str = ""):
        ref = self._unpack_mega_output(ref_d, ref_s).float().reshape(ref_d.shape[0], -1)
        out = self._unpack_mega_output(out_d, out_s).float().reshape(out_d.shape[0], -1)
        self.assertTrue(torch.isfinite(out).all().item(), f"{label}: non-finite output")
        glob = ((out - ref).norm() / (ref.norm() + 1e-6)).item()
        self.assertLess(glob, OUTPUT_REL_TOL, f"{label}: global rel L2 {glob:.3e}")
        # Magnitude-sensitive per-row check (cosine alone would miss scale errors).
        row_rel = (out - ref).norm(dim=1) / (ref.norm(dim=1) + 1e-6)
        self.assertLess(
            row_rel.max().item(),
            OUTPUT_REL_TOL,
            f"{label}: max per-row rel L2 {row_rel.max().item():.3e}",
        )
        if ref.norm().item() < 1e-9:
            # Degenerate (all-zero) reference, e.g. a batch whose only row has a
            # zero top-k length; the relative checks above already bound the output.
            return
        cos = F.cosine_similarity(ref.reshape(-1), out.reshape(-1), dim=0).item()
        self.assertGreater(cos, 0.9999, f"{label}: cosine {cos:.6f}")

    def _profile_kernels(self, fn) -> list[str]:
        fn()
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            fn()
            torch.cuda.synchronize()
        return [ev.key for ev in prof.key_averages() if ev.device_time_total > 0]

    def test_pure_swa_and_compressed_accuracy_and_kernel_dispatch(self):
        backend = _make_backend(max_packed_rows=128, device=str(self.device))
        self.assertTrue(self.get_platform().is_sail)

        # Pure SWA across BS1, BS8, BS32 (pad->SM count), BS64, BS128.
        for rows in [1, 8, 32, 64, 128]:
            inp = self._make_gpu_inputs(
                rows, extra_width=None, with_zero_len_row=(rows >= 2)
            )
            ref_d, ref_s = self._splitkv_ref(inp)
            out_d, out_s = backend._forward_mega_decode(**inp)
            self._assert_close_outputs(
                ref_d, ref_s, out_d, out_s, label=f"pure-swa-rows{rows}"
            )

            k_names = self._profile_kernels(lambda: backend._forward_mega_decode(**inp))
            self.assertTrue(
                any("_wi_kernel" in n for n in k_names),
                f"Expected Direct WI kernel for pure SWA rows={rows}, got {k_names}",
            )
            self.assertFalse(
                any("get_mla_metadata" in n for n in k_names),
                f"Unexpected get_mla_metadata for rows={rows}: {k_names}",
            )

        # Compressed extra_k=512: rows=32 uses Direct WI; rows=8 keeps SplitKV.
        inp32 = self._make_gpu_inputs(32, extra_width=512, with_zero_len_row=True)
        ref_d32, ref_s32 = self._splitkv_ref(inp32)
        out_d32, out_s32 = backend._forward_mega_decode(**inp32)
        self._assert_close_outputs(
            ref_d32, ref_s32, out_d32, out_s32, label="c4-rows32"
        )
        k_c4_32 = self._profile_kernels(lambda: backend._forward_mega_decode(**inp32))
        self.assertTrue(any("_wi_kernel" in n for n in k_c4_32), k_c4_32)
        self.assertFalse(any("get_mla_metadata" in n for n in k_c4_32), k_c4_32)

        inp8 = self._make_gpu_inputs(8, extra_width=512)
        k_c4_8 = self._profile_kernels(lambda: backend._forward_mega_decode(**inp8))
        self.assertFalse(any("_wi_kernel" in n for n in k_c4_8), k_c4_8)

        # Short extra_k=128 across rows=8, 32, 64 uses Direct WI.
        for rows in [8, 32, 64]:
            inp_short = self._make_gpu_inputs(
                rows, extra_width=128, with_zero_len_row=True
            )
            ref_ds, ref_ss = self._splitkv_ref(inp_short)
            out_ds, out_ss = backend._forward_mega_decode(**inp_short)
            self._assert_close_outputs(
                ref_ds, ref_ss, out_ds, out_ss, label=f"short-rows{rows}"
            )
            k_short = self._profile_kernels(
                lambda: backend._forward_mega_decode(**inp_short)
            )
            self.assertTrue(any("_wi_kernel" in n for n in k_short), k_short)
            self.assertFalse(any("get_mla_metadata" in n for n in k_short), k_short)

    def test_cuda_graph_capture_and_dynamic_replay_with_step_cache(self):
        backend = _make_backend(max_packed_rows=64, device=str(self.device))
        rows = 32
        static_inp = self._make_gpu_inputs(rows, extra_width=512)
        static_eidx_l2 = torch.randint(
            0, self.pages * 64, (rows, 512), dtype=torch.int32, device=self.device
        )
        static_swa_only = dict(
            static_inp, extra_k_cache=None, extra_indices=None, extra_topk_lengths=None
        )

        # Warmup outside graph capture to populate static buffers cleanly.
        backend._invalidate_sail_wi_step_cache()
        backend._forward_mega_decode(**static_inp)
        static_inp["extra_indices"].copy_(static_eidx_l2)
        backend._forward_mega_decode(**static_inp)
        backend._forward_mega_decode(**static_swa_only)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=self.device)
        backend._invalidate_sail_wi_step_cache()
        with torch.cuda.stream(stream):
            with torch.cuda.graph(graph, stream=stream):
                out_c4_l1_d, out_c4_l1_s = backend._forward_mega_decode(**static_inp)
                static_inp["extra_indices"].copy_(static_eidx_l2)
                out_c4_l2_d, out_c4_l2_s = backend._forward_mega_decode(**static_inp)
                out_swa_d, out_swa_s = backend._forward_mega_decode(**static_swa_only)
        torch.cuda.synchronize()

        # Replay twice with brand-new inputs copied into static tensors (including
        # mutating swa_page_indices and extra_indices across steps & layers).
        for step in range(2):
            fresh = self._make_gpu_inputs(
                rows, extra_width=512, with_zero_len_row=(step == 1)
            )
            fresh_l2_eidx = torch.randint(
                0, self.pages * 64, (rows, 512), dtype=torch.int32, device=self.device
            )
            for key in (
                "q",
                "swa_page_indices",
                "positions",
                "swa_topk_lengths",
                "extra_indices",
                "extra_topk_lengths",
            ):
                static_inp[key].copy_(fresh[key])
            static_eidx_l2.copy_(fresh_l2_eidx)
            graph.replay()
            torch.cuda.synchronize()

            ref_c4_l1_d, ref_c4_l1_s = self._splitkv_ref(
                dict(static_inp, extra_indices=fresh["extra_indices"])
            )
            ref_c4_l2_d, ref_c4_l2_s = self._splitkv_ref(
                dict(static_inp, extra_indices=fresh_l2_eidx)
            )
            ref_swa_d, ref_swa_s = self._splitkv_ref(static_swa_only)
            self._assert_close_outputs(
                ref_c4_l1_d, ref_c4_l1_s, out_c4_l1_d, out_c4_l1_s, label=f"s{step}-l1"
            )
            self._assert_close_outputs(
                ref_c4_l2_d, ref_c4_l2_s, out_c4_l2_d, out_c4_l2_s, label=f"s{step}-l2"
            )
            self._assert_close_outputs(
                ref_swa_d, ref_swa_s, out_swa_d, out_swa_s, label=f"s{step}-swa"
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
