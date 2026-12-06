"""PPU numerical and kernel-dispatch acceptance tests for the DSV4.1 Mega
Direct-WI decode path.

Requires SAIL SM89+ hardware. Each case compares ``_forward_mega_decode`` against
the unmodified SplitKV reference for identical inputs and asserts that the Direct
WI kernel replaces ``get_mla_metadata`` for the shapes the unlock covers. The
CPU-side gating and layout coverage lives in ``test_dsv41_mega_direct_wi.py``.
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
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=60, suite="extra-test-1-gpu-ppu")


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
        torch.manual_seed(2026)
        cls.pages = 64
        cls.swa_kv = torch.randint(
            1, 100, (cls.pages, 64, 1, 528), dtype=torch.uint8, device=cls.device
        )
        cls.extra_kv = torch.randint(
            1, 100, (cls.pages, 64, 1, 288), dtype=torch.uint8, device=cls.device
        )
        cls.cos_sin = torch.randn((4096, 64), dtype=torch.float32, device=cls.device)
        cls.sink = torch.randn((64,), dtype=torch.float32, device=cls.device) * 0.1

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

    def _assert_close_outputs(self, ref_d, ref_s, out_d, out_s, *, exact: bool = False):
        if exact:
            self.assertTrue(torch.equal(ref_d, out_d))
            self.assertTrue(torch.equal(ref_s, out_s))
            return
        x_ref = (ref_d.float() * ref_s).reshape(-1)
        x_out = (out_d.float() * out_s).reshape(-1)
        self.assertTrue(torch.isfinite(x_out).all().item())
        cos = F.cosine_similarity(x_ref, x_out, dim=0).item()
        self.assertGreater(cos, 0.9999)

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

        # Pure SWA across BS1, BS8, BS32 (pad->39), BS64, BS128 (zero-copy Direct WI).
        for rows in [1, 8, 32, 64, 128]:
            inp = self._make_gpu_inputs(rows, extra_width=None, with_zero_len_row=True)
            ref_d, ref_s = self._splitkv_ref(inp)
            out_d, out_s = backend._forward_mega_decode(**inp)
            self._assert_close_outputs(ref_d, ref_s, out_d, out_s, exact=True)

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
        self._assert_close_outputs(ref_d32, ref_s32, out_d32, out_s32)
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
            self._assert_close_outputs(ref_ds, ref_ss, out_ds, out_ss)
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
                ref_c4_l1_d, ref_c4_l1_s, out_c4_l1_d, out_c4_l1_s
            )
            self._assert_close_outputs(
                ref_c4_l2_d, ref_c4_l2_s, out_c4_l2_d, out_c4_l2_s
            )
            self._assert_close_outputs(
                ref_swa_d, ref_swa_s, out_swa_d, out_swa_s, exact=True
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
