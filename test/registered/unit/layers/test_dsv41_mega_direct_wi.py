"""CPU gating and buffer-layout tests for the DSV4.1 Mega Direct-WI decode path.

These exercise ``DeepseekV4MegaAttnBackend._prepare_sail_direct_wi_inputs`` and
``_forward_mega_decode`` with tensor/kernel stubs, so they run without an
accelerator. They cover the platform/geometry bypass rules (non-SAIL and SM<89
must stay byte-for-byte on the original path), the padding layouts, the
per-step metadata cache, and the metadata-transition invalidation entry points.
Hardware numerics and kernel dispatch live in ``test_dsv41_mega_direct_wi_ppu.py``.
"""

import sys
import types
import unittest
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.deepseek_v4_backend import DeepseekV4AttnBackend
from sglang.srt.layers.attention.deepseek_v4_mega_backend import (
    HEAD_DIM,
    DeepseekV4MegaAttnBackend,
)
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _make_backend(
    max_packed_rows: int = 64, device: str = "cpu", sm_count: int = 39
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
    # Pre-seed the lazy SM-count cache so CPU tests never query the device.
    backend._sail_wi_sm_count_cache = {torch.device(device): sm_count}
    return backend


def _make_cpu_inputs(
    rows: int,
    *,
    num_heads: int = 64,
    swa_bytes: int = 528,
    swa_width: int = 128,
    extra_bytes: int | None = None,
    extra_width: int | None = None,
):
    q = torch.randn((rows, num_heads, HEAD_DIM), dtype=torch.bfloat16)
    swa_kv = torch.zeros((2, 64, 1, swa_bytes), dtype=torch.uint8)
    swa_page_indices = torch.arange(rows * swa_width, dtype=torch.int32).reshape(
        rows, swa_width
    )
    positions = torch.arange(rows, dtype=torch.int32) + 10
    cos_sin_cache = torch.zeros((128, 64), dtype=torch.float32)
    attn_sink = torch.zeros((num_heads,), dtype=torch.float32)
    swa_topk_lengths = torch.full((rows,), min(64, swa_width), dtype=torch.int32)
    extra_kv = (
        None
        if extra_bytes is None
        else torch.zeros((2, 64, 1, extra_bytes), dtype=torch.uint8)
    )
    extra_indices = (
        None
        if extra_width is None
        else torch.arange(rows * extra_width, dtype=torch.int32).reshape(
            rows, extra_width
        )
    )
    extra_topk_lengths = (
        None
        if extra_width is None
        else torch.full((rows,), extra_width, dtype=torch.int32)
    )
    return {
        "q": q,
        "swa_k_cache": swa_kv,
        "swa_page_indices": swa_page_indices,
        "positions": positions,
        "cos_sin_cache": cos_sin_cache,
        "attn_sink": attn_sink,
        "swa_topk_lengths": swa_topk_lengths,
        "extra_k_cache": extra_kv,
        "extra_indices": extra_indices,
        "extra_topk_lengths": extra_topk_lengths,
    }


def _patch_fake_cuda_tensors():
    """Patch Tensor.is_cuda for CPU-only gating & layout unit tests."""
    return patch.object(torch.Tensor, "is_cuda", new=property(lambda _self: True))


def _patch_flash_mla_stub(calls_log: list):
    fake_mod = types.ModuleType("sglang.kernels.ops.attention.flash_mla_interface")

    def fake_mega_decode(
        q,
        kv,
        indices,
        positions,
        cos_sin_cache,
        softmax_scale,
        *,
        attn_sink=None,
        topk_length=None,
        extra_kv=None,
        extra_indices=None,
        extra_topk_length=None,
        use_legacy=True,
    ):
        calls_log.append(
            {
                "q": q.clone(),
                "q_shape": tuple(q.shape),
                "indices": indices.clone(),
                "positions": positions.clone(),
                "topk_length": topk_length.clone(),
                "extra_kv": extra_kv,
                "extra_indices": None
                if extra_indices is None
                else extra_indices.clone(),
                "extra_topk_length": (
                    None if extra_topk_length is None else extra_topk_length.clone()
                ),
            }
        )
        rows = q.shape[0]
        data = torch.arange(rows * 8 * 4096, dtype=torch.uint8).reshape(rows, 8, 4096)
        scale = torch.ones((rows, 8, 128), dtype=torch.uint8)
        lse = torch.zeros((rows, 64), dtype=torch.float32)
        return data, scale, lse

    fake_mod.flash_mla_mega_decode = fake_mega_decode
    from sglang.kernels.ops import attention as attn_pkg

    return patch.multiple(
        attn_pkg,
        create=True,
        flash_mla_interface=fake_mod,
    ), patch.dict(
        sys.modules,
        {"sglang.kernels.ops.attention.flash_mla_interface": fake_mod},
    )


class TestDSV41MegaDirectWICPU(CustomTestCase):
    def _run_cpu_decode(
        self,
        backend: DeepseekV4MegaAttnBackend,
        inputs: dict,
        *,
        is_sail_platform: bool,
        device_sm: int = 89,
        capturing: bool = False,
    ):
        calls = []
        p_attr, p_sys = _patch_flash_mla_stub(calls)
        with (
            override_platform(is_sail=is_sail_platform, device_sm=device_sm),
            patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=capturing
            ),
            _patch_fake_cuda_tensors(),
            p_attr,
            p_sys,
        ):
            data, scale = backend._forward_mega_decode(**inputs)
        self.assertEqual(len(calls), 1)
        return data, scale, calls[0]

    def test_non_sail_and_sm80_bypass_completely(self):
        inputs = _make_cpu_inputs(8, extra_bytes=None, extra_width=None)
        for plat, sm in [(False, 89), (False, 90), (True, 80)]:
            backend = _make_backend()
            data, scale, call = self._run_cpu_decode(
                backend, inputs, is_sail_platform=plat, device_sm=sm
            )
            self.assertEqual(call["q_shape"], (8, 64, HEAD_DIM))
            self.assertIsNone(call["extra_kv"])
            self.assertIsNone(call["extra_indices"])
            self.assertIsNone(call["extra_topk_length"])
            self.assertEqual(tuple(data.shape), (8, 8, 4096))
            self.assertEqual(tuple(scale.shape), (8, 8, 128))
            # Nothing allocated on the bypass path.
            self.assertIsNone(backend._sail_dummy_extra_kv)
            self.assertEqual(backend._sail_wi_swa_pad_buffers, {})
            self.assertEqual(backend._sail_wi_query_scratch, {})

    def test_geometry_and_threshold_guards_bypass(self):
        # 1. Compressed extra_k=512 at b=8 (below threshold 12) stays unmodified.
        b_small = _make_backend()
        _, _, call = self._run_cpu_decode(
            b_small,
            _make_cpu_inputs(8, extra_bytes=288, extra_width=512),
            is_sail_platform=True,
        )
        self.assertEqual(call["q_shape"], (8, 64, HEAD_DIM))
        self.assertEqual(tuple(call["extra_indices"].shape), (8, 512))

        # 2. Compressed extra_k=512 at b=64 (>= 39) needs zero transforms.
        _, _, call = self._run_cpu_decode(
            _make_backend(),
            _make_cpu_inputs(64, extra_bytes=288, extra_width=512),
            is_sail_platform=True,
        )
        self.assertEqual(call["q_shape"], (64, 64, HEAD_DIM))

        # 3. Unsupported num_heads / SWA layout / extra layout / oversized extra_k bypass.
        for kwargs in [
            {"rows": 16, "num_heads": 32},
            {"rows": 16, "swa_bytes": 584},
            {"rows": 16, "extra_bytes": 512, "extra_width": 512},
            {"rows": 16, "extra_bytes": 288, "extra_width": 1024},
            {"rows": 2, "extra_bytes": 288, "extra_width": 128},
        ]:
            _, _, call = self._run_cpu_decode(
                _make_backend(), _make_cpu_inputs(**kwargs), is_sail_platform=True
            )
            self.assertEqual(call["q_shape"][0], kwargs["rows"])

        # 4. Capturing with uncached shape degrades cleanly without crashing.
        _, _, call = self._run_cpu_decode(
            _make_backend(),
            _make_cpu_inputs(8),
            is_sail_platform=True,
            capturing=True,
        )
        self.assertEqual(call["q_shape"], (8, 64, HEAD_DIM))
        self.assertIsNone(call["extra_kv"])

    def test_pure_swa_row_pad_and_large_batch_dummy_extra(self):
        backend = _make_backend(max_packed_rows=64)
        # Small pure SWA (b=8) -> pads rows to 39 and slices output back to 8.
        inputs8 = _make_cpu_inputs(8)
        data8, scale8, call8 = self._run_cpu_decode(
            backend, inputs8, is_sail_platform=True
        )
        self.assertEqual(call8["q_shape"], (39, 64, HEAD_DIM))
        self.assertTrue(torch.equal(call8["q"][:8], inputs8["q"]))
        self.assertTrue(torch.equal(call8["indices"][:8], inputs8["swa_page_indices"]))
        self.assertTrue((call8["topk_length"][8:] == 0).all())
        self.assertEqual(tuple(call8["extra_kv"].shape), (1, 64, 1, 288))
        self.assertEqual(tuple(call8["extra_indices"].shape), (39, 512))
        self.assertTrue((call8["extra_indices"] == -1).all())
        self.assertTrue((call8["extra_topk_length"] == 0).all())
        self.assertEqual(tuple(data8.shape), (8, 8, 4096))
        self.assertEqual(tuple(scale8.shape), (8, 8, 128))

        # Large pure SWA (b=64 >= 39) -> no row padding, reuses dummy extra slice.
        inputs64 = _make_cpu_inputs(64)
        data64, _, call64 = self._run_cpu_decode(
            backend, inputs64, is_sail_platform=True
        )
        self.assertEqual(call64["q_shape"], (64, 64, HEAD_DIM))
        self.assertEqual(tuple(call64["extra_indices"].shape), (64, 512))
        self.assertTrue((call64["extra_indices"] == -1).all())
        self.assertEqual(tuple(data64.shape), (64, 8, 4096))

    def test_shared_query_scratch_serves_multiple_row_counts(self):
        backend = _make_backend(max_packed_rows=64)
        _, _, call8 = self._run_cpu_decode(
            backend, _make_cpu_inputs(8), is_sail_platform=True
        )
        _, _, call16 = self._run_cpu_decode(
            backend, _make_cpu_inputs(16), is_sail_platform=True
        )
        # Both small batches pad to SM count 39 and share one full-height query.
        self.assertEqual(call8["q_shape"], (39, 64, HEAD_DIM))
        self.assertEqual(call16["q_shape"], (39, 64, HEAD_DIM))
        self.assertEqual(len(backend._sail_wi_query_scratch), 1)
        (scratch,) = backend._sail_wi_query_scratch.values()
        self.assertEqual(tuple(scratch.shape), (39, 64, HEAD_DIM))
        # Per-shape SWA metadata stays keyed by (rows, swa_width).
        self.assertEqual(len(backend._sail_wi_swa_pad_buffers), 2)

    def test_oversized_eager_pure_swa_falls_back(self):
        # Capacity fixed at 39 by the first batch; a larger eager batch must not
        # allocate/re-fill a fresh 512-column dummy on every layer.
        backend = _make_backend(max_packed_rows=39)
        _, _, call39 = self._run_cpu_decode(
            backend, _make_cpu_inputs(39), is_sail_platform=True
        )
        self.assertEqual(tuple(call39["extra_indices"].shape), (39, 512))
        self.assertEqual(backend._sail_dummy_extra_indices.shape[0], 39)

        _, _, call64 = self._run_cpu_decode(
            backend, _make_cpu_inputs(64), is_sail_platform=True
        )
        # Falls back to the original path; the persistent buffer is untouched.
        self.assertEqual(call64["q_shape"], (64, 64, HEAD_DIM))
        self.assertIsNone(call64["extra_kv"])
        self.assertEqual(backend._sail_dummy_extra_indices.shape[0], 39)

    def test_compressed_row_and_col_pad_plus_step_epoch_cache(self):
        backend = _make_backend(max_packed_rows=64)
        # Simulate serving step 1 (`_invalidate_sail_wi_step_cache`).
        backend._invalidate_sail_wi_step_cache()
        inp_a = _make_cpu_inputs(32, extra_bytes=288, extra_width=512)
        _, _, call_a = self._run_cpu_decode(backend, inp_a, is_sail_platform=True)
        self.assertEqual(call_a["q_shape"], (39, 64, HEAD_DIM))
        self.assertTrue(torch.equal(call_a["indices"][:32], inp_a["swa_page_indices"]))
        self.assertTrue(
            torch.equal(call_a["extra_indices"][:32], inp_a["extra_indices"])
        )
        self.assertTrue((call_a["extra_indices"][32:] == -1).all())
        self.assertTrue((call_a["extra_topk_length"][32:] == 0).all())

        # Layer 2 in the SAME step mutates extra_indices (like c4 indexer), while
        # shared SWA tensors remain cached; verify new extra_indices are picked up.
        inp_b = dict(inp_a)
        inp_b["q"] = inp_a["q"] + 1
        inp_b["extra_indices"] = inp_a["extra_indices"] + 100
        _, _, call_b = self._run_cpu_decode(backend, inp_b, is_sail_platform=True)
        self.assertTrue(torch.equal(call_b["q"][:32], inp_b["q"]))
        self.assertTrue(
            torch.equal(call_b["extra_indices"][:32], inp_b["extra_indices"])
        )

        # Step 2 invalidates step cache -> updated SWA metadata must be copied.
        backend._invalidate_sail_wi_step_cache()
        inp_step2 = _make_cpu_inputs(32, extra_bytes=288, extra_width=512)
        inp_step2["swa_page_indices"] = inp_a["swa_page_indices"] + 777
        _, _, call_step2 = self._run_cpu_decode(
            backend, inp_step2, is_sail_platform=True
        )
        self.assertTrue(
            torch.equal(call_step2["indices"][:32], inp_step2["swa_page_indices"])
        )

        # Short extra_k=128 at b=64 -> col-pads extra_indices to 512 with -1.
        inp_short = _make_cpu_inputs(64, extra_bytes=288, extra_width=128)
        _, _, call_short = self._run_cpu_decode(
            backend, inp_short, is_sail_platform=True
        )
        self.assertEqual(call_short["q_shape"], (64, 64, HEAD_DIM))
        self.assertEqual(tuple(call_short["extra_indices"].shape), (64, 512))
        self.assertTrue(
            torch.equal(
                call_short["extra_indices"][:, :128], inp_short["extra_indices"]
            )
        )
        self.assertTrue((call_short["extra_indices"][:, 128:] == -1).all())

    def test_metadata_transition_entrypoints_invalidate_step_cache(self):
        backend = _make_backend()
        sentinel = object()
        seen = {}

        def fake_enter(self, fb):
            seen["enter"] = fb
            return sentinel

        def fake_exit(self, saved, fb):
            seen["exit"] = (saved, fb)

        def fake_replay(self, cap, fb, *, static_forward_batch=None):
            seen["replay"] = (cap, fb, static_forward_batch)

        with (
            patch.object(DeepseekV4AttnBackend, "enter_late_layer_tail", fake_enter),
            patch.object(DeepseekV4AttnBackend, "exit_late_layer_tail", fake_exit),
            patch.object(
                DeepseekV4AttnBackend,
                "prepare_forward_metadata_for_breakable_cuda_graph_replay",
                fake_replay,
            ),
        ):
            epoch = backend._sail_wi_step_epoch
            self.assertIs(backend.enter_late_layer_tail("fb"), sentinel)
            self.assertEqual(backend._sail_wi_step_epoch, epoch + 1)
            backend.exit_late_layer_tail(sentinel, "fb")
            self.assertEqual(backend._sail_wi_step_epoch, epoch + 2)
            backend.prepare_forward_metadata_for_breakable_cuda_graph_replay(
                "cap", "fb"
            )
            self.assertEqual(backend._sail_wi_step_epoch, epoch + 3)
        self.assertEqual(seen["enter"], "fb")

    def test_metadata_transition_recopies_fixed_rows(self):
        # Same padded row count across a late-layer-tail switch must not reuse
        # the previous batch's SWA window.
        backend = _make_backend(max_packed_rows=64)
        backend._invalidate_sail_wi_step_cache()
        inp1 = _make_cpu_inputs(32, extra_bytes=288, extra_width=512)
        self._run_cpu_decode(backend, inp1, is_sail_platform=True)

        inp2 = _make_cpu_inputs(32, extra_bytes=288, extra_width=512)
        inp2["swa_page_indices"] = inp1["swa_page_indices"] + 555
        # Within the same step the cached rows are reused (by design).
        _, _, call_cached = self._run_cpu_decode(backend, inp2, is_sail_platform=True)
        self.assertTrue(
            torch.equal(call_cached["indices"][:32], inp1["swa_page_indices"])
        )

        # A tail switch invalidates the cache, so the new window is copied.
        with patch.object(
            DeepseekV4AttnBackend, "enter_late_layer_tail", lambda self, fb: None
        ):
            backend.enter_late_layer_tail("fb")
        _, _, call_recopy = self._run_cpu_decode(backend, inp2, is_sail_platform=True)
        self.assertTrue(
            torch.equal(call_recopy["indices"][:32], inp2["swa_page_indices"])
        )


if __name__ == "__main__":
    unittest.main()
