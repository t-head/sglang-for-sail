"""The PPU flash_mla wrapper must pass the V4.1 interleaved layouts through.

The PPU flash_mla wheel (2.1.0) follows the upstream API: it has no ``use_legacy``
switch and decodes the V4.1 rows (512 B E4M3 + 16 B ue8m0 per token, i.e. the
interleaved ``V41_NEW`` arrangement) natively. ``use_legacy=False`` therefore has
to reach the wheel instead of being rejected by the wrapper.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.hardware_backend.sail.attention import flash_mla as wrapper
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _fake_flash_mla(calls):
    def with_kvcache(*args, **kwargs):
        calls["kvcache"] = (args, kwargs)
        return torch.zeros(1), torch.zeros(1)

    def sparse_fwd(*args, **kwargs):
        calls["sparse"] = (args, kwargs)
        return torch.zeros(1), torch.zeros(1), torch.zeros(1)

    return SimpleNamespace(
        flash_mla_with_kvcache=with_kvcache, flash_mla_sparse_fwd=sparse_fwd
    )


class TestPpuFlashMlaWrapper(unittest.TestCase):
    def _call_prefill(self, kv, **kwargs):
        return wrapper.flash_mla_mega_prefill(
            q=torch.zeros((2, 64, 512), dtype=torch.bfloat16),
            kv=kv,
            indices=torch.zeros((2, 1, 128), dtype=torch.int32),
            positions=torch.arange(2, dtype=torch.int32),
            cos_sin_cache=torch.zeros((2, 64)),
            softmax_scale=512**-0.5,
            **kwargs,
        )

    def test_mega_prefill_default_preserves_bf16_and_old_signature(self):
        kv = torch.zeros((4, 1, 512), dtype=torch.bfloat16)
        with mock.patch.object(wrapper, "_load_mega") as load:
            self._call_prefill(kv)
        params = load.return_value.prefill.call_args.kwargs
        self.assertIs(params["kv"], kv)
        self.assertNotIn("use_fp8_compute", params)
        self.assertNotIn("use_legacy", params)

    def test_mega_prefill_native_fp8_accepts_both_gather_formats(self):
        kv = torch.randn((4, 1, 512), dtype=torch.bfloat16)
        raw = kv.to(torch.float8_e4m3fn)
        for pool in (kv, raw):
            with (
                self.subTest(dtype=pool.dtype),
                mock.patch.object(wrapper, "_load_mega") as load,
            ):
                mega = load.return_value
                mega.NATIVE_FP8_PREFILL = True
                result = self._call_prefill(pool, use_fp8_compute=True)
                self.assertIs(result, mega.prefill.return_value)
                params = mega.prefill.call_args.kwargs
                self.assertTrue(params["use_fp8_compute"])
                self.assertNotIn("use_legacy", params)
                self.assertEqual(params["kv"].dtype, torch.float8_e4m3fn)
                self.assertTrue(torch.equal(params["kv"].float(), raw.float()))
                if pool is raw:
                    self.assertIs(params["kv"], raw)
                self.assertEqual(params["indices"].shape, (2, 1, 128))
                self.assertEqual(params["num_per_channels"], 4096)

    def test_mega_prefill_rejects_missing_fp8_entry_point(self):
        with (
            mock.patch.object(wrapper, "_load_mega", return_value=SimpleNamespace()),
            self.assertRaisesRegex(RuntimeError, "Native FP8 prefill"),
        ):
            self._call_prefill(torch.zeros((4, 1, 512)), use_fp8_compute=True)

    def test_mega_prefill_backend_dispatch(self):
        from sglang.kernels.ops import attention
        from sglang.srt.layers.attention import deepseek_v4_mega_backend as backend

        state = object.__new__(backend.DeepseekV4MegaAttnBackend)
        state.is_dspark_draft = False
        state.is_dsv41 = True
        state.softmax_scale = 512**-0.5
        state._swa_interleaved = True
        state._native_fp8_prefill_logged = False
        kv = torch.zeros((4, 1, 512), dtype=torch.bfloat16)
        for enabled, sail, sm, supported, heads, width, expected in (
            (False, True, 89, True, 64, 640, False),
            (False, True, 89, False, 128, 2176, False),
            (True, False, 89, True, 64, 640, False),
            (True, True, 80, True, 64, 640, False),
            (True, True, 89, False, 64, 640, False),
            (True, True, 89, True, 8, 128, False),
            (True, True, 89, True, 64, 2177, False),
            (True, True, 89, True, 64, 640, True),
            (True, True, 89, True, 64, 128, True),
            (True, True, 89, True, 128, 2176, True),
        ):
            with (
                self.subTest(
                    enabled=enabled,
                    sail=sail,
                    sm=sm,
                    supported=supported,
                    heads=heads,
                    width=width,
                ),
                backend.envs.SGLANG_OPT_DSV41_MEGA_FP8.override(enabled),
                mock.patch.object(
                    backend,
                    "get_platform",
                    return_value=SimpleNamespace(is_sail=sail, device_sm=sm),
                ),
                mock.patch.object(attention, "flash_mla_interface", create=True) as api,
            ):
                api.supports_native_fp8_prefill.return_value = supported
                state._init_native_fp8()
                api.flash_mla_mega_prefill.return_value = (1, 2, 3, 4)
                indices = torch.zeros((2, 1, width), dtype=torch.int32)
                native_fp8 = (
                    backend.DeepseekV4MegaAttnBackend._can_use_native_fp8_prefill(
                        state, heads, width
                    )
                )
                result = backend.DeepseekV4MegaAttnBackend._forward_mega_prefill(
                    state,
                    q=torch.zeros((2, heads, 512), dtype=torch.bfloat16),
                    kv=kv,
                    indices=indices,
                    positions=torch.arange(2, dtype=torch.int32),
                    cos_sin_cache=torch.zeros((2, 64)),
                    attn_sink=torch.zeros(heads),
                    topk_length=torch.full((2,), width, dtype=torch.int32),
                    native_fp8=native_fp8,
                )
                self.assertEqual(result, (1, 2))
                call = api.flash_mla_mega_prefill.call_args
                self.assertIs(call.kwargs["use_fp8_compute"], expected)
                self.assertIs(call.args[1], kv)
                self.assertIs(call.args[2], indices)
                api.flash_mla_mega_decode.assert_not_called()

        state.is_dsv41 = False
        with (
            backend.envs.SGLANG_OPT_DSV41_MEGA_FP8.override(True),
            mock.patch.object(attention, "flash_mla_interface", create=True) as api,
        ):
            api.supports_native_fp8_decode.return_value = False
            with self.assertRaisesRegex(RuntimeError, "decode"):
                state._init_native_fp8()
            api.supports_native_fp8_decode.return_value = True
            state._init_native_fp8()
            self.assertFalse(
                backend.DeepseekV4MegaAttnBackend._can_use_native_fp8_prefill(
                    state, 64, 640
                )
            )

    def test_native_prefill_takes_precedence_over_paged_prefill(self):
        from sglang.srt.layers.attention.deepseek_v4_mega_backend import (
            DeepseekV4MegaAttnBackend,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode

        backend = object.__new__(DeepseekV4MegaAttnBackend)
        backend.token_to_kv_pool = SimpleNamespace(
            uniform_fp8=False, get_extra_key_bytes_per_token=lambda _: 288
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND, seq_lens_cpu=torch.tensor([65536])
        )
        args = dict(num_qo_tokens=128, layer_id=0, compress_ratio=1, num_heads=64)
        self.assertTrue(backend._mega_paged_prefill(batch, **args))
        backend.token_to_kv_pool.uniform_fp8 = True
        self.assertFalse(backend._mega_paged_prefill(batch, **args))

    def test_has_no_legacy_only_guard(self):
        self.assertFalse(hasattr(wrapper, "_require_legacy_kernels"))

    def test_kvcache_accepts_interleaved_layouts(self):
        calls = {}
        stub = SimpleNamespace(
            flash_mla_with_kvcache=_fake_flash_mla(calls).flash_mla_with_kvcache
        )
        with (
            mock.patch.object(wrapper, "_flashmla", stub),
            mock.patch.object(wrapper, "_import_error", None),
        ):
            out, lse = wrapper.flash_mla_with_kvcache(
                q=torch.zeros((1, 1, 2, 64), dtype=torch.float32),
                k_cache=torch.zeros((1, 1, 1, 64), dtype=torch.bfloat16),
                block_table=None,
                cache_seqlens=None,
                head_dim_v=512,
                tile_scheduler_metadata=object(),
                use_legacy=False,
            )
        self.assertIsNotNone(out)
        # The switch is wrapper-only: the wheel never sees it.
        self.assertNotIn("use_legacy", calls["kvcache"][1])

    def test_sparse_fwd_accepts_interleaved_layouts(self):
        calls = {}
        stub = SimpleNamespace(
            flash_mla_sparse_fwd=_fake_flash_mla(calls).flash_mla_sparse_fwd
        )
        with (
            mock.patch.object(wrapper, "_flashmla", stub),
            mock.patch.object(wrapper, "_import_error", None),
        ):
            wrapper.flash_mla_sparse_fwd(
                q=torch.zeros((1, 2, 64), dtype=torch.float32),
                kv=torch.zeros((1, 1, 64), dtype=torch.bfloat16),
                indices=torch.zeros((1, 1, 1), dtype=torch.int32),
                sm_scale=0.1,
                use_legacy=False,
            )
        self.assertNotIn("use_legacy", calls["sparse"][1])


class TestPpuFlashMlaKvFormatContract(CustomTestCase):
    """``kv_format`` is a framework-side hint the PPU wheel never sees.

    The realigned indexer/FlashMLA contracts made ``dsa_backend`` pass
    ``kv_format="V32_NO_ROPE"`` for every zero-rope model, and the wrapper's
    allow-list rejected it before any delegation happened - that rejection is
    what aborted serve startup.  These checks pin all three sides of the fixed
    contract without needing PPU hardware: the hint is accepted, it is never
    forwarded to the wheel, and an unknown layout still raises before
    delegation.  Narrowing the allow-list back makes
    ``test_v32_no_rope_is_accepted`` fail, so the suite can no longer pass with
    the guard that caused the failure.
    """

    _OMIT = object()  # sentinel: call without the kv_format keyword at all

    @staticmethod
    def _call(calls, kv_format=_OMIT):
        stub = SimpleNamespace(
            flash_mla_with_kvcache=_fake_flash_mla(calls).flash_mla_with_kvcache
        )
        kwargs = dict(
            q=torch.zeros((1, 1, 2, 64), dtype=torch.float32),
            k_cache=torch.zeros((1, 1, 1, 64), dtype=torch.bfloat16),
            block_table=None,
            cache_seqlens=None,
            head_dim_v=512,
            tile_scheduler_metadata=object(),
        )
        if kv_format is not TestPpuFlashMlaKvFormatContract._OMIT:
            kwargs["kv_format"] = kv_format
        with (
            mock.patch.object(wrapper, "_flashmla", stub),
            mock.patch.object(wrapper, "_import_error", None),
        ):
            return wrapper.flash_mla_with_kvcache(**kwargs)

    def test_v32_no_rope_is_accepted(self):
        calls = {}
        out, lse = self._call(calls, kv_format="V32_NO_ROPE")
        self.assertIsNotNone(out)
        self.assertIsNotNone(lse)
        self.assertIn("kvcache", calls)

    def test_v32_and_default_stay_accepted(self):
        # The two entries the wrapper already allowed must not regress while the
        # zero-rope hint was added next to them.
        for kv_format in (None, "V32"):
            with self.subTest(kv_format=kv_format):
                calls = {}
                self._call(calls, kv_format=kv_format)
                self.assertIn("kvcache", calls)

    def test_kv_format_is_never_forwarded_to_the_wheel(self):
        # The hint is dropped before delegation: the PPU wheel's interface has
        # no kv_format parameter at all, so forwarding it would raise TypeError
        # on real hardware.
        for kv_format in (None, "V32", "V32_NO_ROPE"):
            with self.subTest(kv_format=kv_format):
                calls = {}
                self._call(calls, kv_format=kv_format)
                _args, kwargs = calls["kvcache"]
                self.assertNotIn("kv_format", kwargs)

    def test_accepted_formats_delegate_identically(self):
        # Accepting the hint must not change the call the wheel receives.
        baseline = {}
        self._call(baseline)
        base_args, base_kwargs = baseline["kvcache"]
        for kv_format in ("V32", "V32_NO_ROPE"):
            with self.subTest(kv_format=kv_format):
                probe = {}
                self._call(probe, kv_format=kv_format)
                got_args, got_kwargs = probe["kvcache"]
                self.assertEqual(len(got_args), len(base_args))
                self.assertEqual(set(got_kwargs), set(base_kwargs))
                self.assertEqual(sorted(got_kwargs), sorted(base_kwargs))

    def test_unknown_format_raises_before_delegation(self):
        for kv_format in ("V4", "V41", "v32", "", "V32_NO_ROPE_V2"):
            with self.subTest(kv_format=kv_format):
                calls = {}
                with self.assertRaises(NotImplementedError):
                    self._call(calls, kv_format=kv_format)
                # Nothing may reach the wheel once the guard fires.
                self.assertNotIn("kvcache", calls)


if __name__ == "__main__":
    unittest.main()
