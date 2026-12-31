"""Unit and PPU SM89 kernel tests for SAIL flashmla_sparse_q8."""

from __future__ import annotations

import inspect
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.hardware_backend.sail.attention.flash_mla import (
    forward_sail_flashmla_sparse_q8_prefill,
    validate_sail_flashmla_sparse_q8,
)
from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
from sglang.srt.utils.device import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=60, suite="extra-test-1-gpu-ppu")


def _legacy_mega_api(ops, extension):
    # A missing keyword alone could also mean a mixed or broken installation.
    for op in (ops.prefill, ops.decode):
        params = inspect.signature(op).parameters
        if (
            not {"q", "num_per_channels", "topk_length"}.issubset(params)
            or "use_fp8_compute" in params
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        ):
            return False
    return not any(
        hasattr(extension, name)
        for name in (
            "fused_norm_rope_attn_rope_cast_fwd_fp8",
            "fused_norm_rope_attn_rope_cast_decode_fp8",
        )
    )


def _check_mega_q8_install(mla, *, required):
    if mla._import_error is not None:
        raise mla._import_error
    if not required and not hasattr(mla._flashmla, "fused_norm_rope_attn_rope_cast"):
        raise unittest.SkipTest("FlashMLA wheel lacks the fused module")
    try:
        mla.validate_sail_q8_mega("cuda", prefill=True, decode=True)
    except RuntimeError as exc:
        if required:
            raise
        # Before #169 some FP8 builds rejected BF16 on D576.
        if str(exc).endswith("Q norm disabled, and FP8 channel4096 output"):
            raise unittest.SkipTest("FlashMLA wheel predates #169") from exc
        if (
            isinstance(exc.__cause__, TypeError)
            and str(exc.__cause__)
            == "prefill() got an unexpected keyword argument 'use_fp8_compute'"
        ):
            import flash_mla_cuda

            if _legacy_mega_api(mla._load_mega(), flash_mla_cuda):
                raise unittest.SkipTest(
                    "Legacy FlashMLA without FP8 Mega. BF16 accuracy not tested."
                ) from exc
        raise


def _make_backend_stub(
    *,
    kv_lora_rank: int = 512,
    qk_rope_head_dim: int = 64,
    num_q_heads: int = 96,
    dsa_index_topk: int = 2048,
    dsa_index_kpool: int = 1,
    attn_dcp_size: int = 1,
    sail_prefill: bool = True,
    sail_decode: bool = True,
    device: str = "cuda",
) -> DeepseekSparseAttnBackend:
    b = DeepseekSparseAttnBackend.__new__(DeepseekSparseAttnBackend)
    b.kv_lora_rank = kv_lora_rank
    b.qk_rope_head_dim = qk_rope_head_dim
    b.kv_cache_dim = kv_lora_rank + qk_rope_head_dim
    b.num_q_heads = num_q_heads
    b.dsa_index_topk = dsa_index_topk
    b.dsa_index_kpool = dsa_index_kpool
    b.attn_dcp_size = attn_dcp_size
    b.dsa_shards_index_k = attn_dcp_size > 1
    b.dsa_kv_cache_store_fp8 = False
    b.dsa_prefill_impl = "flashmla_sparse_q8" if sail_prefill else "flashmla_sparse"
    b.dsa_decode_impl = "flashmla_sparse_q8" if sail_decode else "flashmla_kv"
    b.kv_cache_dtype = torch.float8_e4m3fn
    b._sail_q8_q_graph_buf = None
    b.device = device
    return b


class TestSAILFlashMLASparseQ8Validation(CustomTestCase):
    def test_mega_rejects_old_wv_output_before_serving(self):
        from sglang.srt.hardware_backend.sail.attention import flash_mla as mla

        with patch.object(mla, "_load_mega") as load:
            load.return_value.decode.return_value = (
                torch.empty(1, 8, 4096, dtype=torch.float8_e4m3fn),
                torch.ones(1, 8, 1),
                torch.empty(1, 64),
            )
            with self.assertRaisesRegex(RuntimeError, "decode startup.*BF16"):
                mla.validate_sail_q8_mega("cpu", prefill=False, decode=True)

    def test_mega_placeholder_growth(self):
        from sglang.srt.hardware_backend.sail.attention import flash_mla as mla

        cache = {}
        q = SimpleNamespace(device=torch.device("cpu"), is_cuda=True, shape=(3,))
        with (
            patch.object(mla, "get_buffer", return_value=cache),
            patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=False
            ) as capturing,
        ):
            old, angles = mla._post_rope_placeholders(q)
            q.shape = (4,)
            new, reused = mla._post_rope_placeholders(q)
            self.assertIs(angles, reused)
            self.assertEqual(new.numel(), 4)
            self.assertEqual(
                [p.data_ptr() for p in cache[q.device][0]],
                [old.data_ptr(), new.data_ptr()],
            )
            capturing.return_value = True
            q.shape = (16,)
            transient, _ = mla._post_rope_placeholders(q)
            self.assertEqual(transient.numel(), 16)
            q.shape = (3,)
            self.assertEqual(
                mla._post_rope_placeholders(q)[0].data_ptr(), new.data_ptr()
            )

    def test_mega_forward_extend_routes(self):
        from sglang.srt.model_executor.forward_mode import ForwardMode

        b = _make_backend_stub(num_q_heads=64, device="cpu")
        b._ppu_native_flat_fp8 = True
        b.use_fused_topk = True
        b.dsa_topk_backend = SimpleNamespace(is_sgl_kernel=lambda: True)
        b.hisparse_coordinator = None
        b.use_mha = False
        b.forward_metadata = SimpleNamespace(
            dsa_cache_seqlens_int32=torch.ones(3, dtype=torch.int32)
        )
        kv = torch.zeros(128, 1, 576, dtype=torch.float8_e4m3fn)
        b.token_to_kv_pool = SimpleNamespace(
            layer_router=SimpleNamespace(read=lambda _: SimpleNamespace(key=lambda: kv))
        )
        q = torch.zeros(3, 64, 576, dtype=torch.bfloat16)
        ids = torch.zeros(3, 2048, dtype=torch.int32)
        layer = SimpleNamespace(
            layer_id=0,
            is_cross_attention=False,
            tp_q_head_num=64,
            head_dim=576,
            v_head_dim=512,
            scaling=0.0625,
        )
        outputs = {k: object() for k in (None, "prefill", "decode")}
        with patch.object(
            b,
            "_forward_ppu_native_q8",
            side_effect=lambda **kw: outputs[kw["mega_phase"]],
        ) as run:
            for enabled in (False, True):
                b._sail_q8_mega = enabled
                for mode, phase in (
                    (ForwardMode.EXTEND, "prefill"),
                    (ForwardMode.TARGET_VERIFY, "decode"),
                    (ForwardMode.DRAFT_EXTEND_V2, None),
                ):
                    batch = SimpleNamespace(
                        forward_mode=mode, extend_prefix_lens_cpu=[0]
                    )
                    result = b.forward_extend(
                        q, None, None, layer, batch, topk_indices=ids
                    )
                    self.assertIs(result, outputs[phase if enabled else None])
                    self.assertEqual(
                        run.call_args.kwargs["reuse_buffers"],
                        mode != ForwardMode.EXTEND,
                    )

    def test_native_q8_mega_startup_and_dispatch(self):
        from sglang.kernels.ops import attention as ops
        from sglang.srt.hardware_backend.sail.attention import flash_mla as mla

        b = _make_backend_stub(num_q_heads=64, device="cpu")
        b._ppu_q8_topk_capacity = 2176
        b._ppu_q8_max_num_tokens = 0
        b._ppu_q8_buffers_eager = {}
        b.physical_page_size = 64
        cfg = SimpleNamespace(architectures=["GlmMoeDsaForCausalLM"])
        self.assertFalse(b._sail_q8_mega)
        with (
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=SimpleNamespace(multi_processor_count=39),
            ),
            patch.object(mla, "validate_sail_q8_mega") as validate,
        ):
            from sglang.srt.environ import envs

            target = SimpleNamespace(is_draft_worker=False)
            with envs.SGLANG_SAIL_Q8_MEGA.override(False):
                b._configure_sail_q8_mega(cfg, target)
                self.assertFalse(b._sail_q8_mega)
            with envs.SGLANG_SAIL_Q8_MEGA.override(True):
                b._configure_sail_q8_mega(cfg, SimpleNamespace(is_draft_worker=True))
                self.assertFalse(b._sail_q8_mega)
                validate.assert_not_called()
                b._configure_sail_q8_mega(cfg, target)
            validate.assert_called_once_with("cpu", prefill=True, decode=True)
            self.assertTrue(b._sail_q8_mega)

        q = torch.zeros(3, 64, 576, dtype=torch.bfloat16)
        kv = torch.zeros(128, 1, 576, dtype=torch.float8_e4m3fn)
        idx = torch.zeros(3, 2048, dtype=torch.int32)
        lengths = torch.tensor([1, 2, 3], dtype=torch.int32)
        out = torch.zeros(3, 64, 512, dtype=torch.bfloat16)
        args = {
            "q_nope": q[..., :512],
            "q_rope": q[..., 512:],
            "kv_cache": kv,
            "page_table_1": idx,
            "sm_scale": 0.0625,
            "v_head_dim": 512,
            "topk_length": lengths,
        }
        with (
            patch(
                "sglang.srt.layers.attention.dsa_backend.concat_and_cast_q_fp8_pad"
            ) as cast,
            patch(
                "sglang.srt.layers.attention.dsa_backend.concat_and_cast_q_fp8_heads"
            ) as heads_cast,
            patch.object(mla, "_load_mega") as load,
            patch.object(
                ops, "flash_mla_sparse_quantized_decode_fwd", return_value=out
            ) as dec,
            patch.object(
                ops, "flash_mla_sparse_quantized_fwd", return_value=out
            ) as pre,
        ):
            mega = load.return_value
            mega.prefill.return_value = (out, None, None, None)
            mega.decode.return_value = (out, None, None)
            run = b._forward_ppu_native_q8
            run(**args)
            run(**args, reuse_buffers=True)
            run(
                **args,
                reuse_buffers=True,
                mega_phase="decode",
                attn_sink=torch.zeros(64),
            )
            run(
                **dict(args, page_table_1=idx[:, :1984].contiguous()),
                mega_phase="prefill",
            )
            run(**dict(args, kv_cache=kv[:65]), reuse_buffers=True, mega_phase="decode")
            self.assertEqual(pre.call_count, 2)
            self.assertEqual(dec.call_count, 3)
            load.assert_not_called()
            self.assertIs(run(**args, mega_phase="prefill"), out)
            self.assertIs(run(**args, reuse_buffers=True, mega_phase="decode"), out)
            self.assertEqual(
                mega.prefill.call_args.kwargs["indices"].shape, (3, 1, 2048)
            )
            kw = mega.decode.call_args.kwargs
            heads_cast.assert_not_called()
            self.assertEqual(kw["q"].data_ptr(), cast.call_args.args[0].data_ptr())
            self.assertEqual(kw["q"].dtype, torch.float8_e4m3fn)
            self.assertEqual(kw["k_cache"].shape, (2, 64, 1, 576))
            self.assertEqual(kw["num_per_channels"], 0)
            self.assertTrue(torch.equal(kw["topk_length"], lengths))
            mega.decode.return_value = (out, torch.ones(1), None)
            with self.assertRaisesRegex(RuntimeError, "head-major BF16"):
                run(**args, reuse_buffers=True, mega_phase="decode")

    def test_validate_sail_q8_rules(self):
        fake_fm = SimpleNamespace(
            flash_mla_sparse_quantized_fwd=lambda *a, **kw: None,
            flash_mla_sparse_quantized_decode_fwd=lambda *a, **kw: None,
            QuantizedAttentionConfig=lambda *a, **kw: None,
        )
        with (
            patch(
                "sglang.srt.hardware_backend.sail.attention.flash_mla._import_error",
                None,
            ),
            patch(
                "sglang.srt.hardware_backend.sail.attention.flash_mla._flashmla",
                fake_fm,
            ),
        ):
            # Valid Tier 1: BF16 KV + q8 prefill + flashmla_kv decode
            validate_sail_flashmla_sparse_q8(
                prefill_impl="flashmla_sparse_q8",
                decode_impl="flashmla_kv",
                kv_cache_dtype=torch.bfloat16,
                kv_cache_store_fp8=False,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                device_capability=(8, 9),
            )
            # Valid Tier 1+2: raw FP8 KV + q8 prefill + q8 decode (576 & 512)
            for rope_dim in (0, 64):
                validate_sail_flashmla_sparse_q8(
                    prefill_impl="flashmla_sparse_q8",
                    decode_impl="flashmla_sparse_q8",
                    kv_cache_dtype=torch.float8_e4m3fn,
                    kv_cache_store_fp8=False,
                    kv_lora_rank=512,
                    qk_rope_head_dim=rope_dim,
                    device_capability=(8, 9),
                )
            # Invalid: q8 decode with BF16 KV must fail fast
            with self.assertRaises(ValueError):
                validate_sail_flashmla_sparse_q8(
                    prefill_impl="flashmla_sparse_q8",
                    decode_impl="flashmla_sparse_q8",
                    kv_cache_dtype=torch.bfloat16,
                    kv_cache_store_fp8=False,
                    kv_lora_rank=512,
                    qk_rope_head_dim=64,
                    device_capability=(8, 9),
                )
            # Invalid: q8 decode with packed V32 FP8 KV must fail fast
            with self.assertRaises(ValueError):
                validate_sail_flashmla_sparse_q8(
                    prefill_impl="flashmla_sparse_q8",
                    decode_impl="flashmla_sparse_q8",
                    kv_cache_dtype=torch.float8_e4m3fn,
                    kv_cache_store_fp8=True,
                    kv_lora_rank=512,
                    qk_rope_head_dim=64,
                    device_capability=(8, 9),
                )
            # Invalid: non-SM89
            with self.assertRaises(ValueError):
                validate_sail_flashmla_sparse_q8(
                    prefill_impl="flashmla_sparse_q8",
                    decode_impl="flashmla_kv",
                    kv_cache_dtype=torch.bfloat16,
                    kv_cache_store_fp8=False,
                    kv_lora_rank=512,
                    qk_rope_head_dim=64,
                    device_capability=(8, 0),
                )
            # Invalid: replicated-index DCP (non-Kimi DSA)
            with self.assertRaises(ValueError):
                validate_sail_flashmla_sparse_q8(
                    prefill_impl="flashmla_sparse_q8",
                    decode_impl="flashmla_sparse_q8",
                    kv_cache_dtype=torch.float8_e4m3fn,
                    kv_cache_store_fp8=False,
                    kv_lora_rank=512,
                    qk_rope_head_dim=64,
                    device_capability=(8, 9),
                    replicated_dcp=True,
                )
            # Invalid: pooled-index decode or topk > 2048
            for bad_kpool, bad_topk in ((4, 2048), (1, 2112), (1, 2050)):
                with self.assertRaises(ValueError):
                    validate_sail_flashmla_sparse_q8(
                        prefill_impl="flashmla_sparse_q8",
                        decode_impl="flashmla_sparse_q8",
                        kv_cache_dtype=torch.float8_e4m3fn,
                        kv_cache_store_fp8=False,
                        kv_lora_rank=512,
                        qk_rope_head_dim=64,
                        device_capability=(8, 9),
                        dsa_index_kpool=bad_kpool,
                        dsa_index_topk=bad_topk,
                    )

    @unittest.skipUnless(is_sail(), "Requires SAIL import-time Kimi-K3.1 allow-list")
    def test_kimi_k31_dsa_backends_allows_q8_on_sail(self):
        from sglang.srt.arg_groups import overrides

        self.assertIn("flashmla_sparse_q8", overrides._KIMI_K31_DSA_BACKENDS)
        for prefill, decode in (
            ("flashmla_sparse_q8", "flashmla_kv"),
            ("flashmla_sparse_q8", "flashmla_sparse_q8"),
        ):
            view = SimpleNamespace(
                enable_hisparse=False,
                dsa_prefill_backend=prefill,
                dsa_decode_backend=decode,
            )
            self.assertEqual(overrides._kimi_k31_dsa_backends(view), {})

    def test_get_topk_transform_method_uses_paged_for_sail_raw_fp8_prefill(self):
        from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
        from sglang.srt.model_executor.forward_mode import ForwardMode

        with patch("sglang.srt.layers.attention.dsa_backend._is_sail", True):
            b_paged = _make_backend_stub(
                attn_dcp_size=1, sail_prefill=True, sail_decode=True
            )
            b_paged.kv_cache_dtype = torch.float8_e4m3fn
            self.assertEqual(
                b_paged.get_topk_transform_method(ForwardMode.EXTEND),
                TopkTransformMethod.PAGED,
            )

            b_dcp = _make_backend_stub(
                attn_dcp_size=8, sail_prefill=True, sail_decode=True
            )
            b_dcp.kv_cache_dtype = torch.float8_e4m3fn
            self.assertEqual(
                b_dcp.get_topk_transform_method(ForwardMode.EXTEND),
                TopkTransformMethod.RAGGED,
            )

            b_bf16 = _make_backend_stub(
                attn_dcp_size=1, sail_prefill=True, sail_decode=False
            )
            b_bf16.kv_cache_dtype = torch.bfloat16
            self.assertEqual(
                b_bf16.get_topk_transform_method(ForwardMode.EXTEND),
                TopkTransformMethod.RAGGED,
            )

        with patch("sglang.srt.layers.attention.dsa_backend._is_sail", False):
            b_sm90 = _make_backend_stub(
                attn_dcp_size=1, sail_prefill=True, sail_decode=False
            )
            b_sm90.kv_cache_dtype = torch.float8_e4m3fn
            self.assertEqual(
                b_sm90.get_topk_transform_method(ForwardMode.EXTEND),
                TopkTransformMethod.RAGGED,
            )

    def test_is_mla_dcp_lse_base_on_e_for_sail_q8(self):
        from sglang.srt.layers.dcp.layout import is_mla_dcp_lse_base_on_e
        from sglang.srt.runtime_context import get_context, override_platform

        with (
            override_platform(is_sail=True),
            patch(
                "sglang.srt.layers.dcp.layout.dsa_shards_index_k",
                return_value=True,
            ),
            get_context().override_server_args(
                dsa_decode_backend="flashmla_sparse_q8",
            ),
        ):
            self.assertFalse(is_mla_dcp_lse_base_on_e("dsa"))

    def test_overrides_and_kv_dim_for_sail_q8(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.platform_hook import (
            _sail_flashmla_fp8_kv_cache_fallback,
        )
        from sglang.srt.mem_cache.kv_cache_configurator import (
            calculate_mla_kv_cache_dim,
        )
        from sglang.srt.runtime_context import get_context, override_platform

        # Q8/Q8 keeps fp8_e4m3 when no shared-pool flashmla draft reads the target
        # FP8 KV pool; shared-pool draft flashmla and unsupported mixed pairs fall
        # back to auto (while packed-FP8 q8 prefill + flashmla_kv decode with 64-wide
        # RoPE remains exempt without shared-pool draft flashmla).
        for prefill, decode, draft_backend, expected in (
            ("flashmla_sparse_q8", "flashmla_sparse_q8", None, {}),
            (
                "flashmla_sparse_q8",
                "flashmla_sparse_q8",
                "flashmla",
                {"kv_cache_dtype": "auto"},
            ),
            ("flashmla_sparse_q8", "flashmla_kv", None, {}),
            (
                "flashmla_sparse_q8",
                "flashmla_kv",
                "flashmla",
                {"kv_cache_dtype": "auto"},
            ),
            ("flashmla_sparse", "flashmla_sparse_q8", None, {"kv_cache_dtype": "auto"}),
        ):
            view = ResolvedView(
                SimpleNamespace(
                    _model_config=SimpleNamespace(
                        hf_config=SimpleNamespace(qk_rope_head_dim=64)
                    ),
                    kv_cache_dtype="fp8_e4m3",
                    attention_backend="dsa",
                    prefill_attention_backend=None,
                    decode_attention_backend=None,
                    speculative_draft_attention_backend=draft_backend,
                    dsa_prefill_backend=prefill,
                    dsa_decode_backend=decode,
                )
            )
            with override_platform(is_sail=True, device_sm=89):
                self.assertEqual(_sail_flashmla_fp8_kv_cache_fallback(view), expected)

        # calculate_mla_kv_cache_dim returns raw 576 / 512 for SAIL SM89 q8+q8
        for rope_dim in (0, 64):
            model_cfg = SimpleNamespace(
                hf_config=SimpleNamespace(index_topk=2048),
                kv_lora_rank=512,
                qk_rope_head_dim=rope_dim,
            )
            with (
                patch(
                    "sglang.srt.mem_cache.kv_cache_configurator.is_deepseek_dsa",
                    return_value=True,
                ),
                patch(
                    "sglang.srt.mem_cache.kv_cache_configurator.current_platform.is_sail",
                    return_value=True,
                ),
                override_platform(device_sm=89),
                get_context().override_server_args(
                    dsa_prefill_backend="flashmla_sparse_q8",
                    dsa_decode_backend="flashmla_sparse_q8",
                ),
            ):
                dim = calculate_mla_kv_cache_dim(
                    model_config=model_cfg, kv_cache_dtype=torch.float8_e4m3fn
                )
                self.assertEqual(dim, 512 + rope_dim)

    def test_decode_graph_buf_shape_guard_and_short_seqlens(self):
        from sglang.srt.hardware_backend.sail.attention.flash_mla import (
            forward_sail_flashmla_sparse_q8_decode,
        )

        # Copilot #3: mismatched head count (e.g. NextN local heads) must bypass graph buf
        q_local = torch.randn((2, 12, 576), dtype=torch.bfloat16)
        kv_fp8 = torch.zeros((64, 1, 576), dtype=torch.float8_e4m3fn)
        idx = torch.zeros((2, 64), dtype=torch.int32)
        graph_buf = torch.empty((4, 96, 576), dtype=torch.float8_e4m3fn)
        captured = {}

        def _fake_decode(q, kv, indices, sm_scale, d_v, attn_sink, topk_length):
            captured["q_shape"] = tuple(q.shape)
            captured["topk_length"] = topk_length
            return torch.zeros(
                (q.shape[0], q.shape[1], d_v), dtype=torch.bfloat16
            ), torch.zeros((q.shape[0], q.shape[1]), dtype=torch.float32)

        with patch(
            "sglang.srt.hardware_backend.sail.attention.flash_mla.flash_mla_sparse_quantized_decode_fwd",
            side_effect=_fake_decode,
        ):
            forward_sail_flashmla_sparse_q8_decode(
                q_all=q_local,
                kv_cache=kv_fp8,
                page_table_1=idx,
                kv_dim=576,
                sm_scale=0.1,
                v_head_dim=512,
                q_graph_buf=graph_buf,
            )
            self.assertEqual(captured["q_shape"], (2, 12, 576))

            # Copilot #12: seqlens shorter than rows falls back to None
            b = _make_backend_stub(num_q_heads=12, device="cpu")
            b._forward_sail_flashmla_sparse_q8_decode(
                q_all=q_local,
                kv_cache=kv_fp8,
                page_table_1=idx,
                sm_scale=0.1,
                v_head_dim=512,
                metadata=SimpleNamespace(
                    dsa_cache_seqlens_int32=torch.tensor([64], dtype=torch.int32)
                ),
                dcp_partial=False,
            )
            self.assertIsNone(captured["topk_length"])


@unittest.skipUnless(
    is_sail()
    and torch.cuda.is_available()
    and torch.cuda.get_device_capability() == (8, 9),
    "Requires SAIL PPU SM89",
)
class TestSAILFlashMLASparseQ8Execution(CustomTestCase):
    def test_q8_cast_replay_and_buffer_capacity(self):
        """A captured 6-row query must survive an oversized eager conversion."""
        from sglang.kernels.ops import attention as ops
        from sglang.srt.layers.attention import dsa_backend as dsa

        b = _make_backend_stub(num_q_heads=64)
        b._ppu_q8_topk_capacity = 2048
        b._ppu_q8_max_num_tokens = 6
        b._ppu_q8_buffers = {}
        self.assertFalse(b._sail_q8_fuse_io)
        kv = torch.empty(64, 1, 576, dtype=torch.float8_e4m3fn, device="cuda")
        ids = torch.zeros(97, 2048, dtype=torch.int32, device="cuda")
        x = torch.randn(64, 97, 592, dtype=torch.bfloat16, device="cuda")
        q = x.transpose(0, 1)

        def convert(n):
            b._forward_ppu_native_q8(
                q[:n, :, :512],
                q[:n, :, -64:],
                kv,
                ids[:n],
                0.0625,
                512,
                None,
                reuse_buffers=True,
            )
            return attention.call_args.kwargs["q"]

        def check(actual):
            rows = q[: actual.shape[0]]
            expected = torch.cat((rows[..., :512], rows[..., -64:]), -1).to(kv.dtype)
            self.assertTrue(
                torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
            )

        # Only the consumer is mocked. Both query kernels write real device buffers.
        with (
            patch.object(
                ops,
                "flash_mla_sparse_quantized_decode_fwd",
                side_effect=lambda **kw: kw["q"],
            ) as attention,
            patch.object(
                dsa,
                "concat_and_cast_q_fp8_heads",
                wraps=dsa.concat_and_cast_q_fp8_heads,
            ) as fast,
        ):
            check(convert(6))
            fast.assert_not_called()
            b._sail_q8_fuse_io = True
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                warm = convert(6)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    out = convert(6)
                self.assertEqual(warm.data_ptr(), out.data_ptr())
                for n in (96, 97):
                    fast.reset_mock()
                    overflow = convert(n)
                    self.assertNotEqual(overflow.data_ptr(), out.data_ptr())
                    self.assertEqual(fast.called, n == 96)
                    check(overflow)
                    x.normal_()
                    graph.replay()
                    check(out)
            torch.cuda.current_stream().wait_stream(stream)

    def test_q8_long_kv_write_replay(self):
        from sglang.srt.environ import envs
        from sglang.srt.mem_cache import memory_pool as mp
        from sglang.srt.runtime_context import get_parallel

        layer = SimpleNamespace(layer_id=0)
        with get_parallel().override(
            attn_dcp_size=1, attn_dcp_rank=0, dcp_enabled=False
        ):
            pools = []
            for enabled in (False, True):
                with envs.SGLANG_SAIL_Q8_FUSE_IO.override(enabled):
                    pools.append(
                        mp.DSATokenToKVPool(
                            size=4096,
                            page_size=64,
                            dtype=torch.float8_e4m3fn,
                            kv_lora_rank=512,
                            qk_rope_head_dim=64,
                            layer_num=1,
                            device="cuda",
                            enable_memory_saver=False,
                            index_head_dim=128,
                            kv_cache_dim=576,
                        )
                    )
            buffers = [p.get_key_buffer(0).view(torch.uint8) for p in pools]
            for rows in (3903, 3904):
                with self.subTest(rows=rows):
                    x = torch.randn(rows, 1, 592, device="cuda", dtype=torch.bfloat16)
                    loc = torch.arange(rows, device="cuda")
                    args = (layer, loc, x[..., :512], x[..., -64:])
                    for pool in pools:
                        pool.set_mla_kv_buffer(*args)
                    g = torch.cuda.CUDAGraph()
                    with patch.object(
                        mp,
                        "set_mla_kv_buffer_cast_triton",
                        wraps=mp.set_mla_kv_buffer_cast_triton,
                    ) as cast:
                        with torch.cuda.graph(g):
                            for pool in pools:
                                pool.set_mla_kv_buffer(*args)
                        self.assertEqual(cast.call_count, int(rows == 3904))
                    for shift in (0, 49):
                        x.normal_()
                        loc.copy_(
                            (torch.arange(rows, device="cuda") * 67 + shift) % 4096
                        )
                        loc[0] = 0
                        for buf in buffers:
                            buf.fill_(0x35)
                        g.replay()
                        self.assertTrue(torch.equal(*buffers))
                        self.assertTrue((buffers[1][0] == 0x35).all().item())
                        self.assertTrue((buffers[1][loc[1]] != 0x35).any().item())

    def test_mega_q8_bf16_against_fp64(self):
        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.sail.attention import flash_mla as mla

        if (
            torch.cuda.get_device_properties(
                torch.cuda.current_device()
            ).multi_processor_count
            != 39
        ):
            self.skipTest("Requires SM89 with 39 SMs")
        _check_mega_q8_install(mla, required=envs.SGLANG_SAIL_Q8_MEGA.get())
        torch.manual_seed(42)
        q = torch.randn(6, 64, 576, device="cuda", dtype=torch.bfloat16)
        kv = torch.randn(4096, 1, 576, device="cuda", dtype=q.dtype).to(
            torch.float8_e4m3fn
        )
        ids = torch.randint(4096, (6, 2048), device="cuda", dtype=torch.int32)
        ids[1].fill_(-1)
        ids[:, 7::32] = -1
        lengths = torch.full((6,), 2048, device="cuda", dtype=torch.int32)
        b = _make_backend_stub(num_q_heads=64)
        b._ppu_q8_topk_capacity = 2048
        b._ppu_q8_max_num_tokens = 6
        b._ppu_q8_buffers = {}
        args = {
            "q_nope": q[..., :512],
            "q_rope": q[..., 512:],
            "kv_cache": kv,
            "page_table_1": ids,
            "v_head_dim": 512,
            "sm_scale": 0.0625,
            "topk_length": lengths,
        }

        def run():
            return (
                b._forward_ppu_native_q8(**args, mega_phase="prefill"),
                b._forward_ppu_native_q8(
                    **args, mega_phase="decode", reuse_buffers=True
                ),
            )

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = run()
        q64 = q.to(kv.dtype).float().cpu().double()
        kv64 = kv[:, 0].float().cpu().double()
        ids_cpu = ids.cpu()
        for sizes in ([0, 2048, 1, 64, 65, 2048], [2048, 63, 0, 129, 2047, 1]):
            lengths.copy_(lengths.new_tensor(sizes))
            graph.replay()
            for out in outputs:
                self.assertEqual(out.shape, (6, 64, 512))
                self.assertEqual(out.dtype, torch.bfloat16)
                self.assertTrue(out.is_contiguous())
                self.assertTrue(torch.isfinite(out).all())
            for i, size in enumerate(sizes):
                row = ids_cpu[i, :size]
                keys = kv64[row[row >= 0].long()]
                if not keys.numel():
                    for out in outputs:
                        self.assertEqual(out[i].count_nonzero().item(), 0)
                    continue
                scores = (q64[i] @ keys.T) * args["sm_scale"]
                ref = scores.softmax(-1) @ keys[:, :512]
                for out in outputs:
                    err = (out[i].cpu().double() - ref).norm() / ref.norm()
                    self.assertLess(err.item(), 0.04)

    def test_prefill_bf16_and_raw_fp8_kv_tp8_and_cp8(self):
        import flash_mla

        torch.manual_seed(123)
        device = "cuda"
        for s_q, heads, rope_dim, topk in (
            (128, 12, 64, 256),  # TP8 Kimi-K3.1
            (128, 96, 64, 512),  # CP8 Kimi-K3.1
            (64, 16, 0, 256),  # NoPE 512
        ):
            dim = 512 + rope_dim
            s_kv = 1024
            sm_scale = dim**-0.5
            q = (
                torch.randn((s_q, heads, dim), dtype=torch.bfloat16, device=device)
                * 0.5
            )
            kv_bf16 = (
                torch.randn((s_kv, 1, dim), dtype=torch.bfloat16, device=device) * 0.5
            )
            kv_fp8 = kv_bf16.to(torch.float8_e4m3fn)
            idx = torch.randint(0, s_kv, (s_q, topk), dtype=torch.int32, device=device)
            tlen = torch.full((s_q,), topk, dtype=torch.int32, device=device)

            ref, _, _ = flash_mla.flash_mla_sparse_fwd(
                q, kv_bf16, idx.unsqueeze(1), sm_scale, d_v=512, topk_length=tlen
            )
            backend = _make_backend_stub(
                qk_rope_head_dim=rope_dim, num_q_heads=heads, dsa_index_topk=topk
            )
            for label, kv in (("bf16", kv_bf16), ("raw_fp8", kv_fp8)):
                out = forward_sail_flashmla_sparse_q8_prefill(
                    q_all=q,
                    kv_cache=kv,
                    page_table_1=idx,
                    kv_dim=backend.kv_lora_rank + backend.qk_rope_head_dim,
                    sm_scale=sm_scale,
                    v_head_dim=512,
                    topk_length=tlen,
                )
                self.assertEqual(out.shape, (s_q, heads, 512))
                self.assertEqual(out.dtype, torch.bfloat16)
                cos = torch.nn.functional.cosine_similarity(
                    out.float().flatten(), ref.float().flatten(), dim=0
                ).item()
                self.assertGreater(
                    cos, 0.995, f"Low cos={cos} for {label} ({s_q},{heads},{dim})"
                )

    def test_decode_dcp8_lse_merge_and_zero_row_and_cuda_graph(self):
        import flash_mla

        torch.manual_seed(456)
        device = "cuda"
        rows, heads, dim = 24, 96, 576
        sm_scale = dim**-0.5
        world = 8
        local_s_kv = 512
        total_s_kv = local_s_kv * world
        topk = 256

        q = torch.randn((rows, heads, dim), dtype=torch.bfloat16, device=device) * 0.5
        kv_bf16 = (
            torch.randn((total_s_kv, 1, dim), dtype=torch.bfloat16, device=device) * 0.5
        )
        kv_fp8 = kv_bf16.to(torch.float8_e4m3fn)

        # Global slots; force row 0 to have 0 keys on rank 0 to test empty local row
        global_idx = torch.randint(
            0, total_s_kv, (rows, topk), dtype=torch.int32, device=device
        )
        # Ensure row 0 only references slots with slot % world != 0
        row0 = global_idx[0]
        row0 = torch.where(row0 % world == 0, (row0 + 1) % total_s_kv, row0)
        global_idx[0] = row0

        # Reference on full BF16 KV
        ref_o, _, _ = flash_mla.flash_mla_sparse_fwd(
            q,
            kv_bf16,
            global_idx.unsqueeze(1),
            sm_scale,
            d_v=512,
            topk_length=torch.full((rows,), topk, dtype=torch.int32, device=device),
        )

        # Simulate 8 DCP ranks using _forward_sail_flashmla_sparse_q8_decode (dcp_partial=True)
        partials_o = []
        partials_lse = []
        meta = SimpleNamespace(dsa_cache_seqlens_int32=None)
        for rank in range(world):
            # Rank owns slots where global_slot % world == rank -> local slot = global_slot // world
            local_kv = kv_fp8[rank::world].contiguous()
            backend = _make_backend_stub(
                qk_rope_head_dim=64,
                num_q_heads=heads,
                dsa_index_topk=topk,
                attn_dcp_size=world,
            )
            backend._sail_q8_q_graph_buf = torch.empty(
                (rows, heads, dim), dtype=torch.float8_e4m3fn, device=device
            )

            # Build rank-local compacted slots & counts (mirrors dcp_localize_compact)
            mask = global_idx % world == rank
            local_slots = torch.full((rows, topk), -1, dtype=torch.int32, device=device)
            counts = torch.zeros((rows,), dtype=torch.int32, device=device)
            for r in range(rows):
                sel = global_idx[r][mask[r]] // world
                counts[r] = sel.numel()
                if sel.numel() > 0:
                    local_slots[r, : sel.numel()] = sel

            o_r, lse_r = backend._forward_sail_flashmla_sparse_q8_decode(
                q_all=q,
                kv_cache=local_kv,
                page_table_1=local_slots,
                sm_scale=sm_scale,
                v_head_dim=512,
                metadata=SimpleNamespace(
                    dsa_cache_seqlens_int32=None, dcp_topk_length=counts
                ),
                dcp_partial=True,
            )
            if rank == 0:
                # Row 0 has 0 local keys -> out=0, lse=-inf
                self.assertEqual(o_r[0].abs().max().item(), 0.0)
                self.assertTrue(torch.isneginf(lse_r[0]).all().item())
            partials_o.append(o_r.float())
            partials_lse.append(lse_r.float())

        # Base-2 LSE combine across the 8 DCP ranks (matching is_lse_base_on_e=False)
        lses = torch.stack(partials_lse, dim=0)  # [W, rows, heads]
        outs = torch.stack(partials_o, dim=0)  # [W, rows, heads, 512]
        lse_max = lses.max(dim=0, keepdim=True).values
        weights = torch.exp2(lses - lse_max)
        weights = torch.where(
            torch.isfinite(weights), weights, torch.zeros_like(weights)
        )
        merged = (outs * weights.unsqueeze(-1)).sum(dim=0) / weights.sum(
            dim=0
        ).unsqueeze(-1)

        cos = torch.nn.functional.cosine_similarity(
            merged.flatten(), ref_o.float().flatten(), dim=0
        ).item()
        self.assertGreater(cos, 0.995, f"DCP8 base-2 LSE merge cos={cos}")

        # CUDA Graph capture & multi-replay test (non-DCP, standard 64-aligned topk)
        backend_cg = _make_backend_stub(
            qk_rope_head_dim=64,
            num_q_heads=heads,
            dsa_index_topk=256,
            dsa_index_kpool=1,
            attn_dcp_size=1,
        )
        backend_cg._sail_q8_q_graph_buf = torch.empty(
            (rows, heads, dim), dtype=torch.float8_e4m3fn, device=device
        )
        q_in = q.clone()
        idx_in = torch.randint(
            0, total_s_kv, (rows, 256), dtype=torch.int32, device=device
        )
        # Warmup outside graph
        eager_out = backend_cg._forward_sail_flashmla_sparse_q8_decode(
            q_all=q_in,
            kv_cache=kv_fp8,
            page_table_1=idx_in,
            sm_scale=sm_scale,
            v_head_dim=512,
            metadata=meta,
            dcp_partial=False,
        )
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cg_out = backend_cg._forward_sail_flashmla_sparse_q8_decode(
                q_all=q_in,
                kv_cache=kv_fp8,
                page_table_1=idx_in,
                sm_scale=sm_scale,
                v_head_dim=512,
                metadata=meta,
                dcp_partial=False,
            )
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(cg_out, eager_out))

        # Replay with updated inputs
        q_in.mul_(0.7)
        g.replay()
        torch.cuda.synchronize()
        eager_out2 = backend_cg._forward_sail_flashmla_sparse_q8_decode(
            q_all=q_in,
            kv_cache=kv_fp8,
            page_table_1=idx_in,
            sm_scale=sm_scale,
            v_head_dim=512,
            metadata=meta,
            dcp_partial=False,
        )
        self.assertTrue(torch.equal(cg_out, eager_out2))

    def test_dsa_kv_pool_raw_fp8_write_and_dcp_lse_combine_triton(self):
        from sglang.kernels.ops.attention.dcp_kernels import dcp_lse_combine_triton
        from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
        from sglang.srt.runtime_context import get_parallel

        device = "cuda"
        world = 8
        total_tokens = 256
        heads = 96
        rows = 4
        topk = 128
        sm_scale = 1.0 / math.sqrt(576)

        k_nope = (
            torch.randn((total_tokens, 1, 512), dtype=torch.bfloat16, device=device)
            * 0.5
        )
        k_rope = (
            torch.randn((total_tokens, 1, 64), dtype=torch.bfloat16, device=device)
            * 0.5
        )
        q = torch.randn((rows, heads, 576), dtype=torch.bfloat16, device=device) * 0.5

        # Write slots 64..64+total_tokens-1 across 8 DCP ranks (skipping reserved slot 0)
        slot_offset = 64 * world
        global_locs = torch.arange(
            slot_offset, slot_offset + total_tokens, dtype=torch.int64, device=device
        )
        # Global top-k indices in [slot_offset, slot_offset + total_tokens)
        global_idx = (
            torch.arange(topk, dtype=torch.int32, device=device)
            .unsqueeze(0)
            .expand(rows, topk)
            .contiguous()
            + slot_offset
        )

        # Reference on full raw-FP8 KV
        kv_full = torch.cat([k_nope, k_rope], dim=-1).to(torch.float8_e4m3fn)
        ref_backend = _make_backend_stub(
            qk_rope_head_dim=64, num_q_heads=heads, dsa_index_topk=topk, attn_dcp_size=1
        )
        ref_o = ref_backend._forward_sail_flashmla_sparse_q8_decode(
            q_all=q,
            kv_cache=kv_full,
            page_table_1=global_idx - slot_offset,
            sm_scale=sm_scale,
            v_head_dim=512,
            metadata=SimpleNamespace(dsa_cache_seqlens_int32=None),
            dcp_partial=False,
        )

        partials_o = []
        partials_lse = []
        for rank in range(world):
            with get_parallel().override(attn_dcp_size=world, attn_dcp_rank=rank):
                pool = DSATokenToKVPool(
                    size=256,
                    page_size=64,
                    dtype=torch.float8_e4m3fn,
                    kv_lora_rank=512,
                    qk_rope_head_dim=64,
                    layer_num=1,
                    device=device,
                    enable_memory_saver=False,
                    index_head_dim=128,
                    kv_scale_ue8m0=True,
                    kv_cache_dim=576,
                )
                pool.set_mla_kv_buffer(
                    SimpleNamespace(layer_id=0), global_locs, k_nope, k_rope
                )
                kv_buf = pool.get_key_buffer(0)

            backend = _make_backend_stub(
                qk_rope_head_dim=64,
                num_q_heads=heads,
                dsa_index_topk=topk,
                attn_dcp_size=world,
            )
            mask = global_idx % world == rank
            local_slots = torch.full((rows, topk), -1, dtype=torch.int32, device=device)
            counts = torch.zeros((rows,), dtype=torch.int32, device=device)
            for r in range(rows):
                sel = global_idx[r][mask[r]] // world
                counts[r] = sel.numel()
                if sel.numel() > 0:
                    local_slots[r, : sel.numel()] = sel

            o_r, lse_r = backend._forward_sail_flashmla_sparse_q8_decode(
                q_all=q,
                kv_cache=kv_buf,
                page_table_1=local_slots,
                sm_scale=sm_scale,
                v_head_dim=512,
                metadata=SimpleNamespace(
                    dsa_cache_seqlens_int32=None, dcp_topk_length=counts
                ),
                dcp_partial=True,
            )
            partials_o.append(o_r)
            partials_lse.append(lse_r)

        # Combine using the real Triton DCP LSE combine kernel with is_lse_base_on_e=False
        # dcp_lse_combine_triton expects [N, B, H, D] and [N, B, H]
        outs_nbhd = torch.stack(partials_o, dim=0)
        lses_nbh = torch.stack(partials_lse, dim=0)
        merged, _ = dcp_lse_combine_triton(outs_nbhd, lses_nbh, is_lse_base_on_e=False)
        cos = torch.nn.functional.cosine_similarity(
            merged.float().flatten(), ref_o.float().flatten(), dim=0
        ).item()
        self.assertGreater(
            cos, 0.999, f"DSATokenToKVPool + DCP8 Triton combine cos={cos}"
        )

    def test_decode_split_kv_tp8_bs1_cuda_graph(self):
        device = "cuda"
        s_kv = 4096
        sm_scale = 1.0 / math.sqrt(576)
        kv_fp8 = (
            torch.randn((s_kv, 1, 576), dtype=torch.bfloat16, device=device) * 0.5
        ).to(torch.float8_e4m3fn)
        b = _make_backend_stub(
            qk_rope_head_dim=64, num_q_heads=12, dsa_index_topk=2048, attn_dcp_size=1
        )
        b._sail_q8_q_graph_buf = torch.empty(
            (1, 12, 576), dtype=torch.float8_e4m3fn, device=device
        )
        q = torch.randn((1, 12, 576), dtype=torch.bfloat16, device=device) * 0.5
        idx = torch.randint(0, s_kv, (1, 2048), dtype=torch.int32, device=device)
        meta = SimpleNamespace(
            dsa_cache_seqlens_int32=torch.tensor(
                [2048], dtype=torch.int32, device=device
            )
        )
        ref = b._forward_sail_flashmla_sparse_q8_decode(
            q_all=q,
            kv_cache=kv_fp8,
            page_table_1=idx,
            sm_scale=sm_scale,
            v_head_dim=512,
            metadata=meta,
            dcp_partial=False,
        )
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cg_o = b._forward_sail_flashmla_sparse_q8_decode(
                q_all=q,
                kv_cache=kv_fp8,
                page_table_1=idx,
                sm_scale=sm_scale,
                v_head_dim=512,
                metadata=meta,
                dcp_partial=False,
            )
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(cg_o, ref))


if __name__ == "__main__":
    unittest.main()
