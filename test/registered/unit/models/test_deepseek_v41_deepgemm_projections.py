"""CPU tests for the DeepSeek V4.1 DeepGEMM projection paths.

Covers the v41f_qkv_lora / v41f_wv_o_proj preparation gates and the
MegaAttention tail-layer direct output: the decoder replay tail's attention
runs as an eager break inside a breakable CUDA graph, so it writes into a
graph-owned output buffer. The tail tests pin the SAIL/weight/TP/tail gates,
the direct-write output contract, the existing full prefill path, the runtime
fallback, and the eager-break buffer slicing.
"""

import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.srt.layers.attention import deepseek_v4_backend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    _direct_weight_update_error,
)
from sglang.srt.models import deepseek_v4
from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM, MQALayer
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestDeepseekV41DeepGemmProjections(CustomTestCase):
    def test_fused_wv_o_output_is_bf16_for_bf16_and_fp8_q(self):
        for rows in (256, 1024):
            context = torch.empty(
                (rows, 8, 4096), dtype=torch.float8_e4m3fn, device="meta"
            )
            scale = torch.empty((rows, 8), dtype=torch.float32, device="meta")
            layer = SimpleNamespace(
                attn_mqa=None,
                compress_ratio=0,
                mega_cos_sin_cache=None,
                n_local_groups=8,
                attn_tp_size=1,
                mega_wo_a=object(),
                _v41f_o_weight=object(),
                _mega_mxfp8_output=lambda _: False,
                _log_v41f_projection=mock.Mock(),
            )
            backend = SimpleNamespace(forward=mock.Mock(return_value=(context, scale)))
            for q_dtype in (torch.bfloat16, torch.float8_e4m3fn):
                with self.subTest(rows=rows, q_dtype=q_dtype):
                    q = torch.empty((rows, 64, 512), dtype=q_dtype, device="meta")
                    project = mock.Mock()
                    deep_gemm = SimpleNamespace(
                        experimental=SimpleNamespace(v41f_wv_o_proj=project),
                    )
                    with (
                        mock.patch.dict(sys.modules, deep_gemm=deep_gemm),
                        mock.patch.object(
                            deepseek_v4.mhc, "run_deferred_attn_stats_fork"
                        ),
                    ):
                        output = MQALayer._mega_core(
                            layer, q, None, None, backend, allow_mxfp8_output=True
                        )
                    project.assert_called_once()
                    self.assertIs(project.call_args.args[-1], output)
                    self.assertEqual(output.shape, (rows, 5120))
                    self.assertEqual(output.dtype, torch.bfloat16)
                    self.assertEqual(output.device, q.device)
                    self.assertTrue(output.is_contiguous())

    def test_small_output_projection_is_opt_in_after_parent_native_path(self):
        from sglang.srt.layers import ppu_dsv41_output_projection as small

        rows = 8
        context = torch.empty((rows, 8, 4096), dtype=torch.float8_e4m3fn)
        scale = torch.empty((rows, 8), dtype=torch.float32)
        q = torch.empty((rows, 64, 512), dtype=torch.float8_e4m3fn)
        backend = SimpleNamespace(forward=mock.Mock(return_value=(context, scale)))
        packed = (object(), object())
        fallback = torch.empty(rows, 8, 1024)
        small_output = small.ProjectedOutput(torch.empty(rows, 5120))
        for enabled, native, mode, eligible, use_small in (
            (False, False, ForwardMode.DECODE, True, False),
            (True, True, ForwardMode.TARGET_VERIFY, True, False),
            (True, False, ForwardMode.DECODE, True, True),
            (True, False, ForwardMode.TARGET_VERIFY, True, True),
            (True, False, ForwardMode.TARGET_VERIFY, False, True),
            (True, False, ForwardMode.EXTEND, True, False),
        ):
            layer = SimpleNamespace(
                attn_mqa=None,
                compress_ratio=0,
                mega_cos_sin_cache=None,
                n_local_groups=8,
                attn_tp_size=1,
                mega_wo_a=packed,
                mega_wo_a_recipe=(1, 1, 4096),
                _v41f_o_weight=object() if native else None,
                _mega_mxfp8_output=lambda _: False,
                _log_v41f_projection=mock.Mock(),
            )
            parent = mock.Mock()
            with (
                self.subTest(
                    enabled=enabled, native=native, mode=mode, eligible=eligible
                ),
                deepseek_v4.envs.SGLANG_OPT_PPU_DSV41_FUSED_OUTPUT_PROJECTION.override(
                    enabled
                ),
                mock.patch.object(deepseek_v4, "_is_sail", True),
                mock.patch.object(deepseek_v4.mhc, "run_deferred_attn_stats_fork"),
                mock.patch.object(
                    deepseek_v4, "_fp8_wo_a_einsum", return_value=fallback
                ) as split,
                mock.patch.object(
                    small,
                    "try_project",
                    return_value=small_output if eligible else None,
                ) as project,
                mock.patch.dict(sys.modules, deep_gemm=_fake_deep_gemm(parent)),
            ):
                output = MQALayer._mega_core(
                    layer,
                    q,
                    None,
                    SimpleNamespace(forward_mode=mode),
                    backend,
                    allow_mxfp8_output=True,
                )
                if native:
                    parent.assert_called_once()
                    self.assertIs(parent.call_args.args[-1], output)
                    self.assertEqual(output.dtype, torch.bfloat16)
                else:
                    parent.assert_not_called()
                self.assertEqual(project.call_count, int(use_small))
                if use_small and eligible:
                    self.assertIs(
                        MQALayer._project_wo_b(layer, output), small_output.tensor
                    )
                elif not native:
                    self.assertIs(output, fallback)
                self.assertEqual(
                    split.call_count, int(not (native or use_small and eligible))
                )

    def test_projection_flags_default_on_sail(self):
        for name in ("SGLANG_OPT_V41F_QKV_LORA", "SGLANG_OPT_V41F_WV_O"):
            flag = getattr(deepseek_v4.envs, name)
            with flag.override(False):
                self.assertFalse(flag.get())
                flag.clear()
                self.assertEqual(flag.get(), deepseek_v4._is_sail)

    def test_prepare_respects_flags_device_and_available_interfaces(self):
        weight = (torch.ones(1), torch.ones(1))
        norm = SimpleNamespace(weight=torch.ones(1, dtype=torch.bfloat16))

        def qkv(
            x,
            qkv_weight,
            q_b_weight,
            q_norm_weight,
            kv_norm_weight,
            positions,
            cos_sin,
            slots,
            q,
            cache,
            eps,
        ):
            raise AssertionError("Capability checks must not launch a kernel")

        def wv_o(x, wv_weight, o_weight, y):
            raise AssertionError("Capability checks must not launch a kernel")

        def incompatible(x):
            raise AssertionError("Incompatible interfaces must not be called")

        qkv_api = {"v41f_qkv_lora": qkv}
        wv_o_api = {"v41f_wv_o_proj": wv_o}
        both_apis = qkv_api | wv_o_api

        for sm, qkv, wv_o, apis, expected in (
            (89, False, False, both_apis, (False, False)),
            (89, True, False, both_apis, (True, False)),
            (89, False, True, both_apis, (False, True)),
            (89, True, True, both_apis, (True, True)),
            (90, True, True, both_apis, (False, False)),
            (89, True, True, None, (False, False)),
            (89, True, True, qkv_api, (True, False)),
            (89, True, True, wv_o_api, (False, True)),
            (89, True, True, dict.fromkeys(both_apis), (False, False)),
            (89, True, True, wv_o_api | {"v41f_qkv_lora": incompatible}, (False, True)),
            (89, True, True, qkv_api | {"v41f_wv_o_proj": incompatible}, (True, False)),
        ):
            with self.subTest(sm=sm, qkv=qkv, wv_o=wv_o, apis=apis):
                deep_gemm = SimpleNamespace()
                if apis is not None:
                    deep_gemm.experimental = SimpleNamespace(**apis)
                layer = MQALayer.__new__(MQALayer)
                layer.__dict__.update(
                    _v41f_qkv_weights=None,
                    _v41f_o_weight=None,
                    _v41f_channel_weight=mock.Mock(return_value=weight),
                    indexer=None,
                    compressor=None,
                    q_lora_rank=1280,
                    n_local_heads=64,
                    head_dim=512,
                    q_norm=norm,
                    kv_norm=norm,
                    fuse_wqa_wkv=True,
                    wqkv_a=object(),
                    wq_b=object(),
                    wo_b=SimpleNamespace(use_decode_attn_tp=False),
                    mega_wo_a=(SimpleNamespace(shape=(8, 1024, 4096)),),
                )
                token_fp8 = getattr(
                    deepseek_v4.envs, "SGLANG_OPT_DSV41_MEGA_MHC_TOKEN_FP8", None
                )
                with (
                    mock.patch.dict(sys.modules, deep_gemm=deep_gemm),
                    mock.patch.object(deepseek_v4, "_is_sail", True),
                    mock.patch.object(deepseek_v4, "get_device_sm", return_value=sm),
                    mock.patch.object(
                        deepseek_v4,
                        "get_exec",
                        return_value=SimpleNamespace(
                            deterministic=SimpleNamespace(
                                enable_deterministic_inference=False
                            )
                        ),
                    ),
                    mock.patch.object(
                        deepseek_v4,
                        "get_lora",
                        return_value=SimpleNamespace(enable_lora=False),
                    ),
                    mock.patch(
                        "sglang.srt.batch_invariant_ops.is_batch_invariant_mode_enabled",
                        return_value=False,
                    ),
                    deepseek_v4.envs.SGLANG_OPT_V41F_QKV_LORA.override(qkv),
                    deepseek_v4.envs.SGLANG_OPT_V41F_WV_O.override(wv_o),
                    token_fp8.override(True)
                    if token_fp8 is not None
                    else nullcontext(),
                    mock.patch.object(
                        deepseek_v4_backend, "is_sail", return_value=True
                    ),
                ):
                    layer._prepare_v41f_projections()
                    backend = deepseek_v4_backend.DeepseekV4AttnBackend.__new__(
                        deepseek_v4_backend.DeepseekV4AttnBackend
                    )
                    backend.is_dsv41 = True
                    self.assertEqual(backend._v41f_qkv_slots_enabled, expected[0])
                self.assertEqual(
                    (
                        layer._v41f_qkv_weights is not None,
                        layer._v41f_o_weight is not None,
                    ),
                    expected,
                )

    def test_qkv_slots_enabled_without_token_fp8_producer(self):
        flag = mock.Mock()
        flag.get.return_value = True
        backend_cls = deepseek_v4_backend.DeepseekV4AttnBackend
        with (
            mock.patch.object(deepseek_v4_backend, "is_sail", return_value=True),
            mock.patch.object(
                deepseek_v4_backend,
                "envs",
                SimpleNamespace(SGLANG_OPT_V41F_QKV_LORA=flag),
            ),
            mock.patch.object(
                deepseek_v4,
                "_v41f_enabled_projections",
                return_value=(True, False),
            ),
        ):
            backend = backend_cls.__new__(backend_cls)
            backend.is_dsv41 = True
            # A missing Mega-mHC producer attribute must not disable slot prep.
            self.assertTrue(backend._v41f_qkv_slots_enabled)

        backend = backend_cls.__new__(backend_cls)
        backend.is_dsv41 = True
        token_fp8 = getattr(
            deepseek_v4.envs, "SGLANG_OPT_DSV41_MEGA_MHC_TOKEN_FP8", None
        )
        with (
            mock.patch.object(deepseek_v4_backend, "is_sail", return_value=True),
            deepseek_v4.envs.SGLANG_OPT_V41F_QKV_LORA.override(True),
            mock.patch.object(
                deepseek_v4,
                "_v41f_enabled_projections",
                return_value=(True, False),
            ),
        ):
            ctx = token_fp8.override(False) if token_fp8 is not None else nullcontext()
            with ctx:
                # Explicitly disabling the producer must not disable slot prep.
                self.assertTrue(backend._v41f_qkv_slots_enabled)

    def test_channel_weight_rejects_static_input_scale(self):
        weight = torch.empty((32, 64), dtype=torch.float8_e4m3fn)
        scale = torch.ones((32, 1), dtype=torch.float32)
        layer = SimpleNamespace(
            weight=weight,
            weight_scale=scale,
            bias=None,
            input_scale=torch.tensor(0.5),
        )
        self.assertIsNone(MQALayer._v41f_channel_weight(layer, 32, 64))
        layer.input_scale = None
        fused_weight, fused_scale = MQALayer._v41f_channel_weight(layer, 32, 64)
        self.assertIsNotNone(fused_weight)
        self.assertIsNotNone(fused_scale)

    def test_bf16_kv_quant_source_skips_qkv_fusion(self):
        layer = MQALayer.__new__(MQALayer)
        layer.__dict__.update(attn_tp_size=1, _v41f_qkv_weights=(None,) * 6)
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_idle=lambda: False),
        )
        with (
            mock.patch.object(
                deepseek_v4, "is_in_breakable_cuda_graph", return_value=False
            ),
            mock.patch.object(deepseek_v4, "in_replay_tail_graph", return_value=False),
            mock.patch.object(deepseek_v4, "is_cp_active", return_value=False),
            mock.patch(
                "sglang.srt.layers.attention.dsv4.unified_kv_gate.is_unified_kv_triton",
                return_value=False,
            ),
        ):
            with deepseek_v4.envs.SGLANG_DSV4_USE_BF16_KV_QUANT_SOURCE.override(False):
                self.assertTrue(layer._can_use_v41f_qkv(batch, 2))
            with deepseek_v4.envs.SGLANG_DSV4_USE_BF16_KV_QUANT_SOURCE.override(True):
                self.assertFalse(layer._can_use_v41f_qkv(batch, 2))

    def test_contiguous_channel_weights_share_storage(self):
        weight = torch.empty((32, 64), dtype=torch.float8_e4m3fn)
        scale = torch.ones((32, 1), dtype=torch.float32)
        layer = SimpleNamespace(weight=weight, weight_scale=scale, bias=None)
        fused_weight, fused_scale = MQALayer._v41f_channel_weight(layer, 32, 64)
        self.assertEqual(fused_weight.data_ptr(), weight.data_ptr())
        self.assertEqual(fused_scale.data_ptr(), scale.data_ptr())

    def test_packet_q_b_keeps_original_projected_weights_for_fused_qkv(self):
        weight = torch.arange(8).reshape(4, 2).float()
        scale = torch.arange(4).reshape(4, 1).float()
        layer = SimpleNamespace(
            wq_b=SimpleNamespace(weight=weight, weight_scale=scale),
            _v41f_qkv_weights=(None, None, weight, scale, None, None),
        )
        MQALayer._preserve_v41f_q_b_weights(layer)
        saved_weight, saved_scale = layer._v41f_qkv_weights[2:4]
        weight.copy_(weight.flip((0,)))
        scale.copy_(scale.flip((0,)))
        self.assertTrue(torch.equal(saved_weight, weight.flip((0,))))
        self.assertTrue(torch.equal(saved_scale, scale.flip((0,))))

        # Separate QKV buffers (including the Indexer concatenation and weight
        # reload) keep their addresses.
        weights = layer._v41f_qkv_weights
        MQALayer._preserve_v41f_q_b_weights(layer)
        self.assertIs(layer._v41f_qkv_weights, weights)

    def test_direct_weight_update_rejects_either_enabled_projection(self):
        model = DeepseekV4ForCausalLM.__new__(DeepseekV4ForCausalLM)
        torch.nn.Module.__init__(model)
        model.config = SimpleNamespace(model_type="deepseek_v41")
        with (
            mock.patch.object(deepseek_v4, "_is_sail", True),
            mock.patch.object(
                deepseek_v4,
                "get_parallel",
                return_value=SimpleNamespace(attn_tp_size=1),
            ),
            mock.patch.object(
                deepseek_v4,
                "get_exec",
                return_value=SimpleNamespace(
                    kernel=SimpleNamespace(dsv4_attn_backend="flashmla_mega")
                ),
            ),
        ):
            # No local attention layers or prepared caches are needed to make
            # the same decision on every pipeline rank.
            for projections in ((False, False), (True, False), (False, True)):
                with (
                    self.subTest(projections=projections),
                    mock.patch.object(
                        deepseek_v4,
                        "_v41f_enabled_projections",
                        return_value=projections,
                    ),
                ):
                    error = _direct_weight_update_error(model)
                    if any(projections):
                        self.assertIn("does not refresh", error)
                    else:
                        self.assertIsNone(error)

    def test_decode_tp_uses_native_qkv_until_attention_tp_is_restored(self):
        layer = MQALayer.__new__(MQALayer)
        torch.nn.Module.__init__(layer)
        native_query = torch.zeros((2, 2, 2), dtype=torch.bfloat16)
        fused_query = torch.ones((2, 4, 2), dtype=torch.bfloat16)
        layer.__dict__.update(
            attn_tp_size=1,
            attn_tp_rank=0,
            n_heads=4,
            n_groups=2,
            n_local_heads=4,
            n_local_groups=2,
            use_mega_attention=True,
            is_dsv41=True,
            fuse_wqa_wkv=True,
            compress_ratio=0,
            attn_sink=torch.zeros(4),
            attn_mqa=object(),
            wq_b=object(),
            wo_a=object(),
            wo_b=object(),
            _v41f_qkv_weights=(None,) * 6,
            _try_v41f_qkv_lora=mock.Mock(return_value=fused_query),
            _forward_prepare=mock.Mock(return_value=(native_query, None)),
            _forward_mega=mock.Mock(return_value=torch.empty(2, 1, 2)),
            _project_wo_b=mock.Mock(return_value=torch.empty(2, 2)),
        )
        # Keep the layer's real context manager and stand in for weight slicing.
        ctx = SimpleNamespace(
            is_enabled=True,
            use_decode_attn_tp=True,
            decode_tp_size=2,
            decode_tp_rank=1,
            maybe_use_decode_attn_tp=lambda *args, **kwargs: nullcontext(),
        )
        x = torch.zeros((2, 5120), dtype=torch.bfloat16)
        positions = torch.arange(2)
        batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        if not hasattr(deepseek_v4.mhc, "HcTokenFP8Input"):
            self.skipTest("requires Mega-mHC per-token FP8 producer")
        pair = deepseek_v4.mhc.HcTokenFP8Input(
            torch.empty_like(x, dtype=torch.float8_e4m3fn),
            torch.ones((2, 1)),
            x.dtype,
        )
        with (
            mock.patch.object(deepseek_v4, "_is_sail", True),
            mock.patch.object(deepseek_v4, "_is_npu", False),
            mock.patch.object(deepseek_v4, "_is_gfx95_supported", False),
            mock.patch.object(
                deepseek_v4, "get_cp_decode_attn_tp_ctx", return_value=ctx
            ),
            mock.patch.object(
                deepseek_v4,
                "get_attn_tp_context",
                return_value=SimpleNamespace(input_scattered=False),
            ),
            mock.patch.object(
                deepseek_v4,
                "get_attn_backend",
                return_value=SimpleNamespace(forward_metadata=None),
            ),
            mock.patch.object(
                deepseek_v4, "is_in_breakable_cuda_graph", return_value=False
            ),
            mock.patch.object(deepseek_v4, "in_replay_tail_graph", return_value=False),
            mock.patch.object(deepseek_v4, "is_cp_active", return_value=False),
            mock.patch(
                "sglang.srt.layers.attention.dsv4.unified_kv_gate.is_unified_kv_triton",
                return_value=False,
            ),
            deepseek_v4.envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.override(False),
        ):
            with layer.maybe_use_decode_attn_tp(batch):
                self.assertEqual((layer.attn_tp_size, layer.n_local_heads), (2, 2))
                layer.forward(x, positions, batch, x_quant=pair)
                layer._try_v41f_qkv_lora.assert_not_called()
                layer._forward_prepare.assert_called_once()
                self.assertIs(layer._forward_mega.call_args.args[0], native_query)

            self.assertEqual((layer.attn_tp_size, layer.n_local_heads), (1, 4))
            layer.forward(x, positions, batch, x_quant=pair)
            layer._try_v41f_qkv_lora.assert_called_once()
            layer._forward_prepare.assert_called_once()
            self.assertIs(layer._forward_mega.call_args.args[0], fused_query)

            layer._try_v41f_qkv_lora.reset_mock()
            layer.forward(x, positions, batch)
            layer._try_v41f_qkv_lora.assert_called_once_with(x, None, batch, mock.ANY)
            layer._forward_prepare.assert_called_once()
            self.assertIs(layer._forward_mega.call_args.args[0], fused_query)

    def test_cp_peer_rows_require_positive_counts(self):
        layer = MQALayer.__new__(MQALayer)
        layer.__dict__.update(attn_tp_size=1, _v41f_qkv_weights=(None,) * 6)
        for actual, logical, eligible in (
            ([2, 129], [2, 128], True),
            ([2, 512], [2, 511], True),
            ([2, 0], [2, 1], False),
            ([2, 1], [2, 0], False),
        ):
            with self.subTest(actual=actual, logical=logical):
                batch = SimpleNamespace(
                    forward_mode=ForwardMode.EXTEND,
                    attn_cp_metadata=SimpleNamespace(
                        per_rank_actual_token=actual,
                        per_rank_logical_token=logical,
                    ),
                )
                with (
                    mock.patch.object(deepseek_v4, "is_cp_active", return_value=True),
                    mock.patch.object(
                        deepseek_v4,
                        "get_parallel",
                        return_value=SimpleNamespace(cp_kv_layout=None),
                    ),
                    mock.patch.object(
                        torch.cuda, "is_current_stream_capturing", return_value=False
                    ),
                    mock.patch(
                        "sglang.srt.layers.cp.interleave.is_interleave_extend",
                        return_value=True,
                    ),
                    mock.patch(
                        "sglang.srt.layers.attention.dsv4.unified_kv_gate.is_unified_kv_triton",
                        return_value=False,
                    ),
                ):
                    self.assertEqual(layer._can_use_v41f_qkv(batch, 2), eligible)

    def test_cp_qkv_forwards_fp8_and_rank_ordered_records(self):
        layer = MQALayer.__new__(MQALayer)
        qb_weight = torch.zeros((2, 1), dtype=torch.bfloat16)
        layer.__dict__.update(
            layer_id=1,
            n_local_heads=1,
            head_dim=2,
            mega_cos_sin_cache=object(),
            _v41f_qkv_weights=(None, None, qb_weight, None, None, None),
            _log_v41f_projection=mock.Mock(),
            eps=1e-6,
        )
        record_bytes = KVLayout.V41_NEW.bytes_per_token
        raw_cache = torch.full((2, 3 * record_bytes), 99, dtype=torch.uint8)
        pool = SimpleNamespace(
            kv_layout=KVLayout.V41_NEW,
            request_window=None,
            swa_page_size=3,
            wait_layer_transfer=mock.Mock(),
            get_swa_raw_buffer=mock.Mock(return_value=raw_cache),
        )
        batch = SimpleNamespace(
            attn_cp_metadata=SimpleNamespace(
                per_rank_actual_token=[2, 2, 2],
                total_seq_lens=5,
                gather_index=torch.tensor([0, 2, 4, 1, 3]),
            )
        )
        core = SimpleNamespace(
            swa_out_cache_loc=torch.tensor([4, 0, 1, 6, 3], dtype=torch.int32),
            positions=torch.tensor([0, 3], dtype=torch.int32),
            v41f_local_slots=torch.arange(2, dtype=torch.int32),
        )
        backend = SimpleNamespace(
            get_v41f_qkv_core_metadata=mock.Mock(return_value=core)
        )
        x = torch.zeros((2, 5120), dtype=torch.bfloat16)
        if not hasattr(deepseek_v4.mhc, "HcTokenFP8Input"):
            self.skipTest("requires Mega-mHC per-token FP8 producer")
        pair = deepseek_v4.mhc.HcTokenFP8Input(
            torch.empty_like(x, dtype=torch.float8_e4m3fn),
            torch.ones((2, 1)),
            x.dtype,
        )

        def fused_qkv(operand, *args):
            self.assertIs(operand[0], pair.values)
            self.assertIs(operand[1], pair.scale)
            positions, _, slots, query, cache, _ = args[4:]
            self.assertIs(positions, core.positions)
            self.assertEqual(slots.data_ptr(), core.v41f_local_slots.data_ptr())
            query.fill_(11)
            cache[0, 0].fill_(10)
            cache[0, 1].fill_(40)

        def gather_rank_order(gathered, local):
            gathered[:2].copy_(local)
            for row, value in enumerate((20, 50, 30, 60), start=2):
                gathered[row].fill_(value)

        with (
            mock.patch.dict(
                sys.modules,
                deep_gemm=SimpleNamespace(
                    experimental=SimpleNamespace(v41f_qkv_lora=fused_qkv)
                ),
            ),
            mock.patch.object(deepseek_v4, "is_cp_active", return_value=True),
            mock.patch.object(deepseek_v4, "get_token_to_kv_pool", return_value=pool),
            mock.patch.object(
                deepseek_v4,
                "get_parallel",
                return_value=SimpleNamespace(attn_cp_group=None),
            ),
            mock.patch.object(
                deepseek_v4, "use_symmetric_memory", return_value=nullcontext()
            ),
            mock.patch.object(
                deepseek_v4, "is_allocation_symmetric", return_value=False
            ),
            mock.patch.object(
                deepseek_v4,
                "attn_cp_all_gather_into_tensor",
                side_effect=gather_rank_order,
            ),
            mock.patch(
                "sglang.kernels.ops.attention.dsv4.v41f_swa.store_rank_ordered_rows"
            ) as store,
        ):
            query = layer._try_v41f_qkv_lora(x, pair, batch, backend)

        pool.wait_layer_transfer.assert_called_once_with(1)
        torch.testing.assert_close(query, torch.full((2, 1, 2), 11, dtype=x.dtype))
        gathered, slots, gather_index, cache, *geometry = store.call_args.args
        expected = torch.tensor([10, 40, 20, 50, 30, 60], dtype=torch.uint8)
        torch.testing.assert_close(gathered, expected[:, None].expand_as(gathered))
        self.assertIs(slots, core.swa_out_cache_loc)
        self.assertIs(gather_index, batch.attn_cp_metadata.gather_index)
        self.assertIs(cache, raw_cache)
        self.assertEqual(geometry, [2, 3, 3])


def _make_forward_layer(
    *,
    v41f_o_weight=object(),
    attn_tp_size=1,
    n_local_groups=8,
    o_lora_rank=1024,
):
    layer = object.__new__(MQALayer)
    layer.mega_wq_b_permuted = True
    layer._v41f_o_weight = v41f_o_weight
    layer.attn_tp_size = attn_tp_size
    layer.n_local_groups = n_local_groups
    layer.o_lora_rank = o_lora_rank
    layer.wo_b = SimpleNamespace(deepgemm_mxfp8_input=False)
    return layer


def _run_forward_mega(
    layer,
    *,
    rows=4,
    is_sail=True,
    in_tail=True,
):
    q = torch.zeros((rows, 64, 512), dtype=torch.bfloat16)
    sink = torch.zeros(64)
    with (
        mock.patch.object(
            deepseek_v4,
            "get_platform",
            return_value=SimpleNamespace(is_sail=is_sail),
        ),
        mock.patch.object(deepseek_v4, "in_replay_tail_graph", return_value=in_tail),
        mock.patch.object(deepseek_v4, "is_in_breakable_cuda_graph", return_value=True),
        mock.patch.object(
            deepseek_v4, "bcg_deepseek_v4_mega_attention_with_output"
        ) as bcg,
    ):
        out = layer._forward_mega(
            q,
            64,
            sink,
            SimpleNamespace(forward_mode=ForwardMode.EXTEND),
            SimpleNamespace(packed_query_buffer=None),
        )
        bcg.assert_called_once()
        _, captured_q, captured_out, _ = bcg.call_args.args
        assert captured_q is q
        assert captured_out is out
    return out


def _fake_deep_gemm(fn):
    return SimpleNamespace(experimental=SimpleNamespace(v41f_wv_o_proj=fn))


class TestTailV41fWvO(CustomTestCase):
    def test_tail_forward_allocates_direct_hidden_buffer(self):
        layer = _make_forward_layer()
        out = _run_forward_mega(layer)
        self.assertEqual(out.shape, (4, 5120))
        self.assertEqual(out.dtype, torch.bfloat16)

    def test_tail_forward_allocates_bf16_for_non_bf16_query(self):
        layer = _make_forward_layer()
        q = torch.zeros((4, 64, 512), dtype=torch.float16)
        sink = torch.zeros(64)
        with (
            mock.patch.object(
                deepseek_v4,
                "get_platform",
                return_value=SimpleNamespace(is_sail=True),
            ),
            mock.patch.object(deepseek_v4, "in_replay_tail_graph", return_value=True),
            mock.patch.object(
                deepseek_v4, "is_in_breakable_cuda_graph", return_value=True
            ),
            mock.patch.object(
                deepseek_v4, "bcg_deepseek_v4_mega_attention_with_output"
            ) as bcg,
        ):
            out = layer._forward_mega(
                q,
                64,
                sink,
                SimpleNamespace(forward_mode=ForwardMode.EXTEND),
                SimpleNamespace(packed_query_buffer=None),
            )
        bcg.assert_called_once()
        self.assertEqual(out.shape, (4, 5120))
        self.assertEqual(out.dtype, torch.bfloat16)

    def test_tail_gates_fall_back_to_wo_a_buffer(self):
        cases = (
            ("non_sail", _make_forward_layer(), dict(is_sail=False)),
            ("not_tail", _make_forward_layer(), dict(in_tail=False)),
            (
                "no_weight",
                _make_forward_layer(v41f_o_weight=None),
                dict(),
            ),
            (
                "attn_tp_gt_1",
                _make_forward_layer(attn_tp_size=2),
                dict(),
            ),
        )
        for name, layer, flags in cases:
            with self.subTest(name=name):
                out = _run_forward_mega(layer, **flags)
                self.assertEqual(out.shape, (4, 8, 1024))
                self.assertEqual(out.dtype, torch.bfloat16)

    def test_tail_gate_rejects_empty_and_oversized_rows(self):
        layer = _make_forward_layer()
        with (
            mock.patch.object(
                deepseek_v4,
                "get_platform",
                return_value=SimpleNamespace(is_sail=True),
            ),
            mock.patch.object(deepseek_v4, "in_replay_tail_graph", return_value=True),
        ):
            self.assertFalse(layer._v41f_tail_output_enabled(0))
            self.assertTrue(layer._v41f_tail_output_enabled(2048))
            self.assertFalse(layer._v41f_tail_output_enabled(262144))

    def test_mega_core_writes_v41f_directly_into_out(self):
        layer = object.__new__(MQALayer)
        layer.attn_tp_size = 1
        layer._v41f_o_weight = ("o_weight", "o_scale")
        layer.wo_b = SimpleNamespace(deepgemm_mxfp8_input=False)
        layer.mega_wo_a = ("wv_weight", "wv_scale")
        layer.mega_wo_a_recipe = (1, 1, 4096)
        layer.n_local_groups = 8
        layer.compress_ratio = 0
        layer.mega_cos_sin_cache = None
        layer.attn_mqa = object()
        layer._v41f_reported = set()
        layer._log_v41f_projection = lambda *a, **k: None
        rows = 4
        data = torch.empty((rows, 8, 4096), dtype=torch.float8_e4m3fn)
        scale = torch.zeros((rows, 8), dtype=torch.float32)
        q = torch.zeros((rows, 64, 512), dtype=torch.bfloat16)
        out = torch.empty((rows, 5120), dtype=torch.bfloat16)
        sink = torch.zeros(64)
        backend = SimpleNamespace(forward=lambda **kwargs: (data, scale))
        calls = []

        def fake_v41f(x, wv, o, y):
            calls.append((x, wv, o, y))
            y.fill_(3.5)

        with (
            mock.patch.object(
                deepseek_v4.mhc,
                "run_deferred_attn_stats_fork",
                lambda: None,
            ),
            mock.patch.dict(sys.modules, {"deep_gemm": _fake_deep_gemm(fake_v41f)}),
        ):
            result = layer._mega_core(
                q,
                sink,
                SimpleNamespace(forward_mode=ForwardMode.EXTEND),
                backend,
                out=out,
            )
        self.assertIs(result, out)
        self.assertEqual(len(calls), 1)
        x, wv, o, y = calls[0]
        self.assertIs(y, out)
        self.assertIs(wv, layer.mega_wo_a)
        self.assertIs(o, layer._v41f_o_weight)
        self.assertEqual(x[0].shape, (rows, 8, 4096))
        self.assertEqual(x[0].dtype, torch.float8_e4m3fn)
        self.assertEqual(x[1].shape, (rows, 8, 1))
        self.assertEqual(x[1].dtype, torch.float32)
        self.assertTrue(torch.equal(out, torch.full_like(out, 3.5)))

    def test_mega_core_full_prefill_v41f_path_unchanged(self):
        layer = object.__new__(MQALayer)
        layer.attn_tp_size = 1
        layer._v41f_o_weight = ("o_weight", "o_scale")
        layer.wo_b = SimpleNamespace(deepgemm_mxfp8_input=False)
        layer.mega_wo_a = ("wv_weight", "wv_scale")
        layer.mega_wo_a_recipe = (1, 1, 4096)
        layer.n_local_groups = 8
        layer.compress_ratio = 0
        layer.mega_cos_sin_cache = None
        layer.attn_mqa = object()
        layer._v41f_reported = set()
        layer._log_v41f_projection = lambda *a, **k: None
        rows = 4
        data = torch.empty((rows, 8, 4096), dtype=torch.float8_e4m3fn)
        scale = torch.zeros((rows, 8), dtype=torch.float32)
        q = torch.zeros((rows, 64, 512), dtype=torch.bfloat16)
        sink = torch.zeros(64)
        backend = SimpleNamespace(forward=lambda **kwargs: (data, scale))
        calls = []

        def fake_v41f(x, wv, o, y):
            calls.append(y)
            y.fill_(2.5)

        with (
            mock.patch.object(
                deepseek_v4.mhc,
                "run_deferred_attn_stats_fork",
                lambda: None,
            ),
            mock.patch.dict(sys.modules, {"deep_gemm": _fake_deep_gemm(fake_v41f)}),
        ):
            result = layer._mega_core(
                q,
                sink,
                SimpleNamespace(forward_mode=ForwardMode.EXTEND),
                backend,
                allow_mxfp8_output=True,
            )
        self.assertEqual(len(calls), 1)
        self.assertEqual(result.shape, (rows, 5120))
        self.assertIs(result, calls[0])
        self.assertTrue(torch.equal(result, torch.full_like(result, 2.5)))

    def test_mega_core_tail_fallback_when_v41f_contract_fails(self):
        layer = object.__new__(MQALayer)
        layer.attn_tp_size = 1
        layer._v41f_o_weight = ("o_weight", "o_scale")
        layer.wo_b = SimpleNamespace(deepgemm_mxfp8_input=False)
        layer.mega_wo_a = ("wv_weight", "wv_scale")
        layer.mega_wo_a_recipe = (1, 1, 4096)
        layer.n_local_groups = 8
        layer.compress_ratio = 0
        layer.mega_cos_sin_cache = None
        layer.attn_mqa = object()
        layer._v41f_reported = set()
        layer._log_v41f_projection = lambda *a, **k: None
        rows = 4
        data = torch.empty((rows, 8, 4096), dtype=torch.float8_e4m3fn)
        # Wrong scale dtype makes the v41f runtime contract decline.
        scale = torch.zeros((rows, 8), dtype=torch.float16)
        q = torch.zeros((rows, 64, 512), dtype=torch.bfloat16)
        out = torch.zeros((rows, 5120), dtype=torch.bfloat16)
        sink = torch.zeros(64)
        backend = SimpleNamespace(forward=lambda **kwargs: (data, scale))
        layer._project_wo_b = mock.Mock(return_value=torch.full((rows, 5120), 9.0))
        with (
            mock.patch.object(
                deepseek_v4.mhc,
                "run_deferred_attn_stats_fork",
                lambda: None,
            ),
            mock.patch.object(
                deepseek_v4,
                "_fp8_wo_a_einsum",
                return_value=torch.full((rows, 8, 1024), 7.0),
            ) as einsum,
        ):
            result = layer._mega_core(
                q,
                sink,
                SimpleNamespace(forward_mode=ForwardMode.EXTEND),
                backend,
                out=out,
            )
        self.assertIs(result, out)
        einsum.assert_called_once()
        layer._project_wo_b.assert_called_once()
        self.assertTrue(torch.equal(out, torch.full_like(out, 9.0)))

    def test_mega_attention_break_writes_and_zero_pads_output(self):
        layer = SimpleNamespace(
            _mega_core=mock.Mock(
                side_effect=lambda q, sink, batch, backend, out=None: out.fill_(1)
            )
        )
        output = torch.zeros((4, 5120), dtype=torch.bfloat16)
        query = torch.zeros((4, 64, 512), dtype=torch.bfloat16)
        sink = torch.zeros(64)
        batch = SimpleNamespace(global_num_token_non_padded_cpu=3)
        with (
            mock.patch.object(
                deepseek_v4,
                "get_tc_piecewise_forward_context",
                return_value=SimpleNamespace(forward_batch=batch),
            ),
            mock.patch.object(deepseek_v4, "get_attn_backend", return_value=object()),
        ):
            deepseek_v4.deepseek_v4_mega_attention_with_output(
                layer, query, output, sink
            )
        call = layer._mega_core.call_args
        self.assertEqual(call.args[0].shape, (3, 64, 512))
        self.assertEqual(call.kwargs["out"].shape, (3, 5120))
        self.assertTrue(torch.equal(output[:3], torch.ones((3, 5120)).to(output.dtype)))
        self.assertTrue((output[3:] == 0).all())

        output.zero_()
        layer._mega_core.reset_mock()
        batch_zero = SimpleNamespace(global_num_token_non_padded_cpu=0)
        with (
            mock.patch.object(
                deepseek_v4,
                "get_tc_piecewise_forward_context",
                return_value=SimpleNamespace(forward_batch=batch_zero),
            ),
            mock.patch.object(deepseek_v4, "get_attn_backend", return_value=object()),
        ):
            deepseek_v4.deepseek_v4_mega_attention_with_output(
                layer, query, output, sink
            )
        layer._mega_core.assert_not_called()
        self.assertTrue((output == 0).all())


if __name__ == "__main__":
    unittest.main()
