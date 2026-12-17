# SPDX-License-Identifier: Apache-2.0
"""Unit tests for MiniMax-M3's direct-NHD SAIL MSA path."""

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.hardware_backend.sail.attention.msa import (
    _extend_reuse_key,
    _paged_nhd_view,
    configure_msa,
    msa_ppu_forward_decode,
)
from sglang.srt.hardware_backend.sail.attention.msa_jit import _LockedJITEntry
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kernels.sail_msa import make_sail_msa_backend
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

PAGE = 128
HEAD_DIM = 128


class TestSailMsaJIT(CustomTestCase):
    def test_reuses_compilation_across_keyword_order(self):
        compile_fn = mock.Mock()
        with tempfile.TemporaryFile() as lock:
            entry = _LockedJITEntry(compile_fn, lock.fileno())
            entry(first=1, second=2)
            entry(second=2, first=1)
        compile_fn.assert_called_once()


class _MsaGateFixture(CustomTestCase):
    _SPARSE_CFG = {
        "sparse_num_index_heads": 4,
        "sparse_block_size": PAGE,
        "sparse_topk_blocks": 16,
        "sparse_index_dim": HEAD_DIM,
        "sparse_attention_freq": [0, 1],
        "sparse_disable_index_value": [0, 1],
    }

    def _evaluate(
        self,
        *,
        page_size=PAGE,
        sm=89,
        msa_enabled=True,
        api_available=True,
        indexer_fp8="1",
        attend=True,
        speculative=None,
        main_dtype=torch.bfloat16,
        model_dtype=torch.bfloat16,
        head_dim=HEAD_DIM,
        kv_heads=4,
        context_len=4096,
        tp_size=1,
        dcp_size=1,
        sparse_overrides=None,
        fp8_attn_gemm=False,
        verify_pool=False,
    ):
        from sglang.srt.configs.model_config import AttentionArch
        from sglang.srt.mem_cache.allocation_sizing import get_req_to_token_row_width
        from sglang.srt.mem_cache.memory_pool import get_minimax_sparse_index_dtype
        from sglang.srt.runtime_context import (
            get_context,
            get_parallel,
            get_server_args,
            get_spec,
        )

        sparse_cfg = {**self._SPARSE_CFG, **(sparse_overrides or {})}
        model_config = SimpleNamespace(
            hf_config=SimpleNamespace(
                get_text_config=lambda: model_config.hf_config,
                sparse_attention_config=sparse_cfg,
                architectures=["MiniMaxM3SparseForCausalLM"],
            ),
            head_dim=head_dim,
            linear_attn_registry_result=None,
            quantization=None,
            attention_arch=AttentionArch.MHA,
            context_len=context_len,
            num_attention_heads=8,
            get_num_kv_heads=lambda tp, dcp=1: max(1, kv_heads // (tp // dcp)),
        )
        runner = SimpleNamespace(
            model_config=model_config,
            dtype=model_dtype,
            max_running_requests=16,
        )
        mod = "sglang.srt.hardware_backend.sail.attention.msa"
        with (
            get_context().override_server_args(
                tp_size=tp_size, dcp_size=dcp_size, page_size=page_size
            ),
            # The raw seed still has no speculative algorithm: both gate readers
            # must see this post-publish change, not a runner.server_args double.
            get_spec().override(
                speculative_algorithm=speculative,
                speculative_num_draft_tokens=4 if speculative else None,
            ),
            mock.patch("sglang.srt.utils.device.get_device_sm", return_value=sm),
            mock.patch(f"{mod}.ppu_msa_available", return_value=api_available),
            mock.patch(
                "sglang.srt.mem_cache.memory_pool.current_platform.is_sail",
                return_value=True,
            ),
            mock.patch.dict(
                os.environ,
                {
                    "SGLANG_SAIL_MINIMAX_M3_MSA": str(int(msa_enabled)),
                    "SGLANG_SAIL_MINIMAX_M3_MSA_INDEXER_FP8": indexer_fp8,
                    "SGLANG_SAIL_MINIMAX_M3_MSA_INDEXER_SCORE_BF16": "1",
                    "SGLANG_SAIL_MINIMAX_M3_MSA_ATTEND": str(int(attend)),
                },
            ),
        ):
            if indexer_fp8 == "":
                os.environ.pop("SGLANG_SAIL_MINIMAX_M3_MSA_INDEXER_FP8")
                os.environ.pop("SGLANG_SAIL_MINIMAX_M3_MSA_INDEXER_SCORE_BF16")
            index_dtype = get_minimax_sparse_index_dtype(
                fp8_attn_gemm=fp8_attn_gemm,
                kv_cache_dtype=main_dtype,
                model_dtype=model_dtype,
                model_config=model_config,
                page_size=page_size,
            )
            backend = SimpleNamespace(
                kv_pool=SimpleNamespace(
                    main_pool=SimpleNamespace(
                        head_num=model_config.get_num_kv_heads(
                            get_parallel().attn_tp_size, get_parallel().attn_dcp_size
                        ),
                        head_dim=head_dim,
                        dtype=main_dtype,
                    ),
                    index_kv_pool=None,
                    index_k_pool=SimpleNamespace(dtype=index_dtype),
                ),
                _sparse_cfg=sparse_cfg,
                page_size=page_size,
                index_cache_enabled=False,
                _loc_mapping=None,
                max_kv_len=get_req_to_token_row_width(context_len),
            )
            if verify_pool:
                from functools import partial

                from sglang.srt.mem_cache.kv_cache_configurator import (
                    KVCacheConfigurator,
                )
                from sglang.srt.mem_cache.memory_pool import (
                    MHATokenToKVPool,
                    MiniMaxSparseKVPool,
                )
                from sglang.srt.model_executor.model_runner_components.spec_aux_hidden_state import (
                    SpecAuxHiddenStateConfig,
                )
                from sglang.srt.model_executor.pool_configurator import (
                    DefaultPoolConfigurator,
                )
                from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

                kvc = KVCacheConfigurator(
                    device="cpu",
                    gpu_id=0,
                    attn_dp_size=1,
                    pp_size=1,
                    pp_group=None,
                    model=None,
                    model_config=model_config,
                    server_args=get_server_args(),
                    kv_cache_dtype=main_dtype,
                    kv_cache_dtype_str="auto",
                    model_dtype=model_dtype,
                    page_size=page_size,
                    sliding_window_size=None,
                    spec_algorithm=SpeculativeAlgorithm.NONE,
                    is_draft_worker=False,
                    post_capture_kv_active=False,
                    spec_aux_config=SpecAuxHiddenStateConfig(),
                    is_hybrid_swa=False,
                    is_hybrid_swa_compress=False,
                    use_mla_backend=False,
                    layer_info=SimpleNamespace(
                        start_layer=0,
                        end_layer=2,
                        num_effective_layers=2,
                        draft_owns_its_depth=False,
                    ),
                    forward_stream=None,
                    req_to_token_pool=None,
                    sampling_params_pool=None,
                    token_to_kv_pool_allocator=None,
                    memory_pool_config=None,
                )
                pool_mod = "sglang.srt.mem_cache.kv_cache_configurator"
                with (
                    mock.patch(
                        f"{pool_mod}.MiniMaxSparseKVPool",
                        new=partial(
                            MiniMaxSparseKVPool,
                            main_pool_cls=partial(
                                MHATokenToKVPool, enable_alt_stream=False
                            ),
                        ),
                    ),
                    mock.patch.dict(os.environ, {"SGLANG_USE_HND_KVCACHE": "0"}),
                ):
                    pool = kvc._build_minimax_sparse_kv_pool(max_total_num_tokens=PAGE)
                cell_bytes = DefaultPoolConfigurator(kvc)._cell_size
                self.assertEqual(
                    sum(pool.get_kv_size_bytes()),
                    (PAGE + pool.page_size) * cell_bytes,
                )
                self.assertEqual(pool.index_k_pool.dtype, index_dtype)
                backend.kv_pool = pool
            reason = configure_msa(backend, runner)
        return index_dtype, backend, reason


class TestSailMsaGate(_MsaGateFixture):
    def test_arch_defaults_and_main_kv_dtype(self):
        for sm in (80, 89):
            with self.subTest(sm=sm):
                dtype, backend, reason = self._evaluate(
                    sm=sm, indexer_fp8="", main_dtype=torch.float8_e4m3fn
                )
                self.assertIsNone(reason)
                self.assertTrue(backend._ppu_msa_attend)
                self.assertEqual(
                    dtype, torch.float8_e4m3fn if sm >= 89 else torch.bfloat16
                )
                self.assertEqual(backend._ppu_msa_use_fp8_kvcache, sm >= 89)
                self.assertEqual(backend._ppu_msa_indexer_fp8, sm >= 89)
                self.assertEqual(
                    backend._ppu_msa_score_dtype,
                    torch.bfloat16 if sm >= 89 else torch.float32,
                )

    def test_attend_disabled_still_allows_fp8_indexer(self):
        dtype, backend, reason = self._evaluate(attend=False)
        self.assertIsNone(reason)
        self.assertFalse(backend._ppu_msa_attend)
        self.assertEqual(dtype, torch.float8_e4m3fn)


class TestSailMsaIndexerFp8Allocation(_MsaGateFixture):
    """Every fixed gate failure must keep the index cache readable by Triton."""

    def test_allocation_and_backend_share_gate(self):
        cases = [
            ({"sparse_overrides": {"sparse_local_block": 1025}}, None),
            # FP8 attn-GEMM must not override the SAIL page-size constraint.
            (
                {
                    "page_size": 1,
                    "main_dtype": torch.float8_e4m3fn,
                    "fp8_attn_gemm": True,
                },
                "page_size!=128",
            ),
            ({"msa_enabled": False}, "SGLANG_SAIL_MINIMAX_M3_MSA=0"),
            ({"sm": 79}, "SM<80"),
            ({"api_available": False}, "msa_for_sail unavailable or API drifted"),
            ({"speculative": "DSPARK"}, None),
            ({"head_dim": 64}, "main head_dim!=128"),
            ({"kv_heads": 128}, "num_kv_heads==128 is layout-ambiguous"),
            ({"kv_heads": 2}, "num_idx_heads!=num_kv_heads"),
            (
                {"main_dtype": torch.float8_e5m2},
                "main KV dtype must be bf16 or fp8_e4m3",
            ),
            (
                {"main_dtype": torch.float8_e4m3fn, "model_dtype": torch.float16},
                "SAIL MSA requires bf16 model Q",
            ),
            (
                # Exactly 12160 tiles fit until the allocator adds decode headroom.
                {"context_len": (12288 - 128) * PAGE},
                "aligned max_k_tiles >= 12288 (context too long)",
            ),
            ({"sparse_overrides": {"sparse_block_size": 64}}, "block_size_k!=128"),
            ({"sparse_overrides": {"sparse_topk_blocks": 8}}, "topk_blocks!=16"),
            ({"sparse_overrides": {"sparse_index_dim": 64}}, "idx_head_dim!=128"),
            ({"sparse_overrides": {"sparse_score_type": "lse"}}, "score_type!=max"),
            (
                {"sparse_overrides": {"sparse_disable_index_value": [0, 0]}},
                "non-disable-value sparse layers exist (MSA produces no idx_o)",
            ),
        ]
        for options, reason in cases:
            with self.subTest(options=options):
                dtype, _, actual = self._evaluate(**options)
                self.assertEqual(actual, reason)
                fallback = options.get("model_dtype", torch.bfloat16)
                self.assertEqual(
                    dtype, torch.float8_e4m3fn if reason is None else fallback
                )

    def test_original_dtype_arguments(self):
        from sglang.srt.mem_cache.memory_pool import get_minimax_sparse_index_dtype

        for sail, expected in ((False, torch.float8_e4m3fn), (True, torch.bfloat16)):
            with (
                self.subTest(sail=sail),
                mock.patch(
                    "sglang.srt.mem_cache.memory_pool.current_platform.is_sail",
                    return_value=sail,
                ),
            ):
                dtype = get_minimax_sparse_index_dtype(
                    fp8_attn_gemm=True,
                    kv_cache_dtype=torch.float8_e4m3fn,
                    model_dtype=torch.bfloat16,
                )
                self.assertEqual(dtype, expected)

    def test_indexer_disabled_keeps_bf16_and_backend_usable(self):
        dtype, _, reason = self._evaluate(indexer_fp8="0")
        self.assertEqual(dtype, torch.bfloat16)
        self.assertIsNone(reason)

    def test_compact_ragged_verify_blocks_fp8_indexer(self):
        # Compact ragged verify mixes per-request draft widths; the MSA verify
        # plan needs one static width, so the gate fails and the index-K cache
        # stays bf16. Uniform-width verify (the case above) is unaffected.
        with mock.patch.dict(os.environ, {"SGLANG_RAGGED_VERIFY_MODE": "compact"}):
            dtype, _, reason = self._evaluate(speculative="DSPARK")
        self.assertIsNotNone(reason)
        self.assertEqual(dtype, torch.bfloat16)
        self.assertIn("compact ragged verify", reason)

    def test_estimate_matches_constructed_pool(self):
        for options in (
            {},
            {"page_size": 1},
            {"indexer_fp8": "0"},
            {"main_dtype": torch.float8_e4m3fn},
        ):
            with self.subTest(options=options):
                self._evaluate(verify_pool=True, **options)

    def test_tp_dcp_head_counts_match_allocation(self):
        for idx_heads, expected in ((4, False), (8, True)):
            with self.subTest(idx_heads=idx_heads):
                dtype, backend, reason = self._evaluate(
                    tp_size=2,
                    dcp_size=2,
                    sparse_overrides={"sparse_num_index_heads": idx_heads},
                )
                self.assertEqual(backend.kv_pool.main_pool.head_num, 4)
                self.assertEqual(dtype == torch.float8_e4m3fn, expected)
                self.assertEqual(reason is None, expected, reason)


class TestSailMsaPagedNhdView(CustomTestCase):
    def test_view_mapping_is_zero_copy(self):
        cache = torch.arange(2 * PAGE * 4 * 8).view(2 * PAGE, 4, 8)
        view = _paged_nhd_view(cache)
        self.assertEqual(view.data_ptr(), cache.data_ptr())
        torch.testing.assert_close(view, cache.unflatten(0, (2, PAGE)))


class TestExtendReuseKey(CustomTestCase):
    """The prefill state key must be stable across the layers of one forward.

    The key must not depend on the address of a per-layer temporary.
    """

    @staticmethod
    def _make_forward_batch(seq_lens, seq_lens_cpu):
        return SimpleNamespace(
            seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
            seq_lens_cpu=torch.tensor(seq_lens_cpu, dtype=torch.int64),
        )

    def test_key_is_stable_across_layers_of_one_forward(self):
        forward_batch = self._make_forward_batch([300], [300])
        first = _extend_reuse_key(forward_batch, [300], 300)
        for _ in range(8):
            self.assertEqual(_extend_reuse_key(forward_batch, [300], 300), first)

    def test_key_discriminates_different_batches(self):
        batch_a = self._make_forward_batch([300], [300])
        batch_b = self._make_forward_batch([300], [300])
        self.assertNotEqual(
            _extend_reuse_key(batch_a, [300], 300),
            _extend_reuse_key(batch_b, [300], 300),
        )

    def test_key_tracks_extend_and_kv_lengths(self):
        forward_batch = self._make_forward_batch([300], [300])
        base = _extend_reuse_key(forward_batch, [300], 300)
        self.assertNotEqual(_extend_reuse_key(forward_batch, [200], 200), base)

        # Same object identity and seq_lens buffer, different kv lengths: the
        # content tuples must still force a rebuild.
        forward_batch.seq_lens_cpu.fill_(400)
        self.assertNotEqual(_extend_reuse_key(forward_batch, [300], 300), base)

    def test_key_handles_missing_cpu_mirrors(self):
        forward_batch = SimpleNamespace(seq_lens=torch.tensor([300], dtype=torch.int32))
        self.assertEqual(
            _extend_reuse_key(forward_batch, None, 300),
            _extend_reuse_key(forward_batch, None, 300),
        )


class TestSailMiniMaxBackend(CustomTestCase):
    def test_factory_preserves_non_sail_backend(self):
        from sglang.srt.hardware_backend.sail.attention.minimax_sparse_backend import (
            SailMiniMaxSparseAttnBackend,
        )
        from sglang.srt.layers.attention.minimax_sparse import base
        from sglang.srt.layers.attention.minimax_sparse.bf16_backend import (
            MiniMaxBF16SparseAttnBackend,
        )

        runner = SimpleNamespace(model_config=SimpleNamespace(quantization=None))
        with (
            mock.patch.object(base, "is_npu", return_value=False),
            mock.patch.object(base, "is_hip", return_value=False),
            mock.patch.object(base, "is_sail", return_value=False) as sail,
        ):
            self.assertIs(
                base.resolve_minimax_sparse_backend_cls(runner),
                MiniMaxBF16SparseAttnBackend,
            )
            sail.return_value = True
            self.assertIs(
                base.resolve_minimax_sparse_backend_cls(runner),
                SailMiniMaxSparseAttnBackend,
            )

    def test_decode_and_verify_rebuild_once_per_capture(self):
        mod = "sglang.srt.hardware_backend.sail.attention.msa"
        batch = SimpleNamespace(seq_lens=torch.tensor([126]))
        cache = torch.empty(PAGE, 1, HEAD_DIM)
        for width in (1, 4):
            state = SimpleNamespace(need_build=True, qo_len=width)
            backend = SimpleNamespace(_ppu_msa_dec=state, _ppu_msa_ver=state)
            q = torch.empty(width, 4, HEAD_DIM)
            lengths = batch.seq_lens
            meta = None
            if width > 1:
                lengths = batch.seq_lens + width
                meta = (batch.seq_lens, lengths, torch.tensor([0, width]))
            with (
                self.subTest(width=width),
                mock.patch(f"{mod}._forward_build") as build,
                mock.patch(f"{mod}._decode_layer", return_value=q),
                mock.patch(
                    "torch.cuda.is_current_stream_capturing",
                    side_effect=[False, False, True, True],
                ),
            ):
                for calls in (1, 1, 2, 2):
                    msa_ppu_forward_decode(
                        backend, q, q, cache, cache, cache, batch, verify_meta=meta
                    )
                    self.assertEqual(build.call_count, calls)
                    self.assertIs(build.call_args.kwargs["seq_lens"], lengths)

    def test_verify_refreshes_lengths_and_invalidates_plans(self):
        from sglang.srt.model_executor.forward_mode import ForwardMode

        backend = make_sail_msa_backend()
        backend._ppu_msa_dec = SimpleNamespace(need_build=False)
        backend._ppu_msa_ver = SimpleNamespace(qo_len=4, need_build=False)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            seq_lens=torch.tensor([126, 255], dtype=torch.int64),
        )
        for step in range(2):
            backend.init_forward_metadata(batch)
            prefix, lengths, offsets = backend._verify_meta
            self.assertEqual(prefix.tolist(), [126 + step, 255 + step])
            self.assertEqual(lengths.tolist(), [130 + step, 259 + step])
            self.assertEqual(offsets.tolist(), [0, 4, 8])
            self.assertTrue(backend._ppu_msa_ver.need_build)
            self.assertTrue(backend._ppu_msa_dec.need_build)
            backend._ppu_msa_ver.need_build = False
            backend._ppu_msa_dec.need_build = False
            batch.seq_lens.add_(1)

    def test_fp8_never_falls_back_to_triton(self):
        from sglang.srt.hardware_backend.sail.attention.minimax_sparse_backend import (
            requires_eager_msa_prefill,
        )

        backend = make_sail_msa_backend(fp8_index=True)
        wrapped = SimpleNamespace(resolve=lambda mode: SimpleNamespace(sparse=backend))
        self.assertTrue(requires_eager_msa_prefill(wrapped))
        with self.assertRaisesRegex(RuntimeError, "FP8 index-K"):
            backend._can_run_msa(None, "fp8")
        backend = make_sail_msa_backend()
        self.assertFalse(requires_eager_msa_prefill(wrapped))
        self.assertFalse(backend._can_run_msa(None, "fp8"))

    def test_padded_prefill_keeps_only_real_output_rows(self):
        from sglang.srt.hardware_backend.sail.attention import msa
        from sglang.srt.model_executor.forward_mode import ForwardMode

        backend = make_sail_msa_backend()
        backend._ppu_msa_scale = HEAD_DIM**-0.5
        backend._msa_extend_meta = None
        backend._max_seqlen_q = 2
        backend.kv_pool = mock.MagicMock()
        backend.kv_pool.layer_router.read.return_value.kv.return_value = (None, None)
        layer = SimpleNamespace(
            layer_id=1,
            scaling=backend._ppu_msa_scale,
            q_scale_float=None,
            k_scale_float=None,
            v_scale_float=None,
            idx_q_scale_float=None,
            idx_k_scale_float=None,
            idx_v_scale_float=None,
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            seq_lens=torch.tensor([7]),
            extend_seq_lens=torch.tensor([2]),
            extend_seq_lens_cpu=[2],
            extend_prefix_lens=torch.tensor([5]),
            minimax_m3_precached_sparse_layers={1},
        )
        q = torch.ones(4, 2, HEAD_DIM)
        with (
            mock.patch("torch.cuda.is_current_stream_capturing", return_value=False),
            mock.patch.object(
                msa, "msa_ppu_forward_extend", return_value=(None, q[:2])
            ),
        ):
            idx_out, out = backend.forward_extend(
                q, None, None, layer, batch, idx_q=q, idx_k=None, idx_v=None
            )
        self.assertIsNone(idx_out)
        self.assertEqual(out.shape, (4, 2 * HEAD_DIM))
        torch.testing.assert_close(out[:2], q[:2].flatten(1))
        self.assertEqual(out[2:].count_nonzero(), 0)


if __name__ == "__main__":
    unittest.main()
