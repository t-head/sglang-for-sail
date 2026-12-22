"""CPU unit tests for TileLang QSA heuristics, contract checks, and runtime glue."""

from __future__ import annotations

import sys
import unittest
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.qsa.tilelang.common import (
    _SIDE_MASK_QUERY_BITS,
    MAX_SLOTS,
    MAX_SMEM_BYTES,
    MAX_TOPK,
    TileLangQSACompileError,
)
from sglang.kernels.ops.attention.qsa.tilelang.heuristics import (
    can_fit_attention_smem,
    estimate_attention_smem_bytes,
    estimate_prepare_smem_bytes,
    get_optimal_configs,
    get_prepare_configs,
    prepare_uses_mask_scratch,
)
from sglang.kernels.ops.attention.qsa.tilelang.op import (
    _validate_sparse_qsa_inputs,
    check_tilelang_qsa_support,
    sparse_qsa_tilelang,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.qsa import qsa_tilelang
from sglang.srt.runtime_context import get_resources, reset_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _fake_cuda_tensor(
    shape: tuple[int, ...],
    dtype: torch.dtype = torch.bfloat16,
    *,
    contiguous: bool = True,
    device: str = "cuda:0",
):
    return NS(
        is_cuda=True,
        ndim=len(shape),
        shape=shape,
        dtype=dtype,
        device=device,
        is_contiguous=lambda: contiguous,
    )


def _fake_mode(kind: str):
    return NS(
        is_target_verify=lambda: kind == "target_verify",
        is_draft_extend_v2=lambda: kind == "draft_extend",
    )


class TestQSATileLang(CustomTestCase):
    def test_prepare_configs_satisfy_kernel_constraints(self):
        for batches in (1, 4, 32):
            for block_q in (1, 2, 4, 5, 8):
                for num_queries in (1, 32, 64, 512, 8192, 16384):
                    with self.subTest(
                        batches=batches, block_q=block_q, num_queries=num_queries
                    ):
                        threads, buckets = get_prepare_configs(
                            batches, block_q, num_queries
                        )
                        self.assertTrue(32 <= threads <= 1024 and threads % 32 == 0)
                        self.assertTrue(buckets >= threads and buckets % threads == 0)
                        self.assertEqual(buckets & (buckets - 1), 0)

    def test_attention_heuristics_satisfy_kernel_constraints(self):
        for kv_dtype in (torch.bfloat16, torch.float8_e4m3fn):
            fp8 = kv_dtype == torch.float8_e4m3fn
            elem_bytes = 1 if fp8 else 2
            mma_k = 32 // elem_bytes
            mma_n_pv = 32 // elem_bytes
            head_dims = (
                (128, 256, 384, 512, 768, 1024, 2048, 3072, 4096)
                if fp8
                else (64, 128, 192, 256, 384, 512, 768, 1024, 2048, 3072, 4096)
            )
            for head_dim in head_dims:
                for num_kv_heads in (1, 2, 4):
                    for q_per_kv in (4, 6, 8, 12, 16, 32):
                        fits_smem = can_fit_attention_smem(
                            num_kv_heads * q_per_kv,
                            num_kv_heads,
                            head_dim,
                            kv_dtype,
                        )
                        if not fits_smem:
                            with self.assertRaisesRegex(ValueError, "shared memory"):
                                get_optimal_configs(
                                    num_kv_heads * q_per_kv,
                                    num_kv_heads,
                                    1,
                                    kv_dtype,
                                    queries_per_req=1,
                                    head_dim=head_dim,
                                )
                            continue
                        for num_queries in (1, 4, 16, 64, 256, 512, 4096, 16384):
                            for queries_per_req in (None, 1, 3, 4):
                                cfg = get_optimal_configs(
                                    num_kv_heads * q_per_kv,
                                    num_kv_heads,
                                    num_queries,
                                    kv_dtype,
                                    queries_per_req=queries_per_req,
                                    head_dim=head_dim,
                                )
                                qk_m_warps = (cfg.block_q * q_per_kv + 15) // 16
                                block_m = qk_m_warps * 16

                                self.assertTrue(1 <= cfg.block_q <= 16)
                                self.assertTrue(
                                    cfg.block_q < 16
                                    or block_m == cfg.block_q * q_per_kv
                                )
                                self.assertTrue(1 <= cfg.stages <= 4)
                                self.assertIn(cfg.num_splits, (1, 2, 4, 8, 16, 32))
                                self.assertTrue(
                                    cfg.block_n > 0
                                    and cfg.block_n % 16 == 0
                                    and cfg.block_n % mma_k == 0
                                )
                                self.assertEqual(cfg.threads % (qk_m_warps * 32), 0)
                                self.assertLessEqual(cfg.threads, 1024)
                                qk_n_warps = cfg.threads // (qk_m_warps * 32)
                                self.assertEqual(cfg.block_n % (qk_n_warps * 16), 0)
                                if qk_n_warps > 1:
                                    self.assertEqual((cfg.block_n * elem_bytes) % 64, 0)
                                    self.assertEqual((cfg.block_n // mma_k) % 2, 0)
                                    num_warps = cfg.threads // 32
                                    has_pv_split = any(
                                        num_warps % n_pv == 0
                                        and head_dim % n_pv == 0
                                        and qk_m_warps % (num_warps // n_pv) == 0
                                        and (head_dim // n_pv) % mma_n_pv == 0
                                        for n_pv in range(num_warps, 0, -1)
                                    )
                                    self.assertTrue(
                                        has_pv_split,
                                        f"no PV split for kv_dtype={kv_dtype} "
                                        f"head_dim={head_dim} qk_m_warps={qk_m_warps} "
                                        f"threads={cfg.threads}",
                                    )
                                smem_bytes = estimate_attention_smem_bytes(
                                    q_per_kv,
                                    head_dim,
                                    kv_dtype,
                                    block_q=cfg.block_q,
                                    block_n=cfg.block_n,
                                    threads=cfg.threads,
                                    stages=cfg.stages,
                                    num_splits=cfg.num_splits,
                                )
                                self.assertLessEqual(
                                    smem_bytes,
                                    MAX_SMEM_BYTES,
                                    f"smem {smem_bytes} > {MAX_SMEM_BYTES} for "
                                    f"kv_dtype={kv_dtype} head_dim={head_dim} "
                                    f"q_per_kv={q_per_kv} cfg={cfg}",
                                )
                                prep_threads, prep_buckets = get_prepare_configs(
                                    1, cfg.block_q, num_queries
                                )
                                for pack_mask in (True, False):
                                    prep_smem = estimate_prepare_smem_bytes(
                                        MAX_TOPK,
                                        cfg.block_q,
                                        prep_threads,
                                        prep_buckets,
                                        pack_mask=pack_mask,
                                    )
                                    self.assertLessEqual(
                                        prep_smem,
                                        MAX_SMEM_BYTES,
                                        f"prepare smem {prep_smem} > {MAX_SMEM_BYTES} "
                                        f"for MAX_TOPK={MAX_TOPK}, block_q={cfg.block_q}, "
                                        f"pack_mask={pack_mask}",
                                    )

    def test_shared_memory_retiling_and_budget_rejection(self):
        # BF16 decode (12Q/1KV, head_dim=768) must retile out of the 3-stage
        # 64-row config (294,912 B for kv_shared alone) to fit within 256 KiB.
        cfg_768 = get_optimal_configs(
            12, 1, 1, torch.bfloat16, queries_per_req=1, head_dim=768
        )
        smem_768 = estimate_attention_smem_bytes(
            12,
            768,
            torch.bfloat16,
            block_q=cfg_768.block_q,
            block_n=cfg_768.block_n,
            threads=cfg_768.threads,
            stages=cfg_768.stages,
            num_splits=cfg_768.num_splits,
        )
        self.assertLessEqual(smem_768, MAX_SMEM_BYTES)
        self.assertLess(cfg_768.stages * cfg_768.block_n, 3 * 64)

        # Unretilable head_dims (even minimal 1-stage tile exceeds 256 KiB)
        # must be rejected before dispatch by check_tilelang_qsa_support and
        # raise ValueError from get_optimal_configs.
        for head_dim, kv_dtype in ((4096, torch.bfloat16), (8192, torch.float8_e4m3fn)):
            self.assertFalse(can_fit_attention_smem(12, 1, head_dim, kv_dtype))
            with self.assertRaisesRegex(ValueError, "shared memory"):
                get_optimal_configs(
                    12, 1, 1, kv_dtype, queries_per_req=1, head_dim=head_dim
                )
            q_big = _fake_cuda_tensor((1, 12, head_dim), torch.bfloat16)
            kv_big = _fake_cuda_tensor((64, 1, head_dim), kv_dtype)
            ok, reason = check_tilelang_qsa_support(
                q_big, kv_big, kv_big, check_backend=False
            )
            self.assertFalse(ok)
            self.assertIn("shared memory", reason)

    def test_check_tilelang_qsa_support_contract(self):
        q_bf16 = _fake_cuda_tensor((8, 16, 256), torch.bfloat16)
        k_bf16 = _fake_cuda_tensor((1024, 2, 256), torch.bfloat16)
        v_bf16 = _fake_cuda_tensor((1024, 2, 256), torch.bfloat16)
        k_fp8 = _fake_cuda_tensor((1024, 2, 256), torch.float8_e4m3fn)
        v_fp8 = _fake_cuda_tensor((1024, 2, 256), torch.float8_e4m3fn)

        with patch(
            "sglang.kernels.ops.attention.qsa.tilelang.op.is_available",
            return_value=True,
        ):
            self.assertEqual(
                check_tilelang_qsa_support(q_bf16, k_bf16, v_bf16), (True, None)
            )
            self.assertEqual(
                check_tilelang_qsa_support(q_bf16, k_fp8, v_fp8), (True, None)
            )

            bad_k = _fake_cuda_tensor((1024, 2, 256), torch.bfloat16, contiguous=False)
            ok, reason = check_tilelang_qsa_support(q_bf16, bad_k, v_bf16)
            self.assertFalse(ok)
            self.assertIn("contiguous", reason)

            q_64 = _fake_cuda_tensor((8, 16, 64), torch.bfloat16)
            k_64_bf16 = _fake_cuda_tensor((1024, 2, 64), torch.bfloat16)
            k_64_fp8 = _fake_cuda_tensor((1024, 2, 64), torch.float8_e4m3fn)
            self.assertEqual(
                check_tilelang_qsa_support(q_64, k_64_bf16, k_64_bf16), (True, None)
            )
            ok, reason = check_tilelang_qsa_support(q_64, k_64_fp8, k_64_fp8)
            self.assertFalse(ok)
            self.assertIn("128", reason)

            q_64h = _fake_cuda_tensor((8, 64, 256), torch.bfloat16)
            k_1h = _fake_cuda_tensor((1024, 1, 256), torch.bfloat16)
            ok, reason = check_tilelang_qsa_support(q_64h, k_1h, k_1h)
            self.assertFalse(ok)
            self.assertIn("32", reason)

            k_large = _fake_cuda_tensor((8_000_000, 2, 256), torch.float8_e4m3fn)
            self.assertEqual(
                check_tilelang_qsa_support(q_bf16, k_large, k_large), (True, None)
            )
            k_max = _fake_cuda_tensor((MAX_SLOTS, 2, 256), torch.bfloat16)
            self.assertEqual(
                check_tilelang_qsa_support(q_bf16, k_max, k_max), (True, None)
            )
            k_huge = _fake_cuda_tensor((MAX_SLOTS + 1, 2, 256), torch.bfloat16)
            ok, reason = check_tilelang_qsa_support(q_bf16, k_huge, k_huge)
            self.assertFalse(ok)
            self.assertIn(str(MAX_SLOTS), reason)

        with patch(
            "sglang.kernels.ops.attention.qsa.tilelang.op.is_available",
            return_value=False,
        ):
            ok, reason = check_tilelang_qsa_support(q_bf16, k_bf16, v_bf16)
            self.assertFalse(ok)
            self.assertIn("PPU1.5", reason)
            self.assertEqual(
                check_tilelang_qsa_support(q_bf16, k_bf16, v_bf16, check_backend=False),
                (True, None),
            )

    def test_runtime_tilelang_qsa_gate(self):
        q = _fake_cuda_tensor((4, 16, 256), torch.bfloat16)
        k = _fake_cuda_tensor((1024, 2, 256), torch.bfloat16)
        layer = NS(tp_q_head_num=16, head_dim=256)

        with envs.SGLANG_SAIL_QSA_TILELANG_SPARSE_ATTN.override(False):
            self.assertFalse(qsa_tilelang.tilelang_qsa_supported(q, layer, k, k))

        with (
            envs.SGLANG_SAIL_QSA_TILELANG_SPARSE_ATTN.override(True),
            patch.object(qsa_tilelang, "is_sail", return_value=True),
            patch.object(
                qsa_tilelang, "is_batch_invariant_mode_enabled", return_value=False
            ),
            patch(
                "sglang.kernels.ops.attention.qsa.tilelang.op.is_available",
                return_value=True,
            ),
        ):
            self.assertTrue(qsa_tilelang.tilelang_qsa_supported(q, layer, k, k))
            self.assertFalse(
                qsa_tilelang.tilelang_qsa_supported(
                    q, layer, k, k, has_kv_shard_pool=True
                )
            )
            bad_layer = NS(tp_q_head_num=8, head_dim=256)
            self.assertFalse(qsa_tilelang.tilelang_qsa_supported(q, bad_layer, k, k))

        with (
            envs.SGLANG_SAIL_QSA_TILELANG_SPARSE_ATTN.override(True),
            patch.object(qsa_tilelang, "is_sail", return_value=True),
            patch.object(
                qsa_tilelang, "is_batch_invariant_mode_enabled", return_value=True
            ),
            patch(
                "sglang.kernels.ops.attention.qsa.tilelang.op.is_available",
                return_value=True,
            ),
        ):
            self.assertFalse(qsa_tilelang.tilelang_qsa_supported(q, layer, k, k))

    def test_decode_and_verify_heuristic_levers(self):
        # Lever 1: explicit single-query decode uses block_q=1 for FP8 and BF16
        # at both small and large (>512) batch sizes, across tuned & untuned ratios.
        for kv_dtype in (torch.float8_e4m3fn, torch.bfloat16):
            for num_q_heads, num_kv_heads in ((24, 2), (16, 2), (6, 1), (16, 1)):
                for num_queries in (1, 4, 8, 16, 32, 48, 64, 128, 256, 513, 1024, 2048):
                    cfg = get_optimal_configs(
                        num_q_heads,
                        num_kv_heads,
                        num_queries,
                        kv_dtype,
                        queries_per_req=1,
                    )
                    self.assertEqual(cfg.block_q, 1)

        # Lever 3: FP8 verify uses block_q=1 at low concurrency (kvq<=64),
        # block_q=2 + stages=2 at kvq=256 (q=128) and kvq=384 (q=192).
        cfg_q4 = get_optimal_configs(24, 2, 4, torch.float8_e4m3fn, queries_per_req=4)
        self.assertEqual(
            (cfg_q4.block_q, cfg_q4.threads, cfg_q4.stages, cfg_q4.num_splits),
            (1, 256, 3, 4),
        )
        cfg_q16 = get_optimal_configs(24, 2, 16, torch.float8_e4m3fn, queries_per_req=4)
        self.assertEqual(
            (cfg_q16.block_q, cfg_q16.threads, cfg_q16.stages, cfg_q16.num_splits),
            (1, 256, 3, 1),
        )
        cfg_q32 = get_optimal_configs(24, 2, 32, torch.float8_e4m3fn, queries_per_req=4)
        self.assertEqual(
            (cfg_q32.block_q, cfg_q32.block_n, cfg_q32.threads, cfg_q32.stages),
            (1, 64, 128, 3),
        )
        cfg_q128 = get_optimal_configs(
            24, 2, 128, torch.float8_e4m3fn, queries_per_req=4
        )
        self.assertEqual(
            (cfg_q128.block_q, cfg_q128.block_n, cfg_q128.threads, cfg_q128.stages),
            (2, 64, 128, 2),
        )
        cfg_q192 = get_optimal_configs(
            24, 2, 192, torch.float8_e4m3fn, queries_per_req=4
        )
        self.assertEqual(
            (cfg_q192.block_q, cfg_q192.block_n, cfg_q192.threads, cfg_q192.stages),
            (2, 64, 256, 2),
        )

    def test_resolve_paged_tilelang_qsa_args(self):
        req_pool = torch.zeros(4, dtype=torch.int32)
        eager_table = torch.zeros((4, 16), dtype=torch.int32)
        graph_table = torch.ones((4, 16), dtype=torch.int32)
        cases = [
            ("decode", False, NS(draft_token_num=1), None, 1, "decode"),
            ("decode", True, NS(draft_token_num=1), None, 1, "decode-graph"),
            ("target_verify", False, NS(draft_token_num=4), None, 4, "target_verify"),
            (
                "target_verify",
                True,
                NS(draft_token_num=3),
                None,
                3,
                "target_verify-graph",
            ),
            (
                "draft_extend",
                True,
                NS(num_tokens_per_req=4),
                None,
                4,
                "draft_extend-graph",
            ),
            (
                "draft_extend",
                False,
                NS(num_tokens_per_req=-1, extend_seq_lens_cpu=[4, 4]),
                [2, 2],
                4,
                "draft_extend",
            ),
            (
                "draft_extend",
                False,
                NS(num_tokens_per_req=-1),
                [3, 3, 3],
                3,
                "draft_extend",
            ),
            ("draft_extend", False, NS(draft_token_num=4), None, 1, "draft_extend"),
        ]
        for (
            mode_kind,
            is_graph,
            spec_info,
            extend_lens,
            expected_qpr,
            expected_tag,
        ) in cases:
            with self.subTest(
                mode_kind=mode_kind,
                is_graph=is_graph,
                expected_qpr=expected_qpr,
            ):
                batch = NS(
                    forward_mode=_fake_mode(mode_kind),
                    spec_info=spec_info,
                    extend_seq_lens_cpu=extend_lens,
                )
                meta = NS(
                    is_cuda_graph=is_graph,
                    req_to_token=graph_table if is_graph else None,
                    row_req_pool_indices=req_pool,
                )
                resolved = qsa_tilelang.resolve_paged_tilelang_qsa_args(
                    batch, meta, eager_table
                )
                self.assertIsNotNone(resolved)
                got_pool, got_table, got_qpr, got_tag = resolved
                self.assertIs(got_pool, req_pool)
                self.assertIs(got_table, graph_table if is_graph else eager_table)
                self.assertEqual(got_qpr, expected_qpr)
                self.assertEqual(got_tag, expected_tag)

    def test_resolve_paged_missing_mapping_behavior(self):
        batch = NS(forward_mode=_fake_mode("decode"), spec_info=None)
        eager_meta = NS(
            is_cuda_graph=False, req_to_token=None, row_req_pool_indices=None
        )
        self.assertIsNone(
            qsa_tilelang.resolve_paged_tilelang_qsa_args(batch, eager_meta, None)
        )

        graph_meta = NS(
            is_cuda_graph=True, req_to_token=None, row_req_pool_indices=None
        )
        with self.assertRaisesRegex(RuntimeError, "live request-to-token mapping"):
            qsa_tilelang.resolve_paged_tilelang_qsa_args(batch, graph_meta, None)

    def test_forward_compile_fallback(self):
        q = torch.zeros((4, 24, 256), dtype=torch.bfloat16)
        k = torch.zeros((1024, 2, 256), dtype=torch.float8_e4m3fn)
        v = torch.zeros((1024, 2, 256), dtype=torch.float8_e4m3fn)
        indices = torch.zeros((4, 2051), dtype=torch.int32)
        t2b = torch.zeros((4,), dtype=torch.int32)
        req_pool = torch.zeros((1,), dtype=torch.int32)
        req_to_token = torch.zeros((4, 64), dtype=torch.int32)
        layer = NS(scaling=0.0625)

        # Empty FP8 input always returns BF16 zeros.
        q_empty = torch.zeros((0, 24, 256), dtype=torch.float8_e4m3fn)
        idx_empty = torch.zeros((0, 2051), dtype=torch.int32)
        empty_out = qsa_tilelang.forward_tilelang_qsa_sparse(
            q_empty, k, v, layer, idx_empty, t2b[:0], req_pool, req_to_token, tag="t"
        )
        self.assertIsNotNone(empty_out)
        self.assertEqual(empty_out.dtype, torch.bfloat16)
        self.assertEqual(tuple(empty_out.shape), (0, 24 * 256))

        # Stub GPU implementation modules in sys.modules before patching so this
        # CPU-registered test never imports TileLang on CPU-only environments.
        def _gpu_module_stubs(attn_fn, prep_fn):
            attn_mod = ModuleType(
                "sglang.kernels.ops.attention.qsa.tilelang.attention_kernel"
            )
            attn_mod.sparse_qsa_attention = attn_fn
            prep_mod = ModuleType(
                "sglang.kernels.ops.attention.qsa.tilelang.prepare_kernel"
            )
            prep_mod.prepare_indices = prep_fn
            return {
                attn_mod.__name__: attn_mod,
                prep_mod.__name__: prep_mod,
            }

        # Compile-time AssertionError inside sparse_qsa_attention falls back cleanly
        # without launching prepare_indices.
        prep_calls = []

        def _raise_assert(*_a, **_kw):
            raise AssertionError("simulated pv_m_warps assert")

        def _record_prep(*_a, **_kw):
            prep_calls.append(1)

        with (
            patch.dict(sys.modules, _gpu_module_stubs(_raise_assert, _record_prep)),
            patch(
                "sglang.kernels.ops.attention.qsa.tilelang.op._get_ppu_backend",
                return_value=({"kind": "ppu", "arch": "ppu_15"}, object()),
            ),
            patch(
                "sglang.kernels.ops.attention.qsa.tilelang.op._validate_sparse_qsa_inputs",
                return_value=None,
            ),
        ):
            out = qsa_tilelang.forward_tilelang_qsa_sparse(
                q, k, v, layer, indices, t2b, req_pool, req_to_token, tag="t"
            )
        self.assertIsNone(out)
        self.assertEqual(len(prep_calls), 0)

        # OOM during compile must propagate (not be swallowed).
        def _raise_oom(*_a, **_kw):
            raise torch.cuda.OutOfMemoryError("oom")

        with (
            patch.dict(sys.modules, _gpu_module_stubs(_raise_oom, _record_prep)),
            patch(
                "sglang.kernels.ops.attention.qsa.tilelang.op._get_ppu_backend",
                return_value=({"kind": "ppu", "arch": "ppu_15"}, object()),
            ),
            patch(
                "sglang.kernels.ops.attention.qsa.tilelang.op._validate_sparse_qsa_inputs",
                return_value=None,
            ),
        ):
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                qsa_tilelang.forward_tilelang_qsa_sparse(
                    q, k, v, layer, indices, t2b, req_pool, req_to_token, tag="t"
                )

        # Post-compile execution RuntimeError must propagate (not be swallowed),
        # both during prepare_indices and during attn_kernel launch.
        def _raise_runtime(*_a, **_kw):
            raise RuntimeError("post-launch cuda error")

        with (
            patch.dict(
                sys.modules,
                _gpu_module_stubs(
                    lambda *_a, **_kw: lambda *a, **kw: None, _raise_runtime
                ),
            ),
            patch(
                "sglang.kernels.ops.attention.qsa.tilelang.op._get_ppu_backend",
                return_value=({"kind": "ppu", "arch": "ppu_15"}, object()),
            ),
            patch(
                "sglang.kernels.ops.attention.qsa.tilelang.op._validate_sparse_qsa_inputs",
                return_value=None,
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "post-launch cuda error"):
                qsa_tilelang.forward_tilelang_qsa_sparse(
                    q, k, v, layer, indices, t2b, req_pool, req_to_token, tag="t"
                )

        def _fake_prep_ok(*_a, **_kw):
            return (
                torch.zeros((4, 32), dtype=torch.int32),
                torch.zeros((4, 32), dtype=torch.int16),
                torch.zeros((4,), dtype=torch.int32),
            )

        with (
            patch.dict(
                sys.modules,
                _gpu_module_stubs(lambda *_a, **_kw: _raise_runtime, _fake_prep_ok),
            ),
            patch(
                "sglang.kernels.ops.attention.qsa.tilelang.op._get_ppu_backend",
                return_value=({"kind": "ppu", "arch": "ppu_15"}, object()),
            ),
            patch(
                "sglang.kernels.ops.attention.qsa.tilelang.op._validate_sparse_qsa_inputs",
                return_value=None,
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "post-launch cuda error"):
                qsa_tilelang.forward_tilelang_qsa_sparse(
                    q, k, v, layer, indices, t2b, req_pool, req_to_token, tag="t"
                )

    def test_incompatible_tilelang_api_triggers_compat_and_import_fallback(self):
        """Missing layout or PassConfigKey symbols disable is_available() and fall back cleanly."""
        from sglang.kernels.ops.attention.qsa.tilelang import common

        def _make_fake_tilelang(
            *,
            drop_layout_attr: str | None = None,
            drop_pass_key: str | None = None,
        ) -> dict[str, ModuleType]:
            tl_mod = ModuleType("tilelang")
            tl_mod.jit = lambda *a, **kw: lambda fn: fn
            tl_mod.cdiv = lambda a, b: (a + b - 1) // b
            pass_keys = {
                key: key
                for key in common._REQUIRED_PASS_CONFIG_KEYS
                if key != drop_pass_key
            }
            tl_mod.PassConfigKey = NS(**pass_keys)

            lang_mod = ModuleType("tilelang.language")
            tl_mod.language = lang_mod

            layout_mod = ModuleType("tilelang.layout")
            for attr in common._REQUIRED_LAYOUT_ATTRS:
                if attr != drop_layout_attr:
                    setattr(layout_mod, attr, object())
            tl_mod.layout = layout_mod

            return {
                "tilelang": tl_mod,
                "tilelang.language": lang_mod,
                "tilelang.layout": layout_mod,
            }

        # 1) Startup compatibility check via is_available().
        with (
            patch.object(
                common,
                "_get_ppu_backend",
                return_value=({"kind": "ppu", "arch": "ppu_15"}, object()),
            ),
            patch.dict(sys.modules, _make_fake_tilelang()),
        ):
            self.assertTrue(common.is_available())

        for drop_kwargs in (
            {"drop_layout_attr": "make_quarter_bank_swizzled_layout"},
            {"drop_pass_key": "TL_DISABLE_LDMAT_SWZL"},
            {"drop_pass_key": "TL_DISABLE_SAFE_MEMORY_ACCESS"},
        ):
            with (
                self.subTest(compat=drop_kwargs),
                patch.object(
                    common,
                    "_get_ppu_backend",
                    return_value=({"kind": "ppu", "arch": "ppu_15"}, object()),
                ),
                patch.dict(sys.modules, _make_fake_tilelang(**drop_kwargs)),
            ):
                self.assertFalse(common.is_available())

        # 2) Direct sparse_qsa_tilelang / forward_tilelang_qsa_sparse import-time fallback
        # when real attention_kernel / prepare_kernel modules load against an incompatible TileLang.
        q = torch.zeros((4, 24, 256), dtype=torch.bfloat16)
        k = torch.zeros((1024, 2, 256), dtype=torch.float8_e4m3fn)
        v = torch.zeros((1024, 2, 256), dtype=torch.float8_e4m3fn)
        indices = torch.zeros((4, 2051), dtype=torch.int32)
        t2b = torch.zeros((4,), dtype=torch.int32)
        req_pool = torch.zeros((1,), dtype=torch.int32)
        req_to_token = torch.zeros((4, 64), dtype=torch.int32)
        layer = NS(scaling=0.0625)

        attn_mod_name = "sglang.kernels.ops.attention.qsa.tilelang.attention_kernel"
        prep_mod_name = "sglang.kernels.ops.attention.qsa.tilelang.prepare_kernel"

        for drop_kwargs, expected_pattern in (
            (
                {"drop_layout_attr": "make_quarter_bank_swizzled_layout"},
                "make_quarter_bank_swizzled_layout",
            ),
            (
                {"drop_pass_key": "TL_DISABLE_LDMAT_SWZL"},
                "TL_DISABLE_LDMAT_SWZL",
            ),
            (
                {"drop_pass_key": "TL_DISABLE_SAFE_MEMORY_ACCESS"},
                "TL_DISABLE_SAFE_MEMORY_ACCESS",
            ),
        ):
            with (
                self.subTest(import_fallback=drop_kwargs),
                patch.dict(sys.modules, _make_fake_tilelang(**drop_kwargs)),
                patch(
                    "sglang.kernels.ops.attention.qsa.tilelang.op._get_ppu_backend",
                    return_value=({"kind": "ppu", "arch": "ppu_15"}, object()),
                ),
                patch(
                    "sglang.kernels.ops.attention.qsa.tilelang.op._validate_sparse_qsa_inputs",
                    return_value=None,
                ),
            ):
                sys.modules.pop(attn_mod_name, None)
                sys.modules.pop(prep_mod_name, None)
                with self.assertRaisesRegex(TileLangQSACompileError, expected_pattern):
                    sparse_qsa_tilelang(
                        q, k, v, indices, t2b, req_pool, req_to_token, 0.0625
                    )
                sys.modules.pop(attn_mod_name, None)
                sys.modules.pop(prep_mod_name, None)
                out = qsa_tilelang.forward_tilelang_qsa_sparse(
                    q, k, v, layer, indices, t2b, req_pool, req_to_token, tag="compat"
                )
                self.assertIsNone(out)

    def test_sm_scale_and_topk_limit_validation_and_fallback(self):
        q_fake = _fake_cuda_tensor((4, 24, 256), torch.bfloat16)
        k_fake = _fake_cuda_tensor((1024, 2, 256), torch.bfloat16)
        v_fake = _fake_cuda_tensor((1024, 2, 256), torch.bfloat16)
        t2b_fake = _fake_cuda_tensor((4,), torch.int32)
        req_pool_fake = _fake_cuda_tensor((1,), torch.int32)
        req_to_token_fake = _fake_cuda_tensor((4, 64), torch.int32)
        idx_ok = _fake_cuda_tensor((4, MAX_TOPK), torch.int32)

        # Valid positive finite scale and topk == MAX_TOPK pass validation.
        _validate_sparse_qsa_inputs(
            q_fake,
            k_fake,
            v_fake,
            idx_ok,
            t2b_fake,
            req_pool_fake,
            req_to_token_fake,
            sm_scale=0.0625,
        )

        # Nonpositive and non-finite sm_scale must be rejected before launch.
        for bad_scale in (
            0.0,
            -0.0,
            -0.0625,
            float("nan"),
            float("inf"),
            float("-inf"),
        ):
            with self.subTest(bad_scale=bad_scale):
                with self.assertRaisesRegex(ValueError, "sm_scale"):
                    _validate_sparse_qsa_inputs(
                        q_fake,
                        k_fake,
                        v_fake,
                        idx_ok,
                        t2b_fake,
                        req_pool_fake,
                        req_to_token_fake,
                        sm_scale=bad_scale,
                    )

        # topk above MAX_TOPK (including valid 8192+3=8195 QSA profile) must be rejected.
        for bad_topk in (MAX_TOPK + 1, 8195):
            idx_over = _fake_cuda_tensor((4, bad_topk), torch.int32)
            with self.subTest(bad_topk=bad_topk):
                with self.assertRaisesRegex(ValueError, "MAX_TOPK"):
                    _validate_sparse_qsa_inputs(
                        q_fake,
                        k_fake,
                        v_fake,
                        idx_over,
                        t2b_fake,
                        req_pool_fake,
                        req_to_token_fake,
                        sm_scale=0.0625,
                    )

        # Runtime wrapper and op fall back / raise TileLangQSACompileError before
        # allocating split workspaces or compiling GPU kernels.
        q = torch.zeros((4, 24, 256), dtype=torch.bfloat16)
        k = torch.zeros((1024, 2, 256), dtype=torch.bfloat16)
        v = torch.zeros((1024, 2, 256), dtype=torch.bfloat16)
        t2b = torch.zeros((4,), dtype=torch.int32)
        req_pool = torch.zeros((1,), dtype=torch.int32)
        req_to_token = torch.zeros((4, 64), dtype=torch.int32)
        idx_valid = torch.zeros((4, 2051), dtype=torch.int32)
        idx_8195 = torch.zeros((4, 8195), dtype=torch.int32)

        def _fail_if_called(*_a, **_kw):
            raise AssertionError("should not allocate workspace or compile kernels")

        attn_mod = ModuleType(
            "sglang.kernels.ops.attention.qsa.tilelang.attention_kernel"
        )
        attn_mod.sparse_qsa_attention = _fail_if_called
        prep_mod = ModuleType(
            "sglang.kernels.ops.attention.qsa.tilelang.prepare_kernel"
        )
        prep_mod.prepare_indices = _fail_if_called
        stubs = {attn_mod.__name__: attn_mod, prep_mod.__name__: prep_mod}

        with (
            patch.dict(sys.modules, stubs),
            patch(
                "sglang.kernels.ops.attention.qsa.tilelang.op._get_ppu_backend",
                return_value=({"kind": "ppu", "arch": "ppu_15"}, object()),
            ),
            patch(
                "sglang.kernels.ops.attention.qsa.tilelang.op.check_tilelang_qsa_support",
                return_value=(True, None),
            ),
            patch.object(
                qsa_tilelang, "get_split_workspace", side_effect=_fail_if_called
            ),
        ):
            for bad_scale in (0.0, -0.1, float("nan"), float("inf")):
                out = qsa_tilelang.forward_tilelang_qsa_sparse(
                    q,
                    k,
                    v,
                    NS(scaling=bad_scale),
                    idx_valid,
                    t2b,
                    req_pool,
                    req_to_token,
                    tag="bad-scale",
                )
                self.assertIsNone(out)
                with self.assertRaisesRegex(TileLangQSACompileError, "sm_scale"):
                    sparse_qsa_tilelang(
                        q,
                        k,
                        v,
                        idx_valid,
                        t2b,
                        req_pool,
                        req_to_token,
                        bad_scale,
                    )

            out_over = qsa_tilelang.forward_tilelang_qsa_sparse(
                q,
                k,
                v,
                NS(scaling=0.0625),
                idx_8195,
                t2b,
                req_pool,
                req_to_token,
                tag="over-topk",
            )
            self.assertIsNone(out_over)
            with self.assertRaisesRegex(TileLangQSACompileError, "MAX_TOPK"):
                sparse_qsa_tilelang(
                    q,
                    k,
                    v,
                    idx_8195,
                    t2b,
                    req_pool,
                    req_to_token,
                    0.0625,
                )

        # Prepare SMEM helper & global side-mask scratch decision checks:
        # 1) BF16 prefill block_q=10, topk=2051 with side_mask spills mask to global scratch.
        self.assertTrue(
            prepare_uses_mask_scratch(2051, 10, 1024, 2048, pack_mask=False)
        )
        self.assertLessEqual(
            estimate_prepare_smem_bytes(2051, 10, 1024, 2048, pack_mask=False),
            MAX_SMEM_BYTES,
        )
        # 2) When union_list alone exceeds MAX_SMEM_BYTES, prepare_uses_mask_scratch
        # must still return True (not misclassify 0 == 0 as shared_mask=True).
        self.assertTrue(
            prepare_uses_mask_scratch(8195, 10, 1024, 2048, pack_mask=False)
        )
        self.assertGreater(
            estimate_prepare_smem_bytes(8195, 10, 1024, 2048, pack_mask=True),
            MAX_SMEM_BYTES,
        )
        # 3) Direct prepare call with block_q=16 and topk=MAX_TOPK exceeds SMEM budget.
        self.assertGreater(
            estimate_prepare_smem_bytes(MAX_TOPK, 16, 1024, 4096, pack_mask=True),
            MAX_SMEM_BYTES,
        )

    def test_package_prepare_indices_export_stays_callable(self):
        from sglang.kernels.ops.attention.qsa import tilelang as tl_pkg

        def _fake_prepare(*_a, **_kw):
            return None

        prep_mod = ModuleType(
            "sglang.kernels.ops.attention.qsa.tilelang.prepare_kernel"
        )
        prep_mod.prepare_indices = _fake_prepare
        with patch.dict(sys.modules, {prep_mod.__name__: prep_mod}):
            first = tl_pkg.prepare_indices
            second = tl_pkg.prepare_indices
            from sglang.kernels.ops.attention.qsa.tilelang import (
                prepare_indices as imported_prepare,
            )

            self.assertIs(first, _fake_prepare)
            self.assertIs(second, _fake_prepare)
            self.assertIs(imported_prepare, _fake_prepare)
            self.assertTrue(callable(imported_prepare))

    def test_infer_queries_per_req_unequal_short_prefill(self):
        from sglang.kernels.ops.attention.qsa.tilelang.op import _infer_queries_per_req

        self.assertEqual(_infer_queries_per_req(201, 2, None), 100)
        self.assertEqual(_infer_queries_per_req(4, 4, None), 1)
        self.assertEqual(_infer_queries_per_req(16, 4, None), 4)
        self.assertIsNone(_infer_queries_per_req(1024, 2, None))

    def test_split_workspace_runtime_ownership_and_exports(self):
        import ast
        from pathlib import Path

        from sglang.kernels.ops.attention.qsa import tilelang as tl_pkg
        from sglang.kernels.ops.attention.qsa.tilelang import op

        # Stateless buffer allocation lives in op; stateful workspace ownership
        # lives in the QSA runtime module (srt/layers/attention/qsa/qsa_tilelang.py).
        self.assertIs(tl_pkg.split_buffers, op.split_buffers)
        self.assertIs(tl_pkg.split_buffer_shapes, op.split_buffer_shapes)
        self.assertEqual(MAX_SLOTS, 1 << (31 - _SIDE_MASK_QUERY_BITS))
        self.assertEqual(
            op.split_buffer_shapes(4, 24, 2, 256, 2, 4),
            ((2, 2, 4, 24), (2, 2, 4, 24, 256), (2, 2)),
        )
        with self.assertRaises(ValueError):
            op.split_buffer_shapes(4, 24, 2, 256, 2, 3)
        for moved in (
            "_SPLIT_WORKSPACES",
            "SplitWorkspace",
            "get_split_workspace",
            "clear_split_workspaces",
        ):
            self.assertFalse(hasattr(op, moved))
            self.assertFalse(hasattr(tl_pkg, moved))

        kernel_path = Path(op.__file__).with_name("attention_kernel.py")
        tree = ast.parse(kernel_path.read_text())
        top_defs = {
            node.name
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }
        self.assertEqual(top_defs, {"sparse_qsa_attention"})

        self.assertEqual(
            op.split_buffers(8, 24, 2, 256, 1, 1, torch.device("cpu")),
            (None, None, None, None),
        )
        p_max, p_sum, p_acc, counters = op.split_buffers(
            4, 24, 2, 256, 2, 4, torch.device("cpu")
        )
        self.assertEqual(tuple(p_max.shape), (2, 2, 4, 24))
        self.assertEqual(tuple(p_sum.shape), (2, 2, 4, 24))
        self.assertEqual(tuple(p_acc.shape), (2, 2, 4, 24, 256))
        self.assertEqual(tuple(counters.shape), (2, 2))
        self.assertEqual(int(counters.sum().item()), 0)

        with self.assertRaises(ValueError):
            op.split_buffers(4, 24, 2, 256, 2, 3, torch.device("cpu"))
        with self.assertRaises(ValueError):
            op._validate_split_partials(
                (p_max, p_sum, p_acc, counters.to(torch.float32)),
                queries=4,
                num_q_heads=24,
                num_kv_heads=2,
                head_dim=256,
                block_q=2,
                num_splits=4,
                device=torch.device("cpu"),
            )

        qsa_tilelang.clear_split_workspaces()
        try:
            with (
                patch("torch.cuda.current_device", return_value=0),
                patch("torch.cuda.current_stream", return_value=NS(cuda_stream=1234)),
                patch("torch.cuda.is_current_stream_capturing", return_value=False),
            ):
                ws1 = qsa_tilelang.get_split_workspace(
                    4, 24, 2, 256, 2, 4, torch.device("cpu")
                )
                ws2 = qsa_tilelang.get_split_workspace(
                    2, 24, 2, 256, 2, 4, torch.device("cpu")
                )
                self.assertEqual(ws1[0].data_ptr(), ws2[0].data_ptr())
                self.assertEqual(tuple(ws2[0].shape), (1, 2, 4, 24))
                self.assertIn(
                    qsa_tilelang._EAGER_SPLIT_WORKSPACES_KEY, get_resources().buffers
                )
                self.assertEqual(
                    qsa_tilelang.get_split_workspace(
                        4, 24, 2, 256, 2, 1, torch.device("cpu")
                    ),
                    (None, None, None, None),
                )
            with (
                patch("torch.cuda.current_device", return_value=0),
                patch("torch.cuda.current_stream", return_value=NS(cuda_stream=1234)),
                patch("torch.cuda.is_current_stream_capturing", return_value=True),
            ):
                # Even when the eager cache on the same stream already fits, capture
                # must return graph-private buffers so later growth/reset/cross-stream
                # replay cannot invalidate or race with captured graph addresses.
                ws_cap_same = qsa_tilelang.get_split_workspace(
                    2, 24, 2, 256, 2, 4, torch.device("cpu")
                )
                self.assertEqual(tuple(ws_cap_same[0].shape), (1, 2, 4, 24))
                for cap_t, eager_t in zip(ws_cap_same, ws1):
                    self.assertNotEqual(cap_t.data_ptr(), eager_t.data_ptr())
            with (
                patch("torch.cuda.current_device", return_value=0),
                patch("torch.cuda.current_stream", return_value=NS(cuda_stream=5678)),
                patch("torch.cuda.is_current_stream_capturing", return_value=True),
            ):
                ws_cap = qsa_tilelang.get_split_workspace(
                    4, 24, 2, 256, 2, 4, torch.device("cpu")
                )
                self.assertEqual(tuple(ws_cap[0].shape), (2, 2, 4, 24))
                self.assertNotIn(
                    (0, 5678),
                    get_resources().buffers.get(
                        qsa_tilelang._EAGER_SPLIT_WORKSPACES_KEY, {}
                    ),
                )
            # reset_context() releases runtime-owned eager split workspaces.
            reset_context()
            self.assertNotIn(
                qsa_tilelang._EAGER_SPLIT_WORKSPACES_KEY, get_resources().buffers
            )
        finally:
            qsa_tilelang.clear_split_workspaces()

        # Backend-owned SplitWorkspace: reuses pre-warmed buffers during capture,
        # retains superseded buffers on growth, and is unaffected by reset_context().
        ws_owner = qsa_tilelang.SplitWorkspace(min_stat_elems=16, min_cnt_elems=4)
        with patch("torch.cuda.is_current_stream_capturing", return_value=False):
            g1 = ws_owner.get(2, 24, 2, 256, 1, 2, torch.device("cpu"))
        with patch("torch.cuda.is_current_stream_capturing", return_value=True):
            g1_cap = ws_owner.get(2, 24, 2, 256, 1, 2, torch.device("cpu"))
            self.assertEqual(g1_cap[0].data_ptr(), g1[0].data_ptr())
            # Uncached overflow during capture falls back to graph-private buffers.
            g_overflow = ws_owner.get(8, 24, 2, 256, 1, 8, torch.device("cpu"))
            self.assertNotEqual(g_overflow[0].data_ptr(), g1[0].data_ptr())
            self.assertEqual(len(ws_owner._retained), 0)
        with patch("torch.cuda.is_current_stream_capturing", return_value=False):
            g2 = ws_owner.get(8, 24, 2, 256, 1, 8, torch.device("cpu"))
            self.assertNotEqual(g2[0].data_ptr(), g1[0].data_ptr())
            self.assertEqual(len(ws_owner._retained), 1)
            self.assertEqual(ws_owner._retained[0][0].data_ptr(), g1[0].data_ptr())
        reset_context()
        self.assertIsNotNone(ws_owner._current)
        self.assertEqual(len(ws_owner._retained), 1)

    def test_kernel_registration_and_capabilities(self):
        import sglang.kernels as K
        from sglang.kernels import KernelBackend, PlatformInfo

        spec = K.select_kernel(
            "attention.sparse_qsa_tilelang", backend=KernelBackend.TILELANG
        )
        self.assertEqual(
            spec.target,
            "sglang.kernels.ops.attention.qsa.tilelang.op:sparse_qsa_tilelang",
        )
        zw_sm89 = PlatformInfo(
            device_type="cuda",
            cuda_arch_major=8,
            cuda_arch_minor=9,
            cuda_device_name="ZW-M890P",
        )
        nv_sm89 = PlatformInfo(
            device_type="cuda",
            cuda_arch_major=8,
            cuda_arch_minor=9,
            cuda_device_name="NVIDIA L40S",
        )
        cpu = PlatformInfo(device_type="cpu")
        self.assertTrue(K.capabilities_satisfied(spec.capabilities, zw_sm89))
        self.assertFalse(K.capabilities_satisfied(spec.capabilities, nv_sm89))
        self.assertFalse(K.capabilities_satisfied(spec.capabilities, cpu))

        # DEFAULT_PRIORITY includes TILELANG for automatic BaseFusedOp dispatch.
        import sglang.kernels.fused_op as fo

        class _TileLangAutoOp(fo.BaseFusedOp):
            op = "test.qsa_tilelang_auto"
            capabilities = {KernelBackend.TILELANG: spec.capabilities}

            def forward_native(self, x):
                return x

            def forward_tilelang(self, x):
                return x + 1

        self.assertIn(KernelBackend.TILELANG, fo.DEFAULT_PRIORITY)
        with patch.object(fo, "_platform", return_value=zw_sm89):
            op_ppu = _TileLangAutoOp()
            self.assertIs(op_ppu.auto_selected_backend(), KernelBackend.TILELANG)
            self.assertEqual(op_ppu(torch.tensor(1)).item(), 2)
        with patch.object(fo, "_platform", return_value=nv_sm89):
            op_nv = _TileLangAutoOp()
            self.assertIsNone(op_nv.auto_selected_backend())
            self.assertEqual(op_nv(torch.tensor(1)).item(), 1)

    def test_paged_attention_tilelang_gate_on_bare_backend(self):
        """Disabled TileLang gate must not read optional attributes on stub backends."""
        from sglang.srt.layers.attention import qwen_sparse_attn_backend as qsa

        k = torch.zeros(4, 1, 256, dtype=torch.bfloat16)
        cache = NS(view=NS(), key=lambda: k, value=lambda: k, kv=lambda: (k, k))
        backend = qsa.QwenSparseAttnBackend()
        backend.token_to_kv_pool = NS(layer_router=NS(read=lambda _: cache))
        backend._resolve_metadata = lambda _: NS()
        backend._expand_block_indices = lambda idx, _: idx
        backend._fa3_qsa_supported = lambda *a, **kw: False
        marker = object()
        backend._forward_trtllm_sparse = lambda *a, **kw: marker

        q = _fake_cuda_tensor((1, 4, 256), torch.bfloat16)
        indices = torch.zeros((1, 4), dtype=torch.int32)
        layer = NS(layer_id=0)

        with (
            envs.SGLANG_SAIL_QSA_TILELANG_SPARSE_ATTN.override(False),
            patch.object(qsa, "_is_npu", False),
            patch.object(qsa, "_resolve_trtllm_sparse_decode", return_value=object()),
            patch.object(
                qsa,
                "forward_paged_tilelang_qsa",
                side_effect=AssertionError("must not run when disabled"),
            ),
        ):
            out = backend._forward_paged_attention(q, layer, None, indices)
            self.assertIs(out, marker)

        backend._resolve_metadata = lambda _: NS(is_cuda_graph=True)
        with (
            envs.SGLANG_SAIL_QSA_TILELANG_SPARSE_ATTN.override(True),
            patch.object(qsa, "_is_npu", False),
            patch.object(qsa, "_resolve_trtllm_sparse_decode", return_value=object()),
            patch.object(
                qsa, "forward_paged_tilelang_qsa", return_value=None
            ) as mock_tl,
        ):
            out = backend._forward_paged_attention(q, layer, None, indices)
            self.assertIs(out, marker)
            mock_tl.assert_called_once()
            self.assertIsNone(mock_tl.call_args.kwargs["req_to_token_table"])
            self.assertFalse(mock_tl.call_args.kwargs["has_kv_shard_pool"])
            self.assertIsNotNone(mock_tl.call_args.kwargs["split_workspace"])


if __name__ == "__main__":
    unittest.main()
