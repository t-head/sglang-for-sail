import ast
import gc
import pathlib
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.kernels.plugin_kernels.sinian_ops import (
    PackedBF16_12Bit,
    gemm_bf16_w12bit,
    pack_dense,
    supports_dense_shape,
    unpack_dense,
    verify_12bit_accuracy,
)
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail import bf16_12bit_weights as sail_12bit
from sglang.srt.hardware_backend.sail.bf16_12bit_weights import (
    clear_sail_12bit_dense_cache,
    is_sail_12bit_bf16_enabled,
    is_sail_12bit_dense_shape,
    prepack_sail_12bit_dense,
    try_sail_12bit_dense,
    try_sail_12bit_dense_alloc,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.quantization.unquant import (
    UnquantizedEmbeddingMethod,
    UnquantizedLinearMethod,
    bf16_gemm_dispatch,
)
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    _unsupported_derived_weight_cache_error,
)
from sglang.srt.utils import get_device_sm, is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=90, suite="extra-test-1-gpu-ppu")


class TestSinianOpsStandaloneIsolation(CustomTestCase):
    def test_zero_sglang_srt_imports(self):
        """Ensure sinian_ops stays strictly framework-agnostic for standalone extraction."""
        pkg_dir = (
            pathlib.Path(__file__).resolve().parents[3]
            / "python"
            / "sglang"
            / "kernels"
            / "plugin_kernels"
            / "sinian_ops"
        )
        py_files = sorted(pkg_dir.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 4)
        for py_file in py_files:
            tree = ast.parse(py_file.read_text(), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(
                            alias.name.startswith("sglang.srt"),
                            f"{py_file.name} must not import {alias.name}",
                        )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(
                        node.module.startswith("sglang.srt"),
                        f"{py_file.name} must not import from {node.module}",
                    )


@unittest.skipUnless(
    torch.cuda.is_available() and is_sail() and get_device_sm() >= 89,
    "Requires Sail/PPU SM89+ device",
)
class TestSinianOpsBf1612BitDense(CustomTestCase):
    def tearDown(self):
        clear_sail_12bit_dense_cache()

    def test_opt_in_flag_default_off_and_batch_invariant_guard(self):
        self.assertIs(envs.SGLANG_OPT_SAIL_12BIT_BF16_WEIGHTS.default, False)
        with envs.SGLANG_OPT_SAIL_12BIT_BF16_WEIGHTS.override(False):
            self.assertFalse(is_sail_12bit_bf16_enabled())
            x = torch.randn((4, 4096), dtype=torch.bfloat16, device="cuda")
            w = torch.randn((8192, 4096), dtype=torch.bfloat16, device="cuda") * 0.02
            out = torch.empty((4, 8192), dtype=torch.bfloat16, device="cuda")
            self.assertFalse(try_sail_12bit_dense(x, w, out))

        with envs.SGLANG_OPT_SAIL_12BIT_BF16_WEIGHTS.override(True):
            with patch(
                "sglang.srt.hardware_backend.sail.bf16_12bit_weights.is_batch_invariant_mode_enabled",
                return_value=True,
            ):
                self.assertFalse(is_sail_12bit_bf16_enabled())
            # Online weight updates must be rejected rank-uniformly even on SM80 PPU ranks
            with patch(
                "torch.cuda.get_device_capability",
                return_value=(8, 0),
            ):
                err = _unsupported_derived_weight_cache_error(None)
                self.assertIsNotNone(err)
                self.assertIn("SGLANG_OPT_SAIL_12BIT_BF16_WEIGHTS", err)

            # Memory-saver weight release without CPU backup must be rejected before pause
            from types import SimpleNamespace

            from sglang.srt.managers.io_struct import ReleaseMemoryOccupationReqInput
            from sglang.srt.managers.scheduler_components.weight_updater import (
                SchedulerWeightUpdaterManager,
            )

            updater = object.__new__(SchedulerWeightUpdaterManager)
            updater.scheduler = None
            updater.is_fully_idle = lambda **kwargs: True
            updater.tp_cpu_group = None
            updater.offload_tags = set()
            updater.memory_saver_adapter = SimpleNamespace(
                pause=lambda *a, **k: (_ for _ in ()).throw(
                    AssertionError("pause must not be called")
                )
            )
            with (
                patch("torch.distributed.all_reduce", lambda *a, **k: None),
                patch(
                    "sglang.srt.runtime_context.get_exec",
                    return_value=SimpleNamespace(
                        features=SimpleNamespace(enable_weights_cpu_backup=False)
                    ),
                ),
            ):
                res = updater.release_memory_occupation(
                    ReleaseMemoryOccupationReqInput(tags=["weights"])
                )
                self.assertFalse(res.success)
                self.assertIn("SGLANG_OPT_SAIL_12BIT_BF16_WEIGHTS", res.message)

    def test_standalone_library_pack_unpack_and_accuracy_gate(self):
        torch.manual_seed(0)
        w_ok = torch.randn((256, 256), dtype=torch.bfloat16, device="cuda") * 0.02
        w_ok[:, ::17] = 0.0
        self.assertTrue(verify_12bit_accuracy(w_ok))
        # Non-contiguous transposed input must succeed cleanly
        self.assertTrue(verify_12bit_accuracy(w_ok.T))

        # Inf / NaN weights must always be rejected (never bypassed via rel_l2=0)
        w_inf = torch.full((256, 256), 1e-4, dtype=torch.bfloat16, device="cuda")
        w_inf[0, 0] = float("inf")
        self.assertFalse(verify_12bit_accuracy(w_inf))
        w_nan = w_ok.clone()
        w_nan[0, 0] = float("nan")
        self.assertFalse(verify_12bit_accuracy(w_nan))

        # Zero-sized tensors (both N==0 and K==0) must be rejected cleanly without crashing
        for bad_shape in [(0, 256), (16, 0), (0, 0)]:
            w_zero = torch.empty(bad_shape, dtype=torch.bfloat16, device="cuda")
            self.assertFalse(verify_12bit_accuracy(w_zero))
            self.assertIsNone(pack_dense(w_zero, allow_small_shape=True))

        # Tiny finite BF16 sub-range values (~2**-80..2**-96) must not bypass rel_L2 via FP32 underflow
        w_tiny = torch.full((16, 256), 2.0**-94, dtype=torch.bfloat16, device="cuda")
        w_tiny[0, 0] = 2.0**-80
        w_tiny[0, 1] = 2.0**-96
        self.assertFalse(verify_12bit_accuracy(w_tiny))

        w_bad = torch.randn((256, 256), dtype=torch.bfloat16, device="cuda") * 0.05
        w_bad[:, 0] = 64.0
        self.assertFalse(verify_12bit_accuracy(w_bad))
        self.assertIsNone(pack_dense(w_bad, allow_small_shape=True))

        packed = pack_dense(w_ok, allow_small_shape=True)
        self.assertIsInstance(packed, PackedBF16_12Bit)
        unpacked = unpack_dense(packed)
        self.assertTrue(torch.equal(unpacked[:, ::17], torch.zeros_like(w_ok[:, ::17])))
        rel_l2 = (
            (unpacked.float() - w_ok.float()).norm()
            / w_ok.float().norm().clamp_min(1e-8)
        ).item()
        self.assertLess(rel_l2, 1e-4)

        # Edge-case gemm_bf16_w12bit guards: wrong out shape/dtype, M=0, 1D x, non-contiguous x
        x_1d = torch.randn((256,), dtype=torch.bfloat16, device="cuda") * 0.5
        out_1d = gemm_bf16_w12bit(x_1d, packed)
        self.assertIsNotNone(out_1d)
        self.assertEqual(tuple(out_1d.shape), (256,))
        x_nc = (
            torch.randn((256, 8), dtype=torch.bfloat16, device="cuda") * 0.5
        ).T  # [8, 256] non-contiguous
        out_nc = gemm_bf16_w12bit(x_nc, packed)
        self.assertIsNotNone(out_nc)
        self.assertGreater(
            F.cosine_similarity(
                torch.matmul(x_nc, w_ok.T).float().flatten(),
                out_nc.float().flatten(),
                dim=0,
            ).item(),
            0.9999,
        )
        self.assertIsNone(
            gemm_bf16_w12bit(
                torch.empty((0, 256), dtype=torch.bfloat16, device="cuda"), packed
            )
        )
        self.assertIsNone(
            gemm_bf16_w12bit(
                x_nc,
                packed,
                out=torch.empty((8, 256), dtype=torch.float32, device="cuda"),
            )
        )
        self.assertIsNone(
            gemm_bf16_w12bit(
                x_nc,
                packed,
                out=torch.empty((4, 512), dtype=torch.bfloat16, device="cuda"),
            )
        )
        # Contiguous out with 2-byte misaligned storage offset must fall back to temp+copy cleanly
        out_misaligned_raw = torch.empty(
            (8 * 256 + 1,), dtype=torch.bfloat16, device="cuda"
        )
        out_misaligned = out_misaligned_raw[1:].view(8, 256)
        self.assertNotEqual(out_misaligned.data_ptr() % 16, 0)
        res_misaligned = gemm_bf16_w12bit(x_nc, packed, out=out_misaligned)
        self.assertIs(res_misaligned, out_misaligned)
        self.assertTrue(torch.equal(res_misaligned, out_nc))

    def test_dense_k128_bias_gdn_lm_head_and_cuda_graph(self):
        torch.manual_seed(42)
        with envs.SGLANG_OPT_SAIL_12BIT_BF16_WEIGHTS.override(True):
            # Covers MLP, Split-K=4, GDN qkvzba (TP1 & TP2), lm_head
            shapes = [
                (1, 12288, 4096),
                (16, 12288, 4096),
                (4, 4096, 12288),  # Split-K=4 path
                (32, 4096, 12288),  # Split-K=4 path
                (1, 12352, 2048),  # Fused GDN qkvzba TP1 (N%64==0)
                (16, 6176, 2048),  # Fused GDN qkvzba TP2 (N%64==32, padded)
                (17, 12288, 4096),  # Non-BM-multiple M
                (16, 32768, 4096),  # Wide N / lm_head-like
                (33, 32768, 4096),  # Non-BM-multiple M > 32 BM=64 tile
                (63, 32768, 4096),  # Boundary M=63 BM=64 tile
                (64, 32768, 4096),  # M > 32 BM=64 tile
            ]
            self.assertFalse(is_sail_12bit_dense_shape(5120, 18944))
            # K%128-only shapes stay on native BF16 by default (zero regression)
            self.assertFalse(supports_dense_shape(4096, 3456))
            self.assertFalse(supports_dense_shape(4096, 4736))
            # Standalone sinian_ops still supports BK=128 via allow_small_shape=True
            w_k128 = (
                torch.randn((4096, 3456), dtype=torch.bfloat16, device="cuda") * 0.02
            )
            x_k128 = torch.randn((8, 3456), dtype=torch.bfloat16, device="cuda") * 0.5
            p_k128 = pack_dense(w_k128, allow_small_shape=True)
            self.assertIsNotNone(p_k128)
            out_k128 = gemm_bf16_w12bit(x_k128, p_k128)
            self.assertIsNotNone(out_k128)
            cos_k128 = F.cosine_similarity(
                torch.matmul(x_k128, w_k128.T).float().flatten(),
                out_k128.float().flatten(),
                dim=0,
            ).item()
            self.assertGreater(cos_k128, 0.9999)
            # Smaller TP-sharded shape (<24M weights) delegates M=32 to BF16
            x_tp2_32 = torch.randn((32, 2048), dtype=torch.bfloat16, device="cuda")
            w_tp2 = (
                torch.randn((6176, 2048), dtype=torch.bfloat16, device="cuda") * 0.02
            )
            self.assertIsNone(try_sail_12bit_dense_alloc(x_tp2_32, w_tp2))

            for m, n, k in shapes:
                self.assertTrue(is_sail_12bit_dense_shape(n, k))
                x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda") * 0.5
                w = torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * 0.02
                self.assertTrue(prepack_sail_12bit_dense(w))

                out_ref = torch.matmul(x, w.T)
                out_12 = try_sail_12bit_dense_alloc(x, w)
                self.assertIsNotNone(out_12, f"shape={(m, n, k)}")
                self.assertEqual(tuple(out_12.shape), (m, n))
                self.assertTrue(
                    out_12.is_contiguous(), f"non-contiguous output for {(m, n, k)}"
                )

                cos = F.cosine_similarity(
                    out_ref.float().flatten(), out_12.float().flatten(), dim=0
                ).item()
                rel_l2 = (
                    (out_12.float() - out_ref.float()).norm()
                    / out_ref.float().norm().clamp_min(1e-6)
                ).item()
                self.assertGreater(cos, 0.9999, f"shape={(m, n, k)} cos={cos}")
                self.assertLess(rel_l2, 5e-3, f"shape={(m, n, k)} rel_l2={rel_l2}")

            # Verify bias + ND out support via both standalone sinian_ops and bf16_gemm_dispatch
            x_b = torch.randn((8, 4096), dtype=torch.bfloat16, device="cuda") * 0.5
            w_b = torch.randn((12288, 4096), dtype=torch.bfloat16, device="cuda") * 0.02
            bias_b = torch.randn((12288,), dtype=torch.bfloat16, device="cuda") * 0.1
            ref_b = F.linear(x_b, w_b, bias_b)
            packed_b = pack_dense(w_b)
            out_b_lib = gemm_bf16_w12bit(x_b, packed_b, bias=bias_b)
            out_b_disp = bf16_gemm_dispatch(x_b, w_b, bias_b)
            for tag, out_b in [
                ("sinian_ops", out_b_lib),
                ("bf16_gemm_dispatch", out_b_disp),
            ]:
                cos_b = F.cosine_similarity(
                    ref_b.float().flatten(), out_b.float().flatten(), dim=0
                ).item()
                self.assertGreater(cos_b, 0.9999, f"{tag} bias cos={cos_b}")
            # ND out buffer copy_ safety (e.g. 3D [2, 4, 12288])
            out_nd = torch.empty((2, 4, 12288), dtype=torch.bfloat16, device="cuda")
            res_nd = gemm_bf16_w12bit(x_b.view(2, 4, 4096), packed_b, out=out_nd)
            self.assertIs(res_nd, out_nd)
            # Aliasing out with bias storage must NOT overwrite bias before add_
            x_b1 = x_b[:1].contiguous()
            bias_alias = bias_b.clone()
            ref_b1 = F.linear(x_b1, w_b, bias_alias)
            out_alias = gemm_bf16_w12bit(
                x_b1, packed_b, bias=bias_alias, out=bias_alias.view(1, 12288)
            )
            self.assertEqual(
                out_alias.untyped_storage().data_ptr(),
                bias_alias.untyped_storage().data_ptr(),
            )
            cos_alias = F.cosine_similarity(
                ref_b1.float().flatten(), out_alias.float().flatten(), dim=0
            ).item()
            self.assertGreater(cos_alias, 0.9999, f"alias bias cos={cos_alias}")

            # M=32 with bias on N<32768 delegates to fused-bias native BF16
            x_b32 = torch.randn((32, 4096), dtype=torch.bfloat16, device="cuda") * 0.5
            self.assertIsNone(gemm_bf16_w12bit(x_b32, packed_b, bias=bias_b))
            # Wide dense projections (e.g. MLP_up 18944x5120) cap at M=32; LMHead >=32768 allows M=64
            from sglang.kernels.plugin_kernels.sinian_ops.gemm.bf16_12bit import (
                max_dense_batch,
            )

            self.assertEqual(max_dense_batch(18944, 5120), 32)
            self.assertEqual(max_dense_batch(152064, 4096), 64)

            # Verify inference_mode tensor safety, transient views, requires_grad, & leak-free cache eviction
            clear_sail_12bit_dense_cache()
            with torch.inference_mode():
                w_inf = (
                    torch.randn((6176, 2048), dtype=torch.bfloat16, device="cuda")
                    * 0.02
                )
                x_inf = (
                    torch.randn((4, 2048), dtype=torch.bfloat16, device="cuda") * 0.5
                )
                # Inference tensors must NOT be cached (no _version tracking)
                self.assertIsNone(try_sail_12bit_dense_alloc(x_inf, w_inf))
                self.assertEqual(len(sail_12bit._DENSE_12BIT_CACHE), 0)

            # Transient sliced views (e.g. weight[:n]) must NOT thrash the cache
            w_big = (
                torch.randn((8192, 2048), dtype=torch.bfloat16, device="cuda") * 0.02
            )
            w_slice = w_big[:6176]
            x_mut = torch.randn((4, 2048), dtype=torch.bfloat16, device="cuda") * 0.5
            self.assertIsNone(try_sail_12bit_dense_alloc(x_mut, w_slice))
            self.assertEqual(len(sail_12bit._DENSE_12BIT_CACHE), 0)
            del w_slice, w_big

            # requires_grad tensors must fall back to preserve autograd
            w_grad = torch.nn.Parameter(
                torch.randn((6176, 2048), dtype=torch.bfloat16, device="cuda") * 0.02,
                requires_grad=True,
            )
            self.assertIsNone(try_sail_12bit_dense_alloc(x_mut, w_grad))
            del w_grad

            param = torch.nn.Parameter(
                torch.randn((6176, 2048), dtype=torch.bfloat16, device="cuda") * 0.02,
                requires_grad=False,
            )
            y1 = try_sail_12bit_dense_alloc(x_mut, param)
            self.assertIsNotNone(y1)
            self.assertEqual(len(sail_12bit._DENSE_12BIT_CACHE), 1)
            # 1) Normal in-place copy_() bumps _version and evicts the old entry (no leak)
            with torch.no_grad():
                param.copy_(-param)
            y2 = try_sail_12bit_dense_alloc(x_mut, param)
            self.assertIsNotNone(y2)
            self.assertEqual(len(sail_12bit._DENSE_12BIT_CACHE), 1)
            self.assertGreater(
                F.cosine_similarity(
                    y2.float().flatten(), (-y1).float().flatten(), dim=0
                ).item(),
                0.9999,
            )
            # 2) param.data.copy_() reload followed by prepack_sail_12bit_dense() refreshes cache
            param.data.copy_(-param.data)
            self.assertTrue(prepack_sail_12bit_dense(param))
            self.assertEqual(len(sail_12bit._DENSE_12BIT_CACHE), 1)
            y3 = try_sail_12bit_dense_alloc(x_mut, param)
            self.assertIsNotNone(y3)
            self.assertGreater(
                F.cosine_similarity(
                    y3.float().flatten(), y1.float().flatten(), dim=0
                ).item(),
                0.9999,
            )
            # 3) Deleting param evicts the entry via weakref.finalize (both packed & False entries)
            del param
            gc.collect()
            self.assertEqual(len(sail_12bit._DENSE_12BIT_CACHE), 0)

            w_fail = (
                torch.randn((6176, 2048), dtype=torch.bfloat16, device="cuda") * 0.05
            )
            w_fail[:, 0] = 64.0
            self.assertIsNone(try_sail_12bit_dense_alloc(x_mut, w_fail))
            self.assertEqual(len(sail_12bit._DENSE_12BIT_CACHE), 1)
            del w_fail
            gc.collect()
            self.assertEqual(len(sail_12bit._DENSE_12BIT_CACHE), 0)

            # Verify UnquantizedLinearMethod & UnquantizedEmbeddingMethod(ParallelLMHead) & LogitsProcessor
            lin_layer = torch.nn.Module()
            lin_method = UnquantizedLinearMethod()
            lin_layer.register_parameter(
                "weight",
                torch.nn.Parameter(
                    torch.randn((6176, 2048), dtype=torch.bfloat16, device="cuda")
                    * 0.02,
                    requires_grad=False,
                ),
            )
            lin_method.process_weights_after_loading(lin_layer)
            self.assertEqual(len(sail_12bit._DENSE_12BIT_CACHE), 1)
            out_lin = lin_method.apply(lin_layer, x_mut)
            self.assertGreater(
                F.cosine_similarity(
                    F.linear(x_mut, lin_layer.weight).float().flatten(),
                    out_lin.float().flatten(),
                    dim=0,
                ).item(),
                0.9999,
            )

            class ParallelLMHead(torch.nn.Module):
                pass

            lm_head = ParallelLMHead()
            lm_head.register_parameter(
                "weight",
                torch.nn.Parameter(
                    torch.randn((16448, 2048), dtype=torch.bfloat16, device="cuda")
                    * 0.02,
                    requires_grad=False,
                ),
            )
            UnquantizedEmbeddingMethod().process_weights_after_loading(lm_head)
            self.assertEqual(len(sail_12bit._DENSE_12BIT_CACHE), 2)
            lp = LogitsProcessor.__new__(LogitsProcessor)
            lp.rl_on_policy_target = None
            lp.use_fp32_lm_head = False
            lp.use_fp32_lm_head_output = False
            out_lp_buf = torch.empty((4, 16448), dtype=torch.bfloat16, device="cuda")
            with patch(
                "sglang.srt.hardware_backend.sail.bf16_12bit_weights.gemm_bf16_w12bit",
                wraps=gemm_bf16_w12bit,
            ) as spy_lp:
                logits_12 = lp._compute_lm_head(x_mut, lm_head, None, out=out_lp_buf)
                self.assertEqual(spy_lp.call_count, 1)
            self.assertIs(logits_12, out_lp_buf)
            self.assertGreater(
                F.cosine_similarity(
                    torch.matmul(x_mut, lm_head.weight.T).float().flatten(),
                    logits_12.float().flatten(),
                    dim=0,
                ).item(),
                0.9999,
            )

            # Verify non-contiguous out buffer is written in-place (n_pad > n) AND n_pad == n returns out
            out_lp_nc_backing = torch.zeros(
                (4, 16512), dtype=torch.bfloat16, device="cuda"
            )
            out_lp_nc = out_lp_nc_backing[:, :16448]
            self.assertFalse(out_lp_nc.is_contiguous())
            logits_nc = lp._compute_lm_head(x_mut, lm_head, None, out=out_lp_nc)
            self.assertIs(logits_nc, out_lp_nc)
            self.assertTrue(torch.equal(logits_nc, logits_12))

            lm_head_aligned = ParallelLMHead()
            lm_head_aligned.register_parameter(
                "weight",
                torch.nn.Parameter(
                    torch.randn((16384, 2048), dtype=torch.bfloat16, device="cuda")
                    * 0.02,
                    requires_grad=False,
                ),
            )
            # FP32 LM-head configs must skip prepacking (avoid wasting ~890 MiB VRAM)
            clear_sail_12bit_dense_cache()
            lm_head_aligned._sail_12bit_skip_prepack = True
            UnquantizedEmbeddingMethod().process_weights_after_loading(lm_head_aligned)
            self.assertEqual(len(sail_12bit._DENSE_12BIT_CACHE), 0)
            del lm_head_aligned._sail_12bit_skip_prepack

            out_aligned = torch.empty((4, 16384), dtype=torch.bfloat16, device="cuda")
            logits_aligned = lp._compute_lm_head(
                x_mut, lm_head_aligned, None, out=out_aligned
            )
            self.assertIs(logits_aligned, out_aligned)

            # 3D out with n_pad > n (non-contiguous slice reshape)
            w_pad = (
                torch.randn((6176, 2048), dtype=torch.bfloat16, device="cuda") * 0.02
            )
            p_pad = pack_dense(w_pad)
            out_3d_pad = torch.empty((2, 2, 6176), dtype=torch.bfloat16, device="cuda")
            res_3d_pad = gemm_bf16_w12bit(x_mut.view(2, 2, 2048), p_pad, out=out_3d_pad)
            self.assertIs(res_3d_pad, out_3d_pad)

            # Verify common bf16_gemm_dispatch actually invokes 12-bit path & CUDA Graph replay
            # Covers GDN qkvzba (TP1 & TP2) plus Split-K=4 (4096 x 12288)
            for n, k in [(12352, 2048), (6176, 2048), (4096, 12288)]:
                x_d = torch.randn((8, k), dtype=torch.bfloat16, device="cuda") * 0.5
                w_d = torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * 0.02
                with patch(
                    "sglang.srt.hardware_backend.sail.bf16_12bit_weights.gemm_bf16_w12bit",
                    wraps=gemm_bf16_w12bit,
                ) as spy_gemm:
                    out_d = bf16_gemm_dispatch(x_d, w_d, None)
                    self.assertEqual(spy_gemm.call_count, 1)
                torch.cuda.synchronize()
                out_cg = {}
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    out_cg["y"] = bf16_gemm_dispatch(x_d, w_d, None)
                g.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(out_d, out_cg["y"]))


if __name__ == "__main__":
    unittest.main()
