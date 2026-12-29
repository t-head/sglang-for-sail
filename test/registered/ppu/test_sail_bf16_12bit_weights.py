import ast
import gc
import pathlib
import unittest
from unittest.mock import MagicMock, patch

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
        super().tearDown()

    def test_opt_in_flag_default_off_and_batch_invariant_guard(self):
        self.assertIs(envs.SGLANG_SAIL_12BIT_BF16_WEIGHTS.default, False)
        with envs.SGLANG_SAIL_12BIT_BF16_WEIGHTS.override(False):
            self.assertFalse(is_sail_12bit_bf16_enabled())
            x = torch.randn((4, 4096), dtype=torch.bfloat16, device="cuda")
            w = torch.randn((8192, 4096), dtype=torch.bfloat16, device="cuda") * 0.02
            out = torch.empty((4, 8192), dtype=torch.bfloat16, device="cuda")
            self.assertFalse(try_sail_12bit_dense(x, w, out))

        with envs.SGLANG_SAIL_12BIT_BF16_WEIGHTS.override(True):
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
                self.assertIn("SGLANG_SAIL_12BIT_BF16_WEIGHTS", err)

            # Memory-saver weight release without CPU backup must be rejected before pause
            from types import SimpleNamespace

            from sglang.srt.managers.io_struct import ReleaseMemoryOccupationReqInput
            from sglang.srt.managers.scheduler_components import weight_updater

            class TestWeightUpdater(weight_updater.SchedulerWeightUpdaterManager):
                def __init__(self):
                    pass

            updater = TestWeightUpdater()
            updater.scheduler = None
            updater.is_fully_idle = lambda **kwargs: True
            updater.offload_tags = set()
            updater.flush_cache = MagicMock()
            updater.memory_saver_adapter = SimpleNamespace(
                pause=MagicMock(side_effect=AssertionError("pause must not be called"))
            )
            with (
                patch.object(
                    weight_updater,
                    "control_request_all_gather_object",
                    side_effect=lambda value: [value],
                ),
                patch(
                    "sglang.srt.runtime_context.get_exec",
                    return_value=SimpleNamespace(
                        features=SimpleNamespace(enable_weights_cpu_backup=False)
                    ),
                ),
            ):
                # Both tags=["weights"] and tags=None (all tags) must reject before
                # flushing KV cache or pausing any memory region.
                for req_tags in (["weights"], None):
                    res = updater.release_memory_occupation(
                        ReleaseMemoryOccupationReqInput(tags=req_tags)
                    )
                    self.assertFalse(res.success)
                    self.assertIn("SGLANG_SAIL_12BIT_BF16_WEIGHTS", res.message)
                self.assertEqual(updater.flush_cache.call_count, 0)
                self.assertEqual(updater.memory_saver_adapter.pause.call_count, 0)

            # With enable_weights_cpu_backup=True, the 12-bit guard must allow release
            updater_ok = TestWeightUpdater()
            updater_ok.scheduler = None
            updater_ok.is_fully_idle = lambda **kwargs: True
            updater_ok.offload_tags = set()
            updater_ok.tp_worker = SimpleNamespace(
                model_runner=SimpleNamespace(model=torch.nn.Module())
            )
            paused_tags = []
            updater_ok.memory_saver_adapter = SimpleNamespace(
                pause=lambda tag: paused_tags.append(tag)
            )
            with (
                patch.object(weight_updater, "assert_weight_cache_inactive"),
                patch.object(
                    weight_updater,
                    "control_request_all_gather_object",
                    side_effect=lambda value: [value],
                ),
                patch.object(weight_updater, "control_request_barrier"),
                patch(
                    "sglang.srt.runtime_context.get_exec",
                    return_value=SimpleNamespace(
                        features=SimpleNamespace(enable_weights_cpu_backup=True)
                    ),
                ),
            ):
                res_ok = updater_ok.release_memory_occupation(
                    ReleaseMemoryOccupationReqInput(tags=["weights"])
                )
                self.assertTrue(res_ok.success)
                self.assertIn("weights", paused_tags)

            # CPU / group weight offload must disable 12-bit dispatch to prevent VRAM leaks
            with patch(
                "sglang.srt.runtime_context.get_exec",
                return_value=SimpleNamespace(
                    deterministic=SimpleNamespace(enable_deterministic_inference=False),
                    offload=SimpleNamespace(cpu_offload_gb=8, offload_group_size=0),
                ),
            ):
                self.assertFalse(is_sail_12bit_bf16_enabled())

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
        # Contiguous x with 2-byte misaligned storage offset must clone safely (no GPU fault)
        x_misaligned_raw = torch.empty(
            (8 * 256 + 1,), dtype=torch.bfloat16, device="cuda"
        )
        x_misaligned_raw[1:].copy_(x_nc.contiguous().flatten())
        x_misaligned = x_misaligned_raw[1:].view(8, 256)
        self.assertTrue(x_misaligned.is_contiguous())
        self.assertNotEqual(x_misaligned.data_ptr() % 16, 0)
        res_x_misaligned = gemm_bf16_w12bit(x_misaligned, packed)
        self.assertIsNotNone(res_x_misaligned)
        self.assertTrue(torch.equal(res_x_misaligned, out_nc))
        # C++ entrypoint must reject raw misaligned A pointer via TORCH_CHECK
        from sglang.kernels.plugin_kernels.sinian_ops.gemm.bf16_12bit import (
            _get_dense_mod,
        )

        with self.assertRaises(RuntimeError):
            _get_dense_mod().dense_12bit_generic_cuda(
                x_misaligned,
                packed.lo,
                packed.hi,
                packed.luts,
                torch.empty((1,), dtype=torch.float32, device="cuda"),
                torch.empty((8, 256), dtype=torch.bfloat16, device="cuda"),
                1,
            )

    def test_dense_k128_bias_gdn_lm_head_and_cuda_graph(self):
        torch.manual_seed(42)
        with envs.SGLANG_SAIL_12BIT_BF16_WEIGHTS.override(True):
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
            self.assertGreater(
                F.cosine_similarity(
                    torch.matmul(x_b, w_b.T).float().flatten(),
                    res_nd.float().flatten(),
                    dim=0,
                ).item(),
                0.9999,
            )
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

            class TestLogitsProcessor(LogitsProcessor):
                def __init__(self):
                    pass

            lp = TestLogitsProcessor()
            lp.use_sail_deepgemm_lm_head = False
            lp.rl_on_policy_target = None
            lp.use_fp32_lm_head = False
            lp.use_fp32_lm_head_output = False
            out_lp_buf = torch.empty((4, 16448), dtype=torch.bfloat16, device="cuda")
            with patch(
                "sglang.srt.hardware_backend.sail.bf16_12bit_weights.gemm_bf16_w12bit",
                wraps=sail_12bit.gemm_bf16_w12bit,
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
            # in BOTH UnquantizedEmbeddingMethod and UnquantizedLinearMethod (e.g.
            # ModelOpt-excluded ParallelLMHead), while ordinary BF16 linear projections
            # still get prepacked when enable_fp32_lm_head is set.
            from types import SimpleNamespace

            clear_sail_12bit_dense_cache()
            lm_head_aligned._sail_12bit_skip_prepack = True
            UnquantizedEmbeddingMethod().process_weights_after_loading(lm_head_aligned)
            self.assertEqual(len(sail_12bit._DENSE_12BIT_CACHE), 0)
            del lm_head_aligned._sail_12bit_skip_prepack

            from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp8Config
            from sglang.srt.layers.vocab_parallel_embedding import (
                ParallelLMHead as RealParallelLMHead,
            )

            class TestLMHead(RealParallelLMHead):
                def __init__(self):
                    torch.nn.Module.__init__(self)

            modelopt_head = TestLMHead()
            modelopt_head.register_parameter("weight", lm_head_aligned.weight)
            modelopt_cfg = ModelOptFp8Config(exclude_modules=["lm_head"])
            modelopt_cfg.packed_modules_mapping = {}
            modelopt_method = modelopt_cfg.get_quant_method(modelopt_head, "lm_head")
            self.assertIsInstance(modelopt_method, UnquantizedLinearMethod)

            ordinary_linear = torch.nn.Module()
            ordinary_linear.register_parameter(
                "weight",
                torch.nn.Parameter(
                    torch.randn((6176, 2048), dtype=torch.bfloat16, device="cuda")
                    * 0.02,
                    requires_grad=False,
                ),
            )
            with (
                patch(
                    "sglang.srt.layers.quantization.unquant.get_exec",
                    return_value=SimpleNamespace(
                        features=SimpleNamespace(enable_fp32_lm_head=True),
                        deterministic=SimpleNamespace(rl_on_policy_target=None),
                        offload=SimpleNamespace(cpu_offload_gb=0, offload_group_size=0),
                    ),
                ),
                patch(
                    "sglang.srt.layers.quantization.unquant._get_sail_12bit_prepack",
                    return_value=MagicMock(wraps=prepack_sail_12bit_dense),
                ) as spy_get_prepack,
            ):
                prepack_spy = spy_get_prepack.return_value
                modelopt_method.process_weights_after_loading(modelopt_head)
                self.assertEqual(prepack_spy.call_count, 0)
                self.assertEqual(len(sail_12bit._DENSE_12BIT_CACHE), 0)

                UnquantizedLinearMethod().process_weights_after_loading(ordinary_linear)
                self.assertEqual(prepack_spy.call_count, 1)
                self.assertGreater(len(sail_12bit._DENSE_12BIT_CACHE), 0)
            clear_sail_12bit_dense_cache()

            # Verify deterministic.rl_on_policy_target, hf_text_config FP32 output,
            # and cpu_offload_gb > 0 all skip prepacking, and tied lm_head prepacks
            from sglang.srt.layers.quantization.unquant import (
                finalize_sail_12bit_tied_lm_head,
            )
            from sglang.srt.layers.vocab_parallel_embedding import (
                VocabParallelEmbedding,
            )

            with (
                patch(
                    "sglang.srt.layers.quantization.unquant.get_exec",
                    return_value=SimpleNamespace(
                        features=SimpleNamespace(enable_fp32_lm_head=False),
                        deterministic=SimpleNamespace(rl_on_policy_target="fsdp"),
                        offload=SimpleNamespace(cpu_offload_gb=0, offload_group_size=0),
                    ),
                ),
                patch(
                    "sglang.srt.layers.quantization.unquant._get_sail_12bit_prepack",
                    return_value=MagicMock(wraps=prepack_sail_12bit_dense),
                ) as spy_rl_prepack,
            ):
                UnquantizedEmbeddingMethod().process_weights_after_loading(
                    lm_head_aligned
                )
                self.assertEqual(spy_rl_prepack.return_value.call_count, 0)

            with (
                patch(
                    "sglang.srt.layers.quantization.unquant.get_exec",
                    return_value=SimpleNamespace(
                        features=SimpleNamespace(enable_fp32_lm_head=False),
                        deterministic=SimpleNamespace(rl_on_policy_target=None),
                        offload=SimpleNamespace(cpu_offload_gb=0, offload_group_size=0),
                    ),
                ),
                patch(
                    "sglang.srt.runtime_context.process_model_config",
                    return_value=SimpleNamespace(
                        hf_config=SimpleNamespace(),
                        hf_text_config=SimpleNamespace(enable_lm_head_output_fp32=True),
                    ),
                ),
                patch(
                    "sglang.srt.layers.quantization.unquant._get_sail_12bit_prepack",
                    return_value=MagicMock(wraps=prepack_sail_12bit_dense),
                ) as spy_hf_prepack,
            ):
                UnquantizedEmbeddingMethod().process_weights_after_loading(
                    lm_head_aligned
                )
                self.assertEqual(spy_hf_prepack.return_value.call_count, 0)

            with (
                patch(
                    "sglang.srt.runtime_context.get_exec",
                    return_value=SimpleNamespace(
                        features=SimpleNamespace(enable_fp32_lm_head=False),
                        deterministic=SimpleNamespace(
                            rl_on_policy_target=None,
                            enable_deterministic_inference=False,
                        ),
                        offload=SimpleNamespace(cpu_offload_gb=4, offload_group_size=0),
                    ),
                ),
                patch(
                    "sglang.srt.layers.quantization.unquant._get_sail_12bit_prepack",
                    return_value=MagicMock(wraps=prepack_sail_12bit_dense),
                ) as spy_offload_prepack,
            ):
                UnquantizedLinearMethod().process_weights_after_loading(ordinary_linear)
                self.assertEqual(spy_offload_prepack.return_value.call_count, 0)

            class TestTiedEmbedding(VocabParallelEmbedding):
                def __init__(self):
                    torch.nn.Module.__init__(self)

            tied_embed = TestTiedEmbedding()
            tied_embed.quant_method = UnquantizedEmbeddingMethod()
            tied_embed.register_parameter("weight", lm_head_aligned.weight)
            tied_model = torch.nn.Module()
            tied_model.embed_tokens = tied_embed
            tied_model.lm_head = tied_embed
            clear_sail_12bit_dense_cache()
            finalize_sail_12bit_tied_lm_head(tied_model)
            self.assertEqual(len(sail_12bit._DENSE_12BIT_CACHE), 1)
            clear_sail_12bit_dense_cache()

            # Deferred pre-load flow (PreshardedModelLoader / ShardedStateLoader / RemoteKV):
            # process_weights_after_loading runs on zero-initialized params BEFORE param.data.copy_(real),
            # which does NOT increment _version. Deferred prepack + finalize must pack real weights!
            from sglang.srt.layers.quantization.unquant import (
                defer_sail_12bit_prepack,
                finalize_sail_12bit_model_weights,
            )

            pre_lin = torch.nn.Module()
            pre_lin.quant_method = UnquantizedLinearMethod()
            pre_lin.register_parameter(
                "weight",
                torch.nn.Parameter(
                    torch.zeros((6176, 2048), dtype=torch.bfloat16, device="cuda"),
                    requires_grad=False,
                ),
            )
            pre_model = torch.nn.Module()
            pre_model.proj = pre_lin
            clear_sail_12bit_dense_cache()
            with defer_sail_12bit_prepack():
                pre_lin.quant_method.process_weights_after_loading(pre_lin)
            self.assertEqual(len(sail_12bit._DENSE_12BIT_CACHE), 0)
            real_w = (
                torch.randn((6176, 2048), dtype=torch.bfloat16, device="cuda") * 0.02
            )
            pre_lin.weight.data.copy_(real_w)
            finalize_sail_12bit_model_weights(pre_model)
            self.assertEqual(len(sail_12bit._DENSE_12BIT_CACHE), 1)
            out_deferred = pre_lin.quant_method.apply(pre_lin, x_mut)
            self.assertGreater(
                F.cosine_similarity(
                    torch.matmul(x_mut, real_w.T).float().flatten(),
                    out_deferred.float().flatten(),
                    dim=0,
                ).item(),
                0.9999,
            )
            # Outer defer_sail_12bit_prepack (WeightCacheDaemon wrapping any loader)
            # must suppress both finalize_sail_12bit_model_weights and
            # finalize_sail_12bit_tied_lm_head even after an inner defer block exits.
            clear_sail_12bit_dense_cache()
            with defer_sail_12bit_prepack():
                with defer_sail_12bit_prepack():
                    pre_lin.quant_method.process_weights_after_loading(pre_lin)
                finalize_sail_12bit_model_weights(pre_model)
                finalize_sail_12bit_tied_lm_head(tied_model)
                self.assertEqual(len(sail_12bit._DENSE_12BIT_CACHE), 0)

            # Moving staged weights to final device (load_model_with_cpu_quantization)
            # leaves 0 stale cache entries and populates the live final pointer.
            pre_lin.to("cpu")
            pre_lin.to("cuda")
            finalize_sail_12bit_model_weights(pre_model)
            self.assertEqual(len(sail_12bit._DENSE_12BIT_CACHE), 1)
            clear_sail_12bit_dense_cache()

            # Two distinct live tensors sharing data_ptr() at offset 0 (e.g., fused
            # QKV/GDN projection + leading sub-projection parameter) must coexist in
            # _DENSE_12BIT_CACHE without mutually evicting each other (CG UAF guard).
            fused_w = (
                torch.randn((12352, 2048), dtype=torch.bfloat16, device="cuda") * 0.02
            )
            sub_param = torch.nn.Parameter(fused_w[:6176], requires_grad=False)
            self.assertEqual(fused_w.data_ptr(), sub_param.data_ptr())
            self.assertTrue(prepack_sail_12bit_dense(sub_param))
            self.assertTrue(prepack_sail_12bit_dense(fused_w))
            self.assertEqual(len(sail_12bit._DENSE_12BIT_CACHE), 2)
            out_fused = try_sail_12bit_dense_alloc(x_mut, fused_w)
            out_sub = try_sail_12bit_dense_alloc(x_mut, sub_param)
            self.assertIsNotNone(out_fused)
            self.assertIsNotNone(out_sub)
            self.assertEqual(len(sail_12bit._DENSE_12BIT_CACHE), 2)
            self.assertGreater(
                F.cosine_similarity(
                    torch.matmul(x_mut, fused_w.T).float().flatten(),
                    out_fused.float().flatten(),
                    dim=0,
                ).item(),
                0.9999,
            )
            self.assertGreater(
                F.cosine_similarity(
                    torch.matmul(x_mut, sub_param.T).float().flatten(),
                    out_sub.float().flatten(),
                    dim=0,
                ).item(),
                0.9999,
            )
            clear_sail_12bit_dense_cache()

            # Fused non-Parameter decode projections (e.g., GDN _fused_in_proj_weight)
            # must be prepacked during load finalization while evicting shadowed
            # sub-projections so dead copies do not waste VRAM before KV-cache sizing.
            gdn_block = torch.nn.Module()
            qkvz_mod = torch.nn.Module()
            qkvz_mod.quant_method = UnquantizedLinearMethod()
            qkvz_mod.register_parameter(
                "weight", torch.nn.Parameter(fused_w[:6176], requires_grad=False)
            )
            ba_mod = torch.nn.Module()
            ba_mod.quant_method = UnquantizedLinearMethod()
            ba_mod.register_parameter(
                "weight", torch.nn.Parameter(fused_w[6176:], requires_grad=False)
            )
            gdn_block.in_proj_qkvz = qkvz_mod
            gdn_block.in_proj_ba = ba_mod
            gdn_block._fused_in_proj_weight = fused_w
            qkvz_mod.quant_method.process_weights_after_loading(qkvz_mod)
            self.assertEqual(len(sail_12bit._DENSE_12BIT_CACHE), 1)
            finalize_sail_12bit_tied_lm_head(gdn_block)
            self.assertEqual(len(sail_12bit._DENSE_12BIT_CACHE), 1)
            cached_ids = {k[0] for k in sail_12bit._DENSE_12BIT_CACHE}
            self.assertEqual(cached_ids, {id(fused_w)})
            clear_sail_12bit_dense_cache()
            finalize_sail_12bit_model_weights(gdn_block)
            self.assertEqual(
                {k[0] for k in sail_12bit._DENSE_12BIT_CACHE}, {id(fused_w)}
            )
            clear_sail_12bit_dense_cache()

            # Direct-dispatch plain nn.Linear projections (e.g., MuseSpark1xMoE
            # pre_expert_proj / post_expert_proj without quant_method) must be
            # prepacked during load finalization.
            direct_block = torch.nn.Module()
            direct_block.pre_expert_proj = torch.nn.Linear(
                2048, 6176, bias=False, dtype=torch.bfloat16, device="cuda"
            )
            direct_block.pre_expert_proj.weight.data.normal_(std=0.02)
            direct_block.pre_expert_proj.requires_grad_(False)
            finalize_sail_12bit_tied_lm_head(direct_block)
            self.assertEqual(
                {k[0] for k in sail_12bit._DENSE_12BIT_CACHE},
                {id(direct_block.pre_expert_proj.weight)},
            )
            clear_sail_12bit_dense_cache()

            # Standalone verify_12bit_accuracy must accept requires_grad=True Parameters.
            grad_param = torch.nn.Parameter(
                torch.randn((256, 256), dtype=torch.bfloat16, device="cuda") * 0.02,
                requires_grad=True,
            )
            self.assertTrue(verify_12bit_accuracy(grad_param))

            # Startup overlap mode must reject SGLANG_SAIL_12BIT_BF16_WEIGHTS=1
            # so post-capture weight commit cannot invalidate CG-captured 12-bit buffers.
            from sglang.srt.configs.load_config import LoadConfig
            from sglang.srt.model_executor.cuda_graph_config import Backend
            from sglang.srt.model_executor.model_runner_components.startup_weight_load import (
                StartupWeightLoadManager,
                StartupWeightLoadOptions,
            )
            from sglang.srt.model_loader.loader import DefaultModelLoader

            overlap_load_cfg = LoadConfig()
            overlap_opts = StartupWeightLoadOptions(
                device="cuda",
                is_cuda_platform=True,
                is_npu=False,
                cuda_graph_enabled=True,
                prefill_cuda_graph_backend=Backend.DISABLED,
                is_draft_worker=False,
                speculative_algorithm=None,
                tp_size=1,
                attn_cp_size=1,
                dcp_size=1,
                pp_size=1,
                num_dp_ranks=1,
                ep_size=1,
                cpu_offload_gb=0,
                offload_group_size=0,
                enable_memory_saver=False,
                enable_weights_cpu_backup=False,
                enable_lora=False,
                has_lora_paths=False,
                weight_loader_disable_mmap=False,
                weight_loader_drop_cache_after_load=False,
                has_custom_weight_loader=False,
                enable_torch_compile=False,
                prefetch_num_threads=1,
            )
            overlap_model_cfg = SimpleNamespace(
                hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"]),
                dtype=torch.bfloat16,
                quantization=None,
                modelopt_quant=False,
                is_multimodal=False,
                is_generation=True,
                model_impl="auto",
            )
            reason = StartupWeightLoadManager._get_unsupported_reason(
                loader=DefaultModelLoader(overlap_load_cfg),
                model_config=overlap_model_cfg,
                load_config=overlap_load_cfg,
                options=overlap_opts,
            )
            self.assertIsNotNone(reason)
            self.assertIn("SGLANG_SAIL_12BIT_BF16_WEIGHTS", reason)

            # Shared rank-uniform startup predicate: when CPU offload or deterministic
            # inference disables 12-bit prepacking & dispatch, weight-update,
            # weight-release, and startup-overlap guards must not blame 12-bit.
            for disabled_exec in (
                SimpleNamespace(
                    features=SimpleNamespace(enable_weights_cpu_backup=False),
                    deterministic=SimpleNamespace(enable_deterministic_inference=False),
                    offload=SimpleNamespace(cpu_offload_gb=8, offload_group_size=0),
                ),
                SimpleNamespace(
                    features=SimpleNamespace(enable_weights_cpu_backup=False),
                    deterministic=SimpleNamespace(enable_deterministic_inference=True),
                    offload=SimpleNamespace(cpu_offload_gb=0, offload_group_size=0),
                ),
            ):
                with patch(
                    "sglang.srt.runtime_context.get_exec",
                    return_value=disabled_exec,
                ):
                    self.assertFalse(sail_12bit.is_sail_12bit_bf16_configured())
                    self.assertIsNone(_unsupported_derived_weight_cache_error(None))
                    reason_disabled = StartupWeightLoadManager._get_unsupported_reason(
                        loader=DefaultModelLoader(overlap_load_cfg),
                        model_config=overlap_model_cfg,
                        load_config=overlap_load_cfg,
                        options=overlap_opts,
                    )
                    if reason_disabled is not None:
                        self.assertNotIn(
                            "SGLANG_SAIL_12BIT_BF16_WEIGHTS", reason_disabled
                        )

                    from sglang.srt.managers.io_struct import (
                        ReleaseMemoryOccupationReqInput,
                    )
                    from sglang.srt.managers.scheduler_components import weight_updater

                    class _TestWeightUpdater(
                        weight_updater.SchedulerWeightUpdaterManager
                    ):
                        def __init__(self):
                            pass

                    upd_dis = _TestWeightUpdater()
                    upd_dis.scheduler = None
                    upd_dis.is_fully_idle = lambda **kwargs: True
                    upd_dis.offload_tags = set()
                    upd_dis.tp_worker = SimpleNamespace(
                        model_runner=SimpleNamespace(model=torch.nn.Module())
                    )
                    upd_dis.memory_saver_adapter = SimpleNamespace(
                        pause=lambda tag: None
                    )
                    with (
                        patch.object(weight_updater, "assert_weight_cache_inactive"),
                        patch.object(
                            weight_updater,
                            "control_request_all_gather_object",
                            side_effect=lambda value: [value],
                        ),
                        patch.object(weight_updater, "control_request_barrier"),
                    ):
                        res_dis = upd_dis.release_memory_occupation(
                            ReleaseMemoryOccupationReqInput(tags=["weights"])
                        )
                        self.assertTrue(res_dis.success)

            # Flag-off zero-import & mock-adapter safety: when SGLANG_SAIL_12BIT_BF16_WEIGHTS=0,
            # startup-overlap, weight-updater, LoRA LMHead, and release/resume memory
            # occupation must not import bf16_12bit_weights/bf16_12bit_moe/sinian_ops
            # and must not touch memory_saver_adapter.region on plain Mock() adapters.
            import sys
            from unittest.mock import Mock

            from sglang.srt.managers.io_struct import (
                ReleaseMemoryOccupationReqInput,
                ResumeMemoryOccupationReqInput,
            )
            from sglang.srt.managers.scheduler_components import weight_updater

            saved_mods = {}
            tracked_prefixes = (
                "sglang.srt.hardware_backend.sail.bf16_12bit",
                "sglang.kernels.plugin_kernels.sinian_ops",
                "sinian_ops",
            )
            for mod_name in list(sys.modules):
                if mod_name.startswith(tracked_prefixes):
                    saved_mods[mod_name] = sys.modules.pop(mod_name)
            try:
                with envs.SGLANG_SAIL_12BIT_BF16_WEIGHTS.override(False):
                    _ = StartupWeightLoadManager._get_unsupported_reason(
                        loader=DefaultModelLoader(overlap_load_cfg),
                        model_config=overlap_model_cfg,
                        load_config=overlap_load_cfg,
                        options=overlap_opts,
                    )
                    self.assertIsNone(_unsupported_derived_weight_cache_error(None))

                    class _PlainMockUpdater(
                        weight_updater.SchedulerWeightUpdaterManager
                    ):
                        def __init__(self):
                            pass

                    plain_adapter = Mock()
                    plain_upd = _PlainMockUpdater()
                    plain_upd.scheduler = None
                    plain_upd.is_fully_idle = lambda **kwargs: True
                    plain_upd.offload_tags = set()
                    plain_upd.tp_worker = SimpleNamespace(
                        model_runner=SimpleNamespace(model=torch.nn.Module())
                    )
                    plain_upd.memory_saver_adapter = plain_adapter
                    with (
                        patch.object(weight_updater, "assert_weight_cache_inactive"),
                        patch.object(
                            weight_updater,
                            "control_request_all_gather_object",
                            side_effect=lambda value: [value],
                        ),
                        patch.object(weight_updater, "control_request_barrier"),
                    ):
                        rel_out = plain_upd.release_memory_occupation(
                            ReleaseMemoryOccupationReqInput(tags=["weights"])
                        )
                        self.assertTrue(rel_out.success)
                        plain_upd.resume_memory_occupation(
                            ResumeMemoryOccupationReqInput(tags=["weights"])
                        )
                    self.assertEqual(plain_adapter.region.call_count, 0)
                    leaked = [m for m in sys.modules if m.startswith(tracked_prefixes)]
                    self.assertEqual(leaked, [])
            finally:
                sys.modules.update(saved_mods)

            # LayeredModelLoader.load_model must finalize 12-bit LM-head prepacking
            # before returning so KV sizing and weights memory region see it.
            from sglang.srt.configs.device_config import DeviceConfig
            from sglang.srt.model_loader.loader import LayeredModelLoader

            class _LayeredDummyModel(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    head = TestLMHead()
                    head.quant_method = UnquantizedEmbeddingMethod()
                    head.register_parameter(
                        "weight",
                        torch.nn.Parameter(
                            torch.empty((16384, 2048), dtype=torch.bfloat16),
                            requires_grad=False,
                        ),
                    )
                    self.lm_head = head

                def load_weights_to_module(self, fqn, weights):
                    if fqn == "lm_head":
                        self.lm_head.weight.data.copy_(weights["lm_head.weight"])

            layered_real_w = (
                torch.randn((16384, 2048), dtype=torch.bfloat16, device="cuda") * 0.02
            )
            clear_sail_12bit_dense_cache()
            layered_loader = LayeredModelLoader(LoadConfig())
            with (
                patch(
                    "sglang.srt.model_loader.loader._get_quantization_config",
                    return_value=None,
                ),
                patch(
                    "sglang.srt.model_loader.loader._initialize_model",
                    side_effect=lambda *a, **k: _LayeredDummyModel(),
                ),
                patch.object(
                    LayeredModelLoader,
                    "_get_all_weights",
                    return_value={"lm_head.weight": layered_real_w},
                ),
            ):
                layered_model = layered_loader.load_model(
                    model_config=SimpleNamespace(
                        dtype=torch.bfloat16, model_path="dummy-layered"
                    ),
                    device_config=DeviceConfig("cuda", 0),
                )
            self.assertIn(
                id(layered_model.lm_head.weight),
                {k[0] for k in sail_12bit._DENSE_12BIT_CACHE},
            )
            clear_sail_12bit_dense_cache()

            # ParallelLMHeadWithLoRA must consume the prepacked 12-bit base projection
            # (both without and with an active LoRA adapter) rather than stranding it.
            from sglang.srt.lora.layers import ParallelLMHeadWithLoRA

            lora_base_head = TestLMHead()
            lora_base_head.quant_method = UnquantizedEmbeddingMethod()
            lora_base_head.register_parameter(
                "weight",
                torch.nn.Parameter(lm_head_aligned.weight.detach().clone(), False),
            )
            lora_base_head.embedding_dim = 2048
            lora_base_head.org_vocab_size = 16384
            lora_base_head.tp_size = 1
            lora_base_head.bias = None
            clear_sail_12bit_dense_cache()
            lora_base_head.quant_method.process_weights_after_loading(lora_base_head)
            self.assertEqual(len(sail_12bit._DENSE_12BIT_CACHE), 1)

            batch_info_state = {"info": None}
            dummy_lora_backend = SimpleNamespace(
                get_batch_info=lambda: batch_info_state["info"],
                skip_inactive_lora_batches=True,
                skip_inactive_dense_lora=True,
                _lm_head_pass_idx=None,
                lm_head_pass_batch_infos=None,
                lm_head_batch_info=None,
                forward_with_base=lambda layer, x, base_fn, *a, **k: base_fn() + 0.25,
            )
            with patch(
                "sglang.srt.layers.quantization.unquant.get_exec",
                return_value=SimpleNamespace(
                    features=SimpleNamespace(enable_fp32_lm_head=False),
                    deterministic=SimpleNamespace(rl_on_policy_target=None),
                ),
            ):
                lora_head = ParallelLMHeadWithLoRA(lora_base_head, dummy_lora_backend)
            with patch(
                "sglang.srt.hardware_backend.sail.bf16_12bit_weights.gemm_bf16_w12bit",
                wraps=sail_12bit.gemm_bf16_w12bit,
            ) as spy_lora_head:
                out_no_adapter = lora_head(x_mut)
                self.assertEqual(spy_lora_head.call_count, 1)
                lora_head.set_lora = True
                batch_info_state["info"] = SimpleNamespace(has_active_lora=True)
                lora_head.lm_head_A_buffer = torch.empty(0, device="cuda")
                lora_head.lm_head_B_buffer = torch.empty(0, device="cuda")
                out_with_adapter = lora_head(x_mut)
                self.assertEqual(spy_lora_head.call_count, 2)
            ref_lora = torch.matmul(x_mut, lora_base_head.weight.T)
            self.assertGreater(
                F.cosine_similarity(
                    ref_lora.float().flatten(), out_no_adapter.float().flatten(), dim=0
                ).item(),
                0.9999,
            )
            self.assertTrue(torch.allclose(out_with_adapter, out_no_adapter + 0.25))
            with patch(
                "sglang.srt.layers.quantization.unquant.get_exec",
                return_value=SimpleNamespace(
                    features=SimpleNamespace(enable_fp32_lm_head=True),
                    deterministic=SimpleNamespace(rl_on_policy_target=None),
                ),
            ):
                lora_head_fp32 = ParallelLMHeadWithLoRA(
                    lora_base_head, dummy_lora_backend
                )
            self.assertEqual(len(sail_12bit._DENSE_12BIT_CACHE), 0)
            _ = lora_head_fp32(x_mut)
            self.assertEqual(len(sail_12bit._DENSE_12BIT_CACHE), 0)
            clear_sail_12bit_dense_cache()

            # gemm_bf16_w12bit must reject `out` overlapping packed.{lo, hi, luts}
            # before launch so copy-back paths never corrupt reusable packed weights
            # (both with and without bias).
            w_alias = (
                torch.randn((6144, 2048), dtype=torch.bfloat16, device="cuda") * 0.02
            )
            p_alias = pack_dense(w_alias)
            self.assertIsNotNone(p_alias)
            b_alias = torch.randn((6144,), dtype=torch.bfloat16, device="cuda") * 0.01
            x1_alias = torch.randn((1, 2048), dtype=torch.bfloat16, device="cuda") * 0.5
            lo_snap = p_alias.lo.clone()
            hi_snap = p_alias.hi.clone()
            luts_snap = p_alias.luts.clone()
            ref_before = gemm_bf16_w12bit(x1_alias, p_alias).clone()
            # Packed luts for (6144, 2048) is 384*8 = 3072 bytes (< 6144*2 bytes),
            # so use a zero-copy strided view into p_alias.luts alongside lo and hi views.
            for bad_out in (
                p_alias.lo.view(torch.bfloat16).flatten()[:6144].view(1, 6144),
                p_alias.hi.view(torch.bfloat16).flatten()[:6144].view(1, 6144),
                p_alias.luts.view(torch.bfloat16).as_strided((1, 6144), (0, 0)),
            ):
                for maybe_bias in (None, b_alias):
                    with self.assertRaises(ValueError):
                        gemm_bf16_w12bit(
                            x1_alias, p_alias, bias=maybe_bias, out=bad_out
                        )
                    self.assertTrue(torch.equal(p_alias.lo, lo_snap))
                    self.assertTrue(torch.equal(p_alias.hi, hi_snap))
                    self.assertTrue(torch.equal(p_alias.luts, luts_snap))
            self.assertTrue(
                torch.equal(gemm_bf16_w12bit(x1_alias, p_alias), ref_before)
            )

            # try_sail_12bit_dense / try_sail_12bit_dense_alloc must reject `out`
            # overlapping `weight`, and direct `dst is out` (bias=None & Split-K)
            # C++ launches must bump `out._version`.
            with self.assertRaises(ValueError):
                sail_12bit.try_sail_12bit_dense_alloc(
                    x1_alias, w_alias, out=w_alias[:1]
                )
            with self.assertRaises(ValueError):
                try_sail_12bit_dense(x1_alias, w_alias, w_alias[:1])
            direct_out = torch.empty((1, 6144), dtype=torch.bfloat16, device="cuda")
            v0 = direct_out._version
            res_direct = gemm_bf16_w12bit(x1_alias, p_alias, out=direct_out)
            self.assertIs(res_direct, direct_out)
            self.assertGreater(direct_out._version, v0)
            w_sk = (
                torch.randn((4096, 12288), dtype=torch.bfloat16, device="cuda") * 0.02
            )
            p_sk = pack_dense(w_sk)
            x_sk = torch.randn((4, 12288), dtype=torch.bfloat16, device="cuda") * 0.5
            sk_out = torch.empty((4, 4096), dtype=torch.bfloat16, device="cuda")
            v_sk0 = sk_out._version
            res_sk = gemm_bf16_w12bit(x_sk, p_sk, out=sk_out)
            self.assertIs(res_sk, sk_out)
            self.assertGreater(sk_out._version, v_sk0)
            clear_sail_12bit_dense_cache()

            # Speculative draft lm_head deferral: target-borrowing MTP/EAGLE drafts
            # skip uninitialized lm_head prepacking and mark _sail_12bit_skip_pack,
            # while standalone / own-head drafts still prepack inside weights region.
            from sglang.srt.layers.quantization.unquant import (
                defer_sail_12bit_draft_lm_head,
                finalize_sail_12bit_draft_lm_head,
            )

            class _DraftMTPDummy(torch.nn.Module):
                def __init__(self, w_t):
                    super().__init__()
                    head = TestLMHead()
                    head.quant_method = UnquantizedEmbeddingMethod()
                    head.register_parameter(
                        "weight", torch.nn.Parameter(w_t.detach().clone(), False)
                    )
                    self.lm_head = head

                def set_embed_and_head(self, embed, head):
                    del self.lm_head.weight
                    self.lm_head.weight = head

            draft_mtp = _DraftMTPDummy(lm_head_aligned.weight)
            clear_sail_12bit_dense_cache()
            with defer_sail_12bit_draft_lm_head():
                draft_mtp.lm_head.quant_method.process_weights_after_loading(
                    draft_mtp.lm_head
                )
            self.assertEqual(len(sail_12bit._DENSE_12BIT_CACHE), 0)
            with patch(
                "sglang.srt.runtime_context.get_spec",
                return_value=SimpleNamespace(speculative_algorithm="NEXTN"),
            ):
                finalize_sail_12bit_draft_lm_head(draft_mtp)
            self.assertEqual(len(sail_12bit._DENSE_12BIT_CACHE), 0)
            self.assertTrue(
                getattr(draft_mtp.lm_head.weight, "_sail_12bit_skip_pack", False)
            )
            self.assertIsNone(
                sail_12bit.try_sail_12bit_dense_alloc(x_mut, draft_mtp.lm_head.weight)
            )
            # Post-KV-sizing hot_token_id sliced head bound via set_embed_and_head
            # must also receive _sail_12bit_skip_pack automatically.
            hot_head = lm_head_aligned.weight.detach().clone()[:4096].contiguous()
            draft_mtp.set_embed_and_head(None, hot_head)
            self.assertTrue(getattr(hot_head, "_sail_12bit_skip_pack", False))
            self.assertIsNone(
                sail_12bit.try_sail_12bit_dense_alloc(x_mut, draft_mtp.lm_head.weight)
            )
            self.assertEqual(len(sail_12bit._DENSE_12BIT_CACHE), 0)

            draft_own = _DraftMTPDummy(lm_head_aligned.weight)
            with patch(
                "sglang.srt.runtime_context.get_spec",
                return_value=SimpleNamespace(speculative_algorithm="STANDALONE"),
            ):
                finalize_sail_12bit_draft_lm_head(draft_own)
            self.assertEqual(
                {k[0] for k in sail_12bit._DENSE_12BIT_CACHE},
                {id(draft_own.lm_head.weight)},
            )
            clear_sail_12bit_dense_cache()

            # Own-head MTP/assistant draft architectures (Step5MTP, Step3p5MTP,
            # IQuestQ1MTP, Gemma4AssistantForCausalLM) must prepack their own
            # lm_head even under NEXTN/EAGLE/FROZEN_KV_MTP.
            for own_cls_name in (
                "Step5MTP",
                "Step3p5MTP",
                "IQuestQ1MTP",
                "Gemma4AssistantForCausalLM",
            ):
                OwnCls = type(own_cls_name, (_DraftMTPDummy,), {})
                own_inst = OwnCls(lm_head_aligned.weight)
                with patch(
                    "sglang.srt.runtime_context.get_spec",
                    return_value=SimpleNamespace(speculative_algorithm="NEXTN"),
                ):
                    finalize_sail_12bit_draft_lm_head(own_inst)
                self.assertEqual(
                    {k[0] for k in sail_12bit._DENSE_12BIT_CACHE},
                    {id(own_inst.lm_head.weight)},
                )
                clear_sail_12bit_dense_cache()

            # Subclasses of Gemma4AssistantForCausalLM (Gemma4UnifiedAssistantForCausalLM)
            # with untied plain nn.Linear lm_head must prepack via MRO + _sail_12bit_lm_heads,
            # while centroid-ordered models (use_ordered_embeddings=True) skip/evict lm_head.
            GemmaBaseCls = type("Gemma4AssistantForCausalLM", (torch.nn.Module,), {})
            GemmaSubCls = type(
                "Gemma4UnifiedAssistantForCausalLM",
                (GemmaBaseCls,),
                {"set_embed_and_head": lambda self, embed, head: None},
            )
            gemma_untied = GemmaSubCls()
            gemma_untied.lm_head = torch.nn.Linear(
                2048, 16384, bias=False, dtype=torch.bfloat16, device="cuda"
            )
            gemma_untied.lm_head.weight.data.copy_(lm_head_aligned.weight)
            gemma_untied.lm_head.requires_grad_(False)
            with patch(
                "sglang.srt.runtime_context.get_spec",
                return_value=SimpleNamespace(speculative_algorithm="FROZEN_KV_MTP"),
            ):
                finalize_sail_12bit_draft_lm_head(gemma_untied)
            self.assertEqual(
                {k[0] for k in sail_12bit._DENSE_12BIT_CACHE},
                {id(gemma_untied.lm_head.weight)},
            )
            gemma_untied.use_ordered_embeddings = True
            with patch(
                "sglang.srt.runtime_context.get_spec",
                return_value=SimpleNamespace(speculative_algorithm="FROZEN_KV_MTP"),
            ):
                finalize_sail_12bit_draft_lm_head(gemma_untied)
            self.assertEqual(len(sail_12bit._DENSE_12BIT_CACHE), 0)
            self.assertTrue(
                getattr(gemma_untied.lm_head.weight, "_sail_12bit_skip_pack", False)
            )
            clear_sail_12bit_dense_cache()

            # Kimi-K3 _bfa_w (shadows fused_qkvg_proj and runs kimi_k3_tiny_gemm)
            # must evict shadowed sub-projections without wasting VRAM on _bfa_w.
            k3_kda = torch.nn.Module()
            k3_qkvg = torch.nn.Module()
            k3_qkvg.quant_method = UnquantizedLinearMethod()
            k3_qkvg.register_parameter(
                "weight", torch.nn.Parameter(fused_w[:6176], requires_grad=False)
            )
            k3_kda.fused_qkvg_proj = k3_qkvg
            k3_kda._bfa_w = fused_w
            k3_kda._bfa_scale = None
            k3_kda._bfa_includes_qkvg = True
            k3_qkvg.quant_method.process_weights_after_loading(k3_qkvg)
            self.assertEqual(len(sail_12bit._DENSE_12BIT_CACHE), 1)
            finalize_sail_12bit_tied_lm_head(k3_kda)
            self.assertEqual(len(sail_12bit._DENSE_12BIT_CACHE), 0)
            clear_sail_12bit_dense_cache()

            out_aligned = torch.empty((4, 16384), dtype=torch.bfloat16, device="cuda")
            with patch(
                "sglang.srt.hardware_backend.sail.bf16_12bit_weights.gemm_bf16_w12bit",
                wraps=sail_12bit.gemm_bf16_w12bit,
            ) as spy_aligned:
                logits_aligned = lp._compute_lm_head(
                    x_mut, lm_head_aligned, None, out=out_aligned
                )
                self.assertEqual(spy_aligned.call_count, 1)
            self.assertIs(logits_aligned, out_aligned)
            self.assertGreater(
                F.cosine_similarity(
                    torch.matmul(x_mut, lm_head_aligned.weight.T).float().flatten(),
                    logits_aligned.float().flatten(),
                    dim=0,
                ).item(),
                0.9999,
            )

            # 3D out with n_pad > n (non-contiguous slice reshape)
            w_pad = (
                torch.randn((6176, 2048), dtype=torch.bfloat16, device="cuda") * 0.02
            )
            p_pad = pack_dense(w_pad)
            out_3d_pad = torch.empty((2, 2, 6176), dtype=torch.bfloat16, device="cuda")
            res_3d_pad = gemm_bf16_w12bit(x_mut.view(2, 2, 2048), p_pad, out=out_3d_pad)
            self.assertIs(res_3d_pad, out_3d_pad)
            self.assertGreater(
                F.cosine_similarity(
                    torch.matmul(x_mut, w_pad.T).float().flatten(),
                    res_3d_pad.float().flatten(),
                    dim=0,
                ).item(),
                0.9999,
            )

            # Verify common bf16_gemm_dispatch actually invokes 12-bit path & CUDA Graph replay
            # Covers GDN qkvzba (TP1 & TP2) plus Split-K=4 (4096 x 12288)
            for n, k in [(12352, 2048), (6176, 2048), (4096, 12288)]:
                x_d = torch.randn((8, k), dtype=torch.bfloat16, device="cuda") * 0.5
                w_d = torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * 0.02
                with patch(
                    "sglang.srt.hardware_backend.sail.bf16_12bit_weights.gemm_bf16_w12bit",
                    wraps=sail_12bit.gemm_bf16_w12bit,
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

            # Standalone gemm_bf16_w12bit rejects requires_grad on x / bias / out
            # so autograd callers fall back cleanly without dropping grad_fn.
            x_grad = torch.randn(
                (4, 2048), dtype=torch.bfloat16, device="cuda"
            ).requires_grad_(True)
            self.assertIsNone(gemm_bf16_w12bit(x_grad, p_pad))
            b_grad = torch.randn(
                (6176,), dtype=torch.bfloat16, device="cuda"
            ).requires_grad_(True)
            self.assertIsNone(gemm_bf16_w12bit(x_mut, p_pad, bias=b_grad))
            out_grad = torch.empty(
                (4, 6176), dtype=torch.bfloat16, device="cuda"
            ).requires_grad_(True)
            self.assertIsNone(gemm_bf16_w12bit(x_mut, p_pad, out=out_grad))

            # Step5Indexer qkz_weight (qkz_tokens=None) and FP32 LogitsProcessor
            # (e.g. MuseSpark1xLogitsProcessor.use_fp32_output=True) / DSpark heads
            # evict and skip dead 12-bit prepack caches.
            clear_sail_12bit_dense_cache()
            indexer_mod = torch.nn.Module()
            for sub_name, rows in (
                ("sparse_indexer_q", 4096),
                ("sparse_indexer_k", 4096),
                ("sparse_indexer_z", 4096),
            ):
                sub_lin = torch.nn.Linear(
                    4096, rows, bias=False, device="cuda", dtype=torch.bfloat16
                )
                sub_lin.weight.data.normal_(0.0, 0.02)
                sub_lin.weight.requires_grad_(False)
                sub_lin.quant_method = UnquantizedLinearMethod()
                sub_lin.quant_method.process_weights_after_loading(sub_lin)
                setattr(indexer_mod, sub_name, sub_lin)
            indexer_mod.qkz_weight = (
                torch.randn((12288, 4096), dtype=torch.bfloat16, device="cuda") * 0.02
            )
            indexer_mod.qkz_tokens = None
            indexer_mod.use_cutedsl_qkz = False
            self.assertEqual(len(sail_12bit._DENSE_12BIT_CACHE), 3)

            class ParallelLMHead(torch.nn.Module):
                pass

            fp32_model = torch.nn.Module()
            fp32_model.indexer = indexer_mod
            fp32_head = ParallelLMHead()
            fp32_head.weight = torch.nn.Parameter(
                torch.randn((4096, 4096), dtype=torch.bfloat16, device="cuda") * 0.02,
                requires_grad=False,
            )
            fp32_head.quant_method = UnquantizedLinearMethod()
            fp32_head.quant_method.process_weights_after_loading(fp32_head)
            fp32_model.lm_head = fp32_head
            fp32_lp = torch.nn.Module()
            fp32_lp.use_fp32_output = True
            fp32_model.logits_processor = fp32_lp
            self.assertEqual(len(sail_12bit._DENSE_12BIT_CACHE), 4)

            finalize_sail_12bit_model_weights(fp32_model)
            self.assertEqual(len(sail_12bit._DENSE_12BIT_CACHE), 0)
            self.assertTrue(getattr(fp32_head, "_sail_12bit_skip_prepack", False))
            self.assertTrue(getattr(fp32_head.weight, "_sail_12bit_skip_pack", False))
            for sub_name in (
                "sparse_indexer_q",
                "sparse_indexer_k",
                "sparse_indexer_z",
            ):
                self.assertTrue(
                    getattr(
                        getattr(indexer_mod, sub_name).weight,
                        "_sail_12bit_skip_pack",
                        False,
                    )
                )


if __name__ == "__main__":
    unittest.main()
