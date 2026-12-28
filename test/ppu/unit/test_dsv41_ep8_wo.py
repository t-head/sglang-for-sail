# Codex Miss Long
"""Exercise verify dispatch without requiring a PPU or importing the whole model."""

import ast
import os
import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock, patch


class TestEP8Projection(unittest.TestCase):
    def setUp(self):
        path = (
            Path(__file__).resolve().parents[3]
            / "python/sglang/srt/models/deepseek_v4.py"
        )
        module = ast.parse(path.read_text())
        layout = next(
            f
            for f in module.body
            if isinstance(f, ast.FunctionDef) and f.name == "_ordinary_wo_a_layout"
        )
        envs = runpy.run_path(str(path.parents[1] / "environ.py"))["envs"]
        layer = next(
            c
            for c in module.body
            if isinstance(c, ast.ClassDef) and c.name == "MQALayer"
        )
        methods = [
            f
            for f in layer.body
            if isinstance(f, ast.FunctionDef)
            and f.name in ("_mega_core", "_ep8_fused_wo", "_init_ppu_projection")
        ]
        self.parallel = NS(moe_ep_size=8, attn_dp_size=8)
        self.enabled = Mock(return_value=True)
        self.verify = Mock(return_value=True)
        self.batch = NS(forward_mode=NS(is_target_verify=self.verify))
        self.torch = MagicMock()
        self.torch.cuda.is_current_stream_capturing.return_value = False
        self.g = {
            "os": os,
            "_is_sail": True,
            "mhc": NS(run_deferred_attn_stats_fork=lambda: None),
            "_CP8_KV704": "0",
            "get_platform": lambda: NS(is_sm90=True),
            "torch": self.torch,
            "_WO_NATIVE": False,
            "_WO_BIG": False,
            "_WO_VERIFY": False,
            "_WO_QUANT": False,
            "_WO_SMALL": False,
            "envs": NS(
                SGLANG_OPT_SAIL_DSV41_CP_MEGA_PREFILL=NS(get=lambda: False),
                SGLANG_SAIL_DSV41_EP8_FUSED_WO=NS(get=self.enabled),
                SGLANG_OPT_DSV41_WO_A_DIRECT_256=envs.SGLANG_OPT_DSV41_WO_A_DIRECT_256,
                SGLANG_OPT_DSV41_WO_A_PACK_256=envs.SGLANG_OPT_DSV41_WO_A_PACK_256,
            ),
            "_ppu_mega_wo_a_einsum": Mock(return_value="einsum"),
            "get_parallel": lambda: self.parallel,
            "ppu_mega_packed_scales": lambda: True,
        }
        code = "from __future__ import annotations\n" + "\n".join(
            map(ast.unparse, [layout, *methods])
        )
        exec(compile(code, str(path), "exec"), self.g)  # noqa: S102 - local model AST
        self.layer = type("Layer", (), {f.name: self.g[f.name] for f in methods})()
        self.layer.__dict__.update(
            wo_b=NS(
                weight=NS(shape=(5120, 8192)),
                input_is_parallel=True,
                weight_scale_inv_ppu_packed=object(),
            ),
            is_dsv41=True,
            use_mega_attention=True,
            attn_tp_size=1,
            n_local_groups=8,
            o_lora_rank=1024,
            mega_wo_a_einsum=False,
            _v41f_wo_weights=None,
            attn_mqa=None,
            compress_ratio=2,
            mega_cos_sin_cache=None,
            mega_wo_a=(object(), object()),
            _wo_ep32=False,
            layer_id=8,
        )
        self.ops = NS(ppu0017_try_wo_a_flash=Mock(), ppu0017_try_wo_a_small=Mock())
        self.fallback = Mock(return_value="fallback")
        helpers = NS(
            project_packed_wo_a=self.fallback,
            project_wo_a=self.fallback,
            wo_a_grouped_gemm=lambda: self.fallback,
        )
        modules = {
            "deep_gemm": NS(_C=self.ops),
            "sglang.srt.layers.attention.dsv4.ppu_mega_prefill": helpers,
        }
        for context in (
            patch.dict(sys.modules, modules),
            patch.dict(
                os.environ,
                {"DG_EP16_VERIFY_GEMM": "1", "DG_EP16_WO_SMALL": "1"},
                clear=True,
            ),
        ):
            context.start()
            self.addCleanup(context.stop)

        self.configure_layer()

    def configure_layer(self):
        self.g["_WO_SMALL"] = os.getenv("DG_EP16_WO_SMALL") == "1"
        self.layer._init_ppu_projection()

    def test_projection_settings_are_fixed_at_initialization(self):
        self.enabled.return_value = False
        self.assertTrue(self.layer._ep8_fused_wo(256, self.batch))
        self.configure_layer()
        self.assertFalse(self.layer._ep8_fused_wo(256, self.batch))

    def run_projection(self, m, out=None):
        self.configure_layer()
        x, sf, counts = MagicMock(), MagicMock(), MagicMock()
        x.shape = (8, m, 4096) if m == 128 else (m, 8, 4096)
        counts.shape, counts.dtype, counts.device = (8,), self.torch.int32, x.device
        x.__getitem__.return_value.shape = (m, 8, 4096)
        result = (x, sf, counts) if m == 128 and out is None else (x, sf)
        return self.layer._mega_core(
            NS(shape=(m, 64, 512)),
            None,
            self.batch,
            NS(forward=Mock(return_value=result)),
            True,
            out,
        )

    def test_fused_and_declined(self):
        for m, op in [
            (128, self.ops.ppu0017_try_wo_a_small),
            (256, self.ops.ppu0017_try_wo_a_flash),
        ]:
            op.return_value = True
            self.assertEqual(len(self.run_projection(m)), 2)
            op.assert_called_once()
            op.return_value = False
            self.assertEqual(self.run_projection(m), "fallback")

    def test_no_unsupported_dispatch(self):
        for m in (1, 64, 192, 255, 257, 512):
            self.assertFalse(self.layer._ep8_fused_wo(m, self.batch))
        self.assertEqual(self.run_projection(256, object()), "fallback")
        self.enabled.return_value = False
        self.assertEqual(self.run_projection(256), "fallback")
        self.enabled.return_value = True
        self.verify.return_value = False
        self.assertEqual(self.run_projection(128), "fallback")
        self.verify.return_value = True
        with patch.dict(os.environ, SGLANG_OPT_DSV41_WO_A_PACK_256="1"):
            self.assertEqual(self.run_projection(256), "fallback")
        self.parallel.moe_ep_size = 16
        self.assertEqual(self.run_projection(256), "fallback")
        self.ops.ppu0017_try_wo_a_flash.assert_not_called()
        self.ops.ppu0017_try_wo_a_small.assert_not_called()

    def test_native_prerequisites_and_layout(self):
        for key, m in [
            ("DG_EP16_VERIFY_GEMM", 128),
            ("DG_EP16_VERIFY_GEMM", 256),
            ("DG_EP16_WO_SMALL", 128),
            ("DG_PPU_FP8_1X3", 256),
            ("SGLANG_OPT_DSV41_WO_A_DIRECT_256", 256),
        ]:
            with patch.dict(
                os.environ, {key: "1" if key.startswith("SGLANG") else "0"}
            ):
                self.assertEqual(self.run_projection(m), "fallback")
        for target, attr, val in [
            (self.parallel, "attn_dp_size", 4),
            (self.layer, "attn_tp_size", 2),
            (self.layer.wo_b, "weight_scale_inv_ppu_packed", None),
        ]:
            with patch.object(target, attr, val):
                self.assertEqual(self.run_projection(256), "fallback")
        self.ops.ppu0017_try_wo_a_flash.assert_not_called()
        self.ops.ppu0017_try_wo_a_small.assert_not_called()
        del self.ops.ppu0017_try_wo_a_flash, self.ops.ppu0017_try_wo_a_small
        self.assertEqual(self.run_projection(256), "fallback")
        self.assertEqual(
            self.fallback.call_args.kwargs, {"out": None, "quantize_for_wo_b": False}
        )
        self.assertEqual(self.run_projection(128), "fallback")
        self.assertEqual(len(self.fallback.call_args.args), 5)

    def test_einsum_conflict_is_explicit(self):
        self.layer.mega_wo_a_einsum = True
        for m in (128, 256):
            with self.assertRaisesRegex(RuntimeError, "incompatible with MXFP8 einsum"):
                self.run_projection(m)
        self.assertEqual(self.run_projection(64), "einsum")
        self.enabled.return_value = False
        self.assertEqual(self.run_projection(256), "einsum")

    def test_registered_layout_switches(self):
        for key in (
            "SGLANG_OPT_DSV41_WO_A_PACK_256",
            "SGLANG_OPT_DSV41_WO_A_DIRECT_256",
        ):
            for value in ("false", "no", "0", "YES", "true", "1"):
                with patch.dict(os.environ, {key: value}):
                    self.configure_layer()
                    self.assertEqual(
                        self.layer._ep8_fused_wo(256, self.batch),
                        value in ("false", "no", "0"),
                    )

    def test_no_native_namespace(self):
        with patch.dict(sys.modules, {"deep_gemm": NS()}):
            for m in (128, 256):
                self.assertEqual(self.run_projection(m), "fallback")

    def test_reject_different_wo_b_input_routes(self):
        self.g["_WO_VERIFY"] = True
        ref = self.fallback.return_value = MagicMock()
        quant = NS(
            sglang_per_token_group_quant_fp8_packed_ue8m0=Mock(
                return_value=(MagicMock(), MagicMock())
            )
        )
        self.layer._project_wo_b = Mock(side_effect=lambda x: isinstance(x, tuple))
        self.torch.equal.side_effect = [True, True, True, False]
        with (
            patch.dict(
                sys.modules,
                {
                    "sglang.kernels.ops.quantization.per_token_group_quant_packed_sfa": quant
                },
            ),
            self.assertRaisesRegex(RuntimeError, "EP8 WO_B mismatch"),
        ):
            self.run_projection(256)
        fused, ordinary = self.layer._project_wo_b.call_args_list
        self.assertIsInstance(fused.args[0], tuple)
        self.assertIs(ordinary.args[0], ref)
        self.assertFalse(hasattr(self.layer, "_wo_checked"))

    def test_cold_and_verified_capture(self):
        self.g["_WO_VERIFY"] = True
        self.torch.cuda.is_current_stream_capturing.return_value = True
        for m in (128, 256):
            self.assertEqual(self.run_projection(m), "fallback")
        self.ops.ppu0017_try_wo_a_flash.assert_not_called()
        self.ops.ppu0017_try_wo_a_small.assert_not_called()
        self.layer._wo_small_checked = (128,)
        self.assertEqual(len(self.run_projection(128)), 2)
        self.assertEqual(self.run_projection(256), "fallback")
        self.layer._wo_checked = True
        self.assertEqual(len(self.run_projection(256)), 2)
        self.torch.equal.assert_not_called()

    def test_reject_byte_mismatch(self):
        self.g["_WO_VERIFY"] = True
        self.fallback.return_value = (MagicMock(), MagicMock())
        self.torch.equal.side_effect = [True, False]
        with self.assertRaisesRegex(RuntimeError, "grouped bytes differ"):
            self.run_projection(128)
        self.assertFalse(hasattr(self.layer, "_wo_small_checked"))
        self.torch.equal.side_effect = [False]
        self.fallback.return_value = MagicMock()
        with (
            patch.dict(
                sys.modules,
                {
                    "sglang.kernels.ops.quantization.per_token_group_quant_packed_sfa": MagicMock()
                },
            ),
            self.assertRaisesRegex(RuntimeError, "BF16 mismatch"),
        ):
            self.run_projection(256)
        self.assertFalse(hasattr(self.layer, "_wo_checked"))


if __name__ == "__main__":
    unittest.main()
