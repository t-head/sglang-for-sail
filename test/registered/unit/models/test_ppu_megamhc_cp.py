"""CPU dispatch coverage for the PPU CP Prefill MegaMHC boundary."""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")


class TestPpuMegaMhcCp(CustomTestCase):
    def test_cp_prefill_does_not_change_decode_dispatch(self):
        path = (
            Path(__file__).resolve().parents[4]
            / "python/sglang/srt/models/deepseek_v4_mhc.py"
        )
        names = {"_can_use_mega_mhc", "_can_use_decode_post_combine", "_post_fusion"}
        nodes = [
            node
            for node in ast.parse(path.read_text(encoding="utf-8")).body
            if isinstance(node, ast.FunctionDef) and node.name in names
        ]
        self.assertEqual({node.name for node in nodes}, names)
        future = ast.ImportFrom(
            module="__future__", names=[ast.alias(name="annotations")], level=0
        )
        tree = ast.fix_missing_locations(
            ast.Module(body=[future, *nodes], type_ignores=[])
        )
        platform = SimpleNamespace(is_sail=True, is_blackwell=False)
        forward = SimpleNamespace(sp_active=False)
        fused = Mock(return_value=("residual", "normalized", "stats"))

        # This matrix covers the PPU BF16 dispatch only. Make a surprise entry
        # into Blackwell or quantized dispatch fail with a diagnostic, rather
        # than a missing global in the isolated production function.
        def unexpected_branch(name):
            return Mock(side_effect=AssertionError(f"unexpected PPU BF16 path: {name}"))

        scope = {
            "MhcExpertPair": type("MhcExpertPair", (), {}),
            "get_platform": lambda: platform,
            "get_forward": lambda: forward,
            "can_use_mega_mhc_prefill": lambda batch: batch.mode == "extend",
            "can_use_mega_mhc_decode": lambda batch: batch.mode in {"decode", "verify"},
            "_mega_mhc_cp_prefill_batch": lambda batch: False,
            "mega_mhc_capabilities": lambda: (False, False),
            "try_mhc_mega_boundary": fused,
            "post": lambda *args: "fallback",
            "HcState": lambda *values: values,
            "HcNormed": lambda value: value,
            "get_parallel": unexpected_branch("Blackwell configuration"),
            "fused_mxfp8_rows": unexpected_branch("MXFP8 eligibility"),
            "empty_deepgemm_mxfp8_pair": unexpected_branch("MXFP8 allocation"),
            "HcQuantized": unexpected_branch("quantized handoff"),
            "DECODE_POST_COMBINE_MAX_ROWS": 1024,
        }
        exec(compile(tree, str(path), "exec"), scope)

        cfg = SimpleNamespace(
            cp_prefill=True,
            pre_from_prev=True,
            mult=4,
            hidden=5120,
            rms_eps=1e-6,
            eps=1e-6,
            sinkhorn_iters=20,
        )
        norm = SimpleNamespace(weight=object(), variance_epsilon=1e-6)
        boundary = SimpleNamespace(
            norm_fusable=True,
            hc=SimpleNamespace(
                cfg=cfg, fn=object(), scale=object(), base=object(), norm=norm
            ),
            accepts_mxfp8_deepgemm=False,
            mega_moe_input=None,
            ppu_routed_mxfp4_target=None,
        )
        for mode, cp, ppu, sp, rows, eligible, post_fused in (
            ("extend", True, True, False, 128, True, True),
            ("extend", True, True, False, 0, True, False),
            ("extend", True, False, False, 128, False, False),
            ("extend", True, True, True, 128, False, False),
            ("decode", True, True, False, 32, False, False),
            ("verify", True, True, False, 128, False, False),
            ("decode", False, True, False, 32, True, True),
            ("verify", False, True, False, 128, True, True),
        ):
            with self.subTest(mode=mode, cp=cp, ppu=ppu, sp=sp, rows=rows):
                cfg.cp_prefill = cp
                platform.is_sail = ppu
                forward.sp_active = sp
                # Eager CP may use Prefill fusion without changing the
                # independently gated non-CP Decode and Verify routes.
                boundary.extend = mode == "extend"
                batch = SimpleNamespace(mode=mode)
                self.assertEqual(scope["_can_use_mega_mhc"](cfg, batch), eligible)
                fused.reset_mock()
                out = scope["_post_fusion"](
                    SimpleNamespace(cfg=cfg),
                    SimpleNamespace(shape=(rows,), device="cuda:0"),
                    object(),
                    ("pre", "post", "comb"),
                    boundary,
                    batch,
                )
                self.assertEqual(fused.called, post_fused)
                if post_fused:
                    self.assertIsNone(fused.call_args.kwargs["y_fp8"])
                    self.assertIsNone(fused.call_args.kwargs["y_fp4"])
                self.assertEqual(
                    out,
                    ("residual", "pre", "normalized", "stats")
                    if post_fused
                    else ("fallback", "pre"),
                )


if __name__ == "__main__":
    unittest.main()
