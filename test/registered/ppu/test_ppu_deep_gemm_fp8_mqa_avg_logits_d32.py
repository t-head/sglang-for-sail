import runpy
from pathlib import Path

from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=40, suite="extra-test-1-gpu-ppu")


if __name__ == "__main__":
    # The standalone test starts native-call workers that never import SGLang.
    test_dir = Path(__file__).resolve().parents[2] / "ppu" / "unit"
    runpy.run_path(
        str(test_dir / "test_deep_gemm_fp8_mqa_avg_logits_d32.py"),
        run_name="__main__",
    )
