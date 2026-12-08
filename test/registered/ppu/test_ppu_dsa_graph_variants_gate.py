import runpy
from pathlib import Path

from sglang.test.ci.ci_register import register_cpu_ci, register_ppu_ci

# The gate test needs no accelerator: register it for both the normal CPU
# suite (per test/registered/unit/README.md) and the opt-in PPU suite.
register_cpu_ci(est_time=5, suite="base-a-test-cpu")
register_ppu_ci(est_time=5, suite="extra-test-1-gpu-ppu")


if __name__ == "__main__":
    # CPU-only gate regression for the DSA dual-graph variant factory
    # (test/ppu/unit source script); no device, weights, or server needed.
    test_dir = (
        Path(__file__).resolve().parents[2] / "ppu" / "unit" / "layers" / "attention"
    )
    runpy.run_path(
        str(test_dir / "test_dsa_graph_variants_gate.py"),
        run_name="__main__",
    )
