"""Build the optional PPU Draft Markov W2 cache kernel."""

import argparse
import importlib.util
import os
import subprocess
import tempfile
from pathlib import Path


def main() -> None:
    kernels = Path(__file__).resolve().parents[1] / "python/sglang/kernels"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sdk", type=Path, default=os.environ.get("PPU_SDK", "/usr/local/PPU_SDK")
    )
    parser.add_argument("--deepgemm-include", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    filename = "markov-cache-w2.hgbin"
    output = args.output or kernels / "ops/speculative/dspark" / filename
    include = args.deepgemm_include
    if include is None:
        spec = importlib.util.find_spec("deep_gemm")
        if spec is None or spec.origin is None:
            parser.error("install PPU DeepGEMM or pass --deepgemm-include")
        include = Path(spec.origin).resolve().parent / "include"
    hgcc = args.sdk / "bin/hgcc"
    if (
        not hgcc.is_file()
        or not (include / "deep_gemm/impls/ppu0015_bf16_gemm_cute_free.cuh").is_file()
    ):
        parser.error("missing hgcc or matching PPU DeepGEMM headers")

    source = kernels / "jit/csrc/deepseek_v4" / "markov-cache-w2.cu"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        artifact = Path(temp) / filename
        subprocess.run(
            [
                str(hgcc),
                "--hgbin",
                "-O3",
                "-std=c++17",
                "--use_fast_math",
                "--gpu-architecture=ppu_15",
                "--extended-lambda",
                "--expt-relaxed-constexpr",
                "-D__HGGCCC_EXTENDED_LAMBDA__",
                "-D_USE_MATH_DEFINES",
                "-Xllvm",
                "-ppu-max-alloca-byte-size=320",
                "-Xllvm",
                "-ppu-sink-async-addr=true",
                "-Xllvm",
                "-ppu-sink-load-addr=true",
                "-Xllvm",
                "-ppu-sink-store-addr=true",
                f"-I{include}",
                f"-I{include / 'actlize_v1.0.0'}",
                f"-I{args.sdk / 'include'}",
                str(source),
                "-o",
                str(artifact),
            ],
            check=True,
        )
        artifact.replace(output)
    print(output)


if __name__ == "__main__":
    main()
