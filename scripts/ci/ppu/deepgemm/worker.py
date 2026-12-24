# SPDX-License-Identifier: Apache-2.0
import os
import runpy
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path

executor = Path.cwd() / "scripts/ci/ppu"
sys.path.insert(0, str(executor))
sys.path.insert(0, str(Path(__file__).resolve().parent))
tracking = nullcontext()
if hits := os.environ.get("PPU_CI_DEEPGEMM_HITS"):
    from recipe_deepgemm_usage import track_usage

    tracking = track_usage(Path(os.environ["DG_JIT_CACHE_DIR"]), Path(hits))
with tracking:
    if sys.argv[1:2] == ["--"]:
        sys.exit(subprocess.call(sys.argv[2:]))
    runpy.run_path(str(executor / "recipe_runner.py"), run_name="__main__")
