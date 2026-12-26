# SPDX-License-Identifier: Apache-2.0
"""Read-only availability check. Never import code discovered on shared storage."""

import base64
import hashlib
import importlib.util
import json
import os
import re
import shutil
import sys
from pathlib import Path

PACKAGES = ("opf", "opforge", "operatorsforge", "operators_forge")
COMMON = set(
    "opt tools tool toolchain packages package python wheels wheel share software "
    "apps ci ops sdk deploy srv_deployment deployment public common inference "
    "operator_cache bin release current latest dist lib src devops deployments "
    "opensource open_source operator operators ai aisw shared infra sglang_ci "
    "toolchains benchmarks bench benchmark prebuilt build runtime resources "
    "python3.10 python3.11 python3.12 python3.13 site-packages dist-packages".split()
)
BENCH = "tools/DenseGemmOpBench.py"
REPLAY = "opf/replay/densegemm_op_bench.py"


def readable(path):
    return path.is_file() and os.access(path, os.R_OK)


def inspect(root):
    pending = [(root, 0, False)]
    result = dict(visible=root.is_dir(), matches=[], denied=0, wheels=0, named_dirs=0)
    if not result["visible"]:
        return result
    known = root / "OperatorsForge" / "srv_deployment" / "OperatorsForge"
    result["standard"] = readable(known / BENCH) and readable(known / REPLAY)
    result["limited"] = False
    visited = set()
    while pending:
        current, depth, relevant = pending.pop()
        if len(visited) >= 150:
            result["limited"] = True
            break
        if current in visited:
            continue
        visited.add(current)
        if relevant or current.name == "tools":
            base = current.parent if current.name in ("tools", "opf") else current
            tools = readable(base / BENCH)
            module = readable(base / REPLAY)
            if tools or module:
                parts = base.relative_to(root).parts
                label = [
                    p if p.lower() in COMMON | set(PACKAGES) else "*" for p in parts
                ]
                row = dict(location=label, dense=tools, replay=module)
                row["generator"] = (base / "opf/generator").is_dir()
                row["attention"] = readable(base / "tools/FAOpBench.py")
                row["per_token"] = readable(base / "tools/PerTokenOpBench.py")
                version = base / "opf/version.py"
                if readable(version):
                    with version.open("rb") as stream:
                        m = re.search(
                            rb"""__version__\s*=\s*['"]([0-9.]{1,24})""",
                            stream.read(4096),
                        )
                    if m:
                        row["version"] = m[1].decode()
                if module:
                    with (base / REPLAY).open("rb") as stream:
                        row["replay_id"] = hashlib.sha256(
                            stream.read(2**20)
                        ).hexdigest()[:16]
                if row not in result["matches"]:
                    result["matches"].append(row)
                if tools and module:
                    continue
        if depth >= 5:
            continue
        try:
            with os.scandir(current) as entries:
                for i, entry in enumerate(entries):
                    if i >= 8000:
                        result["limited"] = True
                        break
                    name = entry.name.lower()
                    normalized = re.sub("[-_]", "", name)
                    named = (
                        "opforge" in normalized
                        or "operatorsforge" in normalized
                        or name == "opf"
                    )
                    if name.endswith(".whl") and (named or name.startswith("opf-")):
                        result["wheels"] += int(readable(Path(entry.path)))
                    common = name in COMMON
                    versioned = relevant and re.fullmatch(r"v?[0-9.]+", name)
                    if (common or named or versioned) and entry.is_dir(
                        follow_symlinks=named
                    ):
                        result["named_dirs"] += int(named)
                        pending.append((Path(entry.path), depth + 1, relevant or named))
        except OSError:
            result["denied"] += 1
    return result


def check():
    stage = Path(".ppu-infra/cluster-run/scripts/submit.sh").read_text()
    mounts = re.findall(r'^\s*"[^"|]+\|(/[^"|]+)\|/[^"|]+"$', stage, re.M)
    if len(mounts) != 3:
        raise SystemExit("Unexpected backend mount contract")
    modules = [*PACKAGES, "deep_gemm"]
    result = {
        "modules": {m: importlib.util.find_spec(m) is not None for m in modules},
        "commands": {
            m: bool(shutil.which(m)) for m in (*PACKAGES, "DenseGemmOpBench.py")
        },
    }
    for n, root in enumerate(
        [*mounts, "/opt", "/usr/local", "/workspace", "/opt/conda"]
    ):
        result["root" + str(n)] = inspect(Path(root))
    for key in ("OPF_HOME", "OPF_ROOT", "OPFORGE_HOME", "OPERATORSFORGE_HOME"):
        if os.environ.get(key, "").startswith("/"):
            base = Path(os.environ[key])
            result[key] = readable(base / BENCH) and readable(base / REPLAY)
    return result


def report():
    job = os.environ["CHECK_NAME"]
    if not re.fullmatch("[a-z0-9-]{1,100}", job):
        raise SystemExit("Invalid job")
    path = Path(os.environ["CHECK_LOGS"]) / job / "monitor.log"
    data = re.findall(
        r"OPF_CHECK ([A-Za-z0-9+/=]{16,16384})", path.read_text(errors="replace")
    )
    if not data:
        raise SystemExit("No worker report")
    print("OPF_WORKER", json.loads(base64.b64decode(data[-1], validate=True)))


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report()
    elif sys.argv[1] == "runner":
        print("OPF_RUNNER", check())
    else:
        print(
            "OPF_CHECK",
            base64.b64encode(json.dumps(check()).encode()).decode(),
            flush=True,
        )
