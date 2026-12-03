# SPDX-License-Identifier: Apache-2.0
"""Prepare private DeepGEMM caches and summarize the single-Pod CI experiment."""

import argparse
import json
import re
import shutil
import stat
import time
from pathlib import Path


def seed(source: Path, target: Path, *, required: bool) -> None:
    start = time.monotonic()
    files = 0
    if source.is_dir() and not source.is_symlink():
        for entry in source.rglob("*"):
            relative = entry.relative_to(source)
            if relative.parts[0] == "locks":
                continue
            mode = entry.lstat().st_mode
            if stat.S_ISDIR(mode):
                continue
            if not stat.S_ISREG(mode):
                raise ValueError(f"unexpected DeepGEMM cache entry: {relative}")
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            # Copy data only so image permissions and timestamps do not carry over.
            shutil.copyfile(entry, destination)
            files += 1
    if required and not files:
        raise ValueError("DeepGEMM cold leg produced an empty cache")
    print(f"DeepGEMM seed files={files} copy_s={time.monotonic() - start:.3f}")


_WARMUP_DONE = re.compile(
    r"DeepGEMM warmup: 100%\|[^|\n]+\|\s+(\d+)/(\d+)\s+\[(\d+(?::\d+){1,2})<"
)


def warmup_metrics(log: Path) -> dict:
    count = 0
    seconds = 0
    with log.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            for done, total, duration in _WARMUP_DONE.findall(line):
                if done != total:
                    continue
                count += 1
                elapsed = 0
                for field in duration.split(":"):
                    elapsed = elapsed * 60 + int(field)
                seconds += elapsed
    return {"warmup_groups": count, "warmup_s": seconds}


def compare(results: Path) -> None:
    report = {}
    for leg, summary, log in (
        ("cold", "deepgemm-cold-summary.json", "deepgemm-cold-server.log"),
        ("warm", "summary.json", "sglang_serve_fast_full.log"),
    ):
        report[leg] = {
            "cold_start_s": json.loads((results / summary).read_text())["cold_start_s"],
            **warmup_metrics(results / log),
        }
    if not report["cold"]["warmup_groups"]:
        raise ValueError("DeepGEMM cold leg recorded no completed warmup")
    report["saved"] = {
        key: round(report["cold"][key] - report["warm"][key], 3)
        for key in ("warmup_s", "cold_start_s")
    }
    (results / "deepgemm-cache-ab.json").write_text(
        json.dumps(report, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    copy = commands.add_parser("seed")
    copy.add_argument("source", type=Path)
    copy.add_argument("target", type=Path)
    copy.add_argument("--required", action="store_true")
    experiment = commands.add_parser("compare")
    experiment.add_argument("results", type=Path)
    args = parser.parse_args()
    if args.command == "seed":
        seed(args.source, args.target, required=args.required)
    else:
        compare(args.results)


if __name__ == "__main__":
    main()
