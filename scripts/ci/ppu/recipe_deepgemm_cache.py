# SPDX-License-Identifier: Apache-2.0
"""Prepare private DeepGEMM caches and summarize the single-Pod CI experiment."""

import argparse
import json
import re
import shutil
import stat
import time
from pathlib import Path


def seed(source: Path, target: Path) -> dict:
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
    copy_s = round(time.monotonic() - start, 3)
    print(f"DeepGEMM seed files={files} copy_s={copy_s:.3f}")
    return {"files": files, "copy_s": copy_s}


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
    report = {"seed": json.loads((results / "deepgemm-seed.json").read_text())}
    for leg, summary, prefix in (
        ("cold", "deepgemm-cold-summary.json", "deepgemm-cold-"),
        ("warm", "summary.json", "sglang_serve_"),
    ):
        data = json.loads((results / summary).read_text())
        logs = [
            results / f"{prefix}{label}.log" for label in ("fast_2l", "fast_full")
        ]
        readings = [warmup_metrics(log) for log in logs if log.is_file()]
        if not readings:
            raise ValueError(f"missing Fast Sanity server log for {leg} leg")
        report[leg] = {
            "cold_start_s": data["cold_start_s"],
            "config_digest": data["config_digest"],
            "warmup_groups": sum(reading["warmup_groups"] for reading in readings),
            "warmup_s": sum(reading["warmup_s"] for reading in readings),
        }
    report["same_config"] = (
        report["cold"]["config_digest"] == report["warm"]["config_digest"]
    )
    report["saved"] = {
        key: round(report["cold"][key] - report["warm"][key], 3)
        for key in ("warmup_s", "cold_start_s")
    }
    (results / "deepgemm-cache-ab.json").write_text(
        json.dumps(report, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, sort_keys=True))
    if report["cold"]["warmup_s"] and not report["seed"]["files"]:
        raise ValueError("DeepGEMM cold leg performed warmup but produced no cache files")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    copy = commands.add_parser("seed")
    copy.add_argument("source", type=Path)
    copy.add_argument("target", type=Path)
    copy.add_argument("--metrics", type=Path)
    experiment = commands.add_parser("compare")
    experiment.add_argument("results", type=Path)
    args = parser.parse_args()
    if args.command == "seed":
        metrics = seed(args.source, args.target)
        if args.metrics:
            args.metrics.write_text(json.dumps(metrics) + "\n", encoding="utf-8")
    else:
        compare(args.results)


if __name__ == "__main__":
    main()
