# SPDX-License-Identifier: Apache-2.0
"""Compare aggregate cache counters in this draft's four retained GLM runs."""

import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recipe_cluster_config as cfg
import recipe_retention as retained

RUNS = (("52283511316-1", "f03424714695"), ("52291515982-1", "98d6e3de6a17"))
RETEST = (("52304818400-1", "df6035818fe2"), ("52312223867-1", "df6035818fe2"))
EVENT = re.compile(r"(No cache file exist|Saved_file): ([^ \r\n]+?\.bin)")


def category(path):
    if "/rtc/cache/" in path:
        return "private"
    if "/rtccache/" in path:
        return "sdk"
    return "other"


def scan(stream, found, counters):
    for line in stream:
        if b"offline_cache.hpp" not in line:
            continue
        text = line.decode(errors="replace")
        if "mkdir: cannot create directory" in text and "/rtc/cache/" in text:
            counters["private_mkdir_errors"] += 1
            if "File exists" in text:
                counters["private_mkdir_exists"] += 1
                for chip in re.findall(r"/rtc/cache/(PPU[0-9]{4})", text):
                    found["miss"]["racing_chips"].add(chip)
            if "Permission denied" in text or "Read-only file system" in text:
                counters["private_mkdir_denied"] += 1
        if "The dir is not writable" in text and "/rtc/cache/" in text:
            counters["private_not_writable"] += 1
        if "Use root dir: " in text:
            counters["roots_" + category(text.split("Use root dir: ")[1])] += 1
        if "The set dir is not access" in text:
            counters["inaccessible_" + category(text)] += 1
        for action, path in EVENT.findall(text):
            event = "miss" if action.startswith("No") else "save"
            key = "/".join(Path(path).parts[-2:])
            found[event][category(path)].add(key)
            found[event]["all"].add(key)
            found[event]["paths"].add(path)


def one(fd, run, sha):
    found = {"miss": defaultdict(set), "save": defaultdict(set)}
    counts = Counter()
    # retain() stores single-node server logs by basename in the model directory.
    prefix = f"{run}/{sha}/fast_sanity/glm-5.3-flash"
    for suffix in ("2l", "full"):
        try:
            stream = retained._open_safe_relative_regular_file(
                fd, f"{prefix}/sglang_serve_fast_{suffix}.log"
            )
        except FileNotFoundError:
            continue
        with stream:
            if os.fstat(stream.fileno()).st_size > 512 * 1024 * 1024:
                raise ValueError
            scan(stream, found, counts)
            counts["logs"] += 1
    if not counts["logs"]:
        raise ValueError
    for event, groups in found.items():
        for group in ("all", "paths", "private", "sdk", "other"):
            counts[event + "_" + group] = len(groups[group])
        counts[event + "_overlap"] = len(
            groups["private"] & (groups["sdk"] | groups["other"])
        )
    counts["paired_keys"] = len(found["miss"]["all"] & found["save"]["all"])
    counts["distinct_racing_chips"] = len(found["miss"]["racing_chips"])
    counts["sdk_saved_on_racing_chip"] = sum(
        key.split("/")[0] in found["miss"]["racing_chips"]
        for key in found["save"]["sdk"]
    )
    return counts, found


def compare(root):
    fd = os.open(root, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    try:
        (cold, x), (hot, y) = [one(fd, *pair) for pair in RUNS]
    finally:
        os.close(fd)
    changes = {}
    for group in ("all", "private", "sdk", "other"):
        changes["repeat_" + group] = len(x["save"][group] & y["miss"][group])
    changes["hot_missed_cold_private"] = len(y["miss"]["all"] & x["save"]["private"])
    changes["hot_only"] = len(y["miss"]["all"] - x["save"]["all"])
    return {"cold": cold, "hot": hot, "cross": changes}


def warmup(text):
    # TP0 runs the warmup loop. A progress bar can render 100% more than
    # once. Use the last complete record per JIT invocation, in whole seconds.
    groups = re.split(r"Try DeepGEMM JIT Compiling for ", text)
    counts = {
        "jit_groups": len(groups) - 1,
        "jit_tp0": len(re.findall(r"TP0[^\]\n]*\] Try DeepGEMM JIT Compiling", text)),
        "complete_groups": 0,
        "warmup_s": 0,
        "bars": text.count("DeepGEMM warmup:"),
    }
    for group in groups[1:]:
        records = re.findall(
            r"DeepGEMM warmup:\s*100%\|[^\r\n|]*\|\s*(\d+)/\1\s+\[([0-9:]{4,10})<",
            group,
        )
        if records:
            seconds = 0
            for value in records[-1][1].split(":"):
                seconds = 60 * seconds + int(value)
            counts["complete_groups"] += 1
            counts["warmup_s"] += seconds
    for label, prefix in (
        ("graph", "Capture target decode CUDA graph end"),
        ("weights", "Load weight end"),
    ):
        times = re.findall(re.escape(prefix) + r"[^\r\n]*?elapsed=([0-9.]+) s", text)
        if times:
            counts[label + "_max_cs"] = round(100 * max(map(float, times)))
    return counts


def dg_counts(fd, run, sha):
    prefix = f"{run}/{sha}/fast_sanity/glm-5.3-flash"
    counts = {}
    for name in (
        "runtime.log",
        "sglang_serve_fast_full.log",
        "sglang_serve_fast_2l.log",
    ):
        try:
            log = retained._open_safe_relative_regular_file(fd, f"{prefix}/{name}")
        except FileNotFoundError:
            continue
        with log:
            if os.fstat(log.fileno()).st_size > 256 * 1024 * 1024:
                raise ValueError
            text = log.read().decode(errors="replace")
        if name == "runtime.log":
            counts["runtime"] = 1
            for op in ("DeepGEMM", "RTC"):
                for tag, key in (
                    ("snapshot restored_keys", "restored"),
                    ("shared export_keys", "added"),
                ):
                    values = re.findall(rf"{op} {tag}=(\d+)", text)
                    if len(values) == 1:
                        counts[f"{op}_{key}"] = int(values[0])
                counts[f"{op}_skipped"] = len(
                    re.findall(rf"{op} snapshot \w+ skipped", text)
                )
        else:
            counts.update(warmup(text))
    return counts


def main():
    backend = Path(".ppu-infra")
    if (
        subprocess.check_output(["git", "-C", backend, "rev-parse", "HEAD"])
        .decode()
        .strip()
        != cfg.NAS_BACKEND_SHA
    ):
        raise ValueError
    config = cfg.staging_root(backend) / cfg.CONFIG_NAME
    settings = cfg.load_settings(config, os.environ["PPU_CI_K8S_CONFIG_SHA256"])
    raw, _ = cfg.resolve_retention_root(
        os.environ, settings, config / "output/retained"
    )
    root = retained.validate_retention_root(raw, os.environ)
    base = retained._safe_subdir(root, retained.RETENTION_SUBPATH)
    if base is None:
        raise ValueError
    reports = compare(base)
    fd = os.open(base, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    try:
        for i, pair in enumerate((*RUNS, *RETEST), 1):
            reports[f"startup_{i}"] = dg_counts(fd, *pair)
    finally:
        os.close(fd)
    for group, counts in reports.items():
        # Only fixed labels and bounded aggregate integers can leave the runner.
        if not all(type(v) is int and 0 <= v <= 1000000 for v in counts.values()):
            raise ValueError
        print("RTC_RECEIPT", group, json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.exit(
            f"Could not confirm both retained RTC receipts ({type(exc).__name__})."
        )
