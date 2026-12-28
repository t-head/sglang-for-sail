# SPDX-License-Identifier: Apache-2.0
"""Count SDK cache events only for the two GLM runs of this draft PR."""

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
    for group, counts in compare(base).items():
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
