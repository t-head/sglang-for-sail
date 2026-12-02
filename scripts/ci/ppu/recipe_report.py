# SPDX-License-Identifier: Apache-2.0
"""Prepare the public candidate result from private run files."""

import json
import os
import sys
from pathlib import Path

from recipe_diagnostics import failure_reason
from recipe_publish import LEGACY_CASES, LEGACY_SCHEMA, UT_SCHEMA, validate_ut
from recipe_retention import retain


def legacy_result(env, source):
    cases = {
        name: {"status": "not_run", "duration_s": None}
        for name in LEGACY_CASES.values()
    }
    metrics = source / "suite-metrics.jsonl"
    seen = set()
    if metrics.is_symlink() or (
        metrics.exists() and (not metrics.is_file() or metrics.stat().st_size > 8192)
    ):
        raise ValueError("invalid private suite metrics")
    if metrics.is_file():
        for line in metrics.read_text().splitlines():
            row = json.loads(line)
            name = LEGACY_CASES[row["test_file"]]
            if (
                row["kind"] != "file"
                or name in seen
                or row["status"] not in {"pass", "fail"}
            ):
                raise ValueError("invalid private suite record")
            seen.add(name)
            cases[name] = {"status": row["status"], "duration_s": row["duration"]}
    return {
        "schema": LEGACY_SCHEMA,
        "source_sha": env["PPU_CI_SOURCE_SHA"],
        "board": env["PPU_CI_BOARD"],
        "private_retention": env["PPU_LEGACY_RETAINED"] == "true",
        "outcome": "pass" if env["RECIPE_OUTCOME"] == "success" else "fail",
        "cases": cases,
    }


def ut_result(env, source):
    summary = source / "unit-summary.json"
    counters = {"passed": 0, "total": 0, "outcome": "fail"}
    if summary.exists():
        if (
            summary.is_symlink()
            or not summary.is_file()
            or summary.stat().st_size > 4096
        ):
            raise ValueError("invalid private PPU UT summary")
        counters = json.loads(summary.read_text())
        if set(counters) != {"passed", "total", "outcome"}:
            raise ValueError("invalid private PPU UT counters")
    result = {
        "schema": UT_SCHEMA,
        "source_sha": env["PPU_CI_SOURCE_SHA"],
        "board": env["PPU_CI_BOARD"],
        "suite": env["PPU_CI_SUITE"],
        "private_retention": env["PPU_LEGACY_RETAINED"] == "true",
        "passed": counters["passed"],
        "total": counters["total"],
        "outcome": "pass"
        if env["RECIPE_OUTCOME"] == "success" and counters["outcome"] == "pass"
        else "fail",
    }
    validate_ut(result)
    return result


def main():
    env = os.environ.copy()
    source = Path(env["PPU_CI_ARTIFACT_DIR"])
    outcome = env["RECIPE_OUTCOME"]
    if env["TIER"] in ("legacy", "unit_tests"):
        result = (
            legacy_result(env, source)
            if env["TIER"] == "legacy"
            else ut_result(env, source)
        )
        Path(sys.argv[1]).write_text(json.dumps(result, allow_nan=False) + "\n")
        return 0
    try:
        retain(env)
        retained = True
    except (KeyError, OSError, ValueError, RuntimeError):
        retained = False
    result = {}
    if retained:
        runner_summary = source / "results/summary.json"
        if runner_summary.is_file() and not runner_summary.is_symlink():
            if runner_summary.stat().st_size > 8192:
                raise ValueError("unexpected result size")
            result = json.loads(runner_summary.read_text())
    if outcome == "success" and result.get("outcome") != "pass":
        outcome = "failure"
    if outcome != "success" or not retained:
        result["failure_phase"] = (
            failure_reason(source) if retained else "private_retention"
        )
    skip_wheel_install = env.get("PPU_CI_SKIP_WHEEL_INSTALL") == "true"
    result.update(
        schema="ppu-sanity/v1",
        tier=env["TIER"],
        model=env["MODEL_KEY"],
        source_sha=env["PPU_CI_SOURCE_SHA"],
        private_retention=retained,
        route="prebuilt-image"
        if skip_wheel_install
        else "native-build + sglang-release-runtime",
        outcome="pass" if outcome == "success" and retained else "fail",
    )
    if env.get("PPU_CI_BOARD") == "OAM-810E":
        result["board"] = "OAM-810E"
    if retained:
        provenance = source / "provenance.json"
        if provenance.is_file() and not provenance.is_symlink():
            record = json.loads(provenance.read_text())
            for key in ("runtime_image", "recipe_tree_sha256"):
                result[key] = record[key]
        versions = source / "runtime-versions.json"
        if (
            versions.is_file()
            and not versions.is_symlink()
            and versions.stat().st_size <= 4096
        ):
            parsed_versions = json.loads(versions.read_text())
            if isinstance(parsed_versions, dict) and parsed_versions:
                result["runtime_versions"] = parsed_versions
    Path(sys.argv[1]).write_text(json.dumps(result, allow_nan=False) + "\n")
    return int(result["outcome"] != "pass")


if __name__ == "__main__":
    raise SystemExit(main())
