# SPDX-License-Identifier: Apache-2.0
"""Summarize failed registrations from the shared suite runner."""

import json
import re
import sys
from pathlib import Path

MAX_UNIT_TEST_SUMMARY_BYTES = 128 * 1024
TEST_FILE = r"test/registered/(?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_][A-Za-z0-9_-]*\.py"
TEST_METHOD = r"(?:::[A-Za-z_][A-Za-z0-9_]*)"
PARAMETER_ID = r"\[[A-Za-z0-9_.+-]{1,64}\]"
TEST_CASE = re.compile(
    TEST_FILE + r"(?:" + TEST_METHOD + r"{1,2}(?:" + PARAMETER_ID + r")?)?"
)
ANSI_COLOR = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
START = re.compile(r"^python3 .*?(" + TEST_FILE + r")$")
FAILED = re.compile(
    r"^✗ (?:FAILED|TIMEOUT): .*?("
    + TEST_FILE
    + r") (returned exit code -?\d+|after [\d.]+ seconds)$"
)
PYTEST_CASE = re.compile(
    r"^(?:FAILED|ERROR) .*?("
    + TEST_FILE
    + TEST_METHOD
    + r"{1,2}(?:"
    + PARAMETER_ID
    + r")?)(?:\[|\s|$)"
)
UNITTEST_CASE = re.compile(r"^(?:FAIL|ERROR): (test_\w+) \(")
EXCEPTION = re.compile(
    r"^(?:E\s+)?(?:[\w.]+\.)?((?:[A-Z]\w*(?:Error|Exception|Failure)|Error|Exception)(?:: .+)?)$"
)


def read_failures(log):
    """Map failed test identifiers to a diagnostic from their test output."""
    active = None
    cases = {}
    unittest_case = None
    reason = None
    failures = {}
    for raw in log:
        line = ANSI_COLOR.sub("", raw).strip()
        if match := START.fullmatch(line):
            active = match[1]
            cases = {}
            unittest_case = None
            reason = None
        elif match := FAILED.fullmatch(line):
            for case, detail in (
                cases if active == match[1] and cases else {match[1]: None}
            ).items():
                failures[case] = (
                    detail or (reason if active == match[1] else None) or match[2]
                )
            active = None
        elif active:
            if (match := PYTEST_CASE.match(line)) and match[1].split("::")[0] == active:
                _, _, diagnostic = line.partition(" - ")
                cases[match[1]] = diagnostic or None
            elif match := UNITTEST_CASE.match(line):
                unittest_case = f"{active}::{match[1]}"
                cases[unittest_case] = None
            elif match := EXCEPTION.fullmatch(line):
                if not match[1].startswith("Exception: retry()"):
                    reason = match[1]
                    if unittest_case:
                        cases[unittest_case] = reason
    return failures


def write_cpu_summary(path, failures, passed):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from ppu_recipe import _redact_error_text

    with path.open("a", encoding="utf-8") as output:
        output.write("## CPU unit tests\n\n")
        if failures:
            for case, reason in sorted(failures.items()):
                reason = _redact_error_text(reason)
                reason = re.sub(r"(?:https?://|/)[^\s,;]+", "[redacted]", reason)
                reason = "".join(c if c.isprintable() else " " for c in reason)
                reason = reason[:240].replace("`", "'")
                output.write(f"- `{case}` · `{reason}`\n")
        elif passed:
            output.write("All tests passed.\n")
        else:
            output.write(
                "The suite failed before reporting a test failure. See the job log.\n"
            )


def main():
    backend, log, status, output = sys.argv[1:]
    with Path(log).open(encoding="utf-8", errors="replace") as source:
        failures = read_failures(source)
    if backend == "cpu":
        write_cpu_summary(Path(output), failures, status == "0")
    else:
        Path(output).write_text(
            json.dumps(
                {
                    "outcome": "pass" if status == "0" else "fail",
                    "failed_tests": sorted(failures),
                }
            )
            + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
