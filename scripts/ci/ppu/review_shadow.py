# SPDX-License-Identifier: Apache-2.0
"""Preview Model Sanity coverage from changed files and Copilot line comments."""

import argparse
import json
from pathlib import Path

from markdown_it import MarkdownIt

# Copilot's login differs between the review and inline comment endpoints.
COPILOT = 175728472
REVIEWERS = {COPILOT: "Copilot", 176961590: "Gemini"}
PLAN = "PPU_SANITY_V1="
PROBE = "PPU_SANITY_PROBE_V1="
MAX_CASES = 3


def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key")
    return result


def review_lines(body):
    # Only read top-level prose. Lists, quotations and code examples may
    # contain markers that the reviewer is discussing rather than proposing.
    for block in MarkdownIt("commonmark").parse(body or ""):
        if block.type == "inline" and block.level == 1:
            for line in block.content.splitlines():
                yield line.strip()


def parse_plan(bodies, prefix, catalog):
    """Return the validated policy-to-reason mapping or a diagnostic string."""
    lines = [
        line[len(prefix) :]
        for body in bodies
        for line in review_lines(body)
        if line.startswith(prefix)
    ]
    if not lines:
        return "Missing marker"
    if len(lines) != 1 or len(lines[0]) > 2048:
        return "Invalid marker count or length"
    try:
        plan = json.loads(lines[0], object_pairs_hook=unique_object)
    except (ValueError, RecursionError):
        return "Invalid JSON or duplicate key"
    if not isinstance(plan, dict) or not 1 <= len(plan) <= MAX_CASES:
        return "Expected one to three policies or an explicit skip"
    if not all(isinstance(r, str) and r.strip() for r in plan.values()):
        return "Missing reason"
    if prefix == PROBE and "skip" in plan:
        return "Expected calibration cases"
    if set(plan) != {"skip"} and not set(plan) <= catalog:
        return "Unknown policy or mixed skip and selection"
    return {key: " ".join(reason.split()) for key, reason in plan.items()}


def describe(bodies, prefix, catalog):
    plan = parse_plan(bodies, prefix, catalog)
    if isinstance(plan, str):
        return plan
    return "\n\n".join(f"    {key} — {reason}" for key, reason in plan.items())


def current_review(uid, sha, reviews, comments):
    submitted = [
        r
        for r in reviews
        if (r.get("user") or {}).get("id") == uid
        and r["user"]["type"] == "Bot"
        and r.get("submitted_at")
    ]
    current = [r for r in submitted if r.get("commit_id") == sha]
    if not current:
        return ("No review for this SHA" if submitted else "No submitted review"), []
    review = max(current, key=lambda r: (r["submitted_at"], r["id"]))
    if review["state"] == "DISMISSED":
        return "Latest review dismissed", []
    inline = [
        c
        for c in comments
        if (c.get("user") or {}).get("id") == uid
        and c["user"]["type"] == "Bot"
        and c["pull_request_review_id"] == review["id"]
        and c.get("original_commit_id") == sha
        and c.get("subject_type") == "line"
        and c.get("original_line") is not None
        and not c.get("in_reply_to_id")
    ]
    return review, inline


def preview_matrix(sha, reviews, comments, catalog, rules=None, *, recipe_only=False):
    from recipe_select import BOARD_BY_HARDWARE, select

    _, inline = current_review(COPILOT, sha, reviews, comments)
    bodies = [c.get("body") for c in inline]
    rules = rules or {}
    advice = parse_plan(bodies, PLAN, catalog)
    # A calibration example can only produce explicitly labeled probe checks.
    probe = not recipe_only and not rules and advice == "Missing marker"
    if probe:
        advice = parse_plan(bodies, PROBE, catalog)
    if not isinstance(advice, dict) or "skip" in advice:
        advice = {}
    if recipe_only:
        advice = {key: reason for key, reason in advice.items() if key in rules}
    plan = {}
    sources = {}
    for key in list(dict.fromkeys([*rules, *advice]))[:MAX_CASES]:
        if key in rules:
            plan[key] = rules[key]
            sources[key] = "shadow rules"
            if key in advice:
                plan[key] += " | Copilot: " + advice[key]
                sources[key] = "shadow both"
        else:
            plan[key] = advice[key]
            sources[key] = "shadow probe" if probe else "shadow"
    # Never pass an empty filter to the selector. It would expand to every model.
    if not plan:
        return {"include": []}
    rows = select("model_sanity", model_filter=",".join(plan))["include"]
    if [row["model"] for row in rows] != list(plan):
        raise ValueError("The Model Sanity matrix differs from the selected policies")
    return {
        "include": [
            {
                "model": row["model"],
                "board": row.get("board", BOARD_BY_HARDWARE["zhenwu_m890"]),
                "nnodes": row.get("nnodes", 1),
                "ppu_count": row["ppu_count"],
                "reason": plan[row["model"]],
                "source": sources[row["model"]],
            }
            for row in rows
        ]
    }


def matrix_summary(matrix):
    yield "### Selected Model Sanity · preview only"
    if not matrix["include"]:
        yield "No matrix rows. See the Copilot inline result below."
        return
    table = [
        "| Policy | Board | Nodes | PPUs per node | Source |",
        "|---|---|---:|---:|---|",
    ]
    for row in matrix["include"]:
        table.append(
            f"| `{row['model']}` | {row['board']} | {row['nnodes']} | "
            f"{row['ppu_count']} | {row['source']} |"
        )
    yield "\n".join(table)


def report(
    sha, reviews, comments, catalog, matrix=None, rules=None, *, recipe_only=False
):
    yield f"## PPU review shadow at `{sha}`"
    yield "Observation only. No cases are scheduled."
    if matrix is not None:
        yield from matrix_summary(matrix)
    if rules is not None:
        yield f"### Changed-file rules ({len(rules)})"
        if recipe_only:
            yield "Recipe changes only. Copilot suggestions are limited to affected Model Sanity policies."
        yield f"Rules first, then distinct Copilot suggestions. Limit: {MAX_CASES} policies."
        for key, reason in rules.items():
            yield f"    {key} — {reason}"
        if len(rules) > MAX_CASES:
            yield f"**Over budget.** {len(rules) - MAX_CASES} rule candidates omitted. Review coverage manually."
    for uid, name in REVIEWERS.items():
        yield f"### {name}"
        review, inline = current_review(uid, sha, reviews, comments)
        if isinstance(review, str):
            yield review
            continue
        yield f"Review #{review['id']}"
        yield f"#### Inline comments ({len(inline)})"
        if inline:
            yield " · ".join(f"[Comment #{c['id']}]({c['html_url']})" for c in inline)
            yield from recommendations([c.get("body") for c in inline], catalog)
        else:
            yield "No new line comments"
        yield "#### Review body"
        yield from recommendations([review.get("body")], catalog)


def recommendations(bodies, catalog):
    plan = describe(bodies, PLAN, catalog)
    probe = describe(bodies, PROBE, catalog)
    if plan == probe == "Missing marker":
        yield "Missing marker"
    if plan != "Missing marker":
        yield "PR recommendation"
        yield plan
    if probe != "Missing marker":
        yield "Calibration only · hypothetical change"
        yield probe


def main():
    from recipe_select import select

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sha")
    parser.add_argument("reviews", type=Path)
    parser.add_argument("comments", type=Path)
    parser.add_argument(
        "--changed-files", type=Path, help="NUL-separated paths from git diff -z"
    )
    parser.add_argument("--base-ref", help="Parent used for the changed-file diff")
    parser.add_argument("--output", type=Path, help="GitHub Actions preview outputs")
    args = parser.parse_args()
    catalog = {row["model"] for row in select("model_sanity")["include"]}
    reviews = json.loads(args.reviews.read_text())
    comments = json.loads(args.comments.read_text())
    rules = {}
    restrict_advice = False
    if args.changed_files:
        from review_shadow_rules import recipe_only, rule_cases

        paths = (
            args.changed_files.read_bytes()
            .decode(errors="surrogateescape")
            .rstrip("\0")
            .split("\0")
        )
        rules = rule_cases(paths, catalog, base_ref=args.base_ref)
        restrict_advice = recipe_only(paths)
    matrix = preview_matrix(
        args.sha, reviews, comments, catalog, rules, recipe_only=restrict_advice
    )
    summary = report(
        args.sha, reviews, comments, catalog, matrix, rules, recipe_only=restrict_advice
    )
    print("\n\n".join(summary))
    if args.output:
        with args.output.open("a") as output:
            print("matrix=" + json.dumps(matrix, separators=(",", ":")), file=output)
            print("count=" + str(len(matrix["include"])), file=output)


if __name__ == "__main__":
    main()
