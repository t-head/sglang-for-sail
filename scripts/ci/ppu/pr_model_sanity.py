# SPDX-License-Identifier: Apache-2.0
"""Select required Model Sanity cases from changed files and Copilot line comments."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from markdown_it import MarkdownIt

# Copilot's login differs between the review and inline comment endpoints.
COPILOT = 175728472
BLOCKING_ROUNDS = 3
REVIEWERS = {COPILOT: "Copilot", 176961590: "Gemini"}
PLAN = "PPU_SANITY_V1="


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


def parse_plan(bodies, catalog):
    """Return the validated policy-to-reason mapping or a diagnostic string."""
    lines = [
        line[len(PLAN) :]
        for body in bodies
        for line in review_lines(body)
        if line.startswith(PLAN)
    ]
    if not lines:
        return "Missing marker"
    if len(lines) != 1:
        return "Invalid marker count"
    try:
        plan = json.loads(lines[0], object_pairs_hook=unique_object)
    except (ValueError, RecursionError):
        return "Invalid JSON or duplicate key"
    if not isinstance(plan, dict) or not plan:
        return "Expected at least one policy or an explicit skip"
    if not all(isinstance(r, str) and r.strip() for r in plan.values()):
        return "Missing reason"
    if any(len(r) > 2048 for r in plan.values()):
        return "Reason too long"
    if not all(re.fullmatch(r"[a-z0-9][a-z0-9.-]*", key) for key in plan):
        return "Invalid policy name"
    if set(plan) != {"skip"} and not set(plan) <= catalog:
        return "Unknown policy or mixed skip and selection"
    return {key: " ".join(reason.split()) for key, reason in plan.items()}


def describe(bodies, catalog):
    plan = parse_plan(bodies, catalog)
    if isinstance(plan, str):
        return plan
    return "\n\n".join(f"    {key} — {reason}" for key, reason in plan.items())


def current_review(uid, sha, reviews, comments, *, blocking_only=False):
    submitted = [
        r
        for r in reviews
        if (r.get("user") or {}).get("id") == uid
        and r["user"]["type"] == "Bot"
        and r.get("submitted_at")
        and r.get("commit_id")
    ]
    submitted.sort(key=lambda r: (r["submitted_at"], r["id"]))
    current = [r for r in submitted if r.get("commit_id") == sha]
    if not current:
        return ("No review for this SHA" if submitted else "No submitted review"), []
    if blocking_only and uid == COPILOT:
        # An older review may have arrived after the trusted review gate timed
        # out. Count distinct SHAs in this snapshot, including dismissed ones.
        revisions = list(dict.fromkeys(r["commit_id"] for r in submitted))
        if sha not in revisions[:BLOCKING_ROUNDS]:
            return "Advisory review round", []
    review = current[-1]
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


def select_matrix(sha, reviews, comments, catalog, rules=None, *, recipe_only=False):
    from recipe_select import BOARD_BY_HARDWARE, select

    _, inline = current_review(COPILOT, sha, reviews, comments, blocking_only=True)
    bodies = [c.get("body") for c in inline]
    rules = rules or {}
    advice = parse_plan(bodies, catalog)
    if not isinstance(advice, dict) or "skip" in advice:
        advice = {}
    if recipe_only:
        advice = {key: reason for key, reason in advice.items() if key in rules}
    plan = {}
    sources = {}
    for key in rules | advice:
        if key in rules:
            plan[key] = rules[key]
            sources[key] = "Rules"
            if key in advice:
                plan[key] += " | Copilot: " + advice[key]
                sources[key] = "Rules + Copilot"
        else:
            plan[key] = advice[key]
            sources[key] = "Copilot"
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
    yield f"### Required Model Sanity cases ({len(matrix['include'])})"
    if not matrix["include"]:
        yield "No matching cases. Skip Model Sanity dispatch for this revision."
        return
    shapes = Counter(
        (row["board"], row["nnodes"], row["ppu_count"]) for row in matrix["include"]
    )
    demand = [
        "| Board | Nodes per case | PPUs per node | Cases | PPUs if run together |",
        "|---|---:|---:|---:|---:|",
    ]
    for (board, nodes, width), count in sorted(shapes.items()):
        demand.append(
            f"| {board} | {nodes} | {width} | {count} | {nodes * width * count} |"
        )
    yield "#### Planned PPU demand by topology"
    yield "\n".join(demand)
    yield "Each row assumes all cases of that shape start together. Actual concurrency and queue times depend on the scheduler."
    yield "#### Selected policies"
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
    yield f"## PR Model Sanity plan for `{sha}`"
    if matrix is not None:
        yield from matrix_summary(matrix)
    if rules is not None:
        yield f"### Changed-file rules ({len(rules)})"
        if recipe_only:
            yield "Recipe changes only. Copilot suggestions are limited to affected Model Sanity policies."
        yield "All rule matches come first, followed by distinct eligible Copilot suggestions."
        for key, reason in rules.items():
            yield f"    {key} — {reason}"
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
            yield describe([c.get("body") for c in inline], catalog)
        else:
            yield "No new line comments"
        yield "#### Review body"
        yield describe([review.get("body")], catalog)


def dispatch_outputs(sha, matrix, rules=None, *, advice_catalog=()):
    """Keep review text out of job outputs, filters and runner configuration."""
    rows = [
        {key: row[key] for key in ("model", "board", "nnodes", "ppu_count")}
        for row in matrix["include"]
    ]
    return {
        "source": sha,
        "matrix": json.dumps(rows, separators=(",", ":")),
        "count": str(len(rows)),
        "advice_catalog": json.dumps(sorted(advice_catalog), separators=(",", ":")),
        # The comment job gets rule descriptions, never raw Copilot text.
        # The full review reason stays in the linked run summary.
        "multinode_reasons": json.dumps(
            {
                row["model"]: {
                    "source": row["source"],
                    "rule": (rules or {}).get(row["model"], "")[:180],
                }
                for row in matrix["include"]
                if row["nnodes"] > 1
            },
            separators=(",", ":"),
        ),
    }


def main():
    from recipe_select import select

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sha")
    parser.add_argument("reviews", type=Path)
    parser.add_argument("comments", type=Path)
    parser.add_argument("--changed-files", type=Path, required=True)
    parser.add_argument("--base-ref", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from pr_model_sanity_rules import recipe_only, rule_cases

    catalog = {row["model"] for row in select("model_sanity")["include"]}
    if not catalog:
        raise ValueError("The Model Sanity catalog is empty")
    reviews = json.loads(args.reviews.read_text())
    comments = json.loads(args.comments.read_text())
    paths = args.changed_files.read_bytes().decode(errors="surrogateescape").split("\0")
    if paths[-1]:
        raise ValueError("Incomplete Git path list")
    rules = rule_cases(paths[:-1], catalog, base_ref=args.base_ref)
    restrict_advice = recipe_only(paths[:-1])
    matrix = select_matrix(
        args.sha, reviews, comments, catalog, rules, recipe_only=restrict_advice
    )
    summary = report(
        args.sha, reviews, comments, catalog, matrix, rules, recipe_only=restrict_advice
    )
    print("\n\n".join(summary))
    with args.output.open("a") as output:
        # Late Copilot reviews cannot add cases on a recipe-only change.
        outputs = dispatch_outputs(
            args.sha, matrix, rules, advice_catalog=() if restrict_advice else catalog
        )
        for key, value in outputs.items():
            print(f"{key}={value}", file=output)


if __name__ == "__main__":
    main()
