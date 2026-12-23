# SPDX-License-Identifier: Apache-2.0
"""Report PPU review recommendations without writing any CI outputs."""

import argparse
import json
from pathlib import Path

from markdown_it import MarkdownIt

# Copilot's login differs between the review and inline comment endpoints.
REVIEWERS = {175728472: "Copilot", 176961590: "Gemini"}
PLAN = "PPU_SANITY_V1="
PROBE = "PPU_SANITY_PROBE_V1="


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


def describe(bodies, prefix, catalog):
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
    if not isinstance(plan, dict) or not 1 <= len(plan) <= 3:
        return "Expected one to three policies or an explicit skip"
    if not all(isinstance(r, str) and r.strip() for r in plan.values()):
        return "Missing reason"
    if prefix == PROBE and (len(plan) != 1 or "skip" in plan):
        return "Expected one calibration case"
    if set(plan) != {"skip"} and not set(plan) <= catalog:
        return "Unknown policy or mixed skip and selection"
    # Keep review text inside indented Markdown code blocks, even for multiline JSON.
    return "\n\n".join(
        f"    {key} — {' '.join(reason.split())}" for key, reason in plan.items()
    )


def report(sha, reviews, comments, catalog):
    yield f"## PPU review shadow at `{sha}`"
    yield "Observation only. No cases are scheduled."
    for uid, name in REVIEWERS.items():
        yield f"### {name}"
        submitted = [
            r
            for r in reviews
            if r["user"]["id"] == uid
            and r["user"]["type"] == "Bot"
            and r.get("submitted_at")
        ]
        current = [r for r in submitted if r.get("commit_id") == sha]
        if not current:
            yield "No review for this SHA" if submitted else "No submitted review"
            continue
        review = max(current, key=lambda r: (r["submitted_at"], r["id"]))
        if review["state"] == "DISMISSED":
            yield "Latest review dismissed"
            continue
        inline = [
            c
            for c in comments
            if c["user"]["id"] == uid
            and c["user"]["type"] == "Bot"
            and c["pull_request_review_id"] == review["id"]
            and c.get("original_commit_id") == sha
            and c.get("subject_type") == "line"
            and c.get("original_line") is not None
            and not c.get("in_reply_to_id")
        ]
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
    args = parser.parse_args()
    catalog = {row["model"] for row in select("model_sanity")["include"]}
    sections = report(
        args.sha,
        json.loads(args.reviews.read_text()),
        json.loads(args.comments.read_text()),
        catalog,
    )
    print("\n\n".join(sections))


if __name__ == "__main__":
    main()
