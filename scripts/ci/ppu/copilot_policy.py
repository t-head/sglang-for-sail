# SPDX-License-Identifier: Apache-2.0
"""Trusted Copilot review policy and final verification of late suggestions."""

import json
import re

# Copilot's login differs between the review and inline comment endpoints.
COPILOT = 175728472
BLOCKING_ROUNDS = 3
PLAN = "PPU_SANITY_V1="


def review_node_id(value):
    """Match REST node_id to GraphQL id without relying on a numeric database ID."""
    if not isinstance(value, str) or not value.strip():
        raise RuntimeError(
            "Cannot verify review threads: missing or invalid review Node ID"
        )
    return value


def blocking_reviews(reviews):
    """Same-SHA retries share a round. Dismissing a review never renumbers later ones."""
    submitted = [
        review
        for review in reviews
        if (review.get("user") or {}).get("id") == COPILOT
        and review["user"]["type"] == "Bot"
        and review.get("submitted_at")
        and review.get("commit_id")
    ]
    rounds = {}
    active = {}
    for review in sorted(submitted, key=lambda r: (r["submitted_at"], r["id"])):
        sha = review["commit_id"]
        number = rounds.setdefault(sha, len(rounds) + 1)
        if number <= BLOCKING_ROUNDS and review["state"] != "DISMISSED":
            active[review_node_id(review.get("node_id"))] = number
    return rounds, active


def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key")
    return result


def parse_selection(payload, catalog=None):
    """Validate marker syntax. Only the planner and finish job have a trusted catalog."""
    try:
        plan = json.loads(payload, object_pairs_hook=unique_object)
    except (ValueError, RecursionError):
        return "Invalid JSON or duplicate key"
    if not isinstance(plan, dict) or not plan:
        return "Expected at least one policy or an explicit skip"
    if not all(isinstance(r, str) and r.strip() for r in plan.values()):
        return "Missing reason"
    if any(len(r) > 2048 for r in plan.values()):
        return "Reason too long"
    if "skip" in plan and len(plan) != 1:
        return "Unknown policy or mixed skip and selection"
    if not all(re.fullmatch(r"[a-z0-9][a-z0-9.-]*", key) for key in plan):
        return "Invalid policy name"
    if catalog is not None and "skip" not in plan and not set(plan) <= catalog:
        return "Unknown policy or mixed skip and selection"
    return {key: " ".join(reason.split()) for key, reason in plan.items()}


def copilot_advice(sha, reviews, comments, catalog):
    """Recheck only the latest eligible review, without importing a PR planner."""
    # The initial gate runs without Markdown dependencies. Only a finish job
    # with a nonempty Model Sanity catalog needs to interpret inline advice.
    from markdown_it import MarkdownIt

    rounds, _ = blocking_reviews(reviews)
    if sha not in rounds or rounds[sha] > BLOCKING_ROUNDS:
        return {}
    latest = max(
        (
            r
            for r in reviews
            if (r.get("user") or {}).get("id") == COPILOT
            and r["user"]["type"] == "Bot"
            and r.get("submitted_at")
            and r.get("commit_id") == sha
        ),
        key=lambda r: (r["submitted_at"], r["id"]),
    )
    if latest["state"] == "DISMISSED":
        return {}

    parser = MarkdownIt("commonmark")
    markers = []
    for comment in comments:
        user = comment.get("user") or {}
        if (
            user.get("id") != COPILOT
            or user.get("type") != "Bot"
            or comment.get("pull_request_review_id") != latest["id"]
            or comment.get("original_commit_id") != sha
            or comment.get("subject_type") != "line"
            or comment.get("original_line") is None
            or comment.get("in_reply_to_id")
        ):
            continue
        for block in parser.parse(comment.get("body") or ""):
            if block.type == "inline" and block.level == 1:
                markers.extend(
                    line.strip()[len(PLAN) :]
                    for line in block.content.splitlines()
                    if line.strip().startswith(PLAN)
                )
    if len(markers) != 1:
        return {}
    plan = parse_selection(markers[0], catalog)
    return plan if isinstance(plan, dict) and "skip" not in plan else {}
