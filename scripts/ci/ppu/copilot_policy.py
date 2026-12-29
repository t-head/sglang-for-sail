# SPDX-License-Identifier: Apache-2.0
"""Shared Copilot policy for the dependency-free review gate and Model Sanity."""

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
