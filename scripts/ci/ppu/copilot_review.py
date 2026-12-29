# SPDX-License-Identifier: Apache-2.0
"""Check the first three reviewed revisions of a PR before spending PPU time."""

import argparse
import json
import os
import subprocess
import time

COPILOT = 175728472
BLOCKING_ROUNDS = 3
SNAPSHOT_BACKOFF = (1, 2)
PLAN = "PPU_SANITY_V1="

THREADS = """
query($owner: String!, $repo: String!, $pr: Int!, $endCursor: String) {
  repository(owner: $owner, name: $repo) {
    pullRequest(number: $pr) {
      headRefOid
      state
      reviewThreads(first: 100, after: $endCursor) {
        pageInfo { hasNextPage endCursor }
        nodes {
          isResolved
          comments(first: 1) {
            nodes { body url pullRequestReview { databaseId } }
          }
        }
      }
    }
  }
}
"""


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
            active[review["id"]] = number
    return rounds, active


def selection_only(body):
    # A machine-readable test recommendation has no code change to resolve.
    # Never exempt a finding just because it also contains a marker.
    text = body.strip()
    if not text.startswith(PLAN) or len(text.splitlines()) != 1:
        return False
    try:
        data = json.loads(text[len(PLAN) :])
    except (ValueError, RecursionError):
        return False
    return (
        isinstance(data, dict)
        and bool(data)
        and all(isinstance(reason, str) and reason.strip() for reason in data.values())
    )


def graphql_field(parent, key, expected=dict):
    if (
        not isinstance(parent, dict)
        or key not in parent
        or not isinstance(parent[key], expected)
    ):
        raise RuntimeError(f"Cannot verify review threads: missing or invalid {key}")
    return parent[key]


def connection_nodes(parent, key):
    return graphql_field(graphql_field(parent, key), "nodes", list)


def unresolved(threads, active):
    for thread in threads:
        if graphql_field(thread, "isResolved", bool):
            continue
        nodes = connection_nodes(thread, "comments")
        if not nodes:
            continue
        # Only the root review owns a thread. Replies and later pushes (even
        # if the line becomes outdated) cannot move it into a different round.
        root = nodes[0]
        review = graphql_field(root, "pullRequestReview", (dict, type(None)))
        if review is None:
            continue
        review_id = graphql_field(review, "databaseId", int)
        if review_id in active and not selection_only(graphql_field(root, "body", str)):
            yield f"Round {active[review_id]}: {graphql_field(root, 'url', str)}"


def pages(*args):
    # A transient API or connection failure should not discard an expensive run.
    for attempt in range(3):
        try:
            return json.loads(
                subprocess.check_output(
                    ["gh", "api", "--paginate", "--slurp", *args], timeout=30
                )
            )
        except (subprocess.SubprocessError, json.JSONDecodeError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def review_threads(repo, pr, sha):
    owner, name = repo.split("/")
    results = pages(
        "graphql",
        "-f",
        f"query={THREADS}",
        "-f",
        f"owner={owner}",
        "-f",
        f"repo={name}",
        "-F",
        f"pr={pr}",
    )
    if not results:
        raise RuntimeError("No review thread response from GitHub")
    for page in results:
        if not isinstance(page, dict) or page.get("errors"):
            raise RuntimeError("GitHub returned errors while reading review threads")
        data = graphql_field(page, "data")
        repository = graphql_field(data, "repository")
        pull = graphql_field(repository, "pullRequest")
        if pull.get("state") != "OPEN" or pull.get("headRefOid") != sha:
            raise RuntimeError("Cannot verify review threads for the approved open PR")
        yield from connection_nodes(pull, "reviewThreads")


def pull_items(repo, pr, endpoint):
    results = pages(f"repos/{repo}/pulls/{pr}/{endpoint}?per_page=100")
    if not results:
        raise RuntimeError(f"No {endpoint} response from GitHub")
    return [item for page in results for item in page]


class ReviewPending(SystemExit):
    """A verified open PR still needs a review or thread resolution."""


def check(
    repo, pr, sha, wait_seconds, *, advice_catalog=(), executed=(), allow_missing=False
):
    """Return True/False for blocking/advisory, or None for a verified no-response."""
    deadline = time.monotonic() + wait_seconds
    retries = 0
    while True:
        reviews = pull_items(repo, pr, "reviews")
        rounds, active = blocking_reviews(reviews)
        number = rounds.get(sha, len(rounds) + 1)
        required = number <= BLOCKING_ROUNDS
        blockers = list(unresolved(review_threads(repo, pr, sha), active))
        remaining = deadline - time.monotonic()
        no_response = required and sha not in rounds
        # Missing feedback and open findings have different timeout policies.
        # Re-read the review IDs before accepting either a clean review or silence.
        if no_response and not (allow_missing or (wait_seconds > 0 and remaining <= 0)):
            blockers.append(f"Waiting for Copilot review of {sha} (round {number}).")
        if not blockers and required and not no_response and advice_catalog:
            # Only the finish job has a verified execution matrix. Read inline
            # recommendations inside the same review snapshot as the threads.
            from pr_model_sanity import copilot_advice

            comments = pull_items(repo, pr, "comments")
            advice = copilot_advice(sha, reviews, comments, advice_catalog)
            missing = advice.keys() - executed
            if missing:
                raise SystemExit(
                    "::error::Copilot added required Model Sanity cases missing "
                    f"from this run: {', '.join(sorted(missing))}. "
                    "Re-run all jobs to generate and execute a new plan."
                )
        if not blockers:
            # A same-SHA review can add a thread between the REST and GraphQL
            # reads. Only changes to blocking rounds invalidate a clean snapshot.
            latest, live = blocking_reviews(pull_items(repo, pr, "reviews"))
            if (
                active != live
                or list(rounds)[:BLOCKING_ROUNDS] != list(latest)[:BLOCKING_ROUNDS]
            ):
                # Finish and recovery have no polling window. Give a concurrent
                # review time to settle, then reread threads and advice together.
                if retries < len(SNAPSHOT_BACKOFF):
                    delay = SNAPSHOT_BACKOFF[retries]
                    retries += 1
                    print(
                        f"Blocking reviews changed. Rechecking in {delay}s.", flush=True
                    )
                    time.sleep(delay)
                    continue
                if remaining <= 0:
                    raise ReviewPending(
                        "::error::Blocking reviews kept changing. Retry the review check."
                    )
                blockers.append(
                    "Blocking reviews changed while reading threads. Recheck required."
                )
        if not blockers:
            if no_response:
                print(
                    f"No submitted Copilot review for {sha}. No open blocking threads."
                )
                return None
            policy = "blocking" if required else "advisory"
            print(
                f"Copilot round {number} ({policy}) for {sha}. No open blocking threads."
            )
            return required
        print("\n".join(blockers), flush=True)
        if remaining <= 0:
            raise ReviewPending(
                "::error::Request a missing Copilot review or resolve the linked "
                "threads. Approved PPU runs are checked for automatic recovery."
            )
        retries = 0
        time.sleep(min(30, remaining))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--wait-seconds", type=int, default=0)
    mode.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    sha = os.environ["PR_HEAD"]
    catalog = set()
    executed = set()
    if os.environ.get("MODEL_SANITY_RESULT") == "success":
        catalog = set(json.loads(os.environ["ADVICE_CATALOG"]))
        executed = {
            row["model"] for row in json.loads(os.environ["MODEL_SANITY_MATRIX"])
        }
    try:
        use_advice = check(
            os.environ["GITHUB_REPOSITORY"],
            os.environ["PR"],
            sha,
            args.wait_seconds,
            advice_catalog=catalog,
            executed=executed,
            # Only probe runs with a proven previous timeout. Finish may reuse
            # a service timeout only for the exact head approved at dispatch.
            allow_missing=args.probe or os.environ.get("COPILOT_TIMEOUT_SHA") == sha,
        )
    except ReviewPending:
        if args.probe:
            raise SystemExit(3) from None
        if args.wait_seconds > 0:
            with open(os.environ["GITHUB_OUTPUT"], "a") as output:
                print("timed_out=true", file=output)
        raise
    if args.probe:
        return
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        if use_advice is None:
            print("no_response=true", file=output)
        # A late review on a blocking revision can still recommend cases.
        print(f"copilot_advice={str(use_advice is not False).lower()}", file=output)


if __name__ == "__main__":
    main()
