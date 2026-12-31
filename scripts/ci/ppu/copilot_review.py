# SPDX-License-Identifier: Apache-2.0
"""Check the first three reviewed revisions of a PR before spending PPU time."""

import argparse
import json
import os
import re
import subprocess
import time

from copilot_policy import (
    BLOCKING_ROUNDS,
    COPILOT,
    PLAN,
    blocking_reviews,
    parse_selection,
    review_node_id,
)

SNAPSHOT_BACKOFF = (1, 2)
POLL_BACKOFF = (10, 20, 30, 60)
MAX_API_BACKOFF = 60

# gh --include --paginate --slurp prints one HTTP header block after the
# opening bracket and each page separator. JSON strings cannot contain raw LF.
PAGE_HEADERS = re.compile(
    rb"(?m)^([\[,])HTTP/[0-9.]+ (\d{3})[^\n]*\n(?:[^\r\n]+\r?\n)*\r?\n"
)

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
            nodes { body url copilotCodeReviewSeverity pullRequestReview { id } }
          }
        }
      }
    }
  }
}
"""


def selection_only(body):
    # A machine-readable test recommendation has no code change to resolve.
    # Never exempt a finding just because it also contains a marker.
    text = body.strip()
    if not text.startswith(PLAN) or len(text.splitlines()) != 1:
        return False
    return isinstance(parse_selection(text[len(PLAN) :]), dict)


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


def unresolved(threads, active, reported_low):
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
        review_id = review_node_id(review.get("id"))
        if review_id not in active or selection_only(graphql_field(root, "body", str)):
            continue
        url = graphql_field(root, "url", str)
        # Only an explicit LOW is advisory. Missing or unknown severities still block.
        if root.get("copilotCodeReviewSeverity") == "LOW":
            if url not in reported_low:
                print(f"::notice::Copilot LOW (advisory) {url}", flush=True)
                reported_low.add(url)
            continue
        yield f"Round {active[review_id]}: {url}"


def api_retry_delay(error, attempt):
    delay = 2**attempt
    if not isinstance(error, subprocess.CalledProcessError):
        return delay
    # A later page can fail after successful pages. Honor only its headers.
    headers = list(PAGE_HEADERS.finditer(error.output or b""))
    if not headers:
        return delay
    last = headers[-1]
    fields = {}
    for line in last[0].splitlines()[1:]:
        name, _, value = line.partition(b":")
        fields[name.lower()] = value.strip()
    retry = fields.get(b"retry-after", b"")
    reset = fields.get(b"x-ratelimit-reset", b"")
    if retry.isdigit():
        delay = max(delay, int(retry))
    elif last[2] == b"429":
        delay = MAX_API_BACKOFF
    if fields.get(b"x-ratelimit-remaining") == b"0" and reset.isdigit():
        delay = max(delay, int(reset) - int(time.time()))
    if delay > MAX_API_BACKOFF:
        raise RuntimeError(
            "GitHub rate limit exceeds the review check retry window"
        ) from error
    return delay


def pages(*args):
    # A transient API or connection failure should not discard an expensive run.
    for attempt in range(3):
        try:
            response = subprocess.check_output(
                ["gh", "api", "--include", "--paginate", "--slurp", *args], timeout=30
            )
            return json.loads(PAGE_HEADERS.sub(rb"\1", response))
        except (subprocess.SubprocessError, json.JSONDecodeError) as error:
            if attempt == 2:
                raise
            time.sleep(api_retry_delay(error, attempt))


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
    if not results or not all(isinstance(page, list) for page in results):
        raise RuntimeError(f"Missing or invalid {endpoint} response from GitHub")
    return [item for page in results for item in page]


class ReviewPending(SystemExit):
    """A verified open PR still needs a review or thread resolution."""


def check(
    repo,
    pr,
    sha,
    wait_seconds,
    *,
    advice_catalog=(),
    executed=(),
    allow_missing=False,
    verified_at=None,
):
    """Return True/False for blocking/advisory, or None for a verified no-response."""
    deadline = time.monotonic() + wait_seconds
    retries = 0
    poll = 0
    reported_low = set()
    while True:
        reviews = pull_items(repo, pr, "reviews")
        rounds, active = blocking_reviews(reviews)
        number = rounds.get(sha, len(rounds) + 1)
        required = number <= BLOCKING_ROUNDS
        blockers = list(unresolved(review_threads(repo, pr, sha), active, reported_low))
        remaining = deadline - time.monotonic()
        no_response = required and sha not in rounds
        # Missing feedback and open findings have different timeout policies.
        # Re-read the review IDs before accepting either a clean review or silence.
        if no_response and not (allow_missing or (wait_seconds > 0 and remaining <= 0)):
            blockers.append(f"Waiting for Copilot review of {sha} (round {number}).")
        # The source finish already checked the frozen catalog and matrix.
        # A later review can add requirements. Without that original catalog,
        # require evidence for every well-formed new recommendation.
        late_review = verified_at and any(
            (r.get("user") or {}).get("id") == COPILOT
            and r.get("commit_id") == sha
            and (r.get("submitted_at") or "") >= verified_at
            for r in reviews
        )
        if (
            not blockers
            and required
            and not no_response
            and (advice_catalog or late_review)
        ):
            # Only the finish job has a verified execution matrix. Read inline
            # recommendations inside the same review snapshot as the threads.
            from pr_model_sanity import copilot_advice

            comments = pull_items(repo, pr, "comments")
            advice = copilot_advice(
                sha, reviews, comments, None if late_review else advice_catalog
            )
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
            if wait_seconds <= 0:
                raise ReviewPending(
                    "::error::Request a missing Copilot review or resolve the linked "
                    "threads, then rerun failed jobs for the same approved push."
                )
            raise ReviewPending(
                "::error::Request a missing Copilot review or resolve the linked "
                "threads. Approved PPU runs are checked for automatic recovery."
            )
        retries = 0
        time.sleep(min(POLL_BACKOFF[poll], remaining))
        poll = min(poll + 1, len(POLL_BACKOFF) - 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--wait-seconds", type=int, default=0)
    mode.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    sha = os.environ["PR_HEAD"]
    catalog = set()
    executed = set()
    reused = json.loads(os.environ.get("REUSED_PPU_RESULT") or "null")
    if os.environ.get("MODEL_SANITY_RESULT") == "success":
        catalog = set(json.loads(os.environ["ADVICE_CATALOG"]))
        executed = {
            row["model"] for row in json.loads(os.environ["MODEL_SANITY_MATRIX"])
        }
    elif reused:
        executed = set(reused["executed"])
    try:
        use_advice = check(
            os.environ["GITHUB_REPOSITORY"],
            os.environ["PR"],
            sha,
            args.wait_seconds,
            advice_catalog=catalog,
            executed=executed,
            verified_at=reused["verified_at"] if reused else None,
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
