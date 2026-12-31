# SPDX-License-Identifier: Apache-2.0
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import call, patch

import copilot_review as gate
from copilot_policy import COPILOT


def review(n, sha, **extra):
    return {
        "id": n,
        "node_id": f"PRR_{n}",
        "user": {"type": "Bot", "id": COPILOT},
        "commit_id": sha,
        "state": "COMMENTED",
        "submitted_at": f"2026-12-01T00:00:{n:02d}Z",
        **extra,
    }


def thread(n, body="Fix this", resolved=False, *, severity="MEDIUM", comment_id=None):
    return {
        "isResolved": resolved,
        "comments": {
            "nodes": [
                {
                    "pullRequestReview": {"id": f"PRR_{n}"},
                    "copilotCodeReviewSeverity": severity,
                    "body": body,
                    "url": f"https://github.com/org/repo/pull/42#discussion_r{comment_id or n}",
                }
            ]
        },
    }


def page(sha, *threads, state="OPEN"):
    pull = {
        "headRefOid": sha,
        "state": state,
        "reviewThreads": {"nodes": list(threads)},
    }
    return {"data": {"repository": {"pullRequest": pull}}}


def suggestion(n, body, **extra):
    return {
        "user": {"type": "Bot", "id": COPILOT},
        "pull_request_review_id": n,
        "original_commit_id": "a",
        "subject_type": "line",
        "original_line": 12,
        "body": body,
        **extra,
    }


class TestCopilotReview(unittest.TestCase):
    def test_only_a_real_review_wait_timeout_marks_the_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "output"
            env = dict(
                GITHUB_OUTPUT=str(output),
                GITHUB_REPOSITORY="org/repo",
                PR="42",
                PR_HEAD="a",
            )
            with (
                patch.dict(os.environ, env),
                patch.object(sys, "argv", ["gate", "--wait-seconds", "900"]),
                patch.object(
                    gate,
                    "pages",
                    side_effect=[[[review(1, "a")]], [page("a", thread(1))]],
                ),
                patch.object(gate.time, "monotonic", side_effect=[0, 901]),
                self.assertRaises(gate.ReviewPending),
            ):
                gate.main()
            self.assertEqual(output.read_text(), "timed_out=true\n")
            output.unlink()
            for args, error in (
                ([], gate.ReviewPending("finish check")),
                (["--wait-seconds", "900"], subprocess.CalledProcessError(1, "gh")),
                (["--wait-seconds", "900"], RuntimeError("stale head")),
            ):
                with (
                    patch.dict(os.environ, env),
                    patch.object(sys, "argv", ["gate", *args]),
                    patch.object(gate, "check", side_effect=error),
                    self.assertRaises(type(error)),
                ):
                    gate.main()
                self.assertFalse(output.exists())

    def test_recovery_probe_reuses_the_live_gate_without_waiting_or_writing_outputs(
        self,
    ):
        reviews = [[review(1, "a")]]
        env = dict(GITHUB_REPOSITORY="org/repo", PR="42", PR_HEAD="a")
        for responses, expected in (
            ([[[]], [page("a")], [[]]], 0),
            ([reviews, [page("a", thread(1))]], 3),
            ([reviews, [page("a", thread(1, severity="HIGH"))]], 3),
            ([reviews, [page("a", thread(1, severity="LOW"))], reviews], 0),
            ([reviews, [page("a", thread(1, resolved=True))], reviews], 0),
            ([reviews, [page("a")], reviews], 0),
        ):
            with (
                patch.dict(os.environ, env, clear=True),
                patch.object(sys, "argv", ["gate", "--probe"]),
                patch.object(gate, "pages", side_effect=responses),
                patch.object(gate.time, "sleep") as sleep,
            ):
                if expected:
                    with self.assertRaises(SystemExit) as error:
                        gate.main()
                    self.assertEqual(error.exception.code, expected)
                else:
                    gate.main()
                sleep.assert_not_called()

    def test_service_timeout_requires_a_full_wait_and_a_stable_clean_snapshot(self):
        empty = [[]]
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "output"
            env = dict(
                GITHUB_OUTPUT=str(output),
                GITHUB_REPOSITORY="org/repo",
                PR="42",
                PR_HEAD="a",
            )
            with (
                patch.dict(os.environ, env, clear=True),
                patch.object(sys, "argv", ["gate", "--wait-seconds", "900"]),
                patch.object(gate.time, "sleep") as sleep,
                patch.object(gate.time, "monotonic", side_effect=[0, 899, 900]),
                patch.object(
                    gate,
                    "pages",
                    side_effect=[empty, [page("a")], empty, [page("a")], empty],
                ),
            ):
                gate.main()
            sleep.assert_called_once_with(1)
            self.assertEqual(
                output.read_text(), "no_response=true\ncopilot_advice=true\n"
            )
        # A clean review landing on the final read counts as a real review.
        clean = [[review(1, "a")]]
        with (
            patch.object(gate.time, "monotonic", side_effect=[0, 900, 901]),
            patch.object(gate.time, "sleep") as sleep,
            patch.object(
                gate,
                "pages",
                side_effect=[empty, [page("a")], clean, clean, [page("a")], clean],
            ),
        ):
            self.assertIs(gate.check("org/repo", 42, "a", 900), True)
            sleep.assert_called_once_with(1)

    def test_service_timeout_never_waives_prior_or_late_findings(self):
        for reviewed in ("older", "a"):
            with (
                patch.object(gate.time, "monotonic", side_effect=[0, 900]),
                patch.object(
                    gate,
                    "pages",
                    side_effect=[[[review(1, reviewed)]], [page("a", thread(1))]],
                ),
                self.assertRaises(gate.ReviewPending),
            ):
                gate.check("org/repo", 42, "a", 900)
        with (
            patch.object(
                gate, "pages", side_effect=[[[review(1, "a")]], [page("a", thread(1))]]
            ),
            self.assertRaises(gate.ReviewPending),
        ):
            gate.check("org/repo", 42, "a", 0, allow_missing=True)

    def test_finish_can_only_carry_the_timeout_for_the_approved_head(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "output"
            env = dict(
                GITHUB_OUTPUT=str(output),
                GITHUB_REPOSITORY="org/repo",
                PR="42",
                PR_HEAD="a",
            )
            for timeout_sha in ("a", "b", ""):
                with (
                    patch.dict(
                        os.environ,
                        dict(env, COPILOT_TIMEOUT_SHA=timeout_sha),
                        clear=True,
                    ),
                    patch.object(sys, "argv", ["gate"]),
                    patch.object(gate, "pages", side_effect=[[[]], [page("a")], [[]]]),
                ):
                    if timeout_sha == "a":
                        gate.main()
                    else:
                        with self.assertRaises(gate.ReviewPending):
                            gate.main()

    def test_rounds_use_first_submission_per_sha_and_only_the_copilot_bot(self):
        reviews = [
            review(1, "a", user={"type": "User", "id": COPILOT}),
            review(2, "b", user={"type": "Bot", "id": 123}),
            review(3, "c", submitted_at=None),
            review(4, "d", state="DISMISSED"),
            review(5, "e"),
            review(6, "f"),
            review(7, "g"),
            review(8, "e"),
        ]
        rounds, active = gate.blocking_reviews(reversed(reviews))
        self.assertEqual(rounds, {"d": 1, "e": 2, "f": 3, "g": 4})
        self.assertEqual(active, {"PRR_5": 2, "PRR_6": 3, "PRR_8": 2})

    def test_node_id_matches_large_reviews_even_with_a_null_database_id(self):
        self.assertIn("pullRequestReview { id }", gate.THREADS)
        self.assertNotIn("databaseId", gate.THREADS)
        self.assertIn("copilotCodeReviewSeverity", gate.THREADS)
        reviews = [[review(1, "a", id=6541142511, node_id="PRR_opaque")]]
        finding = thread(1)
        root = finding["comments"]["nodes"][0]
        root["pullRequestReview"] = {"id": "PRR_opaque", "databaseId": None}
        with (
            patch.object(gate, "pages", side_effect=[reviews, [page("a", finding)]]),
            self.assertRaises(gate.ReviewPending),
        ):
            gate.check("org/repo", 42, "a", 0)
        # Matching numeric IDs do not make an unrelated review a blocker.
        root["pullRequestReview"] = {"id": "PRR_other", "databaseId": 6541142511}
        with patch.object(
            gate, "pages", side_effect=[reviews, [page("a", finding)], reviews]
        ):
            self.assertTrue(gate.check("org/repo", 42, "a", 0))

    def test_invalid_review_node_ids_fail_closed_on_both_apis(self):
        for invalid in (None, "", "   ", 123):
            with self.assertRaisesRegex(RuntimeError, "Node ID"):
                gate.blocking_reviews([review(1, "a", node_id=invalid)])
            finding = thread(1)
            finding["comments"]["nodes"][0]["pullRequestReview"]["id"] = invalid
            with (
                patch.object(
                    gate,
                    "pages",
                    side_effect=[[[review(1, "a")]], [page("a", finding)]],
                ),
                self.assertRaisesRegex(RuntimeError, "Node ID"),
            ):
                gate.check("org/repo", 42, "a", 0, allow_missing=True)

    def test_polling_releases_mixed_threads_after_medium_is_resolved(self):
        reviews = [[review(1, "a")]]
        low = thread(1, severity="LOW", comment_id=2)
        responses = [
            reviews,
            [page("a", low, thread(1, severity="MEDIUM"))],
            reviews,
            [page("a", low, thread(1, resolved=True))],
            reviews,
        ]
        with (
            patch.object(gate, "pages", side_effect=responses),
            patch.object(gate.time, "sleep") as sleep,
            patch.object(sys, "stdout", new_callable=io.StringIO) as output,
        ):
            self.assertTrue(gate.check("org/repo", 42, "a", 900))
        sleep.assert_called_once_with(10)
        log = output.getvalue()
        self.assertIn("::notice::Copilot LOW", log)
        self.assertEqual(log.count("#discussion_r2"), 1)
        self.assertIn("Round 1: https://github.com/org/repo/pull/42#discussion_r1", log)

    def test_finish_only_exempts_explicit_low_on_a_blocking_root(self):
        reviews = [[review(1, "a")]]
        for severity in ("HIGH", "MEDIUM", None, "UNKNOWN", "low", "missing"):
            finding = thread(1, severity=severity)
            if severity == "missing":
                del finding["comments"]["nodes"][0]["copilotCodeReviewSeverity"]
            with (
                self.subTest(severity=severity),
                patch.object(
                    gate, "pages", side_effect=[reviews, [page("a", finding)]]
                ),
                self.assertRaises(gate.ReviewPending),
            ):
                gate.check("org/repo", 42, "a", 0, allow_missing=True)
        low = thread(1, severity="LOW")
        with patch.object(
            gate, "pages", side_effect=[reviews, [page("a", low)], reviews]
        ):
            self.assertTrue(gate.check("org/repo", 42, "a", 0))

    def test_only_standalone_selection_metadata_is_exempt(self):
        marker = 'PPU_SANITY_V1={"skip":"Documentation only"}'
        self.assertTrue(gate.selection_only(marker + "\n"))
        self.assertTrue(gate.selection_only('PPU_SANITY_V1={"model-a":"coverage"}'))
        for text in (
            marker + "\nFix this",
            "Issue\n" + marker,
            "PPU_SANITY_V1={",
            "PPU_SANITY_V1={}",
            'PPU_SANITY_V1={"model-a":"one","model-a":"two"}',
            'PPU_SANITY_V1={"skip":"docs","model-a":"test"}',
            'PPU_SANITY_V1={"skip":"  "}',
            'PPU_SANITY_V1={"":"test"}',
            'PPU_SANITY_V1={"bad key":"test"}',
            'PPU_SANITY_V1={"model-a":"' + "x" * 2049 + '"}',
            "",
        ):
            self.assertFalse(gate.selection_only(text))

    def test_first_three_rounds_pass_early_but_never_skip_the_current_review(self):
        for n in range(1, 4):
            sha = str(n)
            reviews = [review(i, str(i)) for i in range(1, n)]
            with patch.object(gate, "pages", side_effect=[[reviews], [page(sha)]]):
                with self.assertRaisesRegex(SystemExit, "missing Copilot review"):
                    gate.check("org/repo", 42, sha, 0)
            reviews.append(review(n, sha))
            with patch.object(
                gate, "pages", side_effect=[[reviews], [page(sha)], [reviews]]
            ):
                self.assertTrue(gate.check("org/repo", 42, sha, 0))

    def test_late_reviews_cannot_add_blockers_or_clear_old_ones(self):
        reviews = [[review(1, "a"), review(2, "b")], [review(3, "c")]]
        # The fourth head can dispatch even when no review has been requested.
        with patch.object(gate, "pages", side_effect=[reviews, [page("d")], reviews]):
            self.assertFalse(gate.check("org/repo", 42, "d", 0))
        reviews[1].append(review(4, "d"))
        first = page("d", thread(1, resolved=True), thread(4), thread(999))
        old = dict(thread(3), isOutdated=True)
        with patch.object(
            gate, "pages", side_effect=[reviews, [first, page("d", old)]]
        ):
            with self.assertRaises(SystemExit):
                gate.check("org/repo", 42, "d", 0)
        old["isResolved"] = True
        with patch.object(
            gate, "pages", side_effect=[reviews, [first, page("d", old)], reviews]
        ):
            self.assertFalse(gate.check("org/repo", 42, "d", 0))

    def test_poll_until_review_arrives_and_threads_resolve_without_a_push(self):
        reviews = [[review(1, "a")]]
        marker = thread(1, 'PPU_SANITY_V1={"model-a":"coverage"}')
        responses = [
            [[]],
            [page("a")],
            reviews,
            [page("a", thread(1), marker)],
            reviews,
            [page("a", thread(1, resolved=True), marker)],
            reviews,
        ]
        with (
            patch.object(gate, "pages", side_effect=responses),
            patch.object(gate.time, "sleep") as sleep,
        ):
            self.assertTrue(gate.check("org/repo", 42, "a", 900))
            self.assertEqual(sleep.call_count, 2)

    def test_only_the_polling_gate_promises_recovery_for_unresolved_threads(self):
        for wait in (0, 900):
            with (
                patch.object(gate.time, "monotonic", side_effect=[0, 900]),
                patch.object(
                    gate,
                    "pages",
                    side_effect=[[[review(1, "a")]], [page("a", thread(1))]],
                ),
                self.assertRaises(gate.ReviewPending) as raised,
            ):
                gate.check("org/repo", 42, "a", wait)
            message = str(raised.exception)
            self.assertEqual("automatic recovery" in message, wait > 0)
            self.assertEqual("rerun failed jobs" in message, wait == 0)

    def test_poll_backoff_caps_at_one_minute_and_stops_at_the_deadline(self):
        times = [0, 10, 30, 60, 120, 180, 185]
        with (
            patch.object(gate.time, "monotonic", side_effect=[0, *times]),
            patch.object(gate.time, "sleep") as sleep,
            patch.object(
                gate, "pages", side_effect=[[[]], [page("a")]] * len(times) + [[[]]]
            ),
        ):
            self.assertIsNone(gate.check("org/repo", 42, "a", 185))
        self.assertEqual(
            sleep.call_args_list, [call(n) for n in (10, 20, 30, 60, 60, 5)]
        )

    def test_clean_late_review_and_same_sha_retry_pass_a_zero_wait_recheck(self):
        first = [[review(1, "a")]]
        retry = [[review(1, "a"), review(2, "a")]]
        for initial, latest, waived in (([[]], first, True), (first, retry, False)):
            with (
                self.subTest(waived=waived),
                patch.object(gate.time, "sleep") as sleep,
                patch.object(
                    gate,
                    "pages",
                    side_effect=[
                        initial,
                        [page("a")],
                        latest,
                        latest,
                        [page("a")],
                        latest,
                    ],
                ),
            ):
                self.assertIs(
                    gate.check("org/repo", 42, "a", 0, allow_missing=waived), True
                )
                sleep.assert_called_once_with(1)

    def test_probe_retries_only_while_the_blocking_review_set_changes(self):
        first = [[review(1, "a")]]
        retry = [[review(1, "a"), review(2, "a")]]
        env = dict(GITHUB_REPOSITORY="org/repo", PR="42", PR_HEAD="a")
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(sys, "argv", ["gate", "--probe"]),
            patch.object(gate.time, "sleep") as sleep,
            patch.object(
                gate,
                "pages",
                side_effect=[
                    first,
                    [page("a")],
                    retry,
                    retry,
                    [page("a")],
                    retry,
                ],
            ),
        ):
            gate.main()
            sleep.assert_called_once_with(1)

    def test_persistent_review_churn_fails_closed_after_two_retries(self):
        responses = []
        for n in range(1, 4):
            responses.extend([[[review(n, "a")]], [page("a")], [[review(n + 1, "a")]]])
        with (
            patch.object(gate.time, "sleep") as sleep,
            patch.object(gate, "pages", side_effect=responses) as reads,
            self.assertRaisesRegex(gate.ReviewPending, "changing"),
        ):
            gate.check("org/repo", 42, "a", 0, allow_missing=True)
        self.assertEqual(sleep.call_args_list, [call(1), call(2)])
        self.assertEqual(reads.call_count, 9)

    def test_same_sha_retry_cannot_hide_a_new_blocking_finding(self):
        first = [[review(1, "a")]]
        retry = [[review(1, "a"), review(2, "a")]]
        with (
            patch.object(gate.time, "sleep") as sleep,
            patch.object(
                gate,
                "pages",
                side_effect=[
                    first,
                    [page("a", thread(2))],
                    retry,
                    retry,
                    [page("a", thread(2))],
                ],
            ),
        ):
            with self.assertRaises(gate.ReviewPending):
                gate.check("org/repo", 42, "a", 0)
            sleep.assert_called_once_with(1)
        # A new advisory review does not invalidate a clean snapshot.
        three = [[review(1, "a"), review(2, "b"), review(3, "c")]]
        four = [three[0] + [review(4, "d")]]
        with patch.object(
            gate, "pages", side_effect=[three, [page("d", thread(4))], four]
        ):
            self.assertFalse(gate.check("org/repo", 42, "d", 0))

    def test_finish_requires_a_replan_only_for_missing_eligible_cases(self):
        reviews = [[review(1, "a"), review(2, "a")]]
        marker = 'PPU_SANITY_V1={"model-b":"new coverage"}'
        threads = [page("a", thread(2, marker))]
        comments = [
            [suggestion(1, 'PPU_SANITY_V1={"model-a":"old"}')],
            [suggestion(2, marker)],
        ]
        for executed in (set(), {"model-a"}, {"model-b"}):
            with (
                self.subTest(executed=executed),
                patch.object(
                    gate, "pages", side_effect=[reviews, threads, comments, reviews]
                ),
            ):
                args = dict(advice_catalog={"model-a", "model-b"}, executed=executed)
                if "model-b" in executed:
                    self.assertTrue(gate.check("org/repo", 42, "a", 0, **args))
                else:
                    with self.assertRaisesRegex(SystemExit, "model-b.*Re-run all jobs"):
                        gate.check("org/repo", 42, "a", 0, **args)

    def test_reuse_applies_the_same_eligibility_rules_to_late_advice(self):
        reviews = [[review(1, "a"), review(3, "a")]]
        policies = ["fixture-tp8", "fixture-alt"]
        for catalog, policy, blocks in (
            (policies, "typo-unknown", False),
            ([], "fixture-alt", False),  # Recipe-only plans reject extra presets.
            (policies, "fixture-tp8", False),
            (policies, "fixture-alt", True),
        ):
            marker = "PPU_SANITY_V1=" + json.dumps({policy: "late advice"})
            responses = [reviews, [page("a")]]
            if catalog:
                responses.append([[suggestion(3, marker)]])
            responses.append(reviews)
            env = dict(
                GITHUB_REPOSITORY="org/repo",
                PR="42",
                PR_HEAD="a",
                GITHUB_OUTPUT=os.devnull,
                MODEL_SANITY_RESULT="skipped",
                REUSED_PPU_RESULT=json.dumps(
                    {"advice_catalog": catalog, "executed": ["fixture-tp8"]}
                ),
            )
            with (
                self.subTest(catalog=catalog, policy=policy),
                patch.dict(os.environ, env, clear=True),
                patch.object(sys, "argv", ["gate"]),
                patch.object(gate, "pages", side_effect=responses),
            ):
                if blocks:
                    with self.assertRaisesRegex(SystemExit, "fixture-alt"):
                        gate.main()
                else:
                    gate.main()

    def test_finish_ignores_ineligible_advice_and_rechecks_review_ids(self):
        reviews = [[review(1, "a")]]
        marker = 'PPU_SANITY_V1={"model-a":"coverage"}'
        for comment in (
            suggestion(1, marker, in_reply_to_id=42),
            suggestion(1, marker, original_commit_id="old"),
            suggestion(1, 'PPU_SANITY_V1={"unknown":"invalid"}'),
            suggestion(1, 'PPU_SANITY_V1={"skip":"docs"}'),
        ):
            with patch.object(
                gate, "pages", side_effect=[reviews, [page("a")], [[comment]], reviews]
            ):
                self.assertTrue(
                    gate.check("org/repo", 42, "a", 0, advice_catalog={"model-a"})
                )
        retry = [[review(1, "a"), review(2, "a")]]
        with (
            patch.object(gate.time, "sleep") as sleep,
            patch.object(
                gate,
                "pages",
                side_effect=[
                    reviews,
                    [page("a")],
                    [[suggestion(2, marker)]],
                    retry,
                    retry,
                    [page("a", thread(2, marker))],
                    [[suggestion(2, marker)]],
                    retry,
                ],
            ),
        ):
            with self.assertRaisesRegex(SystemExit, "model-a.*Re-run all jobs"):
                gate.check("org/repo", 42, "a", 0, advice_catalog={"model-a"})
            sleep.assert_called_once_with(1)

    def test_finish_skips_advice_for_recipe_only_and_advisory_rounds(self):
        first = [review(1, "a")]
        fourth = first + [review(2, "b"), review(3, "c"), review(4, "d")]
        for reviews, sha, catalog in ((first, "a", set()), (fourth, "d", {"model-a"})):
            with patch.object(
                gate, "pages", side_effect=[[reviews], [page(sha)], [reviews]]
            ) as reads:
                self.assertEqual(
                    gate.check("org/repo", 42, sha, 0, advice_catalog=catalog),
                    sha == "a",
                )
                self.assertFalse(
                    any("/comments?" in call.args[0] for call in reads.call_args_list)
                )

    def test_paginated_reads_keep_headers_in_review_text_as_data(self):
        ok = b"HTTP/2.0 200 OK\nX-RateLimit-Remaining: 5\r\n\r\n"
        text = b'[{"body":"HTTP/2.0 429\\nRetry-After: 60\\n\\n"}]'
        response = b"[" + ok + text + b"\n," + ok + b"[]]"
        with patch.object(gate.subprocess, "check_output", return_value=response):
            self.assertEqual(
                gate.pages("reviews"),
                [[{"body": "HTTP/2.0 429\nRetry-After: 60\n\n"}], []],
            )

    def test_api_retries_honor_the_rate_limit_on_the_failed_page(self):
        first = b"[HTTP/2.0 200 OK\nX-RateLimit-Remaining: 1\r\n\r\n[]\n,"
        for headers, delay in (
            (b"429 Too Many Requests\nretry-after: 12", 12),
            (b"403 Forbidden\nX-RateLimit-Remaining: 0\r\nX-RateLimit-Reset: 1030", 30),
            (b"429 Too Many Requests", 60),
        ):
            failure = subprocess.CalledProcessError(
                1, "gh", output=first + b"HTTP/2.0 " + headers + b"\r\n\r\n{}]"
            )
            with (
                patch.object(gate.time, "time", return_value=1000),
                patch.object(gate.time, "sleep") as sleep,
                patch.object(
                    gate.subprocess, "check_output", side_effect=[failure, b"[[]]"]
                ),
            ):
                self.assertEqual(gate.pages("reviews"), [[]])
                sleep.assert_called_once_with(delay)

    def test_long_api_rate_limit_is_never_a_copilot_service_timeout(self):
        failure = subprocess.CalledProcessError(
            1, "gh", output=b"[HTTP/2.0 403 Forbidden\nRetry-After: 300\r\n\r\n{}]"
        )
        with (
            patch.object(gate.time, "sleep") as sleep,
            patch.object(gate.subprocess, "check_output", side_effect=failure) as reads,
            self.assertRaisesRegex(RuntimeError, "rate limit"),
        ):
            gate.check("org/repo", 42, "a", 900)
        sleep.assert_not_called()
        reads.assert_called_once()

    def test_malformed_rest_pages_cannot_count_as_missing_feedback(self):
        for response in ([], [{}], [None], [[], {}]):
            with patch.object(gate, "pages", return_value=response):
                with self.assertRaisesRegex(RuntimeError, "reviews"):
                    gate.check("org/repo", 42, "a", 0, allow_missing=True)

    def test_retry_transient_api_errors_but_fail_closed_after_three_attempts(self):
        failure = subprocess.CalledProcessError(1, "gh")
        with (
            patch.object(gate.time, "sleep"),
            patch.object(
                gate.subprocess, "check_output", side_effect=[failure, b"[[]]"]
            ),
        ):
            self.assertEqual(gate.pages("reviews"), [[]])
        with (
            patch.object(gate.time, "sleep"),
            patch.object(gate.subprocess, "check_output", side_effect=failure) as call,
        ):
            with self.assertRaises(subprocess.CalledProcessError):
                gate.pages("reviews")
            self.assertEqual(call.call_count, 3)

    def test_empty_comment_list_does_not_mask_other_blocking_threads(self):
        empty = {"isResolved": False, "comments": {"nodes": []}}
        self.assertEqual(list(gate.unresolved([empty], {"PRR_1": 1}, set())), [])
        self.assertEqual(
            list(gate.unresolved([empty, thread(1)], {"PRR_1": 1}, set())),
            ["Round 1: https://github.com/org/repo/pull/42#discussion_r1"],
        )

    def test_fail_closed_on_stale_head_closed_pr_or_incomplete_read(self):
        for result in (
            [],
            [page("b")],
            [page("a", state="CLOSED")],
            [page("a"), dict(page("a"), errors=[{"message": "incomplete"}])],
            [{"errors": [{"message": "unavailable"}]}],
            [{"errors": [{"message": "unavailable"}], "data": None}],
            [{"data": None}],
            [{"data": {"repository": None}}],
            [{"data": {"repository": {"pullRequest": None}}}],
            [page("a", {"isResolved": False, "comments": {"nodes": None}})],
            [page("a", {"isResolved": False, "comments": {"nodes": [None]}})],
        ):
            with patch.object(gate, "pages", side_effect=[[[review(1, "a")]], result]):
                with self.assertRaises(RuntimeError):
                    gate.check("org/repo", 42, "a", 0)
