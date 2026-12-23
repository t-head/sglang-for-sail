# SPDX-License-Identifier: Apache-2.0
import unittest

from review_shadow import PLAN, PROBE, describe, report


class ReviewShadowTest(unittest.TestCase):
    catalog = {"model-a", "model-b"}
    marker = PLAN + '{"model-a":"Uses the changed kernel"}'
    review = {
        "user": {"id": 175728472, "type": "Bot"},
        "submitted_at": "2026-01-01T00:00:00Z",
        "id": 1,
        "commit_id": "head",
        "state": "COMMENTED",
        "body": marker,
    }
    comment = {
        "id": 23,
        "html_url": "https://github.com/example/repo/pull/1#discussion_r23",
        "user": review["user"],
        "pull_request_review_id": 1,
        "original_commit_id": "head",
        "original_line": 54,
        "subject_type": "line",
        "body": marker,
    }

    def summary(self, reviews, comments=()):
        return "\n".join(report("head", reviews, comments, self.catalog))

    def test_separate_bot_results_and_probe(self):
        gemini = {
            **self.review,
            "user": {"id": 176961590, "type": "Bot"},
            "id": 2,
            "body": PLAN + '{"skip":"CI only"}\n' + PROBE + '{"model-b":"TP8"}',
        }
        copilot, other = self.summary([self.review, gemini]).split("### Gemini")
        self.assertIn("model-a — Uses the changed kernel", copilot)
        self.assertNotIn("model-b", copilot)
        self.assertIn("skip — CI only", other)
        self.assertIn("Calibration only", other)
        self.assertIn("model-b — TP8", other)

    def test_ignore_untrusted_stale_or_dismissed_reviews(self):
        for change in (
            {"user": {"id": 1, "type": "Bot"}},
            {"user": {"id": 175728472, "type": "User"}},
            {"commit_id": None},
            {"commit_id": "old"},
            {"submitted_at": None},
            {"state": "DISMISSED"},
        ):
            self.assertNotIn("model-a", self.summary([{**self.review, **change}]))
        newer = {**self.review, "id": 2, "body": "No plan"}
        self.assertIn("Missing marker", self.summary([newer, self.review]))

    def test_inline_comment_must_match_review_author_and_original_commit(self):
        review = {**self.review, "body": ""}
        self.assertIn("model-a", self.summary([review], [self.comment]))
        for change in (
            {"user": {"id": 176961590, "type": "Bot"}},
            {"original_commit_id": "old"},
            {"subject_type": "file"},
            {"original_line": None},
            {"in_reply_to_id": 2},
            {"pull_request_review_id": 2},
        ):
            result = self.summary([review], [{**self.comment, **change}])
            self.assertIn("No new line comments", result)
            self.assertNotIn("model-a", result)

    def test_body_does_not_count_as_an_inline_selection(self):
        inline, body = self.summary(
            [self.review], [{**self.comment, "body": "Nit"}]
        ).split("#### Review body")
        self.assertIn("Inline comments (1)", inline)
        self.assertIn("Missing marker", inline)
        self.assertNotIn("model-a", inline)
        self.assertIn("model-a", body)

    def test_repeated_review_does_not_reuse_a_previous_inline_probe(self):
        previous = {**self.review, "body": ""}
        probe = {**self.comment, "body": PROBE + '{"model-a":"Uses this preset"}'}
        latest = {**previous, "id": 2, "submitted_at": "2026-01-01T01:00:00Z"}
        self.assertIn("Calibration only", self.summary([previous], [probe]))
        snapshot = self.summary([latest, previous], [probe])
        self.assertIn("Review #2", snapshot)
        self.assertIn("No new line comments", snapshot)
        self.assertNotIn("model-a", snapshot)

    def test_inline_probe_is_independent_of_the_review_body(self):
        probe = PROBE + '{"model-b":"Uses the changed preset"}'
        review = {**self.review, "body": probe}
        comment = {**self.comment, "body": probe}
        inline, body = self.summary([review], [comment]).split("#### Review body")
        self.assertIn("#discussion_r23", inline)
        for section in (inline, body):
            self.assertIn("Calibration only", section)
            self.assertIn("model-b — Uses the changed preset", section)
        self.assertIn(
            "Invalid marker count", self.summary([review], [comment, comment])
        )

    def test_reject_malformed_plans_without_inventing_cases(self):
        for value in (
            "[]",
            "{}",
            "not JSON",
            '{"model-a":"  "}',
            '{"model-a":"one","model-a":"two"}',
            '{"skip":"docs","model-b":"contradiction"}',
            '{"other":"unknown"}',
        ):
            self.assertFalse(
                describe([PLAN + value], PLAN, self.catalog).startswith("    ")
            )
        self.assertIn("Invalid", describe([self.marker] * 2, PLAN, self.catalog))
        self.assertIn(
            "Expected", describe([PROBE + '{"skip":"x"}'], PROBE, self.catalog)
        )

    def test_code_examples_do_not_count_as_recommendations(self):
        for example in (
            f"```json\n{self.marker}\n```",
            f"  ~~~~\n~~~\n{self.marker}\n~~~~",
            f"    {self.marker}",
            f" \t{self.marker}",
            f"> {self.marker}",
            f"- ```json\n  {self.marker}\n  ```",
            f"1. Example\n\n   ~~~\n   {self.marker}\n   ~~~",
            f"- {self.marker}",
        ):
            self.assertEqual(describe([example], PLAN, self.catalog), "Missing marker")
            real = example + "\n\n" + self.marker
            self.assertIn("model-a", describe([real], PLAN, self.catalog))

    def test_reason_stays_in_one_indented_code_line(self):
        result = describe([PLAN + '{"model-a":"a\\n# heading"}'], PLAN, self.catalog)
        self.assertEqual(result, "    model-a — a # heading")
