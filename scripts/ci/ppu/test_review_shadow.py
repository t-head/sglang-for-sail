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
        comment = {
            "user": review["user"],
            "pull_request_review_id": 1,
            "original_commit_id": "head",
            "commit_id": "head",
            "body": self.marker,
        }
        self.assertIn("model-a", self.summary([review], [comment]))
        for change in (
            {"user": {"id": 176961590, "type": "Bot"}},
            {"original_commit_id": "old"},
            {"in_reply_to_id": 2},
            {"pull_request_review_id": 2},
        ):
            self.assertNotIn("model-a", self.summary([review], [{**comment, **change}]))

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
