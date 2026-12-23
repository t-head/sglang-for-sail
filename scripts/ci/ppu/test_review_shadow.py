# SPDX-License-Identifier: Apache-2.0
import json
import unittest
from unittest.mock import patch

from review_shadow import PLAN, PROBE, describe, preview_matrix, report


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

    def test_real_selector_expands_both_boards_and_multinode(self):
        plan = {
            "deepseek-v4-flash-tp8": "KV cache",
            "deepseek-v4-flash-810e-w8a8": "Attention DP",
            "qwen3.8-2.4t-mxfp4": "Multi-node topology",
        }
        comment = {**self.comment, "body": PLAN + json.dumps(plan)}
        matrix = preview_matrix("head", [self.review], [comment], set(plan))
        rows = matrix["include"]
        self.assertEqual([row["model"] for row in rows], list(plan))
        self.assertEqual([row["reason"] for row in rows], list(plan.values()))
        self.assertEqual(
            [(r["board"], r["nnodes"], r["ppu_count"]) for r in rows],
            [("ZW-M890P", 1, 8), ("OAM-810E", 1, 8), ("ZW-M890P", 2, 8)],
        )
        self.assertTrue(all(row["source"] == "shadow" for row in rows))

    @patch("recipe_select.select")
    def test_preview_rejects_missing_invalid_or_non_inline_input(self, select):
        for body in (
            "",
            PLAN + '{"skip":"Docs"}',
            PLAN + '{"unknown":"Reason"}',
            PLAN + '{"model-a":""}',
            PLAN + "not json",
            self.marker + "\n" + self.marker,
            PLAN + '{"skip":"Docs"}\n' + PROBE + '{"model-b":"Example"}',
        ):
            comment = {**self.comment, "body": body}
            matrix = preview_matrix("head", [self.review], [comment], self.catalog)
            self.assertEqual(matrix["include"], [])
        for change in (
            {"original_commit_id": "old", "commit_id": "head"},
            {"pull_request_review_id": 2},
            {"subject_type": "file"},
            {"in_reply_to_id": 10},
            {"user": {"id": 176961590, "type": "Bot"}},
        ):
            comment = {**self.comment, **change}
            matrix = preview_matrix("head", [self.review], [comment], self.catalog)
            self.assertEqual(matrix["include"], [])
        select.assert_not_called()

    @patch("recipe_select.select")
    def test_probe_rows_are_labeled_and_never_mixed_with_real_cases(self, select):
        select.return_value = {"include": [{"model": "model-b", "ppu_count": 4}]}
        probe = PROBE + '{"model-b":"Example\\nreason"}'
        comment = {**self.comment, "body": probe}
        matrix = preview_matrix("head", [self.review], [comment], self.catalog)
        select.assert_called_once_with("model_sanity", model_filter="model-b")
        self.assertEqual(matrix["include"][0]["source"], "shadow probe")
        self.assertEqual(matrix["include"][0]["reason"], "Example reason")
        comment["body"] = self.marker + "\n" + probe
        select.return_value = {"include": [{"model": "model-a", "ppu_count": 8}]}
        matrix = preview_matrix("head", [self.review], [comment], self.catalog)
        select.assert_called_with("model_sanity", model_filter="model-a")
        self.assertEqual(matrix["include"][0]["source"], "shadow")
        self.assertEqual(len(matrix["include"]), 1)
