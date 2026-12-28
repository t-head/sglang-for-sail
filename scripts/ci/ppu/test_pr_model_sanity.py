# SPDX-License-Identifier: Apache-2.0
import json
import unittest
from unittest.mock import patch

from ppu_recipe import REPO_ROOT, _load_yaml
from pr_model_sanity import (
    PLAN,
    describe,
    dispatch_outputs,
    matrix_summary,
    report,
    select_matrix,
)
from pr_model_sanity_rules import (
    ENVIRON,
    _base_recipe,
    deprecated_names,
    recipe_only,
    rule_cases,
)


class PRModelSanityTest(unittest.TestCase):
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

    def test_separate_bot_results(self):
        gemini = {
            **self.review,
            "user": {"id": 176961590, "type": "Bot"},
            "id": 2,
            "body": PLAN + '{"skip":"CI only"}',
        }
        copilot, other = self.summary([self.review, gemini]).split("### Gemini")
        self.assertIn("model-a — Uses the changed kernel", copilot)
        self.assertNotIn("model-b", copilot)
        self.assertIn("skip — CI only", other)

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

    def test_repeated_review_does_not_reuse_a_previous_inline_plan(self):
        previous = {**self.review, "body": ""}
        latest = {**previous, "id": 2, "submitted_at": "2026-01-01T01:00:00Z"}
        self.assertIn("model-a", self.summary([previous], [self.comment]))
        snapshot = self.summary([latest, previous], [self.comment])
        self.assertIn("Review #2", snapshot)
        self.assertIn("No new line comments", snapshot)
        self.assertNotIn("model-a", snapshot)

    def test_inline_plan_is_independent_of_the_review_body(self):
        plan = PLAN + '{"model-b":"Uses the changed preset"}'
        review = {**self.review, "body": plan}
        comment = {**self.comment, "body": plan}
        inline, body = self.summary([review], [comment]).split("#### Review body")
        self.assertIn("#discussion_r23", inline)
        for section in (inline, body):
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
            self.assertFalse(describe([PLAN + value], self.catalog).startswith("    "))
        self.assertIn("Invalid", describe([self.marker] * 2, self.catalog))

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
            self.assertEqual(describe([example], self.catalog), "Missing marker")
            real = example + "\n\n" + self.marker
            self.assertIn("model-a", describe([real], self.catalog))

    def test_reason_stays_in_one_indented_code_line(self):
        result = describe([PLAN + '{"model-a":"a\\n# heading"}'], self.catalog)
        self.assertEqual(result, "    model-a — a # heading")

    def test_real_selector_expands_both_boards_and_multinode(self):
        plan = {
            "deepseek-v4-flash-tp8": "KV cache",
            "deepseek-v4-flash-810e-w8a8": "Attention DP",
            "qwen3.8-2.4t-mxfp4": "Multi-node topology",
        }
        comment = {**self.comment, "body": PLAN + json.dumps(plan)}
        matrix = select_matrix("head", [self.review], [comment], set(plan))
        rows = matrix["include"]
        self.assertEqual([row["model"] for row in rows], list(plan))
        self.assertEqual([row["reason"] for row in rows], list(plan.values()))
        self.assertEqual(
            [(r["board"], r["nnodes"], r["ppu_count"]) for r in rows],
            [("ZW-M890P", 1, 8), ("OAM-810E", 1, 8), ("ZW-M890P", 2, 8)],
        )
        self.assertTrue(all(row["source"] == "Copilot" for row in rows))

    def test_rules_survive_missing_stale_invalid_skip_and_probe_comments(self):
        key = "deepseek-v4-flash-tp8"
        rules = {key: "Changed recipe"}
        catalog = {key, "minimax-m3"}
        for comments in (
            [],
            [{**self.comment, "body": PLAN + '{"skip":"docs"}'}],
            [{**self.comment, "body": PLAN + '{"unknown":"bad"}'}],
            [{**self.comment, "body": 'PPU_SANITY_PROBE_V1={"minimax-m3":"probe"}'}],
            [
                {
                    **self.comment,
                    "body": PLAN + '{"minimax-m3":"old"}',
                    "original_commit_id": "old",
                }
            ],
        ):
            rows = select_matrix("head", [self.review], comments, catalog, rules)[
                "include"
            ]
            self.assertEqual([r["model"] for r in rows], [key])
            self.assertEqual(rows[0]["source"], "Rules")
        self.assertEqual(select_matrix("head", [], [], catalog, rules)["include"], rows)

    def test_rules_first_then_all_distinct_suggestions(self):
        keys = ["minimax-m3", "deepseek-v4-flash-tp8", "glm-5.3", "kimi-k2.6"]
        rules = {keys[0]: "Policy", keys[1]: "Recipe"}
        advice = {keys[1]: "TP8", keys[2]: "Attention", keys[3]: "Cache"}
        comments = [{**self.comment, "body": PLAN + json.dumps(advice)}]
        rows = select_matrix("head", [self.review], comments, set(keys), rules)[
            "include"
        ]
        self.assertEqual([r["model"] for r in rows], keys)
        self.assertEqual(
            [r["source"] for r in rows],
            ["Rules", "Rules + Copilot", "Copilot", "Copilot"],
        )
        self.assertEqual(rows[1]["reason"], "Recipe | Copilot: TP8")

    def test_full_catalog_from_rules_or_one_long_copilot_marker(self):
        from recipe_select import select

        keys = [row["model"] for row in select("model_sanity")["include"]]
        catalog = set(keys)
        plan = {
            key: f"Cover {key} " + "in the changed execution path. " * 4 for key in keys
        }
        marker = PLAN + json.dumps(plan)
        self.assertGreater(len(marker), 2048)
        comment = {**self.comment, "body": marker}
        for rules, comments in ((plan, []), ({}, [comment]), (plan, [comment])):
            matrix = select_matrix("head", [self.review], comments, catalog, rules)
            self.assertEqual([row["model"] for row in matrix["include"]], keys)

    def test_reason_length_is_checked_per_policy(self):
        marker = PLAN + json.dumps({"model-a": "x" * 2049})
        self.assertEqual(describe([marker], self.catalog), "Reason too long")

    def test_copilot_cannot_restore_unaffected_presets_on_recipe_only_pr(self):
        tp8, other = "deepseek-v4-flash-tp8", "deepseek-v4-flash-810e-w8a8"
        catalog = {tp8, other}
        rules = {tp8: "TP8 config changed"}
        comment = {**self.comment, "body": PLAN + json.dumps({other: "DP", tp8: "TP"})}
        args = ("head", [self.review], [comment], catalog)
        rows = select_matrix(*args, rules, recipe_only=True)["include"]
        self.assertEqual(
            [(r["model"], r["source"]) for r in rows], [(tp8, "Rules + Copilot")]
        )
        self.assertEqual(select_matrix(*args, {}, recipe_only=True)["include"], [])
        # In a mixed PR, a separate runtime change may warrant the other preset.
        mixed = select_matrix(*args, rules)["include"]
        self.assertEqual([r["model"] for r in mixed], [tp8, other])

    @patch("recipe_select.select")
    def test_selection_rejects_missing_invalid_or_non_inline_input(self, select):
        for body in (
            "",
            PLAN + '{"skip":"Docs"}',
            PLAN + '{"unknown":"Reason"}',
            PLAN + '{"model-a":""}',
            PLAN + "not json",
            self.marker + "\n" + self.marker,
            PLAN + '{"skip":"Docs"}\n' + 'PPU_SANITY_PROBE_V1={"model-b":"Example"}',
        ):
            comment = {**self.comment, "body": body}
            matrix = select_matrix("head", [self.review], [comment], self.catalog)
            self.assertEqual(matrix["include"], [])
        for change in (
            {"original_commit_id": "old", "commit_id": "head"},
            {"pull_request_review_id": 2},
            {"subject_type": "file"},
            {"in_reply_to_id": 10},
            {"user": {"id": 176961590, "type": "Bot"}},
        ):
            comment = {**self.comment, **change}
            matrix = select_matrix("head", [self.review], [comment], self.catalog)
            self.assertEqual(matrix["include"], [])
        select.assert_not_called()

    def test_previous_calibration_markers_never_create_cases(self):
        probe = 'PPU_SANITY_PROBE_V1={"model-b":"Old example"}'
        comment = {**self.comment, "body": probe}
        matrix = select_matrix("head", [self.review], [comment], self.catalog)
        self.assertEqual(matrix["include"], [])
        self.assertIn("Missing marker", self.summary([self.review], [comment]))

    def test_resource_summary_groups_each_board_and_topology_after_deduplication(self):
        keys = [
            "deepseek-v4-flash-tp8",
            "qwen3.8-flash-next",
            "deepseek-v4-flash-810e-w8a8",
            "qwen3.8-2.4t-mxfp4",
        ]
        plan = dict.fromkeys(keys, "Changed configuration")
        comment = {**self.comment, "body": PLAN + json.dumps(plan)}
        matrix = select_matrix("head", [self.review], [comment], set(keys), plan)
        summary = "\n".join(matrix_summary(matrix))
        self.assertIn("| ZW-M890P | 1 | 8 | 2 | 16 |", summary)
        self.assertIn("| ZW-M890P | 2 | 8 | 1 | 16 |", summary)
        self.assertIn("| OAM-810E | 1 | 8 | 1 | 8 |", summary)
        self.assertNotIn(
            "Planned PPU demand", "\n".join(matrix_summary({"include": []}))
        )

    def test_only_validated_matrix_fields_leave_the_planner(self):
        empty = dispatch_outputs("head", {"include": []})
        self.assertEqual(empty["matrix"], "[]")
        self.assertEqual(empty["count"], "0")
        self.assertEqual(empty["multinode_reasons"], "{}")
        plan = {"qwen3.8-2.4t-mxfp4": "Never include this review text in the dispatch"}
        matrix = select_matrix("head", [], [], set(plan), plan)
        outputs = dispatch_outputs("head", matrix)
        self.assertEqual(
            json.loads(outputs["matrix"]),
            [
                {
                    "model": "qwen3.8-2.4t-mxfp4",
                    "board": "ZW-M890P",
                    "nnodes": 2,
                    "ppu_count": 8,
                }
            ],
        )
        self.assertEqual(outputs["source"], "head")
        self.assertEqual(
            json.loads(outputs["multinode_reasons"]),
            {"qwen3.8-2.4t-mxfp4": {"source": "Rules", "rule": ""}},
        )
        self.assertNotIn("review text", json.dumps(outputs))

    def test_multi_node_notice_keeps_rules_separate_from_copilot_prose(self):
        model = "qwen3.8-2.4t-mxfp4"
        rules = {model: "Communication changed", "qwen3.8-flash-next": "Model change"}
        comment = {
            **self.comment,
            "body": PLAN + json.dumps({model: "Private review text"}),
        }
        matrix = select_matrix("head", [self.review], [comment], set(rules), rules)
        outputs = dispatch_outputs("head", matrix, rules)
        self.assertEqual(
            json.loads(outputs["multinode_reasons"]),
            {model: {"source": "Rules + Copilot", "rule": "Communication changed"}},
        )
        self.assertNotIn("Private review text", json.dumps(outputs))
        self.assertNotIn("Communication changed", outputs["matrix"])


class ChangedFileRulesTest(unittest.TestCase):
    recipe = "test/ppu/recipes/deepseek-ai/DeepSeek-V4-Flash.yaml"
    tp8 = "deepseek-v4-flash-tp8"
    dp = "deepseek-v4-flash-810e-w8a8"
    baseline = "deepseek-v4-flash"

    @classmethod
    def setUpClass(cls):
        from recipe_select import select

        cls.catalog = {r["model"] for r in select("model_sanity")["include"]}

    def test_communication_selects_a_real_tp_pp_topology(self):
        for change in (
            "srt/distributed/parallel_state.py",
            "srt/managers/scheduler.py",
            "srt/managers/scheduler_pp_mixin.py",
            "kernels/ops/communication/new_op.py",
        ):
            with self.subTest(change=change):
                rules = rule_cases(["python/sglang/" + change], self.catalog)
                self.assertIn("qwen3.8-2.4t-mxfp4", rules)
                self.assertNotIn("qwen3.8-flash-next", rules)

    def test_model_module_prefers_decode_and_respects_runnable_catalog(self):
        changed = ["python/sglang/srt/models/qwen4_exp_mtp.py"]
        self.assertEqual(
            list(rule_cases(changed, self.catalog)), ["qwen3.8-flash-next"]
        )
        self.assertEqual(rule_cases(changed, {"minimax-m3"}), {})

    def test_policy_precedes_recipe_and_ignores_unrelated_paths(self):
        changed = [
            "test/ppu/recipes/deepseek-ai/DeepSeek-V4-Flash.yaml",
            "test/ppu/policy/models/minimax-m3.yaml",
        ]
        keys = list(rule_cases(changed, self.catalog))
        self.assertEqual(keys[0], "minimax-m3")
        self.assertIn("deepseek-v4-flash-tp8", keys)
        self.assertNotIn("deepseek-v4-pro", keys)
        self.assertEqual(keys, list(rule_cases(reversed(changed), self.catalog)))
        self.assertFalse(
            rule_cases(
                [
                    "docs/communication.md",
                    "test/ppu/README.md",
                    "scripts/ci/ppu/pr_model_sanity.py",
                ],
                self.catalog,
            )
        )

    def test_mdx_docs_do_not_expand_recipe_coverage(self):
        self.assertTrue(recipe_only([self.recipe, "docs/guide.mdx"]))
        self.assertFalse(recipe_only([self.recipe, "python/sglang/srt/kernel.py"]))

    def test_qwen_shared_runtime_has_one_representative(self):
        paths = [
            "python/sglang/srt/models/" + name + ".py"
            for name in ("qwen3_5", "qwen3_5_mtp", "qwen4_exp")
        ]
        for changed in (paths, paths[:1], paths[1:2]):
            self.assertEqual(
                list(rule_cases(changed, self.catalog)), ["qwen3.8-flash-next"]
            )

    def test_shared_model_files_select_each_consumer_once(self):
        shared = {self.baseline, "glm-5.3", "kimi-k2.6"}
        catalog = shared | {"minimax-m3", "qwen3.8-flash-next"}
        attention = "deepseek_common/attention_forward_methods/"
        for files, expected in (
            (["deepseek_v2.py"], shared),
            (["deepseek_common/__init__.py"], shared | {"minimax-m3"}),
            (["deepseek_common/attention_backend_handler.py"], shared),
            ([attention + "__init__.py"], shared),
            ([attention + "forward_methods.py"], shared),
            ([attention + "forward_mha.py"], shared),
            ([attention + "forward_mla.py"], shared),
            (["deepseek_common/moe_transport.py"], {self.baseline}),
            (["deepseek_common/decoder_swa_bounded_replay.py"], {self.baseline}),
            ([attention + "forward_mla_rocm.py"], set()),
            ([attention + "triton_qk_rmsnorm.py"], set()),
            ([attention + "forward_mla_fused_rope_cpu.py"], set()),
            (["deepseek_common/amd/deepseek_v4_hip.py"], set()),
            (["deepseek_common/deepseek_weight_loader.py"], shared),
            (["deepseek_common/utils.py"], shared | {"minimax-m3"}),
            (["minimax_common/minimax_weight_loader.py"], {"minimax-m3"}),
            (
                ["deepseek_v2.py", "deepseek_common/utils.py", "glm5_next.py"],
                shared | {"minimax-m3"},
            ),
            (["other/utils.py", "other/minimax_weight_loader.py"], set()),
        ):
            with self.subTest(files=files):
                paths = ["python/sglang/srt/models/" + name for name in files]
                self.assertEqual(set(rule_cases(paths, catalog)), expected)
        override = "python/sglang/srt/arg_groups/model_overrides/deepseek_v2.py"
        self.assertEqual(set(rule_cases([override], catalog)), {"glm-5.3", "kimi-k2.6"})
        self.assertEqual(
            set(
                rule_cases(
                    [
                        override,
                        "python/sglang/srt/models/" + attention + "forward_mla.py",
                    ],
                    catalog,
                )
            ),
            shared,
        )

    def test_legacy_sgl_names_follow_registered_env_fields_only(self):
        source = """
SGLANG_GLOBAL = 1
class Other:
    SGLANG_OTHER = 2
class Envs:
    SGLANG_FOO = EnvBool(False)
    SGLANG_BAR: EnvInt = EnvInt(0)
    SGLANG_CONSTANT = 1
    SGLANG_UNBOUND: EnvInt
    def local(self):
        SGLANG_LOCAL = True
raise RuntimeError("never import the registry")
"""
        self.assertEqual(deprecated_names(source), {"SGL_FOO", "SGL_BAR"})
        with (
            patch("pr_model_sanity_rules.Path.read_text", return_value=source),
            patch("pr_model_sanity_rules.resolve_recipe") as resolve,
            patch(
                "pr_model_sanity_rules._load_yaml", return_value={"recipe": self.recipe}
            ),
        ):
            resolve.side_effect = [
                {"server_env": {"SGL_FOO": "1"}},
                {"server_env": {"SGLANG_BAR": "1", "SGL_OTHER": "1"}},
            ]
            rules = rule_cases([ENVIRON], {"a", "b"})
            self.assertEqual(list(rules), ["a"])
            self.assertIn("SGL_FOO", rules["a"])

    def test_alias_extraction_only_reads_literal_arguments(self):
        source = '''
"""Example(deprecated_name="IGNORE_ME")"""
flag = EnvBoolWithAlias(False, deprecated_name="OLD_FLAG")
other = EnvIntWithAlias(0, deprecated_name=get_name())
raise RuntimeError("must not execute")
'''
        self.assertEqual(deprecated_names(source), {"OLD_FLAG"})

    def test_registry_keys_are_read_without_evaluating_their_values(self):
        source = """
_DEPRECATED_ENVS: dict[str, object] = {"OLD_FLAG": _DeprecatedEnv("NEW_FLAG")}
REMOVED_ENVS = {"GONE": "use NEW_FLAG", dynamic(): "IGNORE", **more}
OTHER = {"UNRELATED": "value"}
def local():
    REMOVED_ENVS = {"LOCAL": "ignore"}
raise RuntimeError("must not execute")
"""
        self.assertEqual(deprecated_names(source), {"OLD_FLAG", "GONE"})

    @patch("pr_model_sanity_rules._run_git")
    def test_retiring_an_alias_keeps_its_unchanged_consumer(self, git):
        flag = "SGLANG_DSA_FLASHMLA_BACKEND_DECODE_COMPUTE_FP8"
        key = "glm-5.3-flash-810e-w8a8"
        catalog = {key, "glm-5.3-flash"}
        git.return_value.returncode = 0
        git.return_value.stdout = (
            f'flag = EnvBoolWithAlias(True, deprecated_name="{flag}")'.encode()
        )
        rules = rule_cases([ENVIRON], catalog, base_ref="parent")
        git.assert_called_once_with(
            REPO_ROOT, "show", "--end-of-options", f"parent:{ENVIRON}"
        )
        self.assertEqual(list(rules), [key])
        self.assertIn(flag, rules[key])
        git.return_value.stdout = b""
        self.assertFalse(rule_cases([ENVIRON], catalog, base_ref="parent"))
        git.return_value.returncode = 128
        with self.assertRaisesRegex(RuntimeError, "environment registry"):
            rule_cases([ENVIRON], catalog, base_ref="parent")

    def _compare_recipe(self, base, *other_paths):
        with patch("pr_model_sanity_rules._base_recipe", return_value=base) as load:
            rules = rule_cases(
                [self.recipe, *other_paths], self.catalog, base_ref="HEAD^1"
            )
        load.assert_called_once_with("HEAD^1", self.recipe)
        return rules

    def test_one_or_two_effective_presets(self):
        base = _load_yaml(REPO_ROOT / self.recipe)
        base["presets"]["tp8"]["env"]["SGLANG_OPT_FLASHMLA_SPARSE_PREFILL"] = "1"
        rules = self._compare_recipe(base)
        self.assertEqual(list(rules), [self.tp8])
        self.assertIn("tp8", rules[self.tp8])
        base["presets"]["dp_ep_low_latency"]["args"][-1] = "4"
        self.assertEqual(set(self._compare_recipe(base)), {self.tp8, self.dp})

    def test_recipe_refs_match_git_paths_and_share_one_baseline(self):
        base = _load_yaml(REPO_ROOT / self.recipe)
        base["presets"]["tp8"]["env"]["SGLANG_OPT_FLASHMLA_SPARSE_PREFILL"] = "1"
        for ref in (
            "./" + self.recipe,
            self.recipe.replace("/recipes/", "/recipes/./"),
            self.recipe.replace("/recipes/", "/recipes//"),
        ):

            def with_alternate_path(path):
                doc = _load_yaml(path)
                if doc["recipe"] == self.recipe:
                    doc["recipe"] = ref
                return doc

            with (
                self.subTest(ref=ref),
                patch(
                    "pr_model_sanity_rules._load_yaml", side_effect=with_alternate_path
                ),
            ):
                self.assertEqual(list(self._compare_recipe(base)), [self.tp8])

    def test_unchanged_sibling_cannot_reenter_through_alias_rule(self):
        base = _load_yaml(REPO_ROOT / self.recipe)
        base["presets"]["dp_ep_low_latency"]["env"].clear()
        with patch(
            "pr_model_sanity_rules.deprecated_names",
            return_value={"SGLANG_OPT_FLASHMLA_SPARSE_PREFILL"},
        ):
            self.assertEqual(list(self._compare_recipe(base)), [self.dp])

    def test_shared_variant_and_disabled_features(self):
        base = _load_yaml(REPO_ROOT / self.recipe)
        base["features"]["deepep"]["env"]["NCCL_CUMEM_ENABLE"] = "0"
        self.assertEqual(list(self._compare_recipe(base)), [self.baseline])
        base["variants"]["default"]["extra_env"]["DG_USE_MOE_DYNAMIC_TILE"] = "0"
        self.assertEqual(set(self._compare_recipe(base)), {self.baseline, self.tp8})

    def test_unused_preset_and_notes_do_not_select_sanity(self):
        base = _load_yaml(REPO_ROOT / self.recipe)
        base["notes"] = "Previous notes"
        del base["presets"]["light_perf_prefill"]
        self.assertEqual(self._compare_recipe(base), {})
        policy = f"test/ppu/policy/models/{self.dp}.yaml"
        self.assertEqual(list(self._compare_recipe(base, policy)), [self.dp])
        self.assertTrue(recipe_only([self.recipe, policy, "test/ppu/README.md"]))
        self.assertFalse(recipe_only([self.recipe, ENVIRON]))
        self.assertFalse(recipe_only([policy]))

    def test_missing_base_or_new_preset_keeps_affected_policies(self):
        self.assertEqual(
            set(self._compare_recipe(None)), {self.baseline, self.tp8, self.dp}
        )
        base = _load_yaml(REPO_ROOT / self.recipe)
        del base["presets"]["tp8"]
        rules = self._compare_recipe(base)
        self.assertEqual(list(rules), [self.tp8])
        self.assertIn("unavailable or incompatible", rules[self.tp8])

    @patch("pr_model_sanity_rules._run_git")
    def test_base_recipe_reads_only_the_parent_blob(self, git):
        git.return_value.returncode = 0
        git.return_value.stdout = b"presets: {tp8: {}}"
        self.assertEqual(_base_recipe("HEAD^1", self.recipe), {"presets": {"tp8": {}}})
        git.assert_called_once_with(
            REPO_ROOT, "show", "--end-of-options", f"HEAD^1:{self.recipe}"
        )
        git.return_value.stdout = b"malformed: ["
        self.assertIsNone(_base_recipe("HEAD^1", self.recipe))
        git.return_value.returncode = 128
        self.assertIsNone(_base_recipe("HEAD^1", self.recipe))

    @patch(
        "pr_model_sanity_rules.deprecated_names",
        return_value={"SGLANG_DSA_FLASHMLA_BACKEND_DECODE_COMPUTE_FP8"},
    )
    def test_only_effective_model_sanity_env_gets_priority(self, _):
        policy = "test/ppu/policy/models/deepseek-v4-flash.yaml"
        changed = [policy, ENVIRON]
        key = "glm-5.3-flash-810e-w8a8"
        catalog = {key, "glm-5.3-flash", "deepseek-v4-flash"}
        rules = rule_cases(changed, catalog)
        self.assertEqual(next(iter(rules)), key)
        self.assertIn("deprecated", rules[key])
        self.assertNotIn("glm-5.3-flash", rules)
        self.assertNotIn(key, rule_cases([policy], catalog))
