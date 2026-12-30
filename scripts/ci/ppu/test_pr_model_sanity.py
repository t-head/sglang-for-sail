# SPDX-License-Identifier: Apache-2.0
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import ppu_recipe
import pr_model_sanity_rules
import recipe_select
import yaml
from ppu_recipe import _load_yaml
from pr_model_sanity import (
    PLAN,
    describe,
    dispatch_outputs,
    main,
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


def setUpModule():
    """Use the local selector with a fixture catalog independent of checked-in policies."""
    workspace = tempfile.TemporaryDirectory()
    unittest.addModuleCleanup(workspace.cleanup)
    root = Path(workspace.name).resolve()
    ppu = root / "test/ppu"
    for module in (ppu_recipe, recipe_select, pr_model_sanity_rules):
        bindings = patch.multiple(
            module, REPO_ROOT=root, DEFAULT_POLICY_ROOT=ppu / "policy"
        )
        bindings.start()
        unittest.addModuleCleanup(bindings.stop)
    recipes = patch.object(ppu_recipe, "DEFAULT_RECIPES_ROOT", ppu / "recipes")
    recipes.start()
    unittest.addModuleCleanup(recipes.stop)
    (root / ENVIRON).parent.mkdir(parents=True)
    (root / ENVIRON).write_text("", encoding="utf-8")

    def write(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(data), encoding="utf-8")

    write(
        ppu / "policy/datasets/gsm8k.yaml",
        yaml.safe_load("""
schema_version: ppu-dataset/v1
id: gsm8k
version: 2026-11
dataset_asset: evalscope-gsm8k-offline
subset_list: [main]
few_shot_num: 4
few_shot_random: false
num_expected: 1319
scoring: evalscope-default
filters: {remove_until: "</think>"}
"""),
    )

    def recipe(name, model_id, *, multi=False):
        return {
            "schema_version": "ppu-serving/v1",
            "ppu": {
                "framework": "sglang",
                "visibility": "public",
                "assets": {"model": name, "tokenizer": name},
                "hf_model_id": f"fixture/{name}",
                "topology": {
                    "kind": "multi_node" if multi else "single_node",
                    "nodes": 2 if multi else 1,
                    "devices_per_node": 8,
                },
            },
            "model": {
                "model_id": model_id,
                "base_args": ["--tp-size", "8"] + (["--pp-size", "2"] if multi else []),
            },
            "variants": {"default": {"precision": "bf16", "hardware": "zhenwu_m890"}},
        }

    def policy(key, doc, *, variant="default", preset=None):
        model_id = doc["model"]["model_id"]
        recipe_path = f"test/ppu/recipes/{model_id}.yaml"
        write(root / recipe_path, doc)
        policy = yaml.safe_load("""
schema_version: ppu-test-policy/v1
accuracy_gate: {method: golden_band, golden_band_abs: 0.02, golden_source: framework_repo, save_per_question: true}
tiers:
  model_sanity:
    stages:
      - id: sanity
        kind: sanity
        cache: enabled
        probe: {max_tokens: 128, temperature: 0, seed: 42}
      - id: eval-gsm8k
        kind: evalscope
        cache: enabled
        dataset: gsm8k@2026-11
        limit: null
        seed: 42
        eval_batch_size: 128
        generation: {temperature: 1, top_p: 1, max_tokens: 10240}
      - id: bench-micro
        kind: bench
        cache: enabled
        cache_mode: sanity_throughput_guard
        engine: sglang_bench
        input: {source: client_random, input_length: 4096, output_length: 512, range_ratio: 1}
        concurrencies: [1, 16]
        request_count_by_concurrency: {1: 8, 16: 32}
        warmup_count_by_concurrency: {1: 2, 16: 8}
""")
        policy.update(
            recipe=recipe_path,
            model_id=model_id,
            variant=variant,
            hardware=doc["variants"][variant]["hardware"],
        )
        if preset:
            for stage in policy["tiers"]["model_sanity"]["stages"]:
                stage["preset"] = preset
        write(ppu / f"policy/models/{key}.yaml", policy)

    shared = recipe("shared", "deepseek-ai/DeepSeek-V4-Fixture")
    shared["ppu"]["external_env"] = [
        "DG_USE_MOE_DYNAMIC_TILE",
        "NCCL_CUMEM_ENABLE",
    ]
    shared["ppu"]["default_features"] = ["deepep"]
    shared["features"] = {"deepep": {"env": {"NCCL_CUMEM_ENABLE": "1"}}}
    shared["variants"]["default"]["extra_env"] = {"DG_USE_MOE_DYNAMIC_TILE": "1"}
    shared["variants"]["alt"] = {
        "hardware": "zhenwu_810e",
        "precision": "bf16",
        "allow_shared_fields": list(ppu_recipe.VARIANT_ISOLATED_FIELDS),
    }
    shared["presets"] = {
        "tp8": {
            "hardware": "zhenwu_m890",
            "variants": ["default"],
            "select": {"features": {"deepep": False}},
            "env": {"SGLANG_OPT_FLASHMLA_SPARSE_PREFILL": "0"},
        },
        "dp_ep_low_latency": {
            "hardware": "zhenwu_810e",
            "variants": ["alt"],
            "select": {"features": {"deepep": False}},
            "args": ["--attn-dp-size", "8"],
            "env": {"SGLANG_FIXTURE_DP": "1"},
        },
        "light_perf_prefill": {
            "hardware": "zhenwu_m890",
            "variants": ["default"],
            "env": {"SGLANG_FIXTURE_OTHER": "1"},
        },
    }
    policy("fixture-baseline", shared)
    policy("fixture-tp8", shared, preset="tp8")
    policy("fixture-alt", shared, variant="alt", preset="dp_ep_low_latency")
    policy("fixture-other", recipe("other", "deepseek-ai/DeepSeek-V4-Other"))
    policy("fixture-glm", recipe("glm", "zai-org/GLM-5-Fixture"))
    policy("fixture-kimi", recipe("kimi", "moonshotai/Kimi-K2-Fixture"))
    policy("fixture-minimax", recipe("minimax", "MiniMaxAI/MiniMax-M3-Fixture"))
    policy("fixture-multi", recipe("multi", "Qwen/Qwen3.8-Multi", multi=True))
    single = recipe("single", "Qwen/Qwen3.8-Single")
    single["presets"] = {
        "decode": {
            "hardware": "zhenwu_m890",
            "variants": ["default"],
            "env": {"SGLANG_FIXTURE_DECODE": "1"},
        }
    }
    policy("fixture-base", single)
    policy("fixture-decode", single, preset="decode")
    env = recipe("env", "zai-org/GLM-5-Env")
    env["variants"]["legacy"] = {
        "hardware": "zhenwu_810e",
        "precision": "bf16",
        "allow_shared_fields": list(ppu_recipe.VARIANT_ISOLATED_FIELDS),
        "extra_env": {"SGLANG_DSA_FLASHMLA_BACKEND_DECODE_COMPUTE_FP8": "1"},
    }
    policy("fixture-env", env)
    policy("fixture-legacy", env, variant="legacy")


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

    def plan_cli(self, changed_paths):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reviews, comments = root / "reviews", root / "comments"
            reviews.write_text("[]", encoding="utf-8")
            comments.write_text("[]", encoding="utf-8")
            changed, output = root / "changed", root / "output"
            changed.write_bytes(
                b"".join(path.encode() + b"\0" for path in changed_paths)
            )
            argv = [
                "pr_model_sanity.py",
                "head",
                str(reviews),
                str(comments),
                "--changed-files",
                str(changed),
                "--base-ref",
                "merge-base",
                "--output",
                str(output),
            ]
            with (
                patch("sys.argv", argv),
                patch("sys.stdout", new_callable=io.StringIO) as summary,
                patch("pr_model_sanity_rules._run_git") as git,
            ):
                main()
            git.assert_not_called()
            return dict(
                line.split("=", 1)
                for line in output.read_text(encoding="utf-8").splitlines()
            ), summary.getvalue()

    def test_cli_plans_from_local_catalog_without_checking_out_another_ref(self):
        fields, summary = self.plan_cli(["test/ppu/policy/models/fixture-alt.yaml"])
        self.assertIn("fixture-alt", summary)
        self.assertEqual(
            set(fields),
            {"source", "count", "matrix", "multinode_reasons", "advice_catalog"},
        )
        self.assertEqual(fields["source"], "head")
        self.assertEqual(fields["count"], "1")
        self.assertEqual(json.loads(fields["multinode_reasons"]), {})
        catalog = recipe_select.select("model_sanity")["include"]
        self.assertEqual(
            json.loads(fields["advice_catalog"]),
            sorted(row["model"] for row in catalog),
        )
        self.assertEqual(
            json.loads(fields["matrix"]),
            [
                {
                    "model": "fixture-alt",
                    "board": "OAM-810E",
                    "nnodes": 1,
                    "ppu_count": 8,
                }
            ],
        )

    def test_recipe_only_disables_late_advice_but_keeps_rule_matches(self):
        fields, _ = self.plan_cli(
            ["test/ppu/recipes/README.md", "test/ppu/policy/models/fixture-alt.yaml"]
        )
        self.assertEqual(fields["advice_catalog"], "[]")
        self.assertEqual(
            [row["model"] for row in json.loads(fields["matrix"])], ["fixture-alt"]
        )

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

    def test_advice_rejects_invalid_policy_names_even_in_a_malformed_catalog(self):
        for key in ("unsafe,name", "../model", "invalid_name", "Model"):
            with self.subTest(key=key):
                marker = PLAN + json.dumps({key: "example"})
                self.assertEqual(describe([marker], {key}), "Invalid policy name")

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
            "fixture-tp8": "KV cache",
            "fixture-alt": "Attention DP",
            "fixture-multi": "Multi-node topology",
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
        key = "fixture-tp8"
        rules = {key: "Changed recipe"}
        catalog = {key, "fixture-minimax"}
        for comments in (
            [],
            [{**self.comment, "body": PLAN + '{"skip":"docs"}'}],
            [{**self.comment, "body": PLAN + '{"unknown":"bad"}'}],
            [
                {
                    **self.comment,
                    "body": 'PPU_SANITY_PROBE_V1={"fixture-minimax":"probe"}',
                }
            ],
            [
                {
                    **self.comment,
                    "body": PLAN + '{"fixture-minimax":"old"}',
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

    def test_review_rounds_use_the_planning_snapshot_after_a_gate_timeout(self):
        rules = {"fixture-tp8": "Changed recipe"}
        catalog = {"fixture-tp8", "fixture-minimax"}
        comment = dict(
            self.comment,
            pull_request_review_id=4,
            body=PLAN + '{"fixture-minimax":"coverage"}',
        )
        older = [dict(self.review, id=i, commit_id=str(i)) for i in (1, 2, 3)]

        def sources(prior, state="COMMENTED"):
            # Deliberately unordered. Review id breaks submitted_at ties.
            reviews = [dict(self.review, id=4, state=state), *prior]
            rows = select_matrix("head", reviews, [comment], catalog, rules)["include"]
            return [(row["model"], row["source"]) for row in rows]

        required = [("fixture-tp8", "Rules")]
        suggested = [*required, ("fixture-minimax", "Copilot")]
        self.assertEqual(sources(older), required)
        self.assertEqual(sources(older[:2]), suggested)
        self.assertEqual(sources(older[:2], state="DISMISSED"), required)
        # Dismissing a past review never frees a slot. A retry on the same
        # revision still gets its original round, even if dismissed earlier.
        older[0]["state"] = "DISMISSED"
        self.assertEqual(sources(older), required)
        older[0]["commit_id"] = "head"
        self.assertEqual(sources(older), suggested)

    def test_only_submitted_copilot_bot_reviews_count_toward_the_limit(self):
        earlier = [dict(self.review, id=i, commit_id=str(i)) for i in (1, 2)]
        marker = PLAN + '{"fixture-alt":"extra coverage"}'
        comment = dict(self.comment, pull_request_review_id=4, body=marker)
        for change in (
            {"submitted_at": None},
            {"commit_id": None},
            {"user": {"id": 176961590, "type": "Bot"}},
            {"user": {"id": 175728472, "type": "User"}},
        ):
            with self.subTest(change=change):
                third = {**self.review, "id": 3, "commit_id": "other", **change}
                reviews = [*earlier, third, dict(self.review, id=4)]
                rows = select_matrix("head", reviews, [comment], {"fixture-alt"})[
                    "include"
                ]
                self.assertEqual([row["model"] for row in rows], ["fixture-alt"])

    def test_rules_first_then_all_distinct_suggestions(self):
        keys = ["fixture-minimax", "fixture-tp8", "fixture-glm", "fixture-kimi"]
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
        keys = [row["model"] for row in recipe_select.select("model_sanity")["include"]]
        catalog = set(keys)
        plan = {
            key: f"Cover {key} " + "in the changed execution path. " * 5 for key in keys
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
        tp8, other = "fixture-tp8", "fixture-alt"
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
            "fixture-tp8",
            "fixture-decode",
            "fixture-alt",
            "fixture-multi",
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
        self.assertEqual(empty["advice_catalog"], "[]")
        plan = {"fixture-multi": "Never include this review text in the dispatch"}
        matrix = select_matrix("head", [], [], set(plan), plan)
        outputs = dispatch_outputs("head", matrix)
        self.assertEqual(
            json.loads(outputs["matrix"]),
            [
                {
                    "model": "fixture-multi",
                    "board": "ZW-M890P",
                    "nnodes": 2,
                    "ppu_count": 8,
                }
            ],
        )
        self.assertEqual(outputs["source"], "head")
        self.assertEqual(
            json.loads(outputs["multinode_reasons"]),
            {"fixture-multi": {"source": "Rules", "rule": ""}},
        )
        self.assertNotIn("review text", json.dumps(outputs))

    def test_multi_node_notice_keeps_rules_separate_from_copilot_prose(self):
        model = "fixture-multi"
        rules = {model: "Communication changed", "fixture-decode": "Model change"}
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
    recipe = "test/ppu/recipes/deepseek-ai/DeepSeek-V4-Fixture.yaml"
    tp8 = "fixture-tp8"
    dp = "fixture-alt"
    baseline = "fixture-baseline"

    @classmethod
    def setUpClass(cls):
        cls.catalog = {
            r["model"] for r in recipe_select.select("model_sanity")["include"]
        }

    def test_communication_selects_a_real_tp_pp_topology(self):
        for change in (
            "srt/distributed/parallel_state.py",
            "srt/managers/scheduler.py",
            "srt/managers/scheduler_pp_mixin.py",
            "kernels/ops/communication/new_op.py",
        ):
            with self.subTest(change=change):
                rules = rule_cases(["python/sglang/" + change], self.catalog)
                self.assertIn("fixture-multi", rules)
                self.assertNotIn("fixture-decode", rules)

    def test_model_module_prefers_decode_and_respects_runnable_catalog(self):
        changed = ["python/sglang/srt/models/qwen4_exp_mtp.py"]
        self.assertEqual(list(rule_cases(changed, self.catalog)), ["fixture-decode"])
        self.assertEqual(rule_cases(changed, {"fixture-minimax"}), {})

    def test_family_uses_resolved_id_for_inherited_policies(self):
        def inherited(path):
            raw = _load_yaml(path)
            del raw["model_id"], raw["hardware"]
            return raw

        with patch("pr_model_sanity_rules._load_yaml", side_effect=inherited):
            paths = ["python/sglang/srt/models/deepseek_v4.py"]
            keys = {self.baseline, "fixture-minimax"}
            self.assertEqual(list(rule_cases(paths, keys)), [self.baseline])

    def test_policy_precedes_recipe_and_ignores_unrelated_paths(self):
        changed = [
            "test/ppu/recipes/deepseek-ai/DeepSeek-V4-Fixture.yaml",
            "test/ppu/policy/models/fixture-minimax.yaml",
        ]
        keys = list(rule_cases(changed, self.catalog))
        self.assertEqual(keys[0], "fixture-minimax")
        self.assertIn("fixture-tp8", keys)
        self.assertNotIn("fixture-other", keys)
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
                list(rule_cases(changed, self.catalog)), ["fixture-decode"]
            )

    def test_accuracy_golden_selects_all_matching_policies_for_the_chip(self):
        for path, expected in (
            ("accuracy_shared_890p.json", {self.baseline, "fixture-tp8"}),
            ("accuracy_shared_810e.json", {"fixture-alt"}),
            ("performance_shared_890p.json", set()),
            ("accuracy_unrelated_890p.json", set()),
        ):
            with self.subTest(path=path):
                rules = rule_cases(["test/ppu/golden/" + path], self.catalog)
                self.assertEqual(set(rules), expected)

    def test_shared_model_files_select_each_consumer_once(self):
        shared = {self.baseline, "fixture-glm", "fixture-kimi"}
        catalog = shared | {"fixture-minimax", "fixture-decode"}
        attention = "deepseek_common/attention_forward_methods/"
        for files, expected in (
            (["qwen2_moe.py"], {"fixture-decode"}),
            (["deepseek_v41_vit.py"], {self.baseline}),
            (["deepseek_common/cp_moe_fp8_transport.py"], {"fixture-glm"}),
            (["deepseek_v2.py"], shared),
            (["deepseek_common/__init__.py"], shared | {"fixture-minimax"}),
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
            (["deepseek_common/utils.py"], shared | {"fixture-minimax"}),
            (["minimax_common/minimax_weight_loader.py"], {"fixture-minimax"}),
            (
                ["deepseek_v2.py", "deepseek_common/utils.py", "glm5_next.py"],
                shared | {"fixture-minimax"},
            ),
            (["other/utils.py", "other/minimax_weight_loader.py"], set()),
        ):
            with self.subTest(files=files):
                paths = ["python/sglang/srt/models/" + name for name in files]
                self.assertEqual(set(rule_cases(paths, catalog)), expected)
        override = "python/sglang/srt/arg_groups/model_overrides/deepseek_v2.py"
        self.assertEqual(
            set(rule_cases([override], catalog)), {"fixture-glm", "fixture-kimi"}
        )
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
        key = "fixture-legacy"
        catalog = {key, "fixture-env"}
        git.return_value.returncode = 0
        git.return_value.stdout = (
            f'flag = EnvBoolWithAlias(True, deprecated_name="{flag}")'.encode()
        )
        rules = rule_cases([ENVIRON], catalog, base_ref="parent")
        git.assert_called_once_with(
            ppu_recipe.REPO_ROOT, "show", "--end-of-options", f"parent:{ENVIRON}"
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
        base = _load_yaml(ppu_recipe.REPO_ROOT / self.recipe)
        base["presets"]["tp8"]["env"]["SGLANG_OPT_FLASHMLA_SPARSE_PREFILL"] = "1"
        rules = self._compare_recipe(base)
        self.assertEqual(list(rules), [self.tp8])
        self.assertIn("tp8", rules[self.tp8])
        base["presets"]["dp_ep_low_latency"]["args"][-1] = "4"
        self.assertEqual(set(self._compare_recipe(base)), {self.tp8, self.dp})

    def test_recipe_refs_match_git_paths_and_share_one_baseline(self):
        base = _load_yaml(ppu_recipe.REPO_ROOT / self.recipe)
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
        base = _load_yaml(ppu_recipe.REPO_ROOT / self.recipe)
        base["presets"]["dp_ep_low_latency"]["env"].clear()
        with patch(
            "pr_model_sanity_rules.deprecated_names",
            return_value={"SGLANG_OPT_FLASHMLA_SPARSE_PREFILL"},
        ):
            self.assertEqual(list(self._compare_recipe(base)), [self.dp])

    def test_shared_variant_and_disabled_features(self):
        base = _load_yaml(ppu_recipe.REPO_ROOT / self.recipe)
        base["features"]["deepep"]["env"]["NCCL_CUMEM_ENABLE"] = "0"
        self.assertEqual(list(self._compare_recipe(base)), [self.baseline])
        base["variants"]["default"]["extra_env"]["DG_USE_MOE_DYNAMIC_TILE"] = "0"
        self.assertEqual(set(self._compare_recipe(base)), {self.baseline, self.tp8})

    def test_unused_preset_and_notes_do_not_select_sanity(self):
        base = _load_yaml(ppu_recipe.REPO_ROOT / self.recipe)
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
        base = _load_yaml(ppu_recipe.REPO_ROOT / self.recipe)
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
            ppu_recipe.REPO_ROOT, "show", "--end-of-options", f"HEAD^1:{self.recipe}"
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
        policy = "test/ppu/policy/models/fixture-baseline.yaml"
        changed = [policy, ENVIRON]
        key = "fixture-legacy"
        catalog = {key, "fixture-env", "fixture-baseline"}
        rules = rule_cases(changed, catalog)
        self.assertEqual(next(iter(rules)), key)
        self.assertIn("deprecated", rules[key])
        self.assertNotIn("fixture-env", rules)
        self.assertNotIn(key, rule_cases([policy], catalog))
