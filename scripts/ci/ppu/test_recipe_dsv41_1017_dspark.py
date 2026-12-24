# SPDX-License-Identifier: Apache-2.0
"""CPU-only contracts for the DeepSeek-V4.1-Flash-1017 long-context presets."""

import shlex
import sys
import unittest
from pathlib import Path

RUNNER_DIR = Path(__file__).resolve().parent
if str(RUNNER_DIR) not in sys.path:
    sys.path.insert(0, str(RUNNER_DIR))

import ppu_recipe as recipes  # noqa: E402
from test_recipe_ci import _sample_sglang_parser  # noqa: E402

RECIPE = (
    recipes.REPO_ROOT / "test/ppu/recipes/deepseek-ai/DeepSeek-V4.1-Flash-1017.yaml"
)
POLICY = recipes.REPO_ROOT / "test/ppu/policy/models/deepseek-v4.1-flash-1017.yaml"
HARDWARE = "zhenwu_m890"
PRESETS = {4: "tp4_dspark_longctx", 8: "tp8_dspark_longctx"}
BASE_ENV = {"DG_USE_MOE_DYNAMIC_TILE": "1", "HGGC_EMBEDDED_COPY_THRESHOLD": "0x10000"}
BASE_FLAGS = shlex.split(
    """
    --tp-size 8
    --attention-backend dsv4
    --page-size 256
    --mem-fraction-static 0.8
    --chunked-prefill-size 10240
    --cuda-graph-max-bs-decode 64
    --disable-prefill-cuda-graph
    --reasoning-parser deepseek-v4
    --disable-custom-all-reduce
    --disable-shared-experts-fusion
    --trust-remote-code
    --engram-config '{"lookup":"all_reduce"}'
    --enable-metrics
    """
)
LONGCTX_ONLY_FLAGS = {
    "--swa-prefix-tails",
    "--enable-decoder-swa-bounded-replay",
    "--prefill-decode-interval",
    "--enable-cache-report",
}

# Frozen serving.effective_args from dsv41-1017-tp4-c4-official-r2.json.
PHASE1_TP4_C4_ARGV = shlex.split(
    """
    --model-path /agentx/model
    --tokenizer-path /agentx/model
    --served-model-name deepseek-ai/DeepSeek-V4.1-Flash
    --host 127.0.0.1
    --port 18081
    --enable-metrics
    --tp-size 4
    --ep-size 1
    --dp-size 1
    --context-length 1048576
    --attention-backend dsv4
    --page-size 256
    --kv-cache-dtype fp8_e4m3
    --enable-deepseek-v4-fp4-indexer
    --mem-fraction-static 0.85
    --chunked-prefill-size 4096
    --max-running-requests 8
    --cuda-graph-max-bs-decode 64
    --disable-prefill-cuda-graph
    --disable-custom-all-reduce
    --disable-shared-experts-fusion
    --engram-config '{"placement":"cpu","replication":"per_node"}'
    --speculative-algorithm DSPARK
    --speculative-attention-mode decode
    --speculative-dspark-block-size 5
    --reasoning-parser auto
    --tool-call-parser auto
    --trust-remote-code
    --enable-cache-report
    --json-model-override-args '{"vision_n_layers":0}'
    --watchdog-timeout 3600
    --dist-timeout 3600
    --swa-prefix-tails 1024
    --enable-decoder-swa-bounded-replay
    --prefill-decode-interval 16
    """
)
# Only these two values vary across the four official receipts.
PHASE1_RECEIPTS = (
    (4, 4, "8", "dsv41-1017-tp4-c4-official-r2.json"),
    (4, 8, "16", "dsv41-1017-tp4-c8-official-r5.json"),
    (8, 4, "8", "dsv41-1017-tp8-c4-official-r1-r2.json"),
    (8, 8, "16", "dsv41-1017-tp8-c8-official-r1.json"),
)
RUNNER_ARGS = shlex.split(
    """
    --model-path /agentx/model
    --tokenizer-path /agentx/model
    --served-model-name deepseek-ai/DeepSeek-V4.1-Flash
    --host 127.0.0.1
    --port 18081
    """
)
REQUEST_CAP = "--max-running-requests"


class RecipeDSV411017DSparkTest(unittest.TestCase):
    def flag_map(self, argv):
        entries = recipes._parse_flag_entries(argv)
        flags = {flag: value for flag, value, _ in entries}
        self.assertEqual(len(flags), len(entries), f"Duplicate flags in {argv!r}")
        return flags

    def assert_no_longctx(self, config):
        self.assertNotIn("dspark_longctx", config["enabled_features"])
        self.assertTrue(LONGCTX_ONLY_FLAGS.isdisjoint(config["flags"]))

    def test_default_and_sanity_policy_zero_drift(self):
        for tier in (None, "fast_sanity", "model_sanity"):
            with self.subTest(tier=tier):
                policy = {"policy_path": POLICY, "tier": tier} if tier else {}
                config = recipes.resolve_recipe(RECIPE, **policy)
                extra_flags = (
                    ["--load-format", "dummy"] if tier == "fast_sanity" else []
                )
                self.assertEqual(config["flags"], BASE_FLAGS + extra_flags)
                self.assertEqual(config["server_env"], BASE_ENV)
                self.assertEqual(config["enabled_features"], ["embedded_copy"])
                self.assertEqual(config["ppu_count"], 8)
                self.assertEqual(config["hardware"], HARDWARE)
                self.assertEqual(config["variant"], "default")
                self.assertIsNone(config["preset"])
                self.assert_no_longctx(config)

    def test_e2e_perf_policy_keeps_pd_roles(self):
        config = recipes.resolve_recipe(RECIPE, policy_path=POLICY, tier="e2e_perf")
        self.assertEqual(config["ppu_count"], 32)
        roles = config["pd_config"]["roles"]
        self.assertEqual(set(roles), {"prefill-0", "prefill-1", "decode"})
        for name, role in roles.items():
            with self.subTest(role=name):
                kind = "decode" if name == "decode" else "prefill"
                nodes, mem_fraction = (2, "0.7") if kind == "decode" else (1, "0.85")
                resolved = role["resolved"]
                flags = self.flag_map(resolved["flags"])
                self.assertEqual(role["preset"], f"pd_{kind}")
                self.assertEqual(resolved["ppu_count"], nodes * 8)
                self.assertEqual(
                    resolved["topology"],
                    {
                        "kind": "pd_disagg",
                        "nodes": nodes,
                        "devices_per_node": 8,
                        "role": kind,
                    },
                )
                self.assertEqual(flags["--disaggregation-mode"], kind)
                self.assertEqual(flags["--mem-fraction-static"], mem_fraction)
                self.assertEqual(resolved["enabled_features"], ["pd_serving"])
                self.assert_no_longctx(resolved)

    def test_catalog_and_parser_validation(self):
        doc = recipes._load_yaml(RECIPE)
        catalog = recipes.iter_recipe_catalog_entries(RECIPE, doc)
        self.assertCountEqual(
            [(row["variant"], row["hardware"], row["preset"]) for row in catalog],
            [
                ("default", HARDWARE, preset)
                for preset in (None, "pd_prefill", "pd_decode", *PRESETS.values())
            ],
        )
        parser = _sample_sglang_parser()
        # PD prefill also uses this existing flag, outside the shared sample parser.
        parser.add_argument("--enable-w4a4-mxfp4-megamoe", action="store_true")
        result = recipes.validate_paths(
            [RECIPE], sglang_parser_mode="required", parser=parser
        )
        self.assertEqual(result["validated_files"], [str(RECIPE)])
        self.assertTrue(result["parser_checked"])
        self.assertEqual(result["checked_combinations"], 5)
        self.assertGreaterEqual(result["checked_flag_sets"], 5)

    def test_longctx_topology_and_env_hygiene(self):
        raw = RECIPE.read_text(encoding="utf-8")
        strings = {
            value for _, value in recipes._walk_strings(recipes._load_yaml(RECIPE))
        }
        forbidden = (
            "SGLANG_SIMULATE_ACC_",
            "SGLANG_DEFAULT_THINKING",
            "SGLANG_DSV41_REASONING_EFFORT",
        )
        for name in forbidden:
            self.assertNotIn(name, raw)
            self.assertFalse(any(value.startswith(name) for value in strings))
        self.assertTrue(recipes.FORBIDDEN_RECIPE_FLAGS.isdisjoint(strings))

        for tp, preset in PRESETS.items():
            with self.subTest(preset=preset):
                config = recipes.resolve_recipe(RECIPE, preset=preset)
                self.assertEqual(config["hardware"], HARDWARE)
                self.assertEqual(config["ppu_count"], tp)
                self.assertEqual(
                    config["topology"],
                    {"kind": "single_node", "nodes": 1, "devices_per_node": tp},
                )
                self.assertEqual(
                    config["enabled_features"], ["embedded_copy", "dspark_longctx"]
                )
                self.assertEqual(config["server_env"], BASE_ENV)

    def test_flag_map_parity_with_official_receipts(self):
        self.assertEqual(len(PHASE1_TP4_C4_ARGV), 62)
        for tp, concurrency, cap, receipt in PHASE1_RECEIPTS:
            with self.subTest(receipt=receipt):
                expected = self.flag_map(PHASE1_TP4_C4_ARGV)
                expected.update({"--tp-size": str(tp), REQUEST_CAP: cap})
                config = recipes.resolve_recipe(RECIPE, preset=PRESETS[tp])
                argv = config["flags"] + RUNNER_ARGS
                self.assertEqual(len(argv), 62)
                actual = self.flag_map(argv)
                self.assertEqual(actual.keys(), expected.keys())
                differences = {
                    flag: (actual[flag], expected[flag])
                    for flag in actual
                    if actual[flag] != expected[flag]
                }
                if concurrency == 4:
                    self.assertEqual(differences, {REQUEST_CAP: ("16", "8")})
                    # Model the Wave-2 compiler's single override on the argv.
                    argv[argv.index(REQUEST_CAP) + 1] = "8"
                    self.assertEqual(self.flag_map(argv), expected)
                else:
                    self.assertEqual(differences, {})

    def test_flag_map_diff_from_default_tp8(self):
        before = self.flag_map(recipes.resolve_recipe(RECIPE)["flags"])
        for tp, preset in PRESETS.items():
            with self.subTest(preset=preset):
                after = self.flag_map(
                    recipes.resolve_recipe(RECIPE, preset=preset)["flags"]
                )
                self.assertEqual(before.keys() - after.keys(), set())
                self.assertEqual(
                    after.keys() - before.keys(),
                    LONGCTX_ONLY_FLAGS
                    | {
                        "--ep-size",
                        "--dp-size",
                        "--context-length",
                        "--kv-cache-dtype",
                        "--enable-deepseek-v4-fp4-indexer",
                        REQUEST_CAP,
                        "--speculative-algorithm",
                        "--speculative-attention-mode",
                        "--speculative-dspark-block-size",
                        "--tool-call-parser",
                        "--json-model-override-args",
                        "--watchdog-timeout",
                        "--dist-timeout",
                    },
                )
                expected = {
                    "--mem-fraction-static": ("0.8", "0.85"),
                    "--chunked-prefill-size": ("10240", "4096"),
                    "--reasoning-parser": ("deepseek-v4", "auto"),
                    "--engram-config": (
                        '{"lookup":"all_reduce"}',
                        '{"placement":"cpu","replication":"per_node"}',
                    ),
                }
                if tp == 4:
                    expected["--tp-size"] = ("8", "4")
                self.assertEqual(
                    {
                        flag: (before[flag], after[flag])
                        for flag in before.keys() & after.keys()
                        if before[flag] != after[flag]
                    },
                    expected,
                )


if __name__ == "__main__":
    unittest.main()
