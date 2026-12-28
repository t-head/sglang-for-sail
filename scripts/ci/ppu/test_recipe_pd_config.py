# SPDX-License-Identifier: Apache-2.0
"""CPU-only contracts for standard and configurable native PD performance policies."""

import copy
import hashlib
import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import ppu_recipe as recipes
import recipe_select as selector
import yaml
from recipe_performance import (
    CHAT_BENCH_ENGINE,
    performance_metric_specs,
    performance_workload_fields,
)

RECIPE = (
    recipes.REPO_ROOT / "test/ppu/recipes/deepseek-ai/DeepSeek-V4.1-Flash-1017.yaml"
)
POLICY = recipes.REPO_ROOT / "test/ppu/policy/models/deepseek-v4.1-flash-1017.yaml"
GOLDEN = (
    recipes.REPO_ROOT
    / "test/ppu/golden/performance_deepseek_v41_flash_1017_mxfp4_890p.json"
)
MODEL = "deepseek-v4.1-flash-1017"

FIXTURE_STAGE = "bench-fixture"
FIXTURE_STAGES = f"""stages:
  - id: {FIXTURE_STAGE}
    kind: bench
    engine: {CHAT_BENCH_ENGINE}
    input:
      input_length: 102400
      output_length: 1024
      range_ratio: 1.0
      prefix_length: 99328
    concurrencies: [128]
    request_count: 1280
    warmup_count: 32
    seed: 42
    ignore_eos: true
    cache: enabled
    timeout_s: 1800
    repeats: 1
"""

INVALID_LENGTHS = "invalid performance lengths, prefix or generation mode"
INVALID_WORKLOAD_VALUES = (
    (("input", "input_length"), (0, 1048577, "102400", True), INVALID_LENGTHS),
    (("input", "output_length"), (0, 1024.0, float("nan")), INVALID_LENGTHS),
    (("input", "prefix_length"), (0, 102401), INVALID_LENGTHS),
    (("input", "input_length"), (99360,), r"prefix_length \+ 32 < input_length"),
    (("input", "range_ratio"), (0.5, True, float("nan")), INVALID_LENGTHS),
    (
        ("concurrencies",),
        ([], [128, 128], [True], [128.0], [0], [4097]),
        "invalid performance concurrency list",
    ),
    (
        ("request_count",),
        (127,),
        "performance requests must cover maximum concurrency",
    ),
    (("request_count",), (100001, True), "invalid performance request_count"),
    (("warmup_count",), (0, 100001, True), "invalid performance warmup_count"),
    (("seed",), (-1, 4294967296, True, 42.0), "invalid performance seed"),
    (("ignore_eos",), (False, "true"), INVALID_LENGTHS),
)


def replace(doc, path, value):
    for key in path[:-1]:
        doc = doc[key]
    doc[path[-1]] = value


def performance_fixture_policy():
    policy = recipes._load_yaml(POLICY)
    policy["tiers"]["e2e_perf"].update(yaml.safe_load(FIXTURE_STAGES))
    return policy


def performance_fixture_golden():
    stage = yaml.safe_load(FIXTURE_STAGES)["stages"][0]
    return {
        "schema_version": 2,
        "model": "deepseek_v41_flash_1017_mxfp4",
        "chip": "890p",
        "performance": {
            FIXTURE_STAGE: {
                "workload": {
                    key: stage[key]
                    for key in performance_workload_fields(stage["engine"])
                },
                "metrics": {
                    "output_throughput": {
                        "value": 4000,
                        "direction": "higher",
                        "unit": "tok/s",
                        "tolerance_pct": 15,
                    },
                    "output_throughput_per_ppu": {
                        "value": 500,
                        "direction": "higher",
                        "unit": "tok/s/PPU",
                        "tolerance_pct": 15,
                    },
                    "ttft_mean_ms": {"value": 1000, "direction": "lower", "unit": "ms"},
                    "tpot_mean_ms": {"value": 20, "direction": "lower", "unit": "ms"},
                },
            },
        },
    }


class RecipePDConfigTest(unittest.TestCase):
    def resolve(self, policy=None, recipe=None, golden=None, **kwargs):
        load = recipes._load_yaml
        read = Path.read_text

        def patched(path):
            if path == POLICY and policy is not None:
                return copy.deepcopy(policy)
            if path == RECIPE and recipe is not None:
                return copy.deepcopy(recipe)
            return load(path)

        def patched_read(path, *args, **options):
            if path == GOLDEN and golden is not None:
                return json.dumps(golden)
            return read(path, *args, **options)

        with (
            patch.object(recipes, "_load_yaml", side_effect=patched),
            patch.object(Path, "read_text", patched_read),
        ):
            return recipes.resolve_recipe(
                RECIPE, policy_path=POLICY, tier="e2e_perf", **kwargs
            )

    def resolve_fixture(self, policy=None, golden=None, **kwargs):
        return self.resolve(
            policy=performance_fixture_policy() if policy is None else policy,
            golden=performance_fixture_golden() if golden is None else golden,
            **kwargs,
        )

    def test_canonical_workload_and_golden(self):
        config = self.resolve()
        self.assertEqual(
            recipes.golden_path_for(config),
            (str(GOLDEN.relative_to(recipes.REPO_ROOT)), "890p"),
        )
        stages = recipes._load_yaml(POLICY)["tiers"]["e2e_perf"]["stages"]
        golden = json.loads(GOLDEN.read_text())
        self.assertEqual(config["stages"], stages)
        self.assertEqual(config["golden"], golden)
        self.assertEqual(
            {
                stage["id"]: {
                    key: stage[key]
                    for key in performance_workload_fields(stage["engine"])
                }
                for stage in stages
            },
            {
                stage_id: ref["workload"]
                for stage_id, ref in golden["performance"].items()
            },
        )

    def test_canonical_colocated_1p1d(self):
        config = self.resolve()
        self.assertEqual(
            (config["nodes"], config["devices_per_node"], config["ppu_count"]),
            (1, 8, 8),
        )
        self.assertEqual(
            config["topology"], {"kind": "pd_disagg", "nodes": 1, "devices_per_node": 8}
        )
        pd = config["pd_config"]
        self.assertEqual(pd["router"]["port"], 8080)
        self.assertEqual(set(pd["roles"]), {"prefill", "decode"})
        for name, devices, port, cache in (
            ("prefill", [0, 1, 2, 3], 2000, "enabled"),
            ("decode", [4, 5, 6, 7], 2256, "disabled"),
        ):
            with self.subTest(role=name):
                role = pd["roles"][name]
                self.assertEqual(role["kind"], name)
                self.assertEqual(role["preset"], f"pd_{name}")
                self.assertEqual(
                    role["placements"], [{"node": "pd-0", "devices": devices}]
                )
                self.assertEqual(role["port"], port)
                ordinary = recipes.resolve_recipe(
                    RECIPE,
                    preset=role["preset"],
                    cache=cache,
                    port=port,
                    host="0.0.0.0",
                )
                self.assertEqual(role["resolved"], ordinary)
                self.assertEqual((ordinary["tp_size"], ordinary["ppu_count"]), (4, 4))
                self.assertEqual(ordinary["launched_gpu_ids"], [0, 1, 2, 3])
                flags = ordinary["flags"]
                self.assertIn("--enable-metrics", flags)
                self.assertEqual("--disable-radix-cache" in flags, cache == "disabled")
                if name == "prefill":
                    self.assertIn("--enable-hierarchical-cache", flags)
                    expected_flags = {
                        "--attn-cp-size": "4",
                        "--chunked-prefill-size": "39936",
                        "--max-prefill-tokens": "19968",
                        "--max-total-tokens": "8663296",
                        "--mem-fraction-static": "0.70",
                        "--page-size": "64",
                    }
                else:
                    self.assertNotIn("--disaggregation-bootstrap-port", flags)
                    self.assertNotIn("--dp-size", flags)
                    expected_flags = {
                        "--attn-dp-size": "4",
                        "--ep-size": "4",
                        "--moe-a2a-backend": "megamoe",
                        "--mem-fraction-static": "0.80",
                        "--chunked-prefill-size": "4096",
                        "--max-running-requests": "256",
                        "--cuda-graph-max-bs-decode": "32",
                    }
                for flag, value in expected_flags.items():
                    self.assertIn(flag, flags)
                    self.assertEqual(flags[flags.index(flag) + 1], value, flag)
        for key in (
            "model_id",
            "hf_model_id",
            "assets",
            "variant",
            "hardware",
            "golden_model_key",
            "resolved_model",
            "resolved_tokenizer",
        ):
            self.assertIn(key, config)
        self.assertEqual(selector.cluster_topology(POLICY, "e2e_perf"), (1, 8))
        self.assertEqual(
            selector.select("e2e_perf", MODEL, topology="single_node"),
            {"include": [{"model": MODEL, "ppu_count": 8}]},
        )
        self.assertEqual(
            selector.select("e2e_perf", MODEL, topology="multi_node"), {"include": []}
        )

    def test_pd_role_cache_contract(self):
        policy = recipes._load_yaml(POLICY)
        for kind, cache in (("prefill", "disabled"), ("decode", "invalid")):
            mutated = copy.deepcopy(policy)
            mutated["tiers"]["e2e_perf"]["pd"]["roles"][kind]["cache"] = cache
            with (
                self.subTest(kind=kind, cache=cache),
                self.assertRaisesRegex(ValueError, "enabled prefill cache"),
            ):
                self.resolve(policy=mutated)

        # Decode is explicitly disabled in production; omission still enables cache.
        policy["tiers"]["e2e_perf"]["pd"]["roles"]["decode"].pop("cache")
        config = self.resolve(policy=policy)
        self.assertNotIn(
            "--disable-radix-cache",
            config["pd_config"]["roles"]["decode"]["resolved"]["flags"],
        )
        self.assertNotEqual(config["config_digest"], self.resolve()["config_digest"])

    def test_baseline_sanity_unchanged(self):
        current = recipes._load_yaml(RECIPE)
        original = copy.deepcopy(current)
        original.pop("features")
        original.pop("presets")
        original["ppu"].pop("default_features")
        original["model"]["base_env"]["HGGC_EMBEDDED_COPY_THRESHOLD"] = "0x10000"
        for tier in ("fast_sanity", "model_sanity"):
            with self.subTest(tier=tier):
                baseline = recipes._resolve_recipe_from_doc(
                    original,
                    recipe_label=str(RECIPE),
                    policy=recipes._load_yaml(POLICY),
                    tier=tier,
                )
                actual = recipes.resolve_recipe(RECIPE, policy_path=POLICY, tier=tier)
                for key in (
                    "argv",
                    "flags",
                    "server_env",
                    "config_digest",
                    "ppu_count",
                    "topology",
                ):
                    self.assertEqual(actual[key], baseline[key])
                self.assertEqual(
                    selector.select(tier, MODEL),
                    {"include": [{"model": MODEL, "ppu_count": 8}]},
                )

    def test_performance_errors_do_not_block_sanity_selection(self):
        policy = recipes._load_yaml(POLICY)
        policy["tiers"]["e2e_perf"]["pd"]["router"]["args"] = ["invalid"]
        load = recipes._load_yaml
        with patch.object(
            recipes,
            "_load_yaml",
            side_effect=lambda path: (
                copy.deepcopy(policy) if path == POLICY else load(path)
            ),
        ):
            for tier in ("fast_sanity", "model_sanity"):
                self.assertEqual(
                    recipes.resolve_recipe(RECIPE, policy_path=POLICY, tier=tier)[
                        "ppu_count"
                    ],
                    8,
                )
                self.assertEqual(
                    selector.select(tier, MODEL),
                    {"include": [{"model": MODEL, "ppu_count": 8}]},
                )
            with self.assertRaises(ValueError):
                recipes.validate_paths([POLICY], sglang_parser_mode="skip")
            with self.assertRaises(ValueError):
                self.resolve(policy=policy)

    def test_invalid_allocation_and_workload(self):
        pd = ("tiers", "e2e_perf", "pd")
        role = pd + ("roles", "decode")
        stage = ("tiers", "e2e_perf", "stages", 0)
        cases = [
            (pd + ("args",), ["--arbitrary"]),
            (role + ("preset",), "prefill"),
            (role + ("port",), 65536),
            (role + ("port",), True),
            (pd + ("router", "args"), ["--policy", "random"]),
            (pd + ("router", "policy"), "http://example.com"),
            (pd + ("network", "rdma"), "true"),
            (pd + ("request_timeout_s",), 0),
            (stage + ("kind",), "evalscope"),
            (stage + ("cache",), "disabled"),
            (stage + ("timeout_s",), 0),
            (stage + ("repeats",), True),
            (("recipe",), "../outside.yaml"),
        ]
        for path, value in cases:
            with self.subTest(path=path, value=value):
                policy = performance_fixture_policy()
                replace(policy, path, value)
                with self.assertRaises(ValueError):
                    self.resolve_fixture(policy=policy)
        for kwargs in (
            {"dummy_weights": True},
            {"layer_override": 1},
            {"cache": "disabled"},
            {"preset": "pd_prefill"},
            {"hardware": "zhenwu_810e"},
            {"variant": "other"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.resolve(**kwargs)
        with self.assertRaises(ValueError):
            recipes.resolve_recipe(RECIPE, tier="e2e_perf")

    def test_budget_and_repeats_do_not_change_workload_identity(self):
        for key, value in (("timeout_s", 1801), ("repeats", 2)):
            policy = performance_fixture_policy()
            policy["tiers"]["e2e_perf"]["stages"][0][key] = value
            with self.subTest(key=key):
                resolved = self.resolve_fixture(policy=policy)
                self.assertEqual(resolved["stages"][0][key], value)
                self.assertEqual(resolved["golden"], performance_fixture_golden())

    def test_workload_changes_require_matching_golden(self):
        for path, value in (
            (("request_count",), 1281),
            (("seed",), 43),
            (("input", "input_length"), 102401),
            (("input", "output_length"), 1025),
            (("input", "prefix_length"), 99072),
            (("warmup_count",), 33),
            (("concurrencies",), [1, 128, 256]),
        ):
            policy = performance_fixture_policy()
            stage = policy["tiers"]["e2e_perf"]["stages"][0]
            replace(stage, path, value)
            golden = performance_fixture_golden()
            replace(golden["performance"][stage["id"]]["workload"], path, value)
            with self.subTest(path=path):
                with self.assertRaisesRegex(ValueError, "Golden workload mismatch"):
                    self.resolve_fixture(policy=policy)
                self.assertEqual(
                    self.resolve(policy=policy, golden=golden)["stages"],
                    policy["tiers"]["e2e_perf"]["stages"],
                )

    def test_chat_and_generate_engines_require_separate_goldens(self):
        policy = performance_fixture_policy()
        stage = policy["tiers"]["e2e_perf"]["stages"][0]
        golden = performance_fixture_golden()
        workload = golden["performance"][stage["id"]]["workload"]
        for engine, other_engine in (
            (CHAT_BENCH_ENGINE, "sglang_bench"),
            ("sglang_bench", CHAT_BENCH_ENGINE),
        ):
            with self.subTest(engine=engine, other_engine=other_engine):
                stage["engine"] = workload["engine"] = engine
                self.assertEqual(
                    self.resolve(policy=policy, golden=golden)["stages"],
                    policy["tiers"]["e2e_perf"]["stages"],
                )
                # Reject an otherwise identical Golden from the other engine.
                workload["engine"] = other_engine
                with self.assertRaisesRegex(ValueError, "Golden workload mismatch"):
                    self.resolve(policy=policy, golden=golden)

    def test_attention_dp_derived_ports_collide_with_colocated_router(self):
        for port in (2256 + 13, 2256 + 233, 2256 + 234):
            with self.subTest(port=port):
                policy = recipes._load_yaml(POLICY)
                policy["tiers"]["e2e_perf"]["pd"]["router"]["port"] = port
                with self.assertRaisesRegex(
                    ValueError, "router or metrics port collision"
                ):
                    self.resolve(policy=policy)

    def test_chat_prefix_checks_effective_prefill_page_size(self):
        policy = performance_fixture_policy()
        stage = policy["tiers"]["e2e_perf"]["stages"][0]
        stage["input"]["prefix_length"] -= 64
        with self.assertRaisesRegex(ValueError, "multiple of 256"):
            self.resolve_fixture(policy=policy)

    def test_chat_prefix_requires_page_alignment_and_template_headroom(self):
        policy = performance_fixture_policy()
        stage = policy["tiers"]["e2e_perf"]["stages"][0]
        golden = performance_fixture_golden()
        workload = golden["performance"][stage["id"]]["workload"]
        prefix = stage["input"]["prefix_length"]
        for prefix_length, input_length, error in (
            (prefix, prefix + 33, None),
            (prefix, prefix + 32, r"prefix_length \+ 32 < input_length"),
            (prefix, prefix + 31, r"prefix_length \+ 32 < input_length"),
            (prefix - 1, prefix + 33, "multiple of 256"),
        ):
            with self.subTest(prefix_length=prefix_length, input_length=input_length):
                for target in (stage, workload):
                    target["input"].update(
                        prefix_length=prefix_length, input_length=input_length
                    )
                stage["engine"] = workload["engine"] = CHAT_BENCH_ENGINE
                if error:
                    with self.assertRaisesRegex(ValueError, error):
                        self.resolve(policy=policy, golden=golden)
                else:
                    self.resolve(policy=policy, golden=golden)
                stage["engine"] = workload["engine"] = "sglang_bench"
                self.resolve(policy=policy, golden=golden)

    def test_strict_workload_bounds_even_with_matching_golden(self):
        original = performance_fixture_policy()
        baseline = performance_fixture_golden()
        for path, values, error in INVALID_WORKLOAD_VALUES:
            for value in values:
                policy, golden = copy.deepcopy((original, baseline))
                stage = policy["tiers"]["e2e_perf"]["stages"][0]
                replace(stage, path, value)
                replace(golden["performance"][stage["id"]]["workload"], path, value)
                with (
                    self.subTest(path=path, value=value),
                    self.assertRaisesRegex(ValueError, error),
                ):
                    self.resolve(policy=policy, golden=golden)
        for key, value in (
            ("timeout_s", True),
            ("timeout_s", 1800.0),
            ("repeats", 0),
            ("repeats", 11),
        ):
            policy = copy.deepcopy(original)
            policy["tiers"]["e2e_perf"]["stages"][0][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                self.resolve_fixture(policy=policy)

    def test_configured_sample_limit(self):
        policy = performance_fixture_policy()
        stages = policy["tiers"]["e2e_perf"]["stages"]
        stage = stages[0]
        golden = performance_fixture_golden()
        reference = golden["performance"][FIXTURE_STAGE]
        stages.append({**copy.deepcopy(stage), "id": "bench-extra", "repeats": 2})
        golden["performance"]["bench-extra"] = copy.deepcopy(reference)
        stage.update(concurrencies=[1, 2, 4, 8, 128], repeats=6)
        reference["workload"]["concurrencies"] = stage["concurrencies"]
        self.resolve(policy=policy, golden=golden)
        stages[1]["repeats"] = 3
        with self.assertRaisesRegex(ValueError, "must not exceed 32"):
            self.resolve(policy=policy, golden=golden)

    def test_required_golden_and_safe_path(self):
        policy = performance_fixture_policy()
        baseline = performance_fixture_golden()
        workload = ("performance", FIXTURE_STAGE, "workload")
        metrics = ("performance", FIXTURE_STAGE, "metrics", "ttft_mean_ms")
        cases = [
            (None, None),
            (("model",), "wrong"),
            (("chip",), "810e"),
            (("schema_version",), True),
            (("performance",), {}),
            (workload, {}),
            (workload + ("timeout_s",), 1800),
            (workload + ("input", "range_ratio"), True),
            (metrics + ("value",), float("inf")),
            (metrics + ("direction",), "higher"),
            (metrics + ("unit",), "tok/s"),
            (metrics + ("tolerance_pct",), 100),
            (metrics + ("max_value",), True),
            (metrics + ("max_value",), float("inf")),
            (metrics + ("max_value",), 0),
            (metrics + ("value",), True),
        ]
        read = Path.read_text
        for path, value in cases:
            golden = copy.deepcopy(baseline)
            if path is not None:
                replace(golden, path, value)

            def patched(file, *args, **kwargs):
                if file == GOLDEN:
                    if path is None:
                        raise FileNotFoundError(str(file))
                    return json.dumps(golden)
                return read(file, *args, **kwargs)

            with (
                self.subTest(path=path),
                patch.object(Path, "read_text", patched),
                self.assertRaises(ValueError),
            ):
                self.resolve(policy=policy)
        recipe = recipes._load_yaml(RECIPE)
        recipe["ppu"]["golden_model_key"] = "../escape"
        with self.assertRaises(ValueError):
            self.resolve(recipe=recipe)

    def test_digest_covers_roles_timeouts_and_golden(self):
        resolved = self.resolve_fixture()
        original = resolved.pop("config_digest")
        self.assertEqual(
            original,
            hashlib.sha256(
                json.dumps(resolved, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
        )
        for path, value in [
            (("pd", "roles", "decode", "nccl_port"), 2277),
            (("pd", "ready_timeout_s"), 3601),
            (("pd", "request_timeout_s"), 3601),
        ]:
            policy = performance_fixture_policy()
            replace(policy["tiers"]["e2e_perf"], path, value)
            self.assertNotEqual(
                self.resolve_fixture(policy=policy)["config_digest"], original
            )
        self.assertEqual(self.resolve_fixture()["config_digest"], original)
        golden = performance_fixture_golden()
        golden["performance"][FIXTURE_STAGE]["metrics"]["ttft_mean_ms"]["max_value"] = (
            2900
        )
        self.assertNotEqual(
            self.resolve_fixture(golden=golden)["config_digest"], original
        )
        with tempfile.TemporaryDirectory() as temp:
            assets = Path(temp) / "assets.yaml"
            assets.write_text("deepseek-v4.1-flash-1017-mxfp4: /models/deepseek1017\n")
            config = self.resolve_fixture(assets_map_path=assets)
            self.assertEqual(config["resolved_model"], "/models/deepseek1017")
            for role in config["pd_config"]["roles"].values():
                self.assertEqual(
                    role["resolved"]["resolved_model"], config["resolved_model"]
                )
                self.assertEqual(
                    role["resolved"]["resolved_tokenizer"], config["resolved_tokenizer"]
                )
            self.assertNotEqual(config["config_digest"], original)

    def test_selector_isolates_selected_errors_and_hardware(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "models").mkdir()
            valid = recipes._load_yaml(POLICY)
            invalid = copy.deepcopy(valid)
            invalid["tiers"]["e2e_perf"]["pd"]["router"]["args"] = ["secret-diagnostic"]
            unrelated = copy.deepcopy(valid)
            unrelated["tiers"].pop("e2e_perf")
            unrelated["tiers"]["fast_sanity"] = "invalid-unrelated-tier"
            for name, doc in (
                ("valid", valid),
                ("invalid", invalid),
                ("unrelated", unrelated),
            ):
                (root / "models" / f"{name}.yaml").write_text(yaml.safe_dump(doc))
            with patch.object(selector, "DEFAULT_POLICY_ROOT", root):
                expected = {
                    "include": [
                        {"model": "invalid", "validation_error": True},
                        {"model": "valid", "ppu_count": 8},
                    ]
                }
                self.assertEqual(selector.select("e2e_perf"), expected)
                self.assertEqual(
                    selector.select(
                        "e2e_perf", "invalid,valid", hardware="zhenwu_m890"
                    ),
                    expected,
                )
                self.assertNotIn("secret-diagnostic", json.dumps(expected))
                self.assertEqual(
                    selector.select(
                        "e2e_perf", hardware="zhenwu_810e", topology="single_node"
                    ),
                    {"include": []},
                )
                with self.assertRaises(ValueError):
                    selector.select("e2e_perf", "valid", hardware="zhenwu_810e")
                with self.assertRaises(ValueError):
                    selector.select("e2e_perf", "unrelated")
                (root / "models/invalid.yaml").write_text("tiers: [broken")
                self.assertEqual(
                    selector.select("e2e_perf", "invalid"),
                    {"include": [{"model": "invalid", "validation_error": True}]},
                )
                for tiers in (None, [], "invalid"):
                    malformed = {**valid, "tiers": tiers}
                    (root / "models/invalid.yaml").write_text(yaml.safe_dump(malformed))
                    self.assertEqual(
                        selector.select("e2e_perf", "invalid,valid"), expected
                    )
                (root / "models/invalid.yaml").write_text(yaml.safe_dump(valid))
                recipe = recipes._load_yaml(RECIPE)
                recipe["variants"]["default"] = None
                load = recipes._load_yaml
                with patch.object(
                    recipes,
                    "_load_yaml",
                    side_effect=lambda path: (
                        copy.deepcopy(recipe) if path == RECIPE else load(path)
                    ),
                ):
                    self.assertEqual(
                        selector.select("e2e_perf", "invalid"),
                        {"include": [{"model": "invalid", "validation_error": True}]},
                    )
        valid["tiers"]["fast_sanity"] = "invalid-unrelated-tier"
        self.assertEqual(self.resolve(policy=valid)["ppu_count"], 8)


GENERIC_RECIPE = recipes.REPO_ROOT / "test/ppu/recipes/generic/Scoped-PD.yaml"
GENERIC_POLICY = recipes.REPO_ROOT / "test/ppu/policy/models/generic-scoped-pd.yaml"
GENERIC_GOLDEN = (
    recipes.REPO_ROOT / "test/ppu/golden/performance_generic_scoped_pd_890p.json"
)


def generic_fixture(width=4, placements=None, node_count=1):
    """In-memory serving/policy/Golden fixtures; never publish a model or baseline."""
    if placements is None:
        placements = [
            ("prefill", [(0, list(range(width // 2)))]),
            ("decode", [(0, list(range(width // 2, width)))]),
        ]
    recipe = {
        "schema_version": recipes.SERVING_SCHEMA,
        "ppu": {
            "framework": "sglang",
            "visibility": "public",
            "assets": {"model": "generic-scoped-pd", "tokenizer": "generic-scoped-pd"},
            "hf_model_id": "generic/Scoped-PD",
            "golden_model_key": "generic_scoped_pd",
            "topology": {"kind": "single_node", "nodes": 1, "devices_per_node": width},
        },
        "model": {
            "model_id": "generic/Scoped-PD",
            "base_args": ["--tp-size", str(width)],
        },
        "variants": {"default": {"precision": "bf16"}},
        "presets": {},
    }
    roles = {}
    for index, (kind, allocation) in enumerate(placements):
        preset = "pd_" + kind
        local_width = len(allocation[0][1])
        nnodes = len(allocation)
        args = [
            "--disaggregation-mode",
            kind,
            "--disaggregation-transfer-backend",
            "mooncake",
            "--disaggregation-ib-device",
            "{ib_devices}",
        ]
        if kind == "prefill":
            args += ["--disaggregation-bootstrap-port", "{kv_port}"]
        if nnodes > 1:
            args += [
                "--nnodes",
                str(nnodes),
                "--node-rank",
                "{node_rank}",
                "--dist-init-addr",
                "{master_addr}:{master_port}",
            ]
        recipe["presets"][preset] = {
            "hardware": "zhenwu_m890",
            "topology": {
                "kind": "pd_disagg",
                "nodes": nnodes,
                "devices_per_node": local_width,
                "role": kind,
            },
            "tp": local_width * nnodes,
            "args": args,
            "env": {"SGLANG_HOST_IP": "{kv_ip}", "MOONCAKE_PROTOCOL": "rdma"},
        }
        roles[f"{kind}-{index}"] = {
            "preset": preset,
            "placements": [
                {"node": f"node-{node}", "devices": list(devices)}
                for node, devices in allocation
            ],
            "port": 2000 + index * 10,
            "nccl_port": 2001 + index * 10,
            "bootstrap_port": 2002 + index * 10,
            **({"dist_port": 2003 + index * 10} if nnodes > 1 else {}),
        }
    stage = {
        "id": "generic-bench",
        "kind": "bench",
        "engine": "sglang_bench",
        "input": {
            "input_length": 1024,
            "output_length": 128,
            "range_ratio": 1.0,
            "prefix_length": 512,
        },
        "concurrencies": [1, 4],
        "request_count": 8,
        "warmup_count": 2,
        "seed": 42,
        "ignore_eos": True,
        "cache": "enabled",
        "timeout_s": 1800,
        "repeats": 1,
    }
    policy = {
        "schema_version": recipes.POLICY_SCHEMA,
        "model_id": "generic/Scoped-PD",
        "recipe": str(GENERIC_RECIPE.relative_to(recipes.REPO_ROOT)),
        "hardware": "zhenwu_m890",
        "tiers": {
            "e2e_perf": {
                "pd": {
                    "nodes": {
                        f"node-{i}": {"rank": i, "devices": width}
                        for i in range(node_count)
                    },
                    "roles": roles,
                    "router": {"node": "node-0", "port": 8008, "policy": "round_robin"},
                    "network": {"host_network": True, "rdma": True},
                    "ready_timeout_s": 3600,
                    "request_timeout_s": 3600,
                },
                "stages": [stage],
            }
        },
    }
    return recipe, policy, generic_golden([stage])


def generic_2p1d_fixture():
    """Four physical ranks, with a Decode group on global ranks two and three."""
    devices = list(range(8))
    return generic_fixture(
        width=8,
        placements=[
            ("prefill", [(0, devices)]),
            ("prefill", [(1, devices)]),
            ("decode", [(2, devices), (3, devices)]),
        ],
        node_count=4,
    )


def generic_golden(stages):
    return {
        "schema_version": 2,
        "model": "generic_scoped_pd",
        "chip": "890p",
        "performance": {
            stage["id"]: {
                "workload": {
                    key: copy.deepcopy(stage[key])
                    for key in recipes.performance_workload_fields(stage["engine"])
                },
                "metrics": {
                    key: {
                        "value": 100.0,
                        "direction": direction,
                        "unit": unit,
                        "tolerance_pct": 10.0,
                    }
                    for key, (direction, unit) in performance_metric_specs(
                        stage["engine"]
                    ).items()
                },
            }
            for stage in stages
        },
    }


@contextmanager
def generic_pd_files(recipe, policy, golden):
    load, read, is_file, glob = (
        recipes._load_yaml,
        Path.read_text,
        Path.is_file,
        Path.glob,
    )

    def patched_load(path):
        if path == GENERIC_RECIPE:
            return copy.deepcopy(recipe)
        if path == GENERIC_POLICY:
            return copy.deepcopy(policy)
        return load(path)

    def patched_read(path, *args, **kwargs):
        if path == GENERIC_GOLDEN:
            return json.dumps(golden)
        return read(path, *args, **kwargs)

    with (
        patch.object(recipes, "_load_yaml", side_effect=patched_load),
        patch.object(selector, "_load_yaml", side_effect=patched_load),
        patch.object(Path, "read_text", patched_read),
        patch.object(Path, "is_file", lambda p: p == GENERIC_RECIPE or is_file(p)),
        patch.object(
            Path,
            "glob",
            lambda p, pattern: (
                iter([GENERIC_POLICY])
                if p == recipes.DEFAULT_POLICY_ROOT / "models" and pattern == "*.yaml"
                else glob(p, pattern)
            ),
        ),
    ):
        yield patched_load


def resolve_generic_pd(fixture, **kwargs):
    with generic_pd_files(*fixture):
        return recipes.resolve_recipe(
            GENERIC_RECIPE, policy_path=GENERIC_POLICY, tier="e2e_perf", **kwargs
        )


class GenericPDConfigTest(unittest.TestCase):
    fixtures = staticmethod(generic_pd_files)
    resolve = staticmethod(resolve_generic_pd)

    def test_single_node_split_cards_and_local_worker_mapping(self):
        for width in (2, 4, 8):
            fixture = generic_fixture(width)
            # Physical visibility order can be non-contiguous/reversed; preset IDs stay local.
            fixture[1]["tiers"]["e2e_perf"]["pd"]["roles"]["decode-1"]["placements"][0][
                "devices"
            ].reverse()
            with self.subTest(width=width):
                config = self.resolve(fixture)
                self.assertEqual(
                    (config["nodes"], config["devices_per_node"], config["ppu_count"]),
                    (1, width, width),
                )
                self.assertEqual(config["pd_config"]["router"]["metrics_port"], 8010)
                for role in config["pd_config"]["roles"].values():
                    self.assertEqual(
                        role["resolved"]["launched_gpu_ids"], list(range(width // 2))
                    )
                    self.assertEqual(role["resolved"]["ppu_count"], width // 2)
                with self.fixtures(*fixture):
                    if width < 8:
                        with self.assertRaisesRegex(ValueError, "requires eight"):
                            selector.cluster_topology(GENERIC_POLICY, "e2e_perf")
                        self.assertEqual(
                            selector.select("e2e_perf")["include"],
                            [{"model": "generic-scoped-pd", "validation_error": True}],
                        )
                        continue
                    self.assertEqual(
                        selector.cluster_topology(GENERIC_POLICY, "e2e_perf"),
                        (1, width),
                    )
                    self.assertEqual(
                        selector.select("e2e_perf", topology="single_node"),
                        {
                            "include": [
                                {
                                    "model": "generic-scoped-pd",
                                    "ppu_count": width,
                                    "generate_only": True,
                                }
                            ]
                        },
                    )
                    self.assertEqual(
                        selector.select("e2e_perf", topology="multi_node"),
                        {"include": []},
                    )

    def test_two_node_one_prefill_one_decode(self):
        for width in (2, 4, 8):
            fixture = generic_fixture(
                width,
                [
                    ("prefill", [(0, list(range(width)))]),
                    ("decode", [(1, list(range(width)))]),
                ],
                node_count=2,
            )
            # Identical ports are valid on different physical nodes.
            fixture[1]["tiers"]["e2e_perf"]["pd"]["roles"]["decode-1"].update(
                port=2000, nccl_port=2001, bootstrap_port=2002
            )
            with self.subTest(width=width):
                config = self.resolve(fixture)
                self.assertEqual(config["ppu_count"], 2 * width)
                with self.fixtures(*fixture):
                    if width < 8:
                        with self.assertRaisesRegex(ValueError, "requires eight"):
                            selector.cluster_topology(GENERIC_POLICY, "e2e_perf")
                        self.assertEqual(
                            selector.select("e2e_perf")["include"],
                            [{"model": "generic-scoped-pd", "validation_error": True}],
                        )
                        continue
                    self.assertEqual(
                        selector.cluster_topology(GENERIC_POLICY, "e2e_perf"),
                        (2, width),
                    )
                    self.assertEqual(
                        selector.select("e2e_perf", topology="multi_node"),
                        {
                            "include": [
                                {
                                    "model": "generic-scoped-pd",
                                    "ppu_count": width,
                                    "nnodes": 2,
                                    "generate_only": True,
                                }
                            ]
                        },
                    )
                    self.assertEqual(
                        selector.select(
                            "e2e_perf", max_devices=width - 1, topology="multi_node"
                        ),
                        {"include": []},
                    )
                    with self.assertRaises(ValueError):
                        selector.cluster_topology(
                            GENERIC_POLICY, "e2e_perf", max_devices=width - 1
                        )

    def test_multiple_logical_roles_and_distributed_colocation(self):
        for width, placements, count in (
            (
                8,
                [
                    ("prefill", [(0, [0, 2, 4, 6])]),
                    ("prefill", [(1, [0, 2, 4, 6])]),
                    ("decode", [(0, [1, 3, 5, 7])]),
                    ("decode", [(1, [1, 3, 5, 7])]),
                ],
                2,
            ),
            (
                4,
                [
                    ("prefill", [(0, [0, 1])]),
                    ("prefill", [(1, [0, 1])]),
                    ("decode", [(0, [2, 3]), (1, [3, 2])]),
                ],
                2,
            ),
            (
                2,
                [("prefill" if i < 3 else "decode", [(i, [0, 1])]) for i in range(5)],
                5,
            ),
        ):
            with self.subTest(width=width, nodes=count):
                config = self.resolve(generic_fixture(width, placements, count))
                self.assertEqual(config["ppu_count"], width * count)
                self.assertEqual(
                    sum(
                        role["resolved"]["ppu_count"]
                        for role in config["pd_config"]["roles"].values()
                    ),
                    width * count,
                )

    def test_chat_warmup_must_cover_round_robin_prefills(self):
        recipe, policy, _ = generic_2p1d_fixture()
        stage = policy["tiers"]["e2e_perf"]["stages"][0]
        stage.update(engine=CHAT_BENCH_ENGINE, warmup_count=1)
        with self.assertRaisesRegex(ValueError, "warmup must cover every prefill role"):
            self.resolve((recipe, policy, generic_golden([stage])))
        stage["warmup_count"] = 2
        self.resolve((recipe, policy, generic_golden([stage])))

    def test_node_count_bounds(self):
        fixture = generic_fixture(
            2,
            [("prefill" if i < 63 else "decode", [(i, [0, 1])]) for i in range(64)],
            64,
        )
        self.assertEqual(self.resolve(fixture)["ppu_count"], 128)
        for count in (0, 65):
            fixture = generic_fixture()
            fixture[1]["tiers"]["e2e_perf"]["pd"]["nodes"] = {
                f"node-{i}": {"rank": i, "devices": 4} for i in range(count)
            }
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "1..64"):
                self.resolve(fixture)

    def test_device_and_allocation_failures(self):
        pd = ("tiers", "e2e_perf", "pd")
        placement = pd + ("roles", "decode-1", "placements", 0)
        cases = [
            (placement + ("devices",), [0, 1]),  # overlap
            (placement + ("devices",), [2, 2]),
            (placement + ("devices",), [2, True]),
            (placement + ("devices",), [2, 3.0]),
            (placement + ("devices",), [2, "3"]),
            (placement + ("devices",), [-1, 2]),
            (placement + ("devices",), [2, 4]),
            (placement + ("devices",), []),
            (placement + ("devices",), [2]),
            (placement + ("node",), "undeclared"),
            (pd + ("nodes", "node-0", "devices"), True),
            (pd + ("nodes", "node-0", "devices"), 1),
            (pd + ("nodes", "node-0", "devices"), 3),
            (pd + ("nodes", "node-0", "devices"), 16),
            (pd + ("nodes", "node-0", "rank"), True),
            (pd + ("roles", "decode-1", "env"), {"TOKEN": "secret"}),
            (pd + ("roles", "decode-1", "args"), ["--base-gpu-id", "2"]),
        ]
        for path, value in cases:
            fixture = generic_fixture()
            replace(fixture[1], path, value)
            with self.subTest(path=path, value=value), self.assertRaises(ValueError):
                self.resolve(fixture)
        fixture = generic_fixture(
            4, [("prefill", [(0, [0, 1])]), ("decode", [(1, [0, 1])])], 2
        )
        with self.assertRaisesRegex(ValueError, "exhaustively"):
            self.resolve(fixture)
        fixture = generic_fixture(
            4, [("prefill", [(0, [0, 1, 2, 3])]), ("decode", [(1, [0, 1, 2, 3])])], 2
        )
        fixture[1]["tiers"]["e2e_perf"]["pd"]["nodes"]["node-1"]["devices"] = 8
        with self.assertRaisesRegex(ValueError, "uniform"):
            self.resolve(fixture)

    def test_requires_both_role_kinds(self):
        for kind in ("prefill", "decode"):
            fixture = generic_fixture()
            fixture[1]["tiers"]["e2e_perf"]["pd"]["roles"]["decode-1"]["preset"] = (
                "pd_" + kind
            )
            fixture[1]["tiers"]["e2e_perf"]["pd"]["roles"]["prefill-0"]["preset"] = (
                "pd_" + kind
            )
            with (
                self.subTest(kind=kind),
                self.assertRaisesRegex(ValueError, "at least one"),
            ):
                self.resolve(fixture)

    def test_shared_node_ports_and_metrics(self):
        pd_path = ("tiers", "e2e_perf", "pd")
        for field in ("port", "nccl_port", "bootstrap_port"):
            for collision in (2000, 2001, 2002):
                fixture = generic_fixture()
                replace(fixture[1], pd_path + ("roles", "decode-1", field), collision)
                with (
                    self.subTest(field=field, collision=collision),
                    self.assertRaisesRegex(ValueError, "collision"),
                ):
                    self.resolve(fixture)
        for key in ("port", "metrics_port"):
            for value in (True, 0, 65536, "8010", 2000, 2001, 2002, 2010, 2011, 2012):
                fixture = generic_fixture()
                replace(fixture[1], pd_path + ("router", key), value)
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    self.resolve(fixture)
        fixture = generic_fixture()
        fixture[1]["tiers"]["e2e_perf"]["pd"]["router"]["metrics_port"] = 8008
        with self.assertRaisesRegex(ValueError, "collision"):
            self.resolve(fixture)
        fixture = generic_fixture()
        fixture[1]["tiers"]["e2e_perf"]["pd"]["roles"]["decode-1"]["bootstrap_port"] = (
            8010
        )
        with self.assertRaisesRegex(ValueError, "collision"):
            self.resolve(fixture)
        fixture = generic_fixture()
        original = self.resolve(fixture)["config_digest"]
        fixture[1]["tiers"]["e2e_perf"]["pd"]["router"]["metrics_port"] = 8011
        changed = self.resolve(fixture)
        self.assertEqual(changed["pd_config"]["router"]["metrics_port"], 8011)
        self.assertNotEqual(changed["config_digest"], original)

    def test_distributed_role_geometry_and_port_failures(self):
        placements = [
            ("prefill", [(0, [0, 1])]),
            ("prefill", [(1, [0, 1])]),
            ("decode", [(0, [2, 3]), (1, [2, 3])]),
        ]
        for change in (
            "repeat-node",
            "unequal-width",
            "dist-collision",
            "missing-dist",
            "nodes",
            "width",
            "tp",
        ):
            fixture = generic_fixture(4, placements, 2)
            decode = fixture[1]["tiers"]["e2e_perf"]["pd"]["roles"]["decode-2"]
            preset = fixture[0]["presets"]["pd_decode"]
            if change == "repeat-node":
                decode["placements"][1]["node"] = "node-0"
            elif change == "unequal-width":
                decode["placements"][1]["devices"] = [2]
            elif change == "dist-collision":
                decode["dist_port"] = 2012  # Another role's unused bootstrap port.
            elif change == "missing-dist":
                decode.pop("dist_port")
            elif change == "nodes":
                preset["topology"]["nodes"] = 3
            elif change == "width":
                preset["topology"]["devices_per_node"] = 4
            else:
                preset["tp"] = 8
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.resolve(fixture)
        fixture = generic_fixture()
        fixture[1]["tiers"]["e2e_perf"]["pd"]["roles"]["decode-1"]["dist_port"] = 2020
        with self.assertRaisesRegex(ValueError, "only multi-node"):
            self.resolve(fixture)

    def test_multi_node_rank_and_router_constraints(self):
        for path, value, error in (
            (("nodes", "node-3", "rank"), 2, "unique and contiguous"),
            (("router", "node"), "node-2", "router must run on global rank zero"),
        ):
            fixture = generic_2p1d_fixture()
            replace(fixture[1]["tiers"]["e2e_perf"]["pd"], path, value)
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, error):
                self.resolve(fixture)

    def test_digest_covers_distributed_role_port(self):
        fixture = generic_2p1d_fixture()
        original = self.resolve(fixture)["config_digest"]
        fixture[1]["tiers"]["e2e_perf"]["pd"]["roles"]["decode-2"]["dist_port"] = 2024
        self.assertNotEqual(self.resolve(fixture)["config_digest"], original)

    def test_preset_launch_ids_and_wire_compatibility(self):
        for args in (
            ["--base-gpu-id", "2"],
            ["--gpu-id-step", "2"],
            ["--page-size", "16"],
            ["--kv-cache-dtype", "fp8_e4m3"],
            ["--disaggregation-transfer-backend", "nixl"],
        ):
            fixture = generic_fixture()
            fixture[0]["presets"]["pd_decode"]["args"] += args
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.resolve(fixture)
        fixture = generic_fixture()
        fixture[1]["model_id"] = "generic/Wrong-Model"
        with self.assertRaisesRegex(ValueError, "model_id"):
            self.resolve(fixture)
        fixture = generic_fixture()
        fixture[1]["hardware"] = "zhenwu_810e"
        with self.assertRaises(ValueError):
            self.resolve(fixture)

    def test_selector_ordinary_multi_node_constraints_unchanged(self):
        for kind in ("multi_node", "multi_node_ep"):
            for nodes, width in ((1, 8), (2, 2), (2, 4)):
                resolved = {
                    "hardware": "zhenwu_m890",
                    "ppu_count": nodes * width,
                    "topology": {
                        "kind": kind,
                        "nodes": nodes,
                        "devices_per_node": width,
                    },
                }
                with (
                    self.subTest(kind=kind, nodes=nodes, width=width),
                    self.assertRaises(ValueError),
                ):
                    selector.cluster_topology(
                        GENERIC_POLICY, "model_sanity", resolved=resolved, recipe_doc={}
                    )
            resolved = {
                "hardware": "zhenwu_m890",
                "ppu_count": 16,
                "topology": {"kind": kind, "nodes": 2, "devices_per_node": 8},
            }
            self.assertEqual(
                selector.cluster_topology(
                    GENERIC_POLICY, "model_sanity", resolved=resolved, recipe_doc={}
                ),
                (2, 8),
            )

    def test_multiple_bench_stages_bind_golden_workloads_and_share_sample_budget(self):
        recipe, policy, _ = generic_fixture()
        stages = policy["tiers"]["e2e_perf"]["stages"]
        second = copy.deepcopy(stages[0])
        second.update(
            id="generic-bench-second",
            request_count=31,
            concurrencies=list(range(1, 31)),
        )
        stages.append(second)
        # Two samples in the first stage and thirty in the second are allowed.
        config = self.resolve((recipe, policy, generic_golden(stages)))
        self.assertEqual(config["stages"], stages)
        for stage in stages:
            baseline = config["golden"]["performance"][stage["id"]]
            self.assertEqual(
                set(baseline["metrics"]),
                set(performance_metric_specs(stage["engine"])),
            )
            self.assertEqual(
                baseline["workload"],
                {
                    key: stage[key]
                    for key in recipes.performance_workload_fields(stage["engine"])
                },
            )
        second["concurrencies"].append(31)
        with self.assertRaisesRegex(ValueError, "must not exceed 32"):
            self.resolve((recipe, policy, generic_golden(stages)))


if __name__ == "__main__":
    unittest.main()
