# SPDX-License-Identifier: Apache-2.0
"""CPU-only contracts for synthetic disaggregated performance deployments."""

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import ppu_recipe as recipes
import recipe_select as selector
import yaml
from recipe_test_fixtures import ROOT, use_catalog

RECIPE = ROOT / "test/ppu/recipes/fixture/PD.yaml"
POLICY = ROOT / "test/ppu/policy/models/pd-fixture.yaml"
GOLDEN = ROOT / "test/ppu/golden/performance_pd_fixture_890p.json"
MODEL = POLICY.stem


def replace(doc, path, value):
    for key in path[:-1]:
        doc = doc[key]
    doc[path[-1]] = value


class RecipePDConfigTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(use_catalog())

    def resolve(self, policy=None, recipe=None, golden=None, tier="e2e_perf", **kwargs):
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
                RECIPE, policy_path=POLICY, tier=tier, **kwargs
            )

    def test_aggregate_and_standard_roles(self):
        config = self.resolve()
        self.assertEqual(
            (config["nodes"], config["devices_per_node"], config["ppu_count"]),
            (4, 8, 32),
        )
        self.assertEqual(
            config["topology"], {"kind": "pd_disagg", "nodes": 4, "devices_per_node": 8}
        )
        self.assertEqual(config["deployment"], "2p1d")
        self.assertEqual(config["golden"], json.loads(GOLDEN.read_text()))
        self.assertEqual(
            config["stages"],
            [
                {
                    "id": "bench-100k-1k-c128-prefix97",
                    "kind": "bench",
                    "engine": "sglang_bench",
                    "input": {
                        "input_length": 102400,
                        "output_length": 1024,
                        "range_ratio": 1.0,
                        "prefix_length": 99328,
                    },
                    "concurrencies": [128],
                    "request_count": 1280,
                    "warmup_count": 32,
                    "seed": 42,
                    "ignore_eos": True,
                    "cache": "enabled",
                    "timeout_s": 1800,
                    "repeats": 1,
                }
            ],
        )
        for role in config["pd_config"]["roles"].values():
            ordinary = recipes.resolve_recipe(
                RECIPE,
                preset=role["preset"],
                cache="enabled",
                port=role["port"],
                host="0.0.0.0",
            )
            self.assertEqual(role["resolved"], ordinary)
            self.assertEqual(
                ordinary["tp_size"], 8 if role["kind"] == "prefill" else 16
            )
            self.assertNotIn("HGGC_EMBEDDED_COPY_THRESHOLD", ordinary["server_env"])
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
        self.assertEqual(selector.cluster_topology(POLICY, "e2e_perf"), (4, 8))
        self.assertEqual(
            selector.select("e2e_perf", MODEL),
            {"include": [{"model": MODEL, "ppu_count": 8, "nnodes": 4}]},
        )
        self.assertEqual(
            recipes.golden_path_for(config),
            (GOLDEN.relative_to(recipes.REPO_ROOT).as_posix(), "890p"),
        )

    def test_collocated_chat_deployment(self):
        recipe = recipes._load_yaml(RECIPE)
        policy = recipes._load_yaml(POLICY)
        golden = json.loads(GOLDEN.read_text())
        deployment = copy.deepcopy(recipe["deployments"]["2p1d"])
        recipe["deployments"]["1p1d"] = deployment
        deployment["nodes"] = {"prefill-0": {"rank": 0, "devices": 8}}
        roles = deployment["roles"]
        del roles["prefill-1"]
        for kind, role in roles.items():
            prefill = kind == "prefill-0"
            preset = copy.deepcopy(recipe["presets"][role["preset"]])
            role["preset"] += "_compact-4"
            recipe["presets"][role["preset"]] = preset
            preset["topology"].update(nodes=1, devices_per_node=4)
            del preset["topology"]["role"]
            args = preset["args"] if prefill else preset["args"][2:-6]
            preset["args"] = ["--tp-size", "4", "--page-size", "16", *args]
            if not prefill:
                del role["dist_port"]
                role.update(
                    cache="disabled", port=2256, nccl_port=2276, bootstrap_port=2286
                )
            role["placements"] = [
                {
                    "node": "prefill-0",
                    "devices": list(range(0, 4) if prefill else range(4, 8)),
                }
            ]
        perf = policy["tiers"]["e2e_perf"]
        perf["deployment"] = "1p1d"
        stage = perf["stages"][0]
        stage["engine"] = "sglang_chat_bench"
        baseline = golden["performance"][stage["id"]]
        baseline["workload"]["engine"] = stage["engine"]
        del baseline["metrics"]["ttft_mean_ms"]["tolerance_pct"]

        config = self.resolve(policy=policy, recipe=recipe, golden=golden)
        self.assertEqual((config["nodes"], config["ppu_count"]), (1, 8))
        self.assertEqual(
            selector.cluster_topology(POLICY, "e2e_perf", resolved=config), (1, 8)
        )
        self.assertIn(
            "--disable-radix-cache",
            config["pd_config"]["roles"]["decode"]["resolved"]["flags"],
        )
        entries = recipes.iter_recipe_catalog_entries(RECIPE, recipe)
        self.assertEqual(
            {entry["preset"] for entry in entries}, {None, *recipe["presets"]}
        )
        with patch.object(recipes, "_load_yaml", return_value=recipe):
            for kind in ("prefill", "decode"):
                for suffix, width in (("", 8), ("_compact-4", 4)):
                    server = recipes.resolve_server(RECIPE, preset=f"pd_{kind}{suffix}")
                    self.assertEqual(server["topology"]["role"], kind)
                    self.assertEqual(server["devices_per_node"], width)
            args = recipe["presets"]["pd_decode_compact-4"]["args"]
            page_size = args.index("--page-size") + 1
            args[page_size] = "32"
            for resolve in (recipes.resolve_server, recipes.resolve_recipe):
                resolve(RECIPE, preset="pd_prefill")
                with self.assertRaisesRegex(ValueError, "page-size mismatch"):
                    resolve(RECIPE, preset="pd_prefill_compact-4")
            with self.assertRaisesRegex(ValueError, "page-size mismatch"):
                recipes.iter_recipe_catalog_entries(RECIPE, recipe)
            args[page_size] = "16"
        roles["decode"]["preset"] = "pd_decode"
        with self.assertRaisesRegex(ValueError, "matching pair"):
            self.resolve(policy=policy, recipe=recipe, golden=golden)
        roles["decode"]["preset"] = "pd_decode_compact-4"
        deployment["nodes"]["decode-1"] = {"rank": 1, "devices": 8}
        roles["decode-1"] = copy.deepcopy(roles["decode"])
        roles["decode-1"]["placements"] = [
            {"node": "decode-1", "devices": [0, 1, 2, 3]}
        ]
        recipe["deployments"]["1p2d"] = recipe["deployments"].pop("1p1d")
        perf["deployment"] = "1p2d"
        config = self.resolve(policy=policy, recipe=recipe, golden=golden)
        self.assertEqual(config["ppu_count"], 16)
        self.assertEqual(
            selector.cluster_topology(POLICY, "e2e_perf", resolved=config), (2, 8)
        )
        self.assertEqual(
            list(config["pd_config"]["roles"]), ["prefill-0", "decode", "decode-1"]
        )
        roles["decode"]["placements"][0]["devices"][0] = 3
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.resolve(policy=policy, recipe=recipe, golden=golden)

    def test_baseline_sanity_unchanged(self):
        # PD adds deployment roles. Neither should affect a standalone sanity run.
        original = recipes._load_yaml(RECIPE)
        del original["deployments"]
        for role in ("pd_prefill", "pd_decode"):
            del original["presets"][role]
        policy = recipes._load_yaml(POLICY)
        del policy["tiers"]["e2e_perf"]
        for tier in ("fast_sanity", "model_sanity"):
            with self.subTest(tier=tier):
                baseline = self.resolve(recipe=original, policy=policy, tier=tier)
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

    def test_policy_requires_a_known_deployment(self):
        policy = recipes._load_yaml(POLICY)
        perf = policy["tiers"]["e2e_perf"]
        del perf["deployment"]
        with self.assertRaisesRegex(ValueError, "deployment"):
            self.resolve(policy=policy)
        for invalid in ("missing", "", "../escape", None, 1, ["2p1d"]):
            perf["deployment"] = invalid
            with (
                self.subTest(deployment=invalid),
                self.assertRaisesRegex(ValueError, "deployment"),
            ):
                self.resolve(policy=policy)

    def test_recipe_edits_do_not_require_golden_updates(self):
        original = self.resolve()
        read = Path.read_text
        text = RECIPE.read_text()
        for port in (8008, 8009):
            formatted = text.replace("port: 8008,", f"port:  {port},")
            self.assertNotEqual(formatted, text)
            with (
                self.subTest(port=port),
                patch.object(
                    Path,
                    "read_text",
                    lambda path, *args, **kwargs: (
                        formatted if path == RECIPE else read(path, *args, **kwargs)
                    ),
                ),
            ):
                resolved = self.resolve()
                self.assertEqual(resolved["pd_config"]["router"]["port"], port)
                self.assertEqual(resolved["golden"], original["golden"])
                self.assertEqual(
                    resolved["config_digest"] == original["config_digest"], port == 8008
                )

    def test_dp_aware_router_requires_cache_aware_without_legacy_options(self):
        recipe = recipes._load_yaml(RECIPE)
        deployment = recipe["deployments"]["2p1d"]
        router = dict(deployment["router"], policy="cache_aware", dp_aware=True)
        deployment["router"] = router
        self.assertEqual(self.resolve(recipe=recipe)["pd_config"]["router"], router)
        for invalid in (
            {"dp_aware": "true"},
            {"policy": "random"},
            {"metrics_port": 18010},
            {"worker_startup_timeout_s": 100},
        ):
            with self.subTest(invalid=invalid):
                deployment["router"] = {**router, **invalid}
                with self.assertRaisesRegex(ValueError, "invalid DP-aware router"):
                    self.resolve(recipe=recipe)

    def test_router_metrics_port_is_configurable_and_checked_for_collisions(self):
        recipe = recipes._load_yaml(RECIPE)
        deployment = recipe["deployments"]["2p1d"]
        router = deployment["router"]
        router.update(
            metrics_port=18010, policy="cache_aware", worker_startup_timeout_s=30
        )
        pd = self.resolve(recipe=recipe)["pd_config"]
        self.assertEqual(pd["router"]["metrics_port"], 18010)
        self.assertEqual(pd["router"]["worker_startup_timeout_s"], 30)
        router["policy"] = "round_robin"
        with self.assertRaisesRegex(ValueError, "invalid router settings"):
            self.resolve(recipe=recipe)
        del router["worker_startup_timeout_s"]
        router["metrics_port"] = router["port"]
        with self.assertRaisesRegex(ValueError, "port collision"):
            self.resolve(recipe=recipe)
        router.pop("metrics_port")
        router["port"] = 8010
        with self.assertRaisesRegex(ValueError, "port collision"):
            self.resolve(recipe=recipe)

    def test_recipe_checks_deployments_without_policy(self):
        recipe = recipes._load_yaml(RECIPE)
        recipes.validate_serving_recipe_structure(recipe, context="standalone")
        role = recipe["deployments"]["2p1d"]["roles"]["decode"]
        role["preset"] = "missing"
        with self.assertRaisesRegex(ValueError, "(?i)pd|deployment"):
            recipes.validate_serving_recipe_structure(recipe, context="standalone")

    def test_paired_preset_names_and_roles_are_validated(self):
        for name, error in (
            ("pd_prefill_", "unknown preset slot"),
            ("pd_prefill_Big", "unknown preset slot"),
            ("pd_prefill_other", "must be declared as a pair"),
        ):
            recipe = recipes._load_yaml(RECIPE)
            recipe["presets"][name] = copy.deepcopy(recipe["presets"]["pd_prefill"])
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, error):
                recipes.validate_serving_recipe_structure(recipe, context="standalone")
        recipe = recipes._load_yaml(RECIPE)
        for role in ("prefill", "decode"):
            preset = f"pd_{role}"
            recipe["presets"][f"{preset}_other"] = copy.deepcopy(
                recipe["presets"][preset]
            )
        recipe["presets"]["pd_decode_other"]["topology"]["role"] = "prefill"
        with self.assertRaisesRegex(ValueError, "role must be 'decode'"):
            recipes.validate_serving_recipe_structure(recipe, context="standalone")

    def test_performance_errors_do_not_block_sanity_selection(self):
        policy = recipes._load_yaml(POLICY)
        policy["tiers"]["e2e_perf"]["deployment"] = "missing"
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

    def test_no_prefix_deployment_uses_role_widths_and_its_own_golden(self):
        recipe = recipes._load_yaml(RECIPE)
        policy = recipes._load_yaml(POLICY)
        deployment = copy.deepcopy(recipe["deployments"]["2p1d"])
        deployment["roles"].pop("prefill-1")
        deployment["nodes"].pop("prefill-1")
        for rank, node in enumerate(deployment["nodes"].values()):
            node["rank"] = rank
        deployment["router"]["policy"] = "random"
        deployment["cache"] = "disabled"
        recipe["deployments"]["one-pair"] = deployment
        cfg = policy["tiers"]["e2e_perf"]
        cfg["deployment"] = "one-pair"
        cfg["golden_profile"] = "one-pair"
        stage = cfg["stages"][0]
        stage["cache"] = "disabled"
        stage["input"]["prefix_length"] = 0
        golden = json.loads(GOLDEN.read_text())
        workload = golden["performance"][stage["id"]]["workload"]
        workload.update(cache="disabled", input=copy.deepcopy(stage["input"]))
        separate = GOLDEN.with_name(GOLDEN.stem + "_one-pair.json")
        read = Path.read_text
        stat = Path.stat

        def profile_stat(path, *args, **options):
            return stat(GOLDEN if path == separate else path, *args, **options)

        def profile(path, *args, **options):
            if path == separate:
                return json.dumps(golden)
            return read(path, *args, **options)

        with (
            patch.object(Path, "read_text", profile),
            patch.object(Path, "stat", profile_stat),
        ):
            config = self.resolve(recipe=recipe, policy=policy)
            self.assertEqual((config["nodes"], config["ppu_count"]), (3, 24))
            self.assertEqual(
                recipes.golden_path_for(config)[0],
                separate.relative_to(ROOT).as_posix(),
            )
            for role in config["pd_config"]["roles"].values():
                self.assertNotIn("cache", role)
                self.assertIn("--disable-radix-cache", role["resolved"]["argv"])
            deployment["roles"]["decode"]["cache"] = "enabled"
            with self.assertRaisesRegex(ValueError, "cannot enable cache"):
                self.resolve(recipe=recipe, policy=policy)
            del deployment["roles"]["decode"]["cache"]
            deployment["cache"] = "enabled"
            with self.assertRaisesRegex(ValueError, "cache conflicts"):
                self.resolve(recipe=recipe, policy=policy)
            deployment["cache"] = "disabled"
            cfg["golden_profile"] = "../escape"
            with self.assertRaisesRegex(ValueError, "profile"):
                self.resolve(recipe=recipe, policy=policy)

    def test_invalid_allocation(self):
        pd = ("deployments", "2p1d")
        role = pd + ("roles", "decode")
        cases = [
            (pd + ("args",), ["--arbitrary"]),
            (pd + ("nodes", "decode-1", "rank"), 2),
            (pd + ("nodes", "decode-1", "rank"), True),
            (pd + ("nodes", "decode-1", "devices"), 4),
            (pd + ("nodes", "decode-1", "devices"), 9),
            (pd + ("nodes", "unused"), {"rank": 4, "devices": 8}),
            (pd + ("roles", "prefill-0", "cache"), "disabled"),
            (role + ("cache",), None),
            (role + ("env",), {"TOKEN": "secret"}),
            (role + ("preset",), "prefill"),
            (role + ("preset",), "pd_prefill"),
            (role + ("placements", 0, "node"), "prefill-0"),
            (role + ("placements", 1, "devices"), list(range(7))),
            (role + ("placements", 1, "devices"), [0, 1, 2, 3, 4, 5, 6, True]),
            (role + ("port",), 2020),
            (role + ("port",), 65536),
            (role + ("port",), True),
            (pd + ("router", "args"), ["--policy", "random"]),
            (pd + ("router", "node"), "decode-0"),
            (pd + ("router", "port"), 2030),
            (pd + ("router", "policy"), "http://example.com"),
            (pd + ("network", "rdma"), "true"),
            (pd + ("request_timeout_s",), 0),
        ]
        for path, value in cases:
            with self.subTest(path=path, value=value):
                recipe = recipes._load_yaml(RECIPE)
                replace(recipe, path, value)
                with self.assertRaises(ValueError):
                    self.resolve(recipe=recipe)

    def test_invalid_workload(self):
        stage = ("tiers", "e2e_perf", "stages", 0)
        cases = [
            (stage + ("kind",), "evalscope"),
            (stage + ("cache",), "disabled"),
            (stage + ("input", "prefix_length"), 102401),
            (stage + ("input", "range_ratio"), float("nan")),
            (stage + ("input", "input_length"), True),
            (stage + ("concurrencies",), [128, 128]),
            (stage + ("request_count",), 127),
            (stage + ("request_count",), 1281),
            (stage + ("warmup_count",), -1),
            (stage + ("timeout_s",), 0),
            (stage + ("seed",), 43),
            (stage + ("repeats",), True),
            (stage + ("ignore_eos",), "true"),
            (("recipe",), "../outside.yaml"),
        ]
        for path, value in cases:
            with self.subTest(path=path, value=value):
                policy = recipes._load_yaml(POLICY)
                replace(policy, path, value)
                with self.assertRaises(ValueError):
                    self.resolve(policy=policy)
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
            policy = recipes._load_yaml(POLICY)
            policy["tiers"]["e2e_perf"]["stages"][0][key] = value
            with self.subTest(key=key):
                resolved = self.resolve(policy=policy)
                self.assertEqual(resolved["stages"][0][key], value)
                self.assertEqual(resolved["golden"], json.loads(GOLDEN.read_text()))

    def test_workload_changes_require_matching_golden(self):
        for path, value in (
            (("request_count",), 1281),
            (("seed",), 43),
            (("input", "input_length"), 102401),
            (("input", "output_length"), 1025),
            (("input", "prefix_length"), 99327),
            (("warmup_count",), 33),
            (("concurrencies",), [1, 128, 256]),
        ):
            policy = recipes._load_yaml(POLICY)
            stage = policy["tiers"]["e2e_perf"]["stages"][0]
            replace(stage, path, value)
            golden = json.loads(GOLDEN.read_text())
            replace(golden["performance"][stage["id"]]["workload"], path, value)
            with self.subTest(path=path):
                with self.assertRaisesRegex(ValueError, "Golden workload mismatch"):
                    self.resolve(policy=policy)
                self.assertEqual(
                    self.resolve(policy=policy, golden=golden)["stages"], [stage]
                )

    def test_strict_workload_bounds_even_with_matching_golden(self):
        cases = [
            (("input", "input_length"), 0),
            (("input", "input_length"), 1048577),
            (("input", "input_length"), "102400"),
            (("input", "input_length"), True),
            (("input", "output_length"), 0),
            (("input", "output_length"), 1024.0),
            (("input", "output_length"), float("nan")),
            (("input", "prefix_length"), 0),
            (("input", "prefix_length"), 102401),
            (("input", "range_ratio"), 0.5),
            (("input", "range_ratio"), True),
            (("input", "range_ratio"), float("nan")),
            (("concurrencies",), []),
            (("concurrencies",), [128, 128]),
            (("concurrencies",), [True]),
            (("concurrencies",), [128.0]),
            (("concurrencies",), [0]),
            (("concurrencies",), [4097]),
            (("request_count",), 127),
            (("request_count",), 100001),
            (("request_count",), True),
            (("warmup_count",), 0),
            (("warmup_count",), 100001),
            (("warmup_count",), True),
            (("seed",), -1),
            (("seed",), 4294967296),
            (("seed",), True),
            (("seed",), 42.0),
            (("ignore_eos",), False),
            (("ignore_eos",), "true"),
        ]
        for path, value in cases:
            policy = recipes._load_yaml(POLICY)
            stage = policy["tiers"]["e2e_perf"]["stages"][0]
            replace(stage, path, value)
            golden = json.loads(GOLDEN.read_text())
            replace(golden["performance"][stage["id"]]["workload"], path, value)
            with self.subTest(path=path, value=value), self.assertRaises(ValueError):
                self.resolve(policy=policy, golden=golden)
        for key, value in (
            ("timeout_s", True),
            ("timeout_s", 1800.0),
            ("repeats", 0),
            ("repeats", 11),
        ):
            policy = recipes._load_yaml(POLICY)
            policy["tiers"]["e2e_perf"]["stages"][0][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                self.resolve(policy=policy)

    def test_configured_sample_limit(self):
        policy = recipes._load_yaml(POLICY)
        stage = policy["tiers"]["e2e_perf"]["stages"][0]
        stage.update(concurrencies=[1, 2, 4, 128], repeats=8)
        golden = json.loads(GOLDEN.read_text())
        golden["performance"][stage["id"]]["workload"]["concurrencies"] = stage[
            "concurrencies"
        ]
        self.resolve(policy=policy, golden=golden)
        stage["repeats"] = 9
        with self.assertRaisesRegex(ValueError, "must not exceed 32"):
            self.resolve(policy=policy, golden=golden)

    def test_required_golden_and_safe_path(self):
        baseline = json.loads(GOLDEN.read_text())
        metrics = (
            "performance",
            "bench-100k-1k-c128-prefix97",
            "metrics",
            "ttft_mean_ms",
        )
        cases = [
            (None, None),
            (("model",), "wrong"),
            (("chip",), "810e"),
            (("schema_version",), True),
            (("deployment",), "2p1d"),
            (("deployment_sha256",), "a" * 64),
            (("performance",), {}),
            (("performance", "bench-100k-1k-c128-prefix97", "workload"), {}),
            (
                ("performance", "bench-100k-1k-c128-prefix97", "workload", "timeout_s"),
                1800,
            ),
            (
                (
                    "performance",
                    "bench-100k-1k-c128-prefix97",
                    "workload",
                    "input",
                    "range_ratio",
                ),
                True,
            ),
            (metrics + ("value",), float("inf")),
            (metrics + ("direction",), "higher"),
            (metrics + ("unit",), "tok/s"),
            (metrics + ("tolerance_pct",), 100),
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
                self.resolve()
        policy = recipes._load_yaml(POLICY)
        policy["golden_model_key"] = "../escape"
        with self.assertRaisesRegex(ValueError, "golden_model_key"):
            self.resolve(policy=policy)

    def test_digest_covers_nonleader_roles_workload_and_golden(self):
        resolved = self.resolve()
        original = resolved.pop("config_digest")
        self.assertEqual(
            original,
            hashlib.sha256(
                json.dumps(resolved, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
        )
        for path, value in [
            (("roles", "decode", "dist_port"), 2041),
            (("ready_timeout_s",), 3601),
            (("request_timeout_s",), 3601),
        ]:
            recipe = recipes._load_yaml(RECIPE)
            replace(recipe["deployments"]["2p1d"], path, value)
            self.assertNotEqual(self.resolve(recipe=recipe)["config_digest"], original)
        self.assertEqual(self.resolve()["config_digest"], original)
        golden = json.loads(GOLDEN.read_text())
        golden["performance"]["bench-100k-1k-c128-prefix97"]["metrics"]["ttft_mean_ms"][
            "tolerance_pct"
        ] = 9.0
        read = Path.read_text
        with patch.object(
            Path,
            "read_text",
            lambda file, *args, **kwargs: (
                json.dumps(golden) if file == GOLDEN else read(file, *args, **kwargs)
            ),
        ):
            self.assertNotEqual(self.resolve()["config_digest"], original)
        with tempfile.TemporaryDirectory() as temp:
            assets = Path(temp) / "assets.yaml"
            assets.write_text("pd-fixture: /models/example\n")
            config = self.resolve(assets_map_path=assets)
            self.assertEqual(config["resolved_model"], "/models/example")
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
            invalid["tiers"]["e2e_perf"]["deployment"] = "secret-diagnostic"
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
                        {"model": "valid", "ppu_count": 8, "nnodes": 4},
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
                        "e2e_perf", hardware="zhenwu_810e", topology="multi_node"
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
        self.assertEqual(self.resolve(policy=valid)["ppu_count"], 32)


if __name__ == "__main__":
    unittest.main()
