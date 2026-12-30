# SPDX-License-Identifier: Apache-2.0
"""Publish the same allowlisted evidence to Console, Artifact, and Job Summary."""

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import NamedTuple

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from recipe_diagnostics import PHASES  # noqa: E402
from recipe_performance import (  # noqa: E402
    BENCH_WORKLOAD_FIELDS,
    MAX_PD_NODES,
    load_performance_golden,
    performance_limits,
    validate_deployment_name,
    validate_performance_golden_metrics,
    validate_performance_workload,
    within_limits,
)
from unit_test_summary import MAX_UNIT_TEST_SUMMARY_BYTES, TEST_CASE  # noqa: E402

MODEL_POLICY_ROOT = Path(__file__).resolve().parents[3] / "test/ppu/policy/models"


def _model_policy_root():
    override = os.environ.get("PPU_CI_POLICY_ROOT")
    if override:
        return Path(override)
    return MODEL_POLICY_ROOT


ALLOWED_ROUTES = {
    "native-build + sglang-release-runtime",
    "prebuilt-image",
}
VERSION_KEYS = {"sglang", "sgl_kernel", "torch"}
VERSION_RE = re.compile(
    r"\d+(?:\.\d+){1,3}(?:(?:a|b|rc|\.post|\.dev)\d+){0,2}(?:\+[A-Za-z0-9_-]{1,24})?"
)
LEGACY_SCHEMA = "ppu-legacy-sanity/v1"
LEGACY_CASES = {
    "test_basic_sanity_dflash.py": "dflash",
    "test_basic_sanity_eagle3.py": "eagle3",
}
FAST = {"layer_override", "fallback_reason"}
NIGHTLY = {
    "gsm8k_score",
    "gsm8k_correct",
    "gsm8k_count",
    "golden_score",
    "accuracy_within_band",
    "baseline_established",
    "kv_gauge_zero_verified",
    "c1_passed",
    "c16_passed",
    "eval_s",
    "bench_s",
    "cache_mode",
}
BASE = {
    "outcome",
    "queue_s",
    "cold_start_s",
    "config_digest",
    "parser_checked",
    "sse_verified",
}
PERFORMANCE = {"collection", "ppu_count", "performance", "bench_s", "deployment"}
STEADY_STATE_METRIC = "steady_state_output_throughput"
LIGHT_PERF_THROUGHPUT_METRICS = {
    STEADY_STATE_METRIC,
    "prefill_throughput",
    "median_decode_throughput",
    "input_throughput",
    "output_throughput",
    "overall_throughput",
}


def validate_legacy(payload):
    if set(payload) != {
        "schema",
        "source_sha",
        "board",
        "outcome",
        "private_retention",
        "cases",
    } or (
        payload["schema"] != LEGACY_SCHEMA
        or not re.fullmatch(r"[0-9a-f]{40}", payload["source_sha"])
        or payload["board"] not in {"ZW-M890P", "OAM-810E"}
        or payload["outcome"] not in {"pass", "fail"}
        or type(payload["private_retention"]) is not bool
        or type(payload["cases"]) is not dict
        or set(payload["cases"]) != set(LEGACY_CASES.values())
    ):
        raise ValueError("invalid legacy run identity")
    for case in payload["cases"].values():
        if type(case) is not dict or set(case) != {"status", "duration_s"}:
            raise ValueError("invalid legacy case")
        status = case["status"]
        duration = case["duration_s"]
        if status == "not_run" and duration is None:
            continue
        if (
            status not in {"pass", "fail"}
            or type(duration) not in (int, float)
            or not math.isfinite(duration)
            or not 0 <= duration <= 3600
        ):
            raise ValueError("invalid legacy case evidence")
    if payload["outcome"] == "pass" and (
        not payload["private_retention"]
        or any(case["status"] != "pass" for case in payload["cases"].values())
    ):
        raise ValueError("legacy pass lacks evidence")


def _unquote_yaml_scalar(raw: str) -> str:
    text = raw.strip()
    if not text:
        return ""
    if text[0] in ("'", '"'):
        q = text[0]
        end = text.find(q, 1)
        if end != -1:
            return text[1:end].strip()
    if " #" in text:
        text = text.split(" #", 1)[0].strip()
    elif text.startswith("#"):
        return ""
    return text


def _extract_top_scalars(text: str) -> dict[str, str]:
    scalars: dict[str, str] = {}
    for line in text.splitlines():
        if not line or line[0].isspace() or line.lstrip().startswith("#"):
            continue
        match = re.match(r"""^['"]?([A-Za-z0-9_.-]+)['"]?\s*:\s*(.*)$""", line)
        if match:
            if match.group(1) in scalars:
                raise ValueError("duplicate policy field")
            scalars[match.group(1)] = _unquote_yaml_scalar(match.group(2))
    return scalars


def _recipe_variant_metadata(
    recipe_text: str, variant: str
) -> tuple[str | None, dict[str, str]]:
    """Read only the selected variant's identity without loading candidate code."""
    fields: dict[str, str] = {}
    found_variant = False

    def add_field(key: str, value: str) -> None:
        if key == "golden_model_key":
            raise ValueError("golden_model_key belongs in policy")
        if key in fields:
            raise ValueError("duplicate recipe variant field")
        fields[key] = _unquote_yaml_scalar(value)

    top_asset: str | None = None
    var_asset: str | None = None
    section: str | None = None
    var_indent: int | None = None
    in_target_variant = False
    target_indent: int | None = None
    ppu_child_indent: int | None = None
    var_child_indent: int | None = None
    in_ppu_assets = False
    ppu_assets_indent: int | None = None
    in_var_assets = False
    var_assets_indent: int | None = None

    for line in recipe_text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        if indent == 0:
            section = None
            in_target_variant = False
            var_indent = None
            target_indent = None
            ppu_child_indent = None
            var_child_indent = None
            in_ppu_assets = False
            ppu_assets_indent = None
            in_var_assets = False
            var_assets_indent = None
            top_match = re.match(r"""^['"]?(ppu|variants)['"]?\s*:\s*(.*)$""", stripped)
            if top_match:
                section = top_match.group(1)
                if section == "ppu" and re.search(
                    r"""[{,]\s*['"]?golden_model_key['"]?\s*:""", top_match.group(2)
                ):
                    raise ValueError("golden_model_key belongs in policy")
            continue
        if section == "ppu":
            if (
                in_ppu_assets
                and ppu_assets_indent is not None
                and indent > ppu_assets_indent
            ):
                am = re.match(r"""^['"]?model['"]?\s*:\s*(.+)$""", stripped)
                if am:
                    top_asset = _unquote_yaml_scalar(am.group(1)) or None
                continue
            in_ppu_assets = False
            if ppu_child_indent is None or indent <= ppu_child_indent:
                ppu_child_indent = indent
                if re.match(r"""^['"]?golden_model_key['"]?\s*:""", stripped):
                    raise ValueError("golden_model_key belongs in policy")
                assets_m = re.match(r"""^['"]?assets['"]?\s*:\s*(.*)$""", stripped)
                if assets_m:
                    rest = assets_m.group(1).strip()
                    if rest.startswith("{"):
                        inline_a = re.search(
                            r"""['"]?model['"]?\s*:\s*([^,}]+)""", rest
                        )
                        if inline_a:
                            top_asset = _unquote_yaml_scalar(inline_a.group(1)) or None
                    elif not rest or rest.startswith("#"):
                        in_ppu_assets = True
                        ppu_assets_indent = indent
        elif section == "variants":
            if var_indent is None or indent <= var_indent:
                var_indent = indent
                in_target_variant = False
                var_child_indent = None
                in_var_assets = False
                var_assets_indent = None
                vm = re.match(r"""^['"]?([A-Za-z0-9_.-]+)['"]?\s*:\s*(.*)$""", stripped)
                in_target_variant = bool(vm and vm.group(1) == variant)
                target_indent = indent
                if in_target_variant and vm:
                    if found_variant:
                        raise ValueError("duplicate recipe variant")
                    found_variant = True
                    rest = vm.group(2).strip()
                    if rest.startswith("{"):
                        for key, value in re.findall(
                            r"""(?:^|,)\s*['"]?(hardware|precision|golden_model_key)['"]?\s*:\s*([^,}]+)""",
                            rest[1:],
                        ):
                            add_field(key, value)
                        inline_a = re.search(
                            r"""['"]?model['"]?\s*:\s*([^,}]+)""", rest
                        )
                        if inline_a:
                            var_asset = _unquote_yaml_scalar(inline_a.group(1)) or None
                continue
            if (
                in_target_variant
                and target_indent is not None
                and indent > target_indent
            ):
                if (
                    in_var_assets
                    and var_assets_indent is not None
                    and indent > var_assets_indent
                ):
                    am = re.match(r"""^['"]?model['"]?\s*:\s*(.+)$""", stripped)
                    if am:
                        var_asset = _unquote_yaml_scalar(am.group(1)) or None
                    continue
                in_var_assets = False
                if var_child_indent is None or indent <= var_child_indent:
                    var_child_indent = indent
                    field = re.match(
                        r"""^['"]?(hardware|precision|golden_model_key)['"]?\s*:\s*(.*)$""",
                        stripped,
                    )
                    if field:
                        add_field(*field.groups())
                        continue
                    assets_m = re.match(r"""^['"]?assets['"]?\s*:\s*(.*)$""", stripped)
                    if assets_m:
                        rest = assets_m.group(1).strip()
                        if rest.startswith("{"):
                            inline_a = re.search(
                                r"""['"]?model['"]?\s*:\s*([^,}]+)""", rest
                            )
                            if inline_a:
                                var_asset = (
                                    _unquote_yaml_scalar(inline_a.group(1)) or None
                                )
                        elif not rest or rest.startswith("#"):
                            in_var_assets = True
                            var_assets_indent = indent
    if not found_variant:
        raise ValueError("unknown recipe variant")
    return var_asset or top_asset, fields


def _read_recipe(policy_path: Path, recipe_rel: str) -> str:
    if not recipe_rel:
        raise ValueError("missing recipe in policy")
    repo_root = policy_path.resolve().parents[4]
    recipes_root = repo_root / "test/ppu/recipes"
    recipe_path = repo_root / recipe_rel
    if recipe_path.is_symlink() or not recipe_path.is_file():
        raise ValueError("invalid recipe path in policy")
    recipe_resolved = recipe_path.resolve()
    try:
        recipe_resolved.relative_to(recipes_root)
    except ValueError as exc:
        raise ValueError("recipe path escapes test/ppu/recipes") from exc

    return recipe_resolved.read_text(encoding="utf-8")


def _planned_case(policy_path, environ=os.environ):
    """Consume data only. Never import the tested checkout on privileged runners."""
    raw = environ.get("PPU_CI_CASE_CONTRACT")
    if raw is None:
        # Standalone publishing and offline fixture validation use their own tree.
        return None
    if len(raw) > 65536:
        raise ValueError("oversized evidence contract")
    case = json.loads(raw)
    tier = environ["TIER"]
    keys = {"checkpoint_repo", "model", "board", "source", "tier", "nodes", "width"}
    if tier in {"model_sanity", "e2e_perf"}:
        keys.add("golden_model_key")
    if tier == "e2e_perf":
        keys.update(("stages", "deployment", "golden_profile", "limits"))
    if tier == "model_sanity":
        keys.add("accuracy")
    if tier == "light_perf":
        keys.add("light")
    if (
        type(case) is not dict
        or set(case) != keys
        or tier not in {"model_sanity", "e2e_perf", "fast_sanity", "light_perf"}
        or case["tier"] != tier
        or case["model"] != policy_path.stem
        or case["model"] != environ["MODEL_KEY"]
        or case["source"] != environ["PPU_CI_SOURCE_SHA"]
        or not re.fullmatch("[0-9a-f]{40}", case["source"])
        or case["board"] not in {"ZW-M890P", "OAM-810E"}
        or case["board"] != environ["PPU_CI_BOARD"]
        or type(case["nodes"]) is not int
        or type(case["width"]) is not int
        or case["nodes"] < 1
        or case["width"] < 1
        or str(case["nodes"]) != environ["RECIPE_NNODES"]
        or str(case["width"]) != environ["RECIPE_PPU_COUNT"]
    ):
        raise ValueError("evidence contract differs from the approved execution")
    if tier == "e2e_perf":
        validate_deployment_name(case["deployment"])
        if case["nodes"] > MAX_PD_NODES or case["width"] > (
            16 if case["board"] == "OAM-810E" else 8
        ):
            raise ValueError("invalid performance allocation")
        profile = case["golden_profile"]
        if profile is not None and (
            not isinstance(profile, str)
            or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", profile)
        ):
            raise ValueError("invalid performance profile")
    if tier == "light_perf":
        _check_light_plan(case["light"], environ)
    key = case.get("golden_model_key")
    if key is not None and (
        not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", key)
    ):
        raise ValueError("invalid planned golden key")
    if any(
        parent.is_symlink()
        for parent in (
            *policy_path.parents[:4],
            policy_path.parents[2] / "golden",
        )
    ):
        raise ValueError("symlink in evidence inputs")
    return case


def _policy_header(policy_path: Path, *, with_golden: bool = False) -> dict[str, str]:
    if policy_path.is_symlink() or not policy_path.is_file():
        raise ValueError("invalid policy path")
    planned = _planned_case(policy_path)
    if planned is not None:
        is_810e = planned["board"] == "OAM-810E"
        return {
            "hardware": "zhenwu_810e" if is_810e else "zhenwu_m890",
            "expected_board": planned["board"],
            "chip": "810e" if is_810e else "890p",
            "variant": "",
            "golden_model_key": planned.get("golden_model_key") or "",
            "accuracy": planned.get("accuracy"),
        }
    scalars = _extract_top_scalars(policy_path.read_text(encoding="utf-8"))
    recipe_rel = scalars.get("recipe", "")
    variant = scalars.get("variant") or "default"
    hardware = scalars.get("hardware")
    golden_key = None
    # Legacy board-only checks can run with just the policy directory staged.
    if hardware is None or with_golden or "golden_model_key" in scalars:
        asset, fields = _recipe_variant_metadata(
            _read_recipe(policy_path, recipe_rel), variant
        )
        golden_key = scalars.get("golden_model_key", asset)
        if golden_key is not None and not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]*", golden_key
        ):
            raise ValueError("invalid policy golden_model_key")
        board = fields.get("hardware")
        if board is None:
            # Mirror serving precision inference for hardware-neutral variants.
            precision = fields.get("precision", "").lower()
            if precision == "bf16":
                board = hardware or "zhenwu_m890"
            elif re.fullmatch(
                r"int8|w[48]a8_int8(?:_[a-z0-9]+)?|mxfp4_w4a16|int4_w4a16", precision
            ):
                board = "zhenwu_810e"
            elif re.fullmatch(
                r"(?:mx)?fp4(?:_fp8)?|fp8(?:_[a-z0-9]+)?|w4a4_mxfp4|w8a8_fp8", precision
            ):
                board = "zhenwu_m890"
            else:
                raise ValueError("unknown recipe precision")
        if hardware is not None and hardware != board:
            raise ValueError("policy hardware conflicts with recipe variant")
        hardware = board
    if hardware not in {"zhenwu_m890", "zhenwu_810e"}:
        raise ValueError("invalid recipe hardware")
    return {
        "hardware": hardware,
        "expected_board": "OAM-810E" if hardware == "zhenwu_810e" else "ZW-M890P",
        "chip": "810e" if hardware == "zhenwu_810e" else "890p",
        "recipe": recipe_rel,
        "variant": variant,
        "golden_model_key": golden_key or "",
    }


def _policy_contract(policy_path: Path) -> dict[str, object]:
    header = _policy_header(policy_path, with_golden=True)
    chip = header["chip"]
    variant = header["variant"]
    repo_root = policy_path.resolve().parents[4]
    golden_key = header["golden_model_key"] or None
    golden_path: Path | None = None
    expected_golden_score: float | None = None
    if golden_key:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", golden_key):
            raise ValueError("invalid recipe golden key")
        candidate = repo_root / "test/ppu/golden" / f"accuracy_{golden_key}_{chip}.json"
        if candidate.is_symlink():
            raise ValueError("symlink golden file is forbidden")
        if candidate.exists():
            if not candidate.is_file() or candidate.stat().st_size > 65536:
                raise ValueError("invalid golden file")
            doc = json.loads(candidate.read_text(encoding="utf-8"))
            score = doc.get("score") if isinstance(doc, dict) else None
            if (
                not isinstance(doc, dict)
                or doc.get("schema_version") != 2
                or doc.get("chip") != chip
                or doc.get("model") != golden_key
                or type(score) not in (int, float)
                or not math.isfinite(score)
                or not 0 <= score <= 1
            ):
                raise ValueError("invalid checked-in golden file")
            golden_path = candidate
            expected_golden_score = float(score)
    # A tested revision can tighten its accuracy band, never widen it.
    band = 0.02
    if os.environ.get("TIER") == "model_sanity" and "accuracy" in header:
        gate = header["accuracy"]
        if expected_golden_score is None:
            raise ValueError(
                "planned Model Sanity requires a checked-in accuracy golden"
            )
        elif (
            type(gate) is not dict
            or set(gate) != {"score", "band"}
            or type(gate["score"]) not in (int, float)
            or not math.isclose(gate["score"], expected_golden_score, rel_tol=1e-12)
            or type(gate["band"]) not in (int, float)
            or not 0 <= gate["band"] <= band
            or doc.get("tolerance") != {"mode": "band", "abs": gate["band"]}
        ):
            raise ValueError("accuracy gate differs from checked-in golden")
        else:
            band = gate["band"]
    return {
        "hardware": header["hardware"],
        "expected_board": header["expected_board"],
        "chip": chip,
        "variant": variant,
        "golden_model_key": golden_key,
        "golden_path": golden_path,
        "expected_golden_score": expected_golden_score,
        "accuracy_band": band,
    }


def _yaml_block(text, key):
    lines = [
        line
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    indent = min((len(line) - len(line.lstrip()) for line in lines), default=0)
    _extract_top_scalars("\n".join(line[indent:] for line in lines))
    keys = {" " * indent + name + ":" for name in (key, f'"{key}"', f"'{key}'")}
    matches = [
        i for i, line in enumerate(lines) if line.partition(" #")[0].rstrip() in keys
    ]
    if len(matches) != 1:
        raise ValueError("missing or ambiguous performance policy block")
    start = matches[0] + 1
    end = next(
        (
            i
            for i in range(start, len(lines))
            if len(lines[i]) - len(lines[i].lstrip()) <= indent
        ),
        len(lines),
    )
    children = lines[start:end]
    width = min((len(line) - len(line.lstrip()) for line in children), default=0)
    return "\n".join(line[width:] for line in children)


def _performance_yaml_scalars(text, blocks=()):
    fields = _extract_top_scalars(text)
    parent = None
    for line in text.splitlines():
        if "\t" in line:
            raise ValueError("invalid performance policy indentation")
        if line.startswith(" "):
            if parent not in blocks or fields[parent] != "":
                raise ValueError("unexpected nested performance policy field")
            continue
        match = re.fullmatch(r"([A-Za-z0-9_]+):\s*(.*)", line)
        if match is None:
            raise ValueError("invalid performance policy field")
        parent, raw = match.groups()
        raw = raw.split(" #", 1)[0].strip()
        try:
            fields[parent] = json.loads(raw)
        except ValueError:
            fields[parent] = (
                raw[1:-1] if re.fullmatch(r"'[A-Za-z0-9_.-]*'", raw) else raw
            )
    return fields


def _performance_nodes(text):
    """Read the node-to-integer-map subset on stdlib-only trusted hosts."""
    nodes = {}
    text = "\n".join(line.partition(" #")[0].rstrip() for line in text.splitlines())
    for item in re.split(r"\n(?=\S)", text):
        name, _, raw = item.partition(":")
        key = re.fullmatch(r"""(['"]?)([a-z0-9][a-z0-9-]*)\1""", name.rstrip())
        if (
            not key
            or key[2] in nodes
            or len(nodes) >= MAX_PD_NODES
            or (not key[1] and not raw.startswith((" ", "\n")))
        ):
            raise ValueError("invalid performance allocation node")
        body = raw.strip()
        if body.startswith("{") and body.endswith("}"):
            fields = body[1:-1].strip().removesuffix(",").split(",")
        elif raw.lstrip(" ").startswith("\n"):
            fields = raw.splitlines()[1:]
            if len({len(f) - len(f.lstrip(" ")) for f in fields}) != 1:
                raise ValueError("invalid performance allocation indentation")
        else:
            raise ValueError("invalid performance allocation mapping")

        node = {}
        for field in fields:
            field_key, _, value = field.strip().partition(":")
            attr = re.fullmatch(r"""(['"]?)(rank|devices)\1""", field_key.rstrip())
            if (
                not attr
                or attr[2] in node
                or (not attr[1] and not value.startswith(" "))
                or not re.fullmatch(r"0|[1-9][0-9]*", value.strip())
            ):
                raise ValueError("invalid performance allocation field")
            node[attr[2]] = int(value)
        if node.keys() != {"rank", "devices"}:
            raise ValueError("incomplete performance allocation")
        nodes[key[2]] = node
    return nodes


class _PerformanceContract(NamedTuple):
    deployment: str
    allocation: tuple[int, int]
    expected: set[tuple[str, int, int, int]]
    golden: dict
    workloads: dict


def _planned_performance(case):
    if type(case["stages"]) is not list or not 1 <= len(case["stages"]) <= 32:
        raise ValueError("invalid planned stages")
    workloads, expected = {}, set()
    for stage in case["stages"]:
        if type(stage) is not dict or set(stage) != BENCH_WORKLOAD_FIELDS | {
            "id",
            "repeats",
        }:
            raise ValueError("invalid planned stage fields")
        name, repeats = stage["id"], stage["repeats"]
        if (
            type(name) is not str
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", name)
            or name in workloads
            or type(repeats) is not int
            or not 1 <= repeats <= 10
        ):
            raise ValueError("invalid planned stage identity")
        workload = {k: stage[k] for k in BENCH_WORKLOAD_FIELDS}
        validate_performance_workload(workload)
        workloads[name] = workload
        for concurrency in workload["concurrencies"]:
            for repeat in range(1, repeats + 1):
                expected.add((name, concurrency, workload["request_count"], repeat))
    return expected, workloads


def _local_performance(policy_path, chip):
    policy_text = policy_path.read_text(encoding="utf-8")
    tier = _yaml_block(_yaml_block(policy_text, "tiers"), "e2e_perf")
    settings = _performance_yaml_scalars(tier, blocks={"stages"})
    allowed = {"deployment", "stages", "golden_profile"}
    if settings.get("stages") != "" or settings.keys() - allowed:
        raise ValueError("invalid performance policy fields")
    deployment = settings.get("deployment")
    validate_deployment_name(deployment)
    profile = settings.get("golden_profile")
    if "golden_profile" in settings and (
        not isinstance(profile, str)
        or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", profile)
    ):
        raise ValueError("invalid performance Golden profile")
    recipe = _read_recipe(policy_path, _extract_top_scalars(policy_text)["recipe"])
    pd = _yaml_block(_yaml_block(recipe, "deployments"), deployment)
    cache = _extract_top_scalars(pd).get("cache", "enabled")
    nodes = _performance_nodes(_yaml_block(pd, "nodes"))
    ranks = {node["rank"] for node in nodes.values()}
    widths = {node["devices"] for node in nodes.values()}
    if ranks != set(range(len(nodes))) or len(widths) != 1:
        raise ValueError("invalid performance allocation")
    width = widths.pop()
    if not 1 <= width <= (16 if chip == "810e" else 8):
        raise ValueError("invalid performance allocation")
    stages = _yaml_block(tier, "stages")
    records = re.split(r"(?m)^- ", stages)
    if records[0]:
        raise ValueError("invalid performance stages")
    expected, workloads = set(), {}
    stage_fields = BENCH_WORKLOAD_FIELDS | {"kind", "timeout_s", "repeats"}
    for record in records[1:]:
        lines = record.splitlines()
        if (
            not lines
            or not lines[0].startswith("id: ")
            or any(not line.startswith("  ") for line in lines[1:])
        ):
            raise ValueError("invalid performance stage entry")
        stage_id = _performance_yaml_scalars(lines[0])["id"]
        body = "\n".join(line[2:] for line in lines[1:])
        fields = _performance_yaml_scalars(body, blocks={"input", "concurrencies"})
        if set(fields) != stage_fields or fields["kind"] != "bench":
            raise ValueError("invalid performance stage fields")
        if (
            type(stage_id) is not str
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", stage_id)
            or stage_id in workloads
        ):
            raise ValueError("invalid or duplicate performance stage ID")
        if fields["input"] != "":
            raise ValueError("performance input must be a scoped mapping")
        fields["input"] = _performance_yaml_scalars(_yaml_block(body, "input"))
        if fields["concurrencies"] == "":
            entries = _yaml_block(body, "concurrencies").splitlines()
            if any(not re.fullmatch(r"- [0-9]+", entry) for entry in entries):
                raise ValueError("invalid performance concurrency list")
            fields["concurrencies"] = [int(entry[2:]) for entry in entries]
        workload = {key: fields[key] for key in BENCH_WORKLOAD_FIELDS}
        validate_performance_workload(workload)
        if workload["cache"] != cache:
            raise ValueError("performance workload cache conflicts with deployment")
        requests, repeats = fields["request_count"], fields["repeats"]
        if (
            type(fields["timeout_s"]) is not int
            or fields["timeout_s"] <= 0
            or type(repeats) is not int
            or not 1 <= repeats <= 10
        ):
            raise ValueError("invalid performance timeout or repeats")
        workloads[stage_id] = workload
        for concurrency in fields["concurrencies"]:
            for repeat in range(1, repeats + 1):
                expected.add((stage_id, concurrency, requests, repeat))
    return deployment, profile, (len(nodes), width), expected, workloads


def _performance_contract(policy_path) -> _PerformanceContract:
    contract = _policy_contract(policy_path)
    key = contract["golden_model_key"]
    if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", key):
        raise ValueError("invalid performance golden key")
    planned = _planned_case(policy_path)
    if planned is None:
        deployment, profile, allocation, expected, workloads = _local_performance(
            policy_path, contract["chip"]
        )
    else:
        deployment = planned["deployment"]
        profile = planned["golden_profile"]
        allocation = (planned["nodes"], planned["width"])
        expected, workloads = _planned_performance(planned)
    if not expected or len(expected) > 32:
        raise ValueError("invalid performance sample count")
    suffix = f"_{profile}" if profile else ""
    path = (
        policy_path.resolve().parents[4]
        / "test/ppu/golden"
        / f"performance_{key}_{contract['chip']}{suffix}.json"
    )
    golden = load_performance_golden(path, model=key, chip=contract["chip"])
    if set(golden["performance"]) != set(workloads):
        raise ValueError("invalid checked-in performance Golden stages")
    if planned is not None and (
        type(planned["limits"]) is not dict
        or planned["limits"].keys() != workloads.keys()
    ):
        raise ValueError("invalid planned performance limits")
    for stage_id, reference in golden["performance"].items():
        if type(reference) is not dict or set(reference) != {"workload", "metrics"}:
            raise ValueError("invalid performance golden stage fields")
        validate_performance_workload(reference["workload"])
        if reference["workload"] != workloads[stage_id]:
            raise ValueError("performance Golden workload does not match policy")
        validate_performance_golden_metrics(
            reference["metrics"], workloads[stage_id]["engine"]
        )
        if planned is not None:
            approved = performance_limits(reference["metrics"])
            limits = planned["limits"][stage_id]
            if (
                type(limits) is not dict
                or limits.keys() != approved.keys()
                or any(
                    type(x) not in (int, float) or not 0 < x < math.inf
                    for x in limits.values()
                )
                or not within_limits(
                    limits,
                    {
                        name: bound
                        for name, bound in approved.items()
                        if not math.isclose(limits[name], bound, rel_tol=1e-12)
                    },
                )
            ):
                raise ValueError("invalid or weaker planned performance limits")
    return _PerformanceContract(deployment, allocation, expected, golden, workloads)


def _validate_performance(payload, policy_path):
    passing = payload["outcome"] == "pass"
    if payload.get("collection", "e2e_perf") != "e2e_perf":
        raise ValueError("invalid performance collection")
    if "ppu_count" in payload and (
        type(payload["ppu_count"]) is not int or not 1 <= payload["ppu_count"] <= 16384
    ):
        raise ValueError("invalid total PPU count")
    samples = payload.get("performance", [])
    if type(samples) is not list or len(samples) > 32:
        raise ValueError("invalid performance samples")
    if "deployment" in payload:
        validate_deployment_name(payload["deployment"])
    if not passing and not samples:
        # A startup failure can precede the runner's deployment summary.
        plan = _planned_case(policy_path)
        if (
            plan is not None
            and "deployment" in payload
            and payload["deployment"] != plan["deployment"]
        ):
            raise ValueError("unexpected performance deployment")
        return
    contract = _performance_contract(policy_path)
    plan = _planned_case(policy_path)
    if payload.get("ppu_count") != math.prod(contract.allocation):
        raise ValueError("performance allocation does not match policy")
    if payload.get("deployment") != contract.deployment:
        raise ValueError("performance result deployment does not match policy")
    seen = set()
    for sample in samples:
        if type(sample) is not dict or set(sample) != {
            "id",
            "concurrency",
            "requests",
            "repeat",
            "workload",
            "metrics",
            "golden_passed",
        }:
            raise ValueError("invalid performance sample")
        if not isinstance(sample["id"], str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", sample["id"]
        ):
            raise ValueError("invalid performance stage ID")
        if any(
            type(sample[key]) is not int or not 1 <= sample[key] <= limit
            for key, limit in (
                ("concurrency", 4096),
                ("requests", 100000),
                ("repeat", 10),
            )
        ):
            raise ValueError("invalid performance sample identity")
        identity = (
            sample["id"],
            sample["concurrency"],
            sample["requests"],
            sample["repeat"],
        )
        if identity in seen or identity not in contract.expected:
            raise ValueError("duplicate or unconfigured performance sample")
        seen.add(identity)
        validate_performance_workload(sample["workload"])
        reference = contract.golden["performance"][sample["id"]]
        if (
            sample["workload"] != contract.workloads[sample["id"]]
            or sample["workload"] != reference["workload"]
        ):
            raise ValueError(
                "performance sample workload does not match policy and Golden"
            )
        metrics = sample["metrics"]
        rules = reference["metrics"]
        if (
            type(sample["golden_passed"]) is not bool
            or type(metrics) is not dict
            or metrics.keys() != rules.keys()
            or any(
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value <= 0
                for value in metrics.values()
            )
        ):
            raise ValueError("invalid performance metrics")
        if "ppu_count" not in payload or not math.isclose(
            metrics["output_throughput_per_ppu"] * payload["ppu_count"],
            metrics["output_throughput"],
            rel_tol=1e-9,
        ):
            raise ValueError("incorrect total PPU normalization")
        if passing or sample["golden_passed"]:
            # The Actions JSON transport can round a planned bound. Enforce both.
            if not within_limits(metrics, performance_limits(rules)) or (
                plan is not None
                and not within_limits(metrics, plan["limits"][sample["id"]])
            ):
                raise ValueError("performance golden gate failed")
            if not sample["golden_passed"]:
                raise ValueError("performance sample did not meet gate")
    if passing and seen != contract.expected:
        raise ValueError("passing performance result lacks configured samples")


def validate(payload):
    if type(payload) is not dict:
        raise ValueError("invalid result")
    if payload.get("schema") == LEGACY_SCHEMA:
        validate_legacy(payload)
        return
    meta = {
        "schema",
        "model",
        "tier",
        "source_sha",
        "runtime_image",
        "runtime_versions",
        "route",
        "failure_phase",
        "private_retention",
        "recipe_tree_sha256",
    }
    tier = payload.get("tier")
    if "board" in payload:
        if payload["board"] != "OAM-810E":
            raise ValueError("unexpected Recipe board")
        meta.add("board")
    planned_light = tier == "light_perf" and "PPU_CI_CASE_CONTRACT" in os.environ
    tier_fields = {
        "fast_sanity": FAST,
        "model_sanity": NIGHTLY,
        "e2e_perf": PERFORMANCE,
        "light_perf": {"case_status", "throughput"}
        if planned_light
        else {"case_status"},
        "unit_test": {"failed_tests"},
    }.get(tier)
    base_fields = BASE - {"sse_verified"} if tier == "e2e_perf" else BASE
    if tier_fields is None or set(payload) - (meta | base_fields | tier_fields):
        raise ValueError("unexpected result field")
    policy_path = _model_policy_root() / f"{payload['model']}.yaml"
    if (
        payload["schema"] != "ppu-sanity/v1"
        or not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", payload["model"])
        or not (
            re.fullmatch(r"ppu-unit-(?:810e-)?[0-3]", payload["model"])
            if tier == "unit_test"
            else policy_path.is_file()
        )
        or payload["route"] not in ALLOWED_ROUTES
        or not re.fullmatch(r"[0-9a-f]{40}", payload["source_sha"])
        or payload["outcome"] not in {"pass", "fail"}
        or type(payload["private_retention"]) is not bool
    ):
        raise ValueError("invalid run identity")
    if tier == "model_sanity":
        contract = _policy_contract(policy_path)
        expected_board = contract["expected_board"]
        expected_golden_score = contract["expected_golden_score"]
    elif tier == "unit_test":
        expected_board = (
            "OAM-810E" if payload["model"].startswith("ppu-unit-810e-") else "ZW-M890P"
        )
        expected_golden_score = None
        failures = payload.get("failed_tests", [])
        if (
            not isinstance(failures, list)
            or any(
                not isinstance(case, str)
                or len(case) > 256
                or not TEST_CASE.fullmatch(case)
                for case in failures
            )
            or len(failures) != len(set(failures))
            or (failures and payload["outcome"] == "pass")
        ):
            raise ValueError("invalid PPU unit test failures")
    else:
        expected_board = _policy_header(policy_path)["expected_board"]
        expected_golden_score = None
    if payload.get("board", "ZW-M890P") != expected_board:
        raise ValueError("unexpected Recipe board for policy hardware")
    for key in ("recipe_tree_sha256", "config_digest"):
        if key in payload and not re.fullmatch(r"[0-9a-f]{64}", payload[key]):
            raise ValueError("invalid digest")
    if "runtime_image" in payload and not re.fullmatch(
        r"@sha256:[0-9a-f]{64}", payload["runtime_image"]
    ):
        raise ValueError("invalid image identity")
    if "runtime_versions" in payload:
        versions = payload["runtime_versions"]
        if (
            type(versions) is not dict
            or not versions
            or set(versions) - VERSION_KEYS
            or any(
                type(val) is not str or not VERSION_RE.fullmatch(val)
                for val in versions.values()
            )
        ):
            raise ValueError("invalid runtime versions")
    for key in (
        "queue_s",
        "cold_start_s",
        "eval_s",
        "bench_s",
        "gsm8k_score",
        "golden_score",
    ):
        if key in payload:
            number = payload[key]
            ceiling = 1 if "score" in key else 86400
            if (
                type(number) not in (int, float)
                or not math.isfinite(number)
                or not 0 <= number <= ceiling
            ):
                raise ValueError("invalid numeric evidence")
    for key in (
        "parser_checked",
        "sse_verified",
        "accuracy_within_band",
        "baseline_established",
        "kv_gauge_zero_verified",
        "c1_passed",
        "c16_passed",
    ):
        if key in payload and type(payload[key]) is not bool:
            raise ValueError("invalid Boolean evidence")
    for key, allowed in {
        "layer_override": (None, 2),
        "fallback_reason": ("server_exit", "readiness_timeout"),
        "cache_mode": ("sanity_throughput_guard",),
        "failure_phase": (*sorted(PHASES), "unknown"),
    }.items():
        if key in payload and payload[key] not in allowed:
            raise ValueError("invalid status")
    if "gsm8k_count" in payload and (
        type(payload["gsm8k_count"]) is not int or payload["gsm8k_count"] != 1319
    ):
        raise ValueError("invalid GSM8K count")
    if "gsm8k_correct" in payload and (
        type(payload["gsm8k_correct"]) is not int
        or not 0 <= payload["gsm8k_correct"] <= 1319
    ):
        raise ValueError("invalid correct count")
    if tier == "light_perf" and "case_status" in payload:
        cases = payload["case_status"]
        if (
            not isinstance(cases, dict)
            or not cases
            or any(
                not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,127}", name)
                or type(passed) is not bool
                for name, passed in cases.items()
            )
        ):
            raise ValueError("invalid light performance evidence")
    if planned_light:
        _check_light_results(payload, _planned_case(policy_path)["light"])
    if payload["outcome"] == "pass" and tier in {"light_perf", "unit_test"}:
        required = (meta - {"failure_phase", "runtime_versions"}) | {
            "queue_s",
            "outcome",
        }
        if tier == "light_perf":
            required.add("case_status")
        if (
            not required <= payload.keys()
            or "failure_phase" in payload
            or not payload["private_retention"]
            or (tier == "light_perf" and not all(payload["case_status"].values()))
            or (
                payload["route"] == "prebuilt-image"
                and "sglang" not in payload.get("runtime_versions", {})
            )
        ):
            raise ValueError(f"passing {tier} result lacks evidence")
    if tier == "model_sanity" and expected_golden_score is None:
        if (
            payload.get("baseline_established") is True
            or "golden_score" in payload
            or "accuracy_within_band" in payload
        ):
            raise ValueError(
                "missing checked-in golden cannot claim a golden comparison"
            )
    if tier == "e2e_perf":
        _validate_performance(payload, policy_path)
    if payload["outcome"] == "pass" and tier in {
        "fast_sanity",
        "model_sanity",
        "e2e_perf",
    }:
        collecting_baseline = (
            tier == "model_sanity"
            and expected_golden_score is None
            and expected_board == "OAM-810E"
            and payload.get("baseline_established") is False
        )
        if (
            tier == "model_sanity"
            and expected_golden_score is None
            and not collecting_baseline
        ):
            raise ValueError("missing checked-in golden for model_sanity")
        required = (
            (meta - {"failure_phase", "runtime_versions"})
            | base_fields
            | (tier_fields - {"fallback_reason"})
        )
        if payload["route"] == "prebuilt-image":
            required = required | {"runtime_versions"}
        comparison_fields = {"golden_score", "accuracy_within_band"}
        if collecting_baseline:
            required -= comparison_fields
        if (
            not required.issubset(payload)
            or "failure_phase" in payload
            or not all(
                payload[key]
                for key in (
                    ("private_retention", "parser_checked")
                    if tier == "e2e_perf"
                    else ("private_retention", "parser_checked", "sse_verified")
                )
            )
        ):
            raise ValueError("passing result lacks evidence")
        if (
            payload["route"] == "prebuilt-image"
            and "sglang" not in payload["runtime_versions"]
        ):
            raise ValueError("prebuilt-image pass lacks sglang version fingerprint")
        if (
            tier == "fast_sanity"
            and "fallback_reason" in payload
            and payload["layer_override"] is not None
        ):
            raise ValueError("fallback result retained a layer override")
        if tier == "model_sanity" and (
            not all(
                payload[key]
                for key in (
                    "kv_gauge_zero_verified",
                    "c1_passed",
                    "c16_passed",
                )
            )
            or payload["gsm8k_correct"] != round(payload["gsm8k_score"] * 1319)
        ):
            raise ValueError("passing nightly result did not meet gate")
        if collecting_baseline:
            if comparison_fields & payload.keys():
                raise ValueError(
                    "baseline collection must not claim a golden comparison"
                )
        elif tier == "model_sanity" and (
            not payload["baseline_established"]
            or not payload["accuracy_within_band"]
            or not math.isclose(
                payload["golden_score"],
                expected_golden_score,
                rel_tol=0.0,
                abs_tol=1e-9,
            )
            or abs(payload["gsm8k_score"] - expected_golden_score)
            > contract["accuracy_band"]
        ):
            raise ValueError("passing nightly result did not meet golden gate")


def _mtp_rows(throughput):
    for name, result in sorted(throughput.items()):
        if result["metric"] == STEADY_STATE_METRIC:
            for row in result["rows"]:
                yield name, row


def write_light_perf_throughput(output, throughput):
    collecting = [
        name
        for name, data in sorted(throughput.items())
        if data.get("baseline_established") is False
    ]
    if collecting:
        output.write(
            "**Baseline collection only.** No regression threshold was applied to "
            + ", ".join(f"`{name}`" for name in collecting)
            + ".\n\n"
        )
    output.write(
        "| Case | Batch size | Input tokens | Output tokens | Metric | Throughput (token/s) |\n"
        "| --- | ---: | ---: | ---: | --- | ---: |\n"
    )
    for name, result in sorted(throughput.items()):
        for row in result["rows"]:
            output.write(
                f"| `{name}` | {row['batch_size']} | {row['input_len']} | "
                f"{row['output_len']} | `{result['metric']}` | {row['tokens_per_s']:.2f} |\n"
            )
    output.write("\n")
    mtp_rows = list(_mtp_rows(throughput))
    if mtp_rows:
        output.write(
            "### Speculative decoding\n\n"
            "| Case | Input tokens | Samples | Output (token/s) | Mean accept length | "
            "Draft acceptance | Steady-state window (s) |\n"
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n"
        )
        for name, row in mtp_rows:
            output.write(
                f"| `{name}` | {row['input_len']} | {row['samples']} | "
                f"{row['output_throughput']:.2f} | {row['acc_length']:.3f} | "
                f"{row['spec_accept_rate']:.2%} | {row['steady_state_window_s']:.3f} |\n"
            )
        output.write("\n")


def _check_light_plan(cases, environ):
    selected = environ.get("PPU_CI_LIGHT_PERF_CASE_IDS", "").split()
    if (
        type(cases) is not dict
        or not cases
        or (selected and set(selected) != cases.keys())
    ):
        raise ValueError("Light Perf cases differ from selection")
    for name, gate in cases.items():
        if type(gate) is not dict:
            raise ValueError("invalid Light Perf case")
        collecting = gate.get("baseline_established") is False
        fields = {"metric", "batch_size", "output_len", "minimum"}
        if collecting:
            fields.add("baseline_established")
        if (
            not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,127}", name)
            or set(gate) != fields
            or gate["metric"] not in LIGHT_PERF_THROUGHPUT_METRICS
            or any(
                type(gate[k]) is not int or gate[k] <= 0
                for k in ("batch_size", "output_len")
            )
            or type(gate["minimum"]) is not dict
            or not gate["minimum"]
            or any(
                not re.fullmatch(r"[1-9][0-9]*", length)
                or type(bound) not in (int, float)
                or (bound != 0 if collecting else not 0 < bound < math.inf)
                for length, bound in gate["minimum"].items()
            )
        ):
            raise ValueError("invalid planned Light Perf threshold")


def _check_light_results(payload, cases):
    measured = payload.get("throughput", {})
    status = payload.get("case_status", {})
    if "throughput" in payload:
        validate_light_perf_throughput(measured, status)
    if status.keys() - cases.keys() or (
        payload["outcome"] == "pass" and status.keys() != cases.keys()
    ):
        raise ValueError("Light Perf result differs from selection")
    for name, passed in status.items():
        if not passed:
            continue
        gate, result = cases[name], measured.get(name)
        if (
            not result
            or result["metric"] != gate["metric"]
            or result.get("baseline_established") != gate.get("baseline_established")
            or len(result["rows"]) != len(gate["minimum"])
            or {str(row["input_len"]) for row in result["rows"]}
            != gate["minimum"].keys()
            or any(
                row["batch_size"] != gate["batch_size"]
                or row["output_len"] != gate["output_len"]
                or row["tokens_per_s"] <= 0
                or row["tokens_per_s"] < gate["minimum"][str(row["input_len"])]
                for row in result["rows"]
            )
        ):
            raise ValueError("missing or below-threshold Light Perf measurements")


def validate_light_perf_throughput(throughput, case_status):
    if (
        type(throughput) is not dict
        or not throughput
        or throughput.keys() - case_status.keys()
    ):
        raise ValueError("invalid Light Perf throughput cases")
    shape_fields = ("batch_size", "input_len", "output_len")
    for result in throughput.values():
        if (
            type(result) is not dict
            or set(result)
            not in (
                {"metric", "rows"},
                {"metric", "rows", "baseline_established"},
            )
            or (
                "baseline_established" in result
                and result["baseline_established"] is not False
            )
            or result["metric"] not in LIGHT_PERF_THROUGHPUT_METRICS
            or type(result["rows"]) is not list
            or not result["rows"]
        ):
            raise ValueError("invalid Light Perf throughput metric")
        steady = result["metric"] == STEADY_STATE_METRIC
        integer_fields = (*shape_fields, "samples") if steady else shape_fields
        value_fields = {"tokens_per_s"}
        if steady:
            value_fields.update(
                {"output_throughput", "acc_length", "steady_state_window_s"}
            )
        fields = {*integer_fields, *value_fields}
        if steady:
            fields.add("spec_accept_rate")
        for row in result["rows"]:
            if (
                type(row) is not dict
                or set(row) != fields
                or any(
                    type(row[key]) is not int or row[key] <= 0 for key in integer_fields
                )
                or any(
                    type(row[key]) not in (int, float)
                    or not 0 <= row[key] < math.inf
                    or (steady and row[key] == 0)
                    for key in value_fields
                )
                or (
                    steady
                    and (
                        type(row["spec_accept_rate"]) not in (int, float)
                        or not 0 <= row["spec_accept_rate"] <= 1
                    )
                )
            ):
                raise ValueError("invalid Light Perf throughput measurement")


def publish(payload, artifact, summary, console):
    payload = payload.copy()
    throughput = None
    if payload.get("tier") == "light_perf":
        throughput = payload.get("throughput")
        if "PPU_CI_CASE_CONTRACT" not in os.environ and throughput is not None:
            validate_light_perf_throughput(throughput, payload.get("case_status", {}))
            payload.pop("throughput")
    validate(payload)
    canonical = json.dumps(payload, sort_keys=True, allow_nan=False)
    artifact.parent.mkdir(parents=True, exist_ok=True)
    with artifact.open("x", encoding="utf-8") as output:
        output.write(canonical + "\n")
    with summary.open("a", encoding="utf-8") as output:
        title = (
            "PPU Single-Device Sanity"
            if payload["schema"] == LEGACY_SCHEMA
            else "PPU E2E Performance"
            if payload.get("tier") == "e2e_perf"
            else "PPU Recipe Sanity"
        )
        if payload.get("tier") == "light_perf":
            title = "PPU Light Performance"
        elif payload.get("tier") == "unit_test":
            title = "PPU Unit Tests"
        output.write(f"## {title}\n\n")
        if throughput is not None:
            write_light_perf_throughput(output, throughput)
        if payload.get("failed_tests"):
            output.write("### Failed tests\n\n")
            for case in payload["failed_tests"]:
                output.write(f"- `{case}`\n")
            output.write("\n")
        output.write("```json\n" + canonical + "\n```\n")
    print(canonical, file=console)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", nargs="?", type=Path)
    parser.add_argument("artifact", nargs="?", type=Path)
    parser.add_argument("summary", nargs="?", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--check-board", nargs=2, metavar=("MODEL_KEY", "BOARD"))
    parser.add_argument(
        "--check-pd-allocation",
        type=int,
        nargs=2,
        metavar=("NODES", "DEVICES_PER_NODE"),
    )
    parser.add_argument("--cluster-outcome", default=None)
    args = parser.parse_args()
    if args.check_pd_allocation is not None and args.check_board is None:
        parser.error("--check-pd-allocation requires --check-board")
    if args.check_board is not None:
        model_key, board = args.check_board
        try:
            if not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", model_key) or board not in {
                "ZW-M890P",
                "OAM-810E",
            }:
                raise ValueError("invalid board check arguments")
            policy_path = _model_policy_root() / f"{model_key}.yaml"
            if (
                os.environ.get("TIER") == "model_sanity"
                and "PPU_CI_CASE_CONTRACT" in os.environ
            ):
                contract = _policy_contract(policy_path)
            else:
                contract = _policy_header(policy_path)
            if contract["expected_board"] != board:
                raise ValueError("policy hardware mismatches requested board")
            if args.check_pd_allocation is not None and (
                board != "ZW-M890P"
                or args.check_pd_allocation[1] != 8
                or tuple(args.check_pd_allocation)
                != _performance_contract(policy_path).allocation
            ):
                raise ValueError("PD allocation mismatches selected deployment")
            if (
                args.check_pd_allocation is None
                and os.environ.get("TIER") == "e2e_perf"
                and "PPU_CI_CASE_CONTRACT" in os.environ
            ):
                _performance_contract(policy_path)
        except (ValueError, OSError, KeyError, RecursionError, TypeError):
            print("PPU board check rejected", file=sys.stderr)
            return 1
        return 0
    if args.source is None:
        parser.error("publishing requires a source result path")
    if not args.verify_only and (args.artifact is None or args.summary is None):
        parser.error("publishing requires the artifact and summary paths")
    try:
        size = args.source.stat().st_size
        if size > max(65536, MAX_UNIT_TEST_SUMMARY_BYTES) or args.source.is_symlink():
            raise ValueError("invalid result file")
        record = json.loads(args.source.read_text())
        if type(record) is not dict:
            raise ValueError("invalid result")
        limit = (
            65536
            if record.get("tier") == "e2e_perf"
            else MAX_UNIT_TEST_SUMMARY_BYTES
            if record.get("tier") == "unit_test"
            else 8192
        )
        if size > limit:
            raise ValueError("invalid result file")
        if args.verify_only:
            validate(record)
            if record["source_sha"] != os.environ["PPU_CI_SOURCE_SHA"]:
                raise ValueError("unmatched evidence source revision")
            if record["schema"] == LEGACY_SCHEMA:
                if record["board"] != os.environ["PPU_CI_BOARD"]:
                    raise ValueError("unmatched legacy board")
            else:
                if record.get("board", "ZW-M890P") != os.environ.get(
                    "PPU_CI_BOARD", "ZW-M890P"
                ):
                    raise ValueError("unmatched Recipe board")
                expected_model = os.environ.get("MODEL_KEY")
                expected_tier = os.environ.get("TIER")
                if args.cluster_outcome is not None and (
                    not expected_model or not expected_tier
                ):
                    raise ValueError("missing expected model or tier")
                if expected_model and record["model"] != expected_model:
                    raise ValueError("unmatched model key")
                if expected_tier and record["tier"] != expected_tier:
                    raise ValueError("unmatched recipe tier")
            if args.cluster_outcome is not None:
                if args.cluster_outcome not in {
                    "success",
                    "failure",
                    "cancelled",
                    "skipped",
                }:
                    raise ValueError("invalid cluster outcome")
                if args.cluster_outcome == "success" and record["outcome"] != "pass":
                    raise ValueError("cluster step succeeded without passing evidence")
        else:
            publish(record, args.artifact, args.summary, sys.stdout)
            # Keep the canonical artifact unchanged. Only these validated numeric
            # measurements and public case IDs belong in the Actions log.
            if record.get("tier") == "light_perf":
                for name, result in sorted((record.get("throughput") or {}).items()):
                    metric = result["metric"]
                    if metric == STEADY_STATE_METRIC:
                        label = "Light Perf MTP"
                    elif (
                        metric in ("input_throughput", "prefill_throughput")
                        and result.get("baseline_established") is False
                        and record["case_status"][name]
                    ):
                        label = "Light Perf Prefill"
                    else:
                        continue
                    for row in result["rows"]:
                        print(
                            label,
                            json.dumps(
                                {"case": name, "metric": metric, **row},
                                sort_keys=True,
                                allow_nan=False,
                            ),
                        )
    except (ValueError, OSError, KeyError, TypeError, OverflowError, RecursionError):
        print("PPU result rejected by the public evidence gate", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
