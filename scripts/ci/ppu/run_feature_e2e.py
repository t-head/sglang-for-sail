"""Run a release feature's upstream assertions on the allocated PPU devices."""

import argparse
import importlib.util
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[3]
REG = "test/registered/"
DIFF = "python/sglang/multimodal_gen/test/single_test_file/"
# Feature, minimum device count, exact upstream pytest selections.
CASES = {
    "M02": (
        4,
        [REG + "e2e/models/test_inkling2_small_gb300.py::TestInkling2SmallGB300DSpark"],
    ),
    "M03": (1, [REG + "e2e/models/test_inkling2_mini.py::TestInkling2MiniDSpark"]),
    "M09": (1, [REG + "e2e/models/test_nemotron35_rerank.py::TestNemotron35Rerank"]),
    "M10": (1, [REG + "vlm/test_nemotron_parse_server.py::TestNemotronParseServer"]),
    "M15": (1, [DIFF + "test_lingbot_vla_v2.py::test_lingbot_vla_v2_http"]),
    "F09": (
        2,
        [
            REG
            + "disaggregation/test_disaggregation_basic.py::TestDisaggregationAccuracy::test_prefill_answers_one_token_request_alone"
        ],
    ),
    "F11": (
        4,
        [
            REG
            + "e2e/disaggregation/test_disaggregation_kv_cache_sharding.py::TestKVShardMooncakeStorage::test_storage_reload_after_prefill_restart"
        ],
    ),
    "F14a": (
        4,
        [
            REG
            + "ep/test_mooncake_ep_elastic_scale.py::TestMooncakeElasticEpScale::test_reserved_capacity_grows_twice_with_decode_graph"
        ],
    ),
    "F15": (
        1,
        [
            REG
            + "sessions/test_session_control.py::TestSessionControlMrope::test_fork_after_an_image_turn"
        ],
    ),
    "F18": (
        1,
        [
            REG
            + "e2e/cuda_graph/persistence/test_cuda_graph_persistence.py::TestFoundryGraphPersistence::test_"
            + method
            for method in (
                "restore_replays_every_archived_graph",
                "greedy_output_matches_native",
            )
        ],
    ),
    "F20": (
        1,
        [
            REG
            + "model_loading/test_weight_cache_daemon.py::TestWeightCacheDaemonTP1SmokeVmmFd"
        ],
    ),
    "F22": (
        1,
        [
            REG + "e2e/openai_server/test_synthid_watermark.py::" + cls
            for cls in ("TestSynthIDWatermark", "TestSynthIDWatermarkEagle3")
        ],
    ),
}


def run(feature, report):
    import torch

    from sglang.srt.utils.device import is_sail

    devices, nodes = CASES[feature]
    report.parent.mkdir(parents=True, exist_ok=True)
    if not is_sail() or torch.cuda.device_count() < devices:
        sys.exit(f"{feature} requires at least {devices} visible PPU(s)")
    if feature in {"M02", "M03"}:
        size = "SMALL" if feature == "M02" else "MINI"
        if not os.environ.get(f"INKLING2_{size}_PPU_ARGS"):
            sys.exit(
                f"{feature} blocked by G01: supply a validated Inkling relative-attention recipe"
            )
    if feature == "F18" and importlib.util.find_spec("foundry") is None:
        sys.exit("F18 requires an installed Foundry build matching the PPU runtime")
    with tempfile.TemporaryDirectory() as tmp:
        xml = Path(tmp) / "results.xml"
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-ra",
                f"--junitxml={xml}",
                *[str(ROOT / node) for node in nodes],
            ],
        )
        if xml.exists():
            report.write_bytes(xml.read_bytes())
        if result.returncode:
            return result.returncode
        cases = ElementTree.parse(xml).findall(".//testcase")
        if not cases or any(case.find("skipped") is not None for case in cases):
            sys.exit(
                f"{feature}: a missing or skipped assertion cannot verify this feature"
            )
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("feature", choices=CASES)
    parser.add_argument("--junitxml", type=Path, required=True)
    args = parser.parse_args()
    sys.exit(run(args.feature, args.junitxml))
