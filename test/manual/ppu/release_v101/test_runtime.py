import json
import os
import subprocess
import sys
import time
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import urlparse

import pytest
import requests
import torch
from release_http import counter, generate

ROOT = Path(__file__).resolve().parents[4]
MANUAL = {
    "kimi": ("accuracy/test_sail_kimi_k3_w4a16.py", 16),
    "qwen_tp": ("quant/test_qwen35_397b_a17b_sail_deepgemm_int8_tp.py", 8),
    "qwen_ep": ("ep/test_qwen35_397b_a17b_sail_deepgemm_int8_ep.py", 8),
    "dspark": ("moe/test_sail_dspark_deepep_dp_attention.py", 8),
}


@pytest.mark.parametrize("case", MANUAL)
def test_F04_sail_recipes(case, recipes, tmp_path):
    path, cards = MANUAL[case]
    if torch.cuda.device_count() < cards:
        pytest.skip(f"{case} requires {cards} allocated PPUs")
    model = recipes("F04")[case]
    report = tmp_path / "result.xml"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            str(ROOT / "test/manual" / path),
            f"--junitxml={report}",
        ],
        env={**os.environ, "MODEL_PATH": model},
        check=True,
    )
    cases = ET.parse(report).findall(".//testcase")
    assert cases and all(c.find("skipped") is None for c in cases)


def test_F06_dmtp_accept_and_reject(recipes, serve):
    from sglang.srt.hf_transformers import get_config
    from sglang.srt.speculative.dflash_utils import is_dmtp_draft_config

    spec = recipes("F06")
    assert is_dmtp_draft_config(get_config(spec["draft"], trust_remote_code=False))
    prompts = spec["prompts"]
    assert len(prompts) >= 2
    opts = dict(temperature=0, max_new_tokens=128)
    with serve(spec) as url:
        baseline = [
            generate(url, text=p, sampling_params=opts)["output_ids"] for p in prompts
        ]
    with serve(
        spec,
        [
            "--speculative-algorithm",
            "DFLASH",
            "--speculative-draft-model-path",
            spec["draft"],
            *spec.get("draft_args", []),
        ],
    ) as url:
        results = [generate(url, text=p, sampling_params=opts) for p in prompts]
    assert [r["output_ids"] for r in results] == baseline
    accepted = sum(r["meta_info"]["spec_num_correct_drafts"] for r in results)
    proposed = sum(r["meta_info"]["spec_num_proposed_drafts"] for r in results)
    assert 0 < accepted < proposed


def test_F10_nixl_unified_memory(recipes, monkeypatch):
    from sglang.test.server_fixtures import disaggregation_fixture
    from sglang.test.test_utils import find_available_port

    monkeypatch.setattr(
        disaggregation_fixture,
        "DEFAULT_URL_FOR_TEST",
        f"http://127.0.0.1:{find_available_port(34400)}",
    )
    from registered.disaggregation import test_disaggregation_unified_memory as suite

    from sglang.test.server_fixtures.disaggregation_fixture import (
        configure_nixl_pd_backend,
    )

    spec = recipes("F10")
    import unittest

    class NixlParity(suite.TestUnifiedMemoryDisaggregationMHA):
        model = spec["model"]

        @classmethod
        def setUpClass(cls):
            super().setUpClass()
            configure_nixl_pd_backend(cls)

    result = unittest.TestResult()
    unittest.TestSuite(
        unittest.defaultTestLoader.loadTestsFromTestCase(NixlParity)
    ).run(result)
    assert result.testsRun and not result.skipped and result.wasSuccessful(), (
        result.errors,
        result.failures,
        result.skipped,
    )


@pytest.mark.parametrize("backend", ["kvcr", "supernode"])
def test_F13_storage_hit_and_fallback(backend, recipes, serve):
    spec = recipes("F13")[backend]
    peer = spec["peer_url"].rstrip("/")
    assert urlparse(peer).hostname not in (
        "localhost",
        "127.0.0.1",
        "::1",
    ), "requires a dedicated peer on a second host"
    prefix = str(uuid.uuid4()) + " " + spec["prefix"]
    full = prefix + spec["tail"]
    assert prefix and spec["tail"]
    with serve(spec["baseline"]) as url:
        expected = generate(url, text=full)["output_ids"]

    def load(consumer, metric):
        with serve(consumer) as url:
            before = counter(url, **metric)
            output = generate(url, text=full)
            assert output["output_ids"] == expected
            assert output["meta_info"]["cached_tokens_details"]["storage"] > 0
            assert counter(url, **metric) > before

    before = counter(peer, **spec["write_metric"])
    generate(peer, text=prefix)
    deadline = time.monotonic() + 120
    while counter(peer, **spec["write_metric"]) <= before:
        assert time.monotonic() < deadline, "prefix was never written"
        time.sleep(1)
    load(spec["consumer"], spec["hit_metric"])
    assert spec["fallback_consumer"] != spec["consumer"], (
        "configure an unreachable peer on a new consumer"
    )
    load(spec["fallback_consumer"], spec["fallback_metric"])


def poll(url, path, headers, accept):
    deadline = time.monotonic() + 180
    while True:
        r = requests.get(url + path, headers=headers, timeout=15)
        assert r.status_code in (200, 503), r.text
        state = r.json()
        assert not state.get("last_error") and state.get("state") != "failed", state
        if accept(r.status_code, state):
            return state
        assert time.monotonic() < deadline, state
        time.sleep(0.5)


def test_F14b_shrink_during_decode(recipes, serve):
    from sglang.test.test_utils import ADMIN_HEADERS_FOR_TEST as headers
    from sglang.test.test_utils import ADMIN_LAUNCH_ARGS_FOR_TEST

    spec = recipes("F14b")
    assert spec["args"][spec["args"].index("--elastic-ep-backend") + 1] == "nixl"
    payload = {
        "text": "List all primes in order.",
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": 256,
            "ignore_eos": True,
        },
    }
    size = spec["target_ep_size"]
    with serve(spec, ADMIN_LAUNCH_ARGS_FOR_TEST) as url:
        expected = generate(url, **payload)["output_ids"]
        with requests.post(
            url + "/generate",
            json={**payload, "stream": True},
            stream=True,
            timeout=240,
        ) as response:
            response.raise_for_status()
            events = (
                json.loads(line[6:])
                for line in response.iter_lines()
                if line.startswith(b"data: ") and line != b"data: [DONE]"
            )
            first = next(events)
            assert first["meta_info"]["finish_reason"] is None
            result = requests.post(
                url + "/scale_elastic_ep",
                headers=headers,
                json={"new_ep_size": size},
                timeout=60,
            )
            result.raise_for_status()
            assert result.json()["old_ep_size"] > size
            ids = list(first["output_ids"])
            last = first
            for last in events:
                ids.extend(last["output_ids"])
            assert last["meta_info"]["finish_reason"] and ids == expected
        poll(
            url,
            "/is_scaling_elastic_ep",
            headers,
            lambda _, s: (
                not s.get("is_scaling_elastic_ep") and s["effective_ep_size"] == size
            ),
        )
        assert generate(url, **payload)["output_ids"] == expected


@pytest.mark.parametrize("mode", ["retract", "abort"])
def test_F16_checkpoint_restore(mode, recipes, serve):
    from sglang.test.test_utils import ADMIN_HEADERS_FOR_TEST as headers
    from sglang.test.test_utils import ADMIN_LAUNCH_ARGS_FOR_TEST

    spec = recipes("F16")
    assert any(
        flag in spec["args"] and int(spec["args"][spec["args"].index(flag) + 1]) > 1
        for flag in ("--tp-size", "--pp-size")
    )
    with serve(spec, [*ADMIN_LAUNCH_ARGS_FOR_TEST, "--enable-memory-saver"]) as url:
        probe = {"text": "Count the days in a week."}
        expected = generate(url, **probe)["output_ids"]
        started = requests.post(
            url + "/checkpoint/prepare",
            params={"mode": mode},
            headers=headers,
            timeout=30,
        )
        started.raise_for_status()
        poll(
            url,
            "/checkpoint/status",
            headers,
            lambda code, s: code == 200 and s["state"] == "prepared",
        )
        for _ in range(2):
            restored = requests.post(
                url + "/checkpoint/restore", headers=headers, timeout=45
            )
            restored.raise_for_status()
            poll(
                url,
                "/checkpoint/status",
                headers,
                lambda code, s: code == 503 and s["state"] == "running",
            )
        assert generate(url, **probe)["output_ids"] == expected
