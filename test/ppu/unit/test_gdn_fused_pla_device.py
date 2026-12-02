# SPDX-License-Identifier: Apache-2.0
"""Opt-in production-backend equivalence, fallback and Graph integration tests."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

pytestmark = pytest.mark.skipif(os.getenv("SGLANG_TEST_GDN_FUSED_DEVICE") != "1",
                                reason="Device validation NOT_REQUESTED")


@pytest.fixture
def gdn_runner_case():
    from gdn_fused_pla_fixture import SailCase
    created = []
    def create(**kwargs):
        case = SailCase(**kwargs)
        created.append(case)
        return case
    yield create
    for case in reversed(created):
        case.context.restore()


@pytest.mark.parametrize("steps", [1, 3, 4, 5])
def test_switch_equivalence_with_complete_state(gdn_runner_case, steps):
    case = gdn_runner_case(steps=steps)
    case.check_switch()


@pytest.mark.parametrize("fallback,steps", [("old_wheel", 1), ("tuple", 1), ("fp16", 1),
                                           ("bf16_state", 3), ("bias", 1), ("envelope", 1),
                                           ("deduplicated_windows", 3), ("tree", 3), ("ragged", 3),
                                           ("replayssm", 1), ("mis", 3), ("tracking", 1)])
def test_fallback_has_one_state_update(gdn_runner_case, fallback, steps):
    case = gdn_runner_case(steps=steps, fallback=fallback)
    case.check_switch()


@pytest.mark.parametrize("steps", [1, 3, 4, 5])
@pytest.mark.parametrize("padding", ["all_live", "all_empty", "alternating", "empty_edges"])
def test_capture_replay_workspace_lifetime(gdn_runner_case, steps, padding):
    case = gdn_runner_case(steps=steps, padding=padding)
    receipt = case.check_graph()
    assert receipt["prepared"]


@pytest.mark.parametrize("fallback,steps", [("tuple", 1), ("fp16", 1), ("bias", 1),
                                           ("envelope", 1), ("deduplicated_windows", 3)])
@pytest.mark.parametrize("padding", ["all_live", "all_empty", "alternating", "empty_edges"])
def test_capture_fallback_slot_compatibility(gdn_runner_case, fallback, steps, padding):
    case = gdn_runner_case(steps=steps, fallback=fallback, padding=padding)
    receipt = case.check_graph()
    if fallback in ("tuple", "fp16", "bias"):
        assert receipt["prepared"], "Exercise private fused warmup slots before layer-level fallback"
    else:
        assert not receipt["prepared"], "Unsupported pools must not alter capture metadata"


@pytest.mark.parametrize("steps", [3, 4, 5])
def test_default_verify_window_pool_route(gdn_runner_case, steps):
    case = gdn_runner_case(steps=steps, fallback="deduplicated_windows")
    backend = case.check_switch()
    assert not case.x["conv_windows"].is_contiguous()
    assert backend.forward_metadata.gdn_fused_buffers is None
    assert case.trace["native_launch"] == 0 and case.trace["conv"] == 1


def test_runtime_error_after_launch_has_no_second_state_update(gdn_runner_case):
    case = gdn_runner_case(steps=1)
    case.reference()
    case.restore()
    backend = case.backend(True)
    backend.init_forward_metadata_in_graph(case.fb)
    native = backend.kernel_dispatcher.pla_fused.forward_out
    def fail_after_launch(**kwargs):
        result = native(**kwargs)
        assert int(result) == 1
        raise RuntimeError("injected post-launch failure")
    with case.tracing(backend):
        backend.kernel_dispatcher.pla_fused.forward_out = fail_after_launch
        with pytest.raises(RuntimeError, match="injected post-launch failure"):
            case.call(backend)
        assert case.trace["conv"] == 0 and case.trace["tuple_conv"] == 0
    case.check(backend.forward_metadata.gdn_fused_buffers.outputs[case.layer.layer_id])


def test_real_old_wheel_fallback_in_fresh_process():
    import sglang
    old_install = Path(os.environ["GDN_FUSED_OLD_PLA_INSTALL"])
    assert (old_install / "pla/decode/gdn/__init__.py").is_file()
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(old_install),
               str(Path(sglang.__file__).resolve().parents[1]), os.environ["GDN_FUSED_DEPENDENCIES"])))
    result = subprocess.run([sys.executable, str(Path(__file__).with_name("gdn_old_wheel_probe.py"))],
                            env=env, text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    print(result.stdout)
