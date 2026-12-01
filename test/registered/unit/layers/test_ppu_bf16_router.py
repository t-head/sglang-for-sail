"""Qwen4 main-model decode router opt-in scope."""

from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest

from sglang.srt.runtime_context import get_context, get_disagg
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def runtime_context():
    with get_context().override_server_args(model_path="dummy"):
        yield


@pytest.mark.parametrize(
    "model_type,ppu,mega,draft,role,expected",
    [
        ("qwen4_exp_text", True, True, False, "decode", True),
        ("qwen3_5_moe_text", True, True, False, "decode", False),
        ("qwen2_moe", True, True, False, "decode", False),
        (None, True, True, False, "decode", False),
        ("qwen4_exp_text", False, True, False, "decode", False),
        ("qwen4_exp_text", True, False, False, "decode", False),
        ("qwen4_exp_text", True, True, True, "decode", False),
        ("qwen4_exp_text", True, True, False, "prefill", False),
        ("qwen4_exp_text", True, True, False, "null", False),
    ],
)
def test_qwen4_decode_moe_scope(model_type, ppu, mega, draft, role, expected):
    from sglang.srt.models import qwen2_moe as q

    with (
        patch.object(q, "is_sail", return_value=ppu),
        get_disagg().override(disaggregation_mode=role),
    ):
        assert (
            q._use_ppu_decode_moe_optimizations(
                NS(model_type=model_type), is_nextn=draft, use_mega_moe=mega
            )
            is expected
        )


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
