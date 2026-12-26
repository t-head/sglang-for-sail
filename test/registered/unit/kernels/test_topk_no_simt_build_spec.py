"""CPU-only build-spec tests for the SGLANG_DSA_TOPK_NO_SIMT opt-in.

The no-SIMT variant must be requested only on SAIL with the switch on, and
must carry its own JIT cache-key suffix so it never collides with the
default module (the cache key does not include compile flags).
"""

from __future__ import annotations

import importlib

import pytest

from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture()
def topk_mod(monkeypatch):
    import sglang.kernels.ops.attention.dsv4.topk as topk

    mod = importlib.reload(topk)  # reset cache_once per case
    captured = {}

    def fake_load_jit(*args, **kwargs):
        captured["args"] = args
        captured["cuda_cflags"] = kwargs.get("extra_cuda_cflags", [])
        return object()

    monkeypatch.setattr(mod, "load_jit", fake_load_jit)
    monkeypatch.setattr(mod, "make_cpp_args", lambda *a: ("cpp",))
    monkeypatch.setattr(mod, "is_arch_support_pdl", lambda: False)
    yield mod, captured
    envs.SGLANG_DSA_TOPK_NO_SIMT.set(False)
    importlib.reload(topk)


@pytest.mark.parametrize("sail", [True, False])
@pytest.mark.parametrize("switch", [True, False])
def test_prefill_bf16_build_spec(topk_mod, monkeypatch, sail, switch):
    mod, captured = topk_mod
    monkeypatch.setattr(mod, "is_sail", lambda: sail)
    envs.SGLANG_DSA_TOPK_NO_SIMT.set(switch)
    mod._jit_topk_prefill_bf16_module(2048)
    want = sail and switch
    assert ("nosimt" in captured["args"]) == want
    assert ("--no-simt" in captured["cuda_cflags"]) == want


@pytest.mark.parametrize("sail", [True, False])
@pytest.mark.parametrize("switch", [True, False])
def test_v2_build_spec(topk_mod, monkeypatch, sail, switch):
    mod, captured = topk_mod
    monkeypatch.setattr(mod, "is_sail", lambda: sail)
    envs.SGLANG_DSA_TOPK_NO_SIMT.set(switch)
    mod._jit_topk_v2_module()
    want = sail and switch
    # Current scope: the switch covers the shared v2 module as well; if the
    # follow-up narrows the scope to the BF16 prefill factory, flip `want`
    # to False here.
    assert ("nosimt" in captured["args"]) == want
    assert ("--no-simt" in captured["cuda_cflags"]) == want
