"""Qwen4 PPU decode MoE scope and shared-gate model wiring."""

from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.runtime_context import get_context, get_disagg, get_exec
from sglang.test.ci.ci_register import register_cpu_ci, register_ppu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
register_ppu_ci(est_time=30, suite="extra-test-1-gpu-ppu")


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


@pytest.mark.parametrize("mode", ["DECODE", "TARGET_VERIFY", "EXTEND"])
@pytest.mark.parametrize("has_shared", [False, True])
@pytest.mark.parametrize("rows", [0, 4])
def test_mega_moe_model_forward_applies_shared_gate_once(mode, has_shared, rows):
    """Gate deferral must neither duplicate nor omit the model's shared output."""
    from sglang.srt.layers.moe import mega_moe as mega
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.models import qwen2_moe as q

    torch.manual_seed(17)

    class _Block(NS):
        _forward_mega_moe = q.Qwen2MoeSparseMoeBlock._forward_mega_moe
        _forward_shared_experts = q.Qwen2MoeSparseMoeBlock._forward_shared_experts

    block = _Block()
    block.shared_expert = (
        torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16) if has_shared else None
    )
    block.shared_expert_gate = torch.nn.Linear(4, 1, bias=False, dtype=torch.bfloat16)
    block.experts = NS()
    block.enable_shared_expert_fusion = False
    block._mega_hidden_size, block._mega_intermediate_size, block._mega_top_k = 4, 4, 1
    block.gate = lambda x: (x, None)
    block.topk = lambda x, logits: StandardTopKOutput(
        torch.ones(x.shape[0], 1), torch.zeros(x.shape[0], 1, dtype=torch.int64), logits
    )
    hidden = torch.randn(rows, 4, dtype=torch.bfloat16)
    batch = NS(forward_mode=getattr(ForwardMode, mode))

    def routed(experts, x, *args, **kwargs):
        return x * 0.5 + 1

    with (
        patch.object(mega, "is_mega_moe_experts_ready", return_value=True),
        patch.object(mega, "run_mega_routed_experts", side_effect=routed),
        patch.object(q, "use_intel_amx_backend", return_value=False),
        patch.object(q, "_is_hip", False),
        patch.object(q, "_is_npu", False),
    ):
        block._decode_shared_gate_fusion = False
        reference = block._forward_mega_moe(hidden, batch)
        block._decode_shared_gate_fusion = True
        actual = block._forward_mega_moe(hidden, batch)
        expected = routed(None, hidden)
        if has_shared:
            expected += torch.sigmoid(
                block.shared_expert_gate(hidden)
            ) * block.shared_expert(hidden)
    torch.testing.assert_close(reference, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "ppu,role,enabled,memory_saver,attn_tp,attn_cp,device_supported,expected",
    [
        (True, "decode", True, False, 1, 1, True, True),
        (True, "null", True, False, 1, 1, True, True),
        (True, "prefill", True, False, 1, 1, True, False),
        (True, "decode", False, False, 1, 1, True, False),
        (False, "decode", True, False, 1, 1, True, False),
        (True, "decode", True, True, 1, 1, True, False),
        (True, "decode", True, False, 2, 1, True, False),
        (True, "decode", True, False, 1, 2, True, False),
        (True, "decode", True, False, 1, 1, False, False),
    ],
)
def test_qwen4_mega_hc_declares_startup_weight_update_guard(
    monkeypatch,
    ppu,
    role,
    enabled,
    memory_saver,
    attn_tp,
    attn_cp,
    device_supported,
    expected,
):
    with (
        envs.SGLANG_SAIL_GATED_HC_MEGA.override(enabled),
        get_disagg().override(disaggregation_mode=role),
        get_exec().features.override(enable_memory_saver=memory_saver),
    ):
        _assert_hc_mega_startup(
            monkeypatch, expected, ppu, attn_tp, attn_cp, device_supported
        )


@pytest.mark.parametrize(
    "role,backend,bs,enabled,expected",
    [
        # An empty EnvBool value exercises the unset default.
        ("null", Backend.BREAKABLE, [1024], "", False),
        ("null", Backend.FULL, [1024], "", False),
        ("null", Backend.DISABLED, [1024], "", True),
        ("null", Backend.BREAKABLE, [], "", True),
        ("decode", Backend.BREAKABLE, [1024], "", True),
        ("prefill", Backend.BREAKABLE, [1024], "", False),
        ("null", Backend.BREAKABLE, [1024], "1", True),
        ("null", Backend.DISABLED, [1024], "0", False),
    ],
)
def test_hc_mega_prefill_graph_default(
    monkeypatch, role, backend, bs, enabled, expected
):
    """Colocated prefill graphs need memory otherwise held by packed HC weights."""
    graph = CudaGraphConfig(prefill=PhaseConfig(backend=backend, bs=bs))
    with (
        envs.SGLANG_SAIL_GATED_HC_MEGA.override(enabled),
        get_disagg().override(disaggregation_mode=role),
        get_exec().graph.override(cuda_graph_config=graph),
    ):
        _assert_hc_mega_startup(monkeypatch, expected)


def _assert_hc_mega_startup(
    monkeypatch, expected, ppu=True, attn_tp=1, attn_cp=1, device_supported=True
):
    from sglang.srt.model_executor.model_runner_components.weight_updater import (
        _unsupported_derived_weight_cache_error,
    )
    from sglang.srt.models import qwen4_exp as qwen

    def bare_model(model, *args):
        torch.nn.Module.__init__(model)
        model.layers = torch.nn.ModuleList([])
        model._start_layer = model._end_layer = 0
        model.pp_group = NS(is_last_rank=False)

    monkeypatch.setattr(qwen.Qwen4ExpModel.__bases__[0], "__init__", bare_model)
    monkeypatch.setattr(qwen, "_is_sail", ppu)
    monkeypatch.setattr(qwen, "_hc_mega_devices_supported", lambda: device_supported)
    monkeypatch.setattr(
        qwen, "get_parallel", lambda: NS(attn_tp_size=attn_tp, attn_cp_size=attn_cp)
    )
    config = NS(hc_count=4, hidden_size=2560, hc_lowrank=320, rms_norm_eps=1e-6)
    model = qwen.Qwen4ExpModel(config)
    reason = _unsupported_derived_weight_cache_error(model)
    assert model._use_hc_mega is expected
    assert bool(reason and "SAIL Gated HC Mega" in reason) is expected


@pytest.mark.parametrize(
    "local_supported,peer_supported", [(True, True), (True, False), (False, True)]
)
def test_hc_mega_disables_uniformly_when_any_device_is_unsupported(
    monkeypatch, local_supported, peer_supported
):
    from sglang.kernels.ops.gemm import hc_gated_mega
    from sglang.srt.models import qwen4_exp as qwen

    cpu_group = object()
    monkeypatch.setattr(
        qwen,
        "get_parallel",
        lambda: NS(world_group=NS(world_size=2, cpu_group=cpu_group)),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        hc_gated_mega, "gated_hc_device_supported", lambda _: local_supported
    )

    def all_reduce(flag, *, op, group):
        assert flag.device.type == "cpu"
        assert op == torch.distributed.ReduceOp.MIN
        assert group is cpu_group
        if not peer_supported:
            flag.zero_()

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    assert qwen._hc_mega_devices_supported() is (local_supported and peer_supported)


def test_hc_mega_checks_device_before_preparing_gate(monkeypatch):
    from sglang.kernels.ops.gemm import hc_gated_mega
    from sglang.srt.layers import hyperconnection as hc

    norm = NS(variance_epsilon=1e-6, group_size=2560)
    next_mixer = NS(hc_norm=norm, config=NS(hc_lowrank=320), hc_count=4)
    block = NS(
        shape=(1, 2560),
        is_cuda=True,
        dtype=torch.bfloat16,
        device=NS(index=0),
    )
    residual = torch.empty((1, 10240), dtype=torch.bfloat16)
    combined = object()
    mixer = NS(
        hc_count=4,
        hidden_size=2560,
        block_inject_weight=NS(weight=torch.empty(4, 10240)),
        _gate_stream=None,
        _fused_hc_ok=False,
        _scattered_comm=None,
        combine=lambda *_: combined,
    )

    def unexpected_launch(*args, **kwargs):
        raise AssertionError("unsupported device reached the fused HC path")

    monkeypatch.setattr(hc, "_is_sail", True)
    monkeypatch.setattr(hc.F, "linear", unexpected_launch)
    monkeypatch.setattr(hc_gated_mega, "run_gated_hc", unexpected_launch)
    with (
        torch.inference_mode(),
        patch.object(
            hc_gated_mega, "gated_hc_device_supported", return_value=False
        ) as supported,
    ):
        actual = hc.GatedResidual.combine_and_normalize(
            mixer, block, (residual, residual, None), norm, next_mixer=next_mixer
        )
    supported.assert_called_once_with(0)
    assert actual == (combined, None)


def test_hc_prepared_mix_requires_owner_and_residual_identity(monkeypatch):
    from sglang.srt.layers.hyperconnection import (
        GatedResidual,
        HyperConnectionConfig,
        _HCPreparedMix,
    )

    config = HyperConnectionConfig(hidden_size=2)
    mixer, other = (GatedResidual(config, use_combine=False) for _ in range(2))
    residual = torch.zeros((1, 8), dtype=torch.bfloat16)
    mixed = torch.ones((1, 2), dtype=torch.bfloat16)
    gates = torch.ones((1, 4), dtype=torch.float32)
    prepared = _HCPreparedMix(mixer, residual, residual, mixed, gates)
    fallback = torch.zeros_like(mixed)
    for owner in (mixer, other):
        monkeypatch.setattr(owner, "_mix_compute", lambda *args: fallback)
    actual, (_, normed, reused_gates) = mixer.mix(residual, prepared)
    assert actual is mixed and normed is residual and reused_gates is gates
    assert other.mix(residual, prepared)[0] is fallback
    assert mixer.mix(residual.clone(), prepared)[0] is fallback


@pytest.mark.parametrize("rows", [0, 16, 192, 193])
@torch.inference_mode()
def test_ppu_verify_shared_expert_stream_gate_and_replay(monkeypatch, rows):
    from sglang.kernels.ops.moe import shared_gate_finalize
    from sglang.srt.layers.moe import mega_moe
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.models import qwen2_moe as qwen
    from sglang.srt.utils.device import is_sail

    if not is_sail():
        pytest.skip("requires SAIL PPU streams")

    torch.manual_seed(29)
    block = NS()
    block.experts = NS()
    block.shared_expert = torch.nn.Identity()
    block.shared_expert_gate = torch.nn.Linear(
        16, 1, bias=False, device="cuda", dtype=torch.bfloat16
    )
    block.alt_stream = torch.cuda.Stream()
    block.enable_shared_expert_fusion = False
    block._ppu_shared_expert_overlap = block._decode_shared_gate_fusion = True
    block._mega_hidden_size = block._mega_intermediate_size = 16
    block._mega_top_k = 1
    block.gate = lambda x: (x, None)
    block.topk = lambda x, logits: StandardTopKOutput(
        x.new_ones((rows, 1)), x.new_zeros((rows, 1), dtype=torch.int32), logits
    )
    hidden = torch.randn(rows, 16, device="cuda", dtype=torch.bfloat16)
    batch = NS(forward_mode=ForwardMode.TARGET_VERIFY)
    shared_on_aux = []
    gate_finalized_on_aux = []
    finalize = shared_gate_finalize.sigmoid_gate_mul_add_bf16

    def shared(x, *, apply_gate):
        assert not apply_gate
        shared_on_aux.append(torch.cuda.current_stream() == block.alt_stream)
        return x + 0.25

    def finalize_once(main, shared_out, gate):
        gate_finalized_on_aux.append(torch.cuda.current_stream() == block.alt_stream)
        return finalize(main, shared_out, gate)

    block._forward_shared_experts = shared
    monkeypatch.setattr(mega_moe, "is_mega_moe_experts_ready", lambda _: True)
    monkeypatch.setattr(mega_moe, "_mega_moe_mma_type", lambda _: "fp4xfp4")
    monkeypatch.setattr(
        mega_moe, "run_mega_routed_experts", lambda _, x, *a, **kw: x * 0.5 + 1
    )
    monkeypatch.setattr(
        shared_gate_finalize, "sigmoid_gate_mul_add_bf16", finalize_once
    )

    def forward(enable):
        monkeypatch.setenv("SGLANG_SAIL_QWEN_MEGAMOE_OVERLAP", str(int(enable)))
        shared_on_aux.clear()
        gate_finalized_on_aux.clear()
        result = qwen.Qwen2MoeSparseMoeBlock._forward_mega_moe(block, hidden, batch)
        assert shared_on_aux == ([enable and rows <= 192] if rows else [])
        assert gate_finalized_on_aux == ([False] if rows else [])
        return result

    reference = forward(False)
    torch.testing.assert_close(forward(True), reference, rtol=0, atol=0)
    if rows == 16:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = forward(True)
        for _ in range(3):
            hidden.neg_()
            graph.replay()
            torch.testing.assert_close(actual, forward(False), rtol=0, atol=0)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
