"""SAIL SM89 integration tests for dual-stream low-SMEM MegaMoE env scoping.

Unlike the CPU unit tests (which stub both consumers), these run the real
shared-expert fp8 GEMM and the real MegaGate + MXFP4 routed-expert dispatch
through ``forward_mega_moe`` on a DeepGEMM build that actually reads the two
low-SMEM flags. They compare the enabled path against the disabled path for
in-window, boundary and external-opt-out token counts, and check CUDA-graph
replay numerics. Subprocess probes additionally assert the selected kernel
configs and numerics at shapes that qualify for both low-SMEM branches, both
for the direct kernel calls and for the concurrent dual-stream forward. The
whole file skips on hosts without the capability.
"""

import os
import re
import socket
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.utils.device import get_device_sm, is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=300, suite="extra-test-1-gpu-ppu")

_CUTE_ENV = "DG_FP8_CUTE_FREE_MED_M"
_GATE_ENV = "DG_MEGA_GATE_LOW_SMEM_TILE"
_HIDDEN = 1024
_INTERMEDIATE = 128
_NUM_EXPERTS = 8
_TOP_K = 2
_LAYER_ID = 3
_TOKEN_CAP = 160

# Shapes for the kernel-config and dual-stream forward probes. The two low-SMEM
# flags only change the selected kernel for specific shape families, so the
# probes must use shapes that actually enter those branches (otherwise they
# could pass while the env is ignored; the small scoping fixture below does not
# qualify and only verifies env placement):
#   * DG_FP8_CUTE_FREE_MED_M governs the channelwise fp8 dense GEMM (per-token
#     [m, 1] activation and per-channel [n, 1] weight scales). Its extended-M
#     single-wave tile fires for 64 < m <= 128 when n is a multiple of 128 and
#     the tile count fits one physical-SM wave; n = 128 * physical_sms guarantees
#     that, and k = 4096 avoids the env-independent medium-M short-K branch.
#   * DG_MEGA_GATE_LOW_SMEM_TILE needs hidden >= 2048 (hidden % 512 == 0) and a
#     routed-expert count that is a multiple of the 128 expert alignment.
_PROBE_HIDDEN = 4096
_PROBE_EXPERTS = 128
_PROBE_TOKENS = 96


def _deepgemm_supports_low_smem() -> bool:
    """Whether the installed DeepGEMM build reads both low-SMEM flags.

    The flags may be consumed by Python codegen or by compiled host code, so
    scan every package file (text or binary) for the literal getenv names.
    """
    try:
        import deep_gemm
    except ImportError:
        return False

    needles = (_CUTE_ENV.encode(), _GATE_ENV.encode())
    found = {needle: False for needle in needles}
    for root in getattr(deep_gemm, "__path__", []):
        for dirpath, _dirnames, filenames in os.walk(root):
            for name in filenames:
                path = os.path.join(dirpath, name)
                try:
                    with open(path, "rb") as handle:
                        blob = handle.read()
                except OSError:
                    continue
                for needle in needles:
                    if not found[needle] and needle in blob:
                        found[needle] = True
            if all(found.values()):
                return True
    return all(found.values())


def _skip_reason():
    if not torch.cuda.is_available():
        return "CUDA/PPU device required"
    if not is_sail():
        return "SAIL runtime required"
    if get_device_sm() < 89:
        return "SAIL SM89+ required"
    from sglang.srt.layers import deep_gemm_wrapper

    if not deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM:
        return "JIT DeepGEMM disabled (SGLANG_ENABLE_JIT_DEEPGEMM=0)"
    if not _deepgemm_supports_low_smem():
        return "DeepGEMM build lacks the low-SMEM flags"
    from sglang.srt.layers.moe import mega_gate

    if not mega_gate._sail_mega_gate_available():
        return "DeepGEMM build lacks the SAIL MegaGate facade"
    return None


@contextmanager
def _runtime():
    from sglang.srt.configs.shared_experts import SharedExpertsConfig
    from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
    from sglang.srt.runtime_context import get_context, get_flags, get_model

    with (
        get_context().override_server_args(model_path="dummy"),
        get_flags().moe.override(
            runner_backend=MoeRunnerBackend.DEEP_GEMM,
            a2a_backend=MoeA2ABackend.MEGAMOE,
        ),
        get_model().override(shared_experts=SharedExpertsConfig()),
        envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(_TOKEN_CAP),
        envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.override(True),
        # Pin the three SGLang controls so ambient settings cannot shift the
        # window; nested opt-out overrides still nest inside and restore.
        envs.SGLANG_SAIL_MEGAMOE_DUAL_STREAM_LOW_SMEM.override(True),
        envs.SGLANG_SAIL_MEGAMOE_DUAL_STREAM_LOW_SMEM_MIN_TOKENS.override(65),
        envs.SGLANG_SAIL_MEGAMOE_DUAL_STREAM_LOW_SMEM_MAX_TOKENS.override(128),
        # Pin the MXFP4 precision switches off so an ambient launcher setting
        # cannot repack the routed experts into W4A8/W4A16 and change the path
        # under test; override restores the prior values on exit.
        envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A8.override(False),
        envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16.override(False),
        envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16_MMA.override(False),
        # Per-shape JIT compilation and graph warmup still run; only the cold
        # full-M precompile sweep is disabled (as test_deepgemm_moe_w4a8 does).
        patch(
            "sglang.srt.layers.deep_gemm_wrapper.compile_utils."
            "_ENABLE_JIT_DEEPGEMM_PRECOMPILE",
            False,
        ),
        # Clear both vendor keys fixture-wide; patch.dict restores on exit.
        patch.dict(os.environ),
        torch.device("cuda"),
        torch.inference_mode(),
    ):
        os.environ.pop(_CUTE_ENV, None)
        os.environ.pop(_GATE_ENV, None)
        yield


def _fp8_block_weight(rows, cols, generator):
    weight = (
        torch.randn(
            rows, cols, generator=generator, device="cuda", dtype=torch.bfloat16
        )
        * 0.05
    )
    block_rows, block_cols = rows // 128, cols // 128
    blocks = weight.float().reshape(block_rows, 128, block_cols, 128)
    scale = blocks.abs().amax(dim=(1, 3)).clamp_min(1e-6) / 448.0
    expanded = scale.repeat_interleave(128, 0).repeat_interleave(128, 1)
    quantized = (weight.float() / expanded).to(torch.float8_e4m3fn)
    return quantized, scale.float()


def _shared_fp8_ffn(hidden, w1, s1, w2, s2):
    """Block-scaled fp8 shared-expert FFN ([m, k/128] x [n/128, k/128] scales).

    DG_FP8_CUTE_FREE_MED_M only switches the channelwise ([m, 1] / [n, 1]) dense
    family, so this block-scaled fixture verifies env scoping around the shared
    expert call, not a kernel switch; the channelwise probes assert the switch.
    """
    from sglang.kernels.ops.gemm.fp8_kernel import deep_gemm_fp8_fp8_bf16_nt
    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
    )
    from sglang.srt.layers.activation import SiluAndMul

    rows = hidden.shape[0]
    # Match the production SAIL shared-expert path (fp8_utils.py), which
    # requests column-major scales for both GEMMs.
    aq, a_scale = sglang_per_token_group_quant_fp8(
        hidden, 128, column_major_scales=True
    )
    gate_up = torch.empty(rows, w1.shape[0], device=hidden.device, dtype=torch.bfloat16)
    deep_gemm_fp8_fp8_bf16_nt(aq, a_scale, w1, s1, gate_up)
    act = SiluAndMul()(gate_up)
    aq2, a_scale2 = sglang_per_token_group_quant_fp8(act, 128, column_major_scales=True)
    out = torch.empty(rows, w2.shape[0], device=hidden.device, dtype=torch.bfloat16)
    deep_gemm_fp8_fp8_bf16_nt(aq2, a_scale2, w2, s2, out)
    return out


def _channel_fp8_weight(k, n, generator):
    """Per-channel fp8 weight in the production serving layout.

    fp8.py stores Parameter(weight.t()) over a contiguous [N, K] allocation, so
    allocate [N, K] and return its [K, N] transpose (a non-contiguous view) with
    a [N, 1] scale (numel N == weight.shape[1]). apply_fp8_linear transposes the
    view back to the contiguous [N, K] the DeepGEMM kernel reads, exactly as in
    serving rather than from a contiguous [K, N] tensor.
    """
    weight = (
        torch.randn(n, k, generator=generator, device="cuda", dtype=torch.bfloat16)
        * 0.05
    ).to(torch.float8_e4m3fn)
    return weight.t(), torch.ones(n, 1, device="cuda", dtype=torch.float32)


def _channel_fp8_ffn(hidden, w1, s1, w2, s2):
    """Production channelwise fp8 shared-expert FFN through apply_fp8_linear.

    Goes through the real SAIL DeepGEMM dense gate (SGLANG_SAIL_DEEPGEMM_DENSE,
    per-channel weight scale, no bias) instead of calling the GEMM wrapper
    directly, so the CUTE flag is consulted exactly as in serving. The caller
    enables SGLANG_SAIL_DEEPGEMM_DENSE; dynamic per-token activation quant yields
    the [m, 1] / [n, 1] scale family DG_FP8_CUTE_FREE_MED_M switches.
    """
    from sglang.srt.layers.activation import SiluAndMul
    from sglang.srt.layers.quantization.fp8_utils import apply_fp8_linear

    gate_up = apply_fp8_linear(hidden, w1, s1, input_scale=None, bias=None)
    act = SiluAndMul()(gate_up)
    return apply_fp8_linear(act, w2, s2, input_scale=None, bias=None)


_FP8_LOG_PAT = re.compile(
    r"\[(DenseGemm_FP8_CuteFree|DenseGemm_INT8):\]\s*\n"
    r"group:\d+, problem:\[(\d+), (\d+), (\d+)\]"
)
_GATE_LOG_PAT = re.compile(
    r"MegaGateConfig\(tokens=(\d+), hidden=(\d+), experts=(\d+), "
    r"topk=\d+, deterministic=\d+\): MegaGateConfig\(tile=(\d+)x(\d+)x(\d+), "
    r"warp=\d+x\d+, stages=(\d+), split_k=(\d+), warp_k=\d+, threads=\d+, "
    r"smem=(\d+), sms=\d+\)"
)


def _parse_probe_logs(out, gate_key):
    """Extract the fp8 kernel selections and the gate config for gate_key."""
    fp8 = {
        (kind, int(m), int(n), int(k)) for kind, m, n, k in _FP8_LOG_PAT.findall(out)
    }
    gate = None
    for (
        tokens,
        hidden,
        experts,
        bm,
        bn,
        bk,
        stages,
        split_k,
        smem,
    ) in _GATE_LOG_PAT.findall(out):
        if (int(tokens), int(hidden), int(experts)) == gate_key:
            gate = (int(bm), int(bn), int(bk), int(stages), int(split_k), int(smem))
    return fp8, gate


# One process walks disabled -> enabled -> disabled2 so a flag cached on first
# read (instead of re-read per scoped window) would show up as a stuck config.
_PHASES = ("disabled", "enabled", "disabled2")


def _region_slice(out, kind, name):
    begin, end = f"---{kind}_BEGIN:{name}---", f"---{kind}_END:{name}---"
    if begin not in out or end not in out:
        raise AssertionError(f"missing {kind} markers for {name}:\n{out}")
    return out.split(begin, 1)[1].split(end, 1)[0]


def _phase_slice(out, name):
    return _region_slice(out, "PHASE", name)


def _eager_slice(out, name):
    return _region_slice(out, "EAGER", name)


def _capture_slice(out, name):
    return _region_slice(out, "CAPTURE", name)


# topk appears in the vendor's gate-config dedup key (the full message text) but
# not in tile selection, so a distinct topk reprints the same selected config.
# The eager observation and the disabled2 reversion check use different topk so
# neither collides with the other nor with the captured topk=_TOP_K launch.
_GATE_OBSERVE_TOPK = _TOP_K + 1
_GATE_EAGER_TOPK = _TOP_K + 2


def _observe_gate_config(hidden, weight, bias, topk=_GATE_OBSERVE_TOPK):
    """Emit a dedup-free MegaGate config log for the current env.

    The vendor dedups config messages by their full text process-wide, so a
    config identical to an earlier launch's is suppressed and a conditional
    assertion on it would pass vacuously. Calling with a distinct topk (printed
    but not used to pick the tile) forces a unique message that still reports the
    actually-selected config. This observes the eager-phase tile and, with the
    default topk, the disabled2 reversion, each unconditionally.
    """
    from sglang.kernels.ops.moe.mega_gate import bf16_mega_gate

    bf16_mega_gate(
        hidden,
        weight,
        topk,
        routed_scaling_factor=1.0,
        ep_rank=0,
        bias=bias,
    )


def _make_shared_probe(record, weights, ffn=_shared_fp8_ffn):
    w1, s1, w2, s2 = weights

    def probe(hidden):
        record.append(os.environ.get(_CUTE_ENV))
        return ffn(hidden, w1, s1, w2, s2)

    return probe


def _make_gate_probe(record, original):
    """Wrap the real bf16_mega_gate kernel call, not the routed fallback path.

    Recording here proves the MegaGate kernel actually launched: if the gate
    fell back to the regular router, this probe never runs and the recorded
    flag list stays empty.
    """

    def probe(*args, **kwargs):
        record.append(os.environ.get(_GATE_ENV))
        return original(*args, **kwargs)

    return probe


class _Gate(torch.nn.Module):
    """Real gate weights consumed directly by the MegaGate kernel."""

    def __init__(self, generator, hidden=_HIDDEN, num_experts=_NUM_EXPERTS):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.randn(
                num_experts,
                hidden,
                generator=generator,
                device="cuda",
                dtype=torch.bfloat16,
            )
            * 0.02,
            requires_grad=False,
        )
        self.e_score_correction_bias = (
            torch.arange(num_experts, device="cuda", dtype=torch.float32) * 0.25
        )
        self.e_score_correction_bias_vl = None

    def forward(self, hidden, forward_batch=None):
        return torch.nn.functional.linear(hidden, self.weight)


def _build_moe(
    hidden=_HIDDEN,
    num_experts=_NUM_EXPERTS,
    intermediate=_INTERMEDIATE,
    shared_weights=None,
):
    from sglang.srt.layers.moe import mega_gate
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from sglang.srt.layers.moe.topk import TopK
    from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config
    from sglang.srt.model_loader.loader import DefaultModelLoader

    generator = torch.Generator(device="cuda").manual_seed(1234)

    model = torch.nn.Module()
    model.experts = FusedMoE(
        num_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=intermediate,
        layer_id=_LAYER_ID,
        top_k=_TOP_K,
        params_dtype=torch.bfloat16,
        quant_config=Mxfp4Config(is_checkpoint_mxfp4_serialized=True),
        prefix=f"model.layers.{_LAYER_ID}.moe.experts",
        inplace=False,
        gate_up_interleaved=False,
        gemm1_clamp_limit=7.0,
        silu_clamp_mode="post",
        uses_expert_location=False,
    )
    experts = model.experts
    # Distinct per-expert weights so a wrong route changes the output.
    for index in range(num_experts):
        byte = 0x22 + (index % 6) * 0x11
        experts.w13_weight[index].fill_(byte)
        experts.w2_weight[index].fill_(byte)
    experts.w13_weight_scale.fill_(127)
    experts.w2_weight_scale.fill_(127)
    DefaultModelLoader.postprocess_weights(model, torch.device("cuda"))

    gate = _Gate(generator, hidden, num_experts)
    topk = TopK(
        top_k=_TOP_K,
        layer_id=_LAYER_ID,
        is_draft=False,
        scoring_func="sqrtsoftplus",
        sqrtsoftplus_log1p=True,
        renormalize=True,
        correction_bias=gate.e_score_correction_bias,
        routed_scaling_factor=1.0,
    )
    config = SimpleNamespace(
        model_type="deepseek_v41",
        hidden_size=hidden,
        moe_intermediate_size=intermediate,
        num_experts_per_tok=_TOP_K,
        image_token_id=99,
    )
    if shared_weights is None:
        shared_weights = (
            *_fp8_block_weight(2 * intermediate, hidden, generator),
            *_fp8_block_weight(hidden, intermediate, generator),
        )
    moe = SimpleNamespace(
        config=config,
        experts=experts,
        gate=gate,
        topk=topk,
        is_hash=False,
        layer_id=_LAYER_ID,
        num_fused_shared_experts=0,
        n_shared_experts=1,
        routed_scaling_factor=1.0,
        routed_scaling_factor_fused_in_topk=False,
        mega_shared_l1_weights=None,
        mega_shared_l2_weights=None,
        alt_stream=torch.cuda.Stream(),
        _shared_weights=shared_weights,
    )
    moe.mega_gate_supported = mega_gate.mega_gate_supported(moe)
    return moe


def _hidden(rows, generator, hidden=_HIDDEN):
    return (
        torch.randn(
            rows, hidden, generator=generator, device="cuda", dtype=torch.bfloat16
        )
        * 0.1
    ).contiguous()


class TestMegaMoeDualStreamLowSmemPPU(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        # CustomTestCase runs tearDownClass even when setUpClass skips, so
        # record ownership and only destroy state this class actually created.
        cls._owns_model_parallel = False
        cls._owns_dist = False
        reason = _skip_reason()
        if reason is not None:
            raise unittest.SkipTest(reason)
        from sglang.srt.distributed.parallel_state import model_parallel_is_initialized
        from sglang.test.layer_ut_utils import init_single_process_dist

        had_dist = torch.distributed.is_initialized()
        had_model_parallel = model_parallel_is_initialized()
        # Claim ownership before initializing: if init raises midway, teardown
        # still releases whatever process groups / partial topology it created.
        # Both destroy functions are safe on partially initialized state.
        cls._owns_model_parallel = not had_model_parallel
        cls._owns_dist = not had_dist
        init_single_process_dist()

    @classmethod
    def tearDownClass(cls):
        from sglang.srt.distributed.parallel_state import (
            destroy_distributed_environment,
            destroy_model_parallel,
        )
        from sglang.srt.layers.moe import mega_moe

        mega_moe._MEGA_MOE_SYMM_BUFFER.clear()
        if getattr(cls, "_owns_model_parallel", False):
            destroy_model_parallel()
        if getattr(cls, "_owns_dist", False):
            destroy_distributed_environment()

    @staticmethod
    def _run_forward(moe, hidden, capture, shared_rec, routed_rec, shared_ffn=None):
        from sglang.srt.layers.moe import mega_gate, mega_moe
        from sglang.srt.model_executor.forward_mode import ForwardMode

        forward_batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        original_gate = mega_gate.bf16_mega_gate
        moe._forward_shared_experts = _make_shared_probe(
            shared_rec,
            moe._shared_weights,
            _shared_fp8_ffn if shared_ffn is None else shared_ffn,
        )
        with (
            patch.object(mega_moe, "get_is_capture_mode", return_value=capture),
            patch.object(
                mega_gate, "bf16_mega_gate", _make_gate_probe(routed_rec, original_gate)
            ),
        ):
            return mega_moe.forward_mega_moe(moe, hidden, forward_batch)

    def test_window_and_boundary_env_scoping(self):
        from sglang.srt.layers.moe import mega_moe

        generator = torch.Generator(device="cuda").manual_seed(7)
        with _runtime():
            moe = _build_moe()
            self.assertTrue(moe.mega_gate_supported)
            cases = ((64, None), (65, "1"), (96, "1"), (128, "1"), (129, None))
            for rows, expected in cases:
                with self.subTest(rows=rows):
                    hidden = _hidden(rows, generator)
                    shared_rec, routed_rec = [], []
                    enabled = self._run_forward(
                        moe, hidden, True, shared_rec, routed_rec
                    ).clone()
                    self.assertEqual(shared_rec, [expected])
                    self.assertEqual(routed_rec, [expected])
                    self.assertNotIn(_CUTE_ENV, os.environ)
                    self.assertNotIn(_GATE_ENV, os.environ)
                    # Eager (no capture) never forks, so the flags stay unset.
                    shared_rec, routed_rec = [], []
                    disabled = self._run_forward(
                        moe, hidden, False, shared_rec, routed_rec
                    ).clone()
                    self.assertEqual(shared_rec, [None])
                    self.assertEqual(routed_rec, [None])
                    torch.testing.assert_close(enabled, disabled, rtol=2e-2, atol=2e-2)
        mega_moe._MEGA_MOE_SYMM_BUFFER.clear()

    def test_external_opt_out_and_master_switch(self):
        generator = torch.Generator(device="cuda").manual_seed(11)
        with _runtime():
            moe = _build_moe()
            hidden = _hidden(96, generator)
            # Externally preset values remain authoritative inside the window.
            with patch.dict(os.environ, {_CUTE_ENV: "0", _GATE_ENV: "0"}):
                shared_rec, routed_rec = [], []
                opt_out = self._run_forward(
                    moe, hidden, True, shared_rec, routed_rec
                ).clone()
                self.assertEqual(shared_rec, ["0"])
                self.assertEqual(routed_rec, ["0"])
                self.assertEqual(os.environ[_CUTE_ENV], "0")
                self.assertEqual(os.environ[_GATE_ENV], "0")
                baseline = self._run_forward(moe, hidden, False, [], []).clone()
                torch.testing.assert_close(opt_out, baseline, rtol=2e-2, atol=2e-2)
            # Master switch off disables scoping even in-window.
            with envs.SGLANG_SAIL_MEGAMOE_DUAL_STREAM_LOW_SMEM.override(False):
                shared_rec, routed_rec = [], []
                switched_off = self._run_forward(
                    moe, hidden, True, shared_rec, routed_rec
                ).clone()
                self.assertEqual(shared_rec, [None])
                self.assertEqual(routed_rec, [None])
                baseline = self._run_forward(moe, hidden, False, [], []).clone()
                torch.testing.assert_close(switched_off, baseline, rtol=2e-2, atol=2e-2)

    def test_numerics_enabled_matches_disabled_and_graph_replay(self):
        from sglang.srt.layers.moe import mega_moe

        generator = torch.Generator(device="cuda").manual_seed(21)
        with _runtime():
            moe = _build_moe()
            hidden = _hidden(96, generator)
            disabled = self._run_forward(moe, hidden, False, [], []).clone()
            enabled = self._run_forward(moe, hidden, True, [], []).clone()
            torch.testing.assert_close(enabled, disabled, rtol=2e-2, atol=2e-2)

            # Warm up the enabled path so symm buffers and JIT kernels exist
            # before capture, then capture and replay with changed inputs.
            static_in = hidden.clone()
            for _ in range(3):
                self._run_forward(moe, static_in, True, [], [])
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(stream):
                with torch.cuda.graph(graph, stream=stream):
                    static_out = self._run_forward(moe, static_in, True, [], [])
            torch.cuda.current_stream().wait_stream(stream)

            static_in.copy_(_hidden(96, generator))
            # Replay before the eager reference: the reference refreshes the
            # cached MegaMoE dispatch buffer (buf.x, scales, routes), which
            # would mask a graph that fails to stage its own inputs.
            graph.replay()
            torch.cuda.synchronize()
            replayed = static_out.clone()
            expected = self._run_forward(moe, static_in, False, [], []).clone()
            torch.testing.assert_close(replayed, expected, rtol=2e-2, atol=2e-2)
            self.assertNotIn(_CUTE_ENV, os.environ)
            self.assertNotIn(_GATE_ENV, os.environ)
        mega_moe._MEGA_MOE_SYMM_BUFFER.clear()

    def test_low_smem_kernel_config_selection(self):
        """Assert the flags change the selected kernel config, not the numerics.

        Recording the env value alone (as the scoping tests do) would still pass
        if DeepGEMM ignored the flags. Here ONE subprocess drives the real
        shared-expert fp8 GEMM and MegaGate kernels at shapes that enter the
        low-SMEM branches through disabled -> enabled -> disabled2 phases on the
        SAME eligible shape, in both eager and CUDA-graph-capture modes, with the
        vendor config logs enabled and each phase delimited by flushed markers.
        The eager and capture launches are further split into their own flushed
        EAGER/CAPTURE regions: gate-config printing is suppressed during eager and
        warmup and enabled only around the captured launch, so the capture slice
        reports its own selected tile rather than a dedup-suppressed repeat of an
        eager low-SMEM log. Walking back to disabled in the same process catches a
        flag cached on first read: the fp8 GEMM logs per launch, so its INT8 ->
        Cute-Free -> INT8 sequence proves the CUTE flag is re-read on every
        transition. The enabled phase must select a split-K MegaGate tile distinct
        from disabled in BOTH the eager and the captured launch, so a capture that
        reverted to the default tile fails even if eager stayed low-SMEM.
        The disabled2 gate config is observed through a distinct-topk call that
        bypasses the vendor's process-wide message dedup, so it is asserted
        unconditionally to equal the disabled default, not merely when logged.
        Identical seeded inputs per phase mean enabled vs disabled must agree
        numerically (eager and changed-input replay), and disabled2 must reproduce
        disabled exactly. After each replay the gate is re-run eagerly on the
        updated input to prove the replay routing is fresh, not stale.
        """
        phys_sms = torch.cuda.get_device_properties(0).multi_processor_count
        gemm1 = (_PROBE_TOKENS, 128 * phys_sms, _PROBE_HIDDEN)
        gate_key = (_PROBE_TOKENS, _PROBE_HIDDEN, _PROBE_EXPERTS)

        with tempfile.TemporaryDirectory() as probe_dir:
            env = dict(os.environ)
            env.pop("HGGC_WARM_UP", None)
            proc = subprocess.run(
                [
                    sys.executable,
                    "-u",
                    os.path.abspath(__file__),
                    "--low-smem-config-probe",
                    str(phys_sms),
                    probe_dir,
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=600,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            out = proc.stdout
            results = torch.load(
                os.path.join(probe_dir, "probe.pt"),
                map_location="cpu",
                weights_only=True,
            )

        # Eager and capture launches are delimited separately so a capture that
        # reverted to the default tile fails even if eager used the low-SMEM one.
        eager_parsed = {
            p: _parse_probe_logs(_eager_slice(out, p), gate_key)
            for p in ("disabled", "enabled")
        }
        cap_parsed = {
            p: _parse_probe_logs(_capture_slice(out, p), gate_key) for p in _PHASES
        }
        fp8_eager_off, gate_eager_off = eager_parsed["disabled"]
        fp8_eager_on, gate_eager_on = eager_parsed["enabled"]
        fp8_off, gate_off = cap_parsed["disabled"]
        fp8_on, gate_on = cap_parsed["enabled"]
        fp8_off2, _ = cap_parsed["disabled2"]
        _, gate_off2 = _parse_probe_logs(_phase_slice(out, "disabled2"), gate_key)
        # Shared-expert fp8 GEMM logs every launch: INT8 -> Cute-Free -> INT8
        # across the three phases, in BOTH the eager and the captured launches.
        for fp8_off_x, fp8_on_x in ((fp8_eager_off, fp8_eager_on), (fp8_off, fp8_on)):
            self.assertIn(("DenseGemm_INT8", *gemm1), fp8_off_x, out)
            self.assertNotIn(("DenseGemm_FP8_CuteFree", *gemm1), fp8_off_x, out)
            self.assertIn(("DenseGemm_FP8_CuteFree", *gemm1), fp8_on_x, out)
            self.assertNotIn(("DenseGemm_INT8", *gemm1), fp8_on_x, out)
        self.assertIn(("DenseGemm_INT8", *gemm1), fp8_off2, out)
        self.assertNotIn(("DenseGemm_FP8_CuteFree", *gemm1), fp8_off2, out)
        # MegaGate eager: enabled selects a split-K low-SMEM tile distinct from
        # disabled (observed via a distinct-topk dedup-free call).
        self.assertIsNotNone(gate_eager_on, out)
        self.assertIsNotNone(gate_eager_off, out)
        self.assertGreaterEqual(gate_eager_on[4], 2, out)
        self.assertNotEqual(gate_eager_on, gate_eager_off, out)
        # MegaGate capture: the captured launch must independently select the same
        # low-SMEM tile when enabled and the default when disabled. If capture
        # reverted to the default tile while eager stayed low-SMEM, gate_on would
        # equal gate_off (and gate_eager_on) and these assertions would fail.
        self.assertIsNotNone(gate_on, out)
        self.assertIsNotNone(gate_off, out)
        self.assertGreaterEqual(gate_on[4], 2, out)
        self.assertNotEqual(gate_on, gate_off, out)
        self.assertEqual(gate_on, gate_eager_on, out)
        self.assertEqual(gate_off, gate_eager_off, out)
        # disabled2 forces a dedup-free config log (distinct topk), so its
        # selected tile is observed unconditionally and must equal the disabled
        # default exactly, never the enabled low-SMEM tile.
        self.assertIsNotNone(gate_off2, out)
        self.assertEqual(gate_off2, gate_off, out)
        self.assertNotEqual(gate_off2, gate_on, out)
        # Numerics: the low-SMEM configs may only change tiling/reduction order,
        # not results. Identical seeded inputs must give matching FP8 outputs
        # (bf16, so accumulation-order tolerance) and matching gate ids/weights,
        # both eagerly and on graph replay after the inputs were changed.
        for phase in ("eager", "replay"):
            on, off = results["enabled"], results["disabled"]
            torch.testing.assert_close(
                on[f"{phase}_fp8"], off[f"{phase}_fp8"], rtol=2e-2, atol=2e-2
            )
            self.assertTrue(
                torch.equal(on[f"{phase}_ids"], off[f"{phase}_ids"]),
                f"{phase} MegaGate ids diverged between enabled and disabled",
            )
            torch.testing.assert_close(
                on[f"{phase}_weights"], off[f"{phase}_weights"], rtol=1e-3, atol=1e-4
            )
        # Reverting to disabled in the same process must reproduce the disabled
        # results bit-for-bit (same kernel, same seeded inputs).
        for key in (
            "eager_fp8",
            "eager_ids",
            "eager_weights",
            "replay_fp8",
            "replay_ids",
            "replay_weights",
        ):
            self.assertTrue(
                torch.equal(results["disabled2"][key], results["disabled"][key]),
                f"disabled2 {key} did not revert to the disabled result",
            )
        # The replay must reflect the changed inputs, not stale captured outputs.
        for phase in _PHASES:
            self.assertFalse(
                torch.equal(results[phase]["eager_fp8"], results[phase]["replay_fp8"]),
                f"{phase} graph replay ignored the changed inputs",
            )

    def test_eligible_dual_stream_forward_config_and_numerics(self):
        """Both low-SMEM configs must fire inside the real dual-stream forward.

        The scoping fixture uses block-scaled shared weights and a gate shape
        outside the low-SMEM requirements, so it only verifies env placement.
        Here ONE subprocess builds a MegaGate-eligible MoE (hidden 4096, 128
        experts) with a channelwise fp8 shared expert routed through the real
        apply_fp8_linear + SGLANG_SAIL_DEEPGEMM_DENSE gate (GEMM1 n = 128 *
        physical_sms), and runs the real forward_mega_moe with both streams
        active through disabled -> enabled -> disabled2 phases on the same shape:
        eager, warmup, CUDA-graph capture and changed-input replay. Each phase's
        concurrent section is delimited by flushed markers so the single-stream
        reference's fallback logs cannot contaminate the config assertions, and
        the eager and capture launches are split into their own EAGER/CAPTURE
        regions. Gate-config printing is suppressed during eager/warmup and
        enabled only around the captured forward, so the capture slice reports its
        own selected tile; a capture that reverted to the default gate tile fails
        even if eager used the low-SMEM one. The parent asserts the per-phase fp8
        INT8 -> Cute-Free -> INT8 transition (eager and capture) and the captured
        enabled split-K gate tile, compares enabled vs disabled forward outputs
        (eager and replay), and checks disabled2 reverts to disabled.
        """
        phys_sms = torch.cuda.get_device_properties(0).multi_processor_count
        gemm1 = (_PROBE_TOKENS, 128 * phys_sms, _PROBE_HIDDEN)
        gate_key = (_PROBE_TOKENS, _PROBE_HIDDEN, _PROBE_EXPERTS)

        with tempfile.TemporaryDirectory() as probe_dir:
            env = dict(os.environ)
            env.pop("HGGC_WARM_UP", None)
            # The parent's TCPStore holds the inherited MASTER_PORT; give the
            # probe's own rank-zero rendezvous a separate free port.
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                env["MASTER_PORT"] = str(sock.getsockname()[1])
            proc = subprocess.run(
                [
                    sys.executable,
                    "-u",
                    os.path.abspath(__file__),
                    "--low-smem-forward-probe",
                    str(phys_sms),
                    probe_dir,
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=900,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            out = proc.stdout
            results = torch.load(
                os.path.join(probe_dir, "probe.pt"),
                map_location="cpu",
                weights_only=True,
            )

        # Eager and capture launches are delimited separately so a capture that
        # reverted to the default tile fails even if eager used the low-SMEM one.
        eager_parsed = {
            p: _parse_probe_logs(_eager_slice(out, p), gate_key)
            for p in ("disabled", "enabled")
        }
        cap_parsed = {
            p: _parse_probe_logs(_capture_slice(out, p), gate_key) for p in _PHASES
        }
        fp8_eager_off, _ = eager_parsed["disabled"]
        fp8_eager_on, _ = eager_parsed["enabled"]
        fp8_off, gate_off = cap_parsed["disabled"]
        fp8_on, gate_on = cap_parsed["enabled"]
        fp8_off2, _ = cap_parsed["disabled2"]
        _, gate_off2 = _parse_probe_logs(_phase_slice(out, "disabled2"), gate_key)
        # Concurrent dual-stream forward: the shared-expert GEMM1 (logged per
        # launch) must walk INT8 -> Cute-Free -> INT8 as the master switch toggles
        # in the same process, in BOTH the eager and the captured launches.
        for fp8_off_x, fp8_on_x in ((fp8_eager_off, fp8_eager_on), (fp8_off, fp8_on)):
            self.assertIn(("DenseGemm_INT8", *gemm1), fp8_off_x, out)
            self.assertNotIn(("DenseGemm_FP8_CuteFree", *gemm1), fp8_off_x, out)
            self.assertIn(("DenseGemm_FP8_CuteFree", *gemm1), fp8_on_x, out)
            self.assertNotIn(("DenseGemm_INT8", *gemm1), fp8_on_x, out)
        self.assertIn(("DenseGemm_INT8", *gemm1), fp8_off2, out)
        self.assertNotIn(("DenseGemm_FP8_CuteFree", *gemm1), fp8_off2, out)
        # The captured MegaGate launch must independently select the split-K
        # low-SMEM tile when enabled and the default when disabled. The capture
        # slice is isolated from eager/warmup, so a capture that reverted to the
        # default tile (gate_on == gate_off) fails here even if eager was low-SMEM.
        self.assertIsNotNone(gate_on, out)
        self.assertIsNotNone(gate_off, out)
        self.assertGreaterEqual(gate_on[4], 2, out)
        self.assertNotEqual(gate_on, gate_off, out)
        # disabled2 forces a dedup-free config log (distinct topk): its tile is
        # observed unconditionally and must equal the disabled default exactly.
        self.assertIsNotNone(gate_off2, out)
        self.assertEqual(gate_off2, gate_off, out)
        self.assertNotEqual(gate_off2, gate_on, out)
        # Enabled and disabled forwards must agree numerically, eager and replay.
        for phase in ("eager", "replay"):
            torch.testing.assert_close(
                results["enabled"][phase],
                results["disabled"][phase],
                rtol=2e-2,
                atol=2e-2,
            )
        # Reverting to disabled must reproduce the disabled forward closely.
        for phase in ("eager", "replay"):
            torch.testing.assert_close(
                results["disabled2"][phase],
                results["disabled"][phase],
                rtol=1e-3,
                atol=1e-3,
            )
        for phase in _PHASES:
            self.assertFalse(
                torch.equal(results[phase]["eager"], results[phase]["replay"]),
                f"{phase} graph replay ignored the changed inputs",
            )


def _config_probe(phys_sms, out_dir):
    """Subprocess entry: drive both kernel consumers through three flag phases.

    Runs the real shared-expert fp8 GEMM wrapper and the real MegaGate kernel
    wrapper at probe shapes, eager and under CUDA-graph capture/replay, walking
    disabled -> enabled -> disabled2 in ONE process so a flag cached on first
    read would surface as a stuck config. show_log makes the fp8 GEMM log every
    launch; DG_PRINT_CONFIGS is toggled so the gate config prints only around the
    captured launch and the dedup-free observations, never during eager/warmup
    numerics. Each phase is delimited by flushed PHASE markers, with the eager and
    capture launches further split into flushed EAGER/CAPTURE regions so the
    parent can assert the captured tile independently of the eager one. Every
    phase resets the operands to the same seeded initial input
    and replays on the same seeded updated input, so the parent can compare
    phases numerically. After each replay the gate is re-run eagerly on the
    updated input and checked against the saved replay routing (fix for stale
    routing false passes). Per-phase outputs are saved to out_dir/probe.pt.
    """
    from sglang.kernels.ops.gemm.fp8_kernel import deep_gemm_fp8_fp8_bf16_nt
    from sglang.kernels.ops.moe.mega_gate import bf16_mega_gate

    os.environ["show_log"] = "1"
    # Gate-config printing is toggled per region below: off during eager/warmup
    # numerics, on only around the captured launch (and the dedup-free
    # observations) so the capture slice reports its own selected tile.
    os.environ["DG_PRINT_CONFIGS"] = "0"
    m, k = _PROBE_TOKENS, _PROBE_HIDDEN
    n = 128 * phys_sms
    generator = torch.Generator(device="cuda").manual_seed(7)

    # Channelwise fp8 operands ([m, 1] / [n, 1] scales): the dense family the
    # CUTE flag governs. Unit scales keep the probe focused on config selection.
    aq = (
        torch.randn(m, k, generator=generator, device="cuda", dtype=torch.bfloat16)
        * 0.1
    ).to(torch.float8_e4m3fn)
    bq = (
        torch.randn(n, k, generator=generator, device="cuda", dtype=torch.bfloat16)
        * 0.1
    ).to(torch.float8_e4m3fn)
    sa = torch.ones(m, 1, device="cuda", dtype=torch.float32)
    sb = torch.ones(n, 1, device="cuda", dtype=torch.float32)
    out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)

    gate_hidden = (
        torch.randn(
            m, _PROBE_HIDDEN, generator=generator, device="cuda", dtype=torch.bfloat16
        )
        * 0.1
    )
    gate_weight = (
        torch.randn(
            _PROBE_EXPERTS,
            _PROBE_HIDDEN,
            generator=generator,
            device="cuda",
            dtype=torch.bfloat16,
        )
        * 0.02
    )
    bias = torch.arange(_PROBE_EXPERTS, device="cuda", dtype=torch.float32) * 0.25
    ids = torch.empty(m, _TOP_K, device="cuda", dtype=torch.int64)
    weights = torch.empty(m, _TOP_K, device="cuda", dtype=torch.float32)

    # Pristine initial inputs and the seeded updated inputs, shared by every
    # phase so cross-phase numerics compare identical data.
    aq0, gate_hidden0 = aq.clone(), gate_hidden.clone()
    refresh = torch.Generator(device="cuda").manual_seed(11)
    aq_new = (
        torch.randn(m, k, generator=refresh, device="cuda", dtype=torch.bfloat16) * 0.1
    ).to(torch.float8_e4m3fn)
    gate_hidden_new = (
        torch.randn(
            m, _PROBE_HIDDEN, generator=refresh, device="cuda", dtype=torch.bfloat16
        )
        * 0.1
    )

    def fp8_call():
        deep_gemm_fp8_fp8_bf16_nt(aq, sa, bq, sb, out)

    def gate_call():
        bf16_mega_gate(
            gate_hidden,
            gate_weight,
            _TOP_K,
            routed_scaling_factor=1.0,
            ep_rank=0,
            bias=bias,
            out=(ids, weights),
        )

    results = {}
    with (
        # Same restoring guard as _runtime(): without it the first fp8 call in
        # this fresh process sweeps the full 16k-entry M list on a cold JIT
        # cache; per-shape compilation and graph warmup still run.
        patch(
            "sglang.srt.layers.deep_gemm_wrapper.compile_utils."
            "_ENABLE_JIT_DEEPGEMM_PRECOMPILE",
            False,
        ),
        patch.dict(os.environ),
    ):
        for phase in _PHASES:
            if phase == "enabled":
                os.environ[_CUTE_ENV] = "1"
                os.environ[_GATE_ENV] = "1"
            else:
                os.environ.pop(_CUTE_ENV, None)
                os.environ.pop(_GATE_ENV, None)
            aq.copy_(aq0)
            gate_hidden.copy_(gate_hidden0)
            _flush_vendor_stdio()
            print(f"---PHASE_BEGIN:{phase}---", flush=True)
            with torch.inference_mode():
                _flush_vendor_stdio()
                print(f"---EAGER_BEGIN:{phase}---", flush=True)
                fp8_call()
                gate_call()
                torch.cuda.synchronize()
                eager_fp8, eager_ids, eager_weights = (
                    out.clone(),
                    ids.clone(),
                    weights.clone(),
                )
                # Observe the eager-phase gate tile with a distinct topk so its
                # message is dedup-free and separate from the captured launch.
                os.environ["DG_PRINT_CONFIGS"] = "1"
                _observe_gate_config(
                    gate_hidden, gate_weight, bias, topk=_GATE_EAGER_TOPK
                )
                torch.cuda.synchronize()
                os.environ["DG_PRINT_CONFIGS"] = "0"
                _flush_vendor_stdio()
                print(f"---EAGER_END:{phase}---", flush=True)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        fp8_call()
                        gate_call()
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                # Isolate the capture itself: warmup compiled the kernels with
                # printing off, so enabling DG_PRINT_CONFIGS only here makes the
                # captured gate config print uniquely (its message was never
                # emitted before) without triggering any capture-time JIT.
                _flush_vendor_stdio()
                print(f"---CAPTURE_BEGIN:{phase}---", flush=True)
                os.environ["DG_PRINT_CONFIGS"] = "1"
                with torch.cuda.stream(stream):
                    with torch.cuda.graph(graph, stream=stream):
                        fp8_call()
                        gate_call()
                os.environ["DG_PRINT_CONFIGS"] = "0"
                _flush_vendor_stdio()
                print(f"---CAPTURE_END:{phase}---", flush=True)
                torch.cuda.current_stream().wait_stream(stream)
                # Change the captured inputs in place (same seeds every phase) so
                # the replay must recompute from new data, not stale outputs.
                aq.copy_(aq_new)
                gate_hidden.copy_(gate_hidden_new)
                graph.replay()
                torch.cuda.synchronize()
                replay_fp8, replay_ids, replay_weights = (
                    out.clone(),
                    ids.clone(),
                    weights.clone(),
                )
                # Re-run the gate eagerly on the updated input: the replay
                # routing must match a fresh eager run (not the capture-initial
                # routing). The bias-dominated ids can stay constant, so the
                # changed-input check uses the scores, which do move.
                gate_call()
                torch.cuda.synchronize()
                assert torch.equal(replay_ids, ids), "replay gate ids != eager updated"
                torch.testing.assert_close(
                    replay_weights, weights, rtol=1e-3, atol=1e-4
                )
                assert not torch.equal(replay_weights, eager_weights), (
                    "updated input did not change the gate scores"
                )
                if phase == "disabled2":
                    # Force a dedup-free log of the reverted default gate config
                    # so the parent can assert it unconditionally.
                    os.environ["DG_PRINT_CONFIGS"] = "1"
                    _observe_gate_config(gate_hidden, gate_weight, bias)
                    torch.cuda.synchronize()
                    os.environ["DG_PRINT_CONFIGS"] = "0"
            _flush_vendor_stdio()
            print(f"---PHASE_END:{phase}---", flush=True)
            results[phase] = {
                "eager_fp8": eager_fp8.cpu(),
                "eager_ids": eager_ids.cpu(),
                "eager_weights": eager_weights.cpu(),
                "replay_fp8": replay_fp8.cpu(),
                "replay_ids": replay_ids.cpu(),
                "replay_weights": replay_weights.cpu(),
            }
            del graph
    torch.save(results, os.path.join(out_dir, "probe.pt"))


def _flush_vendor_stdio():
    # Vendor config logs go through C stdio, which is fully buffered on pipes;
    # flush it so the Python phase markers actually delimit the vendor output.
    import ctypes

    ctypes.CDLL(None).fflush(None)


def _forward_probe(phys_sms, out_dir):
    """Subprocess entry: eligible dual-stream forward_mega_moe, three phases.

    Builds a MegaGate-eligible MoE (hidden 4096, 128 experts, small routed
    intermediate to stay light) with a channelwise fp8 shared expert routed
    through the real apply_fp8_linear + SGLANG_SAIL_DEEPGEMM_DENSE gate (GEMM1
    n = 128 * physical_sms), so both consumers reach the low-SMEM branches
    concurrently inside the real forward. _runtime() supplies the scoping
    fixture (including the precompile guard); the master switch walks disabled ->
    enabled -> disabled2 in ONE process. Each phase's concurrent section is
    delimited by flushed PHASE markers; the single-stream reference runs after
    the end marker so its fallback config logs cannot contaminate the parent's
    config assertions. The eager and capture launches are further split into
    flushed EAGER/CAPTURE regions, with DG_PRINT_CONFIGS suppressed during
    eager/warmup and enabled only around the captured forward so the capture slice
    reports its own gate tile (the scoped low-SMEM flags are active inside the
    captured forward). Every phase uses the same seeded initial and updated
    inputs. Per-phase eager and changed-input replay outputs go to probe.pt.
    """
    from sglang.srt.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
    )
    from sglang.srt.layers.moe import mega_moe
    from sglang.test.layer_ut_utils import init_single_process_dist

    os.environ["show_log"] = "1"
    # Gate-config printing is toggled per region below: off during eager/warmup
    # numerics, on only around the captured launch (and the dedup-free
    # observations) so the capture slice reports its own selected tile.
    os.environ["DG_PRINT_CONFIGS"] = "0"
    init_single_process_dist()
    try:
        generator = torch.Generator(device="cuda").manual_seed(31)
        shared_i = 64 * phys_sms
        # apply_fp8_linear layout: weight [K, N], per-channel scale [N, 1].
        shared_weights = (
            *_channel_fp8_weight(_PROBE_HIDDEN, 2 * shared_i, generator),
            *_channel_fp8_weight(shared_i, _PROBE_HIDDEN, generator),
        )
        run = TestMegaMoeDualStreamLowSmemPPU._run_forward
        results = {}
        with _runtime(), envs.SGLANG_SAIL_DEEPGEMM_DENSE.override(True):
            moe = _build_moe(
                hidden=_PROBE_HIDDEN,
                num_experts=_PROBE_EXPERTS,
                shared_weights=shared_weights,
            )
            assert moe.mega_gate_supported
            hidden0 = _hidden(_PROBE_TOKENS, generator, _PROBE_HIDDEN)
            hidden_new = _hidden(_PROBE_TOKENS, generator, _PROBE_HIDDEN)
            for phase in _PHASES:
                with envs.SGLANG_SAIL_MEGAMOE_DUAL_STREAM_LOW_SMEM.override(
                    phase == "enabled"
                ):
                    hidden = hidden0.clone()
                    os.environ["DG_PRINT_CONFIGS"] = "0"
                    _flush_vendor_stdio()
                    print(f"---PHASE_BEGIN:{phase}---", flush=True)
                    shared_rec, routed_rec = [], []
                    _flush_vendor_stdio()
                    print(f"---EAGER_BEGIN:{phase}---", flush=True)
                    eager = run(
                        moe, hidden, True, shared_rec, routed_rec, _channel_fp8_ffn
                    ).clone()
                    expected_flag = "1" if phase == "enabled" else None
                    assert shared_rec == [expected_flag], shared_rec
                    assert routed_rec == [expected_flag], routed_rec
                    _flush_vendor_stdio()
                    print(f"---EAGER_END:{phase}---", flush=True)

                    static_in = hidden0.clone()
                    for _ in range(3):
                        run(moe, static_in, True, [], [], _channel_fp8_ffn)
                    stream = torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    graph = torch.cuda.CUDAGraph()
                    # Isolate the capture: warmup compiled the kernels with
                    # printing off, so enabling DG_PRINT_CONFIGS only here makes
                    # the captured gate config print uniquely (its message was
                    # never emitted before) without capture-time JIT. The scoped
                    # low-SMEM flags are active inside the captured forward.
                    _flush_vendor_stdio()
                    print(f"---CAPTURE_BEGIN:{phase}---", flush=True)
                    os.environ["DG_PRINT_CONFIGS"] = "1"
                    with torch.cuda.stream(stream):
                        with torch.cuda.graph(graph, stream=stream):
                            static_out = run(
                                moe, static_in, True, [], [], _channel_fp8_ffn
                            )
                    os.environ["DG_PRINT_CONFIGS"] = "0"
                    _flush_vendor_stdio()
                    print(f"---CAPTURE_END:{phase}---", flush=True)
                    torch.cuda.current_stream().wait_stream(stream)

                    static_in.copy_(hidden_new)
                    # Replay first and clone: the eager reference refreshes the
                    # cached dispatch buffer and must not repair the graph state.
                    graph.replay()
                    torch.cuda.synchronize()
                    replayed = static_out.clone()
                    if phase == "disabled2":
                        # Force a dedup-free log of the reverted default gate
                        # config so the parent can assert it unconditionally.
                        os.environ["DG_PRINT_CONFIGS"] = "1"
                        _observe_gate_config(
                            static_in,
                            moe.gate.weight,
                            moe.gate.e_score_correction_bias,
                        )
                        torch.cuda.synchronize()
                        os.environ["DG_PRINT_CONFIGS"] = "0"
                    _flush_vendor_stdio()
                    print(f"---PHASE_END:{phase}---", flush=True)
                    reference = run(
                        moe, static_in, False, [], [], _channel_fp8_ffn
                    ).clone()
                    torch.testing.assert_close(
                        replayed, reference, rtol=2e-2, atol=2e-2
                    )
                    results[phase] = {"eager": eager.cpu(), "replay": replayed.cpu()}
                    del graph
            mega_moe._MEGA_MOE_SYMM_BUFFER.clear()
        torch.save(results, os.path.join(out_dir, "probe.pt"))
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


if __name__ == "__main__":
    if "--low-smem-config-probe" in sys.argv:
        idx = sys.argv.index("--low-smem-config-probe")
        _config_probe(int(sys.argv[idx + 1]), sys.argv[idx + 2])
    elif "--low-smem-forward-probe" in sys.argv:
        idx = sys.argv.index("--low-smem-forward-probe")
        _forward_probe(int(sys.argv[idx + 1]), sys.argv[idx + 2])
    else:
        unittest.main()
