# SPDX-License-Identifier: Apache-2.0
"""Unit, isolation, SM-cap, UltraEP, and stream-overlap tests for Kimi-K3.1 PPU."""

from __future__ import annotations

import builtins
import os
import sys
import types
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe import mega_moe, ppu_mega_moe_ultra_ep
from sglang.srt.models.kimi_k3 import KimiK3MLAAttention
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=60, suite="extra-test-1-gpu-ppu")


@contextmanager
def _temp_env(**overrides):
    saved = {k: os.environ.get(k) for k in overrides}
    try:
        for k, v in overrides.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        yield
    finally:
        for k, prev in saved.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


def _make_fake_ultra_ep_module():
    mod = types.ModuleType("ultra_ep")
    ppu = types.ModuleType("ultra_ep.ppu")

    class FakeEvent:
        def __init__(self):
            self.waited = 0

        def current_stream_wait(self):
            self.waited += 1

    class FakePhysicalWeightPool:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class FakeReplicaWeightPool:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class FakeManager:
        def __init__(
            self,
            *,
            group,
            num_local_master_experts,
            num_local_redundant_experts,
        ):
            self.group = group
            self.rank = group.rank()
            self.num_local_master_experts = num_local_master_experts
            self.num_local_redundant_experts = num_local_redundant_experts
            self.num_global_physical_experts = group.size() * (
                num_local_master_experts + num_local_redundant_experts
            )
            self.physical_pools = {}
            self._replica_pool = None
            self.calls = []

        def register_physical_weight_pool(self, layer_id, pool):
            self.physical_pools[layer_id] = pool

        def replica_weight_pool(self):
            return self._replica_pool

        def register_replica_weight_pool(self, pool):
            self._replica_pool = pool

        def update_placement(self, layer_id, logical_ids):
            self.calls.append(("update_placement", layer_id, tuple(logical_ids.shape)))

        def weight_sync(self, layer_id, async_finish=True):
            ev = FakeEvent()
            self.calls.append(("weight_sync", layer_id, async_finish, ev))
            return ev

        def reroute(self, layer_id, logical_ids):
            self.calls.append(("reroute", layer_id))
            # Mutate input in place to verify caller-side cloning protects logical IDs
            logical_ids.add_(1)
            return logical_ids

    def allocate_symmetric_expert_tensors(group, tensors, flags):
        cloned = tuple(t.clone() for t in tensors)
        return SimpleNamespace(
            tensors=cloned,
            peer_base_ptrs=[0x1000 * (i + 1) for i in range(group.size())],
            backing=torch.empty(1, dtype=torch.uint8),
        )

    def allocate_local_expert_tensors(template_tensors, replicas):
        allocs = tuple(
            torch.zeros((replicas, *t.shape[1:]), dtype=t.dtype, device=t.device)
            for t in template_tensors
        )
        return SimpleNamespace(
            tensors=allocs,
            backing=torch.empty(1, dtype=torch.uint8),
        )

    ppu.Manager = FakeManager
    ppu.PhysicalWeightPool = FakePhysicalWeightPool
    ppu.ReplicaWeightPool = FakeReplicaWeightPool
    ppu.allocate_symmetric_expert_tensors = allocate_symmetric_expert_tensors
    ppu.allocate_local_expert_tensors = allocate_local_expert_tensors
    mod.ppu = ppu
    return mod, ppu


def _make_fake_experts(layer_id: int = 0, local_experts: int = 4, ep_size: int = 2):
    w1 = torch.ones((local_experts, 16, 8), dtype=torch.uint8)
    s1 = torch.ones((local_experts, 16, 1), dtype=torch.uint8)
    w2 = torch.ones((local_experts, 8, 4), dtype=torch.uint8)
    s2 = torch.ones((local_experts, 8, 1), dtype=torch.uint8)
    return SimpleNamespace(
        layer_id=layer_id,
        num_local_experts=local_experts,
        num_experts=local_experts * ep_size,
        num_fused_shared_experts=0,
        w13_weight=torch.nn.Parameter(w1, requires_grad=False),
        w13_weight_scale=torch.nn.Parameter(s1, requires_grad=False),
        w2_weight=torch.nn.Parameter(w2, requires_grad=False),
        w2_weight_scale=torch.nn.Parameter(s2, requires_grad=False),
        mega_l1_weights=(w1, s1),
        mega_l2_weights=(w2, s2),
    )


class TestKimiK31UltraEpEplbOverlapsPPU(unittest.TestCase):
    def test_new_environ_defaults_strict_opt_in(self):
        with _temp_env(
            SGLANG_SAIL_ULTRA_EP_PPU=None,
            SGLANG_SAIL_ULTRA_EP_PPU_REDUNDANT_PER_RANK=None,
            SGLANG_SAIL_ULTRA_EP_PPU_MIN_TOKENS_PER_RANK=None,
            SGLANG_SAIL_MEGA_MOE_EPLB_RESERVED_SMS=None,
            SGLANG_SAIL_KDA_DECODE_OVERLAP=None,
            SGLANG_SAIL_K31_MLA_GATE_VERIFY_160_OVERLAP=None,
            SGLANG_SAIL_K31_MLA_GATE_VERIFY_160_LATE=None,
        ):
            self.assertFalse(envs.SGLANG_SAIL_ULTRA_EP_PPU.get())
            self.assertEqual(envs.SGLANG_SAIL_ULTRA_EP_PPU_REDUNDANT_PER_RANK.get(), 16)
            self.assertEqual(
                envs.SGLANG_SAIL_ULTRA_EP_PPU_MIN_TOKENS_PER_RANK.get(), 512
            )
            self.assertEqual(envs.SGLANG_SAIL_MEGA_MOE_EPLB_RESERVED_SMS.get(), 0)
            self.assertFalse(envs.SGLANG_SAIL_KDA_DECODE_OVERLAP.get())
            self.assertFalse(envs.SGLANG_SAIL_K31_MLA_GATE_VERIFY_160_OVERLAP.get())
            self.assertFalse(envs.SGLANG_SAIL_K31_MLA_GATE_VERIFY_160_LATE.get())

    def test_ultra_ep_missing_package_raises_clear_error(self):
        real_import = builtins.__import__

        def _blocked_import(name, *args, **kwargs):
            if name == "ultra_ep" or name.startswith("ultra_ep."):
                raise ImportError("No module named 'ultra_ep'")
            return real_import(name, *args, **kwargs)

        with (
            mock.patch.dict(sys.modules, {}, clear=False),
            mock.patch.object(builtins, "__import__", side_effect=_blocked_import),
        ):
            sys.modules.pop("ultra_ep", None)
            sys.modules.pop("ultra_ep.ppu", None)
            with self.assertRaisesRegex(RuntimeError, "SGLANG_SAIL_ULTRA_EP_PPU=1"):
                ppu_mega_moe_ultra_ep.register_weights(
                    _make_fake_experts(), activation="situ"
                )

    def test_ultra_ep_register_weights_bypass_and_prepare(self):
        mod, ppu = _make_fake_ultra_ep_module()
        group = SimpleNamespace(size=lambda: 2, rank=lambda: 0)
        buffers = {}
        exec_cfg = SimpleNamespace(
            moe=SimpleNamespace(
                enable_eplb=False,
                enable_eplb_async=False,
                ep_dispatch_algorithm=None,
                ep_num_redundant_experts=0,
                init_expert_location="trivial",
                expert_distribution_recorder_mode=None,
            ),
            overlap=SimpleNamespace(enable_two_batch_overlap=False),
        )
        parallel_cfg = SimpleNamespace(
            moe_ep_group=SimpleNamespace(device_group=group),
            enable_dp_attention=False,
            attn_dp_size=1,
            dp_size=1,
        )
        spec_cfg = SimpleNamespace(speculative_algorithm=None)
        disagg_cfg = SimpleNamespace(disaggregation_mode="null")
        flags_cfg = SimpleNamespace(moe=SimpleNamespace(in_speculative_scope=False))

        with (
            _temp_env(
                SGLANG_SAIL_ULTRA_EP_PPU_REDUNDANT_PER_RANK="2",
                SGLANG_SAIL_ULTRA_EP_PPU_MIN_TOKENS_PER_RANK="512",
            ),
            mock.patch.dict(
                sys.modules, {"ultra_ep": mod, "ultra_ep.ppu": ppu}, clear=False
            ),
            mock.patch.object(ppu_mega_moe_ultra_ep, "get_exec", return_value=exec_cfg),
            mock.patch.object(
                ppu_mega_moe_ultra_ep, "get_parallel", return_value=parallel_cfg
            ),
            mock.patch.object(ppu_mega_moe_ultra_ep, "get_spec", return_value=spec_cfg),
            mock.patch.object(
                ppu_mega_moe_ultra_ep, "get_disagg", return_value=disagg_cfg
            ),
            mock.patch.object(
                ppu_mega_moe_ultra_ep, "get_flags", return_value=flags_cfg
            ),
            mock.patch.object(
                ppu_mega_moe_ultra_ep,
                "get_buffer",
                side_effect=lambda key, factory: buffers.setdefault(key, factory()),
            ),
        ):
            with self.assertRaisesRegex(ValueError, "SiTU MegaMoE"):
                ppu_mega_moe_ultra_ep.register_weights(
                    _make_fake_experts(layer_id=0), activation="swiglu"
                )

            e0 = _make_fake_experts(layer_id=0, local_experts=4, ep_size=2)
            e1 = _make_fake_experts(layer_id=1, local_experts=4, ep_size=2)
            ppu_mega_moe_ultra_ep.register_weights(e0, activation="situ")
            ppu_mega_moe_ultra_ep.register_weights(e1, activation="situ")
            mgr = e0._ppu_mega_ultra_ep
            self.assertIs(mgr, e1._ppu_mega_ultra_ep)
            self.assertEqual(mgr.num_global_physical_experts, 2 * (4 + 2))
            self.assertEqual(set(mgr.physical_pools.keys()), {0, 1})
            self.assertEqual(tuple(mgr.replica_weight_pool().w1.shape), (2, 16, 8))

            # Uniform single-DP non-CP fallback bypasses short extend (<512)
            with (
                mock.patch(
                    "sglang.srt.layers.dp_attention.get_dp_global_num_tokens",
                    return_value=[],
                ),
                mock.patch(
                    "sglang.srt.layers.attention.dsa.utils.is_dsa_enable_prefill_cp",
                    return_value=False,
                ),
                mock.patch(
                    "sglang.srt.runtime_context.get_forward",
                    return_value=SimpleNamespace(sp_active=False),
                ),
            ):
                self.assertFalse(
                    ppu_mega_moe_ultra_ep.should_use_ultra_ep_for_prefill(mgr, 256)
                )
                self.assertTrue(
                    ppu_mega_moe_ultra_ep.should_use_ultra_ep_for_prefill(mgr, 512)
                )

                # Heterogeneous multi-DP without global_tokens must fail-closed
                parallel_cfg.enable_dp_attention = True
                parallel_cfg.attn_dp_size = 4
                self.assertTrue(
                    ppu_mega_moe_ultra_ep.should_use_ultra_ep_for_prefill(mgr, 64)
                )

            # Rank-invariant global_tokens guarantees identical decision across
            # uneven CP/DP shards (ep_size=2, min_tokens=512 -> threshold 1024):
            # rank with 512 and rank with 511 both bypass when global=1023,
            # and empty rank (0 tokens) still participates when global=1024.
            self.assertFalse(
                ppu_mega_moe_ultra_ep.should_use_ultra_ep_for_prefill(
                    mgr, 512, global_tokens=1023
                )
            )
            self.assertFalse(
                ppu_mega_moe_ultra_ep.should_use_ultra_ep_for_prefill(
                    mgr, 511, global_tokens=1023
                )
            )
            self.assertTrue(
                ppu_mega_moe_ultra_ep.should_use_ultra_ep_for_prefill(
                    mgr, 0, global_tokens=1024
                )
            )

            # prepare_prefill invokes update_placement -> weight_sync -> reroute
            ids = torch.tensor([[0, 1], [2, 3]], dtype=torch.int64)
            routed, ev = ppu_mega_moe_ultra_ep.prepare_prefill(e0, ids.clone())
            self.assertTrue(
                torch.equal(ids, torch.tensor([[0, 1], [2, 3]], dtype=torch.int64))
            )
            self.assertTrue(torch.equal(routed, ids + 1))
            self.assertEqual(
                [c[0] for c in mgr.calls],
                ["update_placement", "weight_sync", "reroute"],
            )
            ev.current_stream_wait()
            self.assertEqual(ev.waited, 1)

    def test_mega_moe_sail_eplb_sm_reservation(self):
        class FakeDeepGemm:
            def __init__(self, sms=39):
                self.sms = sms

            def get_num_sms(self):
                return self.sms

            def set_num_sms(self, n):
                self.sms = n

        @contextmanager
        def _env_and_state(reserved_sms: int, eplb_active: bool, sm: int = 80):
            with (
                _temp_env(
                    SGLANG_SAIL_MEGA_MOE_EPLB_RESERVED_SMS=str(reserved_sms),
                    SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS="0",
                ),
                mock.patch.object(mega_moe, "_is_sail", True),
                mock.patch.object(mega_moe, "_device_sm", sm),
                mock.patch.object(mega_moe, "_cached_phys_sms", return_value=39),
                mock.patch.object(
                    mega_moe, "_is_sail_eplb_active", return_value=eplb_active
                ),
            ):
                yield

        with _env_and_state(reserved_sms=0, eplb_active=True, sm=80):
            self.assertIsNone(mega_moe._mega_moe_max_num_sms())

        with _env_and_state(reserved_sms=1, eplb_active=False, sm=80):
            self.assertIsNone(mega_moe._mega_moe_max_num_sms())

        dg = FakeDeepGemm(39)
        with _env_and_state(reserved_sms=1, eplb_active=True, sm=80):
            self.assertEqual(mega_moe._mega_moe_max_num_sms(), 38)
            with mega_moe._configure_mega_moe_deep_gemm_num_sms(dg):
                self.assertEqual(dg.get_num_sms(), 38)
            self.assertEqual(dg.get_num_sms(), 39)

        dg = FakeDeepGemm(39)
        with _env_and_state(reserved_sms=2, eplb_active=True, sm=80):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                with mega_moe._configure_mega_moe_deep_gemm_num_sms(dg):
                    self.assertEqual(dg.get_num_sms(), 37)
                    raise RuntimeError("boom")
            self.assertEqual(dg.get_num_sms(), 39)

    def test_mla_gate_verify_160_overlap_gating_and_cleanup(self):
        class FakeStream:
            def __init__(self):
                self.waits = 0

            def wait_stream(self, other):
                self.waits += 1

        dummy = object.__new__(KimiK3MLAAttention)
        dummy._gate_alt_stream = FakeStream()
        dummy._gate_pending_stream = None
        dummy._gate_bs_limit = 64
        dummy._gate_overlap_verify_160 = True

        verify_fb = SimpleNamespace(
            forward_mode=SimpleNamespace(is_target_verify=lambda: True)
        )
        decode_fb = SimpleNamespace(
            forward_mode=SimpleNamespace(is_target_verify=lambda: False)
        )

        with (
            mock.patch(
                "sglang.srt.models.kimi_k3.get_is_capture_mode", return_value=True
            ),
            mock.patch(
                "sglang.srt.models.kimi_k3.is_in_breakable_cuda_graph",
                return_value=False,
            ),
            mock.patch("torch.cuda.current_stream", return_value=FakeStream()),
        ):
            for rows in (80, 160, 320, 640, 1280, 1536):
                dummy._fork_output_gate(torch.empty((rows, 16)), verify_fb)
                self.assertIs(dummy._gate_pending_stream, dummy._gate_alt_stream)

            for rows, fb in ((161, verify_fb), (1600, verify_fb), (160, decode_fb)):
                dummy._fork_output_gate(torch.empty((rows, 16)), fb)
                self.assertIsNone(dummy._gate_pending_stream)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA/PPU device required")
    def test_mla_gate_alt_stream_cuda_graph_parity(self):
        device = torch.device("cuda")
        torch.manual_seed(0)
        w = torch.randn((128, 64), dtype=torch.bfloat16, device=device)

        class _FakeGProj:
            def __call__(self, x):
                return torch.nn.functional.linear(x, w), None

        dummy = object.__new__(KimiK3MLAAttention)
        dummy.g_proj = _FakeGProj()
        alt = torch.cuda.Stream(device=device)
        dummy._gate_alt_stream = alt
        dummy._gate_pending_stream = None

        for rows in (80, 160, 320, 640):
            x = torch.randn((rows, 64), dtype=torch.bfloat16, device=device)
            ref = torch.nn.functional.linear(x, w)

            alt.wait_stream(torch.cuda.current_stream())
            dummy._gate_pending_stream = alt
            _ = dummy._compute_output_gate(x)
            torch.cuda.synchronize()

            x_static = x.clone()
            out_static = torch.empty_like(ref)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                alt.wait_stream(torch.cuda.current_stream())
                dummy._gate_pending_stream = alt
                out_static.copy_(dummy._compute_output_gate(x_static))
            g.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(out_static, ref))

    def test_rocm_per_token_quant_fp8_isolation(self):
        from pathlib import Path

        from sglang.kernels.ops.quantization import per_token_quant_fp8 as ptq

        cuh = (
            Path(ptq.__file__).resolve().parents[2]
            / "jit"
            / "csrc"
            / "gemm"
            / "per_token_quant_fp8.cuh"
        )
        src = cuh.read_text()
        self.assertLess(
            src.index("inline bool ptq_ranges_overlap"),
            src.index("#ifndef USE_ROCM\n// Match AOT"),
        )
        captured_wrappers = {}

        def _fake_load_jit(*args, **kwargs):
            captured_wrappers["names"] = [w[0] for w in kwargs["cuda_wrappers"]]
            return SimpleNamespace()

        fn = getattr(
            ptq._jit_per_token_quant_fp8_module,
            "__wrapped__",
            ptq._jit_per_token_quant_fp8_module,
        )
        with (
            mock.patch.object(torch.version, "hip", "6.3.0"),
            mock.patch.object(ptq, "is_sail_runtime", return_value=False),
            mock.patch.object(
                ptq,
                "current_arch",
                return_value=SimpleNamespace(is_sm=lambda *a: False),
            ),
            mock.patch.object(ptq, "load_jit", side_effect=_fake_load_jit),
        ):
            fn(torch.bfloat16, False)
        self.assertEqual(captured_wrappers["names"], ["per_token_quant_fp8"])

    def test_online_fp8_post_quant_hook_runs_after_postprocess_and_reload(self):
        from sglang.srt.layers.quantization.online_channelwise_fp8 import (
            OnlineChannelwiseFp8LinearMethod,
        )

        qm = OnlineChannelwiseFp8LinearMethod()
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(
            torch.ones((16, 16), dtype=torch.bfloat16), requires_grad=False
        )
        seen_dtypes = []
        layer._sail_post_fp8_weight_hooks = [
            lambda: seen_dtypes.append(
                (layer.weight.dtype, getattr(layer, "channel_scale", None) is not None)
            )
        ]

        def _fake_quant(x, output_q=None, output_s=None):
            q = torch.zeros(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
            s = torch.ones((x.shape[0], 1), dtype=torch.float32, device=x.device)
            if output_q is not None:
                output_q.copy_(q)
                output_s.copy_(s)
                return output_q, output_s
            return q, s

        with mock.patch(
            "sglang.srt.layers.quantization.online_channelwise_fp8.sglang_per_token_quant_fp8",
            side_effect=_fake_quant,
        ):
            qm.process_weights_after_loading(layer)
            self.assertEqual(seen_dtypes, [(torch.float8_e4m3fn, True)])
            qm.stage_reload_on_host(layer)
            qm.finish_reload_from_host(layer, torch.device("cpu"))
            self.assertEqual(
                seen_dtypes,
                [(torch.float8_e4m3fn, True), (torch.float8_e4m3fn, True)],
            )

        # Verify KimiK3DeltaAttention registers the hook while weights are still
        # BF16 (before postprocess_weights), builds _ppu_qkvgbfa_w once FP8
        # quantization completes, and preserves Parameter.weight_loader in place.
        from sglang.srt.models.kimi_k3 import KimiK3DeltaAttention

        attn = object.__new__(KimiK3DeltaAttention)
        torch.nn.Module.__init__(attn)
        attn.use_full_rank_gate = True
        attn._bfa_scale = None
        attn._bfa_f_b_w = torch.ones((16, 16), dtype=torch.bfloat16)
        attn._bfa_w = torch.ones((16, 16), dtype=torch.bfloat16)
        attn._ppu_qkvgbfa_w = None
        attn._ppu_qkvgbfa_scale = None
        attn._ppu_qkvgbfa_sizes = None
        attn._ppu_qkvgbfa_checked = False
        attn.split_sizes = [48, 16]

        qkvg = torch.nn.Module()
        qkvg.quant_method = OnlineChannelwiseFp8LinearMethod()
        orig_param = torch.nn.Parameter(
            torch.ones((64, 16), dtype=torch.bfloat16), requires_grad=False
        )
        sentinel_loader = object()
        orig_param.weight_loader = sentinel_loader
        qkvg.weight = orig_param
        attn.fused_qkvg_proj = qkvg
        attn.f_a_proj = SimpleNamespace(
            weight=torch.ones((16, 16), dtype=torch.bfloat16)
        )
        attn.b_proj = SimpleNamespace(weight=torch.ones((8, 16), dtype=torch.bfloat16))

        with (
            _temp_env(SGLANG_SAIL_KIMI_KDA_FUSE_BFA_W8A8="1"),
            mock.patch("sglang.srt.models.kimi_k3.is_sail", return_value=True),
            mock.patch(
                "sglang.srt.models.kimi_k3.get_lora",
                return_value=SimpleNamespace(enable_lora=False, lora_paths=None),
            ),
            mock.patch(
                "sglang.srt.models.kimi_k3.get_exec",
                return_value=SimpleNamespace(
                    offload=SimpleNamespace(cpu_offload_gb=0, offload_group_size=-1),
                    cpu_offload_gb=0,
                ),
            ),
            mock.patch("torch.cuda.is_current_stream_capturing", return_value=False),
            mock.patch(
                "sglang.srt.layers.quantization.online_channelwise_fp8.sglang_per_token_quant_fp8",
                side_effect=_fake_quant,
            ),
            mock.patch(
                "sglang.kernels.ops.quantization.fp8_kernel.sglang_per_token_quant_fp8",
                side_effect=_fake_quant,
            ),
        ):
            # Must register hook BEFORE postprocess_weights (weight is BF16)
            attn._register_ppu_w8a8_qkvgbfa_hook()
            self.assertEqual(len(getattr(qkvg, "_sail_post_fp8_weight_hooks", [])), 1)
            # Simulate CUDA tensors when CUDA is available; verify hook fires
            if torch.cuda.is_available():
                qkvg.weight.data = qkvg.weight.data.cuda()
                attn.f_a_proj.weight = attn.f_a_proj.weight.cuda()
                attn.b_proj.weight = attn.b_proj.weight.cuda()
                qkvg.quant_method.process_weights_after_loading(qkvg)
                self.assertIsNotNone(attn._ppu_qkvgbfa_w)
                self.assertEqual(attn._ppu_qkvgbfa_sizes, (48, 64, 80, 88))
                self.assertIs(qkvg.weight, orig_param)
                self.assertIs(qkvg.weight.weight_loader, sentinel_loader)
                # Positive offload_group_size must disable fusion (default -1 keeps it enabled)
                with mock.patch(
                    "sglang.srt.models.kimi_k3.get_exec",
                    return_value=SimpleNamespace(
                        offload=SimpleNamespace(cpu_offload_gb=0, offload_group_size=1),
                        cpu_offload_gb=0,
                    ),
                ):
                    attn._try_build_ppu_w8a8_qkvgbfa()
                    self.assertIsNone(attn._ppu_qkvgbfa_w)

    def test_kda_idle_guard_and_unified_slot_translation(self):
        import sys

        from sglang.srt.mem_cache.memory_pool import (
            HybridReqToTokenPool,
            _has_pending_kda_lazy_or_events,
        )
        from sglang.srt.mem_cache.unified_memory_pool import UnifiedMambaSlotAllocator

        saved_ppu = sys.modules.pop("sglang.kernels.jit.kda_replayssm_ppu", None)
        saved_spec = sys.modules.pop(
            "sglang.kernels.ops.attention.linear.kda_replayssm_spec_decode", None
        )
        try:
            with mock.patch(
                "sglang.srt.mem_cache.memory_pool.is_sail", return_value=True
            ):
                self.assertFalse(_has_pending_kda_lazy_or_events())
            self.assertNotIn("sglang.kernels.jit.kda_replayssm_ppu", sys.modules)
            self.assertNotIn(
                "sglang.kernels.ops.attention.linear.kda_replayssm_spec_decode",
                sys.modules,
            )
        finally:
            if saved_ppu is not None:
                sys.modules["sglang.kernels.jit.kda_replayssm_ppu"] = saved_ppu
            if saved_spec is not None:
                sys.modules[
                    "sglang.kernels.ops.attention.linear.kda_replayssm_spec_decode"
                ] = saved_spec

        # Verify HybridReqToTokenPool._resolve_kda_physical_slots delegates to
        # UnifiedMambaSlotAllocator.translate() rather than identity virtual IDs.
        v2p = torch.tensor([10, 20, 30, 40], dtype=torch.int64)
        fake_mea = SimpleNamespace(
            ids=SimpleNamespace(virtual_to_physical=v2p),
            free=lambda idx, owned=False: None,
            clear=lambda: None,
        )
        alloc = UnifiedMambaSlotAllocator(
            fake_mea,
            device="cpu",
            take=lambda n: torch.tensor([1, 2], dtype=torch.int64),
            fits=lambda n: True,
            estimate=lambda: 4,
            temporal=torch.empty((1, 64, 1, 1)),
        )
        pool = object.__new__(HybridReqToTokenPool)
        pool.device = "cpu"
        pool.state = SimpleNamespace(slots=alloc)
        phys = pool._resolve_kda_physical_slots(torch.tensor([1, 3], dtype=torch.int64))
        self.assertTrue(torch.equal(phys, torch.tensor([20, 40], dtype=torch.int64)))

        flush_calls = []
        with (
            mock.patch(
                "sglang.srt.mem_cache.memory_pool._has_pending_kda_lazy_or_events",
                return_value=True,
            ),
            mock.patch(
                "sglang.srt.mem_cache.memory_pool._flush_pending_kda_for_slot_op",
                side_effect=lambda dev, **kw: flush_calls.append(kw),
            ),
        ):
            alloc.alloc(2)
            alloc.free(torch.tensor([2], dtype=torch.int64))
            alloc.clear()
        self.assertNotIn("slots", flush_calls[0])
        self.assertTrue(torch.equal(flush_calls[1]["slots"], torch.tensor([20, 30])))
        self.assertTrue(torch.equal(flush_calls[2]["slots"], torch.tensor([30])))
        self.assertTrue(flush_calls[3]["reset_all"])

        # Unified Memory Pool must fail-closed disable KDA lazy-commit verify
        # so band relayout (`arena.move_units`) can never move uncommitted slots.
        from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
            _is_dense_target_verify,
        )

        fake_fb = SimpleNamespace(
            batch_size=32,
            forward_mode=SimpleNamespace(is_target_verify=lambda: True),
            spec_info=SimpleNamespace(draft_token_num=4, ragged_verify_layout=None),
            ragged_verify_layout=None,
        )
        self.assertFalse(
            _is_dense_target_verify(
                fake_fb,
                req_to_token_pool=pool,
                state_pool=SimpleNamespace(
                    _is_unified_mamba_pool=True,
                    mamba_cache=SimpleNamespace(_is_unified_mamba_pool=True),
                ),
            )
        )

    def test_dflash_presharded_cache_entries(self):
        from sglang.srt.layers.quantization import online_channelwise_fp8 as ocfp8

        dummy_cfg = SimpleNamespace(hf_config=SimpleNamespace(model_type="dflash"))
        with (
            mock.patch.object(
                ocfp8, "get_platform", return_value=SimpleNamespace(is_sail=True)
            ),
            mock.patch.object(ocfp8, "sail_is_kimi_w8a8_enabled", return_value=False),
            _temp_env(
                SGLANG_SAIL_DFLASH_MLP_W8A8="1",
                SGLANG_SAIL_DFLASH_FC_W8A8="1",
            ),
        ):
            entries = ocfp8.sail_kimi_presharded_shard_config_entries(dummy_cfg)
        self.assertEqual(
            entries,
            {"sail_dflash_mlp_w8a8": True, "sail_dflash_fc_w8a8": True},
        )

    def test_kda_replayssm_native_shape_guards(self):
        from sglang.srt.configs.mamba_utils import sail_kda_replayssm_native_enabled

        def _params(hd=128, hkd=128, nh=16, nkh=16, nspec=4, dt=torch.bfloat16):
            return SimpleNamespace(
                is_kda=True,
                dtype=SimpleNamespace(temporal=dt),
                shape=SimpleNamespace(
                    head_dim=hd,
                    head_k_dim=hkd,
                    num_heads=nh,
                    num_k_heads=nkh,
                    num_spec=nspec,
                ),
            )

        with (
            _temp_env(SGLANG_SAIL_KDA_VERIFY_TC_WY="1"),
            mock.patch("sglang.srt.utils.device.is_sail", return_value=True),
        ):
            self.assertTrue(
                sail_kda_replayssm_native_enabled(
                    _params(), speculative_num_draft_tokens=4
                )
            )
            self.assertFalse(
                sail_kda_replayssm_native_enabled(
                    _params(hd=64), speculative_num_draft_tokens=4
                )
            )
            self.assertFalse(
                sail_kda_replayssm_native_enabled(
                    _params(hkd=64), speculative_num_draft_tokens=4
                )
            )
            self.assertFalse(
                sail_kda_replayssm_native_enabled(
                    _params(nh=16, nkh=8), speculative_num_draft_tokens=4
                )
            )
            self.assertFalse(
                sail_kda_replayssm_native_enabled(
                    _params(nh=0, nkh=0), speculative_num_draft_tokens=4
                )
            )
            self.assertFalse(
                sail_kda_replayssm_native_enabled(
                    _params(nspec=9), speculative_num_draft_tokens=4
                )
            )
            self.assertFalse(
                sail_kda_replayssm_native_enabled(
                    _params(nspec=0), speculative_num_draft_tokens=9
                )
            )
            self.assertTrue(
                sail_kda_replayssm_native_enabled(
                    _params(nspec=0), speculative_num_draft_tokens=4
                )
            )
            self.assertFalse(
                sail_kda_replayssm_native_enabled(
                    _params(dt=torch.float32), speculative_num_draft_tokens=4
                )
            )
            with mock.patch(
                "sglang.srt.runtime_context.get_spec",
                side_effect=RuntimeError("uninitialized"),
            ):
                self.assertFalse(sail_kda_replayssm_native_enabled(_params()))
            for mode, expected in (
                ("static", True),
                ("compact", False),
                ("cap-accept", False),
            ):
                with _temp_env(SGLANG_RAGGED_VERIFY_MODE=mode):
                    self.assertEqual(
                        sail_kda_replayssm_native_enabled(
                            _params(), speculative_num_draft_tokens=4
                        ),
                        expected,
                    )

    def test_presharded_loader_reinvokes_sail_post_fp8_hooks_after_apply(self):
        import json
        import tempfile
        from pathlib import Path

        from sglang.srt.model_loader import loader as loader_mod
        from sglang.srt.model_loader.loader import PreshardedModelLoader

        class _FakeQuantMethod:
            def process_weights_after_loading(self, module):
                hooks = getattr(module, "_sail_post_fp8_weight_hooks", None)
                if hooks:
                    for h in hooks:
                        h()

        class _FakeAttn(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Module()
                self.proj.quant_method = _FakeQuantMethod()
                self.proj.weight = torch.nn.Parameter(
                    torch.zeros((4, 4), dtype=torch.bfloat16), requires_grad=False
                )
                self.f_a_weight = torch.nn.Parameter(
                    torch.zeros((2, 4), dtype=torch.bfloat16), requires_grad=False
                )
                self.captured_fa_sums = []
                self.proj._sail_post_fp8_weight_hooks = [self._hook]

            def _hook(self):
                self.captured_fa_sums.append(float(self.f_a_weight.sum().item()))

        fake_model = _FakeAttn()
        presharded_loader = object.__new__(PreshardedModelLoader)
        presharded_loader.load_config = SimpleNamespace()
        presharded_loader._verify_on_load = False
        presharded_loader._world_rank_and_size = lambda: (0, 1)
        presharded_loader._read_presharded_file = lambda path, keys: {
            "f_a_weight": torch.full((2, 4), 3.0, dtype=torch.bfloat16),
            "proj.weight": torch.full((4, 4), 2.0, dtype=torch.bfloat16),
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            plan = {
                "version": PreshardedModelLoader.PLAN_VERSION,
                "rank_to_reads": {
                    "0": [
                        {
                            "filename": "shard0.safetensors",
                            "stored_key": "proj.weight",
                            "name": "proj.weight",
                        },
                        {
                            "filename": "shard0.safetensors",
                            "stored_key": "f_a_weight",
                            "name": "f_a_weight",
                        },
                    ]
                },
            }
            (Path(tmpdir) / PreshardedModelLoader.CHECKSUM_FILENAME).write_text(
                json.dumps(plan)
            )
            with (
                mock.patch.object(
                    loader_mod, "_get_quantization_config", return_value=None
                ),
                mock.patch.object(
                    loader_mod, "_initialize_model", return_value=fake_model
                ),
            ):
                presharded_loader._load_from_presharded(
                    SimpleNamespace(dtype=torch.bfloat16),
                    SimpleNamespace(device="cpu"),
                    tmpdir,
                )

        # Hook ran before file apply (on zeros) AND again after _apply_presharded_file
        # with the real disk-loaded f_a weights (2*4*3.0 = 24.0).
        self.assertEqual(fake_model.captured_fa_sums, [0.0, 24.0])

    def test_unified_memory_pool_passes_allow_lazy_false(self):
        from sglang.kernels.jit import kda_replayssm_ppu
        from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend
        from sglang.srt.layers.attention.linear.kernels import kda_flashkda

        with (
            _temp_env(
                SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT="1",
                SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT_MIN_BS="1",
            ),
            mock.patch.object(kda_replayssm_ppu, "is_sail", return_value=True),
            mock.patch.object(kda_replayssm_ppu, "_is_pp_gt_1", return_value=False),
        ):
            self.assertFalse(
                kda_replayssm_ppu.is_kda_lazy_verify_eligible(
                    batch_size=32, allow_lazy=False
                )
            )

        # Verify FlashKDAKernel.target_verify forwards allow_lazy=False
        captured = {}

        def _fake_sail_tv(**kwargs):
            captured["flashkda_allow_lazy"] = kwargs["allow_lazy"]
            return kwargs["q"]

        kernel = kda_flashkda.FlashKDAKernel()
        with (
            _temp_env(SGLANG_SAIL_KDA_VERIFY_TC_WY="1"),
            mock.patch.object(kda_flashkda, "is_sail", return_value=True),
            mock.patch.object(
                kda_replayssm_ppu, "target_verify", side_effect=_fake_sail_tv
            ),
        ):
            q = torch.zeros((1, 4, 2, 128), dtype=torch.bfloat16)
            kernel.target_verify(
                A_log=torch.zeros((2,)),
                dt_bias=torch.zeros((2, 128)),
                q=q,
                k=q,
                v=q,
                a=q,
                b=torch.zeros((1, 4, 2)),
                ssm_states=torch.zeros((4, 2, 128, 128), dtype=torch.bfloat16),
                cache_indices=torch.zeros((1,), dtype=torch.int32),
                query_start_loc=torch.zeros((2,), dtype=torch.int32),
                intermediate_states_buffer=None,
                intermediate_state_indices=torch.zeros((1,), dtype=torch.int32),
                cache_steps=4,
                retrieve_parent_token=None,
                lower_bound=-5.0,
                native_correction=torch.zeros((4, 2, 4, 128)),
                native_key=torch.zeros((4, 2, 4, 128)),
                native_decay=torch.zeros((4, 2, 4, 128)),
                allow_lazy=False,
            )
        self.assertIs(captured["flashkda_allow_lazy"], False)

        # Verify KDAAttnBackend._forward_target_verify passes allow_lazy=False
        # when mamba_cache_params or state_pool is marked _is_unified_mamba_pool.
        backend = object.__new__(KDAAttnBackend)
        backend.topk = 1
        backend.accept_lens_pool = None
        backend.verify_intermediate_state_indices = torch.zeros((4,), dtype=torch.int32)
        backend.req_to_token_pool = SimpleNamespace(size=4)
        backend.state_pool = SimpleNamespace(
            _is_unified_mamba_pool=True, replayssm_request_ring=False
        )
        mamba_cache = SimpleNamespace(
            conv=[torch.zeros((4, 4, 128))],
            temporal=torch.zeros((4, 1, 128, 128), dtype=torch.bfloat16),
            intermediate_ssm=None,
            intermediate_conv_window=[torch.zeros((4, 4, 4, 128))],
            replayssm_rawv=None,
            replayssm_correction=torch.zeros((4, 1, 4, 128)),
            replayssm_normkey=torch.zeros((4, 1, 4, 128)),
            replayssm_decay=torch.zeros((4, 1, 4, 128)),
            _is_unified_mamba_pool=True,
        )
        backend.state_layer_cache = lambda _layer_id: mamba_cache
        backend.forward_metadata = SimpleNamespace(
            query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
            mamba_cache_indices=torch.tensor([0], dtype=torch.int32),
            retrieve_next_token=None,
            retrieve_next_sibling=None,
            retrieve_parent_token=None,
        )

        def _fake_disp_tv(**kwargs):
            captured["backend_allow_lazy"] = kwargs["allow_lazy"]
            return kwargs["q"]

        backend.kernel_dispatcher = SimpleNamespace(
            verify_backend=SimpleNamespace(is_flashkda=lambda: True),
            target_verify=_fake_disp_tv,
        )
        layer = SimpleNamespace(
            layer_id=0,
            q_dim=128,
            k_dim=128,
            v_dim=128,
            head_q_dim=128,
            head_k_dim=128,
            head_v_dim=128,
            num_v_heads=1,
            conv_weights=torch.zeros((384, 4)),
            bias=None,
            A_log=torch.zeros((1,)),
            dt_bias=torch.zeros((1, 128)),
            lower_bound=-5.0,
        )
        fb = SimpleNamespace(
            req_pool_indices=torch.tensor([0], dtype=torch.int32),
            spec_info=SimpleNamespace(draft_token_num=4),
            ragged_verify_layout=None,
            forward_mode=SimpleNamespace(
                is_target_verify=lambda: True, is_idle=lambda: False
            ),
        )
        with (
            mock.patch(
                "sglang.srt.layers.attention.linear.kda_backend.causal_conv1d_update",
                return_value=torch.zeros((1, 384, 4), dtype=torch.bfloat16),
            ),
            mock.patch("torch.cuda.is_available", return_value=False),
        ):
            backend._forward_target_verify(
                layer,
                fb,
                torch.zeros((4, 384), dtype=torch.bfloat16),
                torch.zeros((1, 4, 1, 128), dtype=torch.bfloat16),
                torch.zeros((1, 4, 1), dtype=torch.bfloat16),
            )
        self.assertIs(captured["backend_allow_lazy"], False)

    def test_kda_overlap_fb_disabled_in_breakable_graph_and_sp(self):
        from sglang.srt.models.kimi_k3 import KimiK3DeltaAttention

        attn = object.__new__(KimiK3DeltaAttention)
        torch.nn.Module.__init__(attn)
        attn.do_fuse_qkvbfg = True
        attn.use_full_rank_gate = True
        attn._kda_hip_fused_decode_ready = False
        attn._kda_fused_decode_ready = False
        attn._ppu_qkvgbfa_w = torch.empty((1, 1))
        attn._bfa_alt_stream = SimpleNamespace(wait_stream=lambda _s: None)
        attn._bfa_f_b_w = torch.empty((1, 1))
        attn.head_dim = 128
        attn.o_norm = lambda x, _g: x

        seen_defer = []
        attn.forward_qkvbfg_fused = lambda _hs, **kw: (
            seen_defer.append(kw["defer_f_b"])
            or (
                torch.zeros((1, 4, 128), dtype=torch.bfloat16),
                torch.zeros((4, 1), dtype=torch.bfloat16),
                torch.zeros((4, 128), dtype=torch.bfloat16),
                torch.zeros((4, 128), dtype=torch.bfloat16),
            )
        )
        attn.attn = lambda *a, **kw: torch.zeros((1, 4, 1, 128), dtype=torch.bfloat16)

        verify_fb = SimpleNamespace(
            forward_mode=SimpleNamespace(
                is_decode=lambda: False,
                is_target_verify=lambda: True,
                is_draft_extend_v2=lambda: False,
                is_idle=lambda: False,
                is_context_parallel_extend=lambda: False,
            ),
            logical_forward_mode=SimpleNamespace(is_decode=lambda: False),
            attn_cp_metadata=None,
        )
        prefill_fb = SimpleNamespace(
            forward_mode=SimpleNamespace(
                is_decode=lambda: False,
                is_target_verify=lambda: False,
                is_draft_extend_v2=lambda: False,
                is_idle=lambda: False,
                is_context_parallel_extend=lambda: False,
            ),
            logical_forward_mode=SimpleNamespace(is_decode=lambda: False),
            attn_cp_metadata=None,
        )
        hs = torch.zeros((4, 128), dtype=torch.bfloat16)
        with (
            _temp_env(
                SGLANG_SAIL_KDA_PREFILL_OVERLAP_FB="1",
                SGLANG_SAIL_KDA_DECODE_OVERLAP="1",
            ),
            mock.patch("sglang.srt.models.kimi_k3.is_sail", return_value=True),
            mock.patch(
                "sglang.srt.models.kimi_k3.cp_interleave_to_sequence_order",
                side_effect=lambda x, _fb: x,
            ),
        ):
            for cp_active, fb in ((False, verify_fb), (True, prefill_fb)):
                with mock.patch(
                    "sglang.srt.models.kimi_k3.is_cp_active", return_value=cp_active
                ):
                    with (
                        mock.patch(
                            "sglang.srt.models.kimi_k3.is_in_breakable_cuda_graph",
                            return_value=True,
                        ),
                        mock.patch(
                            "sglang.srt.models.kimi_k3.get_forward",
                            return_value=SimpleNamespace(sp_active=False),
                        ),
                    ):
                        attn.forward_pre_o_proj(
                            hidden_states=hs,
                            positions=torch.arange(4),
                            forward_batch=fb,
                            zero_allocator=None,
                        )
                    with (
                        mock.patch(
                            "sglang.srt.models.kimi_k3.is_in_breakable_cuda_graph",
                            return_value=False,
                        ),
                        mock.patch(
                            "sglang.srt.models.kimi_k3.get_forward",
                            return_value=SimpleNamespace(sp_active=True),
                        ),
                    ):
                        attn.forward_pre_o_proj(
                            hidden_states=hs,
                            positions=torch.arange(4),
                            forward_batch=fb,
                            zero_allocator=None,
                        )
        self.assertEqual(seen_defer, [False, False, False, False])

    def test_kda_replayssm_state_tied_to_runtime_context_reset(self):
        from sglang.kernels.jit import kda_replayssm_ppu
        from sglang.srt.runtime_context import get_resources, reset_context

        reset_context()
        self.assertIsNone(get_resources().sail_kda_replayssm_state)

        state = kda_replayssm_ppu.get_kda_replayssm_state()
        self.assertIs(get_resources().sail_kda_replayssm_state, state)

        dummy_t = torch.zeros((1,), dtype=torch.int32)
        tbl = kda_replayssm_ppu._LazyCommitTable(
            pending_accept=dummy_t,
            pending_track=dummy_t,
            pending_track_step=dummy_t,
            compact_slots=dummy_t,
            compact_accepts=dummy_t,
            compact_tracks=dummy_t,
            compact_track_steps=dummy_t,
            compact_count=dummy_t,
            _pending_accept_buf=dummy_t,
            _pending_track_buf=dummy_t,
            _pending_track_step_buf=dummy_t,
            temporal=dummy_t,
            correction=dummy_t,
            normkey=dummy_t,
            decay=dummy_t,
            has_pending=True,
        )
        state.lazy_commit_tables[(0, 12345, 8)] = tbl
        state.has_pending_lazy_commit[0] = True
        state.last_verify_lazy[0] = True
        state.lazy_verify_call_count[0] = 7
        state.captured_graph_is_lazy[(0, 32)] = True
        state.commit_streams[0] = object()

        flushed_devs = []
        with mock.patch.object(
            kda_replayssm_ppu,
            "flush_pending_kda_commit",
            side_effect=lambda d: flushed_devs.append(d),
        ):
            reset_context()

        self.assertEqual(flushed_devs, [0])
        self.assertIsNone(get_resources().sail_kda_replayssm_state)
        self.assertIsNone(tbl.temporal)
        self.assertIsNone(tbl.correction)
        self.assertIsNone(tbl.normkey)
        self.assertIsNone(tbl.decay)
        self.assertEqual(state.lazy_commit_tables, {})
        self.assertEqual(state.has_pending_lazy_commit, {})
        self.assertEqual(state.last_verify_lazy, {})
        self.assertEqual(state.lazy_verify_call_count, {})
        self.assertEqual(state.captured_graph_is_lazy, {})
        self.assertEqual(state.commit_streams, {})
        self.assertFalse(kda_replayssm_ppu.has_any_pending_lazy_commit())


if __name__ == "__main__":
    unittest.main()
