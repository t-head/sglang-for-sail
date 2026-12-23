# SPDX-License-Identifier: Apache-2.0
"""CPU checks for Kimi PPU compact CP output and UltraEP placement."""

from __future__ import annotations

import builtins
import sys
import types
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail import kimi_k3 as backend
from sglang.srt.layers.cp.interleave import InterleaveContextParallelMetadata
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=10, suite="extra-test-1-gpu-ppu")


class TestCompactCP(unittest.TestCase):
    def test_uneven_and_empty_ranks(self):
        for lengths in ([5], [2, 5, 4], [1, 1, 1], [4, 4, 4]):
            with self.subTest(lengths=lengths):
                x = torch.arange(sum(lengths) * 4).view(-1, 4)
                shards = []
                for rank in range(4):
                    group = SimpleNamespace(
                        rank_in_group=rank, world_size=4, all_reduce=lambda rows: rows
                    )
                    shards.append(backend._gather_last(x[rank::4], lengths, group))
                reference = x[torch.tensor(lengths).cumsum(0) - 1]
                torch.testing.assert_close(sum(shards), reference)

    def test_full_output_and_special_layout_fall_back(self):
        meta = InterleaveContextParallelMetadata(total_seq_lens=7, bs=2)
        batch = SimpleNamespace(
            attn_cp_metadata=meta,
            forward_mode=ForwardMode.EXTEND,
            _original_forward_mode=None,
            extend_seq_lens_cpu=[2, 5],
            return_logprob=False,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            token_indices_to_pool=None,
            multi_item_delimiter_indices=None,
            attn_tp_sequence_sharded=True,
        )
        parallel = SimpleNamespace(attn_tp_size=1)
        with (
            mock.patch.object(backend, "get_parallel", return_value=parallel),
            mock.patch.object(
                backend, "get_forward", return_value=SimpleNamespace(sp_active=False)
            ),
        ):
            self.assertTrue(backend._can_gather_last(batch))
            with mock.patch.object(parallel, "attn_tp_size", 2):
                self.assertFalse(backend._can_gather_last(batch))
            for key, value in (
                ("return_logprob", True),
                ("capture_hidden_mode", CaptureHiddenMode.FULL),
                ("forward_mode", ForwardMode.TARGET_VERIFY),
                ("token_indices_to_pool", [1]),
                ("multi_item_delimiter_indices", [1]),
                ("extend_seq_lens_cpu", [2, 0]),
                ("extend_seq_lens_cpu", [2, 4]),
            ):
                with self.subTest(key=key), mock.patch.object(batch, key, value):
                    self.assertFalse(backend._can_gather_last(batch))
            meta.gather_index = torch.tensor([1, 0])
            self.assertFalse(backend._can_gather_last(batch))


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
        moe_runner_config=SimpleNamespace(activation="situ"),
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


class TestUltraEP(unittest.TestCase):
    def test_defaults(self):
        for switch in (
            envs.SGLANG_SAIL_ULTRA_EP_PPU,
            envs.SGLANG_SAIL_CP_GATHER_LAST_TOKENS,
            envs.SGLANG_SAIL_DFLASH_SAMP_TP8_CERT_TOPK,
        ):
            self.assertFalse(switch.default)

    def test_threshold_is_global(self):
        batch = SimpleNamespace(
            is_extend_in_batch=True,
            global_num_tokens_cpu=[4095, 4096],
            extend_num_tokens=0,
        )
        parallel = SimpleNamespace(attn_dp_size=2)
        with mock.patch.object(backend, "get_parallel", return_value=parallel):
            self.assertFalse(backend._use_ultra_ep(batch, 16))
            batch.global_num_tokens_cpu = [0, 8192]
            self.assertTrue(backend._use_ultra_ep(batch, 16))
            batch.is_extend_in_batch = False
            self.assertFalse(backend._use_ultra_ep(batch, 16))
            batch.global_num_tokens_cpu = None
            self.assertFalse(backend._use_ultra_ep(batch, 16))

    def test_no_dp_sync(self):
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND, extend_num_tokens=8192
        )
        parallel = SimpleNamespace(attn_dp_size=1)
        with mock.patch.object(backend, "get_parallel", return_value=parallel):
            self.assertTrue(backend._use_ultra_ep(batch, 16))
            batch.extend_num_tokens = 4096
            self.assertFalse(backend._use_ultra_ep(batch, 16))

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
            with self.assertRaisesRegex(RuntimeError, "SGLANG_SAIL_ULTRA_EP_PPU=1"):
                backend.register_weights(_make_fake_experts())

    def test_ultra_ep_register_weights_bypass_and_prepare(self):
        _, ppu = _make_fake_ultra_ep_module()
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
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND, extend_num_tokens=1024
        )
        forward = SimpleNamespace(forward_batch=batch)
        with (
            mock.patch.object(backend, "_import_ultra_ep_ppu", return_value=ppu),
            mock.patch.object(backend, "get_forward", return_value=forward),
            mock.patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=False
            ),
            mock.patch.object(torch.cuda, "is_available", return_value=False),
            mock.patch.object(backend, "get_exec", return_value=exec_cfg),
            mock.patch.object(
                backend, "get_parallel", return_value=parallel_cfg
            ),
            mock.patch.object(backend, "get_spec", return_value=spec_cfg),
            mock.patch.object(
                backend, "get_disagg", return_value=disagg_cfg
            ),
            mock.patch.object(
                backend,
                "get_buffer",
                side_effect=lambda key, factory: buffers.setdefault(key, factory()),
            ),
        ):
            e0 = _make_fake_experts(layer_id=0)
            e1 = _make_fake_experts(layer_id=1)
            backend.register_weights(e0)
            backend.register_weights(e1)
            mgr = e0._ppu_mega_ultra_ep
            self.assertIs(mgr, e1._ppu_mega_ultra_ep)
            self.assertEqual(mgr.num_global_physical_experts, 40)
            self.assertEqual(set(mgr.physical_pools), {0, 1})
            self.assertEqual(tuple(mgr.replica_weight_pool().w1.shape), (16, 16, 8))
            ids = torch.tensor([[0, 1], [2, 3]], dtype=torch.int64)
            buf = mock.Mock()
            placement = backend.prepare_prefill(e0, ids, buf)
            buf.assert_called_once_with(40)
            self.assertTrue(torch.equal(ids, torch.tensor([[0, 1], [2, 3]])))
            self.assertTrue(torch.equal(placement.ids, ids + 1))
            self.assertEqual(
                [c[0] for c in mgr.calls],
                ["update_placement", "weight_sync", "reroute"],
            )
            placement.ready.current_stream_wait()
            self.assertEqual(placement.ready.waited, 1)
            batch.forward_mode = ForwardMode.DECODE
            self.assertIsNone(backend.prepare_prefill(e0, ids, buf))
            self.assertEqual(len(mgr.calls), 3)


if __name__ == "__main__":
    unittest.main()
