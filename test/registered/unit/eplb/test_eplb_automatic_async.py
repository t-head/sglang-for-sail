"""Automatic async selection must preserve optional dependencies and rank agreement."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

import argparse
import tempfile
import unittest
from contextlib import contextmanager
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.eplb import eplb_manager as manager_module
from sglang.srt.eplb.eplb_manager import EPLBManager
from sglang.srt.runtime_context import get_parallel
from sglang.test.test_utils import CustomTestCase


@contextmanager
def _runtime(
    *,
    enabled=True,
    elastic=None,
    ep=2,
    tp=2,
    pp=1,
    device="cuda",
    host_mirror=False,
    chunk=None,
    dispatch="static",
):
    from sglang.srt.runtime_context import get_context

    with get_context().override_server_args(
        enable_eplb=enabled,
        enable_eplb_async=host_mirror,
        ep_dispatch_algorithm=dispatch,
        eplb_rebalance_layers_per_chunk=chunk,
        elastic_ep_backend=elastic,
        ep_size=ep,
        tp_size=tp,
        pp_size=pp,
        device=device,
        nnodes=1,
    ):
        yield


def _select_on_rank(rank, init_file):
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        with (
            _runtime(),
            get_parallel().override(
                moe_ep_group=SimpleNamespace(cpu_group=dist.group.WORLD),
            ),
            patch(
                "sglang.srt.eplb.eplb_async_migrator.AsyncExpertMigrator"
            ) as migrator,
        ):
            for missing_rank in (None, 0, 1):
                engine = None if rank == missing_rank else object()

                class TestManager(EPLBManager):
                    def __init__(self):
                        pass

                manager = TestManager()
                manager._async_migrator = None
                manager._rebalance_layers_per_chunk = 1
                migrator.reset_mock()
                with patch(
                    "sglang.srt.eplb.eplb_copy_engine.ExpertCopyEngine.try_create",
                    return_value=engine,
                ):
                    manager._init_async_migrator()
                assert (manager._async_migrator is not None) == (missing_rank is None)
                assert migrator.call_count == int(missing_rank is None)
        from sglang.srt.eplb.eplb_copy_engine import (
            PeerStagingUnavailable,
            _agree_on_staging,
            _new_copy_group,
        )

        # Recreating the same EP group with WORLD still alive must give the
        # new runner fresh rendezvous keys even when the live group count repeats.
        names = set()
        for _ in range(2):
            group = _new_copy_group([0, 1])
            try:
                dist.barrier(group=group)
                names.add(group.group_name)
            finally:
                dist.destroy_process_group(group)
        assert len(names) == 2

        with unittest.TestCase().assertRaises(PeerStagingUnavailable):
            _new_copy_group([rank])

        with unittest.TestCase().assertRaisesRegex(PeerStagingUnavailable, "EP rank 1"):
            with _agree_on_staging(dist.group.WORLD):
                if rank == 1:
                    raise RuntimeError("peer access denied")
    finally:
        dist.destroy_process_group()


class TestAutomaticAsyncEPLB(CustomTestCase):
    def test_cli_needs_no_async_flag(self):
        from sglang.srt.server_args import ServerArgs

        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        args = parser.parse_args(
            [
                "--model-path",
                "unused",
                "--enable-eplb",
                "--eplb-rebalance-num-iterations",
                "1",
                "--expert-distribution-recorder-buffer-size",
                "1",
            ]
        )
        self.assertTrue(args.enable_eplb)
        self.assertEqual(args.eplb_rebalance_num_iterations, 1)
        self.assertFalse(args.enable_eplb_async)

    def test_unrelated_visible_gpu_does_not_disable_copy_engine(self):
        from sglang.srt.eplb.eplb_copy_engine import ExpertCopyEngine

        with (
            _runtime(),
            patch("torch.distributed.get_world_size", return_value=2),
            patch("torch.cuda.device_count", return_value=4),
            patch("torch.cuda.current_device", return_value=0),
            patch("torch.cuda.can_device_access_peer", return_value=False) as probe,
            patch("sglang.kernels.ops.communication.expert_copy.load_expert_copy"),
            patch("torch.distributed._symmetric_memory.empty", create=True),
            patch("torch.distributed._symmetric_memory.rendezvous", create=True),
        ):
            engine = ExpertCopyEngine.try_create(SimpleNamespace(ranks=[0, 1]))
            self.assertIsNotNone(engine)
            probe.assert_not_called()

    def test_subgroup_rejected_before_copy_engine_init(self):
        from sglang.srt.eplb.eplb_copy_engine import ExpertCopyEngine

        with (
            _runtime(),
            patch("torch.distributed.get_world_size", return_value=4),
            patch(
                "sglang.kernels.ops.communication.expert_copy.load_expert_copy"
            ) as load,
        ):
            self.assertIsNone(
                ExpertCopyEngine.try_create(SimpleNamespace(ranks=[0, 1]))
            )
            load.assert_not_called()

    def test_supported_config(self):
        with _runtime():
            self.assertIsNone(manager_module.eplb_async_unavailable_reason())

    def test_unsupported_config_preserves_existing_path(self):
        for kwargs in (
            {"enabled": False},
            {"host_mirror": True},
            {"chunk": 2},
            {"dispatch": "lp"},
            {"elastic": "mooncake"},
            {"elastic": "nccl"},
            {"ep": 2, "tp": 4},
            {"pp": 2},
            {"device": "cpu"},
            {"device": "xpu"},
        ):
            with self.subTest(**kwargs), _runtime(**kwargs):
                self.assertIsNotNone(manager_module.eplb_async_unavailable_reason())

    def test_unsupported_manager_does_not_enter_new_collectives(self):
        class TestManager(EPLBManager):
            def __init__(self):
                pass

        manager = TestManager()
        manager._async_migrator = None
        with _runtime(elastic="nccl"), patch.object(dist, "all_reduce") as collective:
            manager._init_async_migrator()
            self.assertIsNone(manager._async_migrator)
            collective.assert_not_called()

    def test_two_rank_engine_selection_and_copy_group_recreation(self):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(_select_on_rank, args=(f"{directory}/gloo",), nprocs=2, join=True)


if __name__ == "__main__":
    unittest.main()
