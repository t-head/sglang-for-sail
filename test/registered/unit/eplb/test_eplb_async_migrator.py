from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

import gc
import os
import tempfile
import threading
import time
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import torch
import torch.distributed
import torch.multiprocessing as mp

from sglang.srt.eplb.eplb_async_migrator import plan_layer_pull
from sglang.srt.runtime_context import get_parallel
from sglang.test.test_utils import CustomTestCase, find_available_port

_WORLD_SIZE = 2
_NUM_LOCAL = 2
_NUM_LOGICAL = 3
_NUM_LAYERS = 2
_OLD_MAPS = [[0, 1, 2, 0], [2, 1, 0, 1]]
_ROW = 4


def _fill(tensor, physical_to_logical_map, rank):
    lo = rank * _NUM_LOCAL
    for i in range(_NUM_LOCAL):
        tensor[i] = float(physical_to_logical_map[lo + i])


def _expected(physical_to_logical_map, rank):
    t = torch.empty(_NUM_LOCAL, _ROW)
    _fill(t, physical_to_logical_map, rank)
    return t


class _SharedMemoryTransport:
    def __init__(self, shared, rank, read_delay):
        self._shared = shared
        self._rank = rank
        self._read_delay = read_delay
        self.reads = []
        self.copy_group = torch.distributed.new_group(backend="gloo")

    def prepare(self, weights):
        self.staging = [torch.empty_like(t) for t in weights]
        return self.staging

    def transfer(self, weights, plan):
        layer_id = next(
            layer
            for layer, local in self._shared[self._rank].items()
            if local is weights
        )
        time.sleep(self._read_delay)
        for src, dst in plan.weight2buffer_copies:
            for weight, buf in zip(weights, self.staging, strict=True):
                buf[dst].copy_(weight[src])
        for rank, pairs in plan.reads.items():
            for src, dst in pairs:
                for i, buf in enumerate(self.staging):
                    buf[dst].copy_(self._shared[rank][layer_id][i][src])
                self.reads.append((rank, layer_id, src, dst))


def _run_rank(rank, master_port, shared, peer_copy_done):
    try:
        os.environ["MASTER_ADDR"] = "localhost"
        os.environ["MASTER_PORT"] = str(master_port)
        torch.distributed.init_process_group(
            backend="gloo", rank=rank, world_size=_WORLD_SIZE
        )

        from sglang.srt.eplb.eplb_async_migrator import AsyncExpertMigrator
        from sglang.srt.eplb.expert_location import (
            ExpertLocationMetadata,
            _compute_logical_to_all_physical_map,
        )
        from sglang.srt.runtime_context import get_context

        def metadata_for(maps):
            physical_to_logical_map = torch.tensor(maps, dtype=torch.int64)
            return ExpertLocationMetadata._init_raw(
                ep_size=_WORLD_SIZE,
                physical_to_logical_map=physical_to_logical_map,
                logical_to_all_physical_map=_compute_logical_to_all_physical_map(
                    physical_to_logical_map,
                    num_logical_experts=_NUM_LOGICAL,
                    ep_size=_WORLD_SIZE,
                    moe_ep_rank=None,
                ),
            )

        with (
            get_context().override_server_args(
                device="cpu",
                ep_size=_WORLD_SIZE,
                tp_size=_WORLD_SIZE,
                nnodes=1,
                ep_dispatch_algorithm=None,
            ),
            get_parallel().override(tp_rank=rank, tp_size=_WORLD_SIZE),
        ):
            weights_of_layer = shared[rank]
            old_metadata = metadata_for(_OLD_MAPS)
            from sglang.srt.eplb.eplb_cpu_worker import PlannerConfig, compute_plan

            config = PlannerConfig(
                num_physical_experts=4,
                ep_size=2,
                num_groups=1,
                num_nodes=1,
                rank=rank,
                algorithm="auto",
                static_dispatch=False,
                prefer_same_node=False,
            )
            counts = torch.tensor([[1, 100, 1], [100, 1, 1]], dtype=torch.int32)
            expected_plan = compute_plan(
                config,
                counts,
                old_metadata.physical_to_logical_map_cpu,
                list(range(_NUM_LAYERS)),
            )
            new_maps = expected_plan.metadata.physical_to_logical_map.tolist()
            assert new_maps != _OLD_MAPS

            transport = _SharedMemoryTransport(
                shared, rank, read_delay=0.5 if rank == 1 else 0.0
            )
            migrator = AsyncExpertMigrator(transport)
            # Setup can run in inference mode, but the IPC writer does not.
            with torch.inference_mode():
                migrator.prepare(
                    weights_of_layer,
                    cpu_group=torch.distributed.group.WORLD,
                    metadata=old_metadata,
                )
                assert torch.is_inference_mode_enabled()
            # Give one rank a different hot expert. Both plans are locally
            # valid, but neither rank may publish its plan or issue a copy.
            conflicting = migrator.start(
                logical_count=counts if rank == 0 else counts.flip(0),
                old_metadata=old_metadata,
                routed_experts_weights_of_layer=weights_of_layer,
                planner_config=config,
            )
            with unittest.TestCase().assertRaisesRegex(
                RuntimeError, "EP ranks disagree"
            ):
                for _ in range(2000):
                    if migrator.placement_ready(conflicting):
                        raise AssertionError("conflicting placement was accepted")
                    time.sleep(0.005)
            assert conflicting.new_metadata is None
            assert conflicting.encoded_plans is None
            assert old_metadata.physical_to_logical_map_cpu.tolist() == _OLD_MAPS
            assert not transport.reads
            migrator.cancel(conflicting)

            job = migrator.start(
                logical_count=counts,
                old_metadata=old_metadata,
                routed_experts_weights_of_layer=weights_of_layer,
                planner_config=config,
            )
            passes = 0
            while not migrator.placement_ready(job):
                passes += 1
                assert passes < 2000, "placement never agreed ready"
                time.sleep(0.005)
            migrator.build_metadata(job)

            for layer_id in job.layer_ids:
                migrator.issue_layer(job, layer_id)
                # Neither inference thread enters a collective to advance the copy.
                assert job.layers_done[layer_id].wait(10), "peer signal never arrived"
                with patch(
                    "sglang.srt.eplb.eplb_async_migrator.exchange_sync_rows"
                ) as vote:
                    migrator.wait_for_layer(job, layer_id)
                    vote.assert_not_called()
                for actual in weights_of_layer[layer_id]:
                    assert torch.equal(actual, _expected(_OLD_MAPS[layer_id], rank))
                migrator.install_layer(job, layer_id)
                for expected, actual in zip(
                    [_expected(new_maps[layer_id], rank)] * 2,
                    weights_of_layer[layer_id],
                    strict=True,
                ):
                    assert torch.equal(expected, actual), (
                        f"rank {rank} layer {layer_id}: {actual} != {expected}"
                    )
                assert (
                    old_metadata.physical_to_logical_map_cpu[layer_id].tolist()
                    == new_maps[layer_id]
                )
                for later in job.layer_ids[job.layers_installed :]:
                    assert (
                        old_metadata.physical_to_logical_map_cpu[later].tolist()
                        == _OLD_MAPS[later]
                    ), "a later layer's map changed before its install"

            assert job.layers_installed == _NUM_LAYERS
            expected_remote = sum(
                len(pairs)
                for layer in job.plans.values()
                for pairs in layer.reads.values()
            )
            assert len(transport.reads) == expected_remote

            # Use the production request exchange. A staging failure on one
            # peer must prevent every sender from starting any writes.
            from sglang.srt.eplb.eplb_copy_engine import ExpertCopyEngine

            engine = ExpertCopyEngine(None)
            engine.copy_group = transport.copy_group
            engine.rank = rank
            engine.requests = torch.empty((2, 2), dtype=torch.int32)
            engine.peer_requests = engine.requests.new_empty((_WORLD_SIZE, 2, 2))
            broken_event = Mock()
            if rank == 1:
                broken_event.synchronize.side_effect = RuntimeError("staging in use")
            with (
                patch.object(migrator, "_install_event", broken_event),
                patch.object(migrator, "_transport", engine),
                patch(
                    "sglang.kernels.ops.communication.expert_copy.enqueue_expert_copies"
                ) as enqueue,
            ):
                migrator.issue_layer(job, 0)
                assert job.layers_done[0].wait(10)
                with unittest.TestCase().assertRaisesRegex(
                    RuntimeError, "Expert copy failed"
                ) as raised:
                    migrator.wait_for_layer(job, 0)
                expected = (
                    "staging in use" if rank == 1 else "could not prepare staging"
                )
                assert expected in str(raised.exception.__cause__)
                enqueue.assert_not_called()
                migrator.cancel(job)

            def fail_on_one_rank(weights, plan):
                assert threading.current_thread() is migrator._copy_thread
                if rank == 1:
                    raise OSError("injected read failure")

            with patch.object(transport, "transfer", fail_on_one_rank):
                migrator.issue_layer(job, 0)
                with unittest.TestCase().assertRaisesRegex(
                    RuntimeError, "Expert copy failed"
                ):
                    migrator.wait_for_layer(job, 0)
            migrator.cancel(job)

            # Start another transfer, then enter the online checkpoint path
            # without waiting for readiness or installing. Rank 1 is the slow sender.
            from sglang.srt.eplb.eplb_manager import EPLBManager

            original_transfer = transport.transfer

            def copy_and_signal(weights, plan):
                original_transfer(weights, plan)
                if rank == 1:
                    peer_copy_done.set()

            transport.transfer = copy_and_signal

            class TestManager(EPLBManager):
                def __init__(self):
                    pass

            manager = TestManager()
            manager._async_migrator = migrator
            manager._async_job = job
            manager._finalize_migrator = None
            manager._main_generator = manager._entrypoint()
            manager._async_main_generator = manager._async_entrypoint()
            migrator.issue_layer(job, 0)
            with get_parallel().override(
                moe_ep_group=SimpleNamespace(cpu_group=torch.distributed.group.WORLD),
            ):
                manager.drain_for_weight_update()
            assert peer_copy_done.is_set(), "checkpoint could race a peer copy"
            assert manager._async_job is None
            assert manager._async_migrator is migrator and migrator.prepared
            assert job.layers_installed == _NUM_LAYERS
            # Teardown must drain the worker even if no inference thread waits.
            torch.distributed.barrier()
            if rank == 0:
                peer_copy_done.clear()
            torch.distributed.barrier()
            migrator.issue_layer(job, 0)
            manager.close()
            assert peer_copy_done.is_set(), "staging released while a peer could write"
        torch.distributed.barrier()
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


class TestLayerInstallSchedule(CustomTestCase):
    def test_issue_once_and_install_after_delay(self):
        for delay in (0, 1, 2):
            with self.subTest(delay=delay):
                self._check_schedule(delay)

    def test_failed_wait_clears_job_without_installing(self):
        self._check_schedule(0, fail_wait=True)

    def _check_schedule(self, delay, fail_wait=False):
        from sglang.srt.eplb import eplb_manager
        from sglang.srt.eplb.eplb_cpu_worker import PlannerConfig

        class TestManager(eplb_manager.EPLBManager):
            def __init__(self):
                pass

        manager = TestManager()
        manager._async_job = None
        manager._model_config = Mock()
        manager._check_staging_layout = False
        manager._get_model = Mock()
        manager._check_rebalance_needed = Mock(return_value=True)
        manager._log_rebalance_layout_before_update = Mock()
        manager._log_rebalance_layout_after_update = Mock()
        migrator = manager._async_migrator = Mock()
        job = SimpleNamespace(
            layer_ids=[3, 7],
            layers_done={},
            layers_installed=0,
            new_metadata=None,
            time_start=time.time(),
        )
        migrator.start.return_value = job
        migrator.placement_ready.side_effect = [False, True]

        def issue(job, layer):
            job.layers_done[layer] = threading.Event()

        def install(job, layer):
            job.layers_installed += 1

        migrator.issue_layer.side_effect = issue
        migrator.install_layer.side_effect = install
        with (
            patch.object(eplb_manager, "_INSTALL_DELAY_STEPS", delay),
            patch.object(eplb_manager, "get_global_expert_distribution_recorder"),
            patch.object(eplb_manager, "get_global_expert_location_metadata"),
            patch.object(PlannerConfig, "from_runtime"),
        ):
            rebalance = manager._rebalance_async()
            next(rebalance)
            manager.issue_next_layer()
            migrator.issue_layer.assert_not_called()
            job.new_metadata = Mock()
            next(rebalance)
            migrator.issue_layer.assert_not_called()
            for layer in job.layer_ids:
                migrator.reset_mock()
                manager.issue_next_layer()
                issued = [call.issue_layer(job, layer)]
                self.assertEqual(migrator.method_calls, issued)
                for _ in range(delay):
                    next(rebalance)
                    self.assertEqual(migrator.method_calls, issued)
                    manager.issue_next_layer()
                    self.assertEqual(migrator.method_calls, issued)
                if fail_wait:
                    migrator.wait_for_layer.side_effect = TimeoutError("peer")
                    with self.assertRaisesRegex(TimeoutError, "peer"):
                        next(rebalance)
                    self.assertIsNone(manager._async_job)
                    migrator.install_layer.assert_not_called()
                    return
                next(rebalance, None)
                self.assertEqual(
                    migrator.method_calls,
                    [
                        call.issue_layer(job, layer),
                        call.wait_for_layer(job, layer),
                        call.install_layer(job, layer),
                    ],
                )
            self.assertIsNone(manager._async_job)


class TestRunnerTeardown(CustomTestCase):
    def test_scheduler_continues_cleanup_after_eplb_close_failure(self):
        from sglang.srt.managers import scheduler

        owner = Mock()
        owner.tp_worker.model_runner.close_eplb.side_effect = TimeoutError("copy stuck")
        with (
            patch.object(scheduler, "destroy_global_experts_capturer"),
            patch.object(scheduler, "destroy_global_indexer_capturer"),
            patch.object(scheduler, "rank_consensus_checker") as checker,
            self.assertLogs(scheduler.logger, level="ERROR") as logs,
        ):
            scheduler.Scheduler.release_host_resources(owner)
        self.assertIn("copy stuck", logs.output[0])
        owner.hisparse_coordinator.destroy.assert_called_once()
        owner.tree_cache.release_host_resources.assert_called_once()
        owner.decode_offload_manager.release_host_resources.assert_called_once()
        checker.shutdown.assert_called_once()

    def test_peer_drain_failure_rejects_weight_update(self):
        from sglang.srt.eplb.eplb_manager import EPLBManager

        class TestManager(EPLBManager):
            def __init__(self):
                pass

        manager = TestManager()
        manager._async_migrator = Mock()
        job = manager._async_job = object()

        def peer_failed(status, **kwargs):
            status.zero_()

        with (
            get_parallel().override(moe_ep_group=SimpleNamespace(cpu_group=None)),
            patch.object(torch.distributed, "all_reduce", side_effect=peer_failed),
            self.assertRaisesRegex(RuntimeError, "Could not drain EPLB transfers"),
        ):
            manager.drain_for_weight_update()
        manager._async_migrator.cancel.assert_called_once_with(job, check_error=True)
        self.assertIsNone(manager._async_job)

    def test_close_and_recreate_before_distributed_teardown(self):
        from sglang.srt.eplb import eplb_async_migrator, eplb_manager
        from sglang.srt.eplb.eplb_copy_engine import ExpertCopyEngine
        from sglang.srt.eplb.eplb_cpu_worker import METADATA_UPLOAD_FIELDS
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.model_executor.model_runner import ModelRunner
        from sglang.srt.runtime_context import get_context

        class CPUTransport(ExpertCopyEngine):
            def prepare(self, weights):
                self.copy_group = torch.distributed.new_group(backend="gloo")
                return [torch.empty_like(weight) for weight in weights]

        metadata = SimpleNamespace(
            num_local_physical_experts=2,
            **{
                field: torch.zeros(2, dtype=torch.int64)
                for field in METADATA_UPLOAD_FIELDS
            },
        )
        with tempfile.TemporaryDirectory() as folder:
            torch.distributed.init_process_group(
                "gloo",
                init_method=(Path(folder) / "rdzv").as_uri(),
                rank=0,
                world_size=1,
            )
            self.addCleanup(torch.distributed.destroy_process_group)
            with (
                get_context().override_server_args(
                    device="cpu",
                    enable_eplb=True,
                    expert_distribution_recorder_buffer_size=1,
                ),
                patch.object(
                    eplb_manager,
                    "get_global_expert_distribution_recorder",
                    return_value=Mock(recording=True),
                ),
                patch.object(
                    eplb_manager,
                    "get_global_expert_location_metadata",
                    return_value=metadata,
                ),
                patch.object(
                    eplb_manager, "eplb_async_unavailable_reason", return_value=None
                ),
                get_parallel().override(
                    moe_ep_group=SimpleNamespace(
                        cpu_group=torch.distributed.group.WORLD
                    ),
                ),
                patch.object(
                    eplb_async_migrator,
                    "expert_storage_layout",
                    return_value=("cpu-test-layout",),
                ),
                patch.object(
                    ExpertCopyEngine,
                    "try_create",
                    new=lambda group: CPUTransport(group),
                ),
            ):
                for explicit_close in (True, False):

                    class TestRunner(ModelRunner):
                        def __init__(self):
                            pass

                    runner = TestRunner()
                    runner.is_draft_worker = False
                    runner.model_config = None
                    runner.model = torch.nn.Module()
                    runner.model.routed_experts_weights_of_layer = {
                        0: [torch.zeros(2, 4)]
                    }
                    runner.maybe_init_eplb_manager()
                    runner.eplb_manager.on_model_loaded(runner.model)
                    migrator = runner.eplb_manager._async_migrator
                    thread = migrator._copy_thread
                    process = migrator._planner_executor._process
                    group = migrator._transport.copy_group
                    staging = weakref.ref(migrator._staging[0])
                    del migrator
                    self.assertTrue(thread.is_alive())
                    self.assertIsNone(process.poll())
                    if explicit_close:
                        scheduler = Mock()
                        scheduler.tp_worker.model_runner = runner
                        scheduler.hisparse_coordinator = (
                            scheduler.decode_offload_manager
                        ) = None
                        scheduler.server_args.enable_eplb = False
                        Scheduler.release_host_resources(scheduler)
                        runner.close_eplb()  # idempotent
                        self.assertIsNone(runner.eplb_manager)
                        del scheduler
                    del runner
                    gc.collect()
                    self.assertFalse(thread.is_alive())
                    self.assertIsNotNone(process.poll())
                    self.assertIsNone(staging())
                    with self.assertRaises((KeyError, ValueError)):
                        torch.distributed.get_process_group_ranks(group)
                    self.assertTrue(torch.distributed.is_initialized())


class TestPlanLayerPull(CustomTestCase):
    def test_same_gpu_then_free_rider_then_nearest_holder(self):
        old = [0, 1, 2, 3, 4, 5, 6, 7]
        new = [1, 0, 4, 4, 0, 0, 2, 7]
        plan0 = plan_layer_pull(old, new, 2, 2, rank=0)
        self.assertEqual(plan0.weight2buffer_copies, [(1, 0), (0, 1)])
        self.assertEqual(plan0.reads, {})
        plan1 = plan_layer_pull(old, new, 2, 2, rank=1)
        self.assertEqual(plan1.reads, {2: [(0, 0)]})
        self.assertEqual(plan1.buffer2weight_copies, [(0, 0), (0, 1)])
        plan3 = plan_layer_pull(old, new, 2, 2, rank=3)
        self.assertEqual(plan3.reads, {1: [(0, 0)]})
        plan2 = plan_layer_pull(old, new, 2, 2, rank=2)
        self.assertEqual(plan2.reads, {0: [(0, 0)]})
        self.assertEqual(plan2.buffer2weight_copies, [(0, 0), (0, 1)])


class TestEplbAsyncMigrator(CustomTestCase):
    def test_two_ranks_pull_and_install_layer_by_layer(self):
        shared = {}
        for rank in range(_WORLD_SIZE):
            shared[rank] = {}
            for layer_id in range(_NUM_LAYERS):
                tensors = []
                for _ in range(2):
                    t = torch.empty(_NUM_LOCAL, _ROW)
                    _fill(t, _OLD_MAPS[layer_id], rank)
                    tensors.append(t.share_memory_())
                shared[rank][layer_id] = tensors

        master_port = find_available_port(23456)
        ctx = mp.get_context("spawn")
        peer_copy_done = ctx.Event()
        processes = []
        try:
            for rank in range(_WORLD_SIZE):
                process = ctx.Process(
                    target=_run_rank,
                    args=(rank, master_port, shared, peer_copy_done),
                )
                process.start()
                processes.append(process)
            deadline = time.monotonic() + 120
            for rank, process in enumerate(processes):
                process.join(timeout=max(0, deadline - time.monotonic()))
                self.assertFalse(process.is_alive(), f"EP rank {rank} timed out")
                self.assertEqual(process.exitcode, 0, f"EP rank {rank} failed")
        finally:
            for process in processes:
                if process.is_alive():
                    process.kill()
                process.join(timeout=5)

    def test_unconfirmed_completion_retains_peer_storage_after_close(self):
        for failure in ("lost vote", "peer fence", "local fence"):
            with self.subTest(failure=failure):
                self._check_unconfirmed_completion(failure)

    def _check_unconfirmed_completion(self, failure):
        from sglang.srt.eplb import eplb_async_migrator as migration
        from sglang.srt.eplb import eplb_copy_engine as engine
        from sglang.srt.runtime_context import get_context

        def exchange(votes, local, group):
            if failure == "lost vote":
                raise OSError("lost vote")
            votes[0] = local[0]
            votes[1] = -1 if failure == "peer fence" else 1

        with (
            get_context().override_server_args(device="cpu"),
            patch.object(engine, "_UNCONFIRMED_STAGING", []),
            patch.object(migration, "exchange_sync_rows", new=exchange),
        ):
            transport = engine.ExpertCopyEngine(None)
            transport.arena = torch.empty(1)
            transport.handle = Mock()
            transport.copy_group = Mock()
            arena, handle = weakref.ref(transport.arena), weakref.ref(transport.handle)
            migrator = migration.AsyncExpertMigrator(transport)
            migrator._staging = [transport.arena]
            migrator._local_vote = torch.empty(1, dtype=torch.int32)
            migrator._layer_votes = torch.empty(2, dtype=torch.int32)
            migrator._transfer_layer = Mock()
            if failure == "local fence":
                migrator._transfer_layer.side_effect = engine.CopyFenceError()
            migrator._copy_thread = threading.Thread(
                target=migrator._copy_loop, daemon=True
            )
            migrator._copy_thread.start()
            job = SimpleNamespace(layers_done={}, placement_future=None)
            try:
                with self.assertLogs(migration.logger, level="ERROR"):
                    migrator.issue_layer(job, 0)
                    with self.assertRaisesRegex(RuntimeError, "Expert copy failed"):
                        migrator.wait_for_layer(job, 0)
                with self.assertRaisesRegex(RuntimeError, "peer completion unknown"):
                    migrator.cancel(job)
                with self.assertRaisesRegex(RuntimeError, "peer completion unknown"):
                    migrator.issue_layer(job, 1)
                migrator._transfer_layer.assert_called_once()
            finally:
                with patch.object(
                    torch.distributed, "is_initialized", return_value=False
                ):
                    migrator.close()
            self.assertIsNone(migrator._copy_thread)
            self.assertFalse(hasattr(transport, "copy_group"))
            del transport, migrator
            gc.collect()
            self.assertEqual(len(engine._UNCONFIRMED_STAGING), 1)
            self.assertIs(engine._UNCONFIRMED_STAGING[0][0], arena())
            self.assertIs(engine._UNCONFIRMED_STAGING[0][1], handle())

    def test_stalled_copy_retains_staging_until_safe_to_close(self):
        from sglang.srt.eplb import eplb_async_migrator as migration
        from sglang.srt.runtime_context import get_context

        started, release = threading.Event(), threading.Event()

        def stall(job, layer):
            started.set()
            if not release.wait(5):
                raise TimeoutError("stalled copy test needed rescue")

        with (
            get_context().override_server_args(device="cpu"),
            patch.object(
                migration,
                "exchange_sync_rows",
                side_effect=lambda out, row, group: out.copy_(row),
            ),
        ):
            transport = Mock()
            migrator = migration.AsyncExpertMigrator(transport)
            staging = [torch.empty(1)]
            migrator._staging = staging
            migrator._local_vote = torch.empty(1, dtype=torch.int32)
            migrator._layer_votes = torch.empty_like(migrator._local_vote)
            migrator._transfer_layer = stall
            migrator._copy_thread = threading.Thread(
                target=migrator._copy_loop, daemon=True
            )
            migrator._copy_thread.start()
            job = SimpleNamespace(layers_done={}, placement_future=None)
            try:
                migrator.issue_layer(job, 0)
                self.assertTrue(started.wait(2))
                with patch.object(migration, "_COPY_TIMEOUT_SECONDS", 0.05):
                    with self.assertRaisesRegex(TimeoutError, "layer 0"):
                        migrator.wait_for_layer(job, 0)
                    for action in (lambda: migrator.cancel(job), migrator.close):
                        with self.assertRaisesRegex(TimeoutError, "did not drain"):
                            action()
                        self.assertTrue(migrator._copy_thread.is_alive())
                        self.assertIs(migrator._staging, staging)
                        transport.close.assert_not_called()
            finally:
                release.set()
                migrator.close()
            transport.close.assert_called_once()
            self.assertIsNone(migrator._copy_thread)
            self.assertIsNone(migrator._staging)


class TestPackedExpertStorage(CustomTestCase):
    def test_layout_handles_lazy_and_empty_layer_mappings(self):
        from sglang.srt.eplb.eplb_async_migrator import expert_storage_layout
        from sglang.srt.utils.common import LazyValue

        tensor = Mock(
            device=torch.device("cuda"), ndim=2, dtype=torch.float32, shape=(2, 8)
        )
        tensor.stride.side_effect = lambda dim=None: (
            (8, 1) if dim is None else (8, 1)[dim]
        )
        tensor.numel.return_value = 16
        tensor.element_size.return_value = 4
        self.assertIsNone(expert_storage_layout(LazyValue(dict), 2))
        mapping = {7: [tensor], 3: [tensor]}
        layout = expert_storage_layout(LazyValue(lambda: mapping), 2)
        self.assertEqual(layout[0], (3, 7))
        self.assertEqual(layout, expert_storage_layout(mapping, 2))

    def test_permuted_scale_raw_transfer(self):
        import ctypes

        from sglang.srt.eplb.eplb_async_migrator import _expert_storage_bytes

        source = (
            torch.arange(3 * 8 * 4, dtype=torch.int32).reshape(3, 8, 4).transpose(1, 2)
        )
        destination = torch.empty_like(source)
        self.assertFalse(source.is_contiguous())
        self.assertEqual(source.stride(), destination.stride())
        nbytes = _expert_storage_bytes(source)
        ctypes.memmove(destination[0].data_ptr(), source[2].data_ptr(), nbytes)
        torch.testing.assert_close(destination[0], source[2])
        self.assertEqual(nbytes, source[0].numel() * source.element_size())

    def test_pushes_use_destination_rank_and_slot(self):
        import ctypes
        from unittest.mock import Mock, patch

        from sglang.srt.eplb.eplb_async_migrator import LayerPullPlan
        from sglang.srt.eplb.eplb_copy_engine import ExpertCopyEngine

        def copy(src, dst, sizes, stream):
            for source, target, size in zip(src, dst, sizes, strict=True):
                ctypes.memmove(target, source, size)

        engine = ExpertCopyEngine(None)
        engine.rank = 0
        engine.copy_group = object()
        engine.stream = Mock(cuda_stream=1)
        weights = torch.tensor([[10, 11], [20, 21], [30, 31]], dtype=torch.uint8)
        # Keep guards on either side of the destination regions.
        staging = [torch.full((10,), 255, dtype=torch.uint8) for _ in range(2)]
        engine.regions = [(2, 2)]
        engine.peer_bases = [t.data_ptr() for t in staging]
        engine.requests = torch.empty(3, 2, dtype=torch.int32)
        engine.peer_requests = engine.requests.new_empty((2, 3, 2))

        def gather(out, local, group):
            self.assertEqual(local.tolist(), [-1, -1, -1, -1, 1, 0])
            out[:6].copy_(local)
            out[6:].copy_(torch.tensor([0, 2, -1, -1, 0, 0]))

        plan = LayerPullPlan([(1, 0)], [], {1: [(0, 2)]})
        with (
            patch(
                "sglang.srt.eplb.eplb_copy_engine.exchange_sync_rows",
                side_effect=gather,
            ),
            patch(
                "sglang.kernels.ops.communication.expert_copy.enqueue_expert_copies",
                new=copy,
            ),
        ):
            engine.transfer([weights], plan)
        self.assertEqual(
            staging[0].tolist(), [255, 255, 20, 21, 255, 255, 255, 255, 255, 255]
        )
        self.assertEqual(
            staging[1].tolist(), [255, 255, 30, 31, 255, 255, 10, 11, 255, 255]
        )
        engine.stream.synchronize.assert_called_once()

        # A partial enqueue must still be drained before peers get a failure.
        engine.stream.synchronize.reset_mock()
        with (
            patch(
                "sglang.srt.eplb.eplb_copy_engine.exchange_sync_rows",
                side_effect=gather,
            ),
            patch(
                "sglang.kernels.ops.communication.expert_copy.enqueue_expert_copies",
                side_effect=OSError("copy"),
            ),
        ):
            with self.assertRaisesRegex(OSError, "copy"):
                engine.transfer([weights], plan)
        engine.stream.synchronize.assert_called_once()

        from sglang.srt.eplb.eplb_copy_engine import CopyFenceError

        engine.stream.synchronize.side_effect = RuntimeError("stream failed")
        with (
            patch.object(engine, "_exchange_requests"),
            patch("sglang.kernels.ops.communication.expert_copy.enqueue_expert_copies"),
            self.assertRaises(CopyFenceError),
        ):
            engine.transfer([weights], plan)

    def test_reject_unsupported_layouts(self):
        from sglang.srt.eplb.eplb_async_migrator import _expert_storage_bytes

        for tensor in (
            torch.zeros(3, 8, 4)[:, ::2],
            torch.zeros(3, 8, 4)[::2],
            torch.zeros(1, 8, 4).expand(3, -1, -1),
        ):
            with self.assertRaises(ValueError):
                _expert_storage_bytes(tensor)


if __name__ == "__main__":
    unittest.main()
