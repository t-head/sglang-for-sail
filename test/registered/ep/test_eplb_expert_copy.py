"""Check stream ordering, staging reuse and a checkpoint reload on two real devices."""

from __future__ import annotations

import os
import threading
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from sglang.srt.eplb.eplb_manager import EPLBManager
from sglang.srt.eplb.expert_location import ExpertLocationMetadata
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.utils.common import LazyValue
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=75, stage="extra-b", runner_config="8-gpu-h200")


def _metadata(physical):
    logical = physical.argsort(dim=1).unsqueeze(-1)
    return ExpertLocationMetadata._init_raw(2, physical, logical)


def _values(mapping, rank, layer, version):
    return (
        (1000 * version + 100 * layer + mapping[layer, 2 * rank : 2 * rank + 2])
        .unsqueeze(1)
        .expand(2, 128)
        .contiguous()
        .float()
    )


class ExpertModel(torch.nn.Module):
    def __init__(self, mapping, rank):
        super().__init__()
        self.layers = torch.nn.ParameterList(
            [
                torch.nn.Parameter(_values(mapping, rank, i, 0), requires_grad=False)
                for i in (0, 1)
            ]
        )
        self.routed_experts_weights_of_layer = LazyValue(
            lambda: {i: [param.data] for i, param in enumerate(self.layers)}
        )

    def forward(self, layer, inputs):
        return inputs @ self.layers[layer].T


def _job(manager, model, rank, old, new):
    plans = torch.full((2, 4, 2), -1, dtype=torch.int64)
    plans[:, 1] = torch.tensor([0, 1])
    plans[:, 2] = 1 - rank
    plans[0, 3] = torch.tensor([0, 1])
    plans[1, 3] = torch.tensor([1, 0])
    return SimpleNamespace(
        layer_ids=[0, 1],
        placement_future=None,
        encoded_plans=plans,
        plans={},
        layers_done={},
        old_metadata=old,
        new_metadata=new,
        layers_installed=0,
        routed_experts_weights_of_layer=manager._weights_for_rebalance(model).value,
    )


def _exercise(rank, original, old, new):
    model = ExpertModel(original, rank)
    manager = EPLBManager(
        model_config=None,
        get_model=lambda: model,
        get_expert_location_updater=lambda: None,
        get_expert_backup_client=lambda: None,
        get_weight_updater=lambda: None,
        get_forward_pass_id=lambda: 0,
    )
    try:
        # The copy thread fills its request tensors outside inference mode.
        with torch.inference_mode():
            manager.on_model_loaded(model)
        migrator = manager._async_migrator
        assert migrator is not None and migrator.prepared
        # Reload in place before the first rebalance, as in a policy sync.
        manager.suspend_for_weight_update()
        for layer, weight in enumerate(model.layers):
            weight.copy_(_values(original, rank, layer, 1))
        torch.cuda.synchronize()
        dist.barrier()
        manager.resume_after_weight_update()
        job = _job(manager, model, rank, old, new)
        engine = migrator._transport
        staging = migrator._staging[0]
        transfer = engine.transfer
        for layer in (0, 1):
            release = threading.Event()
            copied = threading.Event()

            def delayed_transfer(tensors, plan):
                transfer(tensors, plan)
                copied.set()
                if rank == 1 and not release.wait(30):
                    raise TimeoutError("test peer was not released")

            with patch.object(engine, "transfer", delayed_transfer):
                migrator.issue_layer(job, layer)
                try:
                    assert copied.wait(20)
                    assert not job.layers_done[layer].wait(0.10)
                    torch.testing.assert_close(
                        model.layers[layer], _values(original, rank, layer, 1)
                    )
                    # Even a rank whose sends have finished must leave routing alone.
                    torch.testing.assert_close(
                        old.physical_to_logical_map[layer], original[layer]
                    )
                    dist.barrier()
                finally:
                    release.set()
                migrator.wait_for_layer(job, layer)
                migrator.install_layer(job, layer)
                manager.wait_for_install()
                assert migrator._staging[0] is staging
                torch.testing.assert_close(
                    old.logical_to_rank_dispatch_physical_map[layer],
                    new.logical_to_rank_dispatch_physical_map[layer],
                )

        for layer in (0, 1):
            torch.testing.assert_close(
                model.layers[layer],
                _values(new.physical_to_logical_map, rank, layer, 1),
            )
        for live, planned in old.iter_metadata_field_pairs(new):
            torch.testing.assert_close(live, planned)

        # Drain the interrupted migration before writing the next checkpoint.
        # Retrying must read the new values from both layers.
        restore = _metadata(original)
        interrupted = _job(manager, model, rank, old, restore)
        manager._async_job = interrupted
        started = threading.Event()
        release = threading.Event()

        def transfer_in_flight(tensors, plan):
            started.set()
            if rank == 1 and not release.wait(10):
                raise TimeoutError("test timer failed to release rank 1")
            transfer(tensors, plan)

        with patch.object(engine, "transfer", transfer_in_flight):
            migrator.issue_layer(interrupted, 0)
            assert started.wait(10)
            dist.barrier()
            timer = threading.Timer(0.25, release.set)
            timer.start()
            try:
                manager.drain_for_weight_update()
            finally:
                release.set()
                timer.join()
        assert interrupted.layers_done[0].is_set()
        assert manager._async_job is None
        assert interrupted.layers_installed == 0
        for layer, weight in enumerate(model.layers):
            weight.copy_(_values(new.physical_to_logical_map, rank, layer, 2))
        torch.cuda.synchronize()
        dist.barrier()
        assert manager._async_migrator is migrator
        retry = _job(manager, model, rank, old, restore)
        for layer in (0, 1):
            migrator.issue_layer(retry, layer)
            migrator.wait_for_layer(retry, layer)
            migrator.install_layer(retry, layer)
            manager.wait_for_install()
        for layer in (0, 1):
            torch.testing.assert_close(
                model.layers[layer], _values(original, rank, layer, 2)
            )
        for live, planned in old.iter_metadata_field_pairs(restore):
            torch.testing.assert_close(live, planned)
        inputs = torch.arange(128, device="cuda", dtype=torch.float32)
        for layer in (0, 1):
            expected = _values(original, rank, layer, 2).float() @ inputs
            torch.testing.assert_close(model(layer, inputs), expected, rtol=0, atol=0)
        dist.barrier()
        # A single incompatible rank must stop every sender before issue.
        manager.drain_for_weight_update()
        if rank == 1:
            # Report a truncated view without replacing parameter storage.
            model.routed_experts_weights_of_layer[0] = [model.layers[0].data[:1]]
        with pytest.raises(RuntimeError, match="storage layout changed"):
            manager._weights_for_rebalance(model)
        assert manager._async_job is None
    finally:
        manager.close()


@pytest.mark.skipif(
    os.environ.get("WORLD_SIZE") != "2", reason="requires two torchrun workers"
)
def test_peer_copy_and_reload():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", timeout=timedelta(seconds=90))
    device_group = dist.new_group(backend="nccl")
    try:
        with get_context().override_server_args(
            device="cuda",
            enable_eplb=True,
            ep_size=2,
            tp_size=2,
            nnodes=1,
            ep_dispatch_algorithm="static",
            eplb_rebalance_num_iterations=2,
            expert_distribution_recorder_buffer_size=1,
        ):
            group = SimpleNamespace(
                cpu_group=dist.group.WORLD,
                device_group=device_group,
                ranks=[0, 1],
                world_size=2,
                rank_in_group=rank,
            )
            physical = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]], device="cuda")
            old = _metadata(physical.clone())
            new = _metadata(torch.tensor([[2, 3, 0, 1], [3, 2, 1, 0]], device="cuda"))
            with (
                get_parallel().override(moe_ep_group=group),
                patch(
                    "sglang.srt.eplb.eplb_manager.get_global_expert_location_metadata",
                    return_value=old,
                ),
                patch(
                    "sglang.srt.eplb.eplb_manager.get_global_expert_distribution_recorder",
                    return_value=SimpleNamespace(recording=True),
                ),
            ):
                _exercise(rank, physical, old, new)
    finally:
        dist.destroy_process_group(device_group)
        dist.destroy_process_group()


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=[2], timeout=300)
