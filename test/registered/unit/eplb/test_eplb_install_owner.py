import sys
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest
import torch

from sglang.srt.eplb.eplb_async_migrator import AsyncExpertMigrator, LayerPullPlan
from sglang.srt.eplb.eplb_manager import EPLBManager
from sglang.srt.eplb.expert_location import ExpertLocationMetadata
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")


def readers(migrator):
    class TestManager(EPLBManager):
        def __init__(self):
            pass

    manager = TestManager()
    manager._async_migrator = migrator
    target = SimpleNamespace(eplb_manager=manager, expert_location_updater=Mock())
    draft = SimpleNamespace(eplb_manager=None, expert_location_updater=Mock())
    return target, draft


def pending_install():
    class TestMigrator(AsyncExpertMigrator):
        def __init__(self):
            pass

    migrator = TestMigrator()
    migrator._install_pending = True
    migrator._install_event = Mock()
    migrator._install_event.query.return_value = False
    migrator._device_module = Mock()
    return migrator


def test_unfinished_install_orders_every_target_reader_and_leaves_draft_independent():
    migrator = pending_install()
    target, draft = readers(migrator)
    ModelRunner.on_forward_pass_start(draft)
    migrator._install_event.query.assert_not_called()
    assert migrator._install_pending
    draft.expert_location_updater.on_forward_pass_start.assert_called_once_with()

    first, second = Mock(), Mock()
    migrator._device_module.current_stream.side_effect = [first, second]
    ModelRunner.on_forward_pass_start(target)
    ModelRunner.on_forward_pass_start(target)
    for stream in (first, second):
        stream.wait_event.assert_called_once_with(migrator._install_event)
    migrator._install_event.synchronize.assert_not_called()

    migrator._install_event.query.return_value = True
    ModelRunner.on_forward_pass_start(target)
    assert not migrator._install_pending
    assert migrator._device_module.current_stream.call_count == 2


def test_upload_orders_previous_buffer_read_and_new_plan_publication():
    migrator = pending_install()
    migrator._device = "cpu"
    upload = migrator._device_module.current_stream.return_value
    migrator._install_stream = Mock()
    migrator._metadata_upload_event = Mock()
    dst = Mock()
    migrator._metadata_device_buffers = {"mapping": dst}
    src = torch.tensor([1])
    job = SimpleNamespace(new_metadata=SimpleNamespace(mapping=src))
    timeline = Mock()
    timeline.attach_mock(upload.wait_event, "finish_read")
    timeline.attach_mock(dst.copy_, "write")
    timeline.attach_mock(migrator._metadata_upload_event.record, "publish")
    timeline.attach_mock(migrator._install_stream.wait_event, "begin_read")

    with patch(
        "sglang.srt.eplb.eplb_async_migrator.METADATA_UPLOAD_FIELDS", ("mapping",)
    ):
        migrator.build_metadata(job)

    assert timeline.mock_calls == [
        call.finish_read(migrator._install_event),
        call.write(src, non_blocking=True),
        call.publish(),
        call.begin_read(migrator._metadata_upload_event),
    ]
    assert job.new_metadata.mapping is dst
    migrator._install_event.synchronize.assert_not_called()
    migrator._metadata_upload_event.synchronize.assert_not_called()


def test_weight_io_waits_for_the_pending_install_once():
    migrator = pending_install()
    target, _ = readers(migrator)
    target.model = object()

    assert ModelRunner.get_model_for_weight_io(target) is target.model
    assert ModelRunner.get_model_for_weight_io(target) is target.model
    migrator._install_event.synchronize.assert_called_once_with()
    assert not migrator._install_pending


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph replay")
def test_replayed_target_observes_new_routing_and_matching_weights():
    def metadata(slots):
        mapping = torch.tensor([slots], device="cuda")
        return ExpertLocationMetadata._init_raw(
            ep_size=1,
            physical_to_logical_map=mapping,
            logical_to_all_physical_map=mapping.unsqueeze(-1),
            moe_ep_rank=0,
        )

    with get_context().override_server_args(device="cuda", ep_dispatch_algorithm=None):
        migrator = AsyncExpertMigrator(None)
        migrator._install_stream = torch.cuda.Stream()
        live, new = metadata([0, 1]), metadata([1, 0])
        weights = torch.tensor([11, 22], device="cuda")
        migrator._staging = [weights.flip(0)]
        job = SimpleNamespace(
            plans={0: LayerPullPlan([], [(0, 0), (1, 1)], {})},
            routed_experts_weights_of_layer={0: [weights]},
            old_metadata=live,
            new_metadata=new,
            layers_installed=0,
        )
        target, draft = readers(migrator)
        physical = live.physical_to_logical_map[0]
        output = torch.empty_like(weights)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output.copy_(weights)
            output.add_(physical)
        graph.replay()
        before = output.clone()
        migrator.install_layer(job, 0)
        ModelRunner.on_forward_pass_start(draft)
        assert migrator._install_pending
        consumer = torch.cuda.Stream()
        with torch.cuda.stream(consumer):
            ModelRunner.on_forward_pass_start(target)
            graph.replay()
            after = output.clone()
        consumer.synchronize()
        assert before.tolist() == [11, 23]
        assert after.tolist() == [23, 11]
        assert job.layers_installed == 1


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
