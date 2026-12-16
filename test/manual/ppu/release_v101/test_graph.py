from types import SimpleNamespace

import pytest
import torch


def test_F19_plugin_capture_and_replay(tmp_path):
    from sglang.srt.model_executor.runner.shape_key import ShapeKey
    from sglang.srt.model_executor.runner_backend.base_breakable_graph_backend import (
        BaseBreakableGraphBackend,
    )
    from sglang.srt.platforms import current_platform
    from sglang.srt.runtime_context import get_parallel

    provider = current_platform.get_breakable_graph_backend_cls("decode")
    if provider is None or not current_platform.is_out_of_tree():
        pytest.skip("requires an out-of-tree PPU decode breakable graph backend")
    assert issubclass(provider, BaseBreakableGraphBackend)
    dist = torch.distributed
    dist.init_process_group(
        "nccl", init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1
    )
    try:
        group = SimpleNamespace(world_size=1, rank_in_group=0, barrier=dist.barrier)
        runner = SimpleNamespace(
            model_runner=SimpleNamespace(device="cuda"),
            device_module=torch.cuda,
            cuda_graph_output_capacity_rows=lambda out: None,
            cuda_graph_output_rows=lambda out: None,
        )
        with get_parallel().override(tp_group=group, tp_size=1):
            backend = provider(runner)
            try:
                key = ShapeKey(size=4)
                static = torch.zeros(4, device="cuda")

                def forward():
                    return static.square() + static

                with backend.capture_session(torch.cuda.Stream()):
                    backend.capture_one(key, forward, capture_inputs=static)
                for offset in (1, 3):
                    x = torch.arange(4, device="cuda", dtype=static.dtype) + offset
                    static.copy_(x)
                    with backend.replay_session():
                        result = backend.replay(key, None)
                    torch.testing.assert_close(result, x.square() + x)
            finally:
                backend.cleanup()
    finally:
        dist.destroy_process_group()
