"""Speculative MRoPE delta reuse, expansion and cross-stream lifetime."""

from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from sglang.srt.model_executor.forward_batch_info import (
    ForwardBatch,
)
from sglang.srt.model_executor.spec_mrope_delta_cache import SpecMropeDeltaCache
from sglang.test.ci.ci_register import (
    register_cpu_ci,
    register_cuda_ci,
    register_ppu_ci,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
register_cuda_ci(est_time=5, stage="base-b", runner_config="1-gpu-small")
# backend-specific: PPU-scoped MRoPE delta reuse across device streams.
register_ppu_ci(est_time=5, suite="extra-test-1-gpu-ppu")

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


@pytest.fixture(autouse=True)
def ppu_runtime(monkeypatch):
    from sglang.srt.model_executor import spec_mrope_delta_cache as f

    monkeypatch.setattr(f, "is_sail", lambda: True)


def _runner(**kwargs):
    return NS(
        spec_mrope_delta_cache=SpecMropeDeltaCache(model_type="qwen4_exp_text"),
        **kwargs,
    )


def test_mrope_cache_values_reordering_and_replacement():
    runner = _runner()
    values = [torch.tensor([0]), torch.tensor([-7])]
    a = runner.spec_mrope_delta_cache.resolve(deltas=values, device="cpu")
    b = runner.spec_mrope_delta_cache.resolve(
        deltas=[v.clone() for v in values], device="cpu"
    )
    assert a.data_ptr() == b.data_ptr()
    c = runner.spec_mrope_delta_cache.resolve(deltas=values[::-1], device="cpu")
    assert c.tolist() == [-7, 0]
    assert c.data_ptr() != a.data_ptr()
    values[1].fill_(9)
    assert runner.spec_mrope_delta_cache.resolve(
        deltas=values, device="cpu"
    ).tolist() == [0, 9]
    assert a.tolist() == [0, -7]  # replacing the cache never mutates old consumers


def test_spec_mrope_keeps_uniform_and_ragged_expansion():
    runner = _runner(device="cpu")
    batch = NS(multimodal_inputs=[None, NS(mrope_position_delta=torch.tensor([-7]))])
    positions = torch.tensor([10, 11, 12, 20, 21, 22])
    batch.spec_info = NS(positions=positions)
    fb = NS(seq_lens=torch.tensor([10, 20]), ragged_verify_layout=None)
    ForwardBatch.compute_spec_mrope_positions(fb, runner, batch)
    assert fb.mrope_positions.tolist() == [[10, 11, 12, 13, 14, 15]] * 3
    fb.ragged_verify_layout = NS(verify_lens=torch.tensor([2, 4]))
    ForwardBatch.compute_spec_mrope_positions(fb, runner, batch)
    assert fb.mrope_positions.tolist() == [[10, 11, 5, 13, 14, 15]] * 3


@cuda
def test_mrope_cross_stream_cache_lifetime():
    runner = _runner()
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    values = [torch.tensor([0]), torch.tensor([-7])]
    with torch.cuda.stream(producer):
        first = runner.spec_mrope_delta_cache.resolve(deltas=values, device="cuda")
    with torch.cuda.stream(consumer):
        same = runner.spec_mrope_delta_cache.resolve(deltas=values, device="cuda")
        result = same + 10
    with torch.cuda.stream(producer):
        runner.spec_mrope_delta_cache.resolve(
            deltas=[torch.tensor([99])], device="cuda"
        )
    consumer.synchronize()
    assert same.data_ptr() == first.data_ptr()
    assert result.tolist() == [10, 3]


@pytest.mark.parametrize(
    "model_type,ppu",
    [
        ("qwen3_vl", True),
        ("qwen3_5_moe_text", True),
        (None, True),
        ("qwen4_exp_text", False),
    ],
)
def test_other_models_and_platforms_keep_original_mrope_transfer(model_type, ppu):
    from sglang.srt.model_executor import spec_mrope_delta_cache as f

    runner = NS()
    values = [torch.tensor([0]), torch.tensor([-7])]
    with (
        patch.object(f, "is_sail", return_value=ppu),
        patch.object(f, "async_h2d_stack", wraps=f.async_h2d_stack) as original,
    ):
        runner.spec_mrope_delta_cache = SpecMropeDeltaCache(model_type=model_type)
        a = runner.spec_mrope_delta_cache.resolve(deltas=values, device="cpu")
        b = runner.spec_mrope_delta_cache.resolve(deltas=values, device="cpu")
    assert original.call_count == 2
    assert a.tolist() == b.tolist() == [0, -7]
    assert runner.spec_mrope_delta_cache._cache is None


@pytest.mark.parametrize(
    "value", [torch.tensor([7], dtype=torch.int32), torch.tensor([7, 8])]
)
def test_non_scalar_int64_deltas_keep_original_mrope_transfer(value):
    from sglang.srt.model_executor import spec_mrope_delta_cache as f

    runner = _runner()
    with patch.object(f, "async_h2d_stack", wraps=f.async_h2d_stack) as original:
        actual = runner.spec_mrope_delta_cache.resolve(deltas=[value], device="cpu")
    assert original.call_count == 1
    assert torch.equal(actual, value.reshape(-1))
    assert runner.spec_mrope_delta_cache._cache is None


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
