"""Check the production pair gather against independent byte conversions."""

import pytest
import torch
from triton.runtime.interpreter import InterpretedFunction

from sglang.kernels.ops.attention.dsv4.dequant_k_cache import (
    _gather_uniform_fp8_raw_pairs,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_gather_all_encodings_in_every_lane(dtype):
    width = dtype.itemsize
    words = 512 // width
    # Each lane sees every encoding, including adjacent positive/negative NaNs.
    raw = torch.arange(256, dtype=torch.uint8).repeat_interleave(width).view(-1, 512)
    raw = torch.cat([raw, torch.tensor([[0, 127, 255, 128]]).byte().repeat(1, 128)])
    ids = torch.arange(len(raw) - 1, -1, -1, dtype=torch.int32)
    out = torch.full((len(ids), 512 + width), 42, dtype=torch.uint8)
    kernel = InterpretedFunction(_gather_uniform_fp8_raw_pairs.fn)
    kernel[((len(ids) + 1) // 2,)](
        raw.view(dtype), ids, out.view(dtype), len(ids), words + 1, WORDS=words
    )
    expected = raw[ids.long()]
    expected[expected == 255] = 127
    assert torch.equal(out[:, :512], expected)
    assert (out[:, 512:] == 42).all()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
