"""A rejected uniform view must leave every byte untouched."""

import pytest
import torch

from sglang.kernels.ops.attention.dsv4.dequant_k_cache import (
    dequantize_k_cache_paged_dsv4,
)
from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16])
@pytest.mark.parametrize(
    "stride,error", [((1024, 512, 2), "contiguous"), ((256, 512, 1), "overlap")]
)
def test_uniform_rejects_unsafe_views(dtype, stride, error):
    cache = torch.zeros(1, 2048, dtype=torch.uint8)
    ids = torch.arange(4, dtype=torch.int32)[::2]
    storage = torch.ones(2048, dtype=dtype)
    out = storage.as_strided((2, 1, 512), stride)
    with pytest.raises(ValueError, match=error):
        dequantize_k_cache_paged_dsv4(cache, ids, 4, out, KVLayout.UNIFORM_FP8)
    assert (storage.float() == 1).all()


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_uniform_requires_flat_indices(dtype):
    cache = torch.zeros(1, 2048, dtype=torch.uint8)
    ids = torch.arange(2, dtype=torch.int32).view(2, 1)
    out = torch.ones(2, 1, 512, dtype=dtype)
    with pytest.raises(ValueError, match="1-D"):
        dequantize_k_cache_paged_dsv4(cache, ids, 4, out, KVLayout.UNIFORM_FP8)
    assert (out.float() == 1).all()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
