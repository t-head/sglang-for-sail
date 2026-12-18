"""Benchmark LayerSplit page refill latency across page sizes and counts."""

import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.jit.benchmark.utils import DEFAULT_DEVICE
from sglang.kernels.ops.memory.layer_split_page_scatter import scatter_unique_pages
from sglang.test.ci.ci_register import register_cuda_ci, register_ppu_ci

register_cuda_ci(
    est_time=30, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)
register_ppu_ci(est_time=30, suite="extra-test-1-gpu-ppu")


def _torch_index_copy(destination, pages, packed):
    return destination.index_copy_(0, pages, packed)


@marker.parametrize("page_bytes", [6, 4352, 41984], [4352, 41984])
@marker.parametrize("page_count", [1, 32, 512], [32, 512])
@marker.benchmark("impl", ["index_copy", "vector_scatter"])
def benchmark(page_bytes: int, page_count: int, impl: str):
    torch.manual_seed(0)
    destination = torch.randint(
        0,
        256,
        (2 * page_count, page_bytes),
        dtype=torch.uint8,
        device=DEFAULT_DEVICE,
    )
    packed = torch.randint(
        0,
        256,
        (page_count, page_bytes),
        dtype=torch.uint8,
        device=DEFAULT_DEVICE,
    )
    pages = torch.randperm(2 * page_count, device=DEFAULT_DEVICE)[:page_count]

    if impl == "index_copy":
        fn = _torch_index_copy
    else:
        reference = destination.clone()
        reference.index_copy_(0, pages, packed)
        scatter_unique_pages(destination, pages, packed)
        assert torch.equal(destination, reference)
        fn = scatter_unique_pages

    return marker.do_bench(
        fn,
        input_args=(destination, pages, packed),
        memory_args=(packed, pages),
        memory_output=(packed,),
    )


if __name__ == "__main__":
    benchmark.run()
