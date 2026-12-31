"""Compare the narrow TopK mask/cast op with MegaMoE route preparation on PPU.

Both kernels produce int64 route IDs, but MegaMoE route preparation also scales
FP32 weights, accepts int64 IDs, and supports optional preallocated outputs.
This benchmark measures the full Python entry points on MegaMoE-dispatched
shapes (small decode buckets through a full prefill cap).

Serving pattern: TopK produces ``topk_ids`` and ``topk_weights`` immediately
before route preparation in the same MoE layer, so these small routing tensors
are L2-hot when ``prepare_megamoe_routes`` executes. Accordingly, the timing
helper below measures L2-hot GPU-event latency without cache flushing or input
rotation.
"""

import json
import statistics
import unittest

import torch

from sglang.kernels.ops.moe.dsv4 import mask_topk_ids_to_int64
from sglang.kernels.ops.moe.prepare_megamoe_routes import prepare_megamoe_routes
from sglang.srt.utils import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=30, suite="extra-test-1-gpu-ppu")


def _event_time_us(fn, *, warmup=20, iterations=100, repeats=5) -> dict:
    """Measure L2-hot GPU-event latency matching TopK -> route-prep locality."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0 / iterations)
    return dict(
        mode="warm_gpu_events",
        warmup=warmup,
        iterations=iterations,
        repeats=repeats,
        median_us=statistics.median(samples),
        samples_us=samples,
    )


@unittest.skipUnless(
    torch.cuda.is_available() and is_sail(),
    "MegaMoE route benchmark requires a SAIL device",
)
class BenchMegaMoeRoutesPPU(CustomTestCase):
    @torch.inference_mode()
    def test_routes_benchmark(self):
        torch.cuda.manual_seed(937)
        for tokens in (1, 8, 64, 512, 2048):
            for topk in (8, 16):
                bound = torch.tensor(
                    max(1, tokens // 2), dtype=torch.int32, device="cuda"
                )
                ids_i32 = torch.randint(
                    0, 256, (tokens, topk), dtype=torch.int32, device="cuda"
                )
                ids_i64 = ids_i32.to(torch.int64)
                weights = torch.rand((tokens, topk), dtype=torch.float32, device="cuda")
                scale = 2.5

                mask_out = mask_topk_ids_to_int64(ids_i32, bound)
                out_ids, out_w = prepare_megamoe_routes(
                    ids_i32, weights, bound, routed_scaling_factor=scale
                )
                self.assertTrue(torch.equal(mask_out, out_ids))
                torch.testing.assert_close(out_w, weights * scale)

                mask_timing = _event_time_us(
                    lambda: mask_topk_ids_to_int64(ids_i32, bound)
                )
                routes_i32_timing = _event_time_us(
                    lambda: prepare_megamoe_routes(
                        ids_i32, weights, bound, routed_scaling_factor=scale
                    )
                )
                routes_i64_timing = _event_time_us(
                    lambda: prepare_megamoe_routes(
                        ids_i64, weights, bound, routed_scaling_factor=scale
                    )
                )
                print(
                    json.dumps(
                        dict(
                            scope="ppu_moe_route_prepare",
                            tokens=tokens,
                            topk=topk,
                            seed=937,
                            mask_topk_ids_to_int64=mask_timing,
                            prepare_megamoe_routes_i32=routes_i32_timing,
                            prepare_megamoe_routes_i64=routes_i64_timing,
                            prepare_i32_over_mask=(
                                routes_i32_timing["median_us"]
                                / mask_timing["median_us"]
                            ),
                            torch_version=torch.__version__,
                            device=torch.cuda.get_device_name(),
                        )
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    unittest.main()
