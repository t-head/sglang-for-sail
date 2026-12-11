"""Measure PPU FlashMLA sparse decode with and without Q-head padding."""

import argparse
import json
import statistics
from importlib import metadata

import torch


def measure(flash_mla, batch, heads, fp8):
    device = "cuda"
    length, topk, page = 4096, 2048, 64
    shape = (batch * length // page, page, 1)
    if fp8:
        kv = torch.empty((*shape, 656), dtype=torch.uint8, device=device)
        nope = (torch.randn((*shape, 512), device=device) * 0.3).to(torch.float8_e4m3fn)
        kv[..., :512] = nope.view(torch.uint8)
        kv[..., 512:528].view(torch.float32).fill_(1)
        kv[..., 528:].view(torch.bfloat16).copy_(
            torch.randn((*shape, 64), dtype=torch.bfloat16, device=device) * 0.3
        )
    else:
        kv = torch.randn((*shape, 576), dtype=torch.bfloat16, device=device) * 0.3
    positions = torch.arange(topk, dtype=torch.int32, device=device)[None, None, :]
    offsets = (
        torch.arange(batch, dtype=torch.int32, device=device)[:, None, None] * length
    )
    indices = positions + offsets
    lengths = torch.full((batch,), length, dtype=torch.int32, device=device)
    q = torch.randn(batch, 1, heads, 576, dtype=torch.bfloat16, device=device)
    padded = torch.zeros(
        batch, 1, 64 if heads == 24 else 128, 576, dtype=q.dtype, device=device
    )
    padded[:, :, :heads].copy_(q)
    inputs = {"padding": padded, "no_padding": q}

    def prepare(x):
        meta, splits = flash_mla.get_mla_metadata()

        def run():
            return flash_mla.flash_mla_with_kvcache(
                x,
                kv,
                None,
                lengths,
                512,
                meta,
                splits,
                is_fp8_kvcache=fp8,
                indices=indices,
            )

        result = run()
        return run, result

    funcs, outputs, graphs = {}, {}, {}
    for name, x in inputs.items():
        funcs[name], outputs[name] = prepare(x)
        for _ in range(8):
            funcs[name]()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(20):
                funcs[name]()
        graphs[name] = graph
    out, lse = outputs["no_padding"]
    ref, ref_lse = outputs["padding"]
    torch.testing.assert_close(out, ref[:, :, :heads], atol=0.005, rtol=0.03)
    torch.testing.assert_close(lse, ref_lse[:, :heads], atol=0.005, rtol=0.03)
    timing = {name: [] for name in inputs}
    for repeat in range(8):
        order = inputs if repeat % 2 == 0 else reversed(inputs)
        for name in order:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(10):
                graphs[name].replay()
            end.record()
            end.synchronize()
            timing[name].append(start.elapsed_time(end) * 1000 / 200)
    medians = {name: statistics.median(values) for name, values in timing.items()}
    latency_ratio = medians["no_padding"] / medians["padding"]
    return {
        "batch": batch,
        "native_heads": heads,
        "padded_heads": padded.shape[2],
        "median_us": medians,
        "no_padding_latency_change_pct": 100 * (latency_ratio - 1),
        "raw_us": timing,
        "max_abs_output_delta": (out.float() - ref[:, :, :heads]).abs().max().item(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kv-dtype", choices=("bf16", "fp8"), default="bf16")
    parser.add_argument(
        "--heads", nargs="+", type=int, choices=(24, 96), default=[96, 24]
    )
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 16, 64])
    args = parser.parse_args()
    if any(batch < 1 for batch in args.batch_sizes):
        parser.error("--batch-sizes must be positive")
    if not torch.cuda.is_available():
        parser.error("a PPU device and the SAIL PyTorch runtime are required")

    import flash_mla

    torch.manual_seed(42)
    print(
        json.dumps(
            {
                "device": torch.cuda.get_device_name(),
                "torch": torch.__version__,
                "kv_dtype": args.kv_dtype,
                "module": flash_mla.__file__,
                "distributions": {
                    name: metadata.version(name)
                    for name in metadata.packages_distributions().get("flash_mla", [])
                },
                "qk_head_dim": 576,
                "v_head_dim": 512,
                "kv_length": 4096,
                "topk": 2048,
            }
        ),
        flush=True,
    )
    for heads in args.heads:
        for batch in args.batch_sizes:
            print(
                json.dumps(measure(flash_mla, batch, heads, args.kv_dtype == "fp8")),
                flush=True,
            )


if __name__ == "__main__":
    main()
