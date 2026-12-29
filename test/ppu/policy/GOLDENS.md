# PPU Golden measurements

## Collecting a missing measurement

A serving recipe can exist without a CI policy. Select the deployment or
variant in a policy before measuring it. Keep the shape, workload and gate in
the policy or the corresponding Golden file.

| Check | Temporary setting | After reviewing the measurements |
| --- | --- | --- |
| Light Perf | `threshold.baseline_established: false` on the case | Keep the metric, replace the flag with `min_tokens_per_s` and `allowed_drop_ratio` |
| Nightly Prefill or Decode | `tiers.model_sanity.performance_baseline_established: false` | Replace the flag with `golden_tps_per_ppu`, `tolerance_pct` and `result_id` |
| PD performance | `tiers.e2e_perf.baseline_established: false` | Add the matching performance JSON and remove the flag |
| GSM8K | `accuracy_baseline_established: false` on `model_sanity` or `e2e_perf` | Add the measured accuracy JSON and remove the flag |

Collection still runs the workload and requires valid results. A collected
result has no regression verdict for the missing metric. Existing gates for
other metrics still apply. A PD job with `gsm8k: true` uses the same router
for the performance workload and the subsequent full GSM8K run.

## Online performance references

For standalone Nightly cases, `result_id` identifies a model-test-results
record by default. For a measurement collected in CI, use the GitHub
Actions job ID and label its source in the policy.

## Measurements collected in CI

| Policy | Source | Metric | tok/s/PPU |
| --- | --- | --- | ---: |
| `qwen3.8-2.4t-mxfp4` | [Nightly #2113](https://github.com/t-head/sglang-for-sail/actions/runs/52438211718/job/162303986150) | Prefill, 16 PPUs | 492.190008 |
| `qwen3.8-2.4t-a95b-pd-mxfp4-fp8` | [Nightly #2114](https://github.com/t-head/sglang-for-sail/actions/runs/52438222202/job/162223824965) | PD output, 48 PPUs | 18.700343 |

## Matching online measurements

Match the board, checkpoint, precision, parallel layout and speculation
settings. Use real weights and the recorded request lengths and concurrency.
Run two independent serving clients with fixed-length random text, no prefix
cache and EOS ignored. Each client issues one warmup request. The first
client runs the full warmup workload. Only the second client's measured
requests count. Use the client-reported input token total after tokenization.

The following historical references need verification on the first matching run.

- Step-5-Preview MXFP4 Decode uses real weights and normal draft verification
  for both throughput and GSM8K. Result 611586 used a simulated mean acceptance
  length of 2.76. Replace this temporary throughput reference after measuring
  actual acceptance. The recipe's simulated Decode preset is for manual runs.
- Qwen4-35B-A3B FP8 Prefill and Decode use results 610230 and 610234.
  Those runs did not explicitly enable QSA FA3, which the current recipe enables.
- Qwen3.8-2.4T-A95B FP8 Decode uses 579619 from SGLang 0.5.23.
  Its GSM8K reference comes from the 890P MXFP4-FP8 run 588545.
- Qwen4-35B-A3B MXFP4-FP8 Decode and Prefill use 610264 and 610260.
  Those runs used BF16 dense layers and different QSA settings.
  Decode borrows its GSM8K reference from the 810E BF16 run 605092.
- Qwen4-35B-A3B BF16 Decode on 810E uses 600317. That run did not explicitly
  enable QSA FA3.

Offline workers need the ShareGPT text file in the HF Hub cache for
`anon8231489123/ShareGPT_Vicuna_unfiltered`. The runner respects `refs/main`.
If it is missing, it accepts one unambiguous local snapshot containing
`ShareGPT_V3_unfiltered_cleaned_split.json`. It never switches to random token IDs.

- Prefill uses total input plus output tokens divided by elapsed seconds and PPU count.
- Decode uses output tokens divided by elapsed seconds and PPU count.
- A 15% drop allowance gives an initial floor of 85% of the reference.
  Review each initial floor after repeating the workload on CI hardware.

Uncached PD Generate uses the same two passes through the router. Its
performance JSON also checks TTFT and TPOT. Keep the shared-prefix Chat
profile's own workload and reference. The 1017 MXFP4 recipe documents
its shortened HF repository name. Verify other aliases against the actual
checkpoint before enabling their gates.

## PR Light Perf and shared accuracy references

For Light Perf, compare like-for-like runs of the same benchmark engine,
shape, hardware, deployment and weight mode. Online request throughput
cannot establish a single-batch threshold. In particular, speculative
decode needs real weights for a meaningful acceptance rate.

For accuracy, check the chip, checkpoint, quantization, dataset and generation
parameters before sharing a reference across different parallel layouts.
New accuracy JSON files record the source result in `baseline_origin`.
A null EvalScope version means the source did not report one. Scores are
historical references to verify on the first run with this policy.
When the recipe requires an assets map, configure the private cluster
`checkpoints` mapping under `<owner>/<model asset>` before dispatch.
Keep filesystem paths out of the recipe.

## Initial PD references

These model-test-results records cover the uncached Generate workloads.
Use the workload in each performance JSON when comparing measurements.
The historical reports do not identify the random seed. CI uses seed 42.
Review these initial thresholds after running the same policy in CI.

The reports normalize output throughput by the number of Decode devices.
Multiply by that count to recover total tokens per second. Divide the total
by all reserved devices to compare CI throughput per PPU. Whole-host
reservations can exceed the devices assigned to the roles. For example,
result 613428 reports 662.40875 tokens/s per Decode device. Eight Decode
devices yield 5299.27 tokens/s, or 331.204375 tokens/s per reserved PPU
across two eight-device hosts.

| Recipe | Chip | Profile | Prefill PPUs | Decode PPUs | Reserved PPUs | Result ID |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `DeepSeek-V4-Flash-pd-mxfp4` | 890P | `1p1d` | 4 | 8 | 16 | 613428 |
| `DeepSeek-V4-Flash-pd-w8a8` | 810E | `1p1d` | 8 | 8 | 32 | 608421 |
| `DeepSeek-V4-Pro-pd-mxfp4` | 890P | `1p1d` | 16 | 16 | 32 | 609462 |
| `DeepSeek-V4-Pro-pd-w8a8` | 810E | `1p1d` | 32 | 32 | 64 | 608297 |
| `DeepSeek-V4.1-Flash-1017-pd-w8a8` | 810E | `1p1d` | 16 | 16 | 32 | 600440 |
| `DeepSeek-V4.1-Flash-1017` | 890P | `1p1d` | 8 | 16 | 24 | 609715 |
| `GLM-5.3-Flash-pd-fp8` | 890P | `1p1d` | 8 | 8 | 16 | 612817 |
| `GLM-5.3-Flash-pd-mxfp4` | 890P | `1p1d` | 8 | 8 | 16 | 612031 |
| `GLM-5.3-Flash-pd-w8a8` | 810E | `1p1d` | 16 | 16 | 32 | 609278 |
| `GLM-5.3-pd-fp8-4k` | 890P | `1p1d-4k` | 8 | 8 | 16 | 613384 |
| `GLM-5.3-pd-fp8` | 890P | `1p1d` | 8 | 8 | 16 | 613288 |
| `GLM-5.3-pd-mxfp4-4k` | 890P | `1p1d-4k` | 8 | 8 | 16 | 613546 |
| `GLM-5.3-pd-w8a8-dp8` | 810E | `1p1d-dp8` | 16 | 16 | 32 | 608096 |
| `GLM-5.3-pd-w8a8` | 810E | `1p1d` | 16 | 16 | 32 | 608186 |
| `GLM-5.3` | 890P | `1p1d` | 8 | 8 | 16 | 613544 |
| `Kimi-K3-pd-mxfp4` | 890P | `1p1d` | 16 | 32 | 48 | 609621 |
| `Kimi-K3-pd-w4a16` | 810E | `1p1d` | 32 | 32 | 64 | 607578 |
| `Kimi-K3.1-pd-mxfp4` | 890P | `1p1d` | 16 | 32 | 48 | 605901 |
| `Kimi-K3.1-pd-w4a16` | 810E | `1p1d` | 32 | 32 | 64 | 611863 |
| `MiniMax-M3-pd-fp8` | 890P | `1p1d` | 8 | 8 | 16 | 612735 |
| `MiniMax-M3-pd-mxfp4` | 890P | `1p1d` | 8 | 8 | 16 | 613091 |
| `MiniMax-M3-pd-w8a8` | 810E | `1p1d` | 16 | 16 | 32 | 608057 |
| `MiniMax-M3.1-Flash-pd-fp8` | 890P | `1p1d` | 8 | 8 | 16 | 613526 |
| `MiniMax-M3.1-Flash-pd-w8a8` | 810E | `1p1d` | 8 | 8 | 32 | 613434 |
| `Qwen3.5-397B-A17B-pd-fp8` | 890P | `1p1d` | 8 | 8 | 16 | 613120 |
| `Qwen3.5-397B-A17B-pd-mxfp4` | 890P | `1p1d` | 8 | 8 | 16 | 613127 |
| `Qwen3.5-397B-A17B-pd-w8a8` | 810E | `1p1d` | 8 | 16 | 32 | 608678 |
| `Qwen3.8-2.4T-A95B-pd-w8a8` | 810E | `1p1d` | 32 | 32 | 64 | 608320 |
| `Qwen3.8-2.4T-A95B` | 890P | `1p1d` | 16 | 32 | 48 | 608750 |
| `Qwen3.8-Flash-Next-pd-fp8` | 890P | `1p1d` | 8 | 8 | 16 | 613237 |
| `Qwen3.8-Flash-Next-pd-mxfp4` | 890P | `1p1d` | 8 | 8 | 16 | 613132 |
| `Qwen3.8-Flash-Next-pd-w8a8` | 810E | `1p1d` | 8 | 8 | 32 | 610071 |
