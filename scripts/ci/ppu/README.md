# SGLang PPU Recipe CI

**PR authors can retry failed jobs on their own approved revision** with `/rerun-failed-ci ppu` or `/rerun-failed-ci`. This applies to fork PRs too. Only people with Write, Maintain or Admin access can approve PPU CI, add the approval label or restart the full suite. They can retry immediately, including on someone else's PR. Other commenters cannot retry PPU jobs.

The default interval is **120 minutes per user across PPU PRs and commits**. Set `cooldown_interval_minutes` under a contributor's GitHub login in [CI_PERMISSIONS.json on sail_ci_cd](https://github.com/t-head/sglang-for-sail/blob/sail_ci_cd/.github/CI_PERMISSIONS.json) to shorten it to 15, 30 or 60 minutes. A value of `0` waives the wait. This setting grants no permission to label, approve or retry another person's PR.

The interval starts when the most recent qualifying run was created or a retry started. The check follows older runs and earlier attempts, including comment retries identified by the bot receipt. A queued retry reserves its place until work starts or the attempt finishes, even if it waits longer than the configured interval. A rerun keeps its run ID, so only the current combination of run ID and attempt number is excluded. Builds and tests count as soon as they start, including the offline EvalScope wheel build. Cancelling work that has started does not erase it. Skipped work, missing approvals and blocked requests do not start a new interval. A push does not clear the user's history and still needs approval. Scheduled runs and standalone dispatches are unaffected.

The comment handler reports the earliest retry time in UTC without starting a blocked attempt. If the cooldown was the only failed step in the release gate, the author can use `/rerun-failed-ci ppu` after it expires while approval remains valid. It checks the current approval and revision again after reading the retry history. Partial reruns recheck the original workload's approval before builds or tests, even for users exempt from the wait.

For manual reruns only the triggering user is charged, even if someone else started the original run. For bot-mediated reruns it verifies the original command and the bot's receipt. If either is missing or edited, completed work counts toward the PR author's interval. Deleting a comment cannot reset the cooldown.

The release branch owns the SGLang serving recipes, test policies and chip-specific accuracy references (`accuracy_<key>_<chip>.json`) in `test/ppu`. Native SAIL wheels and their Recipe bundle carry the same source revision. The runner verifies the wheel inventory, archive and recipe tree before installation and records the release runtime's manifest digest.

- **Fast Sanity** runs single-node `fast_sanity` policies (all `ZW-M890P` policies plus the `OAM-810E` core subset on routine PRs, expanding touched `OAM-810E` models on recipe/policy changes). The current models start directly with full-layer dummy weights. The model policy controls prefix caching. Both non-streaming and streaming probes must complete.
- **Model Sanity** runs real weights across all runnable `ZW-M890P` and `OAM-810E` policies. It asks the 10 shared questions in `recipe_runner.py` as independent non-streaming requests. At least 6 final answers must match, ignoring case and surrounding formatting. Only text after the last `</think>` counts when reasoning appears inline. Only `stop` responses can earn a point. A `length` response scores zero, and any other or missing finish reason fails the probe. The private `results/chat-probe-response.json` records the score and each response. A separate streaming request must complete. It then runs GSM8K main (1,319 questions), reconciles each scored sample with the reference band (or publishes the measured score with `baseline_established: false` on `OAM-810E` while awaiting a golden), verifies the KV gauge after a cache flush, and runs the native microbench at concurrency 1 and 16. The same-server performance measurements are diagnostic.
- **Four-device communication** runs `extra-test-4-gpu-ppu` before model loading when the Recipe allocation has at least four devices. On v1.0.1 it checks AllGather, AllReduce and ReduceScatter through the SGLang group coordinator.
- **Legacy single-device sanity** runs EAGLE3 and DFlash on both board types when explicitly requested. Each test reports its original result and the runner retains the raw output privately.

For PRs targeting `sail/v1.0.1`, review the latest push before approving PPU CI.

GitHub reads `.github/workflows/slash-command-handler.yml` from the **default branch**. Its **Route release PPU commands** step selects which PR targets use `.github/scripts/ppu-slash-command.cjs`. For other targets, use the manual column.

Put the command on the first line of a new PR comment. Edited comments cannot approve or retry PPU CI. The manual alternatives require write access.

| Action | PR comment | Manual alternative |
| --- | --- | --- |
| Start Fast Sanity, unit tests, Light Perf and any selected Model Sanity cases | `/tag-and-rerun-ci ppu` | Add `run-ci-ppu` |
| Approve a new push or restart the full suite | `/approve-ci` | Remove and reapply `run-ci-ppu` |
| Retry failed jobs on the same approved revision | `/rerun-failed-ci ppu` | Select **Re-run failed jobs** on the PPU run |

Every push invalidates approval, even if the label remains. A fresh approval replaces an active PPU attempt. The bare `/rerun-failed-ci` command also retries eligible non-PPU failures such as lint under their own rules. Neither retry command approves a push. Do not add `run-ci` for PPU tests.

On a routine PR, `run-ci-ppu` approves the exact Model Sanity selection, including multi-node cases. Multi-node jobs use privileged host-network Pods. Review the current push with that access in mind.

For a separate full Nightly run on a PR, use `run-ci-ppu-nightly` and add `run-ci-ppu-multinode` to include multi-node models. Without that second approval, unfiltered Nightly skips multi-node cases and explicit multi-node filters fail in `plan`. Apply the labels in either order and refresh each selected label after every push, including on forks. Nightly dispatch and reusable inputs also allow an exact model filter and reuse of a candidate build with `skip_wheel_build` and `wheel_artifact_run_id`.

For changes in PPU scope, the PR finish check covers infrastructure selftests, the native build, runner preflight, Fast Sanity, unit tests, Light Perf and selected Model Sanity cases. The default branch dispatches the target branch’s reusable workflow, which tests the approved PR head SHA. For the standalone single-device checks, dispatch the workflow in legacy-only mode.

The CLI examples use `sail/v1.0.1` as the workflow branch. Substitute the branch you want to test.

```bash
gh workflow run pr-test-ppu.yml --repo t-head/sglang-for-sail \
  --ref sail/v1.0.1 -f run_legacy_sanity=true
```

The reusable workflow accepts the same boolean input and a candidate `ref`.

## Model Sanity execution interface for approved PRs

The default-branch dispatcher can pass `pr_model_matrix` to the reusable
`pr-test-ppu.yml` workflow. Omitting the input or passing an empty JSON
array (including `[ ]`) skips Model Sanity and leaves `model-sanity-result`
empty. Invalid JSON and non-array values fail validation. For requested
cases the output is `success`, `failure` or `cancelled`, even if planning
ends before the nested summary runs. A nonempty array lists exact allocations.

```json
[{"model":"deepseek-v4-flash","board":"ZW-M890P","nnodes":1,"ppu_count":4}]
```

The executor uses the approved PR head and the same wheel as Fast Sanity.
It validates the filter and checks the resolved single-node and multi-node
groups before any selected case starts. For this matrix only, the
multi-node gate verifies `run-ci-ppu` on the same SHA. The default branch
posts an informational PR comment when the matrix includes multi-node
cases. Execution does not wait for a comment or another label. A failed or missing
required group cannot produce a successful `model-sanity-result` output.
The caller owns case selection, the empty-plan decision and the required
merge check. Manual dispatch and full Nightly keep their existing inputs.

## Registered Unit Tests

In GitHub Actions, open **Nightly Test (PPU)**, click **Run workflow**,
select the workflow branch, and set `tier` to `cpu_unit_test` or
`ppu_unit_test`. The CPU suite starts 16 shards on hosted Linux runners.
PPU CI starts four single-card shards on each board. Both boards use
`extra-test-1-gpu-ppu`. In a test file's `register_ppu_ci` call, use a single
`est_time` in seconds when the boards share an estimate, or a mapping such as
`est_time={"sm89": 114, "sm80": 443}` when their timings differ. The worker
uses `sm89` on 890P and `sm80` on 810E for partitioning and logs the selected
estimate for each file.
Tests with chip requirements use their existing device checks to skip unsupported cases.
Set `hardware_filter` to `zhenwu_810e` or `zhenwu_m890` to select one board
on manual runs. Raw logs are kept in the private results archive under
`unit_test`. Use `target_ref` to test
another supported branch as described below.

The single-card jobs include serving tests. They prepare the offline Hugging Face
and MMLU caches using the configured target, EAGLE3, DFlash and evaluation
paths. The SAIL attention serving test uses the target path for FA3. For
FlashMLA, provision `deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct` in the
worker's shared offline Hugging Face cache, with `refs/main` pointing to a
complete snapshot. The worker resolves it using the same lookup as Recipe
Sanity before switching to the unit suite's private cache.

For the Radix Attention serving test, provision
`meta-llama/Llama-3.2-1B-Instruct` in the same shared offline Hugging Face
cache used by Recipe Sanity. Unit-suite setup resolves the snapshot by model
ID and links it into the private offline cache used by the test.

| PR labels | Unit tests |
| --- | --- |
| `run-ci-ppu` | CPU and PPU suites via PR Test (PPU), alongside Fast Sanity |

Both PR suites use the same approval for the current head and the workflow from
the protected target branch. The CPU suite uses GitHub-hosted runners, and the
PPU suite reuses the candidate wheel. When unit tests are selected,
`pr-test-ppu-finish` requires both suites to pass. To run both suites from the **PR Test (PPU)**
manual form, enable `run_unit_tests`. **Nightly Test (PPU)** still offers
`cpu_unit_test` and `ppu_unit_test` as separate tiers.

The Actions job summaries list failed tests. CPU summaries also include a short
diagnostic, and PPU summaries list the test names while retaining the diagnostics
in the private logs.

From the repository root, use the standard suite runner in an environment with
the test dependencies installed. It runs the shared CPU suite
`base-a-test-cpu` and the shared single-device PPU suite
`extra-test-1-gpu-ppu`. Both suites include their existing entries as well as the
new unit tests. The PPU suite requires one device per shard and the matching SAIL
runtime.

```bash
PYTHONPATH=python python3 test/run_suite.py --hw cpu --suite base-a-test-cpu \
  --auto-partition-id 0 --auto-partition-size 16
PYTHONPATH=python python3 test/run_suite.py --hw ppu --suite extra-test-1-gpu-ppu \
  --auto-partition-id 0 --auto-partition-size 4
```

For 810E, set `PPU_CI_BOARD=OAM-810E` when running the same PPU command.
The default estimate is for 890P.
Run CPU partition IDs 0 through 15 and PPU partition IDs 0 through 3 for full suite
coverage. For 890P hardware coverage in the indexer API tests, set
`SGLANG_TEST_INDEXER_GPU=1`.
For W4A8 coverage with a compatible DeepGEMM build, set
`SGLANG_TEST_PPU_W4A8=1`. Tests with narrower device requirements have their
own hardware checks.

The eight GPU DCP push combine and DSA top-k merge tests use NVIDIA NVLink.
The Mega MoE pre-dispatch test targets Blackwell. These tests retain their CUDA
suites. The standalone DeepGEMM D32 reproducer remains available for manual
validation of the legacy ABI.

## Serving and test commands

Use `ppu_recipe.resolve_server(recipe_path, variant=..., preset=...)` to inspect a
deployment without loading a policy. Use `recipe_policy.resolve_test(policy_path,
tier=..., case_id=...)` for the CI job. Only Light Perf needs a case ID. CI applies
cache, metrics and test-weight settings after resolving the deployment.
`recipe_commands.py` builds the test commands and probe payloads.
`recipe_select.py` schedules jobs from the resolved hardware and topology.

## Light Performance Pilot

Light Perf uses full-layer dummy weights by default. Each policy
selects a deployment recipe. A case can reference a named variant or preset
for its workload. Cases share one hardware allocation and checkpoint. The
runner uses the selected recipe's server flags and environment with the
policy's benchmark engine, input shapes and cache mode. `one_batch_server`
uses synthetic `random-ids` prompts.

For speculative decode, `threshold.metric: steady_state_output_throughput`
selects `one_batch_server` and real weights for that case. The resolved
recipe must enable speculative decoding. The runner checks the full snapshot
even when the first case uses dummy weights. The measured window begins
when the last request starts generating and ends when the first request
finishes. Every request must generate the requested number of tokens.

With `baseline_established: false`, the server warms up once and runs three
batches per shape. The summary reports the median steady-state throughput
and that batch's output throughput, mean acceptance length, draft acceptance
rate and window duration. Missing windows or incomplete samples fail the
case. Check the individual JSONL rows before promoting a candidate baseline.
A calibrated speculative decode case runs once per shape and applies its
configured floor.

Prefill cases can set `warmup_per_shape: true` and `samples_per_shape: 3`
to warm each input length once and measure it three times in the same
process. Warmup requests are excluded from the JSONL results. All three
samples must be finite and positive. The median throughput for each length
is the reported value and, after calibration, the value checked against its
floor. During calibration, the job logs these medians as `Light Perf Prefill`
records. Use `prefill_throughput` for `one_batch` and `input_throughput` for
`one_batch_server`.

By default, use the lowest measured throughput for each shape from three reference CI
runs as the baseline. The original reference runs are linked below
([run 1](https://github.com/t-head/sglang-for-sail/actions/runs/45749088627),
[run 2](https://github.com/t-head/sglang-for-sail/actions/runs/45781044140),
[run 3](https://github.com/t-head/sglang-for-sail/actions/runs/45781086154)).
Policies store the original measurements in token/s.
`threshold.min_tokens_per_s` accepts a single baseline for the entire case
or a mapping from every declared `input_len` to its own baseline.
The effective floor is `baseline * (1 - allowed_drop_ratio)`. The current
cases allow a 10% drop. An omitted `allowed_drop_ratio` defaults to zero.

The MiniMax M3 FP8 server decode case checks the full batch of 64 requests
with 4096 input and 1536 output tokens each. In the reference runs, 63 requests
decoded together and one waited. Dividing all output tokens by the time after
the last request received its first token overstated decode throughput.
The policy uses `overall_throughput` (input and output tokens divided by batch
latency) with the median of
[3526.22](https://github.com/t-head/sglang-for-sail/actions/runs/51231255302),
[3548.05](https://github.com/t-head/sglang-for-sail/actions/runs/51231257930)
and [3553.43](https://github.com/t-head/sglang-for-sail/actions/runs/51231258172)
tokens/s. The JSONL still reports decode throughput for diagnosis. This gate
measures end-to-end performance and cannot isolate a decode regression.

For a new deployment without comparable measurements, set
`threshold: {metric: prefill_throughput, baseline_established: false}`
or use the corresponding decode metric. The job checks that all requested
shapes finish and produce finite, positive throughput. The job summary labels
these measurements as baseline collection. It does not assess regression.
After three reference runs on the same recipe and hardware, replace
`baseline_established: false` with the measured `min_tokens_per_s` and the
reviewed `allowed_drop_ratio`. Never reuse a baseline across precision or
tensor parallelism changes.

| `model_filter` | Board | Allocation |
| --- | --- | --- |
| `qwen3.8-27b` (FP8) | 890P | 1 card, TP1 |
| `qwen3.8-27b-810e-bf16` (BF16) | 810E | 2 cards, TP2 |
| `deepseek-v4-flash` | 890P | 4 cards, TP4 |
| `minimax-m3-fp8` | 890P | 8 cards, TP8 |
| `minimax-m3` (MXFP4/FP8) | 890P | 8 cards, TP8 |
| `qwen3.8-flash-next-tp4` | 890P | 4 cards, TP4 |
| `glm-5.3-flash` | 890P | 8 cards, TP8 |
| `glm-5.3` | 890P | 8 cards, TP8 |

On a PR, `run-ci-ppu` schedules all Light Perf policies
alongside Fast Sanity and both unit test suites after approval of the current head.
Light Perf reuses the PR's candidate wheel and must pass the PR PPU check.

To add Light Perf to a manual PR workflow run, open **PR Test (PPU)**,
click **Run workflow**, select the branch, and enable `run_light_perf`.
The job runs all configured Light Perf policies and shares the wheel with the
selected sanity workload. `model_filter` on this workflow applies to sanity.
`run_unit_tests` can be enabled in the same run.

For standalone Light Perf runs, open **Nightly Test (PPU)** and click **Run workflow**.
Select a branch with the Light Perf changes, set `tier` to `light_perf`,
and optionally enter comma-separated `model_filter` values from the table.
A blank filter runs all eight policies. CI builds the candidate wheel
from the approved target revision and schedules the allocation for each policy. Each Pod
uses the offline Hugging Face cache for the model configuration and tokenizer.
The job summary shows case status and measured throughput for each input shape.
Benchmark logs and JSONL measurements are retained in the private results
directory under the `light_perf` tier.

For manual Light Perf and Unit Tests in Nightly, **Use workflow from** selects the
workflow revision. Leave `target_ref` blank to test that revision, or enter
a protected release branch supported by the workflow or its current head SHA. Cross-branch dispatch requires repository write access.
The target revision must already contain the selected tests and their CI
scripts. CI pins the approved SHA for checkout, wheel build, and test execution.
For Light Perf and PPU Unit Tests, build the wheel or supply a wheel artifact
from that SHA.

To dispatch the same workload from the CLI, choose a branch that provides the selected tests.

```bash
gh workflow run nightly-test-ppu.yml --repo t-head/sglang-for-sail \
  --ref sail/v1.0.1 -f tier=light_perf -f model_filter=qwen3.8-27b-810e
```

For a direct run, use the selected board with the allocation shown above and
the candidate SGLang build installed. Create a local assets map pointing to the
BF16 model configuration and tokenizer directory:

```yaml
qwen3.8-27b-bf16: /path/to/local/Qwen3.8-27B
```

Run from the repository root with that map:

```bash
PPU_CI_ARTIFACT_DIR="$PWD/light-perf-artifacts" \
  python3 -B scripts/ci/ppu/recipe_runner.py \
  test/ppu/policy/models/qwen3.8-27b-810e-bf16.yaml light_perf \
  --assets-map /path/to/assets.yaml --queue-s 0
```

The runner writes each case's log and JSONL measurements under `results/`.
It checks each declared shape and applies the policy thresholds where a
baseline is established. See `results/summary.json` for the overall outcome.
If the execution environment sets `RECIPE_PPU_COUNT`, the runner checks it
against the device count resolved for each case.

## Trigger Quick Reference

Use the [CI matrix for the selected revision](../../../test/ppu/README.md) to find the policy slugs available in each tier. `model_filter` accepts comma-separated slugs that declare the requested tier; avoid leaving it blank during routine branch validation because an empty filter schedules every model in that tier and can saturate the shared 8-card PPU pool.

| Scenario | How to trigger | What runs |
| --- | --- | --- |
| Routine PR validation | Post `/tag-and-rerun-ci ppu` or apply `run-ci-ppu` | Dummy-weight Fast Sanity across all single-node `fast_sanity` policies, Light Perf, and the CPU and single-device PPU unit suites (PR Fast has no `model_filter` and stays single-node) |
| Re-run PR CI after push / force-push | Post `/approve-ci` with `run-ci-ppu` present or reapply the label. Refresh nightly and multi-node labels separately. | Approve the new revision for each selected workload |
| Full single-node real-weight PR gate | Apply `run-ci-ppu-nightly` only on the PR (do not add `run-ci`) | Real-weight GSM8K + microbench across all single-node `model_sanity` policies |
| Multi-node coverage for a separate Nightly PR run | Add `run-ci-ppu-multinode` alongside `run-ci-ppu-nightly` (do not add `run-ci`) | Enables serial multi-node (`nnodes >= 2`) real-weight Model Sanity (incremental label skips duplicating already-scheduled single-node matrix) |
| Multi-node Fast Sanity | Once a multi-node policy is enabled, dispatch `pr-test-ppu.yml` or `nightly-test-ppu.yml` (`tier=fast_sanity`) with its `model_filter` | Runs a dummy-weight smoke test for the explicitly selected policy |
| Branch / framework upgrade smoke (no PR) | Dispatch `pr-test-ppu.yml` with `run_model_sanity=true` and `model_filter` | Real-weight GSM8K + microbench on 1–2 sampled `model_sanity` models |
| On-demand Nightly spot check | Dispatch `nightly-test-ppu.yml` with `model_filter` | Real-weight GSM8K + microbench on selected `model_sanity` models (optional wheel reuse) |

Dispatch `pr-test-ppu.yml` on a same-repository maintainer branch to sample 1–2 representative real-weight GSM8K models (for example, 2-card `glm-5.3-flash` and 8-card `deepseek-v4-flash`) without opening a PR:

```bash
gh workflow run pr-test-ppu.yml --repo t-head/sglang-for-sail \
  --ref sail/v1.0.1 -f run_model_sanity=true \
  -f model_filter=glm-5.3-flash,deepseek-v4-flash
```

To run dummy-weight Fast Sanity on a subset of models (including `fast_sanity`-only slugs such as `qwen3.8-27b`), omit `-f run_model_sanity=true`:

```bash
gh workflow run pr-test-ppu.yml --repo t-head/sglang-for-sail \
  --ref sail/v1.0.1 -f model_filter=qwen3.8-27b,deepseek-v4-flash
```

To trigger `nightly-test-ppu.yml` on demand with `model_filter` (optionally reusing a prior wheel build via `skip_wheel_build=true` and `wheel_artifact_run_id=<run_id>`):

```bash
gh workflow run nightly-test-ppu.yml --repo t-head/sglang-for-sail \
  --ref sail/v1.0.1 -f model_filter=glm-5.3-flash,deepseek-v4-flash
```

### Troubleshooting Skipped Reruns & Stale-Label Failures

- **Skipped approval gate.** A failed-job retry can reuse a successful gate with `approved=false`. For routine PPU CI, request fresh approval using the command or label in the table above. For nightly or multi-node tests, refresh the corresponding labels.
- **Why `skipped` runs on non-PPU labels stay `skipped` on rerun**: Label events for unrelated labels (including `run-ci`) are routed to `ignored-label-pr-gate` and skipped. Because a workflow run's event payload is frozen to that triggering label, rerunning a `skipped` run will always skip again.
- **Multiple runs on the same head SHA.** In **Checks**, open the latest **PR Test (PPU)** attempt for the current commit and check `pr-test-ppu-finish`. The default-branch dispatcher names the run `PPU CI for PR #<number>`. Check **Nightly Test (PPU)** separately for Model Sanity. CI approval does not replace any human reviews required by the target branch.

## Provision the cluster runner

Cluster jobs use the T-Head CPU orchestration runner label `k8s-runner-group-cpu-thead`. PR jobs require revision-specific approval before reaching the cluster runner.

For pre-merge validation, dispatch `pr-test-ppu.yml` on a same-repository maintainer branch with `preflight_only=true`. This runs the Linux selftests and the private configuration checks via the direct and reusable workflows. A cross-branch caller can request `tier: cluster_preflight` from the same reusable workflow.

The runner uses the pinned T-Head Cluster Run backend. Each single-node Recipe job requests one `ZW-M890P` (1, 2, 4, or 8 cards) or `OAM-810E` (1, 2, 4, 8, or 16 cards) Pod with the width resolved from its selected policy and Recipe. Multi-node Model Sanity uses 8 cards per M890 node or two 810E nodes with 16 cards each. The worker verifies that its visible card count and resolved Recipe match this allocation. Each existing single-device test job requests one card on its selected board. The CPU runner passes model and dataset paths privately to the worker from its service environment. A task-specific shared configuration can supply the same variables. The workflow pins the configuration digest and verifies access in a CPU-only job before scheduling PPU Pods. Provision the task configuration and output directory for the runner account before starting jobs. Keep the configuration files at mode 0600 and the private directories at mode 0700.

For each multi-node job, Cluster Run selects one ICN rack on 890P (`rack_policy: same`) or one ICN segment on 810E (`segment_policy: same`). The workers must use distinct hosts in that group. If capacity is insufficient, the job waits until capacity is available or the queue times out. Single-node jobs, including single-host PD, have no placement constraint. PD workers still verify RoCE connectivity before startup.

Cluster Run mounts the shared storage roots read-only. The launcher grants write access to the job's private output directory for logs, results and rank synchronization, alongside the existing JIT cache mount for Recipe jobs.

| Setting | Purpose |
| --- | --- |
| `PPU_CI_HF_CACHE_ROOT` | Shared offline Hugging Face cache root containing `hub/` |
| `PPU_CI_GLM53_MODEL_REVISION` | Pinned GLM-5.3 MXFP4 cache snapshot |
| `PPU_CI_DSV4_FLASH_MODEL_REVISION` | Pinned DeepSeek-V4-Flash MXFP4 cache snapshot |
| `PPU_CI_GSM8K_PATH` | Offline EvalScope GSM8K dataset directory |
| `PPU_CI_JIT_ROOT` | Node-local persistent JIT cache root |
| `PPU_CI_K8S_STAGE_ROOT` | Cluster Run's shared source staging directory in the CPU runner view |
| `PPU_CI_PRIVATE_RESULTS_ROOT` | Private results archive root in the CPU runner view. |
| `PPU_CI_K8S_PRIVATE_WORKER_ROOT` | Worker view of the task-scoped private scratch directory (`PPU_CI_K8S_HOST_SCRATCH_ROOT`) |
| `PPU_CI_K8S_RUNTIME_DIGEST` | Optional manifest reference for the designated release runtime tag |
| `PPU_CI_RUNTIME_IMAGE` | Existing single-device test image |
| `PPU_CI_TARGET_MODEL_PATH`, `PPU_CI_EAGLE3_MODEL_PATH`, `PPU_CI_DFLASH_MODEL_PATH`, `PPU_CI_EVAL_CACHE` | Existing single-device assets in the worker view |

The worker keeps `HF_HOME` job-local and points `HF_HUB_CACHE` and `HUGGINGFACE_HUB_CACHE` at the shared cache. Keep the shared `hub/` directory mounted even when a model uses a raw checkpoint.

#### Offline Recipe checkpoints

An explicit HF revision for the selected `hf_model_id` takes precedence. To use a raw checkpoint for an unpinned model, add an optional top-level `checkpoints` object alongside `settings` in the digest-pinned private configuration. Map the exact Recipe variant's `owner/name` to its absolute directory inside the worker. For example, `"checkpoints": {"example/model-int8": "/weights/example/model-int8"}` applies only to that variant. Only the matching path is forwarded. Keep these directories immutable and readable by every selected node. A missing or incomplete mapped checkpoint fails the job.

For an unpinned model without a mapping, the worker reads the offline HF cache's `refs/main`. If the file is missing or its trimmed contents are not a 40-character lowercase hexadecimal commit ID, the worker looks for a raw checkpoint. Names longer than the HF limit of 96 characters use only local checkpoints and cannot have a pinned HF revision.

The worker searches beside `PPU_CI_HF_CACHE_ROOT` under `checkpoints/LLM/<owner>/<name>` or `checkpoints/LLM/<owner>/v<version>/<name>` (for example `v3.8`). Exactly one matching directory must exist. An invalid explicit revision still fails. Once a valid commit ID is selected, a missing or incomplete snapshot also fails. The worker never downloads weights.

Both formats require config and tokenizer metadata. A `kimi_k25` checkpoint may use its complete TikToken files. Real-weight runs also check the weight shards. A local revision records model metadata and the file inventory (including sizes and modification times) in the configuration digest. This avoids hashing large weight contents. Multi-node sanity and PD jobs check this revision across ranks.

Use a runner configured for reviewed public PR revisions with public-safe runner labels, name and workspace metadata. Kubernetes device requests arbitrate card ownership. The CPU runner and worker must share access to the private per-job directory with mode 0700. The launcher captures Cluster Run diagnostics before exposing scheduler and worker results to GitHub. The evidence gate checks the runtime digest reported by Kubernetes and publishes a typed result. JIT caches for a pinned image can be reused across runs.

#### Disaggregated serving benchmarks

Select the deployment with a Model filter in Nightly Test (PPU), using the `e2e_perf` collection and `zhenwu_m890` hardware.

| Model filter | Deployment | Workload |
| --- | --- | --- |
| `deepseek-v4.1-flash-1017` | `1p1d-chat`: one CP4 prefill and one EP4 decode on a single 8-device host | Streaming Chat with a shared prefix, 100K input and 1K output tokens, at concurrency 64, 128, and 256 |

The three-host `1p1d` deployment remains available in the [1017 recipe](../../../test/ppu/recipes/deepseek-ai/DeepSeek-V4.1-Flash-1017.yaml) for manual use and is not selected by `e2e_perf`.

#### PD network preflight

The local collective GID stays separate from Mooncake. Before starting any server, PD workers exchange available RoCE v2 address families, ports and indices on the assigned NICs. A slot number is local to a node. For instance, index 3 may refer to an IPv4-mapped address on one node and an IPv6 address on another.

Each worker tries its best local device group for a common address family. The first choice maximizes the minimum NIC count across workers, then total NIC count, with IPv6 preferred on a tie. Each Prefill worker writes a byte to each Decode worker using Mooncake. Every prefill-to-decode transfer must be verified before model loading. A failed probe retries the other common family if available. Check the `multinode_network` phase and per-rank `runtime.log` for candidates and selected settings. The server uses the verified `MC_GID_INDEX`, `MC_IB_PORT` and device list.

### DeepGEMM snapshots for single-node Fast Sanity and Light Perf

With the shared root unset, the existing single-node Fast Sanity and Light
Perf behavior applies. With a pinned runtime digest, the runner looks under
its private scratch root
in `.deepgemm-seeds-v2/<scope>/<digest>/<board>/<card-count>/<model>/` for Fast Sanity.
For Light Perf the path is
`.deepgemm-seeds-v2/<scope>/light_perf/<digest>/<board>/<card-count>/<model>/<case-id>/`.
The planner takes the case IDs from the model policy. Each prefill and decode
benchmark gets its own private cache and export. After the full job passes,
the runner refreshes each case's snapshot from its own observed keys.
Each worker gets a private copy. DeepGEMM checks each generated kernel key
and compiles missing keys locally.

| Run | Restore from | Publish to on success |
| --- | --- | --- |
| Protected push testing the pushed commit | Pushed branch's `protected/branches/<hash-of-ref>` | Same protected branch scope |
| Approved same-repository PR | Source branch's `dispatch/<hash-of-ref>`, falling back to its target branch's protected scope | Source branch's dispatch scope |
| Fork PR | PR target branch's protected scope | Worker-private cache only |
| Manual dispatch testing its own branch commit | Source branch's dispatch scope. A protected branch may seed it from its own protected scope | Source branch's dispatch scope |

Protected scopes hash the full branch ref, even if releases use the same
runtime digest, board, card count and model. The old unscoped protected seed
has no release attribution and is ignored. The first qualifying push for a
release can record a fresh scoped snapshot. A manual dispatch on an ordinary
branch without a snapshot starts cold because it has no PR target.

Once a source branch publishes, later manual runs and PR updates on that
branch use its snapshot, including a committed empty snapshot. Branch caches
use the approved head repository, ref and commit. Fork PRs cannot publish.

For each publication, the Linux worker uses inotify to observe which restored
kernel binaries the recipe opens across all ranks. It exports the names of
those hits and any new compilations, copying only the new source/binary pairs.
A successful case can retire unused keys even when it compiled nothing. A
verified empty set clears the case. Missing or incomplete usage data, including
an inotify queue overflow, leaves the previous snapshot in place.

After result validation the runner takes the case lock, installs new keys,
atomically replaces `CURRENT`, then removes unreferenced kernel directories.
Readers hold a shared lock while copying. Each running Pod keeps its private
copy. If another publisher retired a needed key during the run, the runner
can recover it from that run's staged copy. Older PRs may recompile retired
keys locally. The policy applies separately to each image, board, card count
and model. It does not remove other image directories.

The default branch also handles GitHub branch deletion events through
`ppu-deepgemm-cleanup.yml`. The cleanup job hashes the
full `refs/heads/...` name and removes only the matching dispatch directory
across all images and models. It skips tags and branches that already exist
again. Branch lookup errors stop cleanup. A branch publisher checks that
the ref still points at its tested commit under the same lifecycle lock, so
a late job cannot recreate a deleted branch's cache. This requires shared
storage supporting cross-runner file locks and atomic rename.

Existing v2 dispatch snapshots are read directly. Cache publication failures
leave the Fast Sanity result intact.

### Operator caches for Recipe jobs

The trusted component on `sail_ci_cd` lives under `scripts/ci/ppu/deepgemm/`.
The release workflow enables DeepGEMM, RTC, Triton, FlashInfer and TileLang
for Fast Sanity, Light Perf, Model Sanity and E2E Perf. Each eligible job
stages worker code from the default branch. The publisher uses a separate
trusted checkout.

#### Shared snapshots

Set the Actions variable `PPU_CI_OPERATOR_CACHE_ROOT` to the absolute path
of the common parent of `deepgemm/`, `rtc/`, `triton/`, `flashinfer/` and
`tilelang/`. Choose a directory under one of the read-only NAS roots in the
[pinned Cluster Run mount policy](https://github.com/t-head/ci-infra/blob/ba98a604774ac1d5c5bcbf69fcb5694fd91f3d51/cluster-run/README.md).
Compute Pods cannot restore snapshots outside those mounts. The workflow
adds writable scratch mounts only. Leave the variable unset to retain the per-branch
DeepGEMM cache. No private Cluster Run settings or configuration digest
changes are required. Actions variables may appear in logs.

The CPU runner only prepares mounts and validates evidence. Compute Pods read
snapshots from the read-only NAS root. They write to separate private
directories under `<operator>/.ci-runs/<run>-<attempt>/<tier>/<board>/<model>/`.
The five siblings are `deepgemm/`, `rtc/`, `triton/`, `flashinfer/` and
`tilelang/`. Each mounts its own scratch at `/recipe-jit/<operator>`.
Ranks and Light Perf cases have distinct worker directories. Paired prefill
and decode cases exchange hard links through a temporary directory on the
same private DeepGEMM mount. Exports stay in their operator's mount until
publication. A trusted publisher Pod has write access to the `v1/`
directory under each enabled operator. A separate cleanup Pod removes this
attempt's scratch for the tier in every selected library, including failed and cancelled cases.

For privileged workers that require host networking, enforce read-only
snapshot access at the storage layer. A read-only bind mount alone cannot
provide that guarantee for privileged containers.

The worker resolves the SDK and board at runtime. Except for SDK-bundled RTC,
each operator also uses its exact installed library version. Prebuilt
snapshots use `<operator>/v1/<sdk>/<library>/<board>/current`, omitting
`<library>` for RTC. FlashInfer adds `images/<digest-hex>/` before `current`
to separate runtime toolchains. An offline FlashInfer seed at the original
path needs matching image and manifest data in `seed.json`. Keep the
relative links and hidden directories intact.
The worker points `TRITON_CACHE_DIR`, `FLASHINFER_WORKSPACE_BASE` and
`TILELANG_CACHE_DIR` at private copies, relocating indexes before launch.
Each operator has its own snapshot history, integrity checks and rollback. A
failed restore disables export for that operator. Successful protected pushes
can populate an empty store and add missing keys.

Scheduled and manual jobs can also publish when the approval gate identifies
the tested SHA as protected. Nested jobs recheck the approved branch and
its pinned commit together. An ordinary branch cannot gain publication
rights by sharing a commit with a protected branch. A protected dispatcher
alone is insufficient.
The gate checks the current protected branch head even on push and rerun.
After a successful evidence download, maintenance selects passing cases and
rechecks that same branch immediately before starting the publisher. A moved
head, lost protection, failed lookup or failed download skips publication
without disabling cleanup.
A stale same-branch rerun or a partial rerun reusing an earlier approval
runs read-only. If the branch lookup fails, an already authorized same-ref
job can still run read-only. Cross-branch jobs still require approval.
PRs, unprotected targets, image-only runs and externally supplied wheels
cannot publish shared keys. The workflow defining the build and maintenance
jobs must run from this repository at the approved commit. The default
branch's Nightly entry points can call that release workflow to build a
fresh wheel. Only a protected `pr-test-ppu.yml` caller at the same commit
can supply its `ppu-build` output directly.

Multi-node workers export to separate rank directories. After the
matrix finishes, the maintenance job selects passing evidence from the
current attempt and publishes only those deltas. Each eligible launch has
a fresh `cache_invocation` ID. The CPU runner attaches it to passing evidence
and verifies it again before upload. The publisher accepts only that launch's
exports. Missing IDs disable publication. Maintenance
uses the default digest-pinned image and trusted code from the release workflow
and default branch. Before requesting shared scratch, each worker launcher
checks that the trusted default image is pinned by digest. An explicit test
image cannot satisfy this check. Without a pinned maintenance image, tests
use Pod-local JIT storage and skip shared restore, publication and cleanup.
The maintenance outcome is separate from the recipe verdict.
See the [shared snapshot guide](https://github.com/t-head/sglang-for-sail/blob/sail_ci_cd/scripts/ci/ppu/deepgemm/README.md)
for storage permissions, runtime version detection, retention and rollback.

### Local structure checks

For local structure checks, install PyYAML and use these commands. Lint and PR Test (PPU) automatically include a coverage summary and upload the full `ppu-recipe-matrix` artifact. The bare `render-matrix --check` command validates rendering in memory. Add `--output <file>` to compare a saved copy. On Linux with `flock`, `git`, `jq` and `huggingface-hub`, also run `bash scripts/ci/ppu/run_selftests.sh`.

```bash
python3 -B scripts/ci/ppu/ppu_recipe.py validate --all --sglang-parser skip
python3 -B scripts/ci/ppu/ppu_recipe.py render-matrix --check
python3 -B -m unittest discover -s scripts/ci/ppu -p 'test_recipe*.py'
```

The release runtime validates these flags again using the installed candidate's `ServerArgs` parser before serving.
