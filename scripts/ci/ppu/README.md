# SGLang PPU Recipe CI

The release branch owns the SGLang serving recipes, test policies and chip-specific accuracy references (`accuracy_<key>_<chip>.json`) in `test/ppu`. Native SAIL wheels and their Recipe bundle carry the same source revision. The runner verifies the wheel inventory, archive and recipe tree before installation and records the release runtime's manifest digest.

- **Fast Sanity** runs single-node `fast_sanity` policies (all `ZW-M890P` policies plus the `OAM-810E` core subset on routine PRs, expanding touched `OAM-810E` models on recipe/policy changes). The current models start directly with full-layer dummy weights. The model policy controls prefix caching. Both non-streaming and streaming probes must complete.
- **Model Sanity** runs real weights across all runnable `ZW-M890P` and `OAM-810E` policies. It asks the 10 shared questions in `recipe_runner.py` as independent non-streaming requests. At least 6 final answers must match, ignoring case and surrounding formatting. Only text after the last `</think>` counts when reasoning appears inline. Only `stop` responses can earn a point. A `length` response scores zero, and any other or missing finish reason fails the probe. The private `results/chat-probe-response.json` records the score and each response. A separate streaming request must complete. It then runs GSM8K main (1,319 questions), reconciles each scored sample with the reference band (or publishes the measured score with `baseline_established: false` on `OAM-810E` while awaiting a golden), verifies the KV gauge after a cache flush, and runs the native microbench at concurrency 1 and 16. The same-server performance measurements are diagnostic.
- **Four-device communication** runs `extra-test-4-gpu-ppu` before model loading when the Recipe allocation has at least four devices. On v1.0.1 it checks AllGather, AllReduce and ReduceScatter through the SGLang group coordinator.
- **Legacy single-device sanity** runs EAGLE3 and DFlash on both board types when explicitly requested. Each test reports its original result and the runner retains the raw output privately.

For PRs targeting `sail/v1.0.1`, review the latest push before approving PPU CI.

GitHub reads `.github/workflows/slash-command-handler.yml` from the **default branch**. Its **Route release PPU commands** step selects which PR targets use `.github/scripts/ppu-slash-command.cjs`. For other targets, use the manual column.

PPU approval and retries require write access or higher. Put the command on the first line of a new PR comment. Editing a comment does not grant approval.

| Action | PR comment | Manual alternative |
| --- | --- | --- |
| Start Fast Sanity, unit tests, Light Perf and any selected Model Sanity cases | `/tag-and-rerun-ci ppu` | Add `run-ci-ppu` |
| Approve a new push or restart the full suite | `/approve-ci` | Remove and reapply `run-ci-ppu` |
| Retry failed jobs on the same approved revision | `/rerun-failed-ci ppu` | Select **Re-run failed jobs** on the PPU run |

Every push invalidates approval, even if the label remains. A fresh approval replaces an active PPU attempt. PR authors can use `/rerun-failed-ci` for eligible non-PPU failures such as lint. PPU retries still require write access and an approved push. Do not add `run-ci` for PPU tests.

On a routine PR, `run-ci-ppu` approves the exact Model Sanity selection, including multi-node cases. Multi-node jobs use privileged host-network Pods. Review the current push with that access in mind.

For a separate full Nightly run on a PR, use `run-ci-ppu-nightly` and add `run-ci-ppu-multinode` to include multi-node models. Without that second approval, unfiltered Nightly skips multi-node cases and explicit multi-node filters fail in `plan`. Apply the labels in either order and refresh each selected label after every push, including on forks. Nightly dispatch and reusable inputs also allow an exact model filter and reuse of a candidate build with `skip_wheel_build` and `wheel_artifact_run_id`.

For changes in PPU scope, the PR finish check covers infrastructure selftests, the native build, runner preflight, Fast Sanity, unit tests, Light Perf and selected Model Sanity cases. The default branch dispatches the target branch’s reusable workflow, which tests the approved PR head SHA. For the standalone single-device checks, dispatch the workflow in legacy-only mode.

The CLI examples use `sail/v1.0.1` as the workflow branch. Substitute the branch you want to test.

```bash
gh workflow run pr-test-ppu.yml --repo t-head/sglang-for-sail \
  --ref sail/v1.0.1 -f run_legacy_sanity=true
```

The reusable workflow accepts the same boolean input and a candidate `ref`.

## Revision used for tests

PR approval pins a commit. The hosted planner runs that commit's
`pr_model_sanity.py`, `recipe_select.py` and policy resolver together. The PR
merge base supplies comparison data only. By default, PR and Nightly jobs build
the wheel, select the matrix and run the workload from the tested commit.

Manual image-only runs are an exception. Where supported, a blank `target_ref`
with `skip_wheel_build=true`, an explicit image and no wheel artifact runs the
SGLang version installed in the image. The tests come from the selected commit,
but the image's SGLang source SHA is unverified. Build or supply the matching
wheel when validating a serving change.

A scheduled or manual dispatch from the default branch must resolve the same
revision as the reusable release workflow. During rollout, the existing
dispatcher can resolve a newer release head after the workflow is pinned.
Approval fails explicitly on this mismatch. Start a new dispatch to resolve
both references again.

The plan describes the case, checkpoint, allocation, measurement limits and
expected workloads. The trusted workflow checks that the
case matches the requested SHA, tier, model, board and allocation. It checks
metrics against the tested commit's Golden files without importing its scripts
or parsing its Recipe and Policy YAML. Approval, private image settings, job
submission and public evidence validation stay in the trusted workflow.

A PR opened before these entry points were introduced must rebase to include
them. A missing planner fails the run. No other version supplies a fallback.

### What follows the tested commit

Files in `scripts/ci/ppu/` control CPU and PPU test partitioning
(`cpu_unit_shard_count`, `ppu_unit_shard_count`), offline packages
(`ppu_unit_requirements.txt`, `evalscope_version`) and test budgets in minutes
(`job_timeouts.json`). Each tier can set `execution` and, for sanity jobs,
`queue`. A `models` map can override these values by policy key. The cluster
runner enforces the approved resource ceilings. Each release has its own
Nightly concurrency group per hardware pool.

The protected workflow owns cluster admission, image validation and the
private configuration digest. To validate a new private configuration before
merging, an administrator can set the repository variable
`PPU_CI_CONFIG_V101_<HEAD_SHA>` to the exact 64-character digest of a
provisioned configuration. Replace `<HEAD_SHA>` with the full PR commit ID.
Start a new PR run and remove the variable after testing. Both the PR
preflight and the nested Nightly executor use this pin. New commits, pushes
and scheduled runs use the release default unless separately authorized.
The PR cannot supply a private path, grant itself access, or disable checksum
verification.

## Model Sanity execution interface for approved PRs

The default-branch dispatcher can pass `pr_model_matrix` to the reusable
`pr-test-ppu.yml` workflow. Omitting the input or passing an empty JSON
array (including `[ ]`) skips Model Sanity and leaves `model-sanity-result`
empty. Invalid JSON and non-array values fail validation. For requested
cases the output is `success`, `failure` or `cancelled`, even if planning
ends before the nested summary runs. A nonempty array lists exact allocations.

```json
[{"model":"deepseek-v4-flash-tp8","board":"ZW-M890P","nnodes":1,"ppu_count":8}]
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

The dispatcher verifies `execution-result`, `execution-sha`, `wheel-artifact-id`,
`wheel-build-attempt` and `executed-model-matrix` from the protected release.
It checks the artifact ID against the Actions run. Renaming display labels
does not change this interface. A preflight or a deduplicated skip cannot
attest to execution.

## Registered Unit Tests

In GitHub Actions, open **Nightly Test (PPU)**, click **Run workflow**,
select the workflow branch, and set `tier` to `cpu_unit_test` or
`ppu_unit_test`. By default, the CPU suite starts 16 shards on hosted Linux runners.
PPU CI starts four single-card shards on each board. Both boards use
`extra-test-1-gpu-ppu`. In a test file's `register_ppu_ci` call, use a single
`est_time` in seconds when the boards share an estimate, or a mapping such as
`est_time={"sm89": 114, "sm80": 443}` when their timings differ. The worker
uses `sm89` on 890P and `sm80` on 810E for partitioning and logs the selected
estimate for each file.
Tests with chip requirements use their existing device checks to skip unsupported cases.
Set `hardware_filter` to `zhenwu_810e` or `zhenwu_m890` to select one board
on manual runs. Raw logs are kept in the private results archive under
`unit_test`. Select the branch that contains the tests you want to run.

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

## Light Performance Pilot

Light Perf runs prefill and decode with full-layer dummy weights. Each policy
selects a serving recipe variant and optionally a serving preset. It also
declares the benchmark engine, input shapes, and minimum throughput. The
optional `benchmark` blocks apply only to Light Perf. The tier block can
disable recipe features, set the benchmark topology, and add or remove flags.
Each case can then add or remove flags for its own workload. Cases retain their original `one_batch` or
`one_batch_server` engine. The server benchmark uses synthetic `random-ids`
prompts. By default, each shape uses the lowest throughput measured in the
three reference CI runs as its baseline
([run 1](https://github.com/t-head/sglang-for-sail/actions/runs/45749088627),
[run 2](https://github.com/t-head/sglang-for-sail/actions/runs/45781044140),
[run 3](https://github.com/t-head/sglang-for-sail/actions/runs/45781086154)).
GLM-5.3 prefill uses `warmup_per_shape: true` and `samples_per_shape: 3`.
For each input length, `one_batch` runs one unscored warmup followed by three
measurements in the same process. The gate compares the median throughput
with the corresponding warmed [reference median](https://github.com/t-head/sglang-for-sail/actions/runs/51487788773).
The private JSONL retains all measured samples. Missing, extra or invalid
samples fail the case. Other cases keep the single initial warmup and one
measurement per shape.

Policies store the original measurements in token/s.
`threshold.min_tokens_per_s` accepts a single baseline for the entire case
or a mapping from every declared `input_len` to its own baseline.
The effective floor is `baseline * (1 - allowed_drop_ratio)`. The current
cases allow a 10% drop. An omitted `allowed_drop_ratio` defaults to zero.

| `model_filter` | Board | Allocation |
| --- | --- | --- |
| `qwen3.8-27b` | 890P | 2 cards, TP2 |
| `qwen3.8-27b-810e` | 810E | 1 card, TP1 |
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
The job runs all eight Light Perf policies and shares the wheel with the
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

For manual Nightly runs, **Use workflow from** selects both the workflow and
the code under test. Leave `target_ref` blank, or specify the same branch name
or exact commit SHA. CI rejects a different revision. To test another branch,
select it in **Use workflow from**. CI uses the approved SHA for checkout,
wheel build and test execution.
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
qwen3.8-27b: /path/to/local/Qwen3.8-27B
```

Run from the repository root with that map:

```bash
PPU_CI_ARTIFACT_DIR="$PWD/light-perf-artifacts" \
  python3 -B scripts/ci/ppu/recipe_runner.py \
  test/ppu/policy/models/qwen3.8-27b-810e.yaml light_perf \
  --assets-map /path/to/assets.yaml --queue-s 0
```

The runner writes each case's log and JSONL measurements under `results/`.
It checks that every declared shape produced a result and that each result
meets the policy threshold. See `results/summary.json` for the overall outcome.
If the execution environment sets `RECIPE_PPU_COUNT`, the runner checks it
against the device count resolved for each case.

## Trigger Quick Reference

Check [`test/ppu/README.md`](../../../test/ppu/README.md) for the exact policy slugs available in each tier. `model_filter` accepts comma-separated slugs that declare the requested tier; avoid leaving it blank during routine branch validation because an empty filter schedules every model in that tier and can saturate the shared 8-card PPU pool.

| Scenario | How to trigger | What runs |
| --- | --- | --- |
| Routine PR validation | Post `/tag-and-rerun-ci ppu` or apply `run-ci-ppu` | Dummy-weight Fast Sanity across all single-node `fast_sanity` policies, Light Perf, and the CPU and single-device PPU unit suites (PR Fast has no `model_filter` and stays single-node) |
| Re-run PR CI after push / force-push | Post `/approve-ci` with `run-ci-ppu` present or reapply the label. Refresh nightly and multi-node labels separately. | Approve the new revision for each selected workload |
| Full single-node real-weight PR gate | Apply `run-ci-ppu-nightly` only on the PR (do not add `run-ci`) | Real-weight GSM8K + microbench across all single-node `model_sanity` policies |
| Multi-node coverage for a separate Nightly PR run | Add `run-ci-ppu-multinode` alongside `run-ci-ppu-nightly` (do not add `run-ci`) | Enables serial multi-node (`nnodes >= 2`) real-weight Model Sanity (incremental label skips duplicating already-scheduled single-node matrix) |
| Multi-node flagship dummy smoke (Fast Sanity) | Dispatch `pr-test-ppu.yml` or `nightly-test-ppu.yml` (`tier=fast_sanity`) with `model_filter=qwen3.8-2.4t-mxfp4` | Dummy-weight 2x8 Fast Sanity on the explicitly requested multi-node flagship |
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

The runner uses the pinned T-Head Cluster Run backend. Each Recipe job requests one `ZW-M890P` (2, 4, or 8 cards) or `OAM-810E` (1, 4, 8, or 16 cards) Pod with the width resolved from its selected policy and Recipe. The worker verifies that its visible card count and resolved Recipe match this allocation. Each existing single-device test job requests one card on its selected board. The CPU runner passes model and dataset paths privately to the worker from its service environment. A task-specific shared configuration can supply the same variables. The workflow pins the configuration digest and verifies access in a CPU-only job before scheduling PPU Pods. Provision the task configuration and output directory for the runner account before starting jobs. Keep the configuration files at mode 0600 and the private directories at mode 0700.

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

The worker keeps `HF_HOME` job-local and points `HF_HUB_CACHE` and `HUGGINGFACE_HUB_CACHE` at the shared cache. The Recipe's `hf_model_id` resolves the checkpoint offline before server launch. Models without an explicit runner pin use the cache's local `refs/main`; the worker resolves it once to a concrete snapshot and includes that revision in the configuration digest. The Pod must see the cache and the targets of its snapshot links. Besides standard `tokenizer.json` snapshots, `kimi_k25` checkpoints can use their complete TikToken files.

Use a runner configured for reviewed public PR revisions with public-safe runner labels, name and workspace metadata. Kubernetes device requests arbitrate card ownership. The CPU runner and worker must share access to the private per-job directory with mode 0700. The launcher captures Cluster Run diagnostics before exposing scheduler and worker results to GitHub. The evidence gate checks the runtime digest reported by Kubernetes and publishes a typed result. JIT caches for a pinned image can be reused across runs.

### DeepGEMM snapshots for single-node Fast Sanity and Light Perf

DeepGEMM workers use `scripts/ci/ppu/deepgemm/` from the tested commit.
Only the trusted runner can restore shared snapshots and publish new ones
after validating the results.
Release workflow triggers accept `release/**`; protected
pushes publish only for their own ref.

With a pinned runtime digest, the runner looks under its private scratch root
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

### Local structure checks

For local structure checks, install PyYAML and use these commands. `test/ppu/README.md` is generated from the recipes and policies by `render-matrix` and checked in `test_recipe_ci.py`. On Linux with `flock`, `git`, `jq` and `huggingface-hub`, also run `bash scripts/ci/ppu/run_selftests.sh`.

```bash
python3 -B scripts/ci/ppu/ppu_recipe.py validate --all --sglang-parser skip
python3 -B scripts/ci/ppu/ppu_recipe.py render-matrix --check
python3 -B -m unittest discover -s scripts/ci/ppu -p 'test_recipe*.py'
python3 -B scripts/ci/ppu/deepgemm/test_recipe_deepgemm_cache.py
```

The release runtime validates these flags again using the installed candidate's `ServerArgs` parser before serving.
