# PPU CI dispatch

## Required Model Sanity on pull requests

Open **PR Test (PPU) → Select required Model Sanity cases** for the approved
head SHA, policy keys, reasons and hardware demand. Rows group identical
board and node configurations. The PPU total in each row assumes the cases
start together. The execution pools limit parallelism to four 890P jobs, two
810E jobs and one multi-node job. The plan has no case limit.

For PRs targeting `release/v1.0.0` or `sail/v1.0.1`, a maintainer can approve
the latest push with `run-ci-ppu`, `/tag-and-rerun-ci ppu` or `/approve-ci`.
Use `/rerun-failed-ci ppu` to retry failures on that same approved push.
The dispatcher verifies the push and collects the Git delta and review data.
A read-only GitHub-hosted job runs the approved head's selection rules, resolver
and policies together. The merge base supplies comparison data only. There is
no fallback to another branch if the planner is missing. Rebase older PRs onto
a release containing the planner before approving them. E2E discovery also
calls the approved revision's selector. Before running candidate code the
dispatcher independently reads policy tier names and the full Git delta. It
derives the catalog used for late review checks, grants the recipe-only
exception from changed paths, and requires E2E discovery to match the declared
tiers. The dispatcher checks only whether a policy declares `model_sanity`
or `e2e_perf`. Each release defines its tier payloads and can add tiers
without changing the dispatcher.

The branch-local planner keeps every distinct match from
the following rules in priority order.

1. Check affected Model Sanity configurations for deprecated or removed
   environment names. For changes to `environ.py`, read literal aliases and
   keys in `_DEPRECATED_ENVS` and `REMOVED_ENVS` at both the merge base and the
   approved head. This catches policies that still set a deleted alias.
   Registered `Envs.SGLANG_*` fields also mark their legacy `SGL_*` spellings
   as invalid. Only policies using an affected name match this rule.
2. For changes to distributed communication, IPC or pipeline scheduling
   (including `managers/scheduler.py`), include multi-node cases using both
   TP and PP.
3. Include directly changed policies. For a changed recipe, compare each
   policy's resolved Model Sanity configuration against the PR merge base.
   Resolve recipe references to the same repository-relative path Git reports
   before loading the baseline. A change to a single preset selects its consumers. Shared
   arguments, features and variants select all policies whose effective
   settings change. Notes and Light Perf-only presets add no Model Sanity
   rows. If a recipe or preset is new or its baseline cannot be resolved,
   keep the affected policies and report the fallback.
4. For mapped model implementations, prefer one single-node decode case per
   family. Shared modules can select several families. For example,
   `models/deepseek_v2.py` and its shared attention modules cover DeepSeek V4,
   GLM-5 and Kimi K2. The corresponding serving overrides cover GLM-5 and
   Kimi K2. ROCm- and CPU-only attention paths are excluded.

Within each group, ties use sorted keys. See `pr_model_sanity_rules.py` on the tested revision for
the model mapping and tie breaks. The report labels each case **Rules**,
**Copilot** or **Rules + Copilot**.

## Copilot review for release and sail branches

Every ready PR targeting `release/**` or `sail/**` gets a read-only
`copilot-review-gate` check, including stacked PRs, nested branch names
and future releases. The check runs even without PPU approval. Branches
without a trusted PPU executor receive the review check alone. The dispatcher
can only call the explicitly configured executors on `release/v0.5.23`,
`release/v1.0.0` and `sail/v1.0.1`, and each requires a passing review gate.

The first three distinct commits reviewed by Copilot on this PR can block
the check. A clean first review is enough to proceed. A push without a
submitted review consumes no round. Multiple reviews of the same SHA share
the original round, including after a force-push. Dismissing a review removes
its findings without renumbering the rounds.

| PR head | What must clear for the review check to pass |
| --- | --- |
| Rounds 1–3 | Clear all blocking findings and wait for this SHA's review, subject to the approved service-timeout policy below |
| Round 4 onward | Only unresolved findings from rounds 1–3. No wait for a new review |

Open **PR Test (PPU) → copilot-review-gate** for links to blocking threads.
Resolve addressed threads even if the line is outdated. A standalone
`PPU_SANITY_V1=` JSON recommendation does not require resolution. A comment
that also contains a code finding still counts. Human approvals and the
existing per-push PPU authorization are independent of this check.

The isolated request job reads PR metadata without checking out code. For
same-repository PRs it runs on open, push, reopen, retarget and ready for review.
For forks the dispatcher can request a missing review only after a maintainer
approves that head for PPU CI. On a fork without a PPU executor, use native
auto-review or request Copilot in the PR's **Reviewers** menu. The
job stops requesting reviews after three reviewed SHAs. Manual reviews and
GitHub auto-review settings remain available.

The read-only gate polls on a GitHub-hosted runner for up to 15 minutes.
Resolving the last thread during that window lets the run continue without
another push. If the review is missing, request it in **Reviewers → Copilot**.

After 15 minutes, the gate distinguishes two cases.

- **No review for this HEAD and no blocking threads.** The gate revalidates
  the original PPU approval for this push. If still valid, it records a
  Copilot service timeout warning. On title, description or ordinary label
  changes, the gate checks that the same PPU lane, target branch, HEAD and
  push activity ID were approved before and after the wait. These events
  never dispatch PPU CI. On dispatch runs, PPU CI starts immediately and the
  finish check accepts the same missing review for this SHA. A late review can
  still add blocking findings or required cases before CI finishes. The
  timeout consumes no review round. Without a valid approval, the review
  remains required. Failed or incomplete API reads never qualify.
- **Unresolved blocking findings.** PPU stays idle, including when a previous
  revision still has open findings and the latest review is missing.
  **Recover PPU review timeouts** checks every five minutes on the default
  branch. GitHub can delay scheduled runs. Once blocking threads are resolved,
  it restarts the full workflow for that approved push. No second `/approve-ci`
  is needed. Fast Sanity and E2E Performance have separate approvals.

The scheduler uses the `ppu-review-timeout` artifact name to find candidates.
It never downloads artifacts or checks out PR code. It verifies the timeout
step on the latest attempt, rechecks live approval and compares the target,
HEAD and push activity ID. A new push needs fresh approval even if it restores
the same SHA. Removing the label, closing the PR or marking it draft prevents
recovery. The rerun repeats all gates before dispatch.

Automatic recovery requires the marker and a run within GitHub's 30-day
rerun window. Unapproved checks, persistent API errors, cancellations and
test failures require manual attention. Rerun a standalone review check
after clearing its blockers. For a full PPU retry, use `/approve-ci` where
supported or reapply the relevant label. The PPU finish job checks threads
again before reporting success.

To enforce the result at merge time across both branch families, require
`copilot-review-gate` in the matching rulesets. Keep `pr-test-ppu-finish`
where PPU results are required. GitHub's separate rule requiring every conversation to be
resolved would also block advisory threads. The dispatcher does not edit
branch protection. Documentation-only changes still qualify for the PPU test
exemption. Nightly and manual dispatch keep their existing behavior.

### Copilot suggestions for Model Sanity

On `release/v1.0.0` and `sail/v1.0.1`, the target branch documents the inline comment format in
`.github/copilot-instructions.md`. The approved revision selects the cases. The trusted gate checks the review
round and rechecks late advice against the executed matrix at completion.
For rounds 1–3, the planner accepts a single
standalone `PPU_SANITY_V1=` JSON object in a new top-level line comment from
the latest submitted review on this SHA. The keys must be runnable policy
slugs and each reason can contain up to 2,048 characters. A skip or invalid
input leaves all deterministic matches intact. From round 4 onward only
changed-file rules select required cases, even if a review already exists. Review
summaries, replies, stale comments and Gemini observations cannot add cases.
The workflow passes only validated keys and hardware metadata to the runner.

When a PR only changes recipes and optionally model policies or Markdown,
MDX or reStructuredText files, Copilot can corroborate affected cases but cannot
add an unchanged preset back. If runtime code also changes, Copilot can
still suggest complementary coverage.

A new recipe with no runnable Model Sanity policy adds no cases. Adding an
environment variable alone does not trigger every model.

### Execution and merge requirements

- A valid empty plan skips Model Sanity. The workflow never forwards an empty
  filter, which would select the entire catalog.
- A single `run-ci-ppu` approval covers every selected Model Sanity row on
  that push, including multi-node jobs that use privileged host-network Pods.
  The release executor and the finish check both verify this approval.
- When the plan includes multi-node cases, GitHub Actions posts one PR
  comment with the approved SHA, cases, hardware, selection sources and
  a link to the detailed reasons. Later plans update the same comment,
  including when multi-node coverage is no longer needed. The notification
  runs independently of execution and cannot block the required check.
- To request full Nightly coverage on a PR, use `run-ci-ppu-nightly` and
  add `run-ci-ppu-multinode` to include multi-node cases. Scheduled runs
  and manual workflow dispatch keep their existing behavior.
- The **ppu-model-sanity** job reuses the exact PR wheel. The reusable
  workflow checks the three execution matrices against the frozen plan
  before scheduling. A case failure does not cancel its matrix siblings.
- `pr-test-ppu-finish` requires successful execution and checked evidence
  for every selected policy. Planning errors, missing results, failures,
  cancellations and timeouts block merge. Retry failed jobs only while the
  same push remains approved. Before reporting success, the finish job checks
  the latest eligible Copilot recommendation against the executed cases.
  If a same-SHA review in rounds 1–3 adds a missing case, use **Re-run all
  jobs** to plan and execute it. A changed reason or an already covered case
  does not require a restart.
- The plan records the approved branch activity ID and workflow attempt.
  A new push invalidates the previous approval and results even when it
  restores the same SHA. Review and approve the new push, then run the
  complete workflow. The build must be at least as recent as the plan,
  including when no Model Sanity cases were selected.

Deploy both v1 release workflows before enabling this dispatcher. They accept
`pr_model_matrix` and report `execution-result`, `execution-sha`,
`wheel-artifact-id`, `wheel-build-attempt`, `executed-model-matrix` and
`model-sanity-result`.
The dispatcher checks the lane, approved SHA, exact selected matrix and the
GitHub artifact for that run and build attempt. The release workflow verifies
actual execution and evidence, so it can rename jobs, steps and artifacts.
Only v0.5.23 still uses job and step names. Roll back the dispatcher first.

## Nightly dispatch

Run **Nightly Test (PPU)** or **Nightly Dispatch (PPU)** with **Use workflow
from** set to `sail_ci_cd`. Both forms use the same Model Sanity dispatcher.
Set `target_ref` to `release/v0.5.23`, `release/v1.0.0` (default), `sail/v1.0.1`
or the current head SHA of one of these branches. Select the hardware with
`hardware_filter`. Manual requests for different releases use separate queues.
To test the packages already installed in an approved image, use
`skip_wheel_build=true`. Omit it to build and install the target wheels.

```bash
gh workflow run nightly-test-ppu.yml --repo t-head/sglang-for-sail \
  --ref sail_ci_cd -f target_ref=release/v1.0.0 \
  -f model_filter=deepseek-v4-flash -f skip_wheel_build=true \
  -f 'image_ref=ghcr.io/t-head/sglang-sail-nightly:<tag>'
```

Replace `<tag>` with a published tag or use `registry/repository@sha256:<64 lowercase hex digits>`
to pin a build. Workflow inputs are visible to readers. Keep private names and
credentials out of `image_ref`. Leave `image_tag` and `image_digest` blank when
using it. Nightly Test also accepts `wheel_artifact_run_id` with
`skip_wheel_build=true` to install wheels from a previous run. Selecting a
release directly under **Use workflow from** loads that release's own form,
which still accepts only the original tag and digest inputs.

When scheduled runs are enabled, `PPU_NIGHTLY_ACTIVE_REFS` selects a
comma-separated subset of the three branches. By default both hardware
pools run all three branches. Each version and hardware pool gets an independent
run and artifact namespace. The dispatcher uses the event's cron expression
to select one slot, so delays and overlapping runs do not change the target.

| Version | 890P (UTC) | 810E (UTC) |
| --- | --- | --- |
| `release/v0.5.23` | 16:00 | 16:05 |
| `release/v1.0.0` | 16:01 | 16:06 |
| `sail/v1.0.1` | 16:02 | 16:07 |

Set `PPU_NIGHTLY_IMAGE_TAG_V101` to
override the scheduled v1.0.1 image tag. The separate performance schedule
requires `PPU_NIGHTLY_TARGET_REF` to name `release/v1.0.0` or `sail/v1.0.1`.
Other values fail before any performance job can run.

Before passing secrets to either v1.0.1 Nightly job, the default branch
checks that `sail/v1.0.1` is still protected. A requested SHA must still be
its current head. Both jobs test the verified commit. A failed check blocks
the v1.0.1 call without blocking the other releases.

## Runner configuration

For PR tests and PR-triggered Nightly runs, set the repository secrets
`PPU_CI_K8S_RUNTIME_DIGEST_V100` for `release/v1.0.0` and
`PPU_CI_K8S_RUNTIME_DIGEST_V101` for `sail/v1.0.1` to full image references
(`registry/repository@sha256:<64 hex digits>`). The dispatcher passes the
selected value as `PPU_CI_K8S_RUNTIME_DIGEST` to the target workflow.
PRs to `release/v0.5.23` and manual and scheduled Nightly runs keep the
shared default.

Before dispatching a full reference, the planner checks the requested repository
against the Actions secret `PPU_CI_RECIPE_ALLOWED_IMAGE_REPOS`. If that list is
blank, only the repository in `PPU_CI_K8S_RUNTIME_DIGEST` is allowed. Without
either setting the planner rejects full references. `PPU_CI_RECIPE_IMAGE_REPO`
cannot authorize a repository. The release runner independently checks its
effective allowlist and the resolved image ID.

The planner passes the validated public repository as path components.
Each release call joins them with `/`. This avoids a match against an
individual line of a multiline allowlist. A missing job output stops the
call. With no `image_ref`, the original repository setting still applies.

Add `ghcr.io/t-head/sglang-sail-nightly` to the comma-separated allowlist as
an exact repository, without a tag, digest or trailing slash. Include the
default repository and preserve other approved entries. A trailing slash
allows every repository below that prefix. When wrapping the list across
lines, keep the comma between entries.

Pinned runner settings override Actions secrets, even for empty values.
Keep `PPU_CI_RECIPE_IMAGE_REPO` out of the pinned configuration so each run
can select its repository. If the pinned settings omit the allowlist, set
the Actions secret. Otherwise, update the pinned allowlist and its configuration
digest in each consuming workflow. Keep the previous file for active runs.
