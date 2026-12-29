<!-- Thank you for your contribution! Please follow these guidelines to enhance your pull request. If anything is unclear, submit your PR and reach out to maintainers for assistance. Join our Slack community at https://slack.sglang.io to discuss further. -->

<!-- PR title: [Type] scope: title, or [Type] [Hardware] scope: title, e.g. [Fix] attention: Fix KV cache indexing.
The allowed types and the scope and hardware rules: https://docs.sglang.io/docs/developer_guide/contribution_guide#pull-request-titles -->

## Motivation

<!-- Describe the purpose and goals of this pull request. -->

## Modifications

<!-- Detail the changes made in this pull request. -->

## Accuracy Tests

<!-- If this pull request affects model outputs (e.g., changes to the kernel or model forward code), provide accuracy test results. -->

## Speed Tests and Profiling

<!-- If this pull request impacts inference speed, provide benchmarking and profiling results. -->

## Checklist

- [ ] Format your code according to the [Format code with pre-commit](https://docs.sglang.io/developer_guide/contribution_guide.html#format-code-with-pre-commit).
- [ ] Add unit tests according to the [Run and add unit tests](https://docs.sglang.io/developer_guide/contribution_guide.html#run-and-add-unit-tests).
- [ ] Update documentation according to [Write documentations](https://docs.sglang.io/developer_guide/contribution_guide.html#write-documentations).
- [ ] Provide accuracy and speed benchmark results according to [Test the accuracy](https://docs.sglang.io/developer_guide/contribution_guide.html#test-the-accuracy) and [Benchmark the speed](https://docs.sglang.io/developer_guide/contribution_guide.html#benchmark-the-speed).
- [ ] Follow the SGLang code style [guidance](https://docs.sglang.io/developer_guide/contribution_guide.html#code-style-guidance).

## Review and Merge Process

> [!IMPORTANT]
> **PPU CI in `t-head/sglang-for-sail`**:
>
> - **Trigger PPU CI** by asking a maintainer to apply `run-ci-ppu`. On `release/v1.0.0` and `sail/v1.0.1` this covers all selected Model Sanity cases, including multi-node cases. The bot posts the multi-node allocation on the PR. Open **Select required Model Sanity cases** for the full plan and reasons.
> - **Full Nightly** is a separate request. Use `run-ci-ppu-nightly` and add `run-ci-ppu-multinode` to include multi-node cases.
> - **After each push**, ask a maintainer to remove and reapply the relevant PPU approval labels for the new head. A rerun cannot refresh a stale approval.
> - For every `release/**` and `sail/**` target, check **copilot-review-gate** for unresolved findings from the first three reviewed commits. Later findings are advisory. Standalone `PPU_SANITY_V1` recommendations need no resolution. This check also runs on branches without a PPU executor.
> - After 15 minutes without a Copilot review, an approved push with no open blocking findings proceeds with a service timeout warning. If findings remain, resolve them. The scheduler checks every five minutes and restarts CI while the same push remains approved.
> - **Check results** on the latest approved head under **PR Test (PPU) → `pr-test-ppu-finish`**. On `release/v1.0.0` and `sail/v1.0.1` every selected Model Sanity case must pass. Check separately requested full Nightly runs under **Nightly Test (PPU)**. See the [PPU CI guide](https://github.com/t-head/sglang-for-sail/blob/sail_ci_cd/scripts/ci/ppu/README.md#required-model-sanity-on-pull-requests).

1. Target the appropriate release branch (such as `sail/v1.0.1`, `release/v1.0.0` or `release/v0.5.23`, or `sail_ci_cd` for default-branch CI/dispatcher changes) and mark the PR ready for review. See the [SAIL Contribution Guide](https://github.com/t-head/sglang-for-sail/blob/release/v1.0.0/docs/docs/developer_guide/contribution_guide_for_sail.mdx) for details.
2. Get at least one approving review from [CODEOWNERS](https://github.com/t-head/sglang-for-sail/blob/release/v1.0.0/.github/CODEOWNERS) or maintainers (automated bot review comments do not satisfy required approval).
3. For PPU CI, ask a maintainer to apply `run-ci-ppu` (and remove/re-apply all selected PPU labels after every new push); do **not** add `run-ci` or use upstream `/tag-and-rerun-ci` / `Re-run failed jobs`.
4. After green CI and required approvals, ask a maintainer with Write permission to merge the PR.
