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

## Model Recipe Sign-off (required when touching `test/ppu/` or model tests)

- [ ] **Preserved capabilities & intentional `Resolved Command Diff`**: Required serving capabilities (topology/parallelism, quantization/KV dtype, tool-call & reasoning parsers, speculative decoding) are preserved, and every `base -> head` change in CI's `Resolved Command Diff` is intentional.
- [ ] **Behavioral assertion beyond `HTTP 200`**: Verified non-empty generation (`content` or `reasoning_content`), complete SSE `[DONE]` framing, and/or bounded GSM8K accuracy.
- [ ] **Legacy deduplication & verification links**: Updated `replaces_legacy_cases`, ran `ppu_recipe.py validate --all` + `render-matrix --check` (canonical files under `test/ppu/recipes/*.yaml` only), and linked verification evidence.

## Review and Merge Process

> [!IMPORTANT]
> **PPU CI in `t-head/sglang-for-sail`**:
>
> - **Routine PPU CI** requires only `run-ci-ppu`. On `release/v1.0.0`, this also covers every Model Sanity case selected by the dispatcher. The bot comments on the PR if any selected case needs multiple nodes.
> - **Full Nightly** is a separate request. Use `run-ci-ppu-nightly` and add `run-ci-ppu-multinode` to include multi-node cases.
> - **After every push**, ask a maintainer to refresh the requested approvals for the latest commit. Re-running a stale job cannot renew approval.
> - **Check results** under **PR Test (PPU) → pr-test-ppu-finish**. Check separately requested full runs under **Nightly Test (PPU)**. See the [SAIL Contribution Guide](https://github.com/t-head/sglang-for-sail/blob/release/v1.0.0/docs/docs/developer_guide/contribution_guide_for_sail.mdx#run-ppu-ci) and [PPU CI Guide](https://github.com/t-head/sglang-for-sail/blob/release/v1.0.0/scripts/ci/ppu/README.md).

1. Target the release branch (`release/v1.0.0`) and mark the PR ready for review. See the [SAIL Contribution Guide](https://github.com/t-head/sglang-for-sail/blob/release/v1.0.0/docs/docs/developer_guide/contribution_guide_for_sail.mdx) for details.
2. Get at least one approving review from [CODEOWNERS](https://github.com/t-head/sglang-for-sail/blob/release/v1.0.0/.github/CODEOWNERS) or maintainers (automated bot review comments do not satisfy required approval).
3. For PPU CI, ask a maintainer to apply `run-ci-ppu` (and remove/re-apply all selected PPU labels after every new push); do **not** add `run-ci` or use upstream `/tag-and-rerun-ci` / `Re-run failed jobs`.
4. After green CI and required approvals, ask a maintainer with Write permission to merge the PR.
