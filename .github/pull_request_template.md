<!-- Thank you for your contribution! Please follow these guidelines to enhance your pull request. If anything is unclear, submit your PR and reach out to maintainers for assistance. Join our Slack community at https://slack.sglang.io to discuss further. -->

<!-- PR title: [Type] scope: title, or [Type] [Hardware] scope: title, e.g. [Fix] attention: Fix KV cache indexing.
Allowed types: Feat, Fix, Refactor, Perf, Doc, Test, CI, Chore, Misc. Documentation PRs use [Doc].
Scope is required. Hardware is optional and uppercase, except Intel, Apple, Huawei, and Ascend.
Use one space between fields and after the colon, with no leading or trailing whitespace. -->

## PR Type

- [ ] Kernel optimization
- [ ] Functionality or accuracy fix
- [ ] New feature
- [ ] Performance optimization of an existing feature
- [ ] Other (describe)

## Motivation

<!-- Describe the purpose and goals of this pull request. -->

## Modifications

<!-- Detail the changes made in this pull request. -->

## Behavior Verification

<!-- For fixes, show the problem before the fix and its resolution afterward.
For new features, show that the feature takes effect when added or enabled,
compared with the baseline or disabled state. -->

## Accuracy Tests

<!-- Every PR must include accuracy self-test results.
For functionality or accuracy fixes, include before-and-after accuracy data.
For new features, provide evidence that accuracy does not regress.
For kernel optimizations, link the accuracy UTs and their register_ppu_ci registration. -->

## Speed Tests and Profiling

<!-- Performance-related PRs must include before-and-after benchmark results.
Kernel optimizations must compare multiple shapes and report model E2E changes.
For performance features, compare the feature disabled and enabled.
Report mean TTFT, mean TPOT, average input throughput per device, and average
output throughput per device, with units and the device count used for normalization. -->

## Reproduction Steps

<!-- Provide steps for both accuracy and performance results, including baseline
and changed revisions, model/dtype, hardware/topology, dependency versions,
dataset or inputs, launch and test commands, required arguments and environment
variables, feature switches, workload sizes, and concurrency. State setup differences.
Use placeholders for machine-specific paths, addresses, hostnames, and local
image names, and remove credentials and sensitive environment details. -->

## Checklist

- [ ] Used the required PR title format and an allowed type.
- [ ] Used the repository's patch-refinement skill and validated the commit message.
- [ ] Kept the PR focused on one change and squashed its commits locally into one commit.
- [ ] Included accuracy self-test results and reproduction steps.
- [ ] Included before-and-after performance results and reproduction steps for performance-related changes.
- [ ] Addressed and resolved all high-priority findings from AI reviews.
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

1. Ping Merge Oncalls to start the process. See the [PR Merge Process](https://github.com/sgl-project/sglang/blob/main/.github/MAINTAINER.md#pull-request-merge-process).
2. Get approvals from [CODEOWNERS](https://github.com/sgl-project/sglang/blob/main/.github/CODEOWNERS) and other reviewers.
3. Trigger CI tests with [comments](https://docs.sglang.io/developer_guide/contribution_guide.html#how-to-trigger-ci-tests) or contact authorized users to do so.
   - Common commands include `/tag-and-rerun-ci`, `/tag-run-ci-label`, `/rerun-failed-ci`
4. After green CI and required approvals, ask Merge Oncalls or people with Write permission to merge the PR.
