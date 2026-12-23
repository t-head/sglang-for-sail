# PPU Nightly dispatch

Run **Nightly Test (PPU)** or **Nightly Dispatch (PPU)** with **Use workflow
from** set to `sail_ci_cd`. Both forms use the same Model Sanity dispatcher.
Set `target_ref` to `release/v0.5.23`, `release/v1.0.0` (default) or the
current head SHA of either branch. Select the hardware with `hardware_filter`.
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

## Runner configuration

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
