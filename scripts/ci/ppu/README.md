# PPU Nightly dispatch

Run **Nightly Dispatch (PPU)** on `sail_ci_cd`. Select `release/v0.5.23`,
`release/v1.0.0` or the current head SHA of either branch as `target_ref`.
To test the packages already installed in an approved image, use
`skip_wheel_build=true`. Omit it to build and install the target wheels.

```bash
gh workflow run nightly-dispatch-ppu.yml --repo t-head/sglang-for-sail \
  --ref sail_ci_cd -f target_ref=release/v1.0.0 \
  -f model_filter=deepseek-v4-flash -f skip_wheel_build=true \
  -f 'image_ref=ghcr.io/t-head/sglang-sail-nightly:<tag>'
```

Replace `<tag>` with a published tag or use `registry/repository@sha256:<64 lowercase hex digits>`
to pin a build. Workflow inputs are visible to readers. Keep private names and
credentials out of `image_ref`. Leave `image_tag` and `image_digest` blank when
using it. Direct calls to the release workflows still take the original tag
and digest inputs.

## Runner configuration

The dispatcher splits the reference into the existing repository, tag and
digest fields. It requires a trusted default (`PPU_CI_K8S_RUNTIME_DIGEST`)
or an allowlist (`PPU_CI_RECIPE_ALLOWED_IMAGE_REPOS`) in Actions secrets.
The release runner enforces the allowlist and checks the resolved image ID.

Add `ghcr.io/t-head/sglang-sail-nightly` to the comma-separated allowlist as
an exact repository, without a tag, digest or trailing slash. Include the
default repository and preserve other approved entries. An empty allowlist
permits only the default repository.

Pinned runner settings override Actions secrets, even for empty values.
Keep `PPU_CI_RECIPE_IMAGE_REPO` out of the pinned configuration so each run
can select its repository. If the pinned settings omit the allowlist, set
the Actions secret. Otherwise, update the pinned allowlist and its configuration
digest in each consuming workflow. Keep the previous file for active runs.
