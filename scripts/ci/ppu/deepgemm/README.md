# Shared DeepGEMM snapshots for PPU recipes

Fast Sanity, Light Perf and Nightly (Model Sanity and E2E Perf) can build
a shared cache as they run. Protected pushes and Nightly jobs testing an
approved protected commit populate it. PRs and unverified revisions only
read it. No initial warmup workflow is required.
Leave `PPU_CI_DEEPGEMM_SNAPSHOT_ROOT` unset to keep the per-branch cache.

## Configure the trusted Recipe runner

Set these variables on the trusted Recipe runner for the pinned worker image.

| Variable | Value |
| --- | --- |
| `PPU_CI_DEEPGEMM_SNAPSHOT_ROOT` | Existing absolute, canonical mount of the snapshot store |
| `PPU_CI_DEEPGEMM_SDK` | Complete `Release version` value from `hgcc --version` inside that image |
| `PPU_CI_DEEPGEMM_VERSION` | Complete `importlib.metadata.version("deep-gemm")`, including the local build suffix |

The runner already supplies `PPU_CI_BOARD`. Update the build values with the image.
Use the same underlying store for vLLM SAIL and SGLang, even if the mount paths
differ. Give the trusted runner finalizing protected pushes write access.
Use a common storage identity for all publishers so each can acquire the lock,
hard-link files and prune old revisions. PR jobs need only read access and
worker Pods need no direct access to the store. Digests detect corruption
but cannot authenticate an untrusted writer.

## How the cache grows

The runner resolves `v1/<sdk>/<deepgemm>/<board>/current`, verifies each file
against the manifest and stages a copy once per eligible job.
Each case gets its own writable copy, including separate prefill and decode cases.
DeepGEMM looks up its native keys and compiles missing kernels locally. A restored
key count measures available kernels, not actual hits.

1. With no `current` pointer, the first eligible writer starts with an empty
   private cache. Its delta includes every kernel compiled by that case.
   An ordinary PR with no snapshot runs privately and leaves the store empty.
2. Later protected pushes export only keys absent from the staged snapshot.
   Before exporting any files the worker checks the installed SDK and
   DeepGEMM builds against the runner settings. A mismatch skips export.
   No new keys means no export and no new revision.
3. The trusted runner rechecks the source and destination at finalize. A
   push must test the exact commit on the protected branch. For scheduled
   and manual jobs, the release workflow passes the approval gate's
   `PPU_CI_DEEPGEMM_PROTECTED_SHA`. It must equal the tested SHA. The
   dispatcher's own protected status alone cannot authorize a release build.
   Workflows without this approval output remain read-only for these events.
4. Each successful job publishes after result validation. Light Perf requires
   a passing result for the individual case. Multi-node Model Sanity, E2E Perf
   and Fast Sanity collect each rank's private delta separately after the
   job succeeds. Other jobs in the matrix can still be running.
5. Concurrent producers may compile the same key. Each publisher merges with
   the latest revision under lock. An unreadable active snapshot disables
   export for that run. Publication errors leave the Recipe result unchanged.

## Optional manual publication and rollback

Run from the repository root with Python 3.10+ on a trusted host. Use a writable
mount for the publisher. Point `TRUSTED_JIT_DIR` at the absolute JIT directory
from a completed and independently validated warmup. Never ingest PR artifacts.
The input must contain `cache/kernel.<name>.<32 lowercase hex digits>/` with
`kernel.cu` and exactly one of `kernel.cubin` or `kernel.hgbin`.

```bash
umask 022
publisher=(python3 -IB scripts/ci/ppu/deepgemm/publish_deepgemm_snapshot.py
    --root "$PPU_CI_DEEPGEMM_SNAPSHOT_ROOT" --sdk "$PPU_CI_DEEPGEMM_SDK"
    --version "$PPU_CI_DEEPGEMM_VERSION" --board "$PPU_CI_BOARD")
"${publisher[@]}" --publish "$TRUSTED_JIT_DIR"
# To roll back, select an existing revision printed by a previous publish.
"${publisher[@]}" --rollback v000000000001
```

The filesystem must support exclusive directory creation across nodes, hard links,
relative symlinks and atomic rename within one mount. Under the namespace lock,
the writer re-reads the active revision and adds only missing native keys.
For an existing key it keeps the original files and checksums, even if an
independent compiler invocation produced a different binary. A different
`kernel.cu` digest emits a warning naming the skipped key. Other new keys
still publish. With no new keys, the active revision stays unchanged.

The writer hard-links existing files, verifies all retained and new files,
then atomically replaces `current` with a link to `snapshots/vNNNNNNNNNNNN`.
A corrupt retained file still blocks publication. Never edit a published file
in place because the change would affect every revision sharing its inode.

Each successful publish keeps the active revision and the two newest other
published revisions in this namespace. Retention is count-based. It does not
age out individual keys or remove other SDK, DeepGEMM or board directories.
Rollback verifies the target before switching. A subsequent publish extends
that selected revision. Duplicate publications also retry deferred cleanup.

The atomic switch is the commit point. Under the lock, a writer reclaims
unfinished `.building` directories and checks revisions marked `.pending` against
`current`. An unselected candidate cannot displace a committed revision. Expired
revisions move to `.expired` before deletion. If deletion fails, the new revision
stays active and cleanup retries at the next publication.

Readers retry once on a filesystem error during copying, so
they need no write access for leases. If a publisher dies, verify that no writer
is active before removing its stale `.publishing` directory. Writers time out
after 60 seconds and never steal a lock.
