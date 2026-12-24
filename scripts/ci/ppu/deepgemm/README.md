# Shared DeepGEMM snapshots for PPU recipes

Fast Sanity, Light Perf and Nightly (Model Sanity and E2E Perf) can build
a shared cache as they run. Protected pushes and Nightly jobs testing an
approved protected commit populate it. PRs and unverified revisions only
read it. No initial warmup workflow is required.
Leave `PPU_CI_DEEPGEMM_SNAPSHOT_ROOT` unset to keep the per-branch cache.

## Configure the trusted Recipe runner

Set the Actions variable `PPU_CI_DEEPGEMM_SNAPSHOT_ROOT` to the existing
canonical store path. The Nightly workflow enables
`PPU_CI_DEEPGEMM_PODS=true` with the read-only Cluster Run backend.
The CPU job validates the path and prepares mount instructions. It never
opens the snapshot store. The separate CI configuration, staging and
evidence mounts are still needed.

| Role | Writable storage under the configured root |
| --- | --- |
| Compute Pod | `.ci-runs/<run>-<attempt>/<tier>/<board>/<model>` mounted at `/recipe-jit` |
| Publisher Pod | `v1` only |
| Cleanup Pod | `.ci-runs` only |
| CPU runner | None |

Workers read the shared store and keep JIT output private. Worker exports
use `exports/rank-<index>` within the scratch mount, with a case subdirectory
for Light Perf. The publisher and cleaner run trusted code in separate
Pods using the default digest-pinned maintenance image. Neither checks out
the PR head. Use a common storage identity for publishers so each can lock,
hard-link files and prune old revisions. vLLM SAIL can mount the same store
under another path.

## How the cache grows

For a digest-pinned image, the Pod reads the full `Release version` from
`hgcc --version` and `importlib.metadata.version("deep-gemm")`, including
the local build suffix. It combines them with the scheduled `PPU_CI_BOARD`
to resolve `v1/<sdk>/<deepgemm>/<board>/current`. Compatible images can
share on their first run, without first recording an image digest.
The worker verifies file checksums while copying into a fresh writable JIT
directory for each case or rank, including separate prefill and decode cases.
An unavailable mount, unknown version or failed verification results in a
private run without publication. DeepGEMM compiles missing keys locally. A restored
key count measures available kernels, not actual hits.

1. With no `current` pointer, the first eligible writer starts with an empty
   private cache. Its delta includes every kernel compiled by that case.
   An ordinary PR with no snapshot runs privately and leaves the store empty.
2. Each worker remembers the restored keys and builds in its own temporary
   directory. Successful eligible runs export only new keys and both build
   identifiers. The worker checks the versions again before export. A change
   skips export. No new keys means no export and no new revision.
3. After the matrix finishes, the maintenance job checks the source SHA and
   trigger again. A push must test the exact commit on a protected branch.
   Scheduled and manual jobs require the approved protected SHA. A protected
   dispatcher alone is insufficient. External wheels cannot authorize writes.
4. The CPU selects only successful, image-verified records uploaded for this
   attempt, matching the tier, model, board and source in the plan. Light
   Perf also requires a passing result for each selected case. The dedicated
   publisher reads those ranks' exports from the read-only scratch tree. It
   never discovers new publication candidates by scanning worker output.
   A separate cleanup step runs even on failure or cancellation and removes
   only this attempt's tier. Other tiers, reruns and snapshots are preserved.
5. Concurrent producers may compile the same key. Each publisher merges with
   the latest revision under lock. An unreadable active snapshot disables
   export for that run. Publication errors leave the Recipe result unchanged.

## Optional manual publication and rollback

Run from the repository root with Python 3.10+ on a trusted host. Use a writable
mount for the publisher. Point `TRUSTED_JIT_DIR` at the absolute JIT directory
from a completed and independently validated warmup. Never ingest PR artifacts.
The input must contain `cache/kernel.<name>.<32 lowercase hex digits>/` with
`kernel.cu` and exactly one of `kernel.cubin` or `kernel.hgbin`.
For these manual commands only, set `sdk` and `library` to the exact builds
of the source kernels or rollback target.

```bash
umask 022
publisher=(python3 -IB scripts/ci/ppu/deepgemm/publish_deepgemm_snapshot.py
    --root "$PPU_CI_DEEPGEMM_SNAPSHOT_ROOT" --sdk "$sdk"
    --version "$library" --board "$PPU_CI_BOARD")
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
