# Shared operator snapshots for PPU recipes

Fast Sanity, Light Perf and Nightly (Model Sanity and E2E Perf) can build
a shared cache as they run. Protected pushes and Nightly jobs testing an
approved protected commit populate it. PRs and unverified revisions only
read it. No initial warmup workflow is required.
With both snapshot roots unset, the existing DeepGEMM branch cache stays active.

## Configure the trusted Recipe runner

Set the Actions variable `PPU_CI_OPERATOR_CACHE_ROOT` to an absolute directory
on the read-only NAS mount. The existing `PPU_CI_DEEPGEMM_SNAPSHOT_ROOT` is
also supported. If only that variable is set, its final component must be
`deepgemm` and its parent becomes the operator root. The generic root takes
precedence. No migration of existing DeepGEMM snapshots is necessary.

The release workflow selects `PPU_CI_OPERATOR_CACHES=deepgemm,rtc` and
`PPU_CI_DEEPGEMM_PODS=true`. Callers that omit the list retain DeepGEMM only.
The existing component path, script entry points and mode variable remain
compatible with release callers. The two operators share one maintenance job.
The CPU job validates the path and prepares mount instructions. It never
opens the snapshot store. The separate CI configuration, staging and
evidence mounts are still needed.

| Role | Writable storage under the operator root |
| --- | --- |
| Compute Pod | `deepgemm/.ci-runs/<run>-<attempt>/<tier>/<board>/<model>` mounted at `/recipe-jit` |
| Publisher Pod | `deepgemm/v1` and `rtc/v1` only |
| Cleanup Pod | `deepgemm/.ci-runs` only |
| CPU runner | None |

Workers read the shared store and keep JIT output private. Worker exports
use `exports/rank-<index>/[<light-perf-case>/]<operator>` within that mount. The publisher and cleaner run trusted code in separate
Pods using the default digest-pinned maintenance image. Neither checks out
the PR head. Use a common storage identity for publishers so each can lock,
hard-link files and prune old revisions. vLLM SAIL can mount the same store
under another path.

## How the cache grows

In a digest-pinned worker, `hgcc --version` supplies the full SDK release.
The scheduler supplies the board. DeepGEMM also uses the exact `deep-gemm`
package version including any local build suffix. RTC ships with the SDK.
Each adapter defines its compatibility fields, native keys and allowed files.

| Operator | Store under the operator root | Native entry inside the private cache |
| --- | --- | --- |
| DeepGEMM | `deepgemm/v1/<sdk>/<library>/<board>` | `cache/kernel.<name>.<hash>/kernel.cu` and one `kernel.cubin` or `kernel.hgbin` |
| RTC | `rtc/v1/<sdk>/<board>` | `cache/PPU<four digits>/<native filename>.bin` |

The worker sets `ALIPPU_CONFIG_PATH` to a private configuration directory
before starting the workload. Its `acompute.cfg` points `RTC_CACHE_PATH`
at the private cache. Other flags, including an explicit RTC disable, stay
intact. The worker leaves the SDK installation untouched. The publisher
requires each RTC filename to start with its reported SDK release.

After restore, the worker creates the chip directories probed by the SDK
before any tensor-parallel process starts. This prevents older SDKs from
falling back to the default cache when simultaneous directory creation
returns `EEXIST`. Empty directories add no keys to the exported delta.

There is no framework, image, PR, model or shape in the namespace. The
operator library decides which restored artifacts it can actually use.
The full RTC filename and chip directory form one key. One shape need not
correspond to one key. Each store has its own lock, current revision,
checksums and retention history. Failure to identify or restore one operator
disables export for that operator only. A missing `current` is a cold start.
Each rank and each Light Perf case has a fresh private directory.
`restored_keys` counts verified copies. To measure actual hits, trace file
reads in a fresh process and check for recompilation and new files.

1. With no `current` pointer, the first eligible writer starts with an empty
   private cache. Its delta includes every kernel compiled by that case.
   An ordinary PR with no snapshot runs privately and leaves the store empty.
2. Each worker remembers the restored keys and builds in its own temporary
   directory. Successful eligible runs export only new keys and the operator’s
   build identifiers. The worker checks the versions again before export. A change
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
of the source kernels or rollback target and `operator_root` to their common parent.

```bash
umask 022
publisher=(python3 -IB scripts/ci/ppu/deepgemm/publish_operator_snapshot.py
    --operator deepgemm --root "$operator_root/deepgemm" --sdk "$sdk"
    --version "$library" --board "$PPU_CI_BOARD")
"${publisher[@]}" --publish "$TRUSTED_JIT_DIR"
# To roll back, select an existing revision printed by a previous publish.
"${publisher[@]}" --rollback v000000000001

# RTC input contains cache/PPUdddd/*.bin and needs no library version.
rtc=(python3 -IB scripts/ci/ppu/deepgemm/publish_operator_snapshot.py
    --operator rtc --root "$operator_root/rtc" --sdk "$sdk" --board "$PPU_CI_BOARD")
"${rtc[@]}" --publish "$TRUSTED_RTC_DIR"
"${rtc[@]}" --rollback v000000000001
```

The filesystem must support exclusive directory creation across nodes, hard links,
relative symlinks and atomic rename within one mount. Under the namespace lock,
the writer re-reads the active revision and adds only missing native keys.
For an existing key it keeps the original files and checksums, even if an
independent compiler invocation produced a different binary. A different
DeepGEMM `kernel.cu` digest or RTC `.bin` digest emits a warning naming
the skipped key. Other new keys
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
