# Shared operator snapshots for PPU recipes

Fast Sanity, Light Perf and Nightly (Model Sanity and E2E Perf) can build
a shared cache as they run. Protected pushes and Nightly jobs testing an
approved protected commit populate it. PRs and unverified revisions only
read it. No initial warmup workflow is required.
When the shared root is unset, the existing DeepGEMM branch cache stays active.

## Configure the trusted Recipe runner

Set the Actions variable `PPU_CI_OPERATOR_CACHE_ROOT` to an absolute directory
under a NAS root that the pinned Cluster Run backend already mounts read-only
in compute Pods. Adding writable scratch mounts does not expose the snapshot
store. Check the mount policy of the release's pinned backend revision.
Use the common parent of `deepgemm/`, `rtc/`,
`triton/`, `flashinfer/` and `tilelang/`. The worker, publisher and cleanup
Pods append each operator name once. Existing snapshots stay in place.

The release workflow selects
`PPU_CI_OPERATOR_CACHES=deepgemm,rtc,triton,flashinfer,tilelang` and
`PPU_CI_DEEPGEMM_PODS=true`. Callers that omit the list retain DeepGEMM only.
The existing component path, script entry points and mode variable remain
compatible with release callers. All five operators share one maintenance job.
The CPU job validates the path and prepares mount instructions. It never
opens the snapshot store. The separate CI configuration, staging and
evidence mounts are still needed.

| Role | Writable storage under the operator root |
| --- | --- |
| Compute Pod | `<operator>/.ci-runs/<run>-<attempt>/<tier>/<board>/<model>` mounted at `/recipe-jit/<operator>` for each enabled operator |
| Publisher Pod | The `v1/` subdirectory of each enabled operator only |
| Cleanup Pod | Each enabled `<operator>/.ci-runs` mounted at `/dg-ci-runs/<operator>` |
| CPU runner | None |

Each worker writes its cache and baseline under `worker-<rank>` in each
operator mount. Light Perf appends the case ID to the worker directory.
No operator uses a sibling's scratch. Cleanup removes only the requested
attempt and tier, leaving other jobs and all `v1/` snapshots intact. Worker exports
use `exports/<invocation>/rank-<index>/[<light-perf-case>/]<operator>` within
that mount. The trusted runner generates a fresh invocation ID per eligible
launch and binds it to the checked `recipe.json`. The publisher ignores older
exports, including those left by another launch in the same attempt. A
second worker under the very same ID, rank and case invalidates that slot
before execution, even when the second worker has no new kernels.
The publisher and cleaner run trusted code in separate Pods with the default
digest-pinned maintenance image. Neither checks out
the PR head. Use a common storage identity for publishers so each can lock,
hard-link files and prune old revisions. vLLM SAIL can mount the same store
under another path.

## How the cache grows

In a digest-pinned worker, `hgcc --version` supplies the full SDK release.
The scheduler supplies the board. RTC ships with the SDK. The other four
operators also use the exact installed package version, including the local
build suffix. The worker queries the `deep-gemm`, `triton`, `flashinfer-python`
and `tilelang` distributions.

| Operator | Store under the operator root | Native entry inside the private cache |
| --- | --- | --- |
| DeepGEMM | `deepgemm/v1/<sdk>/<library>/<board>` | `cache/kernel.<name>.<hash>/kernel.cu` and one `kernel.cubin` or `kernel.hgbin` |
| RTC | `rtc/v1/<sdk>/<board>` | `cache/PPU<four digits>/<native filename>.bin` |
| Triton | `triton/v1/<sdk>/<library>/<board>` | `cache/<hash>/` with kernel groups, launchers or tuning data |
| FlashInfer | `flashinfer/v1/<sdk>/<library>/<board>/images/<digest-hex>` | `cache/.cache/flashinfer/<version>/<arch>/{cached_ops,generated}/<module>/` |
| TileLang | `tilelang/v1/<sdk>/<library>/<board>` | `cache/<version>/<platform>/kernels/<hash>/` |

### Import an offline seed

Place the five operator directories directly under the configured root.
The copy must preserve hidden paths and relative symlinks. Each new board
directory contains `current -> snapshots/v000000000001`. The revision holds
`cache/`, `manifest.json` and, for Triton, `links.json`. Optional `seed.json`
records offline provenance. Verify the transfer before making it visible.

FlashInfer additionally uses the pinned image digest to isolate toolchain and
header changes that preserve package versions and file timestamps. The
publisher checks the exported build against the verified runtime image in the
test result. For an existing offline bundle at `<board>/current`, the worker
and first publisher can bootstrap from that revision only when its
`seed.json` matches the operator, SDK, library, board, image digest and
manifest SHA-256. The first publication copies those verified files into
the image-specific namespace along with the delta. The original revision
stays untouched. An unlabelled legacy revision or a different image starts
cold. Each image has its own retention history and rollback pointer.
If a namespace already exists, use the trusted publisher to merge a verified
revision from a separate staging tree. Never overwrite a live pointer or file.

For the three directory caches, the manifest maps each relative directory to
its filenames and SHA-256 checksums. One directory is one key, so counts can
include helper modules and generated sources. Workers verify files before
adjusting paths in their own writable copy.

* Triton uses `TRITON_CACHE_DIR`. Each `links.json` entry maps a relative
  `.cubin` path to its same-directory, same-stem `.hgbin` filename. Both
  names carry the target checksum. Workers rebuild group `child_paths` and
  kernel `cache_dir` fields for the private location.
* FlashInfer appends `.cache/flashinfer` to `FLASHINFER_WORKSPACE_BASE`.
  Each Pod uses the same container path for a given rank, normally
  `/recipe-jit/flashinfer/worker-0/cache`. The backing mount is private
  to each model and attempt. If the directory is occupied, the worker
  creates fresh private scratch instead of sharing it.
  Export, publication and restore preserve the build timestamps required
  by Ninja. Its native checks for changed flags, source and headers stay active.
  For the offline bundle built at `/tmp/axmerged/native/flashinfer`, the Pod
  mounts the 890P case's own FlashInfer scratch subdirectory `offline/` at
  `/tmp/axmerged`. This keeps absolute target names and command hashes stable
  even when FlashInfer regenerates the build graph with resolved paths. Only
  the worker that exclusively creates `native/` uses this path. It moves the
  verified copy back within the same private mount before delta collection.
  When a transfer has changed object timestamps, the worker restores the
  recorded nanoseconds from Ninja v4 dependency records on matching private
  objects only. Neither shared files nor source and header timestamps change.
  If the build path is occupied, the worker uses the normal private workspace and
  rebases the text paths. Ninja may then rebuild. No new snapshot is required.
  Workers export a `cached_ops/<module>` directory only after linking a
  nonempty regular `.so`. Older snapshots can supply verified Ninja inputs
  without reserving an unfinished module's key. The next eligible build can
  publish the complete module in a new revision. Previous revisions and
  complete modules stay intact. Generated sources keep their own keys.
  Existing seed locks and logs are readable. Live locks and transient files
  do not create new keys.
* TileLang uses `TILELANG_CACHE_DIR` and a separate temporary directory.
  The snapshot tools copy the executable, parameters and any sources as
  opaque files. Only import cache data from a trusted build environment.

The worker sets `ALIPPU_CONFIG_PATH` to a private configuration directory
before starting the workload. Its `acompute.cfg` points `RTC_CACHE_PATH`
at the private cache. Other flags, including an explicit RTC disable, stay
intact. The worker leaves the SDK installation untouched. The publisher
requires each RTC filename to start with its reported SDK release.

After restore, the worker creates the chip directories probed by the SDK
before any tensor-parallel process starts. This prevents older SDKs from
falling back to the default cache when simultaneous directory creation
returns `EEXIST`. Empty directories add no keys to the exported delta.

Namespaces are independent of the framework, PR, model and shape.
Only FlashInfer also partitions by image. The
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
   skips export. Triton, FlashInfer and TileLang discard incomplete directory
   keys individually so valid siblings can still publish. A failed workload
   releases its FlashInfer build path without exporting. No new keys means
   no export and no new revision.
3. After the matrix finishes, the maintenance job checks the source SHA and
   trigger again. For pushes, scheduled and manual jobs, the release gate must
   confirm the tested SHA is the current head of a protected branch. Stale
   same-branch reruns and authorized same-ref jobs with an unavailable branch
   lookup remain read-only. The release workflow must run at the approved
   commit and build its own wheel or use the protected PR workflow's build
   for that same commit.
   An artifact ID from the same run alone does not authorize publication.
4. The CPU selects only successful, image-verified records uploaded for this
   attempt, matching the tier, model, board and source in the plan. Light
   Perf also requires a passing result for each selected case. The dedicated
   publisher reads those ranks' exports from the read-only scratch tree. It
   never discovers new publication candidates by scanning worker output.
   A separate cleanup step runs even on failure or cancellation and removes
   only this attempt's tier. It tries every operator before reporting failures.
   Other tiers, reruns and snapshots are preserved.
5. The publisher groups approved deltas by operator, SDK, package version
   and board. Each group builds at most one revision per maintenance job.
   The Pod commits up to two operator libraries concurrently. Stores for the
   same library run in sequence. A failed commit does not cancel the others.
   Cleanup waits for all writers. Publication errors leave the Recipe result
   unchanged.
6. A worker that cannot restore an existing snapshot skips export for that
   library. If no worker exports any keys, the Pod starts no writers. Otherwise
   each writer compares the incoming keys with the latest manifest under lock.
   If another run already published every key, CI reports any conflicts and
   skips the payload hashes, Triton alias walk and snapshot rebuild. It still
   retries deferred cleanup. Restore, rollback, manual publication and any
   commit with new keys retain their full checks.

## Optional manual publication and rollback

Run from the repository root with Python 3.10+ on a trusted host. Use a writable
mount for the publisher. Point `TRUSTED_JIT_DIR` at the absolute JIT directory
from a completed and independently validated warmup. Never ingest PR artifacts.
For DeepGEMM the input must contain `cache/kernel.<name>.<32 lowercase hex digits>/` with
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

# Repeat with operator set to triton, flashinfer or tilelang.
# library is the installed version of the corresponding distribution.
native=(python3 -IB scripts/ci/ppu/deepgemm/publish_operator_snapshot.py
    --operator "$operator" --root "$operator_root/$operator" --sdk "$sdk"
    --version "$library" --board "$PPU_CI_BOARD")
if [[ "$operator" == flashinfer ]]; then
    # Use the exact sha256:<hex> digest of the runtime that built these files.
    native+=(--image "$runtime_image_digest")
fi
"${native[@]}" --publish "$TRUSTED_REVISION_DIR"
"${native[@]}" --rollback v000000000001
```

The filesystem must support exclusive directory creation across nodes, hard links,
relative symlinks and atomic rename within one mount. Under the namespace lock,
the writer re-reads the active revision and adds only missing native keys.
For a complete key it keeps the original files and checksums, even if an
independent compiler invocation produced a different binary. A different
DeepGEMM `kernel.cu` digest, RTC `.bin` digest or native directory manifest
emits a warning naming the skipped key. Other new keys still publish. With
no new keys, the active revision stays unchanged.

The writer hard-links existing files, verifies all retained and new files,
then atomically replaces `current` with a link to `snapshots/vNNNNNNNNNNNN`.
A corrupt retained file still blocks publication. Never edit a published file
in place because the change would affect every revision sharing its inode.

Each successful publish keeps the active revision and the two newest other
published revisions in this namespace. Retention is count-based. It does not
age out individual keys or remove other SDK, library or board directories.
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
