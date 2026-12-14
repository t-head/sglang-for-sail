#!/usr/bin/env bash
set -euo pipefail

backend=${1:?Expected cpu or ppu}
shard=${2:?Expected a zero-based shard ID}
case "$backend" in
    cpu)
        suite=base-a-test-cpu
        # Older workflows call this script without a count and schedule ten shards.
        shard_count=${4:-10}
        [[ "$shard_count" =~ ^[1-9][0-9]{0,2}$ ]] || exit 2
        ;;
    ppu)
        suite=extra-test-1-gpu-ppu
        shard_count=${4:-$(<"$(dirname -- "$0")/ppu_unit_shard_count")}
        [[ "$shard_count" == 2 || "$shard_count" == 4 ]] || exit 2
        ;;
    *) exit 2 ;;
esac
if [[ ! "$shard" =~ ^(0|[1-9][0-9]{0,2})$ ]] || (( shard >= shard_count )); then
    printf 'Invalid %s shard ID %s (expected 0–%s)\n' "$backend" "$shard" "$((shard_count - 1))" >&2
    exit 2
fi

export SGLANG_IS_IN_CI=1 PYTHONDONTWRITEBYTECODE=1
partition_args=(--auto-partition-id "$shard" --auto-partition-size "$shard_count")
case "$backend:${PPU_CI_BOARD:-}" in
    ppu:OAM-810E) partition_args+=(--partition-model-file scripts/ci/ppu/unit_test_estimates_810e.json) ;;
    ppu:ZW-M890P) partition_args+=(--partition-model-file scripts/ci/ppu/unit_test_estimates_890p.json) ;;
esac
log=$(mktemp)
trap 'rm -f -- "$log"' EXIT
status=0
python3 -B test/run_suite.py --hw "$backend" --suite "$suite" \
    "${partition_args[@]}" --continue-on-error \
    2>&1 | tee "$log" || status=$?
# The suite runner can succeed when a shard selects no files.
if (( status == 0 )); then
    grep -q '^Test Summary: \([1-9][0-9]*\)/\1 passed$' "$log" || status=$?
fi
summary=${3:-}
if [[ "$backend" == cpu ]]; then
    summary=${summary:-${GITHUB_STEP_SUMMARY:-}}
fi
if [[ -n "$summary" ]]; then
    python3 -I -B scripts/ci/ppu/unit_test_summary.py "$backend" "$log" "$status" "$summary"
fi
exit "$status"
