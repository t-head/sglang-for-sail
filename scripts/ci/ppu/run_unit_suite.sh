#!/usr/bin/env bash
set -euo pipefail

backend=${1:?Expected cpu or ppu}
shard=${2:?Expected shard 0 or 1}
case "$backend" in
    cpu) suite=base-a-test-cpu ;;
    ppu) suite=extra-test-1-gpu-ppu ;;
    *) exit 2 ;;
esac
[[ "$shard" =~ ^[01]$ ]]

export SGLANG_IS_IN_CI=1 PYTHONDONTWRITEBYTECODE=1
log=$(mktemp)
trap 'rm -f -- "$log"' EXIT
status=0
python3 -B test/run_suite.py --hw "$backend" --suite "$suite" \
    --auto-partition-id "$shard" --auto-partition-size 2 --continue-on-error \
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
