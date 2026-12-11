#!/usr/bin/env bash
# Usage in a single-node Actions job: bash .github/scripts/run_with_hccl_diagnostics.sh COMMAND [ARG ...]
set -eu

# Start the workload (and its local Ray workers) with a fresh native log directory.
capture=$(mktemp -d "${RUNNER_TEMP:?}/hccl-${GITHUB_ACTION:-launch}.XXXXXXXX")
export ASCEND_PROCESS_LOG_PATH="$capture/plog"
export ASCEND_SLOG_PRINT_TO_STDOUT=0
mkdir -p "$ASCEND_PROCESS_LOG_PATH"

set +e
"$@" 2>&1 | tee "$capture/console.log"
status=${PIPESTATUS[0]}
set -e
if (( status == 0 )); then
    exit 0
fi

# Collection errors must preserve the workload's exit code.
trap 'exit "$status"' EXIT

signature='ERR02200|HCCL function error|DIST call hccl api failed|\b(EI|EJ)[0-9]{4}\b|\[ERROR\][[:space:]]+HCCL\('
if grep -Eirq "$signature" "$capture"; then
    echo "Command exited with status $status and matched an HCCL error signature."
    # The upload step consumes only retained failures from this job attempt.
    artifacts="$RUNNER_TEMP/hccl-diagnostics-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT-$GITHUB_JOB"
    mkdir -p "$artifacts"
    mv "$capture" "$artifacts/"
    echo "Retained HCCL diagnostics in $artifacts/${capture##*/}"
    if [[ -z $(find "$artifacts/${capture##*/}/plog" -type f -print -quit) ]]; then
        echo "HCCL failure detected, but the worker log directory was empty." | tee -a "$GITHUB_STEP_SUMMARY"
    fi
else
    match_status=$?
    if (( match_status == 1 )); then
        echo "Command exited with status $status without an HCCL error signature."
    else
        echo "Failed to scan $capture for HCCL diagnostics (grep exit status $match_status)." >&2
    fi
    rm -rf -- "$capture"
fi
