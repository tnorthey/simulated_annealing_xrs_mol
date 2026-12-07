#!/usr/bin/env bash
# Stand-in for PYTHON in run_cpu_parallel.sh. A run.py call gets a log of its own under
# WORKER_LOG_DIR, so that parallel CPU workers do not interleave their phase lines (needed
# by check_stall_signature.py). Any other call (the pool-selection and averaging helpers,
# whose stdout the runner reads) runs python3 unchanged.
set -euo pipefail
if [[ "${1:-}" != "run.py" ]]; then
    exec "${PYTHON_REAL:-python3}" "$@"
fi
: "${WORKER_LOG_DIR:?set WORKER_LOG_DIR}"
mkdir -p "$WORKER_LOG_DIR"
log="$WORKER_LOG_DIR/worker_$(date +%Y%m%d_%H%M%S_%N)_$$.log"
exec "${PYTHON_REAL:-python3}" "$@" > "$log" 2>&1
