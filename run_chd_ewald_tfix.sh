#!/usr/bin/env bash
# Corrected-torsion re-run of the oriented Ewald-sphere CHD fit (paper: "Oriented
# Ewald-sphere", fig:3d_ewald_rmsd_dsignal_plot and tab:ewald_median_rmsd_c1c6_dihedral).
# CPU workers via run_chd_ewald.sh and input_chd_ewald.toml: traj094 frame 20 target,
# q_max 8 (81 q x 21 theta x 21 phi), start xyz/start.xyz, C1-C6 bond prior removed.
#
# Each SCHEDULE entry "PHI:start" or "PHI:topM" runs N_WORKERS workers at that Phi, from
# STARTING_XYZ or each drawn uniformly from the M lowest-chi^2 structures already in
# RESULTS_DIR. The default SCHEDULE is the one run_chd_ewald_loop.sh ran on 29 Oct 2026.
#
# Usage: ./run_chd_ewald_tfix.sh [RESULTS_DIR]
#   default RESULTS_DIR results_chd_ewald_traj_094_frame20_qmax8_tfix; it must not exist.
# Environment: N_WORKERS (12), SCHEDULE (see below), PYTHON_REAL (python3).
# Writes RESULTS_DIR/provenance/<time>/ (config, git state, code snapshot, run_info.txt),
# RESULTS_DIR/worker_logs/ (one log per run.py call) and RESULTS_DIR/run.log.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
RESULTS_DIR="${1:-results_chd_ewald_traj_094_frame20_qmax8_tfix}"
N_WORKERS="${N_WORKERS:-12}"
DEFAULT_SCHEDULE="0.5:start 0.45:top12 0.4:top12 0.35:top12 0.3:top12 0.25:top12 0.2:top12 \
0.15:top12 0.1:top12 0.05:top12 0:top12 0.5:start 0:top12 0:top12 0:top12 0:top12"
SCHEDULE="${SCHEDULE:-$DEFAULT_SCHEDULE}"
if [[ -e "$RESULTS_DIR" ]]; then
    echo "ERROR: $RESULTS_DIR exists; choose a new results directory" >&2
    exit 1
fi
mkdir -p "$RESULTS_DIR"
exec > >(tee -a "$RESULTS_DIR/run.log") 2>&1

PROV_DIR="${RESULTS_DIR}/provenance/$(date '+%Y%m%d_%H%M%S')"
mkdir -p "$PROV_DIR"
cp input_chd_ewald.toml "$PROV_DIR/"
{
    echo "command: $0 $*"
    echo "started: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "host: $(hostname)"
    echo "python: $(command -v "${PYTHON_REAL:-python3}") ($("${PYTHON_REAL:-python3}" --version 2>&1))"
    echo "RESULTS_DIR=$RESULTS_DIR"
    echo "N_WORKERS=$N_WORKERS"
    echo "SCHEDULE=$SCHEDULE"
    echo "runner: run_chd_ewald.sh TRAJ=094 FRAME=20 QMAX=8 (config input_chd_ewald.toml)"
    echo "rng: SA moves and pool draws are not seeded (independent replicate)"
} > "$PROV_DIR/run_info.txt"
git rev-parse HEAD > "$PROV_DIR/git_head.txt" 2>&1 || true
git status --short > "$PROV_DIR/git_status.txt" 2>&1 || true
git diff > "$PROV_DIR/git_diff.patch" 2>&1 || true
tar czf "$PROV_DIR/code_snapshot.tar.gz" modules run.py run_chd_ewald.sh run_chd_ewald_tfix.sh \
    input_chd_ewald.toml scripts/bash 2>/dev/null || true

export PYTHON="$PWD/scripts/bash/python_logged.sh"
export WORKER_LOG_DIR="$PWD/$RESULTS_DIR/worker_logs"
export PYTHON_REAL="${PYTHON_REAL:-python3}"
SECONDS=0
i=0
for entry in $SCHEDULE; do
    i=$((i + 1))
    phi="${entry%%:*}"
    mode="${entry#*:}"
    echo "=== batch $i: phi=$phi mode=$mode ($(date '+%H:%M:%S')) ==="
    if [[ "$mode" == start ]]; then
        RESULTS_DIR="$RESULTS_DIR" TRAJ=094 FRAME=20 QMAX=8 N_WORKERS="$N_WORKERS" \
            ./run_chd_ewald.sh --phi "$phi"
    elif [[ "$mode" =~ ^top([0-9]+)$ ]]; then
        RESULTS_DIR="$RESULTS_DIR" TRAJ=094 FRAME=20 QMAX=8 N_WORKERS="$N_WORKERS" \
            ./run_chd_ewald.sh --phi "$phi" --from-top-m "${BASH_REMATCH[1]}"
    else
        echo "ERROR: bad SCHEDULE entry $entry" >&2
        exit 1
    fi
done
printf '=== all batches done: %dh %02dm (%d structures) ===\n' $((SECONDS / 3600)) \
    $(((SECONDS % 3600) / 60)) "$(ls "$RESULTS_DIR"/20_[0-9]*.xyz | wc -l)"
"$PYTHON_REAL" scripts/python/check_stall_signature.py --quiet "$WORKER_LOG_DIR"/*.log || true
