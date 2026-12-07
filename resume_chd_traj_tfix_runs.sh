#!/usr/bin/env bash
# Start or resume the corrected-torsion CHD trajectory runs: traj090 and traj094, seeds A
# and B (Phi 0.5 -> 0.4 -> 0.3, 1024 chains per pass, q_max 8), and the traj094
# local-search control (frames 20, 45, 72; every pass from xyz/start.xyz).
#
# Usage: ./resume_chd_traj_tfix_runs.sh [STATUS_LOG]   (default tfix_runs_status.log)
#
# Safe to rerun after an interruption (e.g. the PC was switched off): for each run,
# scripts/python/trajectory_resume_point.py finds the first (Phi, frame) without all 1024
# structures, and the run continues from there with the seeding an uninterrupted run
# would have used: Phi 0.5 from the pools at t-1 (TRADIUS_FIRST=1), later passes from
# t+/-1..4 (TRADIUS=4); --start-from-tradius makes the first resumed frame draw from the
# pools already on disk. Frame-passes cut off while writing are moved to partial_<time>/.
# Runs append to <results_dir>/run.log; progress lines go to STATUS_LOG.
set -u
# Run inside the conda env with OpenFF, AmberTools and CuPy: activate it first, or set
# CONDA_ENV_PREFIX (e.g. ~/miniconda3/envs/<name>) when launching from a non-interactive shell.
if [[ -n "${CONDA_ENV_PREFIX:-}" ]]; then
    export PATH="$CONDA_ENV_PREFIX/bin:$PATH" CONDA_PREFIX="$CONDA_ENV_PREFIX"
fi
cd "$(dirname "${BASH_SOURCE[0]}")"
LOG="$(realpath -m "${1:-tfix_runs_status.log}")"
HELPER=scripts/python/trajectory_resume_point.py
note() { echo "$(date '+%F %T') $*" >> "$LOG"; }

launch() {  # traj desc step_start phis tradius_first
    local traj=$1 desc=$2 k=$3 phis=$4 rad=$5
    local dir="results_chd_traj_${traj}_qmax8_${desc}" tfr=()
    # only the very first frame of the Phi 0.5 sweep starts from xyz/start.xyz
    if ! [[ "$phis" == 0.5* && "$k" -eq 0 ]]; then tfr=(--start-from-tradius); fi
    note "traj${traj} ${desc}: phi ${phis} from frame ${k} (TRADIUS_FIRST=${rad})"
    TRAJ=$traj GPU_CHAINS=1024 STEP_START=$k STEP_END=75 TRADIUS_FIRST=$rad TRADIUS_LATER=4 \
        ./run_chd_trajectory.sh "${tfr[@]}" --phi "$phis" "$desc" >> "$dir/run.log" 2>&1
    local rc=$?
    note "traj${traj} ${desc}: phi ${phis} exit=${rc}"
    return $rc
}

resume_main() {
    local traj=$1 seed=$2
    local desc="open_tfix_0p5_0p4_0p3_s${seed}"
    local dir="results_chd_traj_${traj}_qmax8_${desc}" first phi k
    mkdir -p "$dir"
    first=$(python "$HELPER" "$dir" 0-75 0.5,0.4,0.3 | head -1)
    if [[ "$first" == "done" ]]; then note "traj${traj} s${seed} already complete"; return 0; fi
    read -r _ phi k <<< "$first"
    case "$phi" in
        0.5) launch "$traj" "$desc" "$k" 0.5 1 && launch "$traj" "$desc" 0 0.4,0.3 4 ;;
        0.4) launch "$traj" "$desc" "$k" 0.4 4 && launch "$traj" "$desc" 0 0.3 4 ;;
        0.3) launch "$traj" "$desc" "$k" 0.3 4 ;;
    esac
}

resume_local() {
    local seed=$1
    local desc="localsearch_tfix_0p5_0p4_0p3_s${seed}"
    local dir="results_chd_traj_094_qmax8_${desc}" todo
    mkdir -p "$dir"
    todo=$(python "$HELPER" "$dir" 20,45,72 0.5,0.4,0.3)
    [[ "$todo" == "done" ]] && { note "local s${seed} already complete"; return 0; }
    while read -r _ phi f; do
        TRAJ=094 GPU_CHAINS=1024 STEP_START=$f STEP_END=$f \
            ./run_chd_trajectory.sh --local-search --phi "$phi" "$desc" >> "$dir/run.log" 2>&1
        note "local s${seed} frame${f} phi${phi} exit=$?"
    done <<< "$todo"
}

note "resume launcher started (pid $$)"
resume_main 090 A &
resume_main 094 A &
resume_main 090 B &
resume_main 094 B &
{ resume_local A; resume_local B; } &
wait
note "ALL_DONE"
