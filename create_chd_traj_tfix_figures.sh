#!/usr/bin/env bash
# Diagnostics and four-row figures for the corrected-torsion CHD trajectory re-runs:
# traj090 (non-opening) and traj094 (fast-opening), seeds A and B, Phi 0.5 -> 0.4 -> 0.3,
# 1024 chains per pass, q_max 8; plus the traj094 local-search control (frames 20, 45, 72).
#
# Usage: ./create_chd_traj_tfix_figures.sh OUT_DIR [--force]
# Writes to OUT_DIR:
#   frames_<label>.csv, summary_<label>.json   (trajectory_diagnostics.py analyse)
#   seeds_traj<tt>_tfix.json                   (seed A vs seed B, trajectory_diagnostics.py compare)
#   figure_traj<tt>_tfix_s<seed>_4row.pdf      (scripts/bash/plot_traj_4row.sh; axes from that seed alone)
# Labels: traj<tt>_tfix_s<seed> and traj094_local_s<seed>; per-frame logs go to
# <results_dir>/diagnostics_<label>.log. Existing CSVs are reused unless
# --force. Run in the conda env with OpenFF and AmberTools (sqm on PATH) for the MM columns.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
OUT="$(realpath -m "${1:?usage: $0 OUT_DIR [--force]}")"
FORCE="${2:-}"
PYTHON="${PYTHON:-python3}"
export PYTHON
mkdir -p "$OUT"

run_config() {  # the input.toml copied by run_chd_trajectory.sh at launch
    local cfg
    cfg="$(ls "$1"/provenance/*/input.toml 2>/dev/null | head -1)"
    echo "${cfg:-input.toml}"
}

analyse() {  # results_dir label extra-args...
    local results=$1 label=$2 traj=$3
    shift 3
    if [[ -f "$OUT/frames_${label}.csv" && "$FORCE" != "--force" ]]; then
        echo "reuse $OUT/frames_${label}.csv"
        return
    fi
    "$PYTHON" scripts/python/trajectory_diagnostics.py analyse \
        --results "$results" --targets "xyz/target_traj${traj}" --out "$OUT" \
        --label "$label" --config "$(run_config "$results")" "$@" \
        2> "$results/diagnostics_${label}.log"
}

for traj in 090 094; do
    if [[ $traj == 094 ]]; then
        extra=(--stages 0-90,95-145,155-200 --windows 95-145)
    else
        extra=(--windows 80-100,135-155)
    fi
    for seed in A B; do
        analyse "results_chd_traj_${traj}_qmax8_open_tfix_0p5_0p4_0p3_s${seed}" \
            "traj${traj}_tfix_s${seed}" "$traj" "${extra[@]}"
    done
    "$PYTHON" scripts/python/trajectory_diagnostics.py compare \
        "$OUT/frames_traj${traj}_tfix_sA.csv" "$OUT/frames_traj${traj}_tfix_sB.csv" \
        --out "$OUT/seeds_traj${traj}_tfix.json"
done

for seed in A B; do
    analyse "results_chd_traj_094_qmax8_localsearch_tfix_0p5_0p4_0p3_s${seed}" \
        "traj094_local_s${seed}" 094 --frames 20,45,72
done

for traj in 090 094; do
    shade=()
    [[ $traj == 094 ]] && shade=(SHADE_LO=95 SHADE_HI=145)
    for seed in A B; do
        env "${shade[@]}" \
            RANGE_FROM="$OUT/frames_traj${traj}_tfix_s${seed}.csv" \
            scripts/bash/plot_traj_4row.sh "$OUT/frames_traj${traj}_tfix_s${seed}.csv" \
            "$OUT/figure_traj${traj}_tfix_s${seed}_4row.pdf"
    done
done
