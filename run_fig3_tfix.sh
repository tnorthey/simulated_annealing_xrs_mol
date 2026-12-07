#!/usr/bin/env bash
# Corrected-torsion, cache-fixed re-run of the single-target CHD fits (paper:
# "Underdetermination and priors"; fig:rmsd_scatterplots_single_target_20 and
# tab:isotropic_median_rmsd_c1c6_dihedral). Same settings as the published phi0p5_nr2
# runs of 17 Sep 2026: scripts/bash/run_fig3_qmax{4,8}_{open,closed}.sh with input.toml
# (128 GPU chains, Phi 0.5, C_tuning^(0) 0.1, n_tuning_update_freq 100, nrestarts 2,
# SA 4000 + greedy 8000 steps, step 0.025, restart_ratio 0.2, PCD mode, target
# xyz/target_20.xyz, start xyz/start.xyz).
#
# Usage: ./run_fig3_tfix.sh [TAG]      (TAG default phi0p5_nr2_tfix)
# Results: results_fig3_qmax{4,8}_{open,closed}_${TAG}; none may exist beforehand.
# Each directory gets run.log and provenance/<time>/ (config, git state, code snapshot).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
TAG="${1:-phi0p5_nr2_tfix}"
PYTHON="${PYTHON:-python3}"
CONFIGS=("4 open" "4 closed" "8 open" "8 closed")
for c in "${CONFIGS[@]}"; do
    read -r q ring <<< "$c"
    d="results_fig3_qmax${q}_${ring}_${TAG}"
    if [[ -e "$d" ]]; then
        echo "ERROR: $d exists; choose a new TAG" >&2
        exit 1
    fi
done
SECONDS=0
for c in "${CONFIGS[@]}"; do
    read -r q ring <<< "$c"
    d="results_fig3_qmax${q}_${ring}_${TAG}"
    mkdir -p "$d"
    prov="$d/provenance/$(date '+%Y%m%d_%H%M%S')"
    mkdir -p "$prov"
    cp input.toml "$prov/"
    {
        echo "command: scripts/bash/run_fig3_qmax${q}_${ring}.sh (COMMENT=$TAG)"
        echo "started: $(date '+%Y-%m-%d %H:%M:%S')"
        echo "host: $(hostname)"
        echo "python: $(command -v "$PYTHON") ($("$PYTHON" --version 2>&1))"
        echo "rng: chain displacements and SA moves are not seeded (independent replicate)"
    } > "$prov/run_info.txt"
    git rev-parse HEAD > "$prov/git_head.txt" 2>&1 || true
    git status --short > "$prov/git_status.txt" 2>&1 || true
    git diff > "$prov/git_diff.patch" 2>&1 || true
    tar czf "$prov/code_snapshot.tar.gz" modules run.py input.toml scripts/bash 2>/dev/null || true
    echo "=== qmax $q $ring -> $d ($(date '+%H:%M:%S')) ==="
    PYTHON="$PYTHON" COMMENT="$TAG" "scripts/bash/run_fig3_qmax${q}_${ring}.sh" > "$d/run.log" 2>&1
    tail -1 "$d/run.log"
done
printf '=== all four done in %dm %02ds ===\n' $((SECONDS / 60)) $((SECONDS % 60))
"$PYTHON" scripts/python/check_stall_signature.py results_fig3_qmax*_"${TAG}"/run.log
