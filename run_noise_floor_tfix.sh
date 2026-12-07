#!/usr/bin/env bash
# Noise-floor runs for the paper's "Noise floor of the isotropic fit" (fig:noise_limit_plot),
# re-run with the GPU cache fix. Isotropic absolute I(q) of the ring-open CHD target
# (xyz/target_20.xyz) with additive Gaussian noise sigma * n(q), fitted from xyz/start.xyz
# with no priors (signal-only, C_tuning = 0), chi^2 = <(I_pred - I_target)^2 / |I_target|>_q.
#
# n(q) is ONE fixed unit-normal realisation (NOISE_FILE, made here with NOISE_SEED if absent),
# so every run at one sigma fits the same noisy target and the spread between chains is the
# optimiser's. qmax 4 (41 points) and 8 (81 points) share the 0.1 A^-1 grid, so the qmax-4
# target carries the first 41 values of the same n(q).
# (data/noise.dat, which input.toml names, is all zeros: it adds no noise at any sigma.)
#
# Per (qmax, sigma): one run.py call, GPU_CHAINS chains (default 128), SA 4000 + greedy 8000
# steps, the remaining SA settings from input.toml (nrestarts 2, step sizes, restart_ratio),
# inelastic (Compton) scattering included, pcd_mode off.
#
# Usage: ./run_noise_floor_tfix.sh [TAG]          (TAG default tfix)
# Results: results_noise_floor_qmax{4,8}_sigma<S>_${TAG}; none may exist beforehand.
# Environment: SIGMAS ("0 0.1 0.3 0.5 0.8 1.0"), QMAXES ("4 8"), GPU_CHAINS (128), PYTHON,
#   NOISE_FILE (data/noise_unit_normal_seed${NOISE_SEED}.dat), NOISE_SEED (20261207).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
TAG="${1:-tfix}"
PYTHON="${PYTHON:-python3}"
SIGMAS="${SIGMAS:-0 0.1 0.3 0.5 0.8 1.0}"
QMAXES="${QMAXES:-4 8}"
GPU_CHAINS="${GPU_CHAINS:-128}"
NOISE_SEED="${NOISE_SEED:-20261207}"
NOISE_FILE="${NOISE_FILE:-data/noise_unit_normal_seed${NOISE_SEED}.dat}"

dirname_for() { echo "results_noise_floor_qmax${1}_sigma${2}_${TAG}"; }
for q in $QMAXES; do for s in $SIGMAS; do
    d="$(dirname_for "$q" "$s")"
    if [[ -e "$d" ]]; then echo "ERROR: $d exists; choose a new TAG" >&2; exit 1; fi
done; done

if [[ ! -f "$NOISE_FILE" ]]; then
    "$PYTHON" - "$NOISE_FILE" "$NOISE_SEED" <<'EOF'
import sys, numpy as np
path, seed = sys.argv[1], int(sys.argv[2])
n = np.random.default_rng(seed).standard_normal(121)
np.savetxt(path, n, fmt="%.10f", header=f"unit-normal noise n(q), numpy default_rng({seed}), 121 points")
print(f"wrote {path}: mean {n.mean():.3f}, sd {n.std():.3f}")
EOF
fi

SECONDS=0
for q in $QMAXES; do
    qlen=$(( q * 10 + 1 ))
    for s in $SIGMAS; do
        d="$(dirname_for "$q" "$s")"
        mkdir -p "$d"
        prov="$d/provenance/$(date '+%Y%m%d_%H%M%S')"
        mkdir -p "$prov"
        cfg="$prov/input_noise_floor.toml"
        sed 's/^pcd_mode_bool *= *true/pcd_mode_bool = false/' input.toml > "$cfg"
        grep -q '^pcd_mode_bool = false' "$cfg" || { echo "ERROR: could not turn off pcd_mode in $cfg" >&2; exit 1; }
        cp "$NOISE_FILE" "$prov/"
        {
            echo "command: $0 $TAG (qmax $q, sigma $s)"
            echo "started: $(date '+%Y-%m-%d %H:%M:%S')"
            echo "host: $(hostname)"
            echo "python: $(command -v "$PYTHON") ($("$PYTHON" --version 2>&1))"
            echo "noise: $NOISE_FILE (seed $NOISE_SEED) x $s"
            echo "rng: chain displacements and SA moves are not seeded (independent replicate)"
        } > "$prov/run_info.txt"
        git rev-parse HEAD > "$prov/git_head.txt" 2>&1 || true
        git status --short > "$prov/git_status.txt" 2>&1 || true
        git diff > "$prov/git_diff.patch" 2>&1 || true
        tar czf "$prov/code_snapshot.tar.gz" modules run.py input.toml "$0" 2>/dev/null || true
        echo "=== qmax $q sigma $s -> $d ($(date '+%H:%M:%S')) ==="
        "$PYTHON" run.py \
            --config "$cfg" \
            --mode test \
            --run-id "noise_qmax${q}_sigma${s}_${TAG}" \
            --results-dir "$d" \
            --start-sdf-file sdf/chd_start.sdf \
            --reference-xyz-file xyz/chd_reference.xyz \
            --ab-initio-scattering-file "" \
            --reference-dat-file "" \
            --gpu-backend cuda \
            --gpu-chains "$GPU_CHAINS" \
            --sampling \
            --inelastic \
            --qmin 0.0 --qmax "$q" --qlen "$qlen" \
            --signal-only-mode --c-tuning-initial 0 \
            --noise-value "$s" --noise-data-file "$NOISE_FILE" \
            --sa-nsteps 4000 --ga-nsteps 8000 \
            > "$d/run.log" 2>&1
        tail -1 "$d/run.log"
    done
done
printf '=== all done in %dm %02ds ===\n' $((SECONDS / 60)) $((SECONDS % 60))
"$PYTHON" scripts/python/check_stall_signature.py results_noise_floor_qmax*_sigma*_"${TAG}"/run.log
