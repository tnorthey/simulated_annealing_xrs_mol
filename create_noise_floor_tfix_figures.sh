#!/usr/bin/env bash
# Figure panels and quoted numbers for the noise-floor re-run (paper: "Noise floor of the
# isotropic fit"; fig:noise_limit_plot). Runs: ./run_noise_floor_tfix.sh [TAG].
#
# Usage: ./create_noise_floor_tfix_figures.sh OUT_DIR [TAG]      (TAG default tfix)
# Writes to OUT_DIR:
#   figure_noise_floor_fits_tfix.pdf   I(q): noisy target and lowest-chi^2 fit, sigma 0 and 1, qmax 8
#   figure_noise_floor_chi2_tfix.pdf   chi^2 of every chain against sigma, and chi^2 of R_target
#   text_numbers_noise_floor_tfix.txt  every quoted number
#   noise_chi2_all.dat, noise_chi2_true.dat, noise_fit_qmax8_sigma*.dat   (plot data)
# Environment: PYTHON (python3).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO"
OUT="$(realpath -m "${1:?usage: $0 OUT_DIR [TAG]}")"
TAG="${2:-tfix}"
PYTHON="${PYTHON:-python3}"
mkdir -p "$OUT"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

compile() {
    (cd "$TMP" && pdflatex -interaction=nonstopmode -halt-on-error "$1.tex" > "$1.log" 2>&1) || {
        echo "ERROR: pdflatex failed for $1.tex" >&2
        tail -30 "$TMP/$1.log" >&2
        exit 1
    }
    cp "$TMP/$1.pdf" "$OUT/"
}

"$PYTHON" scripts/python/noise_floor_text_numbers.py "$OUT" --tag "$TAG"
cp "$OUT"/noise_chi2_all.dat "$OUT"/noise_chi2_true.dat "$OUT"/noise_fit_qmax8_sigma*.dat "$TMP/"
(cd "$TMP" && gnuplot -e "OUTBASE='figure_noise_floor_chi2_tfix'" \
    "$REPO/scripts/gnuplot/plot_noise_floor_chi2_tex.gp")
compile figure_noise_floor_chi2_tfix
(cd "$TMP" && gnuplot -e "OUTBASE='figure_noise_floor_fits_tfix'" \
    "$REPO/scripts/gnuplot/plot_noise_floor_fits_tex.gp")
compile figure_noise_floor_fits_tfix
echo "Wrote $OUT/figure_noise_floor_{chi2,fits}_tfix.pdf and text_numbers_noise_floor_tfix.txt"
