#!/usr/bin/env bash
# Figure panels, table rows and quoted numbers for the corrected-torsion oriented
# Ewald-sphere re-run (paper: "Oriented Ewald-sphere"; fig:3d_ewald_rmsd_dsignal_plot
# panel (c) and tab:ewald_median_rmsd_c1c6_dihedral).
#
# Usage: ./create_chd_ewald_tfix_figures.sh OUT_DIR [RESULTS_DIR]
#   RESULTS_DIR default results_chd_ewald_traj_094_frame20_qmax8_tfix (run_chd_ewald_tfix.sh)
# Writes to OUT_DIR:
#   figure_ewald3d_qmax8_rmsd_chi2_tfix.pdf    chi^2 vs carbon Kabsch RMSD, selected fits filled
#   figure_ewald3d_qmax8_chi2_hist_tfix.pdf    chi^2 histogram (the paper rotates it by 90 deg)
#   text_numbers_ewald_tfix.txt                table rows and every quoted number
# Environment: CHI2_CUT (quartile: the lowest-chi^2 quarter of the fits; or a number, chi^2 < CUT),
#   PYTHON (python3), HMIN/HMAX/BIN (histogram; default from data),
#   XMAX/YMIN/YMAX (scatter; default from data), KEYPOS ("top left Left reverse") and KEYWIDTH (-8) place and narrow the
#   scatter legend.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO"
OUT="$(realpath -m "${1:?usage: $0 OUT_DIR [RESULTS_DIR]}")"
RES="$(realpath "${2:-results_chd_ewald_traj_094_frame20_qmax8_tfix}")"
PYTHON="${PYTHON:-python3}"
CHI2_CUT="${CHI2_CUT:-quartile}"
KEYPOS="${KEYPOS:-top left Left reverse}"
KEYWIDTH="${KEYWIDTH:--8}"
mkdir -p "$OUT"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

compile() {
    (cd "$TMP" && pdflatex -interaction=nonstopmode -halt-on-error "$1.tex" > "$1.log" 2>&1) || {
        echo "ERROR: pdflatex failed for $1.tex" >&2
        tail -30 "$TMP/$1.log" >&2
        exit 1
    }
}

# chi^2 and recomputed carbon Kabsch RMSD (the comment-line RMSD is 0 for Phi = 0 fits).
if [[ "$CHI2_CUT" == quartile ]]; then
    cutarg=(--lowest-quartile)
    CUTKEY='lowest-$\chi^2$ quartile of $\mathcal{S}$'
else
    cutarg=(--chi2-cut "$CHI2_CUT")
    CUTKEY='$\bm{R}_j^{(\chi^2 < '"$CHI2_CUT"')} \in \mathcal{S}$'
fi
"$PYTHON" scripts/python/ewald_text_numbers.py "$RES" "${cutarg[@]}" \
    --write-dat "$TMP/chi2_rmsd.dat" > "$OUT/text_numbers_ewald_tfix.txt"
if [[ "$CHI2_CUT" == quartile ]]; then
    CHI2_CUT="$(sed -n 's/^\[quartile\].*cut=//p' "$OUT/text_numbers_ewald_tfix.txt")"
fi
auto="$("$PYTHON" - "$TMP/chi2_rmsd.dat" "$CHI2_CUT" <<'EOF'
import math, sys
import numpy as np
a = np.loadtxt(sys.argv[1], ndmin=2)
cut = float(sys.argv[2])
chi, r = a[:, 0], a[:, 1]
def nice(span, n=4):
    raw = span / n
    mag = 10 ** math.floor(math.log10(raw))
    f = raw / mag
    return (1 if f < 1.5 else 2 if f < 3.5 else 5 if f < 7.5 else 10) * mag
xt = nice(r.max())
print(f"XMAX={math.ceil(r.max() / xt + 0.25) * xt:.6g} XTIC={xt:.6g}")
print(f"YMIN={10 ** math.floor(math.log10(chi.min()) - 0.1):.3g} "
      f"YMAX={3 * 10 ** math.ceil(math.log10(chi.max()) + 0.1):.3g}")  # 3x: room for the key above the points
lo, hi = min(chi.min(), cut), max(chi.max(), cut)
b = nice(hi - lo, 20)
# Bin edges fall on the cut, so no bin holds fits from both sides of it.
hmin = cut - math.ceil((cut - lo) / b - 1e-9) * b
print(f"HMIN={hmin:.6g} HMAX={math.ceil(hi / b) * b + b:.6g} BIN={b:.6g} "
      f"HXTIC={nice(hi - lo, 3):.6g}")
EOF
)"
for kv in $auto; do
    k="${kv%%=*}"
    [[ -n "${!k:-}" ]] || declare "$kv"
done
echo "scatter x[0,$XMAX] y[$YMIN,$YMAX]; histogram [$HMIN,$HMAX) bin $BIN"

(cd "$TMP" && gnuplot -e "DATA='chi2_rmsd.dat';OUTBASE='figure_ewald3d_qmax8_rmsd_chi2_tfix';CHI2_CUT=$CHI2_CUT;CUTKEY='$CUTKEY';XMIN=0;XMAX=$XMAX;XTIC=$XTIC;YMIN=$YMIN;YMAX=$YMAX;KEYPOS='$KEYPOS';KEYWIDTH=$KEYWIDTH" \
    "$REPO/scripts/gnuplot/plot_ewald_rmsd_chi2_tex.gp")
compile figure_ewald3d_qmax8_rmsd_chi2_tfix
(cd "$TMP" && gnuplot -e "DATA='chi2_rmsd.dat';OUTBASE='figure_ewald3d_qmax8_chi2_hist_tfix';CHI2_CUT=$CHI2_CUT;HMIN=$HMIN;HMAX=$HMAX;BIN=$BIN;XTIC=$HXTIC" \
    "$REPO/scripts/gnuplot/plot_ewald_chi2_hist_tex.gp")
compile figure_ewald3d_qmax8_chi2_hist_tfix
cp "$TMP"/figure_ewald3d_qmax8_*_tfix.pdf "$OUT/"
cat "$OUT/text_numbers_ewald_tfix.txt"
