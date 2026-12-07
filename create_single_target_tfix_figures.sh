#!/usr/bin/env bash
# Figures, table rows and quoted numbers for the corrected single-target CHD re-runs
# (paper: "Underdetermination and priors"; fig:rmsd_scatterplots_single_target_20 and
# tab:isotropic_median_rmsd_c1c6_dihedral). Same analysis as single_target_plot_script.sh
# and single_target_xray_plot_script.sh, on the directories
#   results_fig3_qmax{4,8}_{open,closed}_${TAG}
# written by scripts/bash/run_fig3_qmax*_*.sh with COMMENT=${TAG}.
#
# Usage: ./create_single_target_tfix_figures.sh OUT_DIR [TAG]      (TAG default phi0p5_nr2_tfix)
# Writes to OUT_DIR:
#   figure_results_fig3_qmax{4,8}_open_${TAG}.pdf          chi^2 vs RMSD scatter + RMSD boxes
#   figure_results_fig3_qmax{4,8}_open_${TAG}_overlay.pdf  the same with the inset
#   inset_qmax{4,8}_open_${TAG}.png                         target + C1-C6-open chi^2 < 1e-3 ensemble
#   figure_xray_qmax{4,8}_open_${TAG}.pdf                  %DeltaI fit closest to chi^2 = 1e-3
#   text_numbers_single_target_${TAG}.txt                   table rows and every quoted number
# Environment: CHI2_RATIO (0.25), CHI2_INSET (1e-3), CHI2_XRAY (1e-3), PYTHON (python3),
#   XMAX4/XMAX8 (RMSD axis; default 0.8 A for both, which keeps the inset clear of the points),
#   YMIN4/YMAX4, YMIN8/YMAX8 (chi^2 axis; default from the data),
#   KEY_OPTS (appended to the gnuplot "set key"; default "samplen 0.5 width -6"),
#   INSET_X, INSET_Y, INSET_W (inset lower-left corner and width as fractions of the figure),
#   INSET_SPHERE, INSET_BOND (target's VMD CPK sphere scale and bond radius; default from
#   render_ensemble_inset.py, 0.45 and 0.15 A),
#   RESULTS_ROOT (directory holding the results_fig3_* directories; default this repo).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$(realpath -m "${1:?usage: $0 OUT_DIR [TAG]}")"
cd "${RESULTS_ROOT:-$REPO}"
ROOT="$PWD"
TAG="${2:-phi0p5_nr2_tfix}"
PYTHON="${PYTHON:-python3}"
CHI2_RATIO="${CHI2_RATIO:-0.25}"
CHI2_INSET="${CHI2_INSET:-1e-3}"
CHI2_XRAY="${CHI2_XRAY:-1e-3}"
INSET_X="${INSET_X:-0.64}"
INSET_Y="${INSET_Y:-0.44}"
INSET_W="${INSET_W:-0.25}"
mkdir -p "$OUT"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

compile() {  # dir base: pdflatex <dir>/<base>.tex in place
    (cd "$1" && pdflatex -interaction=nonstopmode -halt-on-error "$2.tex" > "$2.log" 2>&1) || {
        echo "ERROR: pdflatex failed for $1/$2.tex" >&2
        tail -30 "$1/$2.log" >&2
        exit 1
    }
}

for q in 4 8; do
    for ring in open closed; do
        d="results_fig3_qmax${q}_${ring}_${TAG}"
        [[ -d "$d" ]] || { echo "ERROR: missing $d" >&2; exit 1; }
        "$REPO/scripts/bash/extract_chi2_rmsd.sh" "$d"
    done
done

# Scatter ranges: x from 0 to the next 0.05 above the largest RMSD; y one decade-padded.
ranges="$("$PYTHON" - "$TAG" <<'EOF'
import math, sys
import numpy as np
tag = sys.argv[1]
for q in (4, 8):
    a = np.vstack([np.loadtxt(f"results_fig3_qmax{q}_{r}_{tag}/chi2_rmsd.dat", ndmin=2)
                   for r in ("open", "closed")])
    xmax = math.ceil(a[:, 1].max() / 0.05 + 0.5) * 0.05
    lo, hi = np.log10(a[:, 0].min()), np.log10(a[:, 0].max())
    print(f"XMAX{q}={xmax:.2f} YMIN{q}={10 ** (math.floor(lo * 2 - 0.5) / 2):.3g} "
          f"YMAX{q}={10 ** (math.ceil(hi * 2 + 0.5) / 2):.3g}")
EOF
)"
XMAX4="${XMAX4:-0.8}"
XMAX8="${XMAX8:-0.8}"
for kv in $ranges; do
    k="${kv%%=*}"
    [[ -n "${!k:-}" ]] || declare "$kv"
done
echo "scatter ranges: q4 x[0,$XMAX4] y[$YMIN4,$YMAX4]  q8 x[0,$XMAX8] y[$YMIN8,$YMAX8]"

NAME1='C$_1-$C$_6$ open'
# Narrow legend: with correct RMSDs the bottom-right corner holds fits down to RMSD 0.45 A.
KEY_OPTS="${KEY_OPTS:-samplen 0.5 width -6}"
style="PS1A=1.2;PS2A=1.0;LW1A=2.4;LW2A=0.6;NAME1='$NAME1';CHI2_RATIO=$CHI2_RATIO;KEY_OPTS='$KEY_OPTS'"
for q in 4 8; do
    xmax="XMAX$q"; ymin="YMIN$q"; ymax="YMAX$q"
    base="figure_results_fig3_qmax${q}_open_${TAG}"
    # Label the decades above 10^-2 only when the range extends above 0.1 (fits left at
    # high chi^2); otherwise keep the published style with an unlabelled top tick.
    ytics_all=$(awk -v y="${!ymax}" 'BEGIN { if (y > 0.1001) print ";YTICS_ALL=1" }')
    # gnuplot runs in TMP with a relative OUTBASE: pdflatex's restricted epstopdf will not
    # convert the -inc.eps under an absolute path.
    (cd "$TMP" && gnuplot -e "XMIN=0.00;XMAX=${!xmax};YMIN=${!ymin};YMAX=${!ymax}${ytics_all};$style;RESULTS_DIR_1A='$ROOT/results_fig3_qmax${q}_open_${TAG}';RESULTS_DIR_2A='$ROOT/results_fig3_qmax${q}_closed_${TAG}';OUTBASE='$base'" \
        "$REPO/scripts/gnuplot/plot_chi2_rmsd_scatter_tex.gp")
    compile "$TMP" "$base"
    cp "$TMP/$base.pdf" "$OUT/$base.pdf"

    inset="inset_qmax${q}_open_${TAG}.png"
    TMPDIR="$TMP" "$PYTHON" "$REPO/scripts/python/render_ensemble_inset.py" \
        --target "$REPO/xyz/target_20.xyz" --chi2-max "$CHI2_INSET" --out "$TMP/$inset" \
        ${INSET_SPHERE:+--sphere-scale "$INSET_SPHERE"} ${INSET_BOND:+--bond-radius "$INSET_BOND"} \
        "results_fig3_qmax${q}_open_${TAG}/*.xyz"
    cp "$TMP/$inset" "$OUT/$inset"
    cat > "$TMP/${base}_overlay.tex" <<EOF
\\documentclass[border=0pt]{standalone}
\\usepackage{tikz}
\\begin{document}
\\sbox0{\\includegraphics{$base.pdf}}%
\\begin{tikzpicture}
\\node[anchor=south west, inner sep=0] (fig) at (0,0) {\\usebox0};
\\begin{scope}[x={(fig.south east)}, y={(fig.north west)}]
\\node[anchor=south west, inner sep=0] at ($INSET_X,$INSET_Y)
    {\\includegraphics[width=$INSET_W\\wd0]{$inset}};
\\end{scope}
\\end{tikzpicture}
\\end{document}
EOF
    compile "$TMP" "${base}_overlay"
    cp "$TMP/${base}_overlay.pdf" "$OUT/${base}_overlay.pdf"

    # X-ray panel: the C1-C6-open fit whose chi^2 is closest to CHI2_XRAY.
    d="results_fig3_qmax${q}_open_${TAG}"
    picked="$("$PYTHON" - "$d" "$CHI2_XRAY" <<'EOF'
import glob, os, re, sys
directory, chi2_target = sys.argv[1], float(sys.argv[2])
pat = re.compile(r"_(\d+\.\d+)(?:_dup\d+)?\.dat$")
best = None
for path in glob.glob(os.path.join(directory, "*.dat")):
    base = os.path.basename(path)
    if base.startswith("TARGET_FUNCTION_") or base in ("chi2_rmsd.dat", "stats.dat"):
        continue
    m = pat.search(base)
    if m is None:
        continue
    chi2 = float(m.group(1))
    key = (abs(chi2 - chi2_target), chi2, base)
    if best is None or key < best[0]:
        best = (key, path, chi2)
if best is None:
    sys.exit(f"no fit .dat in {directory}")
print(best[1])
print(f"{best[2]:.8f}")
EOF
)"
    fit="$(sed -n 1p <<< "$picked")"
    echo "x-ray panel q$q: $fit (chi2=$(sed -n 2p <<< "$picked"), target $CHI2_XRAY)"
    xbase="figure_xray_qmax${q}_open_${TAG}"
    xtic=$([[ $q == 4 ]] && echo 1 || echo 2)
    (cd "$TMP" && gnuplot -e "XMIN=0;XMAX=${q};XTIC_STEP=${xtic};TARGET='$ROOT/$d/TARGET_FUNCTION_fig3_qmax${q}_open_${TAG}.dat';FIT='$ROOT/$fit';OUTBASE='$xbase'" \
        "$REPO/scripts/gnuplot/plot_dat_fit_vs_target_tex.gp")
    compile "$TMP" "$xbase"
    cp "$TMP/$xbase.pdf" "$OUT/$xbase.pdf"
done

"$PYTHON" "$REPO/scripts/python/single_target_text_numbers.py" --tag "$TAG" --chi2-ratio "$CHI2_RATIO" \
    --chi2-inset "$CHI2_INSET" --chi2-xray "$CHI2_XRAY" | tee "$OUT/text_numbers_single_target_${TAG}.txt"
