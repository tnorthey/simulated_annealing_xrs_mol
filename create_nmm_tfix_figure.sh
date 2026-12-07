#!/usr/bin/env bash
# Torsion figure and quoted numbers for the corrected-torsion NMM re-run (paper: "Fitting
# N-methyl morpholine data", fig:nmm_data_torsion, lower panel), from run_nmm_gpu_tfix.sh in
# the NMM worktree /home/thomas/sa_nmm_tfix.
#
# Usage: ./create_nmm_tfix_figure.sh OUT_DIR RESULTS_DIR REF_DIR
#   RESULTS_DIR  e.g. /home/thomas/sa_nmm_tfix/results_nmm_phi0p4_from_prev_tfix_pool
#   REF_DIR      holds stankus2019_phi_C5NC4C3.csv, stankus2019_phi_C2C1C4C3.csv and, optionally,
#                published_apr2026_sa_series.csv (paper repo:
#                for_paper_nmm_experiment_fitting/reference_data, see its README.md)
# Writes to OUT_DIR:
#   nmm_time_ps.txt                time of each step: t(NN) of nmm_data/NMM_exp_dataset.mat
#   nmm_phi_C5NC4C3_top200.csv     topM_geometry_statistics.py: time, circular mean and SD of
#   nmm_phi_C2C1C4C3_top200.csv      the 200 lowest-chi^2 structures (raw dihedral; the figure
#                                    shows phi mod 360 - 180)
#   nmm_phi_C5NC4C3_fit.csv        fitted curve (nmm_torsion_text_numbers.py)
#   text_numbers_nmm_tfix.txt      every quoted number
#   nmm_2dihedrals_phi0p4_from_prev_tfix.pdf
# The plot settings are those of the April 2026 figure (nmm_2dihedrals_phi0p4_from_prev.pdf),
# except that the SA points are drawn at their data times (that figure drew them 0.10 ps early).
# Environment: TOPM (200), FIT_XMIN (0.05), MAT (nmm_data/NMM_exp_dataset.mat), PYTHON (python3).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO"
usage="usage: $0 OUT_DIR RESULTS_DIR REF_DIR"
OUT="$(realpath -m "${1:?$usage}")"
RES="$(realpath "${2:?$usage}")"
REF="$(realpath "${3:?$usage}")"
PYTHON="${PYTHON:-python3}"
TOPM="${TOPM:-200}"
FIT_XMIN="${FIT_XMIN:-0.05}"
MAT="$(realpath "${MAT:-nmm_data/NMM_exp_dataset.mat}")"
NAME=nmm_2dihedrals_phi0p4_from_prev_tfix
for f in "$REF/stankus2019_phi_C5NC4C3.csv" "$REF/stankus2019_phi_C2C1C4C3.csv" "$MAT"; do
    [[ -f "$f" ]] || { echo "ERROR: missing $f" >&2; exit 1; }
done
mkdir -p "$OUT"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# Step ids and times. target_NN.dat is column NN of iso in the .mat file, at t(NN).
"$PYTHON" - "$RES" "$MAT" "$OUT/nmm_time_ps.txt" "$TOPM" <<'EOF'
import collections, glob, os, re, sys
import numpy as np
import scipy.io
res, mat, out, topm = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
count = collections.Counter()
for p in glob.glob(os.path.join(res, "*.xyz")):
    m = re.match(r"^(\d+?)_\d+(?:\.\d+)?", os.path.basename(p))  # as topM_geometry_statistics.py
    if m:
        count[int(m.group(1))] += 1
ids = sorted(count)
short = {i: n for i, n in count.items() if n < topm}
if short:
    sys.exit(f"ERROR: steps with fewer than {topm} structures: {short}")
t = np.ravel(scipy.io.loadmat(mat)["t"])
np.savetxt(out, [t[i - 1] for i in ids], fmt="%.2f",
           header=f"time (ps) of steps {ids[0]}..{ids[-1]} ({len(ids)} steps): t(NN) of {mat}")
print(f"{len(ids)} steps {ids[0]}..{ids[-1]}, {min(count.values())}..{max(count.values())} structures each")
EOF

for spec in "C5NC4C3:6 3 5 10" "C2C1C4C3:1 0 5 10"; do
    name="${spec%%:*}"
    # shellcheck disable=SC2086
    MPLBACKEND=Agg "$PYTHON" scripts/python/topM_geometry_statistics.py "$RES" --topM "$TOPM" \
        --skip-closest --dihedral ${spec#*:} --time-file "$OUT/nmm_time_ps.txt" --time-units ps \
        --output-dir "$TMP/topm_$name" > "$TMP/topm_$name.log" 2>&1 || {
        tail -20 "$TMP/topm_$name.log" >&2
        exit 1
    }
    cp "$TMP/topm_$name"/topM_geometry_dihedral-*_topM-"$TOPM".csv "$OUT/nmm_phi_${name}_top${TOPM}.csv"
done

pub=()
[[ -f "$REF/published_apr2026_sa_series.csv" ]] && pub=(--published "$REF/published_apr2026_sa_series.csv")
"$PYTHON" scripts/python/nmm_torsion_text_numbers.py \
    --methyl "$OUT/nmm_phi_C5NC4C3_top${TOPM}.csv" --plane "$OUT/nmm_phi_C2C1C4C3_top${TOPM}.csv" \
    --stankus-methyl "$REF/stankus2019_phi_C5NC4C3.csv" \
    --stankus-plane "$REF/stankus2019_phi_C2C1C4C3.csv" ${pub[@]+"${pub[@]}"} \
    --fit-xmin "$FIT_XMIN" --fit-csv "$OUT/nmm_phi_C5NC4C3_fit.csv" > "$OUT/text_numbers_nmm_tfix.txt"

cat > "$TMP/settings.gp" <<EOF
DATA1 = '$OUT/nmm_phi_C5NC4C3_top${TOPM}.csv'
DATA2 = '$OUT/nmm_phi_C2C1C4C3_top${TOPM}.csv'
DATA1B = '$REF/stankus2019_phi_C5NC4C3.csv'
DATA2B = '$REF/stankus2019_phi_C2C1C4C3.csv'
PLOT_FIT1_CSV = '$OUT/nmm_phi_C5NC4C3_fit.csv'
OUTBASE = '$NAME'
EOF
cat >> "$TMP/settings.gp" <<'EOF'
# Settings of the April 2026 figure
W = 4; H = 3.5; RELH1 = 0.7; RELH2 = 0.3
XMIN = -0.5; XMAX = 4.1; XTIC_STEP = 1
Y1MIN = -4; Y1MAX = 85; YTIC_STEP1 = 20
Y2MIN = -12.5; Y2MAX = 12.5; YTIC_STEP2 = 10
PLOTMODE = 'POINTS'; PLOTMODEB = 'POINTS'; PT = 2; PTB = 6; LW = 6; LWB = 3
COL1 = '#1b9e77'; COL1B = '#d95f02'; COL2 = '#000000'; COL2B = '#666666'
SHADEDERRORS1 = 1; SHADEDERRORS2 = 1; SHADE_ALPHA = 0.25
# SA dihedrals as phi mod 360 - 180; the Stankus series are stored in that convention
DIHEDRAL_TO3601 = 1; DIHEDRAL_OFFSET1 = -180
DIHEDRAL_TO3602 = 1; DIHEDRAL_OFFSET2 = -180
XLABEL = '$t$ (ps)'
Y1LABEL = '$\phi(\ce{C5-N-C4-C3})$ ($^\circ$)'
Y2LABEL = '$\phi(\ce{C2-C1-C4-C3})$ ($^\circ$)'
LATEX_HEADER = '\usepackage[version=4]{mhchem}'
EOF
(cd "$TMP" && gnuplot settings.gp "$REPO/scripts/gnuplot/plot_csv_stddev_2stack_tex.gp") \
    > "$TMP/gnuplot.log" 2>&1 || { cat "$TMP/gnuplot.log" >&2; exit 1; }
(cd "$TMP" && pdflatex -interaction=nonstopmode -halt-on-error "$NAME.tex" > "$NAME.log" 2>&1) || {
    echo "ERROR: pdflatex failed for $NAME.tex" >&2
    tail -30 "$TMP/$NAME.log" >&2
    exit 1
}
cp "$TMP/$NAME.pdf" "$OUT/"
echo "wrote $OUT/{nmm_time_ps.txt,nmm_phi_*_top${TOPM}.csv,nmm_phi_C5NC4C3_fit.csv,text_numbers_nmm_tfix.txt,$NAME.pdf}"
