#!/usr/bin/env bash
# Reduce a CHD trajectory results directory to C1-C6 and two dihedral time
# series, then write the three-panel figure against the VMD target.
# A second directory, if given, is drawn first so it sits behind the first,
# at partial opacity. The first directory's points are slightly smaller.
#
# Usage:
#   ./analyse_and_plot_trajectory_results.sh <results_dir> [results_dir2]
#   ./analyse_and_plot_trajectory_results.sh <results_dir>/trajectory.npz [results_dir2]
#   ./analyse_and_plot_trajectory_results.sh --help
#
# NPZ mode: pass the results directory, or its trajectory.npz. Geometry is read
# from the archive when it is present and the directory has no per-chain xyz.
#
# Writes into <results_dir>/analysis/:
#   topM_geometry_bond-0-5_topM-<N>.csv
#   topM_geometry_dihedral-0-1-4-5_topM-<N>.csv
#   topM_geometry_dihedral-1-2-3-4_topM-<N>.csv
#   matching matplotlib PNGs
#   figure_<dirname>.pdf, or figure_<dirname>_comparison.pdf when a second directory is given
#   figure_trajectory.tex, .aux, .log
#   coords_table_<timestep>.dat   median, mean, min, max, range for C1-C6, both dihedrals, and carbon Kabsch RMSD
#
# A second directory gets the same CSVs, PNGs, and coords tables under its own
# analysis/. The comparison figure is written only into the first directory.
#
# Environment (defaults shown):
#   TOPM=200              used when TOPM1 or TOPM2 is unset
#   TOPM1                 topM for the first results directory (default: TOPM)
#   TOPM2                 topM for the second results directory (default: TOPM)
#   TIME_FILE=chd_results/time.dat
#   TRAJ                  parsed from results_chd_traj_<digits> in the directory name
#   OVERLAY_ALPHA=0.65    opacity of the second directory (0 invisible, 1 opaque)
#   PS_FRONT=0.6          point size of the first directory when a second is given
#
# Both directories must name the same trajectory unless TRAJ is set.
# Target curves (existing filenames, including the dihdral spelling):
#   chd_results/vmd_c1c6_traj${TRAJ}.csv
#   chd_results/vmd_dihdral0145_traj${TRAJ}.csv
#   chd_results/vmd_dihdral1234_traj${TRAJ}.csv
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

usage() {
    sed -n '2,40p' "$0" | sed 's/^# \{0,1\}//'
}

[[ "${1:-}" == "-h" || "${1:-}" == "--help" ]] && { usage; exit 0; }

if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "ERROR: one or two results directories are required" >&2
    usage >&2
    exit 1
fi

PYTHON="${PYTHON:-python3}"

# Sets RESULTS_DIR and ARCHIVE from a results directory or its trajectory.npz.
resolve_results() {
    local arg=$1
    ARCHIVE=""
    if [[ -f "$arg" && "$arg" == *.npz ]]; then
        ARCHIVE="$(cd "$(dirname "$arg")" && pwd)/$(basename "$arg")"
        RESULTS_DIR="$(cd "$(dirname "$ARCHIVE")" && pwd)"
    elif [[ -d "$arg" ]]; then
        RESULTS_DIR="$(cd "$arg" && pwd)"
        if [[ -f "${RESULTS_DIR}/trajectory.npz" ]]; then
            local chain_xyz
            chain_xyz="$("$PYTHON" "$REPO_ROOT/modules/trajectory_archive.py" count-chains --results-dir "$RESULTS_DIR")"
            if [[ "$chain_xyz" == "0" ]]; then
                ARCHIVE="${RESULTS_DIR}/trajectory.npz"
            fi
        fi
    else
        echo "ERROR: results directory or .npz archive not found: $arg" >&2
        exit 1
    fi
}

parse_traj_id() {
    local base
    base="$(basename "$1")"
    if [[ "$base" =~ results_chd_traj_([0-9]+) ]]; then
        printf '%s\n' "${BASH_REMATCH[1]}"
        return 0
    fi
    return 1
}

resolve_results "$1"
RESULTS_DIR1="$RESULTS_DIR"
ARCHIVE1="$ARCHIVE"

RESULTS_DIR2=""
ARCHIVE2=""
if [[ $# -eq 2 ]]; then
    resolve_results "$2"
    RESULTS_DIR2="$RESULTS_DIR"
    ARCHIVE2="$ARCHIVE"
fi

TOPM="${TOPM:-200}"
TOPM1="${TOPM1:-$TOPM}"
TOPM2="${TOPM2:-$TOPM}"
TIME_FILE="${TIME_FILE:-chd_results/time.dat}"

require_topm() {
    local name=$1
    local value=$2
    if [[ ! "$value" =~ ^[0-9]+$ || "$value" -lt 1 ]]; then
        echo "ERROR: $name must be an integer >= 1 (got $value)" >&2
        exit 1
    fi
}
require_topm TOPM1 "$TOPM1"
if [[ -n "$RESULTS_DIR2" ]]; then
    require_topm TOPM2 "$TOPM2"
fi

if [[ -n "$RESULTS_DIR2" ]]; then
    OVERLAY_ALPHA="${OVERLAY_ALPHA:-0.65}"
    if ! awk -v a="$OVERLAY_ALPHA" 'BEGIN { exit !(a ~ /^([0-9]+([.][0-9]+)?|[.][0-9]+)$/ && a+0 >= 0 && a+0 <= 1) }'; then
        echo "ERROR: OVERLAY_ALPHA must be a number between 0 and 1 (got $OVERLAY_ALPHA)" >&2
        exit 1
    fi
fi

if [[ "$TIME_FILE" != /* ]]; then
    TIME_FILE="${REPO_ROOT}/${TIME_FILE}"
fi

traj_from_env=0
if [[ -n "${TRAJ:-}" ]]; then
    traj_from_env=1
fi
if [[ "$traj_from_env" -eq 0 ]]; then
    if ! TRAJ="$(parse_traj_id "$RESULTS_DIR1")"; then
        echo "ERROR: cannot parse trajectory id from '$(basename "$RESULTS_DIR1")'." >&2
        echo "       Name the directory results_chd_traj_<digits>... or set TRAJ." >&2
        exit 1
    fi
fi
if [[ -n "$RESULTS_DIR2" && "$traj_from_env" -eq 0 ]]; then
    if ! traj2="$(parse_traj_id "$RESULTS_DIR2")"; then
        echo "ERROR: cannot parse trajectory id from '$(basename "$RESULTS_DIR2")'." >&2
        echo "       Name the directory results_chd_traj_<digits>... or set TRAJ." >&2
        exit 1
    fi
    if [[ "$traj2" != "$TRAJ" ]]; then
        echo "ERROR: trajectory id mismatch: $(basename "$RESULTS_DIR1") is traj ${TRAJ}, $(basename "$RESULTS_DIR2") is traj ${traj2}." >&2
        exit 1
    fi
fi

VMD_BOND="${REPO_ROOT}/chd_results/vmd_c1c6_traj${TRAJ}.csv"
VMD_DIH1="${REPO_ROOT}/chd_results/vmd_dihdral0145_traj${TRAJ}.csv"
VMD_DIH2="${REPO_ROOT}/chd_results/vmd_dihdral1234_traj${TRAJ}.csv"

missing=0
for f in "$TIME_FILE" "$VMD_BOND" "$VMD_DIH1" "$VMD_DIH2"; do
    if [[ ! -f "$f" ]]; then
        echo "ERROR: missing file: $f" >&2
        missing=1
    fi
done
if [[ "$missing" -ne 0 ]]; then
    exit 1
fi

ANALYSIS1="${RESULTS_DIR1}/analysis"
mkdir -p "$ANALYSIS1"

BOND_CSV="${ANALYSIS1}/topM_geometry_bond-0-5_topM-${TOPM1}.csv"
DIH1_CSV="${ANALYSIS1}/topM_geometry_dihedral-0-1-4-5_topM-${TOPM1}.csv"
DIH2_CSV="${ANALYSIS1}/topM_geometry_dihedral-1-2-3-4_topM-${TOPM1}.csv"
figure_name="figure_$(basename "$RESULTS_DIR1")"
if [[ -n "$RESULTS_DIR2" ]]; then
    figure_name="${figure_name}_comparison"
fi
PDF_OUT="${ANALYSIS1}/${figure_name}.pdf"
OUTBASE="figure_trajectory"

if [[ -n "$RESULTS_DIR2" ]]; then
    ANALYSIS2="${RESULTS_DIR2}/analysis"
    mkdir -p "$ANALYSIS2"
    BOND_CSV2="${ANALYSIS2}/topM_geometry_bond-0-5_topM-${TOPM2}.csv"
    DIH1_CSV2="${ANALYSIS2}/topM_geometry_dihedral-0-1-4-5_topM-${TOPM2}.csv"
    DIH2_CSV2="${ANALYSIS2}/topM_geometry_dihedral-1-2-3-4_topM-${TOPM2}.csv"
fi

echo "=== Trajectory analysis ==="
echo "  results:  $RESULTS_DIR1"
echo "  analysis: $ANALYSIS1"
echo "  traj:     $TRAJ"
echo "  topM:     $TOPM1"
echo "  time:     $TIME_FILE"
if [[ -n "$ARCHIVE1" ]]; then
    echo "  source:   $ARCHIVE1"
else
    echo "  source:   xyz files in $RESULTS_DIR1"
fi
if [[ -n "$RESULTS_DIR2" ]]; then
    echo "  overlay:  $RESULTS_DIR2"
    echo "  overlay topM: $TOPM2"
    echo "  alpha:    $OVERLAY_ALPHA"
    if [[ -n "$ARCHIVE2" ]]; then
        echo "  overlay source: $ARCHIVE2"
    else
        echo "  overlay source: xyz files in $RESULTS_DIR2"
    fi
fi

run_geometry() {
    local results_dir=$1
    local archive=$2
    local analysis=$3
    local top_m=$4
    shift 4
    local archive_args=()
    if [[ -n "$archive" ]]; then
        archive_args+=(--archive "$archive")
    fi
    "$PYTHON" "$REPO_ROOT/scripts/python/topM_geometry_statistics.py" "$results_dir" \
        --skip-closest --recompute --topM "$top_m" \
        --time-units fs --time-origin 0 --time-file "$TIME_FILE" \
        --output-dir "$analysis" \
        "${archive_args[@]}" \
        "$@"
}

write_coords() {
    local results_dir=$1
    local archive=$2
    local analysis=$3
    local top_m=$4
    "$PYTHON" - "$results_dir" "$archive" "$top_m" "$TIME_FILE" "$analysis" "$REPO_ROOT" "$TARGET_GEOM_DIR" <<'PY'
import os
import sys

results_dir, archive, top_m, time_file, output_dir, repo_root, target_dir = sys.argv[1:8]
sys.path.insert(0, repo_root)
sys.path.insert(0, os.path.join(repo_root, "scripts", "python"))
import topM_geometry_statistics as geom

geom.write_coords_tables(
    directory=results_dir,
    archive=archive or None,
    top_m=int(top_m),
    time_file=time_file,
    output_dir=output_dir,
    target_dir=target_dir,
)
PY
}

reduce_one() {
    local results_dir=$1
    local archive=$2
    local analysis=$3
    local top_m=$4
    run_geometry "$results_dir" "$archive" "$analysis" "$top_m" --bond 0 5
    run_geometry "$results_dir" "$archive" "$analysis" "$top_m" --dihedral 0 1 4 5
    run_geometry "$results_dir" "$archive" "$analysis" "$top_m" --dihedral 1 2 3 4
    write_coords "$results_dir" "$archive" "$analysis" "$top_m"
}

TARGET_GEOM_DIR="${REPO_ROOT}/xyz/target_traj${TRAJ}"
reduce_one "$RESULTS_DIR1" "$ARCHIVE1" "$ANALYSIS1" "$TOPM1"
if [[ -n "$RESULTS_DIR2" ]]; then
    echo "=== Overlay trajectory analysis ==="
    echo "  results:  $RESULTS_DIR2"
    echo "  analysis: $ANALYSIS2"
    echo "  topM:     $TOPM2"
    reduce_one "$RESULTS_DIR2" "$ARCHIVE2" "$ANALYSIS2" "$TOPM2"
fi

traj_num=$((10#$TRAJ))
case "$traj_num" in
    94)
        Y1MIN=1.25 Y1MAX=6.50
        Y2MIN=-15 Y2MAX=285
        Y3MIN=-80 Y3MAX=70
        YTIC_STEP1=1.5 YTIC_STEP2=100 YTIC_STEP3=50
        ;;
    99)
        Y1MIN=1.25 Y1MAX=4.25
        Y2MIN=-15 Y2MAX=285
        Y3MIN=-80 Y3MAX=70
        YTIC_STEP1=1.5 YTIC_STEP2=100 YTIC_STEP3=50
        ;;
    90)
        Y1MIN=1.25 Y1MAX=2.25
        Y2MIN=-15 Y2MAX=55
        Y3MIN=-35 Y3MAX=65
        YTIC_STEP1=0.5 YTIC_STEP2=50 YTIC_STEP3=50
        ;;
    *)
        echo "ERROR: no plot limits for trajectory $TRAJ (expected 090, 094, or 099)." >&2
        exit 1
        ;;
esac
echo "  axes:     traj $TRAJ  Y1=[$Y1MIN,$Y1MAX] Y2=[$Y2MIN,$Y2MAX] Y3=[$Y3MIN,$Y3MAX]"

if [[ -n "$RESULTS_DIR2" ]]; then
    export BOND_DIH_OVERLAY1="$BOND_CSV2"
    export BOND_DIH_OVERLAY2="$DIH1_CSV2"
    export BOND_DIH_OVERLAY3="$DIH2_CSV2"
    export OVERLAY_ALPHA
    PS_FRONT="${PS_FRONT:-0.6}"
    export PS_FRONT
else
    unset BOND_DIH_OVERLAY1 BOND_DIH_OVERLAY2 BOND_DIH_OVERLAY3 PS_FRONT
fi

W=4 H=4 RELH1=0.33 RELH2=0.33 RELH3=0.34 \
MLEFT=0.12 \
YLABEL_OFFSETX=1.2 Y1LABEL_OFFSET=0.4 Y2LABEL_OFFSET=-0.7 Y3LABEL_OFFSET=-0.7 \
XMIN=-1 XMAX=201 Y1MIN="$Y1MIN" Y1MAX="$Y1MAX" Y2MIN="$Y2MIN" Y2MAX="$Y2MAX" Y3MIN="$Y3MIN" Y3MAX="$Y3MAX" \
DIHEDRAL_TO3602=0 DIHEDRAL_TO3602B=0 DIHEDRAL_TO3603=0 DIHEDRAL_TO3603B=0 \
XTIC_STEP=50 YTIC_STEP1="$YTIC_STEP1" YTIC_STEP2="$YTIC_STEP2" YTIC_STEP3="$YTIC_STEP3" \
SHADEDERRORS1=0 \
PLOTMODE='POINTS' PLOTMODE2='LINES' \
PLOTMODE_DIH='POINTS' PLOTMODEB_DIH='LINES' \
LW1=3 LW2=3 LWD2=3 LWD2B=3 LWD3=3 LWD3B=3 \
EBLW1=3 EBLW2=3 EBLW3=3 \
COL1B='#000000' COL2B='#1a4480' COL3B='#666666' \
SHOW_KEY=0 \
OUTBASE="$OUTBASE" \
XLABEL='$t$ (fs)' \
Y1LABEL='\ce{C1-C6} (\AA)' \
Y2LABEL='$\phi_{\ce{C1C2C5C6}}\\ (^\circ)$' \
Y3LABEL='$\phi_{\ce{C2C3C4C5}}\\ (^\circ)$' \
"$REPO_ROOT/scripts/bash/plot_bond_dihedral_3stack.sh" \
    "$BOND_CSV" "$VMD_BOND" \
    "$DIH1_CSV" "$DIH2_CSV" \
    "$VMD_DIH1" "$VMD_DIH2" \
    "$PDF_OUT" "$TIME_FILE"

for ext in tex aux log; do
    if [[ -f "${REPO_ROOT}/${OUTBASE}.${ext}" ]]; then
        mv -f "${REPO_ROOT}/${OUTBASE}.${ext}" "$ANALYSIS1/"
    fi
done
rm -f "${REPO_ROOT}/${OUTBASE}.pdf"

echo "Wrote: $PDF_OUT"
