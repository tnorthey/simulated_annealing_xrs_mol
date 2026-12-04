#!/usr/bin/env bash
# Three-stack figure: bond (mean±SD vs optional VMD) + two dihedral CSV panels.
# Run from repo root, or use absolute paths.
#
# Usage:
#   ./scripts/bash/plot_bond_dihedral_3stack.sh <bond_stats.csv> <vmd_bond.dat|-> <dihedral1.csv> <dihedral2.csv> \
#       [dihedral1_expected.csv] [dihedral2_expected.csv] [output.pdf] [time.dat]
#
# bond_stats.csv: comma-separated header, then time_fs, mean, std (first three columns used).
# vmd_bond.dat:   two whitespace columns (time, bond). Use "-" or "none" to omit VMD on panel 1.
# dihedral*.csv:  comma CSV with header; same transforms as plot_csv_stddev_2stack_tex.gp (see that script).
#
# Optional second curves on dihedral panels (expected/reference):
# - positional: dihedral1_expected.csv dihedral2_expected.csv
# - or env (absolute or repo-relative): BOND_DIH_DATA2B=/path/to/ref2.csv  BOND_DIH_DATA3B=/path/to/ref3.csv
#
# Optional external time column for ALL panels:
#   6th argument, or TIME_PLOT_FILE=/path/to/time.dat
# The file must have exactly 1 column of times (first field per line is used) and
# must match the number of data rows in:
# - bond stats CSV (excluding its header)
# - VMD bond .dat (if present)
# - dihedral1.csv (excluding header) and dihedral2.csv (excluding header)
# - dihedral ref files (DATA2B/DATA3B) if provided
# - overlay files below, if provided
#
# Optional overlay series (same schema as the primary results, drawn by gnuplot
# with OVERLAY_ALPHA, default 0.65). Absolute or repo-relative:
#   BOND_DIH_OVERLAY1=/path/to/bond_stats.csv
#   BOND_DIH_OVERLAY2=/path/to/dihedral1.csv
#   BOND_DIH_OVERLAY3=/path/to/dihedral2.csv
#
# Requires: gnuplot 5.4+, pdflatex

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

GP="${ROOT}/scripts/gnuplot/plot_bond_vmd_dihedral_dihedral_3stack_tex.gp"
# You can override OUTBASE/figure size/labels/etc by setting env vars inline:
#   OUTBASE=myfig W=3 H=4 RELH1=0.25 RELH2=0.4 RELH3=0.35 ./scripts/bash/plot_bond_dihedral_3stack.sh ...
OUTBASE="${OUTBASE:-figure_bond_dihedral_3stack}"

CSV_IN="${1:?bond stats CSV required}"
VMD_IN="${2:?VMD bond .dat or - required}"
D2_IN="${3:?dihedral CSV 1 required}"
D3_IN="${4:?dihedral CSV 2 required}"
shift 4

# Remaining args are optional and order-dependent:
#   [D2B] [D3B] [OUT_PDF] [TIME_IN]
OUT_PDF="bond_dihedral_3stack.pdf"
TIME_IN="${TIME_PLOT_FILE:-}"
D2B_POS=""
D3B_POS=""

is_pdf() { [[ "${1:-}" == *.pdf ]]; }

if [[ -n "${1:-}" && -f "$1" ]] && ! is_pdf "$1"; then
  D2B_POS="$1"
  shift
fi
if [[ -n "${1:-}" && -f "$1" ]] && ! is_pdf "$1"; then
  D3B_POS="$1"
  shift
fi
if [[ -n "${1:-}" ]]; then
  OUT_PDF="$1"
  shift
fi
if [[ -n "${1:-}" ]]; then
  TIME_IN="$1"
  shift
fi
if [[ -n "${1:-}" ]]; then
  echo "ERROR: too many arguments. See header usage." >&2
  exit 1
fi

TMP_WS="${ROOT}/scripts/gnuplot/_tmp_bond3stack_mean_std_ws.dat"
TMP_RETIME_STATS="${ROOT}/scripts/gnuplot/_tmp_bond3stack_retime_stats.dat"
TMP_RETIME_VMD="${ROOT}/scripts/gnuplot/_tmp_bond3stack_retime_vmd.dat"
TMP_TIME_NORM="${ROOT}/scripts/gnuplot/_tmp_bond3stack_time_col.dat"
TMP_RETIME_D2="${ROOT}/scripts/gnuplot/_tmp_bond3stack_retime_d2.csv"
TMP_RETIME_D3="${ROOT}/scripts/gnuplot/_tmp_bond3stack_retime_d3.csv"
TMP_RETIME_D2B="${ROOT}/scripts/gnuplot/_tmp_bond3stack_retime_d2b.csv"
TMP_RETIME_D3B="${ROOT}/scripts/gnuplot/_tmp_bond3stack_retime_d3b.csv"
TMP_NORM_D2="${ROOT}/scripts/gnuplot/_tmp_bond3stack_norm_d2.csv"
TMP_NORM_D3="${ROOT}/scripts/gnuplot/_tmp_bond3stack_norm_d3.csv"
TMP_NORM_D2B="${ROOT}/scripts/gnuplot/_tmp_bond3stack_norm_d2b.csv"
TMP_NORM_D3B="${ROOT}/scripts/gnuplot/_tmp_bond3stack_norm_d3b.csv"
TMP_OVERLAY_WS="${ROOT}/scripts/gnuplot/_tmp_bond3stack_overlay_ws.dat"
TMP_RETIME_OVERLAY="${ROOT}/scripts/gnuplot/_tmp_bond3stack_retime_overlay.dat"
TMP_NORM_D2O="${ROOT}/scripts/gnuplot/_tmp_bond3stack_norm_d2o.csv"
TMP_NORM_D3O="${ROOT}/scripts/gnuplot/_tmp_bond3stack_norm_d3o.csv"
TMP_RETIME_D2O="${ROOT}/scripts/gnuplot/_tmp_bond3stack_retime_d2o.csv"
TMP_RETIME_D3O="${ROOT}/scripts/gnuplot/_tmp_bond3stack_retime_d3o.csv"

if [[ "$CSV_IN" != /* ]]; then CSV_IN="${ROOT}/${CSV_IN}"; fi
if [[ "$VMD_IN" != /* && "$VMD_IN" != "-" && "$VMD_IN" != "none" ]]; then VMD_IN="${ROOT}/${VMD_IN}"; fi
if [[ "$D2_IN" != /* ]]; then D2_IN="${ROOT}/${D2_IN}"; fi
if [[ "$D3_IN" != /* ]]; then D3_IN="${ROOT}/${D3_IN}"; fi
if [[ "$OUT_PDF" != /* ]]; then OUT_PDF="${ROOT}/${OUT_PDF}"; fi
if [[ -n "$TIME_IN" && "$TIME_IN" != /* ]]; then TIME_IN="${ROOT}/${TIME_IN}"; fi

DATA2B_ARG=""
DATA3B_ARG=""
DATA2B_FILE=""
DATA3B_FILE=""
if [[ -n "${BOND_DIH_DATA2B:-}" ]]; then
  _d2b="$BOND_DIH_DATA2B"
  [[ "$_d2b" == /* ]] || _d2b="${ROOT}/${_d2b}"
  DATA2B_FILE="$_d2b"
  DATA2B_ARG="DATA2B='${_d2b}';"
fi
if [[ -n "${BOND_DIH_DATA3B:-}" ]]; then
  _d3b="$BOND_DIH_DATA3B"
  [[ "$_d3b" == /* ]] || _d3b="${ROOT}/${_d3b}"
  DATA3B_FILE="$_d3b"
  DATA3B_ARG="DATA3B='${_d3b}';"
fi

# Positional dihedral expected files override env if provided.
if [[ -n "$D2B_POS" ]]; then
  [[ "$D2B_POS" == /* ]] || D2B_POS="${ROOT}/${D2B_POS}"
  DATA2B_FILE="$D2B_POS"
  DATA2B_ARG="DATA2B='${DATA2B_FILE}';"
fi
if [[ -n "$D3B_POS" ]]; then
  [[ "$D3B_POS" == /* ]] || D3B_POS="${ROOT}/${D3B_POS}"
  DATA3B_FILE="$D3B_POS"
  DATA3B_ARG="DATA3B='${DATA3B_FILE}';"
fi

abs_path() {
  local p=$1
  if [[ "$p" == /* ]]; then
    printf '%s\n' "$p"
  else
    printf '%s\n' "${ROOT}/${p}"
  fi
}

OVERLAY1_FILE=""
OVERLAY2_FILE=""
OVERLAY3_FILE=""
if [[ -n "${BOND_DIH_OVERLAY1:-}" ]]; then
  OVERLAY1_FILE="$(abs_path "$BOND_DIH_OVERLAY1")"
fi
if [[ -n "${BOND_DIH_OVERLAY2:-}" ]]; then
  OVERLAY2_FILE="$(abs_path "$BOND_DIH_OVERLAY2")"
fi
if [[ -n "${BOND_DIH_OVERLAY3:-}" ]]; then
  OVERLAY3_FILE="$(abs_path "$BOND_DIH_OVERLAY3")"
fi
if [[ -n "${OVERLAY_ALPHA:-}" ]]; then
  if ! awk -v a="$OVERLAY_ALPHA" 'BEGIN { exit !(a ~ /^([0-9]+([.][0-9]+)?|[.][0-9]+)$/ && a+0 >= 0 && a+0 <= 1) }'; then
    echo "ERROR: OVERLAY_ALPHA must be a number between 0 and 1 (got $OVERLAY_ALPHA)" >&2
    exit 1
  fi
fi

if [[ ! -s "$CSV_IN" ]]; then echo "ERROR: bond CSV not found or empty: $CSV_IN" >&2; exit 1; fi
if [[ ! -s "$D2_IN" ]]; then echo "ERROR: dihedral CSV 1 not found or empty: $D2_IN" >&2; exit 1; fi
if [[ ! -s "$D3_IN" ]]; then echo "ERROR: dihedral CSV 2 not found or empty: $D3_IN" >&2; exit 1; fi

looks_like_vmd() {
  local f=$1
  local line nf
  read -r line < "$f" || return 1
  [[ "$line" != *","* ]] || return 1
  nf=$(awk '{print NF}' <<< "$line" | tr -d '\r')
  [[ ${nf:-0} -eq 2 ]]
}
looks_like_stats_csv() {
  local f=$1
  local line nf
  read -r line < "$f" || return 1
  [[ "$line" == *","* ]] || return 1
  nf=$(awk -F, '{print NF}' <<< "$line" | tr -d '\r\n')
  [[ ${nf:-0} -ge 3 ]]
}

csv_first_field_is_number() {
  # Returns 0 if first CSV field on first non-empty line is numeric.
  # Accepts integers / decimals / scientific notation.
  local f=$1
  tr -d "\r" < "$f" | awk -F',' '
    /^[[:space:]]*$/ { next }
    {
      x=$1
      gsub(/^[[:space:]]+|[[:space:]]+$/,"",x)
      if (x ~ /^[-+]?[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?$/) found=1
      exit
    }
    END { exit (found ? 0 : 1) }
  '
}

count_csv_rows_maybe_header() {
  # Count data rows in a CSV; skip header iff first field is non-numeric.
  local f=$1
  if csv_first_field_is_number "$f"; then
    tr -d '\r' < "$f" | awk 'NF{n++} END{print n+0}'
  else
    tail -n +2 "$f" | tr -d '\r' | awk 'NF{n++} END{print n+0}'
  fi
}

retime_csv_with_time() {
  # Rewrite CSV with time column replaced by TMP_TIME_NORM (1 col).
  # Preserves header if present; otherwise writes no header.
  local in_csv=$1
  local out_csv=$2
  local header body
  if csv_first_field_is_number "$in_csv"; then
    paste -d',' "$TMP_TIME_NORM" <(tr -d '\r' < "$in_csv" | cut -d',' -f2-) > "$out_csv"
  else
    header=$(head -n 1 "$in_csv" | tr -d '\r')
    {
      echo "$header" | awk -F, 'BEGIN{OFS=","} { $1="time"; print }'
      paste -d',' "$TMP_TIME_NORM" <(tail -n +2 "$in_csv" | tr -d '\r' | cut -d',' -f2-)
    } > "$out_csv"
  fi
}

file_has_comma_csv() {
  # 0 if first non-empty line contains a comma.
  local f=$1
  tr -d "\r" < "$f" | awk '
    /^[[:space:]]*$/ { next }
    { if (index($0, ",")>0) ok=1; exit }
    END { exit (ok ? 0 : 1) }
  '
}

normalize_dihedral_to_csv3() {
  # Convert whitespace .dat or comma CSV into a comma CSV with header and 3 cols: time,mean,std.
  # - If input is comma CSV, it is copied as-is.
  # - If input is whitespace:
  #     - 2 cols => std set to 0
  #     - 3+ cols => take first 3
  local in_f=$1
  local out_f=$2
  if file_has_comma_csv "$in_f"; then
    cp -f "$in_f" "$out_f"
    return 0
  fi
  {
    echo "time,mean,std"
    tr -d "\r" < "$in_f" | awk '
      /^[[:space:]]*$/ { next }
      NF>=3 { print $1 "," $2 "," $3; next }
      NF==2 { print $1 "," $2 ",0"; next }
    '
  } > "$out_f"
}

vmd_first_row_is_numeric_2col() {
  # Returns 0 if first non-empty line looks like: <num> <num>
  local f=$1
  tr -d "\r" < "$f" | awk '
    /^[[:space:]]*$/ { next }
    {
      x=$1; y=$2
      if (x ~ /^[-+]?[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?$/ && y ~ /^[-+]?[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?$/) ok=1
      exit
    }
    END { exit (ok ? 0 : 1) }
  '
}

# Normalize dihedral inputs to comma CSV with 3 columns so gnuplot panel 2/3 parsing is consistent
# even when you pass whitespace .dat files.
normalize_dihedral_to_csv3 "$D2_IN" "$TMP_NORM_D2"
normalize_dihedral_to_csv3 "$D3_IN" "$TMP_NORM_D3"
D2_IN="$TMP_NORM_D2"
D3_IN="$TMP_NORM_D3"
if [[ -n "$DATA2B_FILE" ]]; then
  normalize_dihedral_to_csv3 "$DATA2B_FILE" "$TMP_NORM_D2B"
  DATA2B_FILE="$TMP_NORM_D2B"
  DATA2B_ARG="DATA2B='${DATA2B_FILE}';"
fi
if [[ -n "$DATA3B_FILE" ]]; then
  normalize_dihedral_to_csv3 "$DATA3B_FILE" "$TMP_NORM_D3B"
  DATA3B_FILE="$TMP_NORM_D3B"
  DATA3B_ARG="DATA3B='${DATA3B_FILE}';"
fi
if [[ -n "$OVERLAY2_FILE" ]]; then
  if [[ ! -s "$OVERLAY2_FILE" ]]; then echo "ERROR: dihedral overlay 1 not found or empty: $OVERLAY2_FILE" >&2; exit 1; fi
  normalize_dihedral_to_csv3 "$OVERLAY2_FILE" "$TMP_NORM_D2O"
  OVERLAY2_FILE="$TMP_NORM_D2O"
fi
if [[ -n "$OVERLAY3_FILE" ]]; then
  if [[ ! -s "$OVERLAY3_FILE" ]]; then echo "ERROR: dihedral overlay 2 not found or empty: $OVERLAY3_FILE" >&2; exit 1; fi
  normalize_dihedral_to_csv3 "$OVERLAY3_FILE" "$TMP_NORM_D3O"
  OVERLAY3_FILE="$TMP_NORM_D3O"
fi

count_vmd_rows_maybe_header() {
  # Count data rows in whitespace 2-col file; skip header if first row non-numeric.
  local f=$1
  if vmd_first_row_is_numeric_2col "$f"; then
    tr -d "\r" < "$f" | awk 'NF{n++} END{print n+0}'
  else
    tail -n +2 "$f" | tr -d "\r" | awk 'NF{n++} END{print n+0}'
  fi
}

retime_vmd_with_time() {
  # Replace column 1 in whitespace 2-col file by TMP_TIME_NORM, preserving column 2.
  # If file has a non-numeric first row, skip it (header).
  local in_dat=$1
  local out_dat=$2
  if vmd_first_row_is_numeric_2col "$in_dat"; then
    paste -d' ' "$TMP_TIME_NORM" <(tr -d "\r" < "$in_dat" | awk 'NF { print $2 }') > "$out_dat"
  else
    paste -d' ' "$TMP_TIME_NORM" <(tail -n +2 "$in_dat" | tr -d "\r" | awk 'NF { print $2 }') > "$out_dat"
  fi
}

if [[ "$VMD_IN" != "-" && "$VMD_IN" != "none" ]]; then
  if looks_like_vmd "$CSV_IN" && looks_like_stats_csv "$VMD_IN"; then
    echo "NOTE: treating first file as VMD and second as bond stats CSV (swapped). Correct order: bond_stats.csv vmd.dat ..." >&2
    _tmp=$CSV_IN
    CSV_IN=$VMD_IN
    VMD_IN=$_tmp
  fi
fi

tail -n +2 "$CSV_IN" | tr -d '\r' | awk -F',' 'NF>=3 {gsub(/^[ \t]+|[ \t]+$/,"",$1); print $1, $2, $3}' > "$TMP_WS"
if [[ ! -s "$TMP_WS" ]]; then
  echo "ERROR: no bond data rows after header in: $CSV_IN" >&2
  exit 1
fi

PLOT_DATA1="$TMP_WS"
PLOT_VMD=""
PLOT_D2="$D2_IN"
PLOT_D3="$D3_IN"
PLOT_D2B=""
PLOT_D3B=""
PLOT_O1=""
PLOT_O2=""
PLOT_O3=""
if [[ -n "$OVERLAY1_FILE" ]]; then
  if [[ ! -s "$OVERLAY1_FILE" ]]; then echo "ERROR: bond overlay CSV not found or empty: $OVERLAY1_FILE" >&2; exit 1; fi
  tail -n +2 "$OVERLAY1_FILE" | tr -d '\r' | awk -F',' 'NF>=3 {gsub(/^[ \t]+|[ \t]+$/,"",$1); print $1, $2, $3}' > "$TMP_OVERLAY_WS"
  if [[ ! -s "$TMP_OVERLAY_WS" ]]; then
    echo "ERROR: no bond overlay data rows after header in: $OVERLAY1_FILE" >&2
    exit 1
  fi
  PLOT_O1="$TMP_OVERLAY_WS"
fi
if [[ -n "$OVERLAY2_FILE" ]]; then PLOT_O2="$OVERLAY2_FILE"; fi
if [[ -n "$OVERLAY3_FILE" ]]; then PLOT_O3="$OVERLAY3_FILE"; fi
if [[ "$VMD_IN" != "-" && "$VMD_IN" != "none" ]]; then
  if [[ ! -s "$VMD_IN" ]]; then echo "ERROR: VMD file not found or empty: $VMD_IN" >&2; exit 1; fi
  PLOT_VMD="$VMD_IN"
fi
if [[ -n "$DATA2B_FILE" ]]; then
  if [[ ! -s "$DATA2B_FILE" ]]; then echo "ERROR: dihedral DATA2B not found or empty: $DATA2B_FILE" >&2; exit 1; fi
  PLOT_D2B="$DATA2B_FILE"
fi
if [[ -n "$DATA3B_FILE" ]]; then
  if [[ ! -s "$DATA3B_FILE" ]]; then echo "ERROR: dihedral DATA3B not found or empty: $DATA3B_FILE" >&2; exit 1; fi
  PLOT_D3B="$DATA3B_FILE"
fi

if [[ -n "$TIME_IN" ]]; then
  if [[ ! -s "$TIME_IN" ]]; then echo "ERROR: time file not found or empty: $TIME_IN" >&2; exit 1; fi
  # Normalize time column:
  # - drop CRLF (\r)
  # - drop blank / whitespace-only lines
  # - take first field per line
  tr -d '\r' < "$TIME_IN" | awk '!/^[[:space:]]*$/ { print $1 }' > "$TMP_TIME_NORM"
  if [[ ! -s "$TMP_TIME_NORM" ]]; then echo "ERROR: no time values in: $TIME_IN" >&2; exit 1; fi
  nt=$(awk 'NF{n++} END{print n+0}' "$TMP_TIME_NORM")
  ns=$(awk 'NF{n++} END{print n+0}' "$TMP_WS")
  nd2=$(count_csv_rows_maybe_header "$D2_IN")
  nd3=$(count_csv_rows_maybe_header "$D3_IN")
  if [[ "$nt" -ne "$ns" || "$nt" -ne "$nd2" || "$nt" -ne "$nd3" ]]; then
    echo "ERROR: time file line count ($nt) must match bond stats ($ns) and dihedral CSV rows (d2=$nd2 d3=$nd3)." >&2
    exit 1
  fi
  if [[ -n "$PLOT_D2B" ]]; then
    nd2b=$(count_csv_rows_maybe_header "$PLOT_D2B")
    if [[ "$nt" -ne "$nd2b" ]]; then
      echo "ERROR: time file line count ($nt) must match DATA2B rows ($nd2b)." >&2
      exit 1
    fi
  fi
  if [[ -n "$PLOT_D3B" ]]; then
    nd3b=$(count_csv_rows_maybe_header "$PLOT_D3B")
    if [[ "$nt" -ne "$nd3b" ]]; then
      echo "ERROR: time file line count ($nt) must match DATA3B rows ($nd3b)." >&2
      exit 1
    fi
  fi
  if [[ -n "$PLOT_O1" ]]; then
    no1=$(awk 'NF{n++} END{print n+0}' "$PLOT_O1")
    if [[ "$nt" -ne "$no1" ]]; then
      echo "ERROR: time file line count ($nt) must match bond overlay rows ($no1)." >&2
      exit 1
    fi
  fi
  if [[ -n "$PLOT_O2" ]]; then
    no2=$(count_csv_rows_maybe_header "$PLOT_O2")
    if [[ "$nt" -ne "$no2" ]]; then
      echo "ERROR: time file line count ($nt) must match dihedral overlay 1 rows ($no2)." >&2
      exit 1
    fi
  fi
  if [[ -n "$PLOT_O3" ]]; then
    no3=$(count_csv_rows_maybe_header "$PLOT_O3")
    if [[ "$nt" -ne "$no3" ]]; then
      echo "ERROR: time file line count ($nt) must match dihedral overlay 2 rows ($no3)." >&2
      exit 1
    fi
  fi
  if [[ -n "$PLOT_VMD" ]]; then
    nv=$(count_vmd_rows_maybe_header "$PLOT_VMD")
    if [[ "$nt" -ne "$ns" || "$nt" -ne "$nv" ]]; then
      echo "ERROR: time file line count ($nt) must match bond stats ($ns) and VMD ($nv)." >&2
      exit 1
    fi
    paste -d' ' "$TMP_TIME_NORM" <(awk '{ print $2, $3 }' "$TMP_WS") > "$TMP_RETIME_STATS"
    retime_vmd_with_time "$PLOT_VMD" "$TMP_RETIME_VMD"
    PLOT_DATA1="$TMP_RETIME_STATS"
    PLOT_VMD="$TMP_RETIME_VMD"
  else
    if [[ "$nt" -ne "$ns" ]]; then
      echo "ERROR: time file line count ($nt) must match bond stats ($ns) when VMD is omitted." >&2
      exit 1
    fi
    paste -d' ' "$TMP_TIME_NORM" <(awk '{ print $2, $3 }' "$TMP_WS") > "$TMP_RETIME_STATS"
    PLOT_DATA1="$TMP_RETIME_STATS"
  fi

  # Retimed dihedral CSVs: replace column 1 by TIME_IN; preserve header if present.
  retime_csv_with_time "$D2_IN" "$TMP_RETIME_D2"
  retime_csv_with_time "$D3_IN" "$TMP_RETIME_D3"
  PLOT_D2="$TMP_RETIME_D2"
  PLOT_D3="$TMP_RETIME_D3"
  if [[ -n "$PLOT_D2B" ]]; then
    retime_csv_with_time "$PLOT_D2B" "$TMP_RETIME_D2B"
    PLOT_D2B="$TMP_RETIME_D2B"
  fi
  if [[ -n "$PLOT_D3B" ]]; then
    retime_csv_with_time "$PLOT_D3B" "$TMP_RETIME_D3B"
    PLOT_D3B="$TMP_RETIME_D3B"
  fi
  if [[ -n "$PLOT_O1" ]]; then
    paste -d' ' "$TMP_TIME_NORM" <(awk '{ print $2, $3 }' "$PLOT_O1") > "$TMP_RETIME_OVERLAY"
    PLOT_O1="$TMP_RETIME_OVERLAY"
  fi
  if [[ -n "$PLOT_O2" ]]; then
    retime_csv_with_time "$PLOT_O2" "$TMP_RETIME_D2O"
    PLOT_O2="$TMP_RETIME_D2O"
  fi
  if [[ -n "$PLOT_O3" ]]; then
    retime_csv_with_time "$PLOT_O3" "$TMP_RETIME_D3O"
    PLOT_O3="$TMP_RETIME_D3O"
  fi

  if [[ -n "$PLOT_D2B" ]]; then DATA2B_ARG="DATA2B='${PLOT_D2B}';"; fi
  if [[ -n "$PLOT_D3B" ]]; then DATA3B_ARG="DATA3B='${PLOT_D3B}';"; fi

  echo "NOTE: x-axis values taken from: $TIME_IN" >&2
fi

VMD_GP="''"
if [[ -n "$PLOT_VMD" ]]; then VMD_GP="'${PLOT_VMD}'"; fi

# Auto-enable mhchem if labels use \ce{...} and LATEX_HEADER wasn't provided.
if [[ ! ${LATEX_HEADER+x} ]]; then
  if [[ "${XLABEL-}${Y1LABEL-}${Y2LABEL-}${Y3LABEL-}" == *"\\ce"* ]]; then
    LATEX_HEADER="\\usepackage[version=4]{mhchem}"
  fi
fi

gp_quote() {
  # Quote a string for gnuplot single-quoted assignment.
  # Replaces ' with '\'' (close quote, escaped quote, reopen).
  local s=${1-}
  s=${s//\'/\'\\\'\'}
  printf "'%s'" "$s"
}

gp_add_num() {
  # Add numeric var if set (supports 0).
  local k=$1
  if [[ ${!k+x} ]]; then
    GP_VARS+="${k}=${!k};"
  fi
}

gp_add_str() {
  # Add string var if set (supports empty by presence).
  local k=$1
  if [[ ${!k+x} ]]; then
    GP_VARS+="${k}=$(gp_quote "${!k}");"
  fi
}

GP_VARS=""
# Required inputs (always set)
GP_VARS+="DATA1=$(gp_quote "${PLOT_DATA1}");"
GP_VARS+="DATA_VMD=${VMD_GP};"
GP_VARS+="DATA2=$(gp_quote "${PLOT_D2}");"
GP_VARS+="DATA3=$(gp_quote "${PLOT_D3}");"
GP_VARS+="${DATA2B_ARG}"
GP_VARS+="${DATA3B_ARG}"
if [[ -n "$PLOT_O1" ]]; then GP_VARS+="DATA1O=$(gp_quote "${PLOT_O1}");"; fi
if [[ -n "$PLOT_O2" ]]; then GP_VARS+="DATA2O=$(gp_quote "${PLOT_O2}");"; fi
if [[ -n "$PLOT_O3" ]]; then GP_VARS+="DATA3O=$(gp_quote "${PLOT_O3}");"; fi
GP_VARS+="OUTBASE=$(gp_quote "${OUTBASE}");"

# Pass-through overrides (set these inline before the command, e.g. W=3 H=4 XLABEL='...').
# Figure/layout
gp_add_num W; gp_add_num H
gp_add_num RELH1; gp_add_num RELH2; gp_add_num RELH3
gp_add_num MLEFT; gp_add_num MRIGHT; gp_add_num MBOTTOM; gp_add_num MTOP
gp_add_str FONT
gp_add_str LATEX_HEADER
gp_add_num MIRROR_TICS

# Labels/ticks/ranges
gp_add_str XLABEL
gp_add_str Y1LABEL; gp_add_str Y2LABEL; gp_add_str Y3LABEL
gp_add_num YLABEL_OFFSETX; gp_add_num Y1LABEL_OFFSET; gp_add_num Y2LABEL_OFFSET; gp_add_num Y3LABEL_OFFSET
gp_add_num XTIC_STEP; gp_add_num YTIC_STEP; gp_add_num YTIC_STEP1; gp_add_num YTIC_STEP2; gp_add_num YTIC_STEP3
gp_add_num XMIN; gp_add_num XMAX
gp_add_num Y1MIN; gp_add_num Y1MAX
gp_add_num Y2MIN; gp_add_num Y2MAX
gp_add_num Y3MIN; gp_add_num Y3MAX

# Styles/legend
gp_add_num SHOW_KEY
gp_add_num SHADEDERRORS1; gp_add_num SHADEDERRORS2; gp_add_num SHADEDERRORS2B; gp_add_num SHADEDERRORS3; gp_add_num SHADEDERRORS3B
gp_add_num SHADE_ALPHA
gp_add_num OVERLAY_ALPHA
gp_add_str PLOTMODE; gp_add_str PLOTMODE2
gp_add_str PLOTMODE_DIH; gp_add_str PLOTMODEB_DIH
gp_add_str NAME1; gp_add_str NAME2
gp_add_str NAME2A; gp_add_str NAME2B
gp_add_str NAME3A; gp_add_str NAME3B

gp_add_str COL1; gp_add_str COL2; gp_add_str COL2B; gp_add_str COL3; gp_add_str COL3B
gp_add_num LW1; gp_add_num LW2; gp_add_num PS1; gp_add_num PS2; gp_add_num PT1; gp_add_num PT2
gp_add_num PS_FRONT
gp_add_num LW; gp_add_num LWB; gp_add_num PS; gp_add_num PSB; gp_add_num PT; gp_add_num PTB
gp_add_num LWD2; gp_add_num LWD2B; gp_add_num LWD3; gp_add_num LWD3B
gp_add_num EBLW1; gp_add_num EBLW2; gp_add_num EBLW2B; gp_add_num EBLW3; gp_add_num EBLW3B
gp_add_num PSD2; gp_add_num PSD2B; gp_add_num PSD3; gp_add_num PSD3B
gp_add_num PTD2; gp_add_num PTD2B; gp_add_num PTD3; gp_add_num PTD3B

# Dihedral transforms
gp_add_num DIHEDRAL_DATA_SKIP
gp_add_num DIHEDRAL_OFFSET2; gp_add_num DIHEDRAL_OFFSET2B; gp_add_num DIHEDRAL_OFFSET3; gp_add_num DIHEDRAL_OFFSET3B
gp_add_num DIHEDRAL_NEGATE2; gp_add_num DIHEDRAL_NEGATE2B; gp_add_num DIHEDRAL_NEGATE3; gp_add_num DIHEDRAL_NEGATE3B
gp_add_num DIHEDRAL_TO3602; gp_add_num DIHEDRAL_TO3602B; gp_add_num DIHEDRAL_TO3603; gp_add_num DIHEDRAL_TO3603B

# Bond/VMD time scaling
gp_add_num CSV_TSCALE; gp_add_num CSV_TOFF; gp_add_num VMD_TSCALE; gp_add_num VMD_TOFF
gp_add_num VMD_XCOL; gp_add_num VMD_YCOL

gnuplot -e "$GP_VARS" "$GP"

if ! pdflatex -interaction=nonstopmode -halt-on-error "${OUTBASE}.tex" >"pdflatex_${OUTBASE}.log" 2>&1; then
  echo "ERROR: pdflatex failed. See ${ROOT}/pdflatex_${OUTBASE}.log" >&2
  exit 1
fi
rm -f "pdflatex_${OUTBASE}.log"
cp -f "${OUTBASE}.pdf" "$OUT_PDF"
echo "Wrote: $OUT_PDF"
