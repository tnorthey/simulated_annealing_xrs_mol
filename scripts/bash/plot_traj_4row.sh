#!/usr/bin/env bash
# Four-row trajectory figure (C1-C6, two torsions, chi2) from a frames CSV written by
# scripts/python/trajectory_diagnostics.py analyse.
#
# Usage: scripts/bash/plot_traj_4row.sh FRAMES_CSV OUT_PDF
# Axis ranges and tick steps are computed from the CSV (range ends half a tick step
# beyond the data, so no tick label sits on a panel boundary); any of these can be set
# in the environment instead: Y1MIN Y1MAX YTIC1 Y2MIN Y2MAX YTIC2 Y3MIN Y3MAX YTIC3
# Y4MIN Y4MAX. RANGE_FROM (space-separated CSVs) computes the ranges from several runs, so
# that figures of different seeds share their axes. Other optional env: SHADE_LO SHADE_HI (fs) W H SINGLE_ALPHA
# NAME_SINGLE NAME_MULTI NAME_TARGET; PYTHON (default: python3 with numpy and pandas).
# Requires gnuplot 6 (named columns, keyentry) and pdflatex.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CSV="$(realpath "${1:?usage: $0 FRAMES_CSV OUT_PDF}")"
OUT="$(realpath -m "${2:?usage: $0 FRAMES_CSV OUT_PDF}")"
PYTHON="${PYTHON:-python3}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# shellcheck disable=SC2086
auto_ranges="$("$PYTHON" - ${RANGE_FROM:-"$CSV"} <<'EOF'
import math
import sys

import numpy as np
import pandas as pd

df = pd.concat([pd.read_csv(f) for f in sys.argv[1:]], ignore_index=True)


def nice_step(span, n=4):
    raw = span / n
    mag = 10.0 ** math.floor(math.log10(raw))
    r = raw / mag
    return (1 if r < 1.5 else 2 if r < 3.5 else 5 if r < 7.5 else 10) * mag


def linear(target, single, multi, sd):
    m, s = df[multi].to_numpy(float), df[sd].to_numpy(float)
    lo = np.nanmin(np.r_[df[target], df[single], m - s])
    hi = np.nanmax(np.r_[df[target], df[single], m + s])
    step = nice_step(hi - lo)
    return ((math.floor(lo / step - 0.5) + 0.5) * step,
            (math.ceil(hi / step + 0.5) - 0.5) * step, step)


rows = [("r16", "target_r16", "single_r16_mean", "multi_r16_mean", "multi_r16_sd")]
for t in ("phi1256", "phi2345"):
    rows.append((t, f"target_{t}_unwrapped", f"single_{t}_mean_unwrapped",
                 f"multi_{t}_mean_unwrapped", f"multi_{t}_sd"))
out = []
for i, (_, *cols) in enumerate(rows, start=1):
    lo, hi, step = linear(*cols)
    out += [f"Y{i}MIN={lo:.6g}", f"Y{i}MAX={hi:.6g}", f"YTIC{i}={step:.6g}"]
chi = np.r_[df["single_chi2_median"], df["multi_chi2_median"], df["chi2_adj"]]
chi = np.log10(chi[np.isfinite(chi) & (chi > 0)])
out += [f"Y4MIN={10 ** (math.floor(chi.min() - 0.5) + 0.5):.6g}",
        f"Y4MAX={10 ** (math.ceil(chi.max() + 0.5) - 0.5):.6g}"]
print("\n".join(out))
EOF
)"

vars="DATA='${CSV}';OUTBASE='${TMP}/fig';"
while IFS='=' read -r k v; do
    vars+="${k}=${!k:-$v};"
done <<< "$auto_ranges"
for k in SHADE_LO SHADE_HI W H SINGLE_ALPHA; do
    if [[ -n "${!k:-}" ]]; then vars+="${k}=${!k};"; fi
done
for k in NAME_SINGLE NAME_MULTI NAME_TARGET; do
    if [[ -n "${!k:-}" ]]; then vars+="${k}='${!k}';"; fi
done
gnuplot -e "$vars" "$REPO_ROOT/scripts/gnuplot/plot_traj_4row_tex.gp"
(cd "$TMP" && pdflatex -interaction=nonstopmode -halt-on-error fig.tex > fig.log 2>&1) || {
    echo "ERROR: pdflatex failed; log:" >&2
    tail -30 "$TMP/fig.log" >&2
    exit 1
}
cp "$TMP/fig.pdf" "$OUT"
echo "Wrote $OUT"
echo "$vars" | tr ';' '\n' | grep -E '^(Y[0-9]|YTIC)' | paste -sd' ' -
