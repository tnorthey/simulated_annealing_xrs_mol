#!/usr/bin/env bash
# %DeltaI(q,t) surface panels of the target trajectories, as fitted by SA
# (ground-state reference xyz/chd_reference.xyz, t = 0..200 fs in 2.67 fs frames).
#
# Usage: scripts/bash/make_target_traj_maps.sh OUT_DIR
# Writes OUT_DIR/target_traj{090,094}_surf_plot_overlay_gsref.png.
# The molecule renders come from xyz/target_traj09X/surf_plot_molecule_layer.png
# (extracted from the first published panels with composite_molecule_layer.py).
# Needs octave and the conda env with numpy/scipy/PIL.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR="$(cd "${1:?usage: $0 OUT_DIR}" && pwd)"
PYTHON="${PYTHON:-python3}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
cd "$REPO_ROOT"
for spec in "090 -20 30" "094 -35 60"; do
    read -r traj cmin cmax <<<"$spec"
    "$PYTHON" scripts/python/target_traj_pcd_map.py \
        --targets "xyz/target_traj${traj}" --out "xyz/target_traj${traj}/pcd_gs_ref.dat"
    (cd scripts/octave && QT_QPA_PLATFORM=offscreen octave --no-gui --quiet --eval \
        "target_traj_surf_plot('../../xyz/target_traj${traj}/pcd_gs_ref.dat','$TMP/surf_${traj}.png',${cmin},${cmax},false)")
    "$PYTHON" -c "from PIL import Image; Image.open('$TMP/surf_${traj}.png').crop((0, 0, 1744, 1308)).save('$TMP/surf_${traj}_c.png')"
    "$PYTHON" scripts/python/composite_molecule_layer.py composite \
        --base "$TMP/surf_${traj}_c.png" \
        --layer "xyz/target_traj${traj}/surf_plot_molecule_layer.png" \
        --out "$OUT_DIR/target_traj${traj}_surf_plot_overlay_gsref.png"
done
