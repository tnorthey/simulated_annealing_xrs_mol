#!/usr/bin/env python3
"""Sanity checks on a trajectory results directory, using the SA code's own IAM:
(1) chi2 of the target geometry against TARGET_FUNCTION_<tt>.dat is ~0 (the targets are
    made with the fit's own forward model);
(2) chi2 recomputed for sampled stored structures matches the chi2 in their file names.
%DeltaI = 100 * excitation * (I - I_ref) / I_ref with I_ref from the config's
reference_xyz_file; chi2 = mean over q of the squared %DeltaI difference.

Usage: check_trajectory_chi2.py RESULTS_DIR FRAME[,FRAME...] [N_PER_FRAME]
"""
import glob
import os
import random
import sys
import tomllib

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)
os.chdir(REPO)
import modules.mol as mol  # noqa: E402
import modules.x as xray  # noqa: E402

res = sys.argv[1]
frames = [int(f) for f in sys.argv[2].split(",")]
n_per = int(sys.argv[3]) if len(sys.argv) > 3 else 5
cfg_path = sorted(glob.glob(os.path.join(res, "provenance", "*", "input.toml")))[0]
cfg = tomllib.load(open(cfg_path, "rb"))


def find(d, key):
    if isinstance(d, dict):
        for k, v in d.items():
            if k == key:
                return v
            r = find(v, key)
            if r is not None:
                return r
    return None


inelastic = bool(find(cfg, "inelastic_bool"))
exc = float(find(cfg, "excitation_factor") or 1.0)
ref_file = find(cfg, "reference_xyz_file")
m, x = mol.Xyz(), xray.Xray()
_, _, atoms, ref_xyz = m.read_xyz(ref_file)
Z = [m.periodic_table(a) for a in atoms]
random.seed(0)
worst = 0.0
for t in frames:
    tf = np.loadtxt(os.path.join(res, "TARGET_FUNCTION_%02d.dat" % t))
    q, target = tf[:, 0], tf[:, 1]
    compton = x.compton_spline(Z, q)
    i0 = x.iam_calc(Z, ref_xyz, q, inelastic=inelastic, compton_array=compton)[0]

    def pcd(xyz):
        i = x.iam_calc(Z, xyz, q, inelastic=inelastic, compton_array=compton)[0]
        return 100.0 * exc * (i - i0) / i0

    _, _, _, txyz = m.read_xyz(os.path.join(res, "%02d_target.xyz" % t))
    chi2_t = float(np.mean((pcd(txyz) - target) ** 2))
    files = glob.glob(os.path.join(res, "%02d_[0-9]*.xyz" % t))
    sample = random.sample(files, min(n_per, len(files)))
    rel = [0.0]
    for f in sample:
        _, _, _, xyz = m.read_xyz(f)
        stored = float(open(f).read().split("\n")[1].split()[0])
        chi2 = float(np.mean((pcd(xyz) - target) ** 2))
        rel.append(abs(chi2 - stored) / max(stored, 1e-12))
    worst = max(worst, max(rel))
    print(f"frame {t:02d}: chi2(target) = {chi2_t:.2e}; {len(sample)} stored structures, "
          f"max |chi2_recomputed - chi2_stored| / chi2_stored = {max(rel):.2e}")
print(f"config {cfg_path}: inelastic={inelastic} excitation={exc} reference={ref_file}; "
      f"worst relative difference {worst:.2e}")
