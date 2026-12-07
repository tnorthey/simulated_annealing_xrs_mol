#!/usr/bin/env python3
"""Write the %DeltaI(q,t) matrix of a target trajectory exactly as the SA fits see it.

%DeltaI = 100 (I(q,t) / I_ref(q) - 1), IAM with Compton, I_ref from the ground-state
reference geometry, q = linspace(1e-4, 8, 81) as in the fits, 76 frames (2.67 fs).
Output: an 81 x 76 whitespace matrix for scripts/octave/target_traj_surf_plot.m.
"""
import argparse
import os
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)
from modules.mol import Xyz  # noqa: E402
from modules.x import Xray  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--targets", required=True, help="directory with target_<tt>.xyz")
    ap.add_argument("--reference", default=os.path.join(REPO, "xyz", "chd_reference.xyz"))
    ap.add_argument("--frames", type=int, default=76)
    ap.add_argument("--qmax", type=float, default=8.0)
    ap.add_argument("--qlen", type=int, default=81)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    x, m = Xray(), Xyz()
    q = np.linspace(1e-4, args.qmax, args.qlen)

    def iam(path):
        _, _, atoms, xyz = m.read_xyz(path)
        z = [m.periodic_table(a) for a in atoms]
        return x.iam_calc(z, xyz, q, electron_mode=False, inelastic=True,
                          compton_array=x.compton_spline(z, q))[0]

    ref = iam(args.reference)
    pcd = np.column_stack([
        100.0 * (iam(os.path.join(args.targets, "target_%02d.xyz" % t)) / ref - 1.0)
        for t in range(args.frames)
    ])
    np.savetxt(args.out, pcd)
    print(f"{args.out}: shape {pcd.shape}, min {pcd.min():.2f}, max {pcd.max():.2f}")


if __name__ == "__main__":
    main()
