#!/usr/bin/env python3
"""Every number the oriented Ewald-sphere section of the paper quotes, from one results dir.

Usage: ewald_text_numbers.py RESULTS_DIR [--chi2-cut 0.5 | --lowest-quartile]
                             [--target xyz/target_20.xyz]
Reads RESULTS_DIR/20_*.xyz (run_chd_ewald.sh output; comment line: chi^2, RMSD, ...,
field 8 = Phi). RMSD is recomputed here (carbon Kabsch to the target): signal-only (Phi = 0)
CPU fits write 0 in the comment-line RMSD field. Prints the two LaTeX rows of tab:ewald_median_rmsd_c1c6_dihedral and a
labelled checklist: |S|, structures per Phi, chi^2 distribution, and the medians and full
ranges of the carbon Kabsch RMSD, C1-C6 and the two ring torsions for chi^2 < cut.
--lowest-quartile selects the ceil(n/4) lowest-chi^2 structures instead; the cut is then
the midpoint between the last selected chi^2 and the next, printed as [quartile] cut=.
"""
import argparse
import glob
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import xyz_ensemble_stats as xs  # noqa: E402

RING = [0, 1, 2, 3, 4, 5]


def geometry(x):
    return xs.compute_geometry(x, [xs.TEX_BOND],
                               [xs.TEX_DIHEDRAL_C1C2C5C6, xs.TEX_DIHEDRAL_C2C3C4C5])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_dir")
    ap.add_argument("--chi2-cut", type=float, default=0.5)
    ap.add_argument("--lowest-quartile", action="store_true",
                    help="select the ceil(n/4) lowest-chi^2 structures (overrides --chi2-cut)")
    ap.add_argument("--target", default="")
    ap.add_argument("--write-dat", default="",
                    help="also write 'chi2 rmsd' rows (recomputed carbon Kabsch RMSD) here")
    a = ap.parse_args()
    files = [p for p in sorted(glob.glob(os.path.join(a.results_dir, "*.xyz")))
             if not p.endswith(("_target.xyz", "_mean.xyz"))]
    target = a.target or xs.infer_target_path(files)
    if not target:
        raise SystemExit("no target: pass --target")
    files = xs.exclude_target(files, target)
    _n, _at, tx = xs.read_xyz(target)
    rows, phis, rmsd_comment = [], [], []
    for p in files:
        _n, _a, x = xs.read_xyz(p)
        with open(p) as fh:
            fh.readline()
            fields = fh.readline().split()
        phis.append(float(fields[7]) if len(fields) > 7 else float("nan"))
        rmsd_comment.append(float(fields[1]))
        rows.append([float(fields[0]), xs.kabsch_rmsd(x, tx, RING), *geometry(x)])
    arr = np.asarray(rows)
    if a.write_dat:
        np.savetxt(a.write_dat, arr[:, :2], fmt="%.8f")
    if a.lowest_quartile:
        s = np.sort(arr[:, 0])
        k = -(-len(s) // 4)
        a.chi2_cut = 0.5 * (s[k - 1] + s[k])
    sel = arr[arr[:, 0] < a.chi2_cut]
    tg = geometry(tx)

    def lin(v):
        return float(np.median(v)), float(v.min()), float(v.max())

    def circ(v):
        _m, med, lo, hi, _r = xs.dihedral_stats(v)
        return med, lo, hi

    r, b, d1, d2 = lin(sel[:, 1]), lin(sel[:, 2]), circ(sel[:, 3]), circ(sel[:, 4])
    print(f"% tab:ewald_median_rmsd_c1c6_dihedral rows (chi^2 < {a.chi2_cut:g}, n = {len(sel)})")
    print(f"{r[0]:.3f} & {b[0]:.2f} & {d1[0]:.1f} & {d2[0]:.1f} \\\\")
    print(f"\\footnotesize({r[1]:.3f}, {r[2]:.3f}) & \\footnotesize({b[1]:.2f}, {b[2]:.2f}) & "
          f"\\footnotesize({d1[1]:.1f}, {d1[2]:.1f}) & \\footnotesize({d2[1]:.1f}, {d2[2]:.1f}) \\\\")
    print()
    counts = Counter(round(p, 4) for p in phis)
    chi = arr[:, 0]
    if a.lowest_quartile:
        print(f"[quartile] lowest {len(sel)} of {len(arr)}: chi2 {sel[:, 0].min():.3g} to "
              f"{sel[:, 0].max():.3g}; cut={a.chi2_cut:.6g}")
    print(f"[S] |S| = {len(arr)} structures in {a.results_dir}")
    print("[S] per Phi: " + ", ".join(f"{k:g}: {v}" for k, v in sorted(counts.items(),
                                                                       reverse=True)))
    print(f"[chi2] min {chi.min():.3g} median {np.median(chi):.3g} max {chi.max():.3g}; "
          f"n(chi2 < {a.chi2_cut:g}) = {len(sel)}")
    for ph in sorted(counts, reverse=True):
        m = np.isclose(phis, ph)
        print(f"[chi2] Phi={ph:g}: n={int(m.sum())} chi2 min {chi[m].min():.3g} median "
              f"{np.median(chi[m]):.3g}; n(chi2 < {a.chi2_cut:g}) = {int(np.sum(chi[m] < a.chi2_cut))}")
    print(f"[cut] RMSD median {r[0]:.3f} ({r[1]:.3f}, {r[2]:.3f}) A -> {r[0]:.2f} ({r[1]:.2f}, {r[2]:.2f})")
    print(f"[cut] C1-C6 median {b[0]:.3f} ({b[1]:.3f}, {b[2]:.3f}) A -> {b[0]:.2f} ({b[1]:.2f}, {b[2]:.2f})")
    print(f"[cut] phi_C1C2C5C6 median {d1[0]:.1f} ({d1[1]:.1f}, {d1[2]:.1f}) deg")
    print(f"[cut] phi_C2C3C4C5 median {d2[0]:.1f} ({d2[1]:.1f}, {d2[2]:.1f}) deg")
    print(f"[all] RMSD median {np.median(arr[:, 1]):.3f} min {arr[:, 1].min():.3f} "
          f"max {arr[:, 1].max():.3f} A; Spearman(chi2, RMSD) = "
          f"{np.corrcoef(np.argsort(np.argsort(chi)), np.argsort(np.argsort(arr[:, 1])))[0, 1]:.2f}")
    above = arr[arr[:, 0] >= a.chi2_cut]
    if len(above):
        print(f"[above cut] n={len(above)} RMSD median {np.median(above[:, 1]):.3f} "
              f"min {above[:, 1].min():.3f}")
    print(f"[target] C1-C6 {tg[0]:.2f} A, phi_C1C2C5C6 {tg[1]:.1f} deg, phi_C2C3C4C5 {tg[2]:.1f} deg")
    print(f"[check] max |comment-line RMSD - recomputed carbon Kabsch RMSD| = "
          f"{np.max(np.abs(np.asarray(rmsd_comment) - arr[:, 1])):.1e}")


if __name__ == "__main__":
    main()
