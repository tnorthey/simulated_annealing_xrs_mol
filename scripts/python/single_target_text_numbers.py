#!/usr/bin/env python3
"""Every number the single-target section of the paper quotes, from the result directories.

Usage: single_target_text_numbers.py [--tag phi0p5_nr2_tfix] [--chi2-ratio 0.25]
                                     [--chi2-inset 1e-3] [--chi2-xray 1e-3]
Reads results_fig3_qmax{4,8}_{closed,open}_<tag>/*.xyz (run from the SA repo root).
Prints the LaTeX rows of tab:isotropic_median_rmsd_c1c6_dihedral (same code path as
xyz_ensemble_stats.py --rmsd-indices 0,1,2,3,4,5 --chi2-ratio 0.25 --print-tex-rows)
and a labelled checklist: subset sizes and cuts, medians and full ranges (RMSD = carbon
Kabsch RMSD to the target, as on the xyz comment line), the chi^2 < 1e-3 sets drawn in
the insets (with the RMSD of their hydrogens after the same alignment on the ring carbons),
the x-ray fit closest to chi^2 = 1e-3, and the hydrogen-to-carbon atomic-factor ratio.
"""
import argparse
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import xyz_ensemble_stats as xs  # noqa: E402
from modules.x import Xray  # noqa: E402  (repo root put on sys.path by xyz_ensemble_stats)

RING = [0, 1, 2, 3, 4, 5]
CLOSED_A = 1.7    # C1-C6 below this (A) counts as a closed ring
HIGH_CHI2 = 0.1   # fits above this chi^2 are reported as not converged onto the signal
SERIES = [(4, "closed", "None"), (4, "open", r"\ce{C1-C6}"),
          (8, "closed", "None"), (8, "open", r"\ce{C1-C6}")]


def rmsd_ring_frame(x, ref, idx):
    """RMSD of atoms idx after Kabsch-aligning x onto ref on the RING carbons (as in the insets)."""
    a = x[RING] - x[RING].mean(axis=0)
    b = ref[RING] - ref[RING].mean(axis=0)
    u, _s, vt = np.linalg.svd(a.T @ b)
    r = u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt
    y = (x - x[RING].mean(axis=0)) @ r + ref[RING].mean(axis=0)
    return float(np.sqrt(np.mean(np.sum((y[idx] - ref[idx]) ** 2, axis=1))))


def load(d):
    files = [p for p in sorted(glob.glob(os.path.join(d, "*.xyz")))
             if not p.endswith(("_target.xyz", "_mean.xyz"))]
    target = xs.infer_target_path(files)
    if target is None:
        raise SystemExit(f"no unique *_target.xyz in {d}")
    files = xs.exclude_target(files, target)
    _n, tatoms, tx = xs.read_xyz(target)
    hyd = [i for i, el in enumerate(tatoms) if str(el).strip() == "H"]
    rows = []
    for p in files:
        _n, _a, x = xs.read_xyz(p)
        g = xs.compute_geometry(x, [xs.TEX_BOND],
                                [xs.TEX_DIHEDRAL_C1C2C5C6, xs.TEX_DIHEDRAL_C2C3C4C5])
        # columns: chi^2, RMSD (carbons), C1-C6, two torsions, RMSD of the hydrogens and
        # (check) of the carbons, both after alignment on the ring carbons
        rows.append([xs.comment_chi2(p), xs.kabsch_rmsd(x, tx, RING), *g,
                     rmsd_ring_frame(x, tx, hyd), rmsd_ring_frame(x, tx, RING)])
    tg = xs.compute_geometry(tx, [xs.TEX_BOND],
                             [xs.TEX_DIHEDRAL_C1C2C5C6, xs.TEX_DIHEDRAL_C2C3C4C5])
    return np.asarray(rows), tg, files


def spearman(x, y):
    """Spearman rank correlation (no ties expected in chi^2 or RMSD)."""
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def summary(v, circular=False):
    if circular:
        _mean, med, lo, hi, _r = xs.dihedral_stats(v)
    else:
        _mean, med, lo, hi, _r = xs.linear_stats(v)
    return med, lo, hi


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="phi0p5_nr2_tfix")
    ap.add_argument("--chi2-ratio", type=float, default=0.25)
    ap.add_argument("--chi2-inset", type=float, default=1e-3)
    ap.add_argument("--chi2-xray", type=float, default=1e-3)
    a = ap.parse_args()

    tex, lines, medians = [], [], {}
    tgt = None
    for q, ring, open_tex in SERIES:
        d = f"results_fig3_qmax{q}_{ring}_{a.tag}"
        arr, tg, files = load(d)
        tgt = tg
        chi2 = arr[:, 0]
        cut = float(np.quantile(chi2, a.chi2_ratio))
        sub = arr[chi2 <= cut]
        rmsd = summary(sub[:, 1])
        bond = summary(sub[:, 2])
        d1 = summary(sub[:, 3], circular=True)
        d2 = summary(sub[:, 4], circular=True)
        medians[(q, ring)] = (rmsd, bond, d1, d2)
        tex.append(f"% qmax {q}, {ring}: {d}\n" + xs.tex_body_rows(
            qmax=q, open_bonds=open_tex,
            rmsd_median=rmsd[0], rmsd_min=rmsd[1], rmsd_max=rmsd[2],
            bond_median=bond[0], bond_min=bond[1], bond_max=bond[2],
            dih0145_median=d1[0], dih0145_min=d1[1], dih0145_max=d1[2],
            dih1234_median=d2[0], dih1234_min=d2[1], dih1234_max=d2[2]))
        low = arr[chi2 < a.chi2_inset]
        rmsd_comment = np.array([float(open(p).readlines()[1].split()[1]) for p in files])
        lines += [
            f"[q{q} {ring}] dir={d} n={len(arr)} chi2 min={chi2.min():.3g} median={np.median(chi2):.3g} "
            f"max={chi2.max():.3g}",
            f"[q{q} {ring}] lower-quartile cut chi2<={cut:.4g}: n={len(sub)}",
            f"[q{q} {ring}] quartile RMSD median {rmsd[0]:.2f} ({rmsd[1]:.2f}, {rmsd[2]:.2f}) A",
            f"[q{q} {ring}] quartile C1-C6 median {bond[0]:.2f} ({bond[1]:.2f}, {bond[2]:.2f}) A",
            f"[q{q} {ring}] quartile phi_C1C2C5C6 median {d1[0]:.1f} ({d1[1]:.1f}, {d1[2]:.1f}) deg"
            f"  -> {d1[0]:.0f} ({d1[1]:.0f}, {d1[2]:.0f})",
            f"[q{q} {ring}] quartile phi_C2C3C4C5 median {d2[0]:.1f} ({d2[1]:.1f}, {d2[2]:.1f}) deg"
            f"  -> {d2[0]:.0f} ({d2[1]:.0f}, {d2[2]:.0f})",
            f"[q{q} {ring}] all points: RMSD min {arr[:, 1].min():.2f} max {arr[:, 1].max():.2f}; "
            f"C1-C6 min {arr[:, 2].min():.2f} max {arr[:, 2].max():.2f}; "
            f"n(C1-C6 < 1.7 A, closed ring) = {int(np.sum(arr[:, 2] < 1.7))}",
            f"[q{q} {ring}] chi2 < {a.chi2_inset:g}: n={len(low)}"
            + (f", RMSD median {np.median(low[:, 1]):.2f} ({low[:, 1].min():.2f}, "
               f"{low[:, 1].max():.2f}), C1-C6 median {np.median(low[:, 2]):.2f}, "
               f"hydrogen RMSD median {np.median(low[:, 5]):.2f} ({low[:, 5].min():.2f}, "
               f"{low[:, 5].max():.2f})"
               if len(low) else ""),
            f"[q{q} {ring}] check: max |comment-line RMSD - recomputed carbon Kabsch RMSD| = "
            f"{np.max(np.abs(rmsd_comment - arr[:, 1])):.1e}; ring-frame carbon RMSD "
            f"{np.max(np.abs(arr[:, 6] - arr[:, 1])):.1e}",
        ]
        # Ring-closed members of the quartile (C1-C6 < CLOSED_A), by chi^2 rank in the series.
        order = np.argsort(chi2)
        rank = np.empty(len(chi2), dtype=int)
        rank[order] = np.arange(1, len(chi2) + 1)
        in_q = np.where((chi2 <= cut) & (arr[:, 2] < CLOSED_A))[0]
        lines.append(
            f"[q{q} {ring}] quartile ring-closed (C1-C6 < {CLOSED_A} A): n={len(in_q)}"
            + "".join(f"; chi2 rank {rank[i]} chi2={chi2[i]:.2g} C1-C6={arr[i, 2]:.2f} "
                      f"RMSD={arr[i, 1]:.2f}" for i in in_q[np.argsort(rank[in_q])]))
        b = int(order[0])
        lines.append(f"[q{q} {ring}] lowest-chi2 fit: chi2={chi2[b]:.3g} C1-C6={arr[b, 2]:.2f} "
                     f"RMSD={arr[b, 1]:.2f}")
        conv = chi2 <= HIGH_CHI2
        lines.append(f"[q{q} {ring}] Spearman(chi2, RMSD): all {spearman(chi2, arr[:, 1]):.2f}; "
                     f"chi2 <= {HIGH_CHI2:g} (n={int(conv.sum())}) "
                     f"{spearman(chi2[conv], arr[conv, 1]):.2f}")
        hi = arr[chi2 > HIGH_CHI2]
        lines.append(
            f"[q{q} {ring}] chi2 > {HIGH_CHI2:g}: n={len(hi)}"
            + (f", chi2 {hi[:, 0].min():.2g}..{hi[:, 0].max():.2g}, ring-closed (C1-C6 < "
               f"{CLOSED_A} A) {int(np.sum(hi[:, 2] < CLOSED_A))}, C1-C6 {hi[:, 2].min():.2f}.."
               f"{hi[:, 2].max():.2f} A, RMSD {hi[:, 1].min():.2f}..{hi[:, 1].max():.2f} A"
               if len(hi) else ""))
        if ring == "open":
            pick = min(((abs(c - a.chi2_xray), c, p) for c, p in zip(chi2, files)))
            lines.append(f"[q{q} {ring}] x-ray panel fit: chi2={pick[1]:.3g} "
                         f"({os.path.basename(pick[2])[:-4]}.dat)")
    rm = [medians[k][0][0] for k in medians]
    lo = min(medians, key=lambda k: medians[k][0][1])
    lines += [
        f"[all] quartile RMSD medians span {min(rm):.2f}--{max(rm):.2f} A",
        f"[all] lowest quartile RMSD in the table {medians[lo][0][1]:.2f} A (q{lo[0]} {lo[1]})",
        f"[target] C1-C6 {tgt[0]:.2f} A, phi_C1C2C5C6 {tgt[1]:.1f} deg, "
        f"phi_C2C3C4C5 {tgt[2]:.1f} deg",
    ]
    xr = Xray()
    lines.append("[form factors] f_H/f_C (IAM atomic factors, modules/x.py): " + ", ".join(
        f"q={q:g}: {xr.atomic_factor(1, np.array([q]))[0] / xr.atomic_factor(6, np.array([q]))[0]:.3f}"
        for q in (0.0, 4.0, 8.0)))
    print("% tab:isotropic_median_rmsd_c1c6_dihedral rows "
          f"(chi^2 <= quantile {a.chi2_ratio:g} of each series)")
    print("\n".join(tex))
    print()
    print("\n".join(lines))


if __name__ == "__main__":
    main()
