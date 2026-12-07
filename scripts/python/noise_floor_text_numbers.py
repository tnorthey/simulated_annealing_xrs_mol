#!/usr/bin/env python3
"""Numbers and plot data for the paper's noise-floor figure (fig:noise_limit_plot).

Usage: noise_floor_text_numbers.py OUT_DIR [--tag tfix] [--target xyz/target_20.xyz]
Reads results_noise_floor_qmax{Q}_sigma{S}_{TAG}/ (run_noise_floor_tfix.sh). In each:
  TARGET_FUNCTION_*.dat   q, I_target(q) + sigma n(q)   (the noisy target that was fitted)
  noise_*_NNN.CHI2.xyz/.dat  one per chain: final structure; q, I_predicted(q)
chi^2 is read from the xyz comment line (field 8, full precision; field 0 is rounded) and checked against
<(I_pred - I_target)^2 / |I_target|>_q recomputed from the .dat pair.

chi^2 of the true structure against the noisy target, chi2_true(sigma), uses the noise-free
target of the sigma = 0 run at the same qmax: <(I_0 - I_sigma)^2 / |I_sigma|>_q. A fit with
chi^2 < chi2_true matches the noisy data better than the true structure does, i.e. it has
absorbed part of the noise.

Writes to OUT_DIR:
  noise_chi2_all.dat      qmax sigma chi2 rmsd c1c6      (every chain)
  noise_chi2_true.dat     qmax sigma chi2_true
  noise_fit_qmax{Q}_sigma{S}.dat  q I_target_noisy I_best_fit I_target_noisefree  (examples)
  text_numbers_noise_floor_tfix.txt   (also printed)
RMSD: carbon Kabsch RMSD to the target (atoms 0-5); C1-C6: distance between atoms 0 and 5;
n_open: C1-C6 > 1.9 A; Q1: the ceil(n/4) lowest-chi^2 chains.
"""
import argparse
import glob
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import xyz_ensemble_stats as xs  # noqa: E402

RING = [0, 1, 2, 3, 4, 5]
EXAMPLES = [(8, "0"), (8, "1.0")]
OPEN = 1.9  # C1-C6 above this (A) counts as ring-open; target 2.22, closed ring ~1.5


def chi2(pred, tgt):
    return float(np.mean((pred - tgt) ** 2 / np.abs(tgt)))


def load_dir(d, tx):
    tfile = glob.glob(os.path.join(d, "TARGET_FUNCTION_*.dat"))
    if len(tfile) != 1:
        raise SystemExit(f"{d}: expected one TARGET_FUNCTION file, found {tfile}")
    tq, ti = np.loadtxt(tfile[0], unpack=True)
    rows, worst, best = [], 0.0, None
    for p in sorted(glob.glob(os.path.join(d, "noise_*_[0-9]*.xyz"))):
        _n, _a, x = xs.read_xyz(p)
        with open(p) as fh:
            fh.readline()
            f = fh.readline().split()
            c = float(f[8]) if len(f) > 8 else float(f[0])  # field 8: chi^2, full precision
        q, ip = np.loadtxt(p[:-4] + ".dat", unpack=True)
        if not np.allclose(q, tq):
            raise SystemExit(f"{p}: q grid differs from the target's")
        worst = max(worst, abs(chi2(ip, ti) - c) / max(c, 1e-300))
        rows.append([c, xs.kabsch_rmsd(x, tx, RING), float(np.linalg.norm(x[0] - x[5]))])
        if best is None or c < best[0]:
            best = (c, ip)
    if not rows:
        raise SystemExit(f"{d}: no fits")
    return tq, ti, np.asarray(rows), best[1], worst


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir")
    ap.add_argument("--tag", default="tfix")
    ap.add_argument("--target", default="xyz/target_20.xyz")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    _n, _a, tx = xs.read_xyz(a.target)
    pat = re.compile(rf"results_noise_floor_qmax(\d+)_sigma([0-9.]+)_{re.escape(a.tag)}$")
    runs = {}
    for d in glob.glob(f"results_noise_floor_qmax*_sigma*_{a.tag}"):
        m = pat.match(os.path.basename(d))
        if m:
            runs[(int(m.group(1)), m.group(2))] = d
    if not runs:
        raise SystemExit("no results_noise_floor_* dirs for this tag")
    qmaxes = sorted({q for q, _ in runs})
    out = []

    def say(s=""):
        print(s)
        out.append(s)

    say(f"# noise floor, tag {a.tag}; chi^2 = <(I_pred - I_target)^2/|I_target|>_q, absolute I(q),")
    say("# signal only (C_tuning = 0); RMSD = carbon Kabsch to the target; one fixed n(q) per qmax")
    all_rows, true_rows = [], []
    for q in qmaxes:
        sig = sorted((s for qq, s in runs if qq == q), key=float)
        if "0" not in sig:
            raise SystemExit(f"qmax {q}: no sigma = 0 run for the noise-free target")
        tq0, i0, *_ = load_dir(runs[(q, "0")], tx)
        say(f"\n## qmax {q} ({len(tq0)} q points, q = {tq0[0]:g}..{tq0[-1]:g})")
        say("sigma    n  chi2_min   chi2_med   chi2_max   chi2_true  med/true  "
            "n<true  RMSD_med (min, max)      C1C6_med (min, max)  n_open  Q1: RMSD_med C1C6_med n_open")
        for s in sig:
            tq, ti, r, best, worst = load_dir(runs[(q, s)], tx)
            if not np.allclose(tq, tq0):
                raise SystemExit(f"qmax {q} sigma {s}: q grid differs from sigma 0")
            ct = chi2(i0, ti)
            sf = float(s)
            for c, rm, b in r:
                all_rows.append([q, sf, c, rm, b])
            true_rows.append([q, sf, ct])
            ch, rm, b = r[:, 0], r[:, 1], r[:, 2]
            q1 = r[np.argsort(ch)[: -(-len(r) // 4)]]  # lowest-chi^2 quartile
            ratio = f"{np.median(ch) / ct:8.3f}" if ct > 0 else "       -"
            say(f"{sf:5.2f} {len(r):4d}  {ch.min():.3e}  {np.median(ch):.3e}  {ch.max():.3e}  "
                f"{ct:.3e}  {ratio}  {int((ch < ct).sum()):4d}  "
                f"{np.median(rm):.3f} ({rm.min():.3f}, {rm.max():.3f})   "
                f"{np.median(b):.2f} ({b.min():.2f}, {b.max():.2f})  {int((b > OPEN).sum()):5d}  "
                f"{np.median(q1[:, 1]):.3f} {np.median(q1[:, 2]):.2f} {int((q1[:, 2] > OPEN).sum())}/{len(q1)}")
            if worst > 1e-3:
                say(f"  [check] chi^2 recomputed from .dat differs from comment by {worst:.1e} (rel)")
            if (q, s) in EXAMPLES:
                fn = os.path.join(a.out_dir, f"noise_fit_qmax{q}_sigma{s}.dat")
                np.savetxt(fn, np.column_stack((tq, ti, best, i0)), fmt="%.8e",
                           header="q I_target_noisy I_best_fit I_target_noisefree")
        # chi^2_true / sigma^2 should be ~constant: <n^2/I>_q (to first order in sigma)
        sig_pos = [s for s in sig if float(s) > 0]
        k = [chi2(i0, load_dir(runs[(q, s)], tx)[1]) / float(s) ** 2 for s in sig_pos]
        say(f"chi2_true / sigma^2 = {', '.join(f'{v:.3e}' for v in k)}")
    np.savetxt(os.path.join(a.out_dir, "noise_chi2_all.dat"), np.asarray(all_rows),
               fmt=["%d", "%.2f", "%.8e", "%.6f", "%.4f"], header="qmax sigma chi2 rmsd c1c6")
    np.savetxt(os.path.join(a.out_dir, "noise_chi2_true.dat"), np.asarray(true_rows),
               fmt=["%d", "%.2f", "%.8e"], header="qmax sigma chi2_true")
    with open(os.path.join(a.out_dir, "text_numbers_noise_floor_tfix.txt"), "w") as fh:
        fh.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
