#!/usr/bin/env python3
"""Every number the trajectory section of the paper quotes, from the diagnostics outputs.

Usage: trajectory_text_numbers.py DIAG_DIR
DIAG_DIR holds frames_<label>.csv, summary_<label>.json and seeds_traj<tt>_tfix.json as
written by create_chd_traj_tfix_figures.sh (labels traj<tt>_tfix_s<A|B>,
traj094_local_s<A|B>). Prints Table 4 and Table 5 rows (LaTeX) and a labelled checklist;
each value quoted in the text should match one line of this output.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(sys.argv[1])
COORDS = [("r16", r"\ce{C1-C6}", 3), ("phi1256", r"$\phi_{\ce{C1C2C5C6}}$", 1),
          ("phi2345", r"$\phi_{\ce{C2C3C4C5}}$", 1)]
NAMES = {"090": "Non-opening", "094": "Fast-opening"}


def load(label):
    return (json.loads((D / f"summary_{label}.json").read_text()),
            pd.read_csv(D / f"frames_{label}.csv"))


def f(x, nd):
    return f"{x:.{nd}f}"


def sci(v):
    """LaTeX a x 10^b with 2 significant figures."""
    if not np.isfinite(v):
        return "--"
    e = int(np.floor(np.log10(abs(v))))
    m = v / 10 ** e
    if round(m, 1) >= 10:
        m, e = m / 10, e + 1
    return rf"${m:.1f}\times10^{{{e}}}$"


print("=" * 80, "\nTABLE 4 (single / multi) -- run A for the table, run B for the caption")
for seed in "AB":
    print(f"--- run {seed}")
    for traj in ("090", "094"):
        s, _ = load(f"traj{traj}_tfix_s{seed}")
        c = s["coordinates"]
        for i, (k, tex, nd) in enumerate(COORDS):
            cells = [f"{f(c[f'single_{k}'][q], nd)} / {f(c[f'multi_{k}'][q], nd)}"
                     for q in ("rms", "jitter", "sigma_median")]
            name = NAMES[traj] if i == 0 else ""
            print(f"{name:<13}& {tex:<27}& " + " & ".join(cells) + r" \\")

print("=" * 80, "\nRUN A vs B (|mean_A - mean_B| over frames)")
for traj in ("090", "094"):
    cmp = json.loads((D / f"seeds_traj{traj}_tfix.json").read_text())
    for key, v in cmp.items():
        print(f"traj{traj} {key:<16} rms_diff={v['rms_seed_difference']:.4g} "
              f"median_diff={v['median_abs_seed_difference']:.4g} max_diff={v['max_abs_seed_difference']:.4g} "
              f"rmsA={v['rms_error_a']:.4g} rmsB={v['rms_error_b']:.4g}")

print("=" * 80, "\nPER-RUN TEXT NUMBERS")
for traj in ("090", "094"):
    for seed in "AB":
        label = f"traj{traj}_tfix_s{seed}"
        s, fr = load(label)
        print(f"--- {label}: selection={s['selection']} dedup_unique_over_files={s['dedup_unique_over_files']:.3f}")
        print(f"  n_unique per frame: median {fr['n_unique'].median():.0f} "
              f"min {fr['n_unique'].min():.0f} max {fr['n_unique'].max():.0f}; "
              f"n_files median {fr['n_files'].median():.0f} min {fr['n_files'].min():.0f}; "
              f"multi_n median {fr['multi_n'].median():.0f}; single_n median {fr['single_n'].median():.0f}")
        for pool in ("single", "multi"):
            for k, _, nd in COORDS:
                c = s["coordinates"][f"{pool}_{k}"]
                print(f"  {pool}_{k}: rms={c['rms']:.4g} nrms={c['nrms']:.3g} r={c['r']:.3f} r2={c['r2']:.3f} "
                      f"bias={c['bias']:.3g} max_abs={c['max_abs']:.3g} mae={c['mae']:.3g} "
                      f"sigma_med={c['sigma_median']:.3g} rms_z={c['rms_z']:.3g} "
                      f"cov1={c['coverage_1sigma']:.2f} cov2={c['coverage_2sigma']:.2f} "
                      f"target_range={c['target_range']:.4g} target_sd={c['target_sd']:.4g}")
                for st, v in c.items():
                    if st.startswith("stage_"):
                        print(f"      {st}: n={v['n']} rms={v['rms']:.4g} bias={v['bias']:.3g} "
                              f"max_abs={v['max_abs']:.3g} sigma_med={v['sigma_median']:.3g} "
                              f"cov1={v['coverage_1sigma']:.2f}")
            print(f"  {pool}: rmsd_median_of_frames={s['coordinates'][f'{pool}_rmsd_median_of_frames']:.4g} "
                  f"chi2_median_of_frames={s['coordinates'][f'{pool}_chi2_median_of_frames']:.4g}")
        print(f"  chi2_sa/adj median (all frames) = {s['chi2_sa_over_adj_median_all']:.4g}; "
              f"frac frames chi2_sa <= adj = {s['frac_frames_chi2_sa_below_adj_all']:.3f}")
        print(f"  chi2_adj: median {fr['chi2_adj'].median():.4g} min {fr['chi2_adj'].min():.4g} "
              f"max {fr['chi2_adj'].max():.4g}")
        for key, v in s.get("crossings", {}).items():
            print(f"  crossing {key}: target {v['target']:.1f} fs; single {v.get('single', np.nan):.1f} "
                  f"(lag {v.get('single_lag', np.nan):.1f}); multi {v.get('multi', np.nan):.1f} "
                  f"(lag {v.get('multi_lag', np.nan):.1f})")
        for e in s.get("r16_extrema", []):
            print(f"  extremum {e['type']}: target {e['target_value']:.3f} at {e['target_time']:.1f}; "
                  f"single {e['single_value']:.3f} at {e['single_time']:.1f}; "
                  f"multi {e['multi_value']:.3f} at {e['multi_time']:.1f}")
        for w, v in s.get("windows", {}).items():
            print(f"  window {w}: " + " ".join(f"{k}={x:.4g}" for k, x in v.items()))
        if "frac_target_lower_dobj" in fr:
            print(f"  all frames: frac_target_lower_dobj median {fr['frac_target_lower_dobj'].median():.3f} "
                  f"min {fr['frac_target_lower_dobj'].min():.3f}; target_vprior median "
                  f"{fr['target_vprior'].median():.4g}; SA vprior median {fr['multi_vprior_median'].median():.4g}; "
                  f"c_eff median {fr['multi_c_eff_median'].median():.3g}")
        for k, _, nd in COORDS:  # largest single-frame errors of the multi-pass mean
            col = "multi_r16_mean" if k == "r16" else f"multi_{k}_mean_unwrapped"
            tcol = "target_r16" if k == "r16" else f"target_{k}_unwrapped"
            err = fr[col] - fr[tcol]
            i = int(np.nanargmax(np.abs(err)))
            print(f"  max |err| multi {k}: {err.iloc[i]:.3g} at {fr['time_fs'].iloc[i]:.1f} fs "
                  f"(target {fr[tcol].iloc[i]:.3g}, SA {fr[col].iloc[i]:.3g})")

def wrap180(x):
    return (np.asarray(x, dtype=float) + 180.0) % 360.0 - 180.0


print("=" * 80, "\nSTAGE DIAGNOSTICS (multi = three passes, single = Phi 0.5 sweep; medians over frames)")
STAGE_WINDOWS = {"090": [(0, 90), (95, 145), (155, 201), (80, 100), (135, 155), (0, 150), (185, 201)],
                 "094": [(0, 90), (95, 145), (155, 201), (16, 20), (185, 201)]}
for traj in ("090", "094"):
    for seed in "AB":
        label = f"traj{traj}_tfix_s{seed}"
        fr = load(label)[1]
        t = fr["time_fs"]
        ratio = fr["multi_chi2_median"] / fr["chi2_adj"]
        print(f"--- {label}")
        for lo, hi in STAGE_WINDOWS[traj]:
            m = (t >= lo) & (t < hi)
            parts = [f"chi2 multi {fr['multi_chi2_median'][m].median():.4g} single {fr['single_chi2_median'][m].median():.4g}",
                     f"chi2_adj {fr['chi2_adj'][m].median():.3g}",
                     f"ratio med {ratio[m].median():.3g} max {ratio[m].max():.3g}",
                     f"frac_target_lower med {fr['frac_target_lower_dobj'][m].median():.3f} "
                     f"min {fr['frac_target_lower_dobj'][m].min():.3f}",
                     f"vprior target {fr['target_vprior'][m].median():.4g} SA {fr['multi_vprior_median'][m].median():.4g}",
                     f"c_eff {fr['multi_c_eff_median'][m].median():.3g}"]
            for k in ("phi1256", "phi2345"):
                em = wrap180(fr[f"multi_{k}_mean"][m] - fr[f"target_{k}"][m])
                es = wrap180(fr[f"single_{k}_mean"][m] - fr[f"target_{k}"][m])
                parts.append(f"{k} MAE multi {np.mean(np.abs(em)):.3g} single {np.mean(np.abs(es)):.3g} "
                             f"bias multi {np.mean(em):.3g}")
            print(f"  {lo}-{hi} fs: " + "; ".join(parts))
        low = fr["frac_target_lower_dobj"] < 0.5
        print(f"  frames with frac_target_lower < 0.5: {[round(x, 1) for x in t[low]]}")
        late = fr.tail(6)
        print("  last 6 frames (t, target phi1256, SA phi1256, unwrapped): "
              + ", ".join(f"({a:.1f}, {b:.1f}, {c:.1f})" for a, b, c in
                          zip(late["time_fs"], late["target_phi1256_unwrapped"], late["multi_phi1256_mean_unwrapped"])))
        for lo, hi in ((20, 60), (60, 110), (120, 170), (170, 201)):
            m = (t >= lo) & (t < hi)
            d = fr[m]
            i, j = d["target_phi2345"].idxmax(), d["target_phi2345"].idxmin()
            k = d["multi_phi2345_mean"].idxmax()
            print(f"  phi2345 {lo}-{hi} fs: target max {fr['target_phi2345'][i]:.1f} at {t[i]:.1f} "
                  f"(SA {fr['multi_phi2345_mean'][i]:.1f}); target min {fr['target_phi2345'][j]:.1f} at {t[j]:.1f} "
                  f"(SA {fr['multi_phi2345_mean'][j]:.1f}); SA max {fr['multi_phi2345_mean'][k]:.1f} at {t[k]:.1f}")

print("=" * 80, "\nTABLE 5 and the local-search control "
      "(median (min, max) of the de-duplicated lowest-chi2 quartile, all three passes)")
for frame in (20, 45, 72):
    print(f"--- frame {frame}")
    for seed in "AB":
        for name, label in (("sequential", f"traj094_tfix_s{seed}"), ("local", f"traj094_local_s{seed}")):
            fr = load(label)[1]
            r = fr[fr["frame"] == frame]
            if r.empty:
                print(f"  {name} run {seed}: no frame {frame}")
                continue
            r = r.iloc[0]
            if name == "sequential" and seed == "A":
                print(f"  target: r16 {r['target_r16']:.3f} phi1256 {r['target_phi1256']:.2f} "
                      f"(unwrapped {r['target_phi1256_unwrapped']:.2f}) phi2345 {r['target_phi2345']:.2f} "
                      f"t={r['time_fs']:.2f} fs; target_vprior {r.get('target_vprior', np.nan):.4g}")
            parts = [f"RMSD {r['multi_rmsd_median']:.3f} ({r['multi_rmsd_min']:.3f}, {r['multi_rmsd_max']:.3f})"]
            for k, _, nd in COORDS:
                parts.append(f"{k} {r[f'multi_{k}_median']:.{nd + 1}f} "
                             f"({r[f'multi_{k}_min']:.{nd + 1}f}, {r[f'multi_{k}_max']:.{nd + 1}f})")
            parts.append(f"chi2 {r['multi_chi2_median']:.3g} ({r['multi_chi2_min']:.3g}, {r['multi_chi2_max']:.3g})")
            if "multi_vprior_median" in r:
                parts.append(f"SA vprior {r['multi_vprior_median']:.4g} (bond {r['multi_vbond_median']:.4g}, "
                             f"angle {r['multi_vangle_median']:.4g}, tors {r['multi_vtors_median']:.4g}); "
                             f"Dobj SA {r['multi_dobj_median']:.4g} vs target {r['target_dobj_median']:.4g}; "
                             f"frac_target_lower {r['frac_target_lower_dobj']:.2f}")
            parts.append(f"n_unique {r['n_unique']:.0f} of {r['n_files']:.0f}; quartile n {r['multi_n']:.0f}")
            print(f"  {name} run {seed}: " + "; ".join(parts))

print("=" * 80, "\nTABLE 5 LaTeX rows (frame 20, 53.3 fs; run A)")
seq = load("traj094_tfix_sA")[1]
loc = load("traj094_local_sA")[1]
r = seq[seq["frame"] == 20].iloc[0]
print(rf"$\bfR_\mathrm{{target}}$ & 0.00 & {r['target_r16']:.2f} & {r['target_phi1256']:.1f} & "
      rf"{r['target_phi2345']:.1f} & 0 \\")
for name, fr in (("Sequential", seq), ("Local search", loc)):
    r = fr[fr["frame"] == 20].iloc[0]
    print(rf"{name} & {r['multi_rmsd_median']:.2f} & {r['multi_r16_median']:.2f} & "
          rf"{r['multi_phi1256_median']:.1f} & {r['multi_phi2345_median']:.1f} & {sci(r['multi_chi2_median'])} \\")
    print(rf" & \footnotesize({r['multi_rmsd_min']:.2f}, {r['multi_rmsd_max']:.2f}) & "
          rf"\footnotesize({r['multi_r16_min']:.2f}, {r['multi_r16_max']:.2f}) & "
          rf"\footnotesize({r['multi_phi1256_min']:.1f}, {r['multi_phi1256_max']:.1f}) & "
          rf"\footnotesize({r['multi_phi2345_min']:.1f}, {r['multi_phi2345_max']:.1f}) & "
          rf"\footnotesize({sci(r['multi_chi2_min'])}, {sci(r['multi_chi2_max'])}) \\")
