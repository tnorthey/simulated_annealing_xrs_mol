#!/usr/bin/env python3
"""Numbers quoted in the paper's NMM section (fig:nmm_data_torsion), and the fitted curve.

Inputs:
  --methyl, --plane   topM_geometry_statistics.py CSVs (time, circular mean, circular SD of
                      the topM lowest-chi^2 structures per step) for phi(C5-N-C4-C3) =
                      (6,3,5,10) and phi(C2-C1-C4-C3) = (1,0,5,10). Raw dihedrals in (-180, 180].
  --stankus-methyl, --stankus-plane
                      Stankus et al. (2019) reference series (t, phi, err) in the plotted
                      convention (paper repo, for_paper_nmm_experiment_fitting/reference_data).
  --published         optional: the April 2026 SA series (pre-fix torsion prior), for comparison.

Every SA angle is mapped to the plotted convention, phi mod 360 - 180, as gnuplot's
DIHEDRAL_TO360 + DIHEDRAL_OFFSET -180 does in plot_csv_stddev_2stack_tex.gp.

Fit of the ring-methyl torsion over t >= --fit-xmin, as in the paper and in
plot_csv_stddev_2stack_tex.gp with FIT1_RISE_MODEL='NONE', FIT1_POLY_DEG=5 and FIT1_NSIN=3:
    f(t) = sum_{k=0..5} b_k (t - x0)^k + sum_{j=1..3} A_j exp(-(t - x0)/L_j) sin(W_j (t - x0) + P_j),
where x0 = --fit-xmin, weighted by 1/SD (Levenberg-Marquardt, L_j fitted as log L_j). The
lowest-chi^2 result from a fixed grid of starting guesses is kept, so the result is
deterministic.

Period: the interior local maxima and minima of the fitted curve give the peak-to-peak and
trough-to-trough separations, quoted as mean +/- SD. The population SD is used, as for the
April 2026 value; the sample SD is printed too.

Usage:
  nmm_torsion_text_numbers.py --methyl M.csv --plane P.csv --stankus-methyl SM.csv \
      --stankus-plane SP.csv [--published PUB.csv] [--fit-xmin 0.05] [--fit-csv FIT.csv]
Prints the text numbers to stdout.
"""
import argparse
import itertools

import numpy as np
from scipy.optimize import least_squares

DEG, NSIN = 5, 3


def to_plot(phi):
    """phi mod 360 - 180 for phi in (-180, 180] (gnuplot to360 then offset -180)."""
    phi = np.asarray(phi, dtype=float)
    return np.where(phi < 0.0, phi + 360.0, phi) - 180.0


def read_topm(path):
    a = np.genfromtxt(path, delimiter=",", skip_header=1)
    return a[:, 0], to_plot(a[:, 1]), a[:, 2]


def read_ref(path):
    a = np.genfromtxt(path, delimiter=",", skip_header=1)
    return a[:, 0], a[:, 1], a[:, 2]


def model(p, x, x0):
    dx = x - x0
    y = np.polynomial.polynomial.polyval(dx, p[: DEG + 1])
    for j in range(NSIN):
        a, log_length, w, ph = p[DEG + 1 + 4 * j : DEG + 5 + 4 * j]
        y = y + a * np.exp(-dx / np.exp(log_length)) * np.sin(w * dx + ph)
    return y


def fit_curve(t, y, sd, x0):
    """Weighted least squares (MINPACK Levenberg-Marquardt) from a fixed grid of starts.

    Each damping length is fitted as log(L), so L stays positive. Returns (params, chi2, nstarts).
    """
    b0 = np.polynomial.polynomial.polyfit(t - x0, y, DEG, w=1.0 / sd)
    two_pi = 2.0 * np.pi
    w1s = [two_pi / p for p in (0.55, 0.65, 0.75)]
    w2s = [two_pi / p for p in (0.33, 0.5, 1.3)]
    w3s = [two_pi / p for p in (0.2, 0.9, 2.0)]
    phases = [0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi]
    def resid(p):
        with np.errstate(all="ignore"):
            r = (model(p, t, x0) - y) / sd
        return np.where(np.isfinite(r), r, 1e6)

    best, nstarts = None, 0
    for w1, w2, w3, ph in itertools.product(w1s, w2s, w3s, phases):
        ll = np.log(2.0)
        p0 = np.r_[b0, [3.0, ll, w1, ph], [1.0, ll, w2, 0.0], [1.0, ll, w3, 0.0]]
        res = least_squares(resid, p0, method="lm", x_scale="jac", max_nfev=4000)
        nstarts += 1
        chi2 = float(np.sum(res.fun**2))
        if best is None or chi2 < best[1] - 1e-9:
            best = (res.x, chi2)
    return best[0], best[1], nstarts


def extrema(p, x0, xmin, xmax, step=1e-4):
    """Interior local maxima and minima (time, value) of the fitted curve."""
    x = np.arange(xmin, xmax + 0.5 * step, step)
    f = model(p, x, x0)
    d = np.diff(f)
    maxima, minima = [], []
    for i in range(1, len(d)):
        if d[i - 1] > 0 >= d[i] or d[i - 1] < 0 <= d[i]:
            # parabola through x[i-1], x[i], x[i+1]
            y0, y1, y2 = f[i - 1], f[i], f[i + 1]
            den = y0 - 2.0 * y1 + y2
            off = 0.5 * (y0 - y2) / den if den != 0 else 0.0
            xe = x[i] + off * step
            ye = float(model(p, np.array([xe]), x0)[0])
            (maxima if d[i - 1] > 0 else minima).append((xe, ye))
    return maxima, minima


def at(t, v, s, when):
    i = int(np.argmin(np.abs(t - when)))
    if abs(t[i] - when) > 1e-6:
        return None
    return v[i], s[i]


def crossing(t, v, level):
    """First time v rises through level (linear interpolation)."""
    for i in range(1, len(t)):
        if v[i - 1] < level <= v[i]:
            return t[i - 1] + (level - v[i - 1]) * (t[i] - t[i - 1]) / (v[i] - v[i - 1])
    return float("nan")


def period_stats(maxima, minima, keep=lambda x: True):
    tm = [x for x, _ in maxima if keep(x)]
    tn = [x for x, _ in minima if keep(x)]
    sep = np.r_[np.diff(tm), np.diff(tn)] * 1000.0
    if len(sep) < 2:
        return None
    return sep, sep.mean(), sep.std(ddof=0), sep.std(ddof=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methyl", required=True)
    ap.add_argument("--plane", required=True)
    ap.add_argument("--stankus-methyl", required=True)
    ap.add_argument("--stankus-plane", required=True)
    ap.add_argument("--published", default=None)
    ap.add_argument("--fit-xmin", type=float, default=0.05)
    ap.add_argument("--fit-csv", default=None, help="write the fitted curve (x,y_fit) here")
    ap.add_argument("--fit-npts", type=int, default=1000)
    a = ap.parse_args()

    t, m, ms = read_topm(a.methyl)
    tp, pm, ps = read_topm(a.plane)
    if not np.allclose(t, tp):
        raise SystemExit("methyl and plane CSVs have different time axes")
    st, sm, se = read_ref(a.stankus_methyl)
    spt, spm, spe = read_ref(a.stankus_plane)

    print("# NMM text numbers: SA = means and SDs of the topM lowest-chi^2 structures per step")
    print(f"# methyl CSV: {a.methyl}\n# plane CSV:  {a.plane}")
    print(f"# Stankus:    {a.stankus_methyl}, {a.stankus_plane}")
    gaps = [round(x, 2) for i in range(1, len(t)) for x in np.arange(t[i - 1] + 0.05, t[i] - 0.025, 0.05)]
    print(f"[axis] {len(t)} steps, t = {t[0]:.2f} ... {t[-1]:.2f} ps; missing grid times: {gaps}")

    # ---- ring-methyl torsion
    print("\n[methyl] phi(C5-N-C4-C3), SA mean +/- SD (deg)")
    print(f"  first step t={t[0]:.2f}: {m[0]:.2f} +/- {ms[0]:.2f}")
    i_max = int(np.argmax(m))
    print(f"  maximum mean: {m[i_max]:.2f} +/- {ms[i_max]:.2f} at t={t[i_max]:.2f}")
    for when in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40):
        r = at(t, m, ms, when)
        if r:
            print(f"  t={when:.2f}: {r[0]:.2f} +/- {r[1]:.2f}")
    near = t[(m >= m[i_max] - ms[i_max]) & (t <= t[i_max] + 1.0)]
    print(f"  means within one SD of the maximum (t <= t_max + 1 ps): t = {near.min():.2f} ... {near.max():.2f}")
    for t0 in (0.35, 0.40, 0.50):
        sel = t >= t0 - 1e-9
        if sel.sum() < 2:
            continue
        print(f"  means for t >= {t0:.2f}: {m[sel].min():.2f} (t={t[sel][np.argmin(m[sel])]:.2f}) to "
              f"{m[sel].max():.2f} (t={t[sel][np.argmax(m[sel])]:.2f})")
    print(f"  last step t={t[-1]:.2f}: {m[-1]:.2f} +/- {ms[-1]:.2f}")
    r = at(t, m, ms, 3.90)
    if r:
        print(f"  t=3.90: {r[0]:.2f} +/- {r[1]:.2f}")
    late = ms[t >= 0.4 - 1e-9]
    print(f"  SD range: {ms.min():.2f} ... {ms.max():.2f} (median {np.median(ms):.2f})"
          + (f"; t >= 0.40: {late.min():.2f} ... {late.max():.2f}" if len(late) else ""))

    # ---- rise: SA vs Stankus
    print("\n[rise] first time the mean reaches a level (linear interpolation)")
    sa_half = 0.5 * (m[0] + m[i_max])
    j_st = int(np.argmax(sm))
    st_half = 0.5 * (sm[0] + sm[j_st])
    print(f"  SA:      half-way from first value to max ({sa_half:.1f} deg) at t={crossing(t, m, sa_half):.3f} ps; 10 deg at t={crossing(t, m, 10.0):.3f}")
    print(f"  Stankus: half-way from first value to max ({st_half:.1f} deg) at t={crossing(st, sm, st_half):.3f} ps; 10 deg at t={crossing(st, sm, 10.0):.3f}")
    print(f"  SA - Stankus at half-way level: {1000 * (crossing(t, m, sa_half) - crossing(st, sm, st_half)):.0f} fs")
    print("  t      SA mean+/-SD     Stankus+/-err")
    for when in np.arange(-0.20, 0.451, 0.05):
        r1, r2 = at(t, m, ms, when), at(st, sm, se, when)
        s1 = f"{r1[0]:6.2f} +/- {r1[1]:4.2f}" if r1 else " " * 15
        s2 = f"{r2[0]:6.2f} +/- {r2[1]:4.2f}" if r2 else ""
        print(f"  {when:5.2f}  {s1}  {s2}")

    # ---- fit and period
    sel = t >= a.fit_xmin - 1e-9
    x0 = a.fit_xmin
    npar = DEG + 1 + 4 * NSIN
    if sel.sum() <= npar:
        raise SystemExit(f"only {sel.sum()} points for t >= {x0}; the fit has {npar} parameters")
    p, chi2, nstarts = fit_curve(t[sel], m[sel], ms[sel], x0)
    print(f"\n[fit] poly deg {DEG} + {NSIN} damped sines, t = {t[sel][0]:.2f} ... {t[sel][-1]:.2f} ps "
          f"({sel.sum()} points), x0 = {x0}, weights 1/SD, best of {nstarts} starts")
    print(f"  chi2 = {chi2:.2f}, dof = {sel.sum() - npar}, chi2/dof = {chi2 / (sel.sum() - npar):.3f}")
    print("  b_k: " + ", ".join(f"{v:.4g}" for v in p[: DEG + 1]))
    for j in range(NSIN):
        aa, ll, ww, pp = p[DEG + 1 + 4 * j : DEG + 5 + 4 * j]
        print(f"  sine {j + 1}: A={aa:.3f} deg, L={np.exp(ll):.3f} ps, W={ww:.3f} rad/ps (period {2000 * np.pi / ww:.0f} fs), P={pp:.3f}")
    maxima, minima = extrema(p, x0, t[sel][0], t[sel][-1])
    print("  maxima (t, deg): " + ", ".join(f"({x:.3f}, {y:.2f})" for x, y in maxima))
    print("  minima (t, deg): " + ", ".join(f"({x:.3f}, {y:.2f})" for x, y in minima))
    ps_all = period_stats(maxima, minima)
    if ps_all:
        sep, mean, sd0, sd1 = ps_all
        print(f"  separations (fs): {', '.join(f'{v:.0f}' for v in sep)}")
        print(f"  PERIOD = {mean:.0f} +/- {sd0:.0f} fs (population SD, n={len(sep)}); sample SD {sd1:.0f} fs")
    edge = 0.10
    ps_in = period_stats(maxima, minima, keep=lambda x: t[sel][0] + edge <= x <= t[sel][-1] - edge)
    if ps_in:
        print(f"  without extrema within {edge} ps of the window ends: {ps_in[1]:.0f} +/- {ps_in[2]:.0f} fs (n={len(ps_in[0])})")
    late_max = [y for x, y in maxima if x > maxima[0][0]] if maxima else []
    if maxima and minima:
        print(f"  fitted extrema after the first maximum: {min(y for _, y in minima):.2f} ... "
              f"{max(late_max) if late_max else float('nan'):.2f} deg")
        amps = [abs(ya - yb) for (xa, ya), (xb, yb) in zip(sorted(maxima + minima)[1:], sorted(maxima + minima)[2:])]
        if amps:
            print(f"  fitted peak-to-trough heights after the first maximum: {', '.join(f'{v:.1f}' for v in amps)} deg "
                  f"(mean {np.mean(amps):.1f})")
    if a.fit_csv:
        xs = np.linspace(x0, t[-1], a.fit_npts)
        np.savetxt(a.fit_csv, np.c_[xs, model(p, xs, x0)], delimiter=",", fmt="%.12g",
                   header="x,y_fit", comments="")
        print(f"  fitted curve -> {a.fit_csv}")

    # ---- ring-plane torsion
    print("\n[plane] phi(C2-C1-C4-C3), SA mean +/- SD (deg)")
    print(f"  means: {pm.min():.2f} ... {pm.max():.2f}; max |mean| {np.abs(pm).max():.2f}")
    print(f"  SD: {ps.min():.2f} ... {ps.max():.2f} (median {np.median(ps):.2f})")

    # ---- Stankus
    print("\n[stankus methyl]")
    fixed = st[(se == 0)]
    print(f"  points without error bar: t = {', '.join(f'{x:.2f}' for x in fixed)} at {sm[se == 0][0]:.3f} deg")
    print(f"  maximum {sm[j_st]:.2f} +/- {se[j_st]:.2f} at t={st[j_st]:.2f}")
    for when in (-0.10, 0.0, 0.05, 0.10, 0.15):
        r = at(st, sm, se, when)
        print(f"  t={when:.2f}: {r[0]:.2f} +/- {r[1]:.2f}")
    print("[stankus plane]")
    keep = spe > 0
    print(f"  values with error bars: {spm[keep].min():.2f} ... {spm[keep].max():.2f}, error {np.unique(spe[keep])}")

    # ---- published (pre-fix) comparison
    if a.published:
        pub = np.genfromtxt(a.published, delimiter=",", names=True)
        print("\n[published] April 2026 series (pre-fix torsion prior), on the true time axis")
        for col, (tt, new) in (("phi_C5NC4C3", (t, m)), ("phi_C2C1C4C3", (tp, pm))):
            old = pub[f"{col}_mean_deg"]
            told = pub["t_true_ps"]
            common = np.array([np.argmin(np.abs(tt - x)) for x in told])
            dif = new[common] - old
            k = int(np.argmax(np.abs(dif)))
            print(f"  {col}: new - old mean {dif.mean():+.2f}, mean |diff| {np.abs(dif).mean():.2f}, "
                  f"max |diff| {abs(dif[k]):.2f} at t={told[k]:.2f}")
        o = pub["phi_C5NC4C3_mean_deg"]
        ko = int(np.argmax(o))
        print(f"  old methyl: first {o[0]:.2f}, max {o[ko]:.2f} at t={pub['t_true_ps'][ko]:.2f}, last {o[-1]:.2f}")


if __name__ == "__main__":
    main()
