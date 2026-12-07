#!/usr/bin/env python3
"""Accuracy and error-attribution diagnostics for sequential SA trajectory fits.

Subcommands
-----------
analyse   One results directory (chain files <tt>_<chi2>[_dupN].xyz, as written by
          run_chd_trajectory.sh) against its target trajectory. Per frame it
            1. removes exact duplicate structures (restart tiling repeats chains);
            2. keeps the lowest-chi2 quartile of the unique structures, pooled over all
               passes ("multi") and over the first-Phi pass only ("single");
            3. computes linear (C1-C6) and circular (torsion) mean/SD, medians and
               ranges, carbon Kabsch RMSD to the target, chi2 and prior statistics;
          and over the trajectory it reports RMS error, jitter, sigma, r, R^2, bias,
          RMS(error/sigma), 1-sigma coverage, stage-wise errors, threshold-crossing lags,
          extrema, the one-frame signal change chi2_adj(t), and, when the xyz headers
          carry prior energies (columns 9-13), a per-chain objective comparison between
          the reported structure and the target.
compare   Per-frame seed-to-seed spread between two `analyse` outputs.

Torsion errors are wrapped to [-180, 180); torsion series are unwrapped against the
target for plotting. chi2 is the fit's own measure: the mean over q of the squared
difference in %Delta I, using the TARGET_FUNCTION_<tt>.dat files the fit used.

The prior energies need the OpenFF stack with AmberTools on PATH (activate the conda
env); pass --no-mm to skip them.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
import tomllib

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)

NAME_RE = re.compile(r"^(?P<t>\d+)_(?P<fit>\d+\.\d+)(?:_dup\d+)?\.xyz$")
CARBONS = [0, 1, 2, 3, 4, 5]
COORDS = {
    "r16": ("bond", (0, 5)),
    "phi1256": ("dihedral", (0, 1, 4, 5)),
    "phi2345": ("dihedral", (1, 2, 3, 4)),
}
TORSIONS = ("phi1256", "phi2345")


# ----------------------------------------------------------------------------- geometry
def wrap180(x):
    return (np.asarray(x, dtype=np.float64) + 180.0) % 360.0 - 180.0


def dihedral_deg(xyz, i, j, k, l):
    """Dihedral(s) in degrees, IUPAC convention (as analysis.new_dihedral / the SA kernel)."""
    p0, p1, p2, p3 = xyz[..., i, :], xyz[..., j, :], xyz[..., k, :], xyz[..., l, :]
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1 = b1 / np.linalg.norm(b1, axis=-1, keepdims=True)
    v = b0 - np.sum(b0 * b1, axis=-1, keepdims=True) * b1
    w = b2 - np.sum(b2 * b1, axis=-1, keepdims=True) * b1
    x = np.sum(v * w, axis=-1)
    y = np.sum(np.cross(b1, v) * w, axis=-1)
    return np.degrees(np.arctan2(y, x))


def geometry(xyz):
    """Dict of coordinate arrays for xyz of shape (..., N, 3)."""
    out = {}
    for name, (kind, idx) in COORDS.items():
        if kind == "bond":
            out[name] = np.linalg.norm(xyz[..., idx[0], :] - xyz[..., idx[1], :], axis=-1)
        else:
            out[name] = dihedral_deg(xyz, *idx)
    return out


def kabsch_rmsd_batch(P, Q, idx=CARBONS):
    """Proper-rotation Kabsch RMSD of each P[b] (B, N, 3) to Q (N, 3) over atoms idx."""
    P = np.asarray(P, dtype=np.float64)[:, idx, :]
    Q = np.asarray(Q, dtype=np.float64)[idx, :]
    Pc = P - P.mean(axis=1, keepdims=True)
    Qc = Q - Q.mean(axis=0, keepdims=True)
    H = np.einsum("bni,nj->bij", Pc, Qc)
    U, _S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.zeros_like(H)
    D[:, 0, 0] = 1.0
    D[:, 1, 1] = 1.0
    D[:, 2, 2] = d
    R = U @ D @ Vt
    diff = np.einsum("bni,bij->bnj", Pc, R) - Qc[None]
    return np.sqrt(np.mean(np.sum(diff * diff, axis=-1), axis=-1))


def circ_mean(a):
    r = np.radians(a)
    return float(np.degrees(np.arctan2(np.mean(np.sin(r)), np.mean(np.cos(r)))))


def circ_sd(a):
    r = np.radians(a)
    R = min(1.0, float(np.hypot(np.mean(np.sin(r)), np.mean(np.cos(r)))))
    return 180.0 if R < 1e-15 else float(np.degrees(np.sqrt(-2.0 * np.log(R))))


def circ_median(a):
    a = np.asarray(a, dtype=np.float64)
    c = circ_mean(a)
    return float(c + np.median(wrap180(a - c)))


def circ_range(a):
    a = np.asarray(a, dtype=np.float64)
    c = circ_median(a)
    off = wrap180(a - c)
    return float(c + off.min()), float(c + off.max())


def unwrap_deg(series):
    return np.degrees(np.unwrap(np.radians(np.asarray(series, dtype=np.float64))))


# ----------------------------------------------------------------------------- reading
def read_xyz(path):
    with open(path) as f:
        lines = f.read().splitlines()
    n = int(lines[0].split()[0])
    header = lines[1]
    atoms = []
    xyz = np.empty((n, 3))
    for i, line in enumerate(lines[2 : 2 + n]):
        parts = line.split()
        atoms.append(parts[0])
        xyz[i] = [float(parts[1]), float(parts[2]), float(parts[3])]
    return atoms, header, xyz


def load_frame_files(results_dir):
    by_t = {}
    for path in glob.glob(os.path.join(results_dir, "*.xyz")):
        m = NAME_RE.match(os.path.basename(path))
        if m:
            by_t.setdefault(int(m.group("t")), []).append(path)
    if not by_t:
        raise SystemExit(f"no chain xyz files in {results_dir}")
    return dict(sorted(by_t.items()))


def load_frame(paths, dedup=True):
    """Return header array (n, k), coords (n, N, 3), and n_files; drop exact duplicates."""
    seen = set()
    headers, coords = [], []
    for path in sorted(paths):
        _atoms, header, xyz = read_xyz(path)
        key = np.round(xyz, 6).tobytes()
        if dedup and key in seen:
            continue
        seen.add(key)
        headers.append([float(x) for x in header.split()])
        coords.append(xyz)
    width = min(len(h) for h in headers)
    return np.array([h[:width] for h in headers]), np.array(coords), len(paths)


def load_target_functions(results_dir, frames):
    out = {}
    for t in frames:
        p = os.path.join(results_dir, "TARGET_FUNCTION_%02d.dat" % t)
        if os.path.exists(p):
            out[t] = np.loadtxt(p)[:, 1]
    return out


def mm_param_arrays(config_path):
    """Prior parameter arrays exactly as the SA run builds them (SDF/OpenFF route)."""
    import modules.wrap as wrap

    with open(config_path, "rb") as f:
        cfg = tomllib.load(f)

    def find(key):
        for section in cfg.values():
            if isinstance(section, dict) and key in section:
                return section[key]
        return cfg.get(key)

    class P:
        pass

    p = P()
    p.start_xyz_file = os.path.join(REPO, find("start_xyz_file"))
    p.start_sdf_file = os.path.join(REPO, find("start_sdf_file"))
    p.forcefield_file = os.path.join(REPO, find("forcefield_file"))
    p.mm_param_method = find("mm_param_method")
    p.bond_ignore_array = np.asarray(find("bond_ignore_array") or [], dtype=np.int64)
    p.angle_ignore_array = np.asarray(find("angle_ignore_array") or [], dtype=np.int64)
    p.torsion_ignore_array = np.asarray(find("torsion_ignore_array") or [], dtype=np.int64)
    p.hydrogen_force_constant_scale = float(find("hydrogen_force_constant_scale") or 1.0)
    p = wrap.Wrapper().run_xyz_openff_mm_params(p, p.start_xyz_file)
    return p.bond_param_array, p.angle_param_array, p.torsion_param_array


# ----------------------------------------------------------------------------- per frame
def pool_stats(geom, rmsd, chi2, prefix):
    row = {f"{prefix}_n": int(len(chi2))}
    for name, vals in geom.items():
        if name in TORSIONS:
            row[f"{prefix}_{name}_mean"] = circ_mean(vals)
            row[f"{prefix}_{name}_sd"] = circ_sd(vals)
            row[f"{prefix}_{name}_median"] = circ_median(vals)
            lo, hi = circ_range(vals)
        else:
            row[f"{prefix}_{name}_mean"] = float(np.mean(vals))
            row[f"{prefix}_{name}_sd"] = float(np.std(vals))
            row[f"{prefix}_{name}_median"] = float(np.median(vals))
            lo, hi = float(np.min(vals)), float(np.max(vals))
        row[f"{prefix}_{name}_min"] = lo
        row[f"{prefix}_{name}_max"] = hi
    row[f"{prefix}_rmsd_median"] = float(np.median(rmsd))
    row[f"{prefix}_rmsd_min"] = float(np.min(rmsd))
    row[f"{prefix}_rmsd_max"] = float(np.max(rmsd))
    row[f"{prefix}_chi2_median"] = float(np.median(chi2))
    row[f"{prefix}_chi2_min"] = float(np.min(chi2))
    row[f"{prefix}_chi2_max"] = float(np.max(chi2))
    return row


def select(order_chi2, mask, fraction, fixed_m):
    idx = np.flatnonzero(mask)
    idx = idx[np.argsort(order_chi2[idx], kind="mergesort")]
    m = fixed_m if fixed_m else int(math.ceil(fraction * len(idx)))
    return idx[: max(1, min(m, len(idx)))]


def analyse(args):
    frames_files = load_frame_files(args.results)
    frames = [t for t in frames_files if args.frames is None or t in args.frames]
    target_fn = load_target_functions(args.results, frames)
    params = None if args.no_mm else mm_param_arrays(args.config)
    if params is not None:
        import modules.mm_energy as mm_energy

    rows = []
    for t in frames:
        headers, coords, n_files = load_frame(frames_files[t], dedup=not args.keep_duplicates)
        chi2 = headers[:, 0]
        phi = np.round(headers[:, 7], 6) if headers.shape[1] > 7 else np.zeros(len(chi2))
        _atoms, _h, target = read_xyz(os.path.join(args.targets, "target_%02d.xyz" % t))
        row = {"frame": t, "time_fs": t * args.dt, "n_files": n_files, "n_unique": len(chi2)}
        tg = geometry(target)
        for name in COORDS:
            row[f"target_{name}"] = float(tg[name])
        for label, mask in (
            ("multi", np.ones(len(chi2), bool)),
            ("single", np.isclose(phi, args.single_phi)),
        ):
            if not mask.any():
                continue
            fixed = args.topm_multi if label == "multi" else args.topm_single
            sel = select(chi2, mask, args.fraction, fixed)
            g = geometry(coords[sel])
            rmsd = kabsch_rmsd_batch(coords[sel], target)
            row.update(pool_stats(g, rmsd, chi2[sel], label))
            row[f"{label}_n_passes"] = int(len(np.unique(phi[mask])))
            if label == "multi" and headers.shape[1] >= 13 and params is not None:
                v_sa = headers[sel, 9] + headers[sel, 10] + headers[sel, 11]
                c_eff = headers[sel, 12]
                vb, va, vt = mm_energy.mm_energy_terms(target, *params)
                v_tg = vb + va + vt
                d_sa = chi2[sel] + c_eff * v_sa
                d_tg = c_eff * v_tg
                row.update(
                    {
                        "multi_c_eff_median": float(np.median(c_eff)),
                        "multi_vbond_median": float(np.median(headers[sel, 9])),
                        "multi_vangle_median": float(np.median(headers[sel, 10])),
                        "multi_vtors_median": float(np.median(headers[sel, 11])),
                        "multi_vprior_median": float(np.median(v_sa)),
                        "target_vbond": vb,
                        "target_vangle": va,
                        "target_vtors": vt,
                        "target_vprior": v_tg,
                        "multi_dobj_median": float(np.median(d_sa)),
                        "target_dobj_median": float(np.median(d_tg)),
                        "frac_target_lower_dobj": float(np.mean(d_tg < d_sa)),
                    }
                )
        if t in target_fn:
            fwd = target_fn.get(t + 1)
            bwd = target_fn.get(t - 1)
            diffs = [np.mean((x - target_fn[t]) ** 2) for x in (fwd, bwd) if x is not None]
            row["chi2_adj"] = float(np.mean(diffs)) if diffs else float("nan")
            for lag in range(1, args.max_lag + 1):
                prev = target_fn.get(t - lag)
                row[f"chi2_lag{lag}"] = (
                    float(np.mean((prev - target_fn[t]) ** 2)) if prev is not None else float("nan")
                )
        rows.append(row)
        print(f"frame {t:02d}: files {n_files} unique {row['n_unique']}", file=sys.stderr)

    # unwrap torsion series against the target for plotting
    for name in TORSIONS:
        tu = unwrap_deg([r[f"target_{name}"] for r in rows])
        for r, tval in zip(rows, tu):
            r[f"target_{name}_unwrapped"] = float(tval)
            for label in ("multi", "single"):
                key = f"{label}_{name}_mean"
                if key in r:
                    r[f"{label}_{name}_mean_unwrapped"] = float(
                        tval + wrap180(r[key] - tval)
                    )
    os.makedirs(args.out, exist_ok=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    csv_path = os.path.join(args.out, f"frames_{args.label}.csv")
    with open(csv_path, "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(_fmt(r.get(k, float("nan"))) for k in keys) + "\n")
    summary = summarise(rows, args)
    with open(os.path.join(args.out, f"summary_{args.label}.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary["coordinates"], indent=1))
    print(f"wrote {csv_path}", file=sys.stderr)


def _fmt(v):
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return "%.10g" % float(v)


# ----------------------------------------------------------------------------- summary
def series(rows, key):
    return np.array([r.get(key, np.nan) for r in rows], dtype=np.float64)


def crossing_time(t, y, level, direction=+1):
    """First time y crosses level going up (direction +1) or down (-1), interpolated."""
    s = direction * (np.asarray(y) - level)
    for i in range(1, len(s)):
        if s[i - 1] < 0.0 <= s[i]:
            return float(t[i - 1] + (t[i] - t[i - 1]) * (-s[i - 1]) / (s[i] - s[i - 1]))
    return float("nan")


def extrema(t, y, half_window):
    """Indices of local maxima/minima of y that are extreme within +-half_window."""
    out = []
    n = len(y)
    for i in range(n):
        lo, hi = max(0, i - half_window), min(n, i + half_window + 1)
        if i in (0, n - 1):
            continue
        if y[i] == np.max(y[lo:hi]):
            out.append(("max", i))
        elif y[i] == np.min(y[lo:hi]):
            out.append(("min", i))
    return out


def coord_metrics(t, target, mean, sd, torsion, mask=None):
    e = wrap180(mean - target) if torsion else mean - target
    if mask is not None:
        e_m, target_m, mean_m, sd_m = e[mask], target[mask], mean[mask], sd[mask]
    else:
        e_m, target_m, mean_m, sd_m = e, target, mean, sd
    ok = np.isfinite(e_m)
    e_m, target_m, mean_m, sd_m = e_m[ok], target_m[ok], mean_m[ok], sd_m[ok]
    out = {
        "n": int(len(e_m)),
        "rms": float(np.sqrt(np.mean(e_m**2))),
        "mae": float(np.mean(np.abs(e_m))),
        "bias": float(np.mean(e_m)),
        "max_abs": float(np.max(np.abs(e_m))),
        "sigma_median": float(np.median(sd_m)),
        "rms_z": float(np.sqrt(np.mean((e_m / sd_m) ** 2))),
        "coverage_1sigma": float(np.mean(np.abs(e_m) <= sd_m)),
        "coverage_2sigma": float(np.mean(np.abs(e_m) <= 2 * sd_m)),
    }
    if mask is None:
        dt_target = np.diff(target)
        dm = np.diff(mean)
        if torsion:
            dt_target, dm = wrap180(dt_target), wrap180(dm)
        out["jitter"] = float(np.nanmean(np.abs(dm - dt_target)))
        out["target_range"] = float(np.max(target) - np.min(target))
        out["target_sd"] = float(np.std(target))
        out["nrms"] = out["rms"] / out["target_range"]
        out["r"] = float(np.corrcoef(mean, target)[0, 1])
        out["r2"] = float(1.0 - np.sum(e**2) / np.sum((target - np.mean(target)) ** 2))
    return out


def summarise(rows, args):
    t = series(rows, "time_fs")
    out = {"label": args.label, "results": args.results, "frames": len(rows),
           "selection": f"lowest-chi2 {args.fraction:g} of unique structures"
           if not (args.topm_multi or args.topm_single) else
           f"fixed topM single={args.topm_single} multi={args.topm_multi}",
           "dedup_unique_over_files": float(np.sum(series(rows, "n_unique")) / np.sum(series(rows, "n_files"))),
           "coordinates": {}}
    for label in ("single", "multi"):
        if f"{label}_r16_mean" not in rows[0]:
            continue
        for name in COORDS:
            torsion = name in TORSIONS
            tgt = series(rows, f"target_{name}_unwrapped" if torsion else f"target_{name}")
            mean = series(rows, f"{label}_{name}_mean_unwrapped" if torsion else f"{label}_{name}_mean")
            sd = series(rows, f"{label}_{name}_sd")
            m = coord_metrics(t, tgt, mean, sd, torsion)
            for stage in args.stages or []:
                a, b = stage
                mask = (t >= a) & (t <= b)
                m[f"stage_{a:g}_{b:g}"] = coord_metrics(t, tgt, mean, sd, torsion, mask)
            out["coordinates"][f"{label}_{name}"] = m
        out["coordinates"][f"{label}_rmsd_median_of_frames"] = float(np.median(series(rows, f"{label}_rmsd_median")))
        out["coordinates"][f"{label}_chi2_median_of_frames"] = float(np.median(series(rows, f"{label}_chi2_median")))
    # threshold crossings (upward)
    cross = {}
    for name, levels in (("r16", args.r16_levels), ("phi1256", args.phi_levels)):
        torsion = name in TORSIONS
        tgt = series(rows, f"target_{name}_unwrapped" if torsion else f"target_{name}")
        for level in levels:
            entry = {"target": crossing_time(t, tgt, level)}
            for label in ("single", "multi"):
                key = f"{label}_{name}_mean_unwrapped" if torsion else f"{label}_{name}_mean"
                if key in rows[0]:
                    entry[label] = crossing_time(t, series(rows, key), level)
                    entry[f"{label}_lag"] = entry[label] - entry["target"]
            cross[f"{name}_{level:g}"] = entry
    out["crossings"] = cross
    # extrema of the target C1-C6 and the nearest same-type SA extremum
    tgt = series(rows, "target_r16")
    ext = []
    for kind, i in extrema(t, tgt, args.extrema_window):
        entry = {"type": kind, "target_time": float(t[i]), "target_value": float(tgt[i])}
        for label in ("single", "multi"):
            key = f"{label}_r16_mean"
            if key not in rows[0]:
                continue
            y = series(rows, key)
            lo, hi = max(0, i - args.extrema_window), min(len(y), i + args.extrema_window + 1)
            j = lo + (int(np.argmax(y[lo:hi])) if kind == "max" else int(np.argmin(y[lo:hi])))
            entry[f"{label}_time"] = float(t[j])
            entry[f"{label}_value"] = float(y[j])
        ext.append(entry)
    out["r16_extrema"] = ext
    # signal-space and prior diagnostics over windows
    win = {}
    for a, b in args.windows or []:
        mask = (t >= a) & (t <= b)
        w = {"frames": int(mask.sum())}
        chi2 = series(rows, "multi_chi2_median")[mask]
        adj = series(rows, "chi2_adj")[mask]
        w["chi2_sa_median"] = float(np.nanmedian(chi2))
        w["chi2_adj_median"] = float(np.nanmedian(adj))
        w["ratio_chi2_sa_over_adj_median"] = float(np.nanmedian(chi2 / adj))
        w["frac_frames_chi2_sa_below_adj"] = float(np.nanmean(chi2 <= adj))
        if "frac_target_lower_dobj" in rows[0]:
            w["frac_chains_target_lower_dobj_median"] = float(
                np.nanmedian(series(rows, "frac_target_lower_dobj")[mask]))
            w["target_vprior_median"] = float(np.nanmedian(series(rows, "target_vprior")[mask]))
            w["sa_vprior_median"] = float(np.nanmedian(series(rows, "multi_vprior_median")[mask]))
            w["c_eff_median"] = float(np.nanmedian(series(rows, "multi_c_eff_median")[mask]))
            w["target_dobj_median"] = float(np.nanmedian(series(rows, "target_dobj_median")[mask]))
            w["sa_dobj_median"] = float(np.nanmedian(series(rows, "multi_dobj_median")[mask]))
        win[f"{a:g}_{b:g}"] = w
    out["windows"] = win
    adj = series(rows, "chi2_adj")
    chi2 = series(rows, "multi_chi2_median")
    out["chi2_sa_over_adj_median_all"] = float(np.nanmedian(chi2 / adj))
    out["frac_frames_chi2_sa_below_adj_all"] = float(np.nanmean(chi2 <= adj))
    return out


# ----------------------------------------------------------------------------- compare
def compare(args):
    import csv

    def load(path):
        with open(path) as f:
            return list(csv.DictReader(f))

    a, b = load(args.a), load(args.b)
    by_b = {int(r["frame"]): r for r in b}
    out = {}
    for label in ("single", "multi"):
        for name in COORDS:
            key = f"{label}_{name}_mean"
            diffs, err_a, err_b = [], [], []
            for r in a:
                rb = by_b.get(int(r["frame"]))
                if rb is None or key not in r:
                    continue
                d = float(r[key]) - float(rb[key])
                ea = float(r[key]) - float(r[f"target_{name}"])
                eb = float(rb[key]) - float(rb[f"target_{name}"])
                if name in TORSIONS:
                    d, ea, eb = wrap180(d), wrap180(ea), wrap180(eb)
                diffs.append(d)
                err_a.append(ea)
                err_b.append(eb)
            if not diffs:
                continue
            diffs = np.abs(np.array(diffs))
            out[f"{label}_{name}"] = {
                "rms_seed_difference": float(np.sqrt(np.mean(diffs**2))),
                "median_abs_seed_difference": float(np.median(diffs)),
                "max_abs_seed_difference": float(np.max(diffs)),
                "rms_error_a": float(np.sqrt(np.mean(np.square(err_a)))),
                "rms_error_b": float(np.sqrt(np.mean(np.square(err_b)))),
            }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


# ----------------------------------------------------------------------------- CLI
def _pairs(text):
    out = []
    for chunk in text.split(","):
        a, b = chunk.split("-")
        out.append((float(a), float(b)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyse")
    a.add_argument("--results", required=True)
    a.add_argument("--targets", required=True, help="directory with target_<tt>.xyz")
    a.add_argument("--out", required=True)
    a.add_argument("--label", required=True)
    a.add_argument("--config", default=os.path.join(REPO, "input.toml"))
    a.add_argument("--dt", type=float, default=200.0 / 75.0, help="fs per frame")
    a.add_argument("--single-phi", type=float, default=0.5)
    a.add_argument("--fraction", type=float, default=0.25)
    a.add_argument("--topm-single", type=int, default=0, help="fixed pool size (old analysis: 256)")
    a.add_argument("--topm-multi", type=int, default=0, help="fixed pool size (old analysis: 768)")
    a.add_argument("--keep-duplicates", action="store_true", help="old analysis: no de-duplication")
    a.add_argument("--frames", type=lambda s: [int(x) for x in s.split(",")], default=None)
    a.add_argument("--stages", type=_pairs, default=None, help="e.g. 0-90,95-145,155-200")
    a.add_argument("--windows", type=_pairs, default=None, help="diagnostic windows, fs")
    a.add_argument("--r16-levels", type=lambda s: [float(x) for x in s.split(",")],
                   default=[2.5, 3.0, 3.5, 4.0, 4.5, 5.0])
    a.add_argument("--phi-levels", type=lambda s: [float(x) for x in s.split(",")], default=[90.0])
    a.add_argument("--extrema-window", type=int, default=8)
    a.add_argument("--max-lag", type=int, default=6)
    a.add_argument("--no-mm", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cmd == "analyse":
        analyse(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
