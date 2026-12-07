#!/usr/bin/env python3
"""Scan SA run logs for the stale-device-array stall signature.

Each run.py call prints its phases as
    Run <k>: SA | GA
    ...
    f_best (SA): ...
    c_tuning_adjusted: ...
    [GPU] chain χ² min/p10/med/max=a/b/c/d n_lt_0.01=N ...   (multi-chain GPU only)
The pre-fix stall (GPU only) looked like this in the greedy (GA) phase: c_tuning_adjusted
climbs above 0.1, the minimum chain χ² does not drop below that of the previous phase,
and n_lt_0.01 = 0.

Logs must hold one run.py call at a time (sequential GPU drivers, or one log per CPU
worker). A new call starts at "Run 0:". Lines such as "time_step (run-id)=NN" or
"=== time-step NN ===" label the calls that follow.

Usage: check_stall_signature.py LOG [LOG ...] [--quiet]
Prints one line per run.py call and a summary; exits with status 1 if any greedy phase
shows all three parts of the signature ("STALL"). "partial" marks two of the three.
For CPU calls (no [GPU] line) it reports whether the greedy phase lowered f.
"""
import argparse
import re
import sys

RE_LABEL = re.compile(r"(?:\(run-id\)=|time[-_ ]step\s+|frame[ =:]+)(\S+)", re.I)
RE_PHASE = re.compile(r"^Run (\d+): (SA|GA)\b")
RE_FBEST = re.compile(r"^f_best \(SA\):\s*([-+0-9.eE]+)")
RE_C = re.compile(r"^c_tuning_adjusted:\s*([-+0-9.eE]+)")
RE_GPU = re.compile(
    r"^\[GPU\] chain χ² min/p10/med/max=([^/]+)/([^/]+)/([^/]+)/(\S+) n_lt_0\.01=(\d+)")


def parse(path):
    """Yield (label, phases) per run.py call; phases are dicts in log order."""
    calls, phases, label, pending = [], None, None, None
    with open(path, errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\n")
            m = RE_LABEL.search(line)
            if m and not line.startswith("[GPU]"):
                pending = m.group(1).strip("=:,")
            m = RE_PHASE.match(line)
            if m:
                if m.group(1) == "0":
                    if phases:
                        calls.append((label, phases))
                    phases, label = [], pending
                if phases is None:
                    phases = []
                phases.append({"kind": m.group(2)})
                continue
            if not phases:
                continue
            m = RE_FBEST.match(line)
            if m:
                phases[-1]["f_best"] = float(m.group(1))
                continue
            m = RE_C.match(line)
            if m:
                phases[-1]["c"] = float(m.group(1))
                continue
            m = RE_GPU.match(line)
            if m:
                phases[-1].update(chi2_min=float(m.group(1)), n_lt=int(m.group(5)))
    if phases:
        calls.append((label, phases))
    return calls


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--quiet", action="store_true", help="print only flagged calls and the summary")
    a = ap.parse_args()
    n_calls = n_gpu = n_stall = n_partial = n_incomplete = n_cpu_noimprove = 0
    for path in a.logs:
        for label, phases in parse(path):
            n_calls += 1
            ga = [i for i, p in enumerate(phases) if p["kind"] == "GA"]
            if not ga or ga[0] == 0 or "f_best" not in phases[ga[0]]:
                n_incomplete += 1
                print(f"{path} [{label}]: incomplete ({len(phases)} phases)")
                continue
            g, prev = phases[ga[0]], phases[ga[0] - 1]
            if "chi2_min" not in g:
                better = g["f_best"] <= prev.get("f_best", float("inf"))
                n_cpu_noimprove += not better
                if not a.quiet or not better:
                    print(f"{path} [{label}]: CPU {'ok' if better else 'NO-IMPROVEMENT'}  "
                          f"greedy f {prev.get('f_best', float('nan')):.4g} -> {g['f_best']:.4g} "
                          f"c={g.get('c', float('nan')):.3g}")
                continue
            n_gpu += 1
            parts = [g.get("c", 0.0) > 0.1,
                     g["chi2_min"] >= prev.get("chi2_min", float("inf")),
                     g["n_lt"] == 0]
            tag = "STALL" if all(parts) else ("partial" if sum(parts) >= 2 else "ok")
            n_stall += tag == "STALL"
            n_partial += tag == "partial"
            if not a.quiet or tag != "ok":
                print(f"{path} [{label}]: {tag}  greedy c={g.get('c', float('nan')):.3g} "
                      f"chi2_min {prev.get('chi2_min', float('nan')):.4g} -> {g['chi2_min']:.4g} "
                      f"n_lt_0.01={g['n_lt']}")
    print(f"SUMMARY calls={n_calls} gpu_calls={n_gpu} stalled={n_stall} partial={n_partial} "
          f"cpu_without_greedy_improvement={n_cpu_noimprove} incomplete={n_incomplete}")
    return 1 if n_stall else 0


if __name__ == "__main__":
    sys.exit(main())
