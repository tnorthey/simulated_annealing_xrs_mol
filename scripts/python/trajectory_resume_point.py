#!/usr/bin/env python3
"""Where to resume an interrupted trajectory run.

Usage: trajectory_resume_point.py RESULTS_DIR FRAMES PHIS [CHAINS]
  FRAMES  e.g. 0-75 or 20,45,72;  PHIS e.g. 0.5,0.4,0.3 (pass order);  CHAINS default 1024
Counts chain files <tt>_<chi2>[_dupN].xyz per (frame, Phi), Phi read from header column 8.
Prints one line per missing (Phi, frame) in pass order: "missing PHI FRAME", or "done".
A frame-pass with 0 < n < CHAINS files (power cut while writing) has its .xyz/.dat files
moved to RESULTS_DIR/partial_<time>/ and is reported as missing.
"""
import os
import re
import shutil
import sys
import time
from collections import defaultdict

res, frames_arg, phis_arg = sys.argv[1:4]
chains = int(sys.argv[4]) if len(sys.argv) > 4 else 1024
if "-" in frames_arg:
    a, b = (int(x) for x in frames_arg.split("-"))
    frames = list(range(a, b + 1))
else:
    frames = [int(x) for x in frames_arg.split(",")]
phis = [float(x) for x in phis_arg.split(",")]
name_re = re.compile(r"^(\d+)_\d+\.\d+(?:_dup\d+)?\.xyz$")
files = defaultdict(list)
with os.scandir(res) as it:
    for e in it:
        m = name_re.match(e.name)
        if not m:
            continue
        with open(e.path) as fh:
            fh.readline()
            phi = round(float(fh.readline().split()[7]), 3)
        files[(phi, int(m.group(1)))].append(e.path)
out, moved_to = [], None
for phi in phis:
    for f in frames:
        n = len(files.get((round(phi, 3), f), []))
        if n >= chains:
            continue
        if n > 0:
            moved_to = moved_to or os.path.join(res, time.strftime("partial_%Y%m%d_%H%M%S"))
            os.makedirs(moved_to, exist_ok=True)
            for p in files[(round(phi, 3), f)]:
                for q in (p, p[:-4] + ".dat"):
                    if os.path.exists(q):
                        shutil.move(q, moved_to)
            print(f"moved {n} partial files of phi={phi} frame={f} to {moved_to}", file=sys.stderr)
        out.append(f"missing {phi} {f}")
print("\n".join(out) if out else "done")
