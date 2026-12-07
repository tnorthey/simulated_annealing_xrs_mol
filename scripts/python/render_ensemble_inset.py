#!/usr/bin/env python3
"""Render a target geometry (ball and stick) over an ensemble of fitted structures (lines)
with VMD/Tachyon, as a transparent grey-scale PNG for a figure inset.

Every structure is Kabsch-aligned onto the target on ALIGN atoms (default the six ring
carbons), then the whole set is rotated into one view: ring plane facing the viewer, with
the midpoint of atoms VIEW_DOWN (default C1 and C6) at the bottom. Carbons are grey and
hydrogens silver, as in the published single-target insets.

Usage:
  render_ensemble_inset.py --target T.xyz --out inset.png [--chi2-max 1e-3]
      [--sphere-scale S] [--bond-radius B] XYZ [XYZ ...]
XYZ files may be globs; *_target.xyz and *_mean.xyz are skipped. With --chi2-max, only
structures whose comment-line chi^2 (field 1) is below the cut are drawn.
The target's VMD CPK sphere scale and bond radius (A) are kept small enough that the
ensemble lines stay visible through the ball and stick.
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)
from modules.mol import Xyz  # noqa: E402


def read(path):
    _n, comment, atoms, coords = Xyz().read_xyz(path)
    return comment, list(atoms), np.asarray(coords, float)


def kabsch_onto(x, ref, idx):
    """Rotate/translate x so that x[idx] best matches ref[idx]."""
    _rmsd, rmat = Xyz().rmsd_kabsch(x, ref, idx)  # (x - mean) @ rmat ~ ref - mean
    return (x - x[idx].mean(axis=0)) @ rmat + ref[idx].mean(axis=0)


def view_rotation(ref, ring, down):
    """Rows: screen x, y, z (z towards the viewer) in the frame of ref."""
    c = ref[ring] - ref[ring].mean(axis=0)
    normal = np.linalg.svd(c)[2][2]
    d = ref[down].mean(axis=0) - ref[ring].mean(axis=0)
    y = -(d - normal * (d @ normal))
    y /= np.linalg.norm(y)
    x = np.cross(y, normal)
    return np.vstack([x, y, normal])


def write_xyz(path, frames, atoms):
    with open(path, "w") as fh:
        for x in frames:
            fh.write(f"{len(atoms)}\n\n")
            for a, (px, py, pz) in zip(atoms, x):
                fh.write(f"{a} {px:.6f} {py:.6f} {pz:.6f}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("xyz", nargs="+")
    ap.add_argument("--target", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chi2-max", type=float, default=None)
    ap.add_argument("--align", default="0,1,2,3,4,5")
    ap.add_argument("--view-down", default="0,5")
    ap.add_argument("--size", type=int, default=900, help="render width and height (px)")
    ap.add_argument("--sphere-scale", type=float, default=0.45,
                    help="VMD CPK sphere scale of the target (0.9 before Dec 2026)")
    ap.add_argument("--bond-radius", type=float, default=0.15,
                    help="VMD CPK bond radius of the target, A (0.32 before Dec 2026)")
    ap.add_argument("--vmd", default=shutil.which("vmd") or "vmd")
    a = ap.parse_args()
    idx = [int(i) for i in a.align.split(",")]
    down = [int(i) for i in a.view_down.split(",")]

    paths = []
    for p in a.xyz:
        paths += sorted(glob.glob(p)) if any(ch in p for ch in "*?[") else [p]
    paths = [p for p in paths if not p.endswith(("_target.xyz", "_mean.xyz"))]
    _c, atoms, ref = read(a.target)
    frames = []
    for p in paths:
        comment, at, x = read(p)
        if at != atoms:
            raise SystemExit(f"atom order differs from the target: {p}")
        if a.chi2_max is not None and float(comment.split()[0]) >= a.chi2_max:
            continue
        frames.append(kabsch_onto(x, ref, idx))
    if not frames:
        raise SystemExit("no structures pass the chi^2 cut")
    rot = view_rotation(ref, idx, down)
    centre = ref[idx].mean(axis=0)
    ref_v = (ref - centre) @ rot.T
    frames_v = [(x - centre) @ rot.T for x in frames]

    tmp = tempfile.mkdtemp(prefix="inset_")
    try:
        write_xyz(os.path.join(tmp, "target.xyz"), [ref_v], atoms)
        write_xyz(os.path.join(tmp, "ensemble.xyz"), frames_v, atoms)
        tcl = f"""
color Display Background white
display projection Orthographic
display depthcue off
display shadows off
display ambientocclusion off
axes location off
color Name C gray
color Name H silver
color Element C gray
color Element H silver
material change ambient Opaque 0.25
material change diffuse Opaque 0.65
material change specular Opaque 0.35
mol new {tmp}/ensemble.xyz type xyz waitfor all
mol modstyle 0 0 Lines 1.0
mol drawframes 0 0 {{0:{len(frames_v) - 1}}}
mol new {tmp}/target.xyz type xyz waitfor all
mol modstyle 0 1 CPK {a.sphere_scale} {a.bond_radius} 24 24
mol modmaterial 0 1 Opaque
display resetview
display resize {a.size} {a.size}
scale by 1.25
render TachyonInternal {tmp}/render.tga
quit
"""
        with open(os.path.join(tmp, "render.tcl"), "w") as fh:
            fh.write(tcl)
        # Commands go in on stdin (-eofexit): with -e and a closed stdin, VMD can quit
        # before it reaches the render command.
        with open(os.path.join(tmp, "render.tcl")) as script:
            proc = subprocess.run([a.vmd, "-dispdev", "text", "-size", str(a.size),
                                   str(a.size), "-eofexit"],
                                  stdin=script, capture_output=True, text=True)
        if not os.path.isfile(os.path.join(tmp, "render.tga")):
            sys.stderr.write(proc.stdout[-3000:] + proc.stderr[-2000:])
            raise SystemExit("VMD did not write the render")
        img = np.asarray(Image.open(os.path.join(tmp, "render.tga")).convert("RGB")).astype(float)
        grey = img.mean(axis=2)
        # White background -> transparent; keep grey-scale shading, soften the edge.
        alpha = np.clip((255.0 - img.min(axis=2)) / 40.0, 0.0, 1.0)
        rgba = np.dstack([grey, grey, grey, 255.0 * alpha]).astype(np.uint8)
        out = Image.fromarray(rgba, "RGBA")
        bbox = out.getbbox()
        if bbox:
            pad = 6
            out = out.crop((max(bbox[0] - pad, 0), max(bbox[1] - pad, 0),
                            min(bbox[2] + pad, out.width), min(bbox[3] + pad, out.height)))
        out.save(a.out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"{a.out}: target + {len(frames_v)} structures"
          + (f" with chi^2 < {a.chi2_max:g}" if a.chi2_max is not None else ""))


if __name__ == "__main__":
    main()
