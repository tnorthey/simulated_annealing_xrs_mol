#!/usr/bin/env python3
"""Carry the hand-placed molecule renders of a published %DeltaI surface panel over to a
re-rendered surface with the same view.

extract:   mask the molecules in an old overlay PNG inside given boxes (grey pixels
           darker than the background, thicker than grid lines and text, with small
           enclosed highlights filled) and save them as an RGBA layer.
composite: paste an RGBA layer onto a new surface render of the same pixel size.
"""
import argparse

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def extract(args):
    old = np.asarray(Image.open(args.overlay).convert("RGB")).astype(int)
    h, w, _ = old.shape
    box_mask = np.zeros((h, w), bool)
    for box in args.box:
        x0, y0, x1, y1 = box
        box_mask[y0:y1, x0:x1] = True
    spread = old.max(axis=2) - old.min(axis=2)
    lum = old.mean(axis=2)
    cand = (spread < args.max_spread) & (lum < args.max_lum) & box_mask
    core = ndi.binary_opening(cand, structure=np.ones((args.open_size, args.open_size)))
    grown = ndi.binary_dilation(core, iterations=args.grow) & box_mask
    holes = ndi.binary_fill_holes(grown) & ~grown
    lab, n = ndi.label(holes)
    sizes = ndi.sum(holes, lab, index=np.arange(1, n + 1))
    small = np.isin(lab, 1 + np.flatnonzero(sizes <= args.max_hole))
    mask = grown | small
    for rect in args.rect or []:
        x0, y0, x1, y1 = rect
        mask[y0:y1, x0:x1] = True  # copied whole (e.g. a colour bar)
    rgba = np.dstack([old.astype(np.uint8), (mask * 255).astype(np.uint8)])
    Image.fromarray(rgba).save(args.out)
    print(f"{args.out}: {int(mask.sum())} pixels from {len(args.box)} box(es)"
          f" and {len(args.rect or [])} rectangle(s)")


def composite(args):
    base = Image.open(args.base).convert("RGB")
    layer = Image.open(args.layer).convert("RGBA")
    if layer.size != base.size:
        raise SystemExit(f"size mismatch: base {base.size} vs layer {layer.size}")
    base.paste(layer, (0, 0), layer)
    base.save(args.out)
    print(f"wrote {args.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--overlay", required=True)
    e.add_argument("--box", type=lambda s: [int(v) for v in s.split(",")], action="append",
                   required=True, help="x0,y0,x1,y1 (pixels); repeat per molecule")
    e.add_argument("--rect", type=lambda s: [int(v) for v in s.split(",")], action="append",
                   help="x0,y0,x1,y1 copied whole (no masking); repeatable")
    e.add_argument("--max-spread", type=int, default=24)
    e.add_argument("--max-lum", type=float, default=236.0)
    e.add_argument("--open-size", type=int, default=5)
    e.add_argument("--grow", type=int, default=3)
    e.add_argument("--max-hole", type=int, default=600)
    e.add_argument("--out", required=True)
    c = sub.add_parser("composite")
    c.add_argument("--base", required=True)
    c.add_argument("--layer", required=True)
    c.add_argument("--out", required=True)
    args = ap.parse_args()
    extract(args) if args.cmd == "extract" else composite(args)


if __name__ == "__main__":
    main()
