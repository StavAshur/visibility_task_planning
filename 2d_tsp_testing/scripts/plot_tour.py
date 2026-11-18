#!/usr/bin/env python3
"""Draw the tours of one seed of a tsp2d run.

    plot_tour.py <output_dir>/seed_<s> [--algo NAME ...] [--save FILE] [--radius]

One panel per algorithm (default: every tour_*.txt in the directory). Each
panel shows the obstacles, the targets (red stars, labelled by index), every
candidate viewpoint (small dots, coloured by the target it was sampled for),
the depot (green square), the tour's stops (blue circles, numbered in visiting
order) and its full obstacle-avoiding path. --radius adds each target's
visibility disk.

Reads only files the harness writes (see include/tsp2d/Output.h); the
environment path and view radius come from the seed's config_used.txt.
"""
import argparse
import glob
import math
import os
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle


def fail(msg):
    sys.exit("plot_tour.py: error: " + msg)


def strip(line):
    return line.split("#", 1)[0].split()


def read_config(path):
    cfg = {}
    with open(path) as f:
        for line in f:
            tok = strip(line)
            if tok:
                cfg[tok[0]] = tok[1:]
    for key in ("env", "view_radius"):
        if key not in cfg:
            fail("%s has no '%s' line" % (path, key))
    return cfg


def read_env(path):
    bounds, rects = None, []
    with open(path) as f:
        for line in f:
            tok = strip(line)
            if not tok:
                continue
            if tok[0] == "bounds":
                bounds = (float(tok[1]), float(tok[2]))
            elif tok[0] == "rect":
                rects.append(tuple(float(v) for v in tok[1:5]))
            else:
                fail("%s: unknown keyword '%s'" % (path, tok[0]))
    if bounds is None:
        fail("%s has no 'bounds' line" % path)
    return bounds, rects


def read_points(path):
    pts = []
    with open(path) as f:
        for line in f:
            tok = strip(line)
            if tok:
                pts.append([float(v) for v in tok])
    return pts


def read_tour(path):
    header, stops, poly = "", [], []
    with open(path) as f:
        for line in f:
            if line.startswith("#"):
                header = line[1:].strip()
                continue
            tok = line.split()
            if not tok:
                continue
            if tok[0] == "stop":
                stops.append((int(tok[1]), float(tok[2]), float(tok[3])))
            elif tok[0] == "path":
                poly.append((float(tok[1]), float(tok[2])))
    return header, stops, poly


def draw(ax, bounds, rects, targets, viewpoints, radius, tour, show_radius):
    header, stops, poly = tour
    w, h = bounds
    ax.add_patch(Rectangle((0, 0), w, h, fill=False, lw=1.5, ec="black"))
    for (x0, y0, x1, y1) in rects:
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="0.6", ec="0.3"))

    cmap = plt.get_cmap("tab20")
    for v in viewpoints:
        src = int(v[2]) if len(v) > 2 else -1
        ax.plot(v[0], v[1], ".", ms=3, color=cmap(src % 20) if src >= 0 else "0.5")

    for i, t in enumerate(targets):
        if show_radius:
            ax.add_patch(Circle((t[0], t[1]), radius, fill=False, ls=":", ec="red", lw=0.6))
        ax.plot(t[0], t[1], "*", ms=11, color="red")
        ax.annotate(str(i), (t[0], t[1]), xytext=(4, 4), textcoords="offset points",
                    color="red", fontsize=8)

    if poly:
        ax.plot([p[0] for p in poly], [p[1] for p in poly], "-", color="tab:blue", lw=1.3)
    for k, (_, x, y) in enumerate(stops):
        if k == 0:
            ax.plot(x, y, "s", ms=9, color="tab:green")
        else:
            ax.plot(x, y, "o", ms=6, mfc="white", mec="tab:blue")
            ax.annotate(str(k), (x, y), xytext=(-9, -10), textcoords="offset points",
                        color="tab:blue", fontsize=7)

    ax.set_title(header, fontsize=9)
    ax.set_xlim(-0.2, w + 0.2)
    ax.set_ylim(-0.2, h + 0.2)
    ax.set_aspect("equal")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("seed_dir")
    ap.add_argument("--algo", action="append", help="algorithm to draw (repeatable)")
    ap.add_argument("--save", help="write the figure here instead of showing it")
    ap.add_argument("--radius", action="store_true", help="draw visibility disks")
    args = ap.parse_args()

    d = args.seed_dir
    cfg = read_config(os.path.join(d, "config_used.txt"))
    bounds, rects = read_env(cfg["env"][0])
    radius = float(cfg["view_radius"][0])
    targets = read_points(os.path.join(d, "targets.txt"))
    viewpoints = read_points(os.path.join(d, "viewpoints.txt"))

    if args.algo:
        files = [os.path.join(d, "tour_%s.txt" % a) for a in args.algo]
        for f in files:
            if not os.path.exists(f):
                fail("no tour file %s" % f)
    else:
        files = sorted(glob.glob(os.path.join(d, "tour_*.txt")))
        if not files:
            fail("no tour_*.txt in %s" % d)

    n = len(files)
    cols = min(n, 3)
    rows = int(math.ceil(n / float(cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows), squeeze=False)
    for i, f in enumerate(files):
        draw(axes[i // cols][i % cols], bounds, rects, targets, viewpoints, radius,
             read_tour(f), args.radius)
    for j in range(n, rows * cols):
        axes[j // cols][j % cols].axis("off")
    fig.tight_layout()

    if args.save:
        fig.savefig(args.save, dpi=150)
    else:
        plt.show()


if __name__ == "__main__":
    main()
