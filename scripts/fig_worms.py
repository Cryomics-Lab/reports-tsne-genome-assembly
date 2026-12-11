#!/usr/bin/env python3
"""2D maps coloured by genome and by position along the genome (cyclic colours: 0 and the full length meet).

    fig_worms.py out.png run1.tsv [run2.tsv ...]
"""
import os, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ln = {}
for line in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lengths.tsv")):
    k, v = line.split("\t")
    ln[k] = int(v)
out, runs = sys.argv[1], sys.argv[2:]
fig, axs = plt.subplots(len(runs), 2, figsize=(9, 4.4 * len(runs)), squeeze=False)
for r, fn in enumerate(runs):
    rows = [l.rstrip("\n").split("\t") for l in open(fn)][1:]
    xy = np.array([[float(a), float(b)] for _, a, b in rows])
    parts = [x[0].split("|") for x in rows]
    gen = np.array([p[0] for p in parts])
    frac = np.array([int(p[2]) / ln["|".join(p[:2])] for p in parts])
    o = np.random.default_rng(0).permutation(len(xy))
    gl = sorted(set(gen))
    gi = np.array([gl.index(g) for g in gen])
    axs[r, 0].scatter(xy[o, 0], xy[o, 1], s=0.5, lw=0, c=np.array(plt.get_cmap("tab10").colors)[gi[o] % 10], rasterized=True)
    axs[r, 1].scatter(xy[o, 0], xy[o, 1], s=0.5, lw=0, c=frac[o], cmap="hsv", vmin=0, vmax=1, rasterized=True)
    name = fn.rsplit("/", 1)[-1][:-4]
    axs[r, 0].set_title(f"{name}: genome", fontsize=9)
    axs[r, 1].set_title(f"{name}: position along genome (cyclic)", fontsize=9)
    for ax in axs[r]:
        ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
fig.tight_layout()
fig.savefig(out, dpi=140)
