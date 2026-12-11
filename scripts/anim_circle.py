#!/usr/bin/env python3
"""Animate a circle map from fastsne --trace: one frame per traced iteration, each piece drawn at its angle on the
t-SNE circle and at a radius set by how far along its own genome it starts, coloured by genome.

    anim_circle.py map.tsv map.trace lengths.tsv OUT.mp4 [--gif OUT.gif] [--fps 30] [--title T]

map.tsv: fastsne --circle output (id angle), ids genome|record|start[...]; map.trace: --trace output of the same run
(int64 N, then per frame int32 iteration and N float32 angles in degrees, in the rows' order); lengths.tsv:
genome|record<TAB>length.
"""
import argparse
import os
import subprocess
import tempfile
from multiprocessing import Pool

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]   # report --c1..c8
NAMES = {"GCF_000020785.1": "Hydrogenobaculum", "GCF_000020945.1": "Coprothermobacter", "GCF_000246985.2": "Thermococcus",
         "GCF_000020225.1": "Akkermansia", "GCF_000020665.1": "Stenotrophomonas"}
ORDER = ["GCF_000020785.1", "GCF_000020945.1", "GCF_000246985.2", "GCF_000020225.1", "GCF_000020665.1"]


def load(a):
    ids = [l.split("\t", 1)[0] for l in list(open(a.map))[1:]]
    ln = {l.split("\t")[0]: int(l.split("\t")[1]) for l in open(a.lengths)}
    genomes = [g for g in ORDER if any(i.startswith(g + "|") for i in ids)] or sorted({i.split("|")[0] for i in ids})
    gi = np.array([genomes.index(i.split("|")[0]) for i in ids])
    # fraction along the piece's own genome: records of a genome placed end to end, longest first
    off, tot = {}, {}
    for g in genomes:
        acc = 0
        for k in sorted([k for k in ln if k.startswith(g + "|")], key=lambda k: -ln[k]):
            off[k] = acc; acc += ln[k]
        tot[g] = acc
    frac = np.array([(off["|".join(i.split("|")[:2])] + int(i.split("|")[2])) / tot[i.split("|")[0]] for i in ids])
    raw = open(a.trace, "rb").read()
    N = int(np.frombuffer(raw[:8], np.int64)[0])
    assert N == len(ids), "trace and map have different numbers of rows"
    fs = 4 + 4 * N
    nf = (len(raw) - 8) // fs
    its = np.array([np.frombuffer(raw[8 + f * fs: 12 + f * fs], np.int32)[0] for f in range(nf)])
    ang = np.stack([np.frombuffer(raw[12 + f * fs: 8 + (f + 1) * fs], np.float32) for f in range(nf)])
    return genomes, gi, frac, its, ang


def frame(job):
    f, path = job
    G = STATE
    fig = plt.figure(figsize=(7.2, 7.2), dpi=150)
    ax = fig.add_axes([0.11, 0.05, 0.78, 0.74], projection="polar")
    ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
    th = np.deg2rad(G["ang"][f])
    r = 0.35 + 0.65 * G["frac"]
    ax.scatter(th, r, c=G["cols"], s=1.6, linewidths=0, alpha=0.9, rasterized=True)
    ax.plot(np.linspace(0, 2 * np.pi, 361), np.full(361, 0.33), color="#7a8a94", lw=1.2)
    ax.set_ylim(0, 1.0); ax.set_yticks([0.35, 0.35 + 0.65 * 0.5, 1.0]); ax.set_yticklabels(["0%", "50%", "100%"], color="#5b6b75", fontsize=9)
    ax.set_rlabel_position(8)
    ax.set_xticks(np.deg2rad([0, 90, 180, 270])); ax.set_xticklabels(["0°", "90°", "180°", "270°"], color="#5b6b75", fontsize=9)
    ax.grid(color="#dde3e7", lw=0.6); ax.spines["polar"].set_visible(False)
    ax.text(0, 0, "t-SNE\ncircle", ha="center", va="center", fontsize=9, color="#5b6b75")
    it = int(G["its"][f])
    phase = "early exaggeration" if it < 250 else ""
    fig.text(0.04, 0.965, G["title"], fontsize=13, color="#1d2a31", weight="bold", va="top")
    fig.text(0.04, 0.925, f"iteration {it:4d}  {phase}", fontsize=11, color="#1d2a31", va="top", family="monospace")
    fig.text(0.04, 0.893, "angle: position on the map · distance from the centre: how far along its own genome", fontsize=9,
             color="#5b6b75", va="top")
    x = 0.04
    for k, g in enumerate(G["genomes"]):
        fig.text(x, 0.862, "●", color=COLORS[k], fontsize=11, va="top")
        name = NAMES.get(g, g)
        fig.text(x + 0.022, 0.86, name, color="#1d2a31", fontsize=9, va="top", style="italic")
        x += 0.03 + 0.0115 * len(name)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


STATE = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("map"); ap.add_argument("trace"); ap.add_argument("lengths"); ap.add_argument("out")
    ap.add_argument("--gif"); ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--title", default="Five genomes on a t-SNE circle (10 kb windows, 5-mers)")
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    genomes, gi, frac, its, ang = load(a)
    STATE.update(genomes=genomes, frac=frac, its=its, ang=ang, title=a.title, cols=np.array(COLORS)[gi])
    with tempfile.TemporaryDirectory() as td:
        jobs = [(f, f"{td}/f{f:05d}.png") for f in range(len(its))]
        with Pool(a.procs) as p:
            p.map(frame, jobs)
        last = len(its) - 1
        for k in range(1, 2 * a.fps):   # hold the last frame for two seconds
            os.symlink(jobs[last][1], f"{td}/f{last + k:05d}.png")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", f"{td}/f%05d.png",
                        "-vf", "scale=1080:1080", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", a.out], check=True)
        if a.gif:
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", a.out, "-vf",
                            "fps=15,scale=540:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse",
                            a.gif], check=True)
    print("wrote", a.out, a.gif or "")


if __name__ == "__main__":
    main()
