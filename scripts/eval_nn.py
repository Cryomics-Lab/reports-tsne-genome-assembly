#!/usr/bin/env python3
"""Genomic neighbour preservation of any fastsne map (line, circle or plane).

    eval_nn.py lengths.tsv --len L run1.tsv [run2.tsv ...]   -> one JSON line per run

For each point, the fraction of its 10 nearest map neighbours that overlap it in the genome by at least half the
shorter of the two pieces (ids genome|record|start[|length]; windows without a length are --len long), and the
fraction from the same genome; nn_near: the fraction within twice the longer piece's length along the genome
(needs no overlap). Circle maps (column "angle") use the angular distance. Also the same fractions
for 10 random points from the same genome (the chance level).
"""
import argparse
import json

import numpy as np
from scipy.spatial import cKDTree

NN = 10


def load(fn, dlen):
    with open(fn) as f:
        head = f.readline().rstrip("\n").split("\t")
        rows = [l.rstrip("\n").split("\t") for l in f]
    ids = [r[0] for r in rows]
    Y = np.array([[float(v) for v in r[1:len(head)]] for r in rows])
    parts = [i.split("|") for i in ids]
    seq = np.array(["|".join(p[:2]) for p in parts])
    gen = np.array([p[0] for p in parts])
    pos = np.array([int(p[2]) for p in parts])
    rl = np.array([int(p[3]) if len(p) > 3 else dlen for p in parts])
    return head, Y, seq, gen, pos, rl


def overlap_ok(i, j, seq, pos, rl, ln):
    L = np.array([ln[s] for s in seq[i]])
    df = (pos[j] - pos[i]) % L
    fwd = df <= L // 2
    d = np.where(fwd, df, L - df)
    ov = np.where(fwd, np.minimum(rl[i] - d, rl[j]), np.minimum(rl[j] - d, rl[i]))
    return (seq[i] == seq[j]) & (ov >= 0.5 * np.minimum(rl[i], rl[j])), (seq[i] == seq[j]) & (d <= 2 * np.maximum(rl[i], rl[j]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lengths")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--len", type=int, default=5000)
    a = ap.parse_args()
    ln = {}
    for line in open(a.lengths):
        k, v = line.split("\t")
        ln[k] = int(v)
    rng = np.random.default_rng(1)
    for fn in a.runs:
        head, Y, seq, gen, pos, rl = load(fn, a.len)
        if head[1] == "angle":
            t = np.deg2rad(Y[:, 0])
            Y = np.c_[np.cos(t), np.sin(t)]   # chord order = angular order
        _, nb = cKDTree(Y).query(Y, NN + 1)
        nb = nb[:, 1:]
        i = np.repeat(np.arange(len(Y)), NN)
        j = nb.ravel()
        ok, nr = overlap_ok(i, j, seq, pos, rl, ln)
        # chance: random partners from the same genome
        jr = np.empty_like(i)
        for g in np.unique(gen):
            m = np.nonzero(gen[i] == g)[0]
            pool = np.nonzero(gen == g)[0]
            jr[m] = rng.choice(pool, len(m))
        okr, nrr = overlap_ok(i, jr, seq, pos, rl, ln)
        print(json.dumps(dict(run=fn.rsplit("/", 1)[-1][:-4], dims=Y.shape[1] if head[1] != "angle" else "circle",
                              nn_overlap=round(float(ok.mean()), 4), nn_same_genome=round(float((gen[i] == gen[j]).mean()), 4),
                              chance_overlap=round(float(okr.mean()), 4), nn_near=round(float(nr.mean()), 4),
                              chance_near=round(float(nrr.mean()), 4))))


if __name__ == "__main__":
    main()
