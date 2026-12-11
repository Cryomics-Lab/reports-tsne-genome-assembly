#!/usr/bin/env python3
"""Score a 1D t-SNE of genome shreds as an assembly, and draw its dot plot.

    eval1d.py run.tsv lengths.tsv --len L --step S [--png out.png] [--title T]   -> one JSON line on stdout

run.tsv: fastsne --dims 1 output (id x), id = genome|record|start (tools/shred_tnf.py).
lengths.tsv: genome|record<TAB>length.

Shreds are sorted by x; two neighbours in that order are joined when they come from the same sequence and overlap
by at least half the shorter of the two (ids genome|record|start|length for reads; without a length, a window is
--len long). Runs of joined shreds are the "contigs"; a contig's length is the length of the union of its pieces on the
sequence (a chain of overlapping pieces, so one stretch of the genome). --circular (circle maps) also joins the last
piece in x order to the first. Reported: contigs, NG50 (as a fraction of the total sequence length,
contig spans capped at the sequence length), joined (fraction of adjacent pairs joined), purity (fraction of
adjacent pairs from the same genome), near (fraction of adjacent pairs within twice the longer piece's length of each
other along the same sequence, which needs no overlap), and the rank correlation |rho| of x with position along each sequence
cut at the place that maximises it (best circular rotation, either orientation; the mean over sequences).
"""
import argparse
import json
import sys

import numpy as np


def union_len(p, l, n):
    """length of the union of intervals [p, p + l) on a circle of length n"""
    iv = []
    for a, b in zip(p.tolist(), l.tolist()):
        e = a + b
        if e > n:
            iv += [(a, n), (0, e - n)]
        else:
            iv.append((a, e))
    iv.sort()
    tot, cs, ce = 0, iv[0][0], iv[0][1]
    for a, e in iv[1:]:
        if a > ce:
            tot += ce - cs
            cs, ce = a, e
        else:
            ce = max(ce, e)
    return min(tot + ce - cs, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("lengths")
    ap.add_argument("--len", type=int, required=True)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--png")
    ap.add_argument("--title", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--circular", action="store_true")
    a = ap.parse_args()
    ln = {}
    for line in open(a.lengths):
        k, v = line.split("\t")
        ln[k] = int(v)
    ids, xs = [], []
    with open(a.run) as f:
        next(f)
        for line in f:
            i, x = line.rstrip("\n").split("\t")
            ids.append(i)
            xs.append(float(x))
    x = np.array(xs)
    seqn = np.array(["|".join(i.split("|")[:2]) for i in ids])
    gen = np.array([i.split("|")[0] for i in ids])
    parts = [i.split("|") for i in ids]
    pos = np.array([int(p[2]) for p in parts])
    rl = np.array([int(p[3]) if len(p) > 3 else a.len for p in parts])
    seqs = sorted(set(seqn), key=lambda s: (s.split("|")[0], -ln[s]))
    o = np.argsort(x, kind="stable")
    if a.circular:
        o = np.concatenate([o, o[:1]])
    sq, ps, gn, ll = seqn[o], pos[o], gen[o], rl[o]
    same = sq[1:] == sq[:-1]
    L = np.array([ln[s] for s in sq])
    df = (ps[1:] - ps[:-1]) % L[1:]   # forward distance from one start to the next
    fwd = df <= L[1:] // 2
    d = np.where(fwd, df, L[1:] - df)
    ov = np.where(fwd, np.minimum(ll[:-1] - d, ll[1:]), np.minimum(ll[1:] - d, ll[:-1]))
    join = same & (ov >= 0.5 * np.minimum(ll[:-1], ll[1:]))
    near = same & (d <= 2 * np.maximum(ll[:-1], ll[1:]))
    if a.circular:   # o[-1] is o[0] again: a joined wrap merges the last contig into the first
        wrapj, join, o, near = join[-1], join[:-1], o[:-1], near[:-1]
        sq, ll = sq[:-1], ll[:-1]
    else:
        wrapj = False
    # contigs
    brk = np.concatenate([[0], np.nonzero(~join)[0] + 1, [len(o)]])
    sizes = np.diff(brk)
    groups = [list(range(b0, b1)) for b0, b1 in zip(brk[:-1], brk[1:])]
    if wrapj and len(groups) > 1:
        groups[0] = groups.pop() + groups[0]
        sizes = sizes[:-1]
    spans = np.sort(np.array([union_len(ps[g], ll[g], ln[sq[g[0]]]) for g in groups]))[::-1]
    total = sum(ln[s] for s in seqs)
    c = np.cumsum(spans)
    ng50 = spans[np.searchsorted(c, total / 2)] if c[-1] >= total / 2 else 0
    # rank correlation with position, best rotation / orientation, per sequence
    rhos = []
    for s in seqs:
        m = seqn == s
        if m.sum() < 3:
            continue
        rx = np.argsort(np.argsort(x[m])).astype(float)
        p = pos[m]
        best = 0
        for cut in np.linspace(0, ln[s], 64, endpoint=False):
            rp = np.argsort(np.argsort((p - cut) % ln[s])).astype(float)
            best = max(best, abs(np.corrcoef(rx, rp)[0, 1]))
        rhos.append(best)
    res = dict(tag=a.tag, n=len(o), contigs=int(len(sizes)), ng50_kb=round(ng50 / 1e3, 1), joined=float(join.mean()), purity=float((gn[1:] == gn[:-1]).mean()),
               near=float(near.mean()), rho=float(np.mean(rhos)), largest=float(spans[0] / max(ln[s] for s in seqs)))
    print(json.dumps(res))
    if a.png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        off, acc = {}, 0
        for s in seqs:
            off[s] = acc
            acc += ln[s]
        gx = np.array([off[s] for s in seqn]) + pos
        rank = np.empty(len(o))
        rank[o] = np.arange(len(o))
        fig, ax = plt.subplots(figsize=(6, 6))
        gl = sorted(set(gen))
        cmap = plt.get_cmap("tab10")
        for gi, g in enumerate(gl):
            m = gen == g
            ax.scatter(gx[m] / 1e6, rank[m], s=1, lw=0, color=cmap(gi % 10), label=g, rasterized=True)
        for s in seqs[1:]:
            ax.axvline(off[s] / 1e6, color="0.85", lw=0.5, zorder=0)
        ax.set_xlim(0, acc / 1e6)
        ax.set_ylim(0, len(o))
        ax.set_xlabel("true position (Mb)")
        ax.set_ylabel("1D t-SNE rank")
        ax.set_title(f"{a.title}\ncontigs {len(sizes)}  NG50 {ng50/1e3:.0f} kb  joined {join.mean():.3f}  |rho| {np.mean(rhos):.2f}", fontsize=9)
        if len(gl) > 1:
            ax.legend(markerscale=8, fontsize=7, loc="upper left", frameon=False)
        fig.tight_layout()
        fig.savefig(a.png, dpi=130)


if __name__ == "__main__":
    main()
