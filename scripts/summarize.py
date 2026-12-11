#!/usr/bin/env python3
"""Figures for the 1D t-SNE assembly experiment.

    summarize.py   (in the experiment directory; reads results_*.jsonl and runs/*.tsv, writes fig_*.png)
"""
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SETS = ["hydro", "copro", "thermo", "akk", "steno", "mix5", "chloro3", "mix20"]
NAMES = {"hydro": "Hydrogenobaculum 1.56 Mb", "copro": "Coprothermobacter 1.42 Mb", "thermo": "Thermococcus 2.22 Mb",
         "akk": "Akkermansia 2.66 Mb", "steno": "Stenotrophomonas 4.57 Mb", "mix5": "the five, mixed",
         "chloro3": "3 Chlorobiaceae, mixed", "mix20": "20 genomes (73 Mb), mixed"}
GEN = {"GCF_000020785.1": "hydro", "GCF_000020945.1": "copro", "GCF_000246985.2": "thermo",
       "GCF_000020225.1": "akk", "GCF_000020665.1": "steno"}
LS = [1000, 2000, 5000, 10000, 20000]
ln = {}
for line in open(f"{HERE}/lengths.tsv"):
    k, v = line.split("\t")
    ln[k] = int(v)
for a in sorted({k.split("|")[0] for k in ln}):
    GEN.setdefault(a, a)
ORDER = ["hydro", "copro", "thermo", "akk", "steno"] + sorted(set(GEN.values()) - {"hydro", "copro", "thermo", "akk", "steno"})
off, acc = {}, 0
for g in ORDER:
    acc_g = [k for k in ln if GEN.get(k.split("|")[0]) == g]
    for k in sorted(acc_g, key=lambda s: -ln[s]):
        off[k] = acc
        acc += ln[k]
TOTAL = acc
COL = dict(zip(ORDER, plt.get_cmap("tab10").colors[:5] + plt.get_cmap("tab20b").colors))


def load(tag):
    ids, xs = [], []
    with open(f"{HERE}/runs/{tag}.tsv") as f:
        next(f)
        for line in f:
            i, x = line.rstrip("\n").split("\t")
            ids.append(i)
            xs.append(float(x))
    seq = ["|".join(i.split("|")[:2]) for i in ids]
    gx = np.array([off[s] for s in seq]) + np.array([int(i.split("|")[2]) for i in ids])
    g = np.array([GEN[i.split("|")[0]] for i in ids])
    x = np.array(xs)
    r = np.empty(len(x))
    r[np.argsort(x, kind="stable")] = np.arange(len(x))
    return gx, r, g


def dot(ax, tag, res=None, title=None):
    gx, r, g = load(tag)
    lo = min(off[k] for k in off if GEN[k.split("|")[0]] in set(g))
    hi = max(off[k] + ln[k] for k in off if GEN[k.split("|")[0]] in set(g))
    for gg in ORDER:
        m = g == gg
        if m.any():
            ax.scatter((gx[m] - lo) / 1e6, r[m], s=0.3, lw=0, color=COL[gg], rasterized=True)
    ax.set_xlim(0, (hi - lo) / 1e6)
    ax.set_ylim(0, len(r))
    ax.set_yticks([])
    ax.tick_params(labelsize=6)
    if title:
        ax.set_title(title, fontsize=7)
    if res:
        ax.text(0.02, 0.98, f"{res['contigs']} ctg\nNG50 {res['ng50_kb']:.0f} kb\n|rho| {res['rho']:.2f}", transform=ax.transAxes,
                va="top", fontsize=5.5, bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))


def results(fn):
    return {r["tag"]: r for r in map(json.loads, open(f"{HERE}/{fn}")) if "error" not in r}


def main():
    base = results("results_base.jsonl")
    if os.path.exists(f"{HERE}/results_multi.jsonl"):
        base.update(results("results_multi.jsonl"))
    # dot plot grids, one per k
    for k in (4, 5):
        fig, axs = plt.subplots(len(SETS), len(LS), figsize=(2.1 * len(LS), 2.1 * len(SETS)))
        for i, s in enumerate(SETS):
            for j, L in enumerate(LS):
                tag = f"base_{s}_L{L}_k{k}"
                ax = axs[i, j]
                if tag in base:
                    dot(ax, tag, base[tag], f"{L // 1000} kb shreds" if i == 0 else None)
                else:
                    ax.set_xticks([]); ax.set_yticks([])
                    for sp in ax.spines.values():
                        sp.set_visible(False)
                if j == 0:
                    ax.set_ylabel(NAMES[s], fontsize=7)
                if i == len(SETS) - 1:
                    ax.set_xlabel("true position (Mb)", fontsize=7)
        fig.suptitle(f"1D t-SNE rank (y) vs true position (x): {k}-mers, windows every L/10, default parameters", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.98))
        fig.savefig(f"{HERE}/fig_dotplots_k{k}.png", dpi=150)
        plt.close(fig)
    # metrics vs shred length
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.6))
    for s in SETS:
        for k, ls in ((4, "-"), (5, "--")):
            rr = [base.get(f"base_{s}_L{L}_k{k}") for L in LS]
            c = COL.get(s, {"mix5": "k", "chloro3": "0.5", "mix20": "m"}.get(s, "k"))
            for ax, key in zip(axs, ("ng50_kb", "contigs", "joined", "rho")):
                ax.plot(LS, [r[key] if r else np.nan for r in rr], ls, color=c, marker="o", ms=3,
                        label=f"{s} k{k}" if key == "ng50_kb" else None)
    for ax, key in zip(axs, ("NG50 (kb)", "contigs", "adjacent shreds overlapping", "|rho| with position")):
        ax.set_xscale("log")
        ax.set_xlabel("shred length (bp)")
        ax.set_title(key, fontsize=9)
    axs[0].set_yscale("log")
    axs[1].set_yscale("log")
    axs[0].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(f"{HERE}/fig_metrics_vs_length.png", dpi=150)
    plt.close(fig)
    if not os.path.exists(f"{HERE}/results_var.jsonl"):
        return
    var = results("results_var.jsonl")
    # variation: NG50 and |rho| per parameter setting, for each set / L / k
    groups = defaultdict(dict)
    for tag, r in var.items():
        b = f"{r['set']}_L{r['L']}_k{r['k']}"
        groups[b][tag[len("var_") + len(b) + 1:]] = r
    for b in groups:
        d = f"base_{b}"
        if d in base:
            groups[b]["default"] = base[d]
    labels = ["default", "pca_s2", "pca_s3"] + [f"rand_s{i}" for i in range(1, 6)] + \
             ["it250", "it750", "it3750", "it9750", "rand_it250", "rand_it750", "rand_it3750", "rand_it9750",
              "perp5", "perp10", "perp30", "ee4", "ee32", "eeit1000", "exag2", "exag4"]
    nice = {"default": "default (pca, seed 1, 1750 it)", "pca_s2": "pca, kNN seed 2", "pca_s3": "pca, kNN seed 3",
            "it250": "pca 250 it", "it750": "pca 750 it", "it3750": "pca 3750 it", "it9750": "pca 9750 it",
            "rand_it250": "random 250 it", "rand_it750": "random 750 it", "rand_it3750": "random 3750 it",
            "rand_it9750": "random 9750 it", "perp5": "perplexity 5", "perp10": "perplexity 10",
            "perp30": "k 96, perplexity 30", "ee4": "early exag 4", "ee32": "early exag 32",
            "eeit1000": "early exag for 1000 it", "exag2": "late exag 2", "exag4": "late exag 4"}
    nice.update({f"rand_s{i}": f"random init, seed {i}" for i in range(1, 6)})
    keys = sorted(groups)
    fig, axs = plt.subplots(1, 2, figsize=(13, 7.5), sharey=True)
    for ax, key, xl in zip(axs, ("ng50_kb", "rho"), ("NG50 (kb)", "|rho| with position")):
        for bi, b in enumerate(keys):
            ys = np.arange(len(labels)) + (bi - len(keys) / 2) * 0.08
            v = [groups[b].get(l, {}).get(key, np.nan) for l in labels]
            s = b.split("_")[0]
            ax.scatter(v, ys, s=12, color=COL.get(s, "k"), marker="o" if b.endswith("k4") else "^",
                       alpha=0.5 + 0.5 * ("L10000" in b), label=b if key == "ng50_kb" else None)
        ax.set_xlabel(xl)
        if key == "ng50_kb":
            ax.set_xscale("log")
        for y in (2.5, 7.5, 15.5, 18.5, 21.5):
            ax.axhline(y, color="0.85", lw=0.5)
    axs[0].set_yticks(np.arange(len(labels)))
    axs[0].set_yticklabels([nice.get(l, l) for l in labels], fontsize=8)
    axs[0].invert_yaxis()
    axs[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("How much does it vary? (circles 4-mers, triangles 5-mers; faint 2 kb, solid 10 kb shreds)", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{HERE}/fig_variation.png", dpi=150)
    plt.close(fig)
    # seed replicates side by side
    for b in ("hydro_L10000_k5", "mix5_L10000_k5", "hydro_L2000_k4"):
        tags = [f"base_{b}"] + [f"var_{b}_pca_s{i}" for i in (2, 3)] + [f"var_{b}_rand_s{i}" for i in (1, 2, 3)]
        fig, axs = plt.subplots(1, len(tags), figsize=(2.6 * len(tags), 2.8))
        for ax, t in zip(axs, tags):
            r = base.get(t) or var.get(t)
            if r and os.path.exists(f"{HERE}/runs/{t}.tsv"):
                dot(ax, t, r, t.replace(f"var_{b}_", "").replace(f"base_{b}", "default"))
        fig.suptitle(f"replicates: {b}", fontsize=9)
        fig.tight_layout()
        fig.savefig(f"{HERE}/fig_replicates_{b}.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
