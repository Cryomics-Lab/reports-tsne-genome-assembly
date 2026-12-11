#!/usr/bin/env python3
"""Derived data for the report "Can you assemble a genome with t-SNE?" (cryomics.org/reports/tsne-genome-assembly).

    make_report_data.py OUTDIR      (in the experiment directory; needs all_results.jsonl from rescore.py and
                                     nn_results.jsonl from eval_nn.py)

Writes OUTDIR/worms.csv, dotplots.json, metrics.csv, coverage.csv, genomes.csv.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
GEN = {"GCF_000020785.1": "Hydrogenobaculum", "GCF_000020945.1": "Coprothermobacter", "GCF_000246985.2": "Thermococcus",
       "GCF_000020225.1": "Akkermansia", "GCF_000020665.1": "Stenotrophomonas", "GCF_000020645.1": "Chlorobium phaeoclathratiforme",
       "GCF_000020465.1": "Chlorobium limicola", "GCF_000020505.1": "Chlorobaculum parvum"}
FIVE = ["GCF_000020785.1", "GCF_000020945.1", "GCF_000246985.2", "GCF_000020225.1", "GCF_000020665.1"]
SETS = {"hydro": ["GCF_000020785.1"], "copro": ["GCF_000020945.1"], "thermo": ["GCF_000246985.2"], "akk": ["GCF_000020225.1"],
        "steno": ["GCF_000020665.1"], "mix5": FIVE, "chloro3": ["GCF_000020645.1", "GCF_000020465.1", "GCF_000020505.1"]}
ln = {}
for line in open(f"{HERE}/lengths.tsv"):
    k, v = line.split("\t")
    ln[k] = int(v)
allgen = sorted({k.split("|")[0] for k in ln})
SETS["mix20"] = FIVE + [g for g in allgen if g not in FIVE]


def read_run(tag):
    with open(f"{HERE}/runs/{tag}.tsv") as f:
        head = f.readline().rstrip("\n").split("\t")
        rows = [l.rstrip("\n").split("\t") for l in f]
    return head, rows


# genome table
meta = {}
import gzip
for fn in ("bac120_metadata_r232.tsv.gz", "ar53_metadata_r232.tsv.gz"):
    with gzip.open(f"/data/scratch/refdbs/gtdb_r232_reps/{fn}", "rt") as f:
        h = f.readline().rstrip("\n").split("\t")
        ix = {c: h.index(c) for c in ("accession", "gc_percentage", "gtdb_taxonomy")}
        for line in f:
            p = line.rstrip("\n").split("\t")
            a = p[ix["accession"]][3:]
            if a in set(allgen):
                meta[a] = (float(p[ix["gc_percentage"]]), p[ix["gtdb_taxonomy"]].split(";")[-1][3:])
with open(f"{OUT}/genomes.csv", "w") as f:
    f.write("accession,species,length_bp,gc_percent,in_sets\n")
    for a in SETS["mix20"]:
        L = sum(v for k, v in ln.items() if k.startswith(a + "|"))
        sets = " ".join(s for s, g in SETS.items() if a in g)
        f.write(f"{a},\"{meta[a][1]}\",{L},{meta[a][0]:.1f},{sets}\n")

# worms: three 2D maps of Hydrogenobaculum, coloured by position
with open(f"{OUT}/worms.csv", "w") as f:
    f.write("map,x,y,pos_kb\n")
    for tag, name in (("d2_hydroR20_k5", "reads20"), ("d2_hydroR5_k5", "reads5"), ("d2_hydroS5000_k5", "tiles1")):
        _, rows = read_run(tag)
        for r in rows:
            f.write(f"{name},{float(r[1]):.1f},{float(r[2]):.1f},{int(r[0].split('|')[2]) / 1e3:.1f}\n")

# dot plots: rank in the 1D map (and angle, for circle maps) against position along the concatenated genomes,
# <= 3000 points per map
res = {json.loads(l)["tag"]: json.loads(l) for l in open(f"{HERE}/all_results.jsonl")}
rng = np.random.default_rng(1)
dots = {}
for tag, r in res.items():
    if r["args"] not in ("", "--circle auto"):
        continue
    if not (tag.startswith("base_") or tag.startswith("circ_") or tag.startswith("line_")):
        continue
    st = r["set"]
    base = st.split("R")[0].split("S")[0] if st not in SETS else st
    if base not in SETS:
        continue
    head, rows = read_run(tag)
    x = np.array([float(q[1]) for q in rows])
    if head[1] == "angle":
        x = np.mod(x, 360)
    o = np.argsort(x, kind="stable")
    rank = np.empty(len(x), dtype=np.int64)
    rank[o] = np.arange(len(x))
    off, acc = {}, 0
    for g in SETS[base]:
        for k in sorted([k for k in ln if k.startswith(g + "|")], key=lambda s: -ln[s]):
            off[k] = acc
            acc += ln[k]
    pos = np.array([off["|".join(q[0].split("|")[:2])] + int(q[0].split("|")[2]) for q in rows])
    gi = np.array([SETS[base].index(q[0].split("|")[0]) for q in rows])
    keep = np.sort(rng.choice(len(x), min(3000, len(x)), replace=False))
    key = f"{st}|{r['mode']}|{r['L']}|{r['k']}"
    dots[key] = dict(set=st, mode=r["mode"], L=r["L"], k=r["k"], n=r["n"], contigs=r["contigs"], ng50_kb=r["ng50_kb"],
                     joined=round(r["joined"], 3), total_kb=round(acc / 1e3), genomes=[GEN.get(g, meta[g][1]) for g in SETS[base]],
                     rank=np.round(rank[keep] / len(x) * 1000).astype(int).tolist(),
                     pos=np.round(pos[keep] / 1e3).astype(int).tolist(), g=gi[keep].tolist())
    dots[key]["glen"] = [round(sum(ln[k] for k in ln if k.startswith(g + "|")) / 1e3) for g in SETS[base]]   # kb per genome
    if head[1] == "angle":
        # circle maps, for the polar view: the arc the pieces fill (degrees; it starts after the largest empty gap)
        # and each piece's place along that arc in ten-thousandths, so that narrow arcs keep their order
        xs = np.sort(x)
        gaps = np.diff(np.r_[xs, xs[0] + 360])
        j = int(np.argmax(gaps))
        start = xs[(j + 1) % len(xs)]
        arc = 360 - gaps[j]
        dots[key]["arc_start"] = round(float(start), 2)
        dots[key]["arc"] = round(float(arc), 2)
        dots[key]["ang"] = np.round(np.mod(x[keep] - start, 360) / max(arc, 1e-9) * 9999).astype(int).tolist()
json.dump(dots, open(f"{OUT}/dotplots.json", "w"), separators=(",", ":"))

# all scored 1D / circle runs
cols = ["tag", "set", "mode", "L", "k", "args", "n", "contigs", "ng50_kb", "joined", "near", "purity", "rho", "secs"]
with open(f"{OUT}/metrics.csv", "w") as f:
    f.write(",".join(cols) + "\n")
    for tag, r in sorted(res.items()):
        v = []
        for c in cols:
            x = r.get(c, "")
            v.append(f"{x:.4f}" if isinstance(x, float) and c not in ("ng50_kb", "secs") else f"\"{x}\"" if c == "args" else str(x))
        f.write(",".join(v) + "\n")

# map neighbours against coverage (Hydrogenobaculum, 5-mers)
cov_of = {"hydroS5000": ("tiles", 1), "hydroS2500": ("tiles", 2), "hydroS1000": ("tiles", 5), "hydro_L5000": ("tiles", 10),
          "hydroS250": ("tiles", 20), "hydroR5": ("reads", 5), "hydroR10": ("reads", 10), "hydroR20": ("reads", 20),
          "hydroR50": ("reads", 50)}
with open(f"{OUT}/coverage.csv", "w") as f:
    f.write("pieces,coverage,map,nn_overlap,nn_near,chance_overlap,chance_near\n")
    for line in open(f"{HERE}/nn_results.jsonl"):
        r = json.loads(line)
        run = r["run"]
        if not run.endswith("_k5"):
            continue
        mp, rest = run.split("_", 1)
        rest = rest[:-3]
        if mp == "base":
            mp = "line"
        if rest not in cov_of or mp not in ("line", "circ", "d2", "d2dd"):
            continue
        kind, c = cov_of[rest]
        name = {"line": "line", "circ": "circle", "d2": "plane", "d2dd": "plane with dedup"}[mp]
        f.write(f"{kind},{c},{name},{r['nn_overlap']},{r['nn_near']},{r['chance_overlap']},{r['chance_near']}\n")
print("wrote", OUT)

# depth series: 2D maps of Hydrogenobaculum reads at 10 coverages x 3 median read lengths, <= 10,000 points each,
# with each map's neighbour overlap (eval_nn.py), and the kNN neighbour-sharing statistic and intrinsic-dimension
# estimate from fastsne --diag (quartiles over reads)
DEPTHS, RLENS = [1, 2, 3, 5, 7, 10, 15, 20, 30, 50], [2000, 5000, 10000]
nn = {}
if os.path.exists(f"{HERE}/nn_depth.jsonl"):
    for line in open(f"{HERE}/nn_depth.jsonl"):
        r = json.loads(line)
        nn[r["run"]] = r
depth = {"genome_kb": round(ln["GCF_000020785.1|NC_011126.1"] / 1e3, 1), "maps": []}
for c in DEPTHS:
    for l in RLENS:
        tag = f"d2_depth_c{c}_l{l}"
        if not os.path.exists(f"{HERE}/runs/{tag}.tsv"):
            continue
        _, rows = read_run(tag)
        share, idim = [], []
        for line in list(open(f"{HERE}/diag/depth_c{c}_l{l}.tsv"))[1:]:
            f = line.rstrip("\n").split("\t")
            share.append(float(f[6]))
            idim.append(float(f[5]))
        keep = np.sort(rng.choice(len(rows), min(10000, len(rows)), replace=False))
        q = np.percentile(share, [25, 50, 75])
        r = nn.get(tag, {})
        qi = np.percentile(idim, [25, 50, 75])
        depth["maps"].append(dict(cov=c, len=l, n=len(rows), share_q=[round(float(v), 3) for v in q],
                                  idim_q=[round(float(v), 2) for v in qi],
                                  nn_overlap=r.get("nn_overlap"), nn_near=r.get("nn_near"),
                                  x=[round(float(rows[i][1]), 1) for i in keep], y=[round(float(rows[i][2]), 1) for i in keep],
                                  pos=[int(rows[i][0].split("|")[2]) // 1000 for i in keep]))
json.dump(depth, open(f"{OUT}/depth.json", "w"), separators=(",", ":"))
print("depth maps:", len(depth["maps"]))

# five genomes mixed, each at its own depth (5 kb reads, 5-mers), with and without 5% substitutions: quartiles of the
# intrinsic dimension and neighbour sharing of each genome's reads
MIXDEP = {"GCF_000020665.1": 3, "GCF_000246985.2": 7, "GCF_000020785.1": 15, "GCF_000020225.1": 30, "GCF_000020945.1": 50}
depth["mix"] = []
for e in ("0", "0.05"):
    per = {}
    for line in list(open(f"{HERE}/diag/mixdepth_e{e}.tsv"))[1:]:
        f = line.rstrip("\n").split("\t")
        per.setdefault(f[0].split("|")[0], []).append((float(f[5]), float(f[6])))
    for g, v in per.items():
        a = np.array(v)
        depth["mix"].append(dict(error=float(e), genome=g, cov=MIXDEP[g], n=len(a),
                                 idim_q=[round(float(x), 2) for x in np.percentile(a[:, 0], [25, 50, 75])],
                                 share_q=[round(float(x), 3) for x in np.percentile(a[:, 1], [25, 50, 75])]))
json.dump(depth, open(f"{OUT}/depth.json", "w"), separators=(",", ":"))
print("depth mix rows:", len(depth["mix"]))
