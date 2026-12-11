"""worms.json for the report: single-linkage worms of the Hydrogenobaculum 5 kb read maps at each coverage.
Per map, up to 5000 reads with their start (kb) and worm (worms ranked by where their main stretch starts;
-1 = cluster under 10 reads), and per cutoff the summary numbers in slink_stats."""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from slink_stats import stats, segments, runs, load
OUT = sys.argv[1]; rng = np.random.default_rng(7)
res = {"cuts": [2, 3, 5], "maps": []}
for c in (1, 2, 3, 5, 7, 10, 15, 20, 30, 50):
    p = f"{HERE}/runs/d2_depth_c{c}_l5000.tsv"
    xy, st, ln = load(p)
    entry = {"cov": c, "n": len(st), "summary": {}}
    for cut in res["cuts"]:
        s, lab, n = stats(p, cut)
        s["segments"] = segments(st, lab, n, minrun=max(3, c // 2))
        entry["summary"][str(cut)] = s
        if cut == 3:
            big = [k for k in range(len(n)) if n[k] >= 10]
            start = {}
            for k in big:
                m = np.where(lab == k)[0]
                R = max(runs([(st[i], st[i] + ln[i]) for i in m]), key=lambda r: len(r[2]))
                start[k] = R[0] % 1559514
            rank = {k: r for r, k in enumerate(sorted(big, key=lambda k: start[k]))}
            keep = np.sort(rng.choice(len(st), min(5000, len(st)), replace=False))
            entry["pos"] = [int(st[i] // 1000) for i in keep]
            entry["worm"] = [rank.get(int(lab[i]), -1) for i in keep]
            entry["worms"] = len(big)
    res["maps"].append(entry)
json.dump(res, open(f"{OUT}/worm_clusters.json", "w"), separators=(",", ":"))
for m in res["maps"]:
    s = m["summary"]["3"]; print(m["cov"], s["worms"], s["segments"], s["one_stretch"], s["in_worms"], s["reads_per_worm"])
