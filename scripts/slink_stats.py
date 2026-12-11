"""Single-linkage worms of the depth maps and how one-to-one they are with stretches of chromosome.
cluster -> stretch: share of reads lying in their cluster's largest contiguous run (intervals joined when they
touch, circular genome); stretch -> cluster: share of covered 1 kb bins, among bins covered by a cluster of >= 10
reads, that one cluster alone covers."""
import os, sys, json, numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from slink import load
GL = 1559514

def labels(xy, cut):
    p = cKDTree(xy).query_pairs(cut, output_type="ndarray")
    g = coo_matrix((np.ones(len(p)), (p[:, 0], p[:, 1])), shape=(len(xy),) * 2)
    return connected_components(g, directed=False)[1]

def runs(iv):
    """contiguous runs of intervals on a circle: list of (start, end, member indices)"""
    o = sorted(range(len(iv)), key=lambda i: iv[i][0]); R = []
    for i in o:
        s, e = iv[i]
        if R and s <= R[-1][1]: R[-1][1] = max(R[-1][1], e); R[-1][2].append(i)
        else: R.append([s, e, [i]])
    if len(R) > 1 and R[-1][1] >= GL + R[0][0]:          # wrap: last run reaches past the origin into the first
        R[0][2] += R[-1][2]; R[0][0] = R[-1][0] - GL; R.pop()
    return R

def stats(path, cut, minsize=10):
    xy, st, ln = load(path); lab = labels(xy, cut); n = np.bincount(lab)
    big = np.where(n >= minsize)[0]
    inrun, tot, cover = 0, 0, np.zeros((GL // 1000 + 1,), int)
    members = []
    for c in big:
        m = np.where(lab == c)[0]
        R = runs([(st[i], st[i] + ln[i]) for i in m])
        inrun += max(len(r[2]) for r in R); tot += len(m)
        hit = np.zeros_like(cover, bool)
        for i in m:
            a, b = st[i] // 1000, (st[i] + ln[i]) // 1000
            idx = np.arange(a, b + 1) % len(cover); hit[idx] = True
        cover += hit
        members.append(m)
    cov = cover[cover > 0]
    return dict(cut=cut, n=len(xy), clusters=len(n), worms=len(big), in_worms=round(tot / len(xy), 3),
                one_stretch=round(inrun / max(tot, 1), 3), one_cluster=round(float((cov == 1).mean()), 3) if len(cov) else None,
                genome_in_worms=round(float((cover > 0).mean()), 3),
                reads_per_worm=round(tot / max(len(big), 1), 1)), lab, n
if __name__ == "__main__":
    for cut in (2, 3, 5):
        print("cut", cut)
        for c in (1, 2, 3, 5, 7, 10, 15, 20, 30, 50):
            print(f"  {c:3d}x", stats(f"{HERE}/runs/d2_depth_c{c}_l5000.tsv", cut)[0])

def segments(st, lab, n, minsize=10, minrun=3):
    """walk the genome in read-start order; runs of one worm label shorter than minrun reads are noise and dropped;
    returns the number of runs left (circular: a run split by the origin counts once)"""
    o = np.argsort(st); L = [lab[i] for i in o if n[lab[i]] >= minsize]
    R = []
    for x in L:
        if R and R[-1][0] == x: R[-1][1] += 1
        else: R.append([x, 1])
    R = [r for r in R if r[1] >= minrun]
    M = []
    for x, k in R:
        if M and M[-1][0] == x: M[-1][1] += k
        else: M.append([x, k])
    if len(M) > 1 and M[0][0] == M[-1][0]: M.pop()
    return len(M)
