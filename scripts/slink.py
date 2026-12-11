"""Single-linkage clusters of a 2D map: join two reads when their map distance is under f times the map's median
nearest-neighbour distance; report cluster sizes and, from true positions, each cluster's genome span and the depth
implied by its reads (summed read length / union of read intervals)."""
import sys, json, numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

def load(path):
    ids, xy = [], []
    for line in list(open(path))[1:]:
        f = line.rstrip("\n").split("\t"); ids.append(f[0]); xy.append((float(f[1]), float(f[2])))
    st = np.array([int(i.split("|")[2]) for i in ids]); ln = np.array([int(i.split("|")[3]) for i in ids])
    return np.array(xy), st, ln

def union_len(iv):
    iv = sorted(iv); tot, cs, ce = 0, *iv[0]
    for s, e in iv[1:]:
        if s > ce: tot += ce - cs; cs, ce = s, e
        else: ce = max(ce, e)
    return tot + ce - cs

def clusters(xy, f):
    t = cKDTree(xy); d1 = t.query(xy, 2)[0][:, 1]; cut = f * np.median(d1)
    p = t.query_pairs(cut, output_type="ndarray")
    g = coo_matrix((np.ones(len(p)), (p[:, 0], p[:, 1])), shape=(len(xy),) * 2)
    return connected_components(g, directed=False)[1]

if __name__ == "__main__":
    path, f, G = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    xy, st, ln = load(path); lab = clusters(xy, f)
    out = []
    for c in np.unique(lab):
        m = np.where(lab == c)[0]
        span = union_len([(st[i], st[i] + ln[i]) for i in m])   # tiles ignore the circular wrap; fine at this scale
        out.append(dict(n=len(m), bases=int(ln[m].sum()), span=int(span)))
    print(json.dumps(dict(run=path, f=f, clusters=out)))
