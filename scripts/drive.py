#!/usr/bin/env python3
"""Run fastsne_cpu --dims 1 over a list of jobs and score each one with eval1d.py.

    drive.py jobs.tsv results.jsonl [--par 3] [--threads 6] [--png]

jobs.tsv: tag<TAB>set<TAB>L<TAB>k<TAB>extra fastsne args. Jobs whose tag is already in results.jsonl are skipped.
"""
import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
FS = os.environ.get("FASTSNE_CPU", "fastsne_cpu")   # path to fastsne_cpu; default: on PATH


def run(job, threads, png):
    tag, st, L, k, extra = job
    L = int(L)
    out = f"{HERE}/runs/{tag}.tsv"
    t0 = time.time()
    dims = [] if "--dims" in extra else ["--dims", "1"]
    r = subprocess.run([FS, "-i", f"{HERE}/shreds/{st}_L{L}_k{k}.tsv", "-o", out, "--threads", str(threads)] + dims
                       + extra.split(), capture_output=True, text=True)
    if "--dims 2" in extra:   # 2D maps are scored by eval_nn.py, not as a line
        return dict(tag=tag, set=st, L=L, k=int(k), args=extra, secs=round(time.time() - t0, 1))
    dt = time.time() - t0
    if r.returncode:
        return dict(tag=tag, error=r.stderr[-500:])
    ev = [f"{HERE}/eval1d.py", out, f"{HERE}/lengths.tsv", "--len", str(L), "--step", str(L // 10), "--tag", tag]
    if "--circle" in extra:
        ev.append("--circular")
    if png:
        ev += ["--png", f"{HERE}/png/{tag}.png", "--title", f"{st} L={L} k={k} {extra}"]
    e = subprocess.run(["python3"] + ev, capture_output=True, text=True)
    res = json.loads(e.stdout)
    res.update(set=st, L=L, k=int(k), args=extra, secs=round(dt, 1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("results")
    ap.add_argument("--par", type=int, default=3)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--png", action="store_true")
    a = ap.parse_args()
    done = set()
    if os.path.exists(a.results):
        done = {json.loads(l)["tag"] for l in open(a.results)}
    jobs = [l.rstrip("\n").split("\t") for l in open(a.jobs) if l.strip()]
    jobs = [(j + [""])[:5] for j in jobs if j[0] not in done]
    os.makedirs(f"{HERE}/png", exist_ok=True)
    with ThreadPoolExecutor(a.par) as ex, open(a.results, "a") as f:
        for res in ex.map(lambda j: run(j, a.threads, a.png), jobs):
            f.write(json.dumps(res) + "\n")
            f.flush()
            print(res.get("tag"), res.get("contigs"), res.get("ng50_kb"), res.get("rho"), res.get("secs"), res.get("error", ""), flush=True)


if __name__ == "__main__":
    main()
