#!/usr/bin/env python3
"""Re-score every finished line / circle run with the current eval1d.py into all_results.jsonl.

    rescore.py   (in the experiment directory; reads jobs_*.tsv and runs/<tag>.tsv)
"""
import glob
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
jobs = {}
for fn in sorted(glob.glob(f"{HERE}/jobs_*.tsv")):
    for line in open(fn):
        if line.strip():
            j = (line.rstrip("\n").split("\t") + [""])[:5]
            jobs[j[0]] = j
secs = {}
for fn in glob.glob(f"{HERE}/results_*.jsonl"):
    for line in open(fn):
        r = json.loads(line)
        secs[r["tag"]] = r.get("secs")


def score(j):
    tag, st, L, k, extra = j
    run = f"{HERE}/runs/{tag}.tsv"
    if "--dims 2" in extra or not os.path.exists(run):
        return None
    L = int(L)
    cmd = ["python3", f"{HERE}/eval1d.py", run, f"{HERE}/lengths.tsv", "--len", str(L), "--step", str(L // 10), "--tag", tag]
    if "--circle" in extra:
        cmd.append("--circular")
    r = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
    r.update(set=st, L=L, k=int(k), args=extra, mode="circle" if "--circle" in extra else "line", secs=secs.get(tag))
    return r


with ThreadPoolExecutor(8) as ex:
    res = [r for r in ex.map(score, jobs.values()) if r]
with open(f"{HERE}/all_results.jsonl", "w") as f:
    for r in res:
        f.write(json.dumps(r) + "\n")
print(len(res), "runs scored")
