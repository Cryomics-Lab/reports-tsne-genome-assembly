#!/usr/bin/env python3
"""When does a circle map's arrangement settle? For a map and its fastsne --trace file, print per iteration the median
distance of each piece from its final angle (rotation of the whole ring removed), the share of pieces within 5 degrees
of it, and NG50 and joined neighbours from eval1d.py.

    trace_stats.py map.tsv map.trace lengths.tsv --len L --step S [--iters 250,500,...]
"""
import argparse
import json
import os
import subprocess
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("map"); ap.add_argument("trace"); ap.add_argument("lengths")
ap.add_argument("--len", type=int, required=True); ap.add_argument("--step", type=int, required=True)
ap.add_argument("--iters", default="100,250,300,350,400,500,700,1000,1500,1999")
a = ap.parse_args()
ids = [l.split("\t", 1)[0] for l in list(open(a.map))[1:]]
raw = open(a.trace, "rb").read()
N = int(np.frombuffer(raw[:8], np.int64)[0]); fs = 4 + 4 * N; nf = (len(raw) - 8) // fs
its = [int(np.frombuffer(raw[8 + f * fs: 12 + f * fs], np.int32)[0]) for f in range(nf)]
ang = lambda f: np.frombuffer(raw[12 + f * fs: 8 + (f + 1) * fs], np.float32).astype(float)
fin = np.deg2rad(ang(nf - 1))
print("iteration\tmedian_deg_from_final\twithin_5deg\tng50_kb\tjoined")
with tempfile.TemporaryDirectory() as td:
    for want in map(int, a.iters.split(",")):
        f = min(range(nf), key=lambda f: abs(its[f] - want))
        d = np.deg2rad(ang(f)) - fin
        rot = np.angle(np.mean(np.exp(1j * d)))
        dd = np.abs(np.rad2deg(np.angle(np.exp(1j * (d - rot)))))
        p = f"{td}/frame.tsv"
        with open(p, "w") as o:
            o.write("id\tangle\n" + "".join(f"{i}\t{x:.5f}\n" for i, x in zip(ids, ang(f))))
        e = json.loads(subprocess.check_output(["python3", f"{HERE}/eval1d.py", p, a.lengths, "--len", str(a.len),
                                                "--step", str(a.step), "--circular"]))
        print(f"{its[f]}\t{np.median(dd):.2f}\t{np.mean(dd < 5):.2f}\t{e['ng50_kb']}\t{e['joined']:.3f}")
