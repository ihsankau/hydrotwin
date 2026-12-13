#!/usr/bin/env python
"""
Prepare the in-engine CesiumJS check: for each patch and route, where CesiumJS should sample
heights and which structure attributes it should find, with the expected values from the
SOURCE twin (never from our own read-back).

Samples (cell centres of the 0.5 m source grid; expected value = source top surface, i.e. what
CesiumJS shows when it samples from above):
  terrain : 60 random cells
  test    : the two connectivity test points of every structure (RQ2)
  deck    : up to 3 cells under every bridge deck
Positions are given to CesiumJS as ETRS89 longitude/latitude (official RDNAPTRANS 2018 route).

  python scripts/prep_cesium_check.py --rq2 <rq2> --files <rq3_out>/files --out <dir>
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import shapely

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from hydrotwin.interop import metrics, scene, writers  # noqa: E402


def cell_xy(grid, r, c):
    return grid["E0"] + (c + 0.5) * grid["res"], grid["N1"] - (r + 0.5) * grid["res"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rq2", required=True)
    ap.add_argument("--files", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--url-root", default="/home/claude", help="local path served as / by the web server")
    a = ap.parse_args()
    geoid = writers.Geoid("official")
    rng = np.random.default_rng(7)
    jobs = []
    for pdir in sorted(glob.glob(os.path.join(a.rq2, "*", "*"))):
        patch = os.path.basename(pdir)
        if not os.path.exists(os.path.join(a.files, patch)):
            continue
        sc = scene.build(pdir)
        tests = json.load(open(os.path.join(pdir, "connectivity.json")))
        g = sc["grid"]
        DSM = metrics.surface(metrics.source_groups(sc), g)
        samples = []

        def add(kind, sid, r, c):
            if not np.isfinite(DSM[r, c]):
                return
            E, N = cell_xy(g, r, c)
            samples.append({"kind": kind, "id": sid, "E": E, "N": N, "H_src": float(DSM[r, c])})

        valid = np.argwhere(np.isfinite(DSM))
        for r, c in valid[rng.choice(len(valid), size=min(60, len(valid)), replace=False)]:
            add("terrain", "", int(r), int(c))
        for t in tests:
            for k in ("a_xy", "b_xy"):
                r, c = metrics.cell_of(g, t[k])
                add("test", f"{t['structure']}_{t['id']}_{k[0]}", r, c)
        for s in sc["structures"]:
            if s["type"] != "bridge":
                continue
            poly = shapely.MultiPoint(s["V"][:, :2]).convex_hull.buffer(-0.3)
            if poly.is_empty:
                continue
            x0, y0, x1, y1 = poly.bounds
            cand = [(int((g["N1"] - y) // g["res"]), int((x - g["E0"]) // g["res"]))
                    for x in np.arange(x0, x1, g["res"]) for y in np.arange(y0, y1, g["res"])
                    if poly.contains(shapely.Point(x, y))]
            for r, c in [cand[i] for i in rng.choice(len(cand), size=min(3, len(cand)), replace=False)] if cand else []:
                add("deck", s["id"], r, c)
        E = np.array([s["E"] for s in samples])
        N = np.array([s["N"] for s in samples])
        H = np.array([s["H_src"] for s in samples])
        lon, lat, _ = geoid.geodetic(E, N, H)
        for s, lo, la in zip(samples, lon, lat):
            s["lon"], s["lat"] = float(lo), float(la)
        structs = []
        for s in sc["structures"]:
            exp = {k: v for k, v in s["attrs"].items()
                   if not (isinstance(v, float) and not np.isfinite(v)) and not (isinstance(v, str) and v == "")}
            structs.append({"id": s["id"], "type": s["type"], "attrs": exp})
        for route in writers.ROUTES:
            ts = os.path.join(a.files, patch, route, "3dtiles", "tileset.json")
            jobs.append({"patch": patch, "route": route, "url": "/" + os.path.relpath(ts, a.url_root),
                         "samples": samples, "structures": structs})
    os.makedirs(a.out, exist_ok=True)
    json.dump(jobs, open(os.path.join(a.out, "jobs.json"), "w"))
    print(len(jobs), "jobs,", sum(len(j["samples"]) for j in jobs) // 2, "samples per route")


if __name__ == "__main__":
    main()
