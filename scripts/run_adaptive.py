#!/usr/bin/env python
"""
Adaptive, feature-aware terrain simplification for real-time platforms.

At the same vertex budget (share of the full 0.5 m mesh), compare
  uniform   : every k-th DEM cell (what a generic LOD / decimation step does)
  adaptive  : vertices chosen by hydrological importance, in this priority order
              1 cells within 2 m of a hydraulic structure (culvert axis, deck, road fill)
              2 channel cells within 20 m of a structure (the water path through it)
              3 a coarse regular grid (keeps the whole patch covered)
              4 other channel cells, then cells with the largest local relief
            Channel cells are found from the DEM alone (lower than the 15 m local median
            by >= 0.20 m); with RQ1 results the segmentation classes (water_channel,
            culvert_opening) replace this proxy.
Both are triangulated (Delaunay) and checked with the same connectivity test as RQ2/RQ3.
"""
import argparse
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import shapely
from scipy import ndimage
from scipy.spatial import Delaunay

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from hydrotwin.interop import metrics, scene  # noqa: E402
from hydrotwin.translate.glb import write_glb  # noqa: E402

BUDGETS = (0.25, 0.10, 0.05, 0.02)


def masks(sc):
    g = sc["grid"]
    z = g["z"]
    n_r, n_c = z.shape
    E = g["E0"] + (np.arange(n_c) + 0.5) * g["res"]
    N = g["N1"] - (np.arange(n_r) + 0.5) * g["res"]
    EE, NN = np.meshgrid(E, N)
    pts = shapely.points(np.c_[EE.ravel(), NN.ravel()])
    geoms = []
    for s in sc["structures"]:
        if s["type"] == "culvert":
            geoms.append(shapely.LineString(s["V"][[0, 2], :2] * 0.5 + s["V"][[1, 3], :2] * 0.5))
        else:
            geoms.append(shapely.MultiPoint(s["V"][:, :2]).convex_hull)
    if geoms:
        u = shapely.union_all(geoms)
        d = shapely.distance(u, pts).reshape(z.shape)
    else:
        d = np.full(z.shape, np.inf)
    zf = np.where(np.isfinite(z), z, np.nanmedian(z))
    med = ndimage.median_filter(zf, size=int(15 / g["res"]))
    channel = np.isfinite(z) & (z <= med - 0.20)
    relief = ndimage.maximum_filter(zf, 3) - ndimage.minimum_filter(zf, 3)
    return d, channel, relief, EE, NN


def select(sc, budget, mode, mk):
    z = sc["grid"]["z"]
    valid = np.isfinite(z)
    n_full = int(valid.sum())
    target = max(int(round(budget * n_full)), 50)
    if mode == "uniform":
        k = max(int(round(np.sqrt(n_full / target))), 1)
        sel = np.zeros_like(valid)
        sel[::k, ::k] = True
        sel[-1, ::k] = sel[::k, -1] = True          # keep the patch border
        return sel & valid
    d, channel, relief, _, _ = mk
    k = max(int(round(np.sqrt(n_full / max(target * 0.35, 1)))), 2)
    coarse = np.zeros_like(valid)
    coarse[::k, ::k] = True
    coarse[-1, ::k] = coarse[::k, -1] = True
    ring = np.zeros_like(valid)
    kb = max(k, 4)
    ring[0, ::kb] = ring[-1, ::kb] = ring[::kb, 0] = ring[::kb, -1] = True
    ring[0, -1] = ring[-1, 0] = ring[-1, -1] = True    # patch corners: the mesh covers the whole patch
    tiers = [valid & ring, valid & (d <= 2.0), valid & channel & (d <= 20.0), valid & coarse, valid & channel]
    sel = np.zeros_like(valid)
    for t in tiers:
        new = t & ~sel
        room = target - int(sel.sum())
        if room <= 0:
            break
        if new.sum() <= room:
            sel |= new
        else:                                         # tier too big: keep its most important cells
            score = np.where(new, -d + relief, -np.inf)
            idx = np.argsort(score.ravel())[::-1][:room]
            sel.ravel()[idx] = True
    room = target - int(sel.sum())
    if room > 0:
        score = np.where(valid & ~sel, relief, -np.inf)
        sel.ravel()[np.argsort(score.ravel())[::-1][:room]] = True
    return sel


def run_patch(pdir):
    tests = json.load(open(os.path.join(pdir, "connectivity.json")))
    sc = scene.build(pdir)
    ref = metrics.reference(sc, tests)
    mk = masks(sc)
    EE, NN = mk[3], mk[4]
    z = sc["grid"]["z"]
    rows = []
    for b in BUDGETS:
        for mode in ("uniform", "adaptive"):
            t0 = time.perf_counter()
            sel = select(sc, b, mode, mk)
            V = np.c_[EE[sel], NN[sel], z[sel]]
            F = Delaunay(V[:, :2]).simplices
            t_build = time.perf_counter() - t0
            path = f"/tmp/adapt_{os.getpid()}.glb"
            write_glb(path, [{"name": "terrain", "positions": (V - sc["origin"])[:, [0, 2, 1]] * [1, 1, -1],
                              "indices": F}])
            size = os.path.getsize(path)
            R = metrics.surface([{"name": "terrain", "V": V, "F": F}], sc["grid"])
            ok = np.isfinite(R) & np.isfinite(z)
            dz = (R - z)[ok]
            chan = mk[1] & ok
            res = []
            for tt in tests:
                a, bb = metrics.cell_of(sc["grid"], tt["a_xy"]), metrics.cell_of(sc["grid"], tt["b_xy"])
                bs = ref["src_barrier"][(tt["structure"], tt["id"])]
                br = metrics.barrier(R, a, bb)
                res.append((bs <= metrics.PASS_M) == (br <= metrics.PASS_M))
                rows.append({"patch": sc["patch"], "budget": b, "mode": mode, "kind": "test", "structure": tt["structure"],
                             "pass_src": bs <= metrics.PASS_M, "pass_simpl": br <= metrics.PASS_M,
                             "barrier_src_m": bs, "barrier_simpl_m": br})
            rows.append({"patch": sc["patch"], "budget": b, "mode": mode, "kind": "patch", "vertices": int(sel.sum()),
                         "vertex_share": sel.sum() / np.isfinite(z).sum(), "triangles": len(F), "glb_kb": size / 1e3,
                         "rmse_m": float(np.sqrt(np.mean(dz ** 2))), "max_err_m": float(np.max(np.abs(dz))),
                         "channel_rmse_m": float(np.sqrt(np.mean((R - z)[chan] ** 2))) if chan.any() else np.nan,
                         "conn_agree": float(np.mean(res)) if res else np.nan, "n_tests": len(res), "build_s": t_build})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rq2", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    pdirs = sorted(d for d in glob.glob(os.path.join(a.rq2, "*", "*")) if os.path.exists(os.path.join(d, "dem_cond.tif")))
    if a.limit:
        pdirs = pdirs[:a.limit]
    rows = []
    with Pool(a.workers) as p:
        for i, r in enumerate(p.imap_unordered(run_patch, pdirs)):
            rows += r
            print(f"{i + 1}/{len(pdirs)}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "adaptive.csv"), index=False)


if __name__ == "__main__":
    main()
