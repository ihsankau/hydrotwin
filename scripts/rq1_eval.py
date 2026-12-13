#!/usr/bin/env python
"""
RQ1 follow-up analyses on the 23 test patches (two unseen regions):

 1. confusion matrix of each run (points, against the rule-based labels)
 2. structure-level detection: is a predicted culvert / bridge-deck cluster found near each mapped
    structure, and how many predicted clusters are not near any mapped structure?
 3. water connectivity with PREDICTED labels: the RQ2 conditioning re-run with each run's
    predictions instead of the rule-based labels (same points, same map lines, same settings).
    A reproduction run with the rule-based labels must match the published RQ2 results.

  python scripts/rq1_eval.py --test <rq1_test>/test --runs <rq1_in> --rq2 <rq2> --out <dir>
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import shape
from sklearn.cluster import DBSCAN

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from hydrotwin import config  # noqa: E402
from hydrotwin.terrain import hydro  # noqa: E402

CLASSES = ["ground", "water_channel", "bridge_deck", "culvert_opening", "embankment", "building", "vegetation", "other"]
RUNS = ["ptv3_seed42", "ptv3_seed43", "ptv3_seed44", "spunet_seed42", "spunet_seed43", "spunet_seed44"]
RADII = (3.0, 5.0, 10.0)


def osm_from_structures(path):
    by = {"crossing": [], "culvert": [], "bridge": [], "road": []}
    for ft in json.load(open(path))["features"]:
        k = ft["properties"]["kind"]
        if k in ("culvert", "bridge"):
            by[k].append(shape(ft["geometry"]))
    return by


def clusters(xy, eps=1.0, min_pts=10):
    if len(xy) < min_pts:
        return []
    lab = DBSCAN(eps=eps, min_samples=min_pts).fit_predict(xy)
    return [xy[lab == k] for k in np.unique(lab) if k >= 0]


def detection(xyz, pred, osm, cls, kind):
    """recall over mapped structures and precision over predicted clusters, for several radii."""
    truth = osm[kind]
    cl = clusters(xyz[pred == CLASSES.index(cls), :2])
    out = {}
    for R in RADII:
        found = 0
        for g in truth:
            near = [c for c in cl if shapely.distance(g, shapely.points(c)).min() <= R]
            found += len(near) > 0
        tp_cl = sum(1 for c in cl if truth and min(shapely.distance(g, shapely.points(c)).min() for g in truth) <= R)
        out[R] = {"n_true": len(truth), "found": found, "n_clusters": len(cl), "clusters_near": tp_cl}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--rq2", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = config.load()
    os.makedirs(a.out, exist_ok=True)
    conf = {r: np.zeros((8, 8), np.int64) for r in RUNS}
    det_rows, conn_rows = [], []
    for pdir in sorted(glob.glob(os.path.join(a.test, "*"))):
        patch = os.path.basename(pdir)
        p = hydro.load_patch(pdir, cfg)
        osm = osm_from_structures(os.path.join(a.rq2, "test", patch, "structures.geojson"))
        weak = p["seg"].copy()
        variants = {"weak_labels": weak}
        for r in RUNS:
            pr = np.load(os.path.join(a.runs, r, "result", f"{patch}_pred.npy")).astype(np.int64)
            assert len(pr) == len(weak), (patch, r)
            variants[r] = pr
            np.add.at(conf[r], (weak, pr), 1)
        for name, seg in variants.items():
            q = dict(p, seg=seg)
            res = hydro.process_patch(q, osm, cfg, out_dir=None)
            for row in res["rows"]:
                conn_rows.append({"patch": patch, "region": p["meta"]["region"], "labels": name,
                                  **{k: row[k] for k in ("structure", "id", "pass_raw", "pass_bridge", "pass_cond_osm",
                                                         "pass_cond", "barrier_raw_m", "barrier_cond_m")}})
            if name == "weak_labels":
                continue
            for cls, kind in (("culvert_opening", "culvert"), ("bridge_deck", "bridge")):
                for R, d in detection(p["xyz"], seg, osm, cls, kind).items():
                    det_rows.append({"patch": patch, "region": p["meta"]["region"], "run": name, "class": cls, "R_m": R, **d})
        print(patch, flush=True)
    pd.DataFrame(det_rows).to_csv(os.path.join(a.out, "detection.csv"), index=False)
    pd.DataFrame(conn_rows).to_csv(os.path.join(a.out, "connectivity_pred.csv"), index=False)
    json.dump({r: conf[r].tolist() for r in RUNS}, open(os.path.join(a.out, "confusion.json"), "w"))


if __name__ == "__main__":
    main()
