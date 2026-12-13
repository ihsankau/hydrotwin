#!/usr/bin/env python
"""
Independent validation against water-board records (PDOK 'Waterschappen Kunstwerken IMWA', v2 API)
in the two held-out regions.

For every OpenStreetMap culvert in the test patches, the matching water-board culvert (duiker) is
found, and two burned channels are compared with the recorded culvert axis:
  before : the map line, extended 2 m at both ends (the 'map burn')
  after  : the aligned segment, ditch to ditch, extended 2 m (the 'aligned' repair)
Measures: mean and maximum offset of the recorded axis from the burned channel, and the share of
the recorded culvert that lies inside the burned channel (half-width 0.75 m) or within 1.5 m.
Also: recorded vs estimated invert heights, recorded opening widths, how many recorded culverts and
bridges inside the patches are in OpenStreetMap, and network detections against the records.

  python scripts/pdok_validation.py --pdok <dir with *_duiker.json, *_brug.json> \
      --aligned test_structures_aligned.json --test <rq1_test>/test --runs <rq1_in> --out <dir>
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import shapely
from scipy.stats import wilcoxon
from shapely.geometry import LineString, Point, box, shape
from shapely.ops import linemerge
from sklearn.cluster import DBSCAN

HALF_W = 0.75          # burn half-width (project.yaml phase2.burn_halfwidth_m)
EXTEND = 2.0           # burn_extend_m
MATCH_M = 15.0
RUNS = ["ptv3_seed42", "ptv3_seed43", "ptv3_seed44", "spunet_seed42", "spunet_seed43", "spunet_seed44"]


def extend(p0, p1, e):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-9)
    return LineString([p0 - d * e, p1 + d * e])


def axis(geom):
    g = shape(geom)
    if g.geom_type == "MultiLineString":
        m = linemerge(g)
        g = m if m.geom_type == "LineString" else max(m.geoms, key=lambda x: x.length)
    return LineString([c[:2] for c in g.coords])


def offsets(true_axis, channel, step=0.1):
    n = max(int(true_axis.length / step), 2)
    pts = [true_axis.interpolate(t, normalized=True) for t in np.linspace(0, 1, n)]
    return np.array([channel.distance(p) for p in pts])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdok", required=True)
    ap.add_argument("--aligned", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rec_c, rec_b = [], []
    for f in glob.glob(os.path.join(a.pdok, "*_duiker.json")):
        for ft in json.load(open(f))["features"]:
            rec_c.append({"region": os.path.basename(f).split("_")[0], "geom": axis(ft["geometry"]), **ft["properties"]})
    for f in glob.glob(os.path.join(a.pdok, "*_brug.json")):
        for ft in json.load(open(f))["features"]:
            rec_b.append({"region": os.path.basename(f).split("_")[0], "geom": Point(ft["geometry"]["coordinates"][:2]), **ft["properties"]})
    rc_geoms = [r["geom"] for r in rec_c]
    al = json.load(open(a.aligned))
    rows, cover, brows, det = [], [], [], []
    for patch, v in sorted(al.items()):
        o, s = v["origin"], v["size"]
        area = box(o[0] - s / 2, o[1] - s / 2, o[0] + s / 2, o[1] + s / 2)
        osm_c = [f for f in v["structures"] if f["properties"]["kind"] == "culvert"]
        osm_b = [f for f in v["structures"] if f["properties"]["kind"] == "bridge"]
        # ---- culverts: match and compare channels
        for f in osm_c:
            p = f["properties"]
            g = LineString([c[:2] for c in f["geometry"]["coordinates"]])
            d = np.array([g.distance(t) for t in rc_geoms])
            k = int(np.argmin(d))
            r = rec_c[k]
            row = {"patch": patch, "region": v["region"], "culvert": p["id"], "osm_len_m": g.length,
                   "match_dist_m": float(d[k]), "matched": bool(d[k] <= MATCH_M), "code": r["code"],
                   "rec_len_m": r["geom"].length, "rec_width_m": r.get("breedteopening"),
                   "rec_inv_up": r.get("hoogtebinnenonderkantbovenstrooms"), "rec_inv_down": r.get("hoogtebinnenonderkantbenedenstrooms"),
                   "est_inv_a": p["invert_a_z"], "est_inv_b": p["invert_b_z"], "inv_source": "+".join(p["invert_source"]),
                   "aligned_z_a": p["aligned_z"][0], "aligned_z_b": p["aligned_z"][1]}
            if row["matched"]:
                before = extend(g.coords[0], g.coords[-1], EXTEND)
                after = extend(p["aligned_ends"][0], p["aligned_ends"][1], EXTEND)
                for name, ch in (("before", before), ("after", after)):
                    off = offsets(r["geom"], ch)
                    row.update({f"{name}_mean_off_m": off.mean(), f"{name}_max_off_m": off.max(),
                                f"{name}_cover_075": float(np.mean(off <= HALF_W)), f"{name}_cover_150": float(np.mean(off <= 1.5)),
                                f"{name}_mid_off_m": ch.distance(r["geom"].interpolate(0.5, normalized=True))})
                row["shift_m"] = float(np.mean([np.hypot(*(np.subtract(p["aligned_ends"][i], g.coords[[0, -1][i]]))) for i in (0, 1)]))
            rows.append(row)
        # ---- completeness of OpenStreetMap inside the patch
        for r in rec_c:
            if r["geom"].intersects(area):
                dmin = min([LineString([c[:2] for c in f["geometry"]["coordinates"]]).distance(r["geom"]) for f in osm_c] or [np.inf])
                cover.append({"patch": patch, "region": v["region"], "kind": "culvert", "code": r["code"], "in_osm": dmin <= 10.0})
        for r in rec_b:
            if r["geom"].within(area):
                dmin = min([shape(f["geometry"]).distance(r["geom"]) for f in osm_b] or [np.inf])
                cover.append({"patch": patch, "region": v["region"], "kind": "bridge", "code": r["code"], "in_osm": dmin <= 10.0})
        for f in osm_b:
            g = shape(f["geometry"])
            d = [g.distance(r["geom"]) for r in rec_b]
            k = int(np.argmin(d)) if d else -1
            brows.append({"patch": patch, "region": v["region"], "bridge": f["properties"]["id"],
                          "match_dist_m": float(d[k]) if d else np.nan, "code": rec_b[k]["code"] if d else None})
        # ---- network detections against the records (independent truth, includes culverts missing from OSM)
        pdir = os.path.join(a.test, patch)
        meta = json.load(open(os.path.join(pdir, "meta.json")))
        xyz = np.load(os.path.join(pdir, "coord.npy")).astype(float) + np.array(meta["origin"])
        truth_c = [r["geom"] for r in rec_c if r["geom"].intersects(area)]
        truth_b = [r["geom"] for r in rec_b if r["geom"].within(area)]
        for run in RUNS:
            pr = np.load(os.path.join(a.runs, run, "result", f"{patch}_pred.npy"))
            for cls, ci, truth in (("culvert", 3, truth_c), ("bridge", 2, truth_b)):
                xy = xyz[pr == ci, :2]
                cl = []
                if len(xy) >= 10:
                    lab = DBSCAN(eps=1.0, min_samples=10).fit_predict(xy)
                    cl = [xy[lab == j] for j in np.unique(lab) if j >= 0]
                for mn in (10, 200):
                    cc = [c for c in cl if len(c) >= mn]
                    found = sum(any(shapely.distance(t, shapely.points(c)).min() <= 5 for c in cc) for t in truth)
                    near = sum(1 for c in cc if truth and min(shapely.distance(t, shapely.points(c)).min() for t in truth) <= 5)
                    det.append({"patch": patch, "run": run, "model": run.split("_")[0], "cls": cls, "min_pts": mn,
                                "n_true": len(truth), "found": found, "n_clusters": len(cc), "near": near})
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "culvert_positions.csv"), index=False)
    pd.DataFrame(cover).to_csv(os.path.join(a.out, "osm_completeness.csv"), index=False)
    pd.DataFrame(brows).to_csv(os.path.join(a.out, "bridge_positions.csv"), index=False)
    pd.DataFrame(det).to_csv(os.path.join(a.out, "detection_vs_records.csv"), index=False)
    R = pd.DataFrame(rows)
    m = R[R.matched]
    if len(m) >= 5:
        w = wilcoxon(m.before_mean_off_m, m.after_mean_off_m)
        print("Wilcoxon mean offset before vs after:", w)


if __name__ == "__main__":
    main()
