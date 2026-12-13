"""Phase 2 on all patches: DEMs (raw / bridge-corrected / conditioned), structure objects,
connectivity test, then per-region summary tables.

  python scripts/run_phase2.py                 # all splits, 4 worker processes
  python scripts/run_phase2.py --limit 5       # quick try on 5 patches
Outputs: <outputs>/phase2/<split>/<patch>/{dem_raw,dem_bridge,dem_cond}.tif, structures.geojson,
         connectivity.json   and   <outputs>/phase2/connectivity.csv, summary_*.txt
"""
import argparse
import csv
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from hydrotwin import config
from hydrotwin.terrain import hydro


def one(pdir, out_root):
    cfg = config.load()
    p = hydro.load_patch(pdir, cfg)
    tile = os.path.splitext(p["meta"]["source"])[0]
    osm = hydro.load_osm(os.path.join(cfg["paths"]["raw_ahn4"], f"osm_{tile}.geojson"))
    out = os.path.join(out_root, p["meta"]["split"], os.path.basename(pdir))
    res = hydro.process_patch(p, osm, cfg, out_dir=out)
    n_c = sum(1 for f in res["structures"] if f["properties"]["kind"] == "culvert")
    n_b = sum(1 for f in res["structures"] if f["properties"]["kind"] == "bridge")
    return os.path.basename(pdir), res["rows"], n_c, n_b


def summary(rows, key):
    groups = {}
    for r in rows:
        groups.setdefault((r["split"], r["region"], r["structure"]) if key == "region" else (r["structure"],), []).append(r)
    cols = f"{'n':>4s} {'raw':>6s} {'deck off':>9s} {'OSM burn':>9s} {'aligned':>8s} {'med. barrier raw (m)':>21s}"
    lines = [f"{'split':6s} {'region':17s} {'type':8s} " + cols if key == "region" else f"{'type':8s} " + cols]
    for k, rs in sorted(groups.items()):
        n = len(rs)
        pr = lambda f: f"{100 * sum(r[f] for r in rs) / n:5.0f} %"
        med = sorted(r["barrier_raw_m"] for r in rs)[n // 2]
        head = f"{k[0]:6s} {k[1]:17s} {k[2]:8s}" if key == "region" else f"{k[0]:8s}"
        lines.append(f"{head} {n:4d} {pr('pass_raw'):>6s} {pr('pass_bridge'):>9s} {pr('pass_cond_osm'):>9s} "
                     f"{pr('pass_cond'):>8s} {med:21.2f}")
    return "\n".join(lines)


def diagnosis(rows):
    from statistics import median
    out = []
    for typ in ("culvert", "bridge"):
        rs = [r for r in rows if r["structure"] == typ]
        if not rs:
            continue
        out.append(f"{typ}s: {len(rs)} tests, test points in water: {sum(r['test_in_water'] for r in rs)}")
        cats = {}
        for r in rs:
            cats[r["cond_result"]] = cats.get(r["cond_result"], 0) + 1
        for k, v in sorted(cats.items()):
            out.append(f"   {k:40s} {v:4d}  ({100 * v / len(rs):.0f} %)")
        raw_dam = [r["dam_raw_dist_m"] for r in rs if not r["pass_raw"]]
        if raw_dam:
            out.append(f"   raw DEM: dam within 6 m of the structure in {sum(d <= 6 for d in raw_dam)}/{len(raw_dam)} blocked cases")
        pr = [r["pond_raw_m3"] for r in rs if not r["pass_raw"]]
        pc = [r["pond_cond_m3"] for r in rs if not r["pass_raw"]]
        if pr:
            out.append(f"   water held back on the low side (blocked in raw): median {median(pr):.0f} m3 raw -> "
                       f"{median(pc):.0f} m3 conditioned; total {sum(pr):.0f} -> {sum(pc):.0f} m3")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    a = ap.parse_args()
    cfg = config.load()
    out_root = os.path.join(cfg["paths"]["outputs"], "phase2")
    pdirs = sorted(d for s in a.splits for d in glob.glob(os.path.join(cfg["paths"]["patches"], s, "*"))
                   if os.path.exists(os.path.join(d, "meta.json")))
    if a.limit:
        pdirs = pdirs[:a.limit]
    print(f"{len(pdirs)} patches -> {out_root}  ({a.workers} workers)", flush=True)
    rows, fails, t0 = [], [], time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(one, d, out_root): d for d in pdirs}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                name, rs, n_c, n_b = f.result()
                rows += rs
                print(f"[{i}/{len(pdirs)}] {name}: {n_c} culverts, {n_b} bridges, {len(rs)} tests", flush=True)
            except Exception as e:
                fails.append((os.path.basename(futs[f]), repr(e)))
                print(f"[{i}/{len(pdirs)}] {os.path.basename(futs[f])}: FAILED {e!r}", flush=True)
    os.makedirs(out_root, exist_ok=True)
    if rows:
        with open(os.path.join(out_root, "connectivity.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        s1, s2 = summary(rows, "region"), summary(rows, "type")
        open(os.path.join(out_root, "summary_by_region.txt"), "w").write(s1 + "\n")
        open(os.path.join(out_root, "summary_by_type.txt"), "w").write(s2 + "\n")
        print("\n=== % of crossings where water passes (< "
              f"{cfg['tolerances']['extra_head_pass_m']} m extra water depth needed)\n"
              "    raw = roads/decks as in the LiDAR | deck off = bridge decks removed | "
              "OSM burn = + culvert channel on the OSM line | aligned = + channel moved to the LiDAR ditch, open channel under decks\n" + s1)
        print("\n=== all regions\n" + s2)
        s3 = diagnosis(rows)
        open(os.path.join(out_root, "summary_diagnosis.txt"), "w").write(s3 + "\n")
        print("\n=== diagnosis\n" + s3)
    print(f"\n{len(rows)} tests, {len(fails)} failed patches, {time.time() - t0:.0f} s")
    for n, e in fails:
        print("   FAILED", n, e)
    sys.exit(1 if fails and not rows else 0)


if __name__ == "__main__":
    main()
