"""Make patches for every tile in config/regions.yaml, then print a per-region summary.

  python scripts/make_all_patches.py            # keeps existing patches, adds/overwrites
  python scripts/make_all_patches.py --clean    # deletes train/val/test first (use after changing label rules)
"""
import glob, json, os, shutil, sys
from statistics import median

import yaml

from hydrotwin import config
from hydrotwin.data import make_patches


def main(clean):
    cfg = config.load()
    raw, root = cfg["paths"]["raw_ahn4"], cfg["paths"]["patches"]
    regions = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), "..", "config", "regions.yaml")))["regions"]
    if clean:
        for sp in ("train", "val", "test"):
            shutil.rmtree(os.path.join(root, sp), ignore_errors=True)
        print("removed old patches")
    for name, r in regions.items():
        for t in r["tiles"]:
            laz, osm = os.path.join(raw, f"{t}.LAZ"), os.path.join(raw, f"osm_{t}.geojson")
            if not (os.path.exists(laz) and os.path.exists(osm)):
                print(f"--- {name} {t}: LAZ or OSM file missing, skipped")
                continue
            print(f"--- {name} {t} -> {r['split']}", flush=True)
            make_patches.main(["--laz", laz, "--osm", osm, "--scheme", "ahn4",
                               "--region", name, "--split", r["split"]])
    summary(root)


def summary(root):
    rows = {}
    for f in glob.glob(os.path.join(root, "*", "*", "meta.json")):
        m = json.load(open(f))
        r = rows.setdefault((m["split"], m["region"]), {"n": 0, "culv": [], "emb": [], "road": [], "ditch": []})
        r["n"] += 1
        r["culv"].append(m["weak_label_points"]["culvert_opening"])
        r["emb"].append(m["weak_label_points"]["embankment"])
        st = m.get("weak_label_stats") or {}
        if st.get("road_above_field_m") is not None:
            r["road"].append(st["road_above_field_m"])
        if st.get("ditch_below_field_m") is not None:
            r["ditch"].append(st["ditch_below_field_m"])
    med = lambda v: f"{median(v):.2f}" if v else "-"
    print(f"\n{'split':6s} {'region':16s} {'patches':>7s} {'with culv':>9s} {'with emb':>8s} {'road+ m':>8s} {'ditch- m':>8s}")
    for (sp, reg), r in sorted(rows.items()):
        print(f"{sp:6s} {reg:16s} {r['n']:7d} {sum(c > 0 for c in r['culv']):9d} {sum(e > 0 for e in r['emb']):8d} "
              f"{med(r['road']):>8s} {med(r['ditch']):>8s}")
    print("road+ = median height of the road above the fields; ditch- = median ditch depth below the fields")


if __name__ == "__main__":
    main("--clean" in sys.argv)
