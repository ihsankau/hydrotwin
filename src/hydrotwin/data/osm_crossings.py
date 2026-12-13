"""
Find road-stream crossings, mapped culverts and road bridges from OpenStreetMap (Overpass API).
Run on the HPC (needs internet). Output: GeoJSON in the LiDAR CRS, used by make_patches.py.

  python -m hydrotwin.data.osm_crossings --bbox 52.33 4.75 52.36 4.80 --crs EPSG:28992 \
         --out /path/crossings_25BZ1.geojson

bbox order: south west north east (degrees).
Feature types written:
  crossing  : point where a waterway line meets a road line
  culvert   : waterway way tagged tunnel=culvert (line)
  bridge    : road way tagged bridge=yes (line)
  road      : road lines (used for embankment weak labels)
"""
import argparse
import json
import os

import requests
from pyproj import Transformer
from shapely.geometry import LineString, mapping
from shapely.ops import transform as shp_transform

OVERPASS = "https://overpass-api.de/api/interpreter"
WATER = "stream|ditch|drain|canal|river|brook"
ROADS = "motorway|trunk|primary|secondary|tertiary|unclassified|residential|service|track"


OVERPASS_SERVERS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]
HEADERS = {"User-Agent": "hydrotwin/0.1 (research, KAU)"}


def query(bbox, rounds=4):
    import time
    s, w, n, e = bbox
    q = f"""
    [out:json][timeout:180];
    (
      way["waterway"~"^({WATER})$"]({s},{w},{n},{e});
      way["highway"~"^({ROADS})$"]({s},{w},{n},{e});
      way["railway"="rail"]({s},{w},{n},{e});
    );
    out geom tags;
    """
    last = None
    for rnd in range(rounds):
        for url in OVERPASS_SERVERS:
            try:
                r = requests.post(url, data={"data": q}, timeout=240, headers=HEADERS)
                if r.status_code == 200:
                    data = r.json()
                    if "remark" in data and not data.get("elements"):
                        raise RuntimeError("server remark: " + data["remark"][:200])
                    print(f"[osm] OK from {url} ({len(data['elements'])} elements)")
                    return data["elements"]
                last = f"{url} -> HTTP {r.status_code}"
            except Exception as ex:
                last = f"{url} -> {type(ex).__name__}: {ex}"
            print(f"[osm] failed: {last}")
        wait = 30 * (2 ** rnd)
        print(f"[osm] all servers failed (round {rnd + 1}/{rounds}); waiting {wait} s")
        time.sleep(wait)
    raise RuntimeError(f"Overpass unavailable after {rounds} rounds; last error: {last}")


def to_lines(elements, project):
    water, roads, culverts, bridges = [], [], [], []
    for el in elements:
        if el.get("type") != "way" or "geometry" not in el or len(el["geometry"]) < 2:
            continue
        line = shp_transform(project, LineString([(p["lon"], p["lat"]) for p in el["geometry"]]))
        tags = el.get("tags", {})
        rec = {"osm_id": el["id"], "geom": line, "tags": tags}
        if "waterway" in tags:
            (culverts if tags.get("tunnel") == "culvert" else water).append(rec)
        else:
            roads.append(rec)
            if tags.get("bridge") in ("yes", "viaduct", "culvert"):
                bridges.append(rec)
    return water, roads, culverts, bridges


def crossings(water, roads):
    out = []
    for w in water + []:
        for r in roads:
            if not w["geom"].intersects(r["geom"]):
                continue
            inter = w["geom"].intersection(r["geom"])
            pts = [inter] if inter.geom_type == "Point" else list(getattr(inter, "geoms", []))
            for p in pts:
                if p.geom_type == "Point":
                    out.append({"geom": p, "props": {"kind": "crossing", "water_id": w["osm_id"],
                                                     "road_id": r["osm_id"],
                                                     "waterway": w["tags"].get("waterway"),
                                                     "road_bridge": r["tags"].get("bridge", "no")}})
    return out


def fetch(bbox, crs, out):
    """Query Overpass for bbox (S, W, N, E), write GeoJSON in `crs` to `out` (atomically). Returns counts."""
    project = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform
    water, roads, culverts, bridges = to_lines(query(bbox), project)
    # culvert lines also count as waterways for crossing detection
    feats = []
    for c in crossings(water + culverts, roads):
        feats.append({"type": "Feature", "geometry": mapping(c["geom"]), "properties": c["props"]})
    for kind, recs in (("culvert", culverts), ("bridge", bridges), ("road", roads)):
        for r in recs:
            feats.append({"type": "Feature", "geometry": mapping(r["geom"]),
                          "properties": {"kind": kind, "osm_id": r["osm_id"],
                                         "highway": r["tags"].get("highway"),
                                         "width": r["tags"].get("width")}})
    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"type": "FeatureCollection", "crs_note": crs, "bbox_wgs84_swne": list(bbox), "features": feats}, f)
    os.replace(tmp, out)
    return {k: sum(1 for x in feats if x["properties"]["kind"] == k) for k in ("crossing", "culvert", "bridge", "road")}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bbox", nargs=4, type=float, required=True, metavar=("S", "W", "N", "E"))
    ap.add_argument("--crs", required=True, help="target CRS of the LiDAR, e.g. EPSG:28992 or EPSG:26915")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    n = fetch(a.bbox, a.crs, a.out)
    print(f"wrote {a.out}: {n}")


if __name__ == "__main__":
    main()
