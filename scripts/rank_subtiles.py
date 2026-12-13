"""Rank AHN4 GeoTiles sub-tiles by OSM crossings/culverts inside them (reads only LAS headers).

  # one area, OSM fetched automatically for the sheets' extent:
  python scripts/rank_subtiles.py --sheets 38CN2 --top 4
  # or reuse a scout GeoJSON you already have:
  python scripts/rank_subtiles.py --sheets 38AZ2 --osm /tmp/scout_krimpen.geojson
"""
import argparse, json, os, struct
import requests
from pyproj import Transformer
from shapely.geometry import box, shape

URL = "https://geotiles.citg.tudelft.nl/AHN4_T/{tile}.LAZ"
HEADERS = {"User-Agent": "hydrotwin/0.1 (research, KAU)", "Range": "bytes=0-374"}


def header(tile):
    try:
        r = requests.get(URL.format(tile=tile), headers=HEADERS, timeout=60)
    except Exception as ex:
        print(f"  {tile}: network error {type(ex).__name__}")
        return None
    if r.status_code not in (200, 206) or r.content[:4] != b"LASF":
        return None
    b = r.content
    maxx, minx, maxy, miny, _maxz, _minz = struct.unpack_from("<6d", b, 179)
    n = struct.unpack_from("<I", b, 107)[0]
    if n == 0 and b[25] >= 4 and len(b) >= 255:
        n = struct.unpack_from("<Q", b, 247)[0]
    return minx, miny, maxx, maxy, n


def _bounds(gs):
    xs0, ys0, xs1, ys1 = zip(*(g.bounds for g in gs))
    return min(xs0), min(ys0), max(xs1), max(ys1)


def fetch_osm_for(tiles_bb, out, parts=2):
    """Fetch OSM for the tiles' extent in parts x parts smaller boxes (big dense areas time out on Overpass)."""
    from hydrotwin.data import osm_crossings
    x0, y0, x1, y1 = _bounds(tiles_bb)
    to_ll = Transformer.from_crs("EPSG:28992", "EPSG:4326", always_xy=True)
    feats, seen = [], set()
    dx, dy = (x1 - x0) / parts, (y1 - y0) / parts
    for i in range(parts):
        for j in range(parts):
            bx0, by0 = x0 + i * dx, y0 + j * dy
            lons, lats = to_ll.transform([bx0, bx0 + dx, bx0, bx0 + dx], [by0, by0, by0 + dy, by0 + dy])
            bbox = [min(lats), min(lons), max(lats), max(lons)]
            part_out = f"{out}.part{i}{j}"
            if not os.path.exists(part_out):          # finished parts are kept, so a rerun continues
                print(f"fetching OSM part {i * parts + j + 1}/{parts * parts}: S W N E = {[round(v, 4) for v in bbox]}", flush=True)
                osm_crossings.fetch(bbox, "EPSG:28992", part_out)
            for f in json.load(open(part_out))["features"]:
                key = (f["properties"].get("kind"), json.dumps(f["geometry"]["coordinates"])[:200])
                if key not in seen:                   # same feature from two neighbouring parts
                    seen.add(key)
                    feats.append(f)
    json.dump({"type": "FeatureCollection", "features": feats}, open(out, "w"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheets", nargs="+", required=True, help="AHN sheet names, e.g. 38AZ2")
    ap.add_argument("--osm", default=None, help="scout GeoJSON; if missing, fetched for the sheets' extent")
    ap.add_argument("--top", type=int, default=0, help="also print the best N tiles (with >=1 culvert)")
    a = ap.parse_args()

    heads = []
    for sheet in a.sheets:
        print(f"reading headers of {sheet}_01 .. {sheet}_25 ...", flush=True)
        for i in range(1, 26):
            tile = f"{sheet}_{i:02d}"
            h = header(tile)
            if h is not None:
                heads.append((tile, h))
    if not heads:
        raise SystemExit("No sub-tile headers could be read. Check internet / sheet names.")

    osm_path = a.osm or fetch_osm_for([box(*h[:4]) for _, h in heads],
                                      f"/tmp/scout_{'_'.join(a.sheets)}.geojson")
    feats = json.load(open(osm_path))["features"]
    geoms = {k: [shape(f["geometry"]) for f in feats if f["properties"].get("kind") == k]
             for k in ("crossing", "culvert", "bridge")}
    osm_area = box(*_bounds([shape(f["geometry"]) for f in feats]))

    rows = []
    for tile, (minx, miny, maxx, maxy, n) in heads:
        bb = box(minx, miny, maxx, maxy)
        c = {k: sum(1 for g in v if g.intersects(bb)) for k, v in geoms.items()}
        rows.append(dict(tile=tile, bb=bb, n=n, cover=bb.intersection(osm_area).area / bb.area, **c))
    rows.sort(key=lambda r: (r["crossing"] + r["culvert"], r["bridge"]), reverse=True)

    print(f"\n{'tile':10s} {'Mpts':>6s} {'cross':>6s} {'culv':>5s} {'bridge':>6s} {'in_osm':>6s}   extent (RD)")
    for r in rows:
        if r["crossing"] + r["culvert"] + r["bridge"] == 0:
            continue
        x0, y0, x1, y1 = r["bb"].bounds
        print(f"{r['tile']:10s} {r['n']/1e6:6.1f} {r['crossing']:6d} {r['culvert']:5d} {r['bridge']:6d} "
              f"{r['cover']*100:5.0f}%   {x0:.0f} {y0:.0f} {x1:.0f} {y1:.0f}")
    print(f"({sum(1 for r in rows if r['crossing'] + r['culvert'] + r['bridge'] == 0)} tiles with no features not shown)")

    best, best_score = None, float("-inf")
    for i, p in enumerate(rows):
        for q in rows[i + 1:]:
            it = p["bb"].intersection(q["bb"])
            if it.is_empty:
                continue
            w, h = it.bounds[2] - it.bounds[0], it.bounds[3] - it.bounds[1]
            if min(w, h) > 100 or max(w, h) < 500:
                continue
            s = p["crossing"] + p["culvert"] + q["crossing"] + q["culvert"]
            if p["cover"] < 0.99 or q["cover"] < 0.99:
                s -= 1000
            if s > best_score:
                best, best_score = (p, q), s
    if best:
        p, q = best
        print(f"\nBest neighbouring pair: {p['tile']} + {q['tile']}  (crossings {p['crossing']+q['crossing']}, "
              f"culverts {p['culvert']+q['culvert']}, points {(p['n']+q['n'])/1e6:.0f} M)")
    if a.top:
        pick = [r for r in rows if r["culvert"] >= 1 and r["cover"] >= 0.99][:a.top]
        print(f"\nBest {len(pick)} tiles with culverts: {', '.join(r['tile'] for r in pick)}")
        print(f"  crossings {sum(r['crossing'] for r in pick)}, culverts {sum(r['culvert'] for r in pick)}, "
              f"points {sum(r['n'] for r in pick)/1e6:.0f} M")
    print("\nNote: tiles with in_osm < 100% are only partly inside the OSM area, so their counts are too low.")


if __name__ == "__main__":
    main()
