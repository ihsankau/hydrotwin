"""
Synthetic, georeferenced wadi road crossing used to test every stage without real data.

Scene: 200 m x 200 m at 0.5 m, UTM 37N near Rabigh (non-round origin), heights orthometric.
A wadi channel (x=100) and a gully (x=40) cross a 3 m road embankment (y=100) through
two culverts: C1 1.5 x 1.0 m and C2 0.8 x 0.6 m, burned into the terrain (hydro-conditioned).
"""
import json
import os

import numpy as np

RES = 0.5
SIZE = 200.0
E0, N0 = 503418.62, 2522137.37
CRS_H = "EPSG:32637"                 # horizontal
CRS_COMPOUND = "EPSG:32637+5773"     # UTM 37N + EGM96 height (orthometric)
ROAD_Y, CREST_H, TOP_W, SIDE = 100.0, 3.0, 8.0, 2.0
CULVERTS = [dict(id="C1", x=100.0, w=1.5, h=1.0, length=24.0),
            dict(id="C2", x=40.0, w=0.8, h=0.6, length=24.0)]


def build_scene():
    n = int(SIZE / RES) + 1
    x = np.linspace(0, SIZE, n)
    X, Y = np.meshgrid(x, x)
    base = 15.0 + 0.005 * (Y - ROAD_Y) + 0.15 * np.sin(X / 23.0) * np.cos(Y / 31.0)
    natural = base - 2.0 * np.exp(-((X - 100.0) / 5.0) ** 2) - 1.0 * np.exp(-((X - 40.0) / 2.0) ** 2)
    crest = 15.0 + CREST_H
    d = np.abs(Y - ROAD_Y)
    emb = np.where(d <= TOP_W / 2, crest, crest - (d - TOP_W / 2) / SIDE)
    z = np.maximum(natural, emb)
    structs = []
    for c in CULVERTS:
        col = np.argmin(np.abs(x - c["x"]))
        invert = float(np.interp(ROAD_Y, x, natural[:, col]))
        mask = (np.abs(X - c["x"]) <= c["w"] / 2 + 1e-9) & (np.abs(Y - ROAD_Y) <= c["length"] / 2)
        z[mask] = np.minimum(z[mask], natural[mask])
        structs.append(dict(id=c["id"], type="culvert", x=c["x"], y=ROAD_Y, w=c["w"], h=c["h"],
                            length=c["length"], invert=round(invert, 3)))
    return dict(x=x, z=z, natural=natural, crest=crest, structs=structs,
                origin_utm=(E0, N0), crs=CRS_COMPOUND, height="orthometric (EGM96)")


def box_corners(s):
    """8 corners of a culvert opening box in local metres (x east, y north, z up)."""
    x0, x1 = s["x"] - s["w"] / 2, s["x"] + s["w"] / 2
    y0, y1 = s["y"] - s["length"] / 2, s["y"] + s["length"] / 2
    z0, z1 = s["invert"], s["invert"] + s["h"]
    return np.array([[xx, yy, zz] for xx in (x0, x1) for yy in (y0, y1) for zz in (z0, z1)])


def box_triangles():
    # corner index = 4*ix + 2*iy + iz ; 12 triangles, outward winding not critical for tests
    q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    tris = []
    for a, b, c, d in q:
        tris += [(a, b, c), (a, c, d)]
    return np.array(tris, dtype=np.uint32)


def grid_triangles(n):
    i = np.arange(n - 1)
    I, J = np.meshgrid(i, i, indexing="ij")
    v0 = (I * n + J).ravel()
    v1, v2, v3 = v0 + 1, v0 + n, v0 + n + 1
    return np.vstack([np.stack([v0, v2, v1], 1), np.stack([v1, v2, v3], 1)]).astype(np.uint32)


# ----------------------------------------------------------------- fake inputs for the data pipeline
def write_fake_inputs(out_dir, density=4.0, seed=0):
    """Write a synthetic ASPRS-classified LAZ and a matching OSM GeoJSON (both in UTM 37N)."""
    import laspy
    from pyproj import CRS
    rng = np.random.default_rng(seed)
    sc = build_scene()
    x, z = sc["x"], sc["z"]
    npts = int(SIZE * SIZE * density)
    px, py = rng.uniform(0, SIZE, npts), rng.uniform(0, SIZE, npts)
    ix, iy = np.clip((px / RES).round().astype(int), 0, len(x) - 1), np.clip((py / RES).round().astype(int), 0, len(x) - 1)
    pz = z[iy, ix] + rng.normal(0, 0.03, npts)
    cls = np.full(npts, 2, dtype=np.uint8)                                      # ground
    cls[(np.abs(px - 100) < 3) & (np.abs(py - ROAD_Y) > 14)] = 9                # water in main channel
    hdr = laspy.LasHeader(point_format=6, version="1.4")
    hdr.offsets = [E0, N0, 0.0]
    hdr.scales = [0.001, 0.001, 0.001]
    hdr.add_crs(CRS.from_epsg(32637))
    las = laspy.LasData(hdr)
    las.x, las.y, las.z = px + E0, py + N0, pz
    las.classification = cls
    las.intensity = rng.integers(500, 40000, npts).astype(np.uint16)
    os.makedirs(out_dir, exist_ok=True)
    laz = os.path.join(out_dir, "synthetic_rabigh.laz")
    las.write(laz)
    u = lambda xx, yy: [xx + E0, yy + N0]
    feats = [
        {"type": "Feature", "geometry": {"type": "Point", "coordinates": u(100, ROAD_Y)},
         "properties": {"kind": "crossing", "waterway": "stream"}},
        {"type": "Feature", "geometry": {"type": "Point", "coordinates": u(40, ROAD_Y)},
         "properties": {"kind": "crossing", "waterway": "ditch"}},
        {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [u(100, 88), u(100, 112)]},
         "properties": {"kind": "culvert"}},
        {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [u(40, 88), u(40, 112)]},
         "properties": {"kind": "culvert"}},
        {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [u(0, ROAD_Y), u(200, ROAD_Y)]},
         "properties": {"kind": "road", "highway": "secondary"}},
    ]
    osm = os.path.join(out_dir, "synthetic_osm.geojson")
    with open(osm, "w") as f:
        json.dump({"type": "FeatureCollection", "features": feats}, f)
    return laz, osm
