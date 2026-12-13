"""
Canonical hydro twin scene for one patch (the 'source of truth' that every platform export
is compared against).

terrain    : conditioned DEM (dem_cond.tif) as a triangle mesh, vertices at cell centres,
             coordinates E, N (EPSG:28992 RD New) and H (NAP orthometric), float64.
structures : every culvert, bridge deck and road crossing fill as its own mesh + attributes.
             Culverts have no measured width, so they are drawn as a SYMBOLIC 0.5 m ribbon
             along the culvert axis at the measured invert heights; only the invert heights
             of this ribbon are used in metrics.
"""
import json
import os

import numpy as np
import rasterio
import shapely
from shapely.geometry import shape

SOURCE_CRS = "EPSG:7415"          # RD New + NAP height
HORIZONTAL_CRS = "EPSG:28992"
HEIGHT_DATUM = "NAP"
CULVERT_RIBBON_M = 0.5

# unified attribute schema (FLOAT64 -> NaN when the attribute does not apply to this type)
NUM_ATTRS = ("invert_a_m", "invert_b_m", "length_m", "slope_permille", "deck_m", "clearance_m",
             "half_width_m", "crest_m", "height_above_invert_m", "area_m2")
STR_ATTRS = ("struct_id", "struct_type", "height_datum", "source_crs", "invert_source")


def terrain_mesh(tif):
    with rasterio.open(tif) as r:
        z = r.read(1).astype(np.float64)
        nod = r.nodata
        T = r.transform
    if nod is not None:
        z[z == nod] = np.nan
    n_r, n_c = z.shape
    cols, rows = np.meshgrid(np.arange(n_c), np.arange(n_r))
    E = T.c + (cols + 0.5) * T.a
    N = T.f + (rows + 0.5) * T.e
    valid = np.isfinite(z)
    vid = np.full(z.shape, -1, dtype=np.int64)
    vid[valid] = np.arange(valid.sum())
    V = np.c_[E[valid], N[valid], z[valid]]
    a, b, c, d = vid[:-1, :-1], vid[:-1, 1:], vid[1:, :-1], vid[1:, 1:]
    ok = (a >= 0) & (b >= 0) & (c >= 0) & (d >= 0)
    t1 = np.c_[a[ok], c[ok], b[ok]]
    t2 = np.c_[b[ok], c[ok], d[ok]]
    tris = np.vstack([t1, t2])
    # counter-clockwise seen from above (+Z up)
    p = V[tris]
    cross = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 1, 1] - p[:, 0, 1]) * (p[:, 2, 0] - p[:, 0, 0])
    tris[cross < 0] = tris[cross < 0][:, [0, 2, 1]]
    grid = {"z": z, "E0": T.c, "N1": T.f, "res": T.a, "shape": z.shape}
    return V, tris, grid


def _polygon_mesh(poly, zval):
    tri = shapely.constrained_delaunay_triangles(poly)
    V, F = [], []
    for t in tri.geoms:
        xy = np.asarray(t.exterior.coords)[:3]
        if abs(shapely.area(t)) < 1e-6:
            continue
        cw = (xy[1, 0] - xy[0, 0]) * (xy[2, 1] - xy[0, 1]) - (xy[1, 1] - xy[0, 1]) * (xy[2, 0] - xy[0, 0]) < 0
        if cw:
            xy = xy[[0, 2, 1]]
        F.append(np.arange(len(V), len(V) + 3))
        V.extend(xy.tolist())
    V = np.asarray(V, float)
    # weld duplicate vertices
    key, inv = np.unique(np.round(V, 4), axis=0, return_inverse=True)
    V = np.c_[key, np.full(len(key), zval)]
    return V, inv.reshape(-1)[np.asarray(F).reshape(-1)].reshape(-1, 3)


def _ribbon(p0, p1, z0, z1, width):
    d = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-9)
    n = np.array([-d[1], d[0]]) * width / 2
    V = np.array([[*(p0 - n), z0], [*(p0 + n), z0], [*(p1 - n), z1], [*(p1 + n), z1]])
    F = np.array([[0, 2, 1], [1, 2, 3]])
    return V, F


def _blank():
    a = {k: float("nan") for k in NUM_ATTRS}
    a.update({"height_datum": HEIGHT_DATUM, "source_crs": SOURCE_CRS, "invert_source": ""})
    return a


def build(patch_dir, dem="dem_cond.tif"):
    V, F, grid = terrain_mesh(os.path.join(patch_dir, dem))
    feats = json.load(open(os.path.join(patch_dir, "structures.geojson")))["features"]
    bridges = {f["properties"]["id"]: f for f in feats if f["properties"]["kind"] == "bridge"}
    structs, n_fill = [], 0
    for f in feats:
        p, k = f["properties"], f["properties"]["kind"]
        a = _blank()
        if k == "culvert":
            c = np.asarray(f["geometry"]["coordinates"], float)[:, :2]
            za, zb = p.get("invert_a_z"), p.get("invert_b_z")
            if za is None or zb is None or not np.isfinite([za, zb]).all():
                continue
            sv, sf = _ribbon(c[0], c[-1], za, zb, CULVERT_RIBBON_M)
            a.update(struct_id=f"culvert_{p['id']}", struct_type="culvert", invert_a_m=za, invert_b_m=zb,
                     length_m=p.get("length_m"), slope_permille=p.get("slope_permille"),
                     invert_source="+".join(p.get("invert_source") or []))
        elif k == "bridge_deck":
            if p.get("deck_z") is None:
                continue
            sv, sf = _polygon_mesh(shape(f["geometry"]), p["deck_z"])
            b = bridges.get(p["id"], {"properties": {}})["properties"]
            a.update(struct_id=f"bridge_{p['id']}", struct_type="bridge", deck_m=p["deck_z"],
                     clearance_m=p.get("clearance_m"), half_width_m=p.get("half_width_m"),
                     length_m=b.get("length_m", p.get("length_m")))
        elif k == "crossing_fill":
            if p.get("crest_z") is None:
                continue
            sv, sf = _polygon_mesh(shape(f["geometry"]), p["crest_z"])
            a.update(struct_id=f"fill_{n_fill}", struct_type="crossing_fill", crest_m=p["crest_z"],
                     height_above_invert_m=p.get("height_above_invert_m"), area_m2=p.get("area_m2"))
            n_fill += 1
        else:
            continue
        if len(sf) == 0:
            continue
        for kk in NUM_ATTRS:
            a[kk] = float("nan") if a[kk] is None else float(a[kk])
        structs.append({"id": a["struct_id"], "type": a["struct_type"], "V": sv, "F": np.asarray(sf), "attrs": a})
    origin = np.array([float(np.mean(V[:, 0])), float(np.mean(V[:, 1])), 0.0])
    return {"patch": os.path.basename(os.path.normpath(patch_dir)), "terrain": {"V": V, "F": F},
            "structures": structs, "grid": grid, "origin": origin}
