"""Phase 2: DEMs, structure objects, hydro-conditioning and the connectivity test for one patch.

Three DEM versions are made from the labelled points of a patch (0.5 m cells by default):
  raw     - ground + water + culvert/embankment + bridge deck: roads and bridges act as dams
  bridge  - same, but bridge-deck points removed and the gap interpolated (bridge-corrected)
  cond_osm- bridge-corrected + a channel burned along every OSM culvert line down to its measured inverts
  cond    - bridge-corrected + culvert channel ALIGNED to the ditch seen in the LiDAR (ends moved to the
            lowest cell next to each OSM culvert end) + an open channel under every bridge deck

Connectivity (RQ2): for every culvert (and every bridge) two test cells are placed on either side
of the road. The extra water depth needed to get from one side to the other is
    barrier = spill_elevation(a, b) - max(z[a], z[b])
A structure "passes" when barrier <= tolerances.extra_head_pass_m (0.10 m).
"""
import json
import os

import numpy as np
import shapely
from scipy import ndimage
from scipy.interpolate import griddata
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiPoint, Point, box, mapping, shape

from hydrotwin import config
from hydrotwin.harness.compare import spill_elevation

DEFAULTS = {"dem_res_m": 0.5, "culvert_invert_radius_m": 3.0, "burn_halfwidth_m": 0.75,
            "align_radius_m": 3.0, "bridge_channel_halfwidth_m": 1.0,
            "burn_extend_m": 2.0, "test_offset_m": 1.5, "snap_radius_m": 2.5,
            "bridge_search_m": 8.0, "bridge_extra_m": 3.0}


# ------------------------------------------------------------------ loading
def load_patch(pdir, cfg):
    meta = json.load(open(os.path.join(pdir, "meta.json")))
    origin = np.array(meta["origin"], dtype=np.float64)
    xyz = np.load(os.path.join(pdir, "coord.npy")).astype(np.float64) + origin
    seg = np.load(os.path.join(pdir, "segment.npy"))
    return {"dir": pdir, "meta": meta, "origin": origin, "xyz": xyz, "seg": seg, "idx": config.class_index(cfg)}


def load_osm(path):
    by = {"crossing": [], "culvert": [], "bridge": [], "road": []}
    for ft in json.load(open(path))["features"]:
        k = ft["properties"].get("kind")
        if k in by:
            by[k].append(shape(ft["geometry"]))
    return by


# ------------------------------------------------------------------ raster helpers
class Grid:
    """Square grid centred on the patch origin. Row 0 is the NORTH edge (GeoTIFF order)."""

    def __init__(self, origin, size_m, res):
        self.res = res
        self.n = int(round(size_m / res))
        self.x0 = origin[0] - size_m / 2.0
        self.y1 = origin[1] + size_m / 2.0
        xs = self.x0 + (np.arange(self.n) + 0.5) * res
        ys = self.y1 - (np.arange(self.n) + 0.5) * res
        self.X, self.Y = np.meshgrid(xs, ys)

    def cell(self, x, y):
        c = int(np.floor((x - self.x0) / self.res))
        r = int(np.floor((self.y1 - y) / self.res))
        return (r, c) if 0 <= r < self.n and 0 <= c < self.n else None

    def xy(self, rc):
        return float(self.X[rc]), float(self.Y[rc])

    def cell_index(self, xy):
        c = np.floor((xy[:, 0] - self.x0) / self.res).astype(np.int64)
        r = np.floor((self.y1 - xy[:, 1]) / self.res).astype(np.int64)
        ok = (r >= 0) & (r < self.n) & (c >= 0) & (c < self.n)
        return r, c, ok


def rasterize_mean(grid, xyz, mask):
    r, c, ok = grid.cell_index(xyz[:, :2])
    ok &= mask
    flat = r[ok] * grid.n + c[ok]
    s = np.bincount(flat, weights=xyz[ok, 2], minlength=grid.n * grid.n)
    k = np.bincount(flat, minlength=grid.n * grid.n)
    out = np.full(grid.n * grid.n, np.nan)
    out[k > 0] = s[k > 0] / k[k > 0]
    return out.reshape(grid.n, grid.n)


def fill_gaps(dem):
    """Linear interpolation into empty cells (from their valid neighbours), nearest value at the borders."""
    miss = np.isnan(dem)
    if not miss.any():
        return dem
    out = dem.copy()
    ring = ndimage.binary_dilation(miss, iterations=3) & ~miss          # valid cells around the gaps
    rr, cc = np.nonzero(ring)
    mr, mc = np.nonzero(miss)
    if len(rr) >= 3:
        out[mr, mc] = griddata((rr, cc), dem[rr, cc], (mr, mc), method="linear")
    still = np.isnan(out)
    if still.any():
        idx = ndimage.distance_transform_edt(np.isnan(out), return_distances=False, return_indices=True)
        out[still] = out[idx[0][still], idx[1][still]]
    return out


def fill_along(grid, dem, line, direction, reach_m):
    """Fill empty cells near `line` by interpolating ALONG `direction` (the channel under a bridge).
    Plain 2D interpolation would join the two road ends across the gap and build a fake dam."""
    out = dem.copy()
    rr, cc = np.nonzero(np.isnan(dem))
    if not len(rr):
        return out
    near = shapely.distance(line, shapely.points(np.c_[grid.X[rr, cc], grid.Y[rr, cc]])) <= reach_m
    steps = np.arange(1, int(2 * reach_m / grid.res) + 1) * grid.res
    for r, c in zip(rr[near], cc[near]):
        x, y = grid.X[r, c], grid.Y[r, c]
        found = []
        for sgn in (1, -1):
            for st in steps:
                rc = grid.cell(x + sgn * st * direction[0], y + sgn * st * direction[1])
                if rc is None:
                    break
                if not np.isnan(dem[rc]):
                    found.append((st, dem[rc]))
                    break
        if len(found) == 2:
            (d1, z1), (d2, z2) = found
            out[r, c] = (z1 * d2 + z2 * d1) / (d1 + d2)
    return out


def burn_segment(grid, dem, p0, p1, z0, z1, halfwidth, extend=0.0, mask=None):
    """Lower cells within `halfwidth` of segment p0-p1 (extended by `extend` at both ends) to a
    straight water line from z0 (at p0) to z1 (at p1); never raises a cell."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = float(np.linalg.norm(p1 - p0))
    if L < 1e-6 or np.isnan(z0) or np.isnan(z1):
        return dem
    d = (p1 - p0) / L
    seg = LineString([p0 - d * extend, p1 + d * extend])
    cells = shapely.points(np.c_[grid.X.ravel(), grid.Y.ravel()])
    hit = (shapely.distance(seg, cells) <= halfwidth).reshape(grid.n, grid.n)
    if mask is not None:
        hit &= mask
    t = np.clip(((grid.X - p0[0]) * d[0] + (grid.Y - p0[1]) * d[1]) / L, 0, 1)
    return np.where(hit, np.minimum(dem, z0 + t * (z1 - z0)), dem)


def snap_low(grid, dem, x, y, radius):
    """Lowest cell within `radius` of (x, y) - places a test point in the water, not on the bank."""
    rc = grid.cell(x, y)
    if rc is None:
        return None
    k = int(np.ceil(radius / grid.res))
    r0, c0 = rc
    rs, cs = slice(max(r0 - k, 0), min(r0 + k + 1, grid.n)), slice(max(c0 - k, 0), min(c0 + k + 1, grid.n))
    win = dem[rs, cs]
    dist = np.hypot(grid.X[rs, cs] - x, grid.Y[rs, cs] - y)
    win = np.where(dist <= radius, win, np.inf)
    i = np.unravel_index(np.argmin(win), win.shape)
    return (rs.start + i[0], cs.start + i[1])


def barrier(dem, a, b):
    lvl = spill_elevation(dem, a, b)
    return float(lvl - max(dem[a], dem[b]))


def diagnose(grid, dem, a, b, tol=0.02):
    """Where is the dam, and how much water does it hold back?

    saddle: the cell where water first spills from a's side to b's side (the top of the dam).
    pond_m3: water stored on the lower test point's side before it spills (spurious storage
             when the dam is not real, e.g. a road over an un-burned culvert)."""
    from collections import deque
    lvl = spill_elevation(dem, a, b)
    d = np.nan_to_num(dem, nan=1e9)
    lab, _ = ndimage.label(d <= lvl + tol)
    reg = lab == lab[a]
    n = grid.n
    dist = {}
    for src in (a, b):
        dd = np.full((n, n), -1, dtype=np.int32)
        dd[src] = 0
        q = deque([src])
        while q:
            r, c = q.popleft()
            for rr, cc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if 0 <= rr < n and 0 <= cc < n and reg[rr, cc] and dd[rr, cc] < 0:
                    dd[rr, cc] = dd[r, c] + 1
                    q.append((rr, cc))
        dist[src] = dd
    cand = reg & (d >= lvl - tol) & (dist[a] >= 0) & (dist[b] >= 0)
    if cand.any():
        score = np.where(cand, dist[a] + dist[b], 10 ** 9)
        sad = np.unravel_index(np.argmin(score), score.shape)
    else:
        sad = a
    low = a if dem[a] <= dem[b] else b
    lab2, _ = ndimage.label(d <= lvl - tol)
    side = lab2 == lab2[low] if lab2[low] else np.zeros_like(reg)
    pond = float(np.sum(np.clip(lvl - d[side], 0, None)) * grid.res ** 2)
    return grid.xy(sad), pond


# ------------------------------------------------------------------ main per-patch routine
def process_patch(p, osm, cfg, out_dir=None):
    prm = {**DEFAULTS, **(cfg.get("phase2") or {})}
    tol = float(cfg["tolerances"]["extra_head_pass_m"])
    idx, xyz, seg, meta = p["idx"], p["xyz"], p["seg"], p["meta"]
    grid = Grid(p["origin"], float(meta["size_m"]), prm["dem_res_m"])
    area = box(grid.x0, grid.y1 - grid.n * grid.res, grid.x0 + grid.n * grid.res, grid.y1)

    terrain = np.isin(seg, [idx["ground"], idx["water_channel"], idx["culvert_opening"], idx["embankment"]])
    deck = seg == idx["bridge_deck"]
    terr = rasterize_mean(grid, xyz, terrain)
    for g in (c.intersection(area) for c in osm["bridge"] if c.intersects(area)):
        if g.geom_type == "LineString" and g.length >= 2.0:
            u = np.subtract(g.coords[-1], g.coords[0]) / g.length
            terr = fill_along(grid, terr, g, np.array([-u[1], u[0]]), prm["bridge_search_m"] + 4)
    dem_bridge = fill_gaps(terr)
    raw = rasterize_mean(grid, xyz, terrain | deck)
    deck_cells = ~np.isnan(rasterize_mean(grid, xyz, deck))
    dem_raw = fill_gaps(np.where(deck_cells, rasterize_mean(grid, xyz, deck), raw))   # deck wins where present

    tree = cKDTree(xyz[:, :2])
    is_culv = seg == idx["culvert_opening"]
    low_like = np.isin(seg, [idx["ground"], idx["water_channel"], idx["culvert_opening"]])
    dem_cond_osm = dem_bridge.copy()     # culvert channel along the OSM line only
    dem_cond = dem_bridge.copy()         # culvert channel aligned to the ditch seen in the LiDAR + open channel under bridges
    structures, tests = [], []

    # ---- culverts: inverts, channel burn, crossing fill
    for n, g in enumerate(c for c in osm["culvert"] if c.intersects(area)):
        g = g.intersection(area)
        if g.geom_type != "LineString" or g.length < 1.0:
            continue
        ends = [np.array(g.coords[0]), np.array(g.coords[-1])]
        d = (ends[1] - ends[0]) / np.linalg.norm(ends[1] - ends[0])
        inv, src, width = [], [], []
        for e in ends:
            near = np.array(tree.query_ball_point(e, r=prm["culvert_invert_radius_m"]), dtype=np.int64)
            cn = near[is_culv[near]] if len(near) else near
            if len(cn) >= 5:
                inv.append(float(np.min(xyz[cn, 2]))); src.append("lidar_culvert_label")
                off = np.abs((xyz[cn, 0] - e[0]) * -d[1] + (xyz[cn, 1] - e[1]) * d[0])
                width.append(float(np.clip(2 * np.percentile(off, 95), 0.3, 3.0)))
            elif len(near) and low_like[near].sum() >= 5:
                ln = near[low_like[near]]
                inv.append(float(np.percentile(xyz[ln, 2], 5))); src.append("lidar_local_low"); width.append(None)
            else:
                rc = snap_low(grid, dem_bridge, e[0], e[1], prm["snap_radius_m"])
                inv.append(float(dem_bridge[rc]) if rc else float("nan")); src.append("dem_min"); width.append(None)
        # burn the channel: cells within halfwidth of the (extended) culvert line, down to the interpolated inverts
        ext = LineString([ends[0] - d * prm["burn_extend_m"], ends[1] + d * prm["burn_extend_m"]])
        cells = shapely.points(np.c_[grid.X.ravel(), grid.Y.ravel()])
        hit = (shapely.distance(ext, cells) <= prm["burn_halfwidth_m"]).reshape(grid.n, grid.n)
        t = ((grid.X - ends[0][0]) * d[0] + (grid.Y - ends[0][1]) * d[1]) / max(g.length, 1e-6)
        target = inv[0] + np.clip(t, 0, 1) * (inv[1] - inv[0])
        if not np.isnan(target).all():
            dem_cond_osm = np.where(hit, np.minimum(dem_cond_osm, target), dem_cond_osm)
        # aligned burn: move each culvert end to the ditch bottom found in the LiDAR (lowest cell within
        # align_radius_m just outside the end), then burn from ditch to ditch
        snapped = []
        for e, sgn in ((ends[0], -1), (ends[1], 1)):
            rc = snap_low(grid, dem_bridge, *(e + sgn * d * 1.0), prm["align_radius_m"])
            snapped.append(np.array(grid.xy(rc)) if rc else e)
        z_a = min(inv[0], dem_bridge[grid.cell(*snapped[0])]) if grid.cell(*snapped[0]) else inv[0]
        z_b = min(inv[1], dem_bridge[grid.cell(*snapped[1])]) if grid.cell(*snapped[1]) else inv[1]
        dem_cond = burn_segment(grid, dem_cond, snapped[0], snapped[1], z_a, z_b,
                                prm["burn_halfwidth_m"], extend=prm["burn_extend_m"])
        # crossing fill = embankment points close to the culvert line
        pts_e = np.nonzero(seg == idx["embankment"])[0]
        fill = None
        if len(pts_e):
            de = shapely.distance(g, shapely.points(xyz[pts_e, :2]))
            fe = pts_e[de <= 3.0]
            if len(fe) >= 10:
                hull = MultiPoint(xyz[fe, :2]).convex_hull
                crest = float(np.percentile(xyz[fe, 2], 95))
                fill = {"crest_z": round(crest, 3), "height_above_invert_m": round(crest - np.nanmean(inv), 3),
                        "area_m2": round(hull.area, 1)}
                structures.append({"type": "Feature", "geometry": mapping(hull),
                                   "properties": {"kind": "crossing_fill", "culvert": n, **fill}})
        props = {"kind": "culvert", "id": n, "length_m": round(g.length, 2),
                 "invert_a_z": round(inv[0], 3), "invert_b_z": round(inv[1], 3),
                 "slope_permille": round(1000 * (inv[1] - inv[0]) / g.length, 2),
                 "width_est_m": [None if w is None else round(w, 2) for w in width],
                 "invert_source": src, "has_fill": fill is not None,
                 # record only: where the aligned burn actually ran (ditch-to-ditch) and its end heights
                 "aligned_ends": [[round(float(v), 3) for v in snapped[0]], [round(float(v), 3) for v in snapped[1]]],
                 "aligned_z": [round(float(z_a), 3), round(float(z_b), 3)]}
        structures.append({"type": "Feature", "geometry": mapping(g), "properties": props})
        a = snap_low(grid, dem_bridge, *(ends[0] - d * prm["test_offset_m"]), prm["snap_radius_m"])
        b = snap_low(grid, dem_bridge, *(ends[1] + d * prm["test_offset_m"]), prm["snap_radius_m"])
        if a and b and a != b:
            tests.append({"structure": "culvert", "id": n, "a": a, "b": b, "geom": g})

    # ---- bridges: deck object + test across the road under the deck
    for n, g in enumerate(c for c in osm["bridge"] if c.intersects(area)):
        g = g.intersection(area)
        if g.geom_type != "LineString" or g.length < 2.0:
            continue
        near = np.array(tree.query_ball_point(np.array(g.interpolate(0.5, normalized=True).coords[0]),
                                              r=max(g.length / 2 + 2, prm["bridge_search_m"])), dtype=np.int64)
        dn = near[deck[near]] if len(near) else near
        mid = np.array(g.interpolate(0.5, normalized=True).coords[0])
        p0, p1 = np.array(g.coords[0]), np.array(g.coords[-1])
        u = (p1 - p0) / np.linalg.norm(p1 - p0)
        perp = np.array([-u[1], u[0]])
        half_w = 4.0
        props = {"kind": "bridge", "id": n, "length_m": round(g.length, 2), "deck_points": int(len(dn))}
        if len(dn) >= 10:
            off = np.abs((xyz[dn, :2] - mid) @ perp)
            half_w = float(np.clip(np.percentile(off, 95), 2.0, 15.0))
            hull = MultiPoint(xyz[dn, :2]).convex_hull
            inside = shapely.contains_xy(hull, grid.X, grid.Y)          # cells under THIS deck
            water = float(np.nanmin(dem_bridge[inside])) if inside.any() else float("nan")
            props.update({"deck_z": round(float(np.median(xyz[dn, 2])), 3),
                          "clearance_m": round(float(np.percentile(xyz[dn, 2], 5)) - water, 3),
                          "half_width_m": round(half_w, 2)})
            structures.append({"type": "Feature", "geometry": mapping(hull), "properties": {**props, "kind": "bridge_deck"}})
        structures.append({"type": "Feature", "geometry": mapping(g), "properties": props})
        # open channel under the deck: from the channel just outside one side of the deck to the other side
        c0 = snap_low(grid, dem_bridge, *(mid - perp * (half_w + 1.0)), prm["align_radius_m"])
        c1 = snap_low(grid, dem_bridge, *(mid + perp * (half_w + 1.0)), prm["align_radius_m"])
        if c0 and c1 and c0 != c1:
            dem_cond = burn_segment(grid, dem_cond, grid.xy(c0), grid.xy(c1), dem_bridge[c0], dem_bridge[c1],
                                    prm["bridge_channel_halfwidth_m"])
        dist = half_w + prm["bridge_extra_m"]
        a = snap_low(grid, dem_bridge, *(mid - perp * dist), prm["snap_radius_m"] + 1)
        b = snap_low(grid, dem_bridge, *(mid + perp * dist), prm["snap_radius_m"] + 1)
        if a and b and a != b:
            tests.append({"structure": "bridge", "id": n, "a": a, "b": b, "geom": g})

    # ---- connectivity on the three DEMs
    dems = {"raw": dem_raw, "bridge": dem_bridge, "cond_osm": dem_cond_osm, "cond": dem_cond}
    rows = []
    for t in tests:
        row = {"patch": meta["crossing_id"], "region": meta["region"], "split": meta["split"],
               "structure": t["structure"], "id": t["id"],
               "a_xy": [round(v, 2) for v in grid.xy(t["a"])], "b_xy": [round(v, 2) for v in grid.xy(t["b"])]}
        field = (meta.get("weak_label_stats") or {}).get("field_z")
        if field is None:
            field = float(np.nanmedian(dem_bridge))
        za, zb = dem_bridge[t["a"]] - field, dem_bridge[t["b"]] - field
        row["a_below_field_m"], row["b_below_field_m"] = round(-za, 3), round(-zb, 3)
        row["test_in_water"] = bool(max(za, zb) < -0.05)     # both test points really in a ditch/channel
        for k, dm in dems.items():
            bh = barrier(dm, t["a"], t["b"])
            row[f"barrier_{k}_m"] = round(bh, 3)
            row[f"pass_{k}"] = bool(bh <= tol)
            if k in ("raw", "cond"):
                sad, pond = diagnose(grid, dm, t["a"], t["b"])
                row[f"dam_{k}_dist_m"] = round(float(t["geom"].distance(Point(sad))), 1)   # dam top vs structure
                row[f"pond_{k}_m3"] = round(pond, 1)
        # why does a structure still fail after conditioning?
        if row["pass_cond"]:
            row["cond_result"] = "pass"
        elif not row["test_in_water"]:
            row["cond_result"] = "fail: test point not in water"
        elif row["dam_cond_dist_m"] <= 6.0:
            row["cond_result"] = "fail: blocked at the structure"
        else:
            row["cond_result"] = "fail: blocked elsewhere in the patch"
        rows.append(row)

    if out_dir:
        write_outputs(out_dir, grid, dems, structures, rows, meta)
    return {"rows": rows, "structures": structures, "dems": dems, "grid": grid}


def write_outputs(out_dir, grid, dems, structures, rows, meta):
    import rasterio
    from rasterio.transform import from_origin
    os.makedirs(out_dir, exist_ok=True)
    crs = meta.get("crs") or "EPSG:28992"
    try:
        rasterio.crs.CRS.from_user_input(crs)
    except Exception:
        crs = "EPSG:28992"
    tr = from_origin(grid.x0, grid.y1, grid.res, grid.res)
    for k, dm in dems.items():
        with rasterio.open(os.path.join(out_dir, f"dem_{k}.tif"), "w", driver="GTiff", height=grid.n, width=grid.n,
                           count=1, dtype="float32", crs=crs, transform=tr, nodata=-9999.0, compress="deflate") as f:
            f.write(np.nan_to_num(dm, nan=-9999.0).astype(np.float32), 1)
    json.dump({"type": "FeatureCollection", "crs_note": crs, "features": structures},
              open(os.path.join(out_dir, "structures.geojson"), "w"), indent=1)
    json.dump(rows, open(os.path.join(out_dir, "connectivity.json"), "w"), indent=1)
