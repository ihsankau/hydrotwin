"""
Cut training patches around road-stream crossings and write them in Pointcept DefaultDataset format.

  python -m hydrotwin.data.make_patches --laz tile.LAZ --scheme ahn4 \
         --osm crossings.geojson --region nl_25BZ1 --split train

Per patch folder (Pointcept reads every *.npy listed in DefaultDataset.VALID_ASSETS):
  coord.npy     float32 (N,3)  local coordinates, patch centre removed (keeps float32 precision)
  strength.npy  float32 (N,1)  intensity / 65535
  color.npy     float32 (N,3)  0-255, only if the LAS has RGB
  segment.npy   int32   (N,)   class ids from config 'classes' (-1 = ignore)
  meta.json     origin (float64), CRS, crossing id, label provenance  (ignored by Pointcept)
  labels_for_editing.laz       same points + 'hydro_label' extra dim, for manual fixing in CloudCompare

WEAK LABELS (must be checked by hand before training):
  culvert_opening : points close to the ends of an OSM culvert line and low relative to the local bed
  embankment      : ground points near a road line that stand clearly above the channel bed
"""
import argparse
import copy
import json
import os

import laspy
import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import shape, Point

from hydrotwin import config


def load_osm(path):
    with open(path) as f:
        fc = json.load(f)
    by = {"crossing": [], "culvert": [], "bridge": [], "road": []}
    for ft in fc["features"]:
        k = ft["properties"]["kind"]
        if k in by:
            by[k].append((shape(ft["geometry"]), ft["properties"]))
    return by


def read_laz(path):
    las = laspy.read(path)
    xyz = np.vstack([las.x, las.y, las.z]).T.astype(np.float64)
    cls = np.asarray(las.classification).astype(np.int32)
    inten = np.asarray(las.intensity).astype(np.float32) if "intensity" in las.point_format.dimension_names else None
    rgb = None
    if all(d in las.point_format.dimension_names for d in ("red", "green", "blue")):
        rgb = np.vstack([las.red, las.green, las.blue]).T.astype(np.float32)
        if rgb.max() > 255:
            rgb = rgb / 257.0
    crs = las.header.parse_crs()
    return las, xyz, cls, inten, rgb, (crs.to_string() if crs else None)


def weak_labels(local_xyz, seg, origin, cid, osm, half, idx, wl=None):
    """Add culvert_opening and embankment weak labels inside one patch.

    All heights are measured against the local FIELD level (median ground height away from roads)
    and the DITCH depth (field minus the 2nd percentile of ground/water points), so the rules adapt
    to flat peat polders (road ~0-0.2 m above field) as well as river-clay areas with raised roads.

      culvert_opening : water points, or ground points in the ditch (lower than field - half the ditch depth),
                        within `culvert_radius_m` of a culvert END  -> the ditch at the culvert mouth.
      embankment      : (a) crossing fill = ground within `fill_buffer_m` of the culvert line and within
                            `fill_max_road_dist_m` of a road, higher than the ditch water + `fill_above_water_m`
                            -> the "digital dam" that a hydro-conditioned DEM must cut through;
                        (b) raised road body = ground within `embankment_max_dist_m` of a road and at least
                            `embankment_above_field_m` above the field (only where roads are really raised).
    Returns (n_culvert, n_embankment, stats).
    """
    wl = {"culvert_radius_m": 3.0, "culvert_min_below_field_m": 0.05,
          "fill_buffer_m": 3.0, "fill_max_road_dist_m": 6.0, "fill_above_water_m": 0.1,
          "embankment_max_dist_m": 12.0, "embankment_above_field_m": 0.5, "field_min_road_dist_m": 15.0,
          **(wl or {})}
    xy = local_xyz[:, :2] + origin[:2]
    z = local_xyz[:, 2] + origin[2]
    ground = seg == idx["ground"]
    water = seg == idx["water_channel"]
    ground_like = np.isin(seg, [idx["ground"], idx["other"], idx["water_channel"]])
    patch_box = Point(origin[0], origin[1]).buffer(half * 1.5)
    pts = shapely.points(xy)

    roads = [g for g, _ in osm["road"] if g.intersects(patch_box)]
    culverts = [g for g, _ in osm["culvert"] if g.intersects(patch_box)]
    d_road = np.full(len(z), np.inf)
    for g in roads:
        d_road = np.minimum(d_road, shapely.distance(g, pts))
    far = ground & (d_road > wl["field_min_road_dist_m"])
    field = float(np.median(z[far])) if far.sum() > 100 else float(np.median(z[ground])) if ground.any() else float(np.median(z))
    ditch_depth = max(0.0, field - float(np.percentile(z[ground_like], 2))) if ground_like.any() else 0.0
    water_level = field - ditch_depth
    on_road = ground & (d_road <= 2.0)
    stats = {"field_z": round(field, 3), "ditch_below_field_m": round(ditch_depth, 3),
             "road_above_field_m": round(float(np.median(z[on_road])) - field, 3) if on_road.sum() > 20 else None}

    tree = cKDTree(xy)
    in_ditch = ground_like & (z <= field - max(wl["culvert_min_below_field_m"], 0.5 * ditch_depth))
    n_culv = 0
    for g in culverts:
        for end in (g.coords[0], g.coords[-1]):
            near = tree.query_ball_point(end, r=wl["culvert_radius_m"])
            if near:
                near = np.array(near)
                m = near[water[near] | in_ditch[near]]
                seg[m] = idx["culvert_opening"]
                n_culv += len(m)

    emb = np.zeros(len(z), bool)
    for g in culverts:                                                  # (a) crossing fill over the culvert
        emb |= (shapely.distance(g, pts) <= wl["fill_buffer_m"]) & (d_road <= wl["fill_max_road_dist_m"]) \
               & (z >= water_level + wl["fill_above_water_m"])
    emb |= (d_road <= wl["embankment_max_dist_m"]) & (z >= field + wl["embankment_above_field_m"])   # (b) raised road
    m = np.nonzero(emb & (seg == idx["ground"]))[0]
    seg[m] = idx["embankment"]
    return n_culv, len(m), stats


def write_patch(out_dir, las, sel, xyz, seg, inten, rgb, origin, meta):
    os.makedirs(out_dir, exist_ok=True)
    local = (xyz[sel] - origin).astype(np.float32)
    np.save(os.path.join(out_dir, "coord.npy"), local)
    np.save(os.path.join(out_dir, "segment.npy"), seg.astype(np.int32))
    if inten is not None:
        np.save(os.path.join(out_dir, "strength.npy"), (inten[sel] / 65535.0).reshape(-1, 1).astype(np.float32))
    if rgb is not None:
        np.save(os.path.join(out_dir, "color.npy"), rgb[sel].astype(np.float32))
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    # editable copy with labels as an extra dimension
    sub = laspy.LasData(copy.deepcopy(las.header))   # own copy: never change the source header
    sub.points = las.points[sel].copy()
    sub.add_extra_dim(laspy.ExtraBytesParams(name="hydro_label", type=np.int16))
    sub.hydro_label = seg.astype(np.int16)
    sub.write(os.path.join(out_dir, "labels_for_editing.laz"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--laz", required=True)
    ap.add_argument("--scheme", required=True, choices=["ahn4", "asprs_3dep"])
    ap.add_argument("--osm", required=True)
    ap.add_argument("--region", required=True, help="region name; whole regions go to one split")
    ap.add_argument("--split", required=True, choices=["train", "val", "test"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--min-points", type=int, default=None, help="override patches.min_points")
    ap.add_argument("--min-spacing", type=float, default=None,
                    help="skip a crossing closer than this (m) to one already used (default patches.min_spacing_m or 50)")
    a = ap.parse_args(argv)

    cfg = config.load(a.config)
    idx = config.class_index(cfg)
    cmap = config.source_map(cfg, a.scheme)
    half = cfg["patches"]["size_m"] / 2
    root = a.out_root or cfg["paths"]["patches"]

    las, xyz, cls, inten, rgb, crs = read_laz(a.laz)
    lut = np.full(256, idx["other"], dtype=np.int32)
    for code, tid in cmap.items():
        lut[code] = tid
    seg_all = lut[np.clip(cls, 0, 255)]
    unknown = sorted(set(np.unique(cls).tolist()) - set(cmap))
    if unknown:
        print(f"WARNING: LAS classes {unknown} not in class_maps.{a.scheme} -> mapped to 'other'. Check inspect_classes output.")

    osm = load_osm(a.osm)
    xmin, ymin = xyz[:, 0].min(), xyz[:, 1].min()
    xmax, ymax = xyz[:, 0].max(), xyz[:, 1].max()
    made = 0
    spacing = a.min_spacing if a.min_spacing is not None else float(cfg["patches"].get("min_spacing_m", 50.0))
    used = []                                   # centres of patches already written
    for k, (pt, props) in enumerate(osm["crossing"]):
        cx, cy = pt.x, pt.y
        if any((cx - ux) ** 2 + (cy - uy) ** 2 < spacing ** 2 for ux, uy in used):
            print(f"{a.region}_{os.path.splitext(os.path.basename(a.laz))[0]}_x{k:04d}: skipped - within {spacing:.0f} m of a patch already made (near-duplicate)")
            continue
        if not (xmin + half <= cx <= xmax - half and ymin + half <= cy <= ymax - half):
            continue
        sel = np.nonzero((np.abs(xyz[:, 0] - cx) <= half) & (np.abs(xyz[:, 1] - cy) <= half))[0]
        if len(sel) < (a.min_points or cfg["patches"]["min_points"]):
            continue
        cz = float(np.median(xyz[sel, 2]))
        origin = np.array([cx, cy, cz], dtype=np.float64)
        seg = seg_all[sel].copy()
        local = xyz[sel] - origin
        n_c, n_e, wstats = weak_labels(local, seg, origin, k, osm, half, idx, cfg.get("weak_labels"))
        tile = os.path.splitext(os.path.basename(a.laz))[0]
        cid = f"{a.region}_{tile}_x{k:04d}"
        meta = {"crossing_id": cid, "region": a.region, "split": a.split, "source": os.path.basename(a.laz),
                "crs": crs, "origin": origin.tolist(), "size_m": 2 * half, "osm": props,
                "classes": cfg["classes"], "weak_label_points": {"culvert_opening": int(n_c), "embankment": int(n_e)},
                "weak_label_stats": wstats, "weak_label_rules": cfg.get("weak_labels"),
                "label_status": "weak - needs manual check"}
        write_patch(os.path.join(root, a.split, cid), las, sel, xyz, seg, inten, rgb, origin, meta)
        made += 1
        used.append((cx, cy))
        print(f"{cid}: {len(sel):,} pts, culvert pts {n_c:,}, embankment pts {n_e:,} | "
              f"road {wstats['road_above_field_m']} m above field, ditch {wstats['ditch_below_field_m']} m below field")
    print(f"done: {made} patches -> {os.path.join(root, a.split)}")


if __name__ == "__main__":
    main()
