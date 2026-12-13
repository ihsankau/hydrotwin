"""Compare four culvert-burn variants (map burn, aligned, map axis + depth, map axis + ditch links) on all patches.

Rebuilds the published map-burn and aligned DEMs to check reproduction, then runs the connectivity test on every variant.
Usage: python scripts/compare_burn_variants.py [RQ2_DIR] [PATCH_META_DIR]
Writes burn_variants/connectivity_variants.csv and burn_variants/reproduction.csv in the current folder.
"""
import sys, os, glob, json, time
import numpy as np, pandas as pd, rasterio, shapely
from shapely.geometry import shape, LineString
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from hydrotwin import config
from hydrotwin.terrain import hydro

RQ2 = sys.argv[1] if len(sys.argv) > 1 else "rq2"
META = sys.argv[2] if len(sys.argv) > 2 else "patch_meta"
cfg = config.load()
prm = {**hydro.DEFAULTS, **(cfg.get("phase2") or {})}
PASS = float(cfg["tolerances"]["extra_head_pass_m"])
print("settings:", {k: prm[k] for k in ("burn_halfwidth_m", "burn_extend_m", "align_radius_m", "bridge_channel_halfwidth_m")}, "pass <=", PASS)

def read(p):
    with rasterio.open(p) as r:
        z = r.read(1).astype(float); nod = r.nodata
    if nod is not None: z[z == nod] = np.nan
    return z

def burn_culverts(grid, base, culverts, mode):
    dem = base.copy()
    for c in culverts:
        g, inv = c["g"], c["inv"]
        ends = [np.array(g.coords[0]), np.array(g.coords[-1])]
        d = (ends[1] - ends[0]) / np.linalg.norm(ends[1] - ends[0])
        snapped = []
        for e, sgn in ((ends[0], -1), (ends[1], 1)):
            rc = hydro.snap_low(grid, base, *(e + sgn * d * 1.0), prm["align_radius_m"])
            snapped.append(np.array(grid.xy(rc)) if rc else e)
        za = min(inv[0], base[grid.cell(*snapped[0])]) if grid.cell(*snapped[0]) else inv[0]
        zb = min(inv[1], base[grid.cell(*snapped[1])]) if grid.cell(*snapped[1]) else inv[1]
        if mode == "osm":           # as published: map line, estimated inverts, never raise
            ext = LineString([ends[0] - d * prm["burn_extend_m"], ends[1] + d * prm["burn_extend_m"]])
            cells = shapely.points(np.c_[grid.X.ravel(), grid.Y.ravel()])
            hit = (shapely.distance(ext, cells) <= prm["burn_halfwidth_m"]).reshape(grid.n, grid.n)
            t = ((grid.X - ends[0][0]) * d[0] + (grid.Y - ends[0][1]) * d[1]) / max(g.length, 1e-6)
            target = inv[0] + np.clip(t, 0, 1) * (inv[1] - inv[0])
            if not np.isnan(target).all():
                dem = np.where(hit, np.minimum(dem, target), dem)
        elif mode == "aligned":     # as published: ditch-to-ditch between snapped ends
            dem = hydro.burn_segment(grid, dem, snapped[0], snapped[1], za, zb, prm["burn_halfwidth_m"], extend=prm["burn_extend_m"])
        elif mode in ("axis_depth", "axis_connect"):   # new: map axis, depth from the ditch
            dem = hydro.burn_segment(grid, dem, ends[0], ends[1], za, zb, prm["burn_halfwidth_m"], extend=prm["burn_extend_m"])
            if mode == "axis_connect":                  # short links from each mouth to the ditch bottom
                for e, s, z in ((ends[0], snapped[0], za), (ends[1], snapped[1], zb)):
                    if np.linalg.norm(s - e) > 0.25:
                        dem = hydro.burn_segment(grid, dem, e, s, z, z, prm["burn_halfwidth_m"])
        c["snapped"], c["z"] = snapped, (za, zb)
    return dem

def burn_bridges(grid, base, dem, bridges):
    for b in bridges:
        g, half_w = b["g"], b["half_w"]
        mid = np.array(g.interpolate(0.5, normalized=True).coords[0])
        p0, p1 = np.array(g.coords[0]), np.array(g.coords[-1]); u = (p1 - p0) / np.linalg.norm(p1 - p0); perp = np.array([-u[1], u[0]])
        c0 = hydro.snap_low(grid, base, *(mid - perp * (half_w + 1.0)), prm["align_radius_m"])
        c1 = hydro.snap_low(grid, base, *(mid + perp * (half_w + 1.0)), prm["align_radius_m"])
        if c0 and c1 and c0 != c1:
            dem = hydro.burn_segment(grid, dem, grid.xy(c0), grid.xy(c1), base[c0], base[c1], prm["bridge_channel_halfwidth_m"])
    return dem

rows, repro = [], []
t0 = time.time()
for pdir in sorted(glob.glob(f"{RQ2}/*/*")):
    if not os.path.exists(f"{pdir}/dem_bridge.tif"): continue
    split, patch = pdir.split("/")[-2:]
    meta = json.load(open(f"{META}/{split}/{patch}/meta.json"))
    grid = hydro.Grid(np.array(meta["origin"]), float(meta["size_m"]), prm["dem_res_m"])
    base = read(f"{pdir}/dem_bridge.tif")
    feats = json.load(open(f"{pdir}/structures.geojson"))["features"]
    culverts = [{"id": f["properties"]["id"], "g": shape(f["geometry"]), "inv": [f["properties"]["invert_a_z"], f["properties"]["invert_b_z"]]}
                for f in feats if f["properties"]["kind"] == "culvert"]
    culverts = [c for c in culverts if c["inv"][0] is not None and c["inv"][1] is not None]
    bridges = [{"id": f["properties"]["id"], "g": shape(f["geometry"]), "half_w": f["properties"].get("half_width_m", 4.0)}
               for f in feats if f["properties"]["kind"] == "bridge"]
    dems = {}
    for mode in ("osm", "aligned", "axis_depth", "axis_connect"):
        d = burn_culverts(grid, base, [dict(c) for c in culverts], mode)
        dems[mode] = d if mode == "osm" else burn_bridges(grid, base, d, bridges)
    repro.append({"patch": patch,
                  "osm_maxdiff": float(np.nanmax(np.abs(dems["osm"] - read(f"{pdir}/dem_cond_osm.tif")))),
                  "aligned_maxdiff": float(np.nanmax(np.abs(dems["aligned"] - read(f"{pdir}/dem_cond.tif"))))})
    for t in json.load(open(f"{pdir}/connectivity.json")):
        a, b = hydro.Grid.cell(grid, *t["a_xy"]), hydro.Grid.cell(grid, *t["b_xy"])
        r = {"patch": patch, "region": meta["region"], "split": split, "structure": t["structure"], "id": t["id"]}
        for mode, d in dems.items():
            if mode == "osm" and t["structure"] == "bridge":
                d = dems["osm"]
            bar = hydro.barrier(d, a, b)
            r[f"barrier_{mode}"] = bar; r[f"pass_{mode}"] = bar <= PASS
        rows.append(r)
R = pd.DataFrame(rows); P = pd.DataFrame(repro)
os.makedirs("burn_variants", exist_ok=True)
R.to_csv("burn_variants/connectivity_variants.csv", index=False); P.to_csv("burn_variants/reproduction.csv", index=False)
print(f"{len(P)} patches, {len(R)} tests, {time.time()-t0:.0f} s")
print("reproduction max |diff| (m): map burn", P.osm_maxdiff.max(), " aligned", P.aligned_maxdiff.max())
print((R.groupby("structure")[["pass_osm", "pass_aligned", "pass_axis_depth", "pass_axis_connect"]].mean() * 100).round(1))
