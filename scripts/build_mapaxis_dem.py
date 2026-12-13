"""Build the recommended map-axis DEM (culvert on the map line + short links to the ditch bottom; channel under each bridge deck).

Mirrors RQ2_DIR into OUT_DIR with symlinks, replacing only dem_cond.tif, so run_rq3.py can use --rq2 OUT_DIR.
Usage: python scripts/build_mapaxis_dem.py [RQ2_DIR] [PATCH_META_DIR] [OUT_DIR]
"""
import sys, os, glob, json, shutil
import numpy as np, pandas as pd, rasterio, shapely
from shapely.geometry import shape, LineString
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from hydrotwin import config
from hydrotwin.terrain import hydro

RQ2 = sys.argv[1] if len(sys.argv) > 1 else "rq2"
OUT = sys.argv[3] if len(sys.argv) > 3 else "rq2_axis"
META = sys.argv[2] if len(sys.argv) > 2 else "patch_meta"
cfg = config.load(); prm = {**hydro.DEFAULTS, **(cfg.get("phase2") or {})}; PASS = float(cfg["tolerances"]["extra_head_pass_m"])

def axis_connect_dem(grid, base, culverts, bridges):
    dem = base.copy()
    for c in culverts:
        g, inv = c["g"], c["inv"]
        ends = [np.array(g.coords[0]), np.array(g.coords[-1])]
        d = (ends[1] - ends[0]) / np.linalg.norm(ends[1] - ends[0])
        sn = []
        for e, sgn in ((ends[0], -1), (ends[1], 1)):
            rc = hydro.snap_low(grid, base, *(e + sgn * d * 1.0), prm["align_radius_m"])
            sn.append(np.array(grid.xy(rc)) if rc else e)
        za = min(inv[0], base[grid.cell(*sn[0])]) if grid.cell(*sn[0]) else inv[0]
        zb = min(inv[1], base[grid.cell(*sn[1])]) if grid.cell(*sn[1]) else inv[1]
        dem = hydro.burn_segment(grid, dem, ends[0], ends[1], za, zb, prm["burn_halfwidth_m"], extend=prm["burn_extend_m"])
        for e, s, z in ((ends[0], sn[0], za), (ends[1], sn[1], zb)):
            if np.linalg.norm(s - e) > 0.25:
                dem = hydro.burn_segment(grid, dem, e, s, z, z, prm["burn_halfwidth_m"])
    for b in bridges:
        g, hw = b["g"], b["half_w"]
        mid = np.array(g.interpolate(0.5, normalized=True).coords[0]); p0, p1 = np.array(g.coords[0]), np.array(g.coords[-1])
        u = (p1 - p0) / np.linalg.norm(p1 - p0); perp = np.array([-u[1], u[0]])
        c0 = hydro.snap_low(grid, base, *(mid - perp * (hw + 1.0)), prm["align_radius_m"]); c1 = hydro.snap_low(grid, base, *(mid + perp * (hw + 1.0)), prm["align_radius_m"])
        if c0 and c1 and c0 != c1:
            dem = hydro.burn_segment(grid, dem, grid.xy(c0), grid.xy(c1), base[c0], base[c1], prm["bridge_channel_halfwidth_m"])
    return dem

n = 0; rows = []
for pdir in sorted(glob.glob(f"{RQ2}/*/*")):
    if not os.path.exists(f"{pdir}/dem_bridge.tif"): continue
    split, patch = pdir.split("/")[-2:]
    od = f"{OUT}/{split}/{patch}"; os.makedirs(od, exist_ok=True)
    for f in os.listdir(pdir):                      # everything identical except dem_cond.tif
        if f != "dem_cond.tif" and not os.path.exists(f"{od}/{f}"):
            os.symlink(f"{pdir}/{f}", f"{od}/{f}")
    meta = json.load(open(f"{META}/{split}/{patch}/meta.json"))
    grid = hydro.Grid(np.array(meta["origin"]), float(meta["size_m"]), prm["dem_res_m"])
    with rasterio.open(f"{pdir}/dem_bridge.tif") as r:
        base = r.read(1).astype(float); prof = r.profile; nod = r.nodata
    if nod is not None: base[base == nod] = np.nan
    feats = json.load(open(f"{pdir}/structures.geojson"))["features"]
    cul = [{"g": shape(f["geometry"]), "inv": [f["properties"]["invert_a_z"], f["properties"]["invert_b_z"]]} for f in feats
           if f["properties"]["kind"] == "culvert" and f["properties"]["invert_a_z"] is not None and f["properties"]["invert_b_z"] is not None]
    bri = [{"g": shape(f["geometry"]), "half_w": f["properties"].get("half_width_m", 4.0)} for f in feats if f["properties"]["kind"] == "bridge"]
    dem = axis_connect_dem(grid, base, cul, bri)
    out = np.where(np.isnan(dem), nod if nod is not None else -9999.0, dem).astype(prof["dtype"])
    with rasterio.open(f"{od}/dem_cond.tif", "w", **prof) as w:
        w.write(out, 1)
    for t in json.load(open(f"{pdir}/connectivity.json")):
        a, b = grid.cell(*t["a_xy"]), grid.cell(*t["b_xy"])
        rows.append({"structure": t["structure"], "pass": hydro.barrier(dem, a, b) <= PASS})
    n += 1
P = pd.DataFrame(rows)
print(n, "patches written to", OUT)
print("map-axis DEM pass rate (%):", (P.groupby("structure")["pass"].mean() * 100).round(1).to_dict())
