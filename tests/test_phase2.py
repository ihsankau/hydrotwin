"""Phase 2 on synthetic patches: a culvert under a raised road, and a bridge over a channel."""
import json
import os

import laspy
import numpy as np

from hydrotwin import config
from hydrotwin.data import make_patches
from hydrotwin.terrain import hydro

import test_patches as tp

X0, Y0 = tp.X0, tp.Y0


def _run(tmp, laz, osm, region):
    out = os.path.join(tmp, "patches")
    make_patches.main(["--laz", laz, "--osm", osm, "--scheme", "asprs_3dep", "--region", region,
                       "--split", "train", "--out-root", out, "--min-points", "1000"])
    pdir = os.path.join(out, "train", sorted(os.listdir(os.path.join(out, "train")))[0])
    cfg = config.load()
    res = hydro.process_patch(hydro.load_patch(pdir, cfg), hydro.load_osm(osm), cfg,
                              out_dir=os.path.join(tmp, "phase2"))
    return res


def test_culvert_conditioning(tmp_path):
    laz, osm = tp._scene(str(tmp_path))                 # road +0.6 m over a ditch at -1.2 m, culvert under it
    res = _run(str(tmp_path), laz, osm, "polder")
    rows = [r for r in res["rows"] if r["structure"] == "culvert"]
    assert len(rows) == 1
    r = rows[0]
    assert r["barrier_raw_m"] > 1.0 and not r["pass_raw"]        # road is a dam in the raw DEM
    assert r["pass_cond"] and r["barrier_cond_m"] < 0.1           # burned culvert lets water through
    assert r["test_in_water"] and r["cond_result"] == "pass"
    assert r["dam_raw_dist_m"] <= 6.0                             # the raw dam is the road over the culvert
    assert r["pond_raw_m3"] > 10 * max(r["pond_cond_m3"], 1.0)    # spurious ponding disappears
    cul = [f for f in res["structures"] if f["properties"]["kind"] == "culvert"][0]["properties"]
    assert abs(cul["invert_a_z"] + 1.2) < 0.1 and abs(cul["invert_b_z"] + 1.2) < 0.1
    assert cul["has_fill"]
    for k in ("raw", "bridge", "cond"):
        assert os.path.exists(os.path.join(str(tmp_path), "phase2", f"dem_{k}.tif"))


def _bridge_scene(tmp):
    rng = np.random.default_rng(2)
    n = 1_200_000
    x, y = rng.uniform(-150, 150, n), rng.uniform(-150, 150, n)
    z, cls = np.zeros(n), np.full(n, 2)
    chan = np.abs(x) <= 2.5
    z[chan], cls[chan] = -1.0, 9
    road = np.abs(y) <= 4
    z[road & ~chan] = 0.3
    deck = road & (np.abs(x) <= 3.5)
    z[deck], cls[deck] = 1.8, 17                         # deck: nothing visible underneath
    z += rng.normal(0, 0.02, n)
    h = laspy.LasHeader(point_format=6, version="1.4"); h.scales = [0.001] * 3; h.offsets = [X0, Y0, 0]
    las = laspy.LasData(h); las.x, las.y, las.z = x + X0, y + Y0, z; las.classification = cls
    laz = os.path.join(tmp, "BRIDGE_01.LAZ"); las.write(laz)
    feats = [
        {"type": "Feature", "geometry": {"type": "Point", "coordinates": [X0, Y0]}, "properties": {"kind": "crossing"}},
        {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[X0 - 6, Y0], [X0 + 6, Y0]]},
         "properties": {"kind": "bridge"}},
        {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[X0 - 200, Y0], [X0 + 200, Y0]]},
         "properties": {"kind": "road"}},
    ]
    osm = os.path.join(tmp, "osm_BRIDGE_01.geojson")
    json.dump({"type": "FeatureCollection", "features": feats}, open(osm, "w"))
    return laz, osm


def test_bridge_correction(tmp_path):
    laz, osm = _bridge_scene(str(tmp_path))
    res = _run(str(tmp_path), laz, osm, "river")
    rows = [r for r in res["rows"] if r["structure"] == "bridge"]
    assert len(rows) == 1
    r = rows[0]
    assert not r["pass_raw"] and r["barrier_raw_m"] > 1.2        # deck blocks; water would have to rise to the road (+0.3) to cross
    assert r["pass_bridge"] and r["pass_cond"]                    # deck removed -> channel open
    deck = [f for f in res["structures"] if f["properties"]["kind"] == "bridge_deck"][0]["properties"]
    assert abs(deck["deck_z"] - 1.8) < 0.1 and abs(deck["clearance_m"] - 2.8) < 0.3


def test_misplaced_osm_culvert(tmp_path):
    """OSM culvert line drawn 3 m beside the real ditch: the OSM-only channel misses the ditch,
    the LiDAR-aligned channel finds it."""
    laz, osm = tp._scene(str(tmp_path))
    fc = json.load(open(osm))
    for f in fc["features"]:
        if f["properties"]["kind"] == "culvert":
            f["geometry"]["coordinates"] = [[X0 + 3.0, Y0 - 8], [X0 + 3.0, Y0 + 8]]
    json.dump(fc, open(osm, "w"))
    res = _run(str(tmp_path), laz, osm, "offset")
    r = [r for r in res["rows"] if r["structure"] == "culvert"][0]
    assert not r["pass_cond_osm"]          # channel cut next to the ditch: still a dam
    assert r["pass_cond"]                  # aligned to the LiDAR ditch: water passes
