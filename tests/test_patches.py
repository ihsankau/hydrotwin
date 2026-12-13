"""Synthetic polder crossing: low road embankment (+0.6 m) crossing a ditch (-1.2 m) through a culvert."""
import json
import os

import laspy
import numpy as np

from hydrotwin import config
from hydrotwin.data import make_patches

X0, Y0 = 106500.0, 440500.0


def _scene(tmp, road_h=0.6, ditch_h=-1.2):
    rng = np.random.default_rng(1)
    n = 1_200_000
    x = rng.uniform(-150, 150, n)
    y = rng.uniform(-150, 150, n)
    z = np.zeros(n)
    cls = np.full(n, 2)
    road = np.abs(y) <= 4
    z[road] = road_h
    slope = (np.abs(y) > 4) & (np.abs(y) <= 8)
    z[slope] = road_h * (8 - np.abs(y[slope])) / 4
    ditch = (np.abs(x) <= 1.5) & ~road & ~slope
    z[ditch] = ditch_h
    cls[ditch] = 9
    z += rng.normal(0, 0.02, n)
    h = laspy.LasHeader(point_format=6, version="1.4")
    h.scales = [0.001] * 3
    h.offsets = [X0, Y0, 0]
    las = laspy.LasData(h)
    las.x, las.y, las.z = x + X0, y + Y0, z
    las.classification = cls
    laz = os.path.join(tmp, "TEST_01.LAZ")
    las.write(laz)
    feats = [
        {"type": "Feature", "geometry": {"type": "Point", "coordinates": [X0, Y0]}, "properties": {"kind": "crossing"}},
        {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[X0, Y0 - 8], [X0, Y0 + 8]]},
         "properties": {"kind": "culvert"}},
        {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[X0 - 200, Y0], [X0 + 200, Y0]]},
         "properties": {"kind": "road"}},
        {"type": "Feature", "geometry": {"type": "Point", "coordinates": [X0 + 20, Y0]}, "properties": {"kind": "crossing"}},
    ]
    osm = os.path.join(tmp, "osm_TEST_01.geojson")
    json.dump({"type": "FeatureCollection", "features": feats}, open(osm, "w"))
    return laz, osm


def test_polder_weak_labels(tmp_path):
    laz, osm = _scene(str(tmp_path))
    out = str(tmp_path / "patches")
    make_patches.main(["--laz", laz, "--osm", osm, "--scheme", "asprs_3dep", "--region", "polder",
                       "--split", "train", "--out-root", out, "--min-points", "1000"])
    dirs = sorted(os.listdir(os.path.join(out, "train")))
    assert dirs == ["polder_TEST_01_x0000"], dirs            # 2nd crossing is 20 m away -> skipped as duplicate
    d = os.path.join(out, "train", dirs[0])
    xyz = np.load(os.path.join(d, "coord.npy"))
    seg = np.load(os.path.join(d, "segment.npy"))
    meta = json.load(open(os.path.join(d, "meta.json")))
    idx = config.class_index(config.load())
    st = meta["weak_label_stats"]
    assert abs(st["road_above_field_m"] - 0.6) < 0.05
    assert abs(st["ditch_below_field_m"] - 1.2) < 0.1
    z = xyz[:, 2] + meta["origin"][2]
    culv = seg == idx["culvert_opening"]
    emb = seg == idx["embankment"]
    assert culv.sum() > 50 and np.all(z[culv] < -0.15)        # culvert = ditch at the mouths, never the road
    assert emb.sum() > 1000 and np.all(z[emb] > 0.2)          # embankment = raised road body
    assert not np.any(culv & emb)


def test_flat_peat_polder(tmp_path):
    """Road only 0.1 m above the field, ditch water 0.3 m below: no long 'embankment' along the road,
    but the crossing fill over the culvert and the ditch at the culvert mouths are still labelled."""
    laz, osm = _scene(str(tmp_path), road_h=0.1, ditch_h=-0.3)
    out = str(tmp_path / "patches")
    make_patches.main(["--laz", laz, "--osm", osm, "--scheme", "asprs_3dep", "--region", "peat",
                       "--split", "train", "--out-root", out, "--min-points", "1000"])
    d = os.path.join(out, "train", "peat_TEST_01_x0000")
    xyz = np.load(os.path.join(d, "coord.npy"))
    seg = np.load(os.path.join(d, "segment.npy"))
    meta = json.load(open(os.path.join(d, "meta.json")))
    idx = config.class_index(config.load())
    x = xyz[:, 0] + meta["origin"][0] - X0
    culv, emb = seg == idx["culvert_opening"], seg == idx["embankment"]
    assert culv.sum() > 50
    assert emb.sum() > 50 and np.all(np.abs(x[emb]) <= 3.01)   # only the fill over the culvert, not the whole road
