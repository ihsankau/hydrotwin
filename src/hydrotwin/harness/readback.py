"""
File-level read-back: interpret exported files the way a platform would, and return
everything in the source frame (UTM E, N, orthometric H) for comparison.

Phase 1 (this file): our own reader, following the 3D Tiles / glTF / USD specifications.
Phase 2/3: the same comparison fed by real platform loaders (CesiumJS, loaders.gl I3S,
Cesium for Unity / Unreal scripts, usd-core in Omniverse).
"""
import json
import os

import numpy as np

from hydrotwin.translate import geo
from hydrotwin.translate.glb import read_glb


def read_3dtiles(tileset_path, horizontal_crs, geoid):
    """Returns list of contents: {uri, meshes:[{name, utm (N,3), indices, feature_ids}], table}."""
    ts = json.load(open(tileset_path))
    root = ts["root"]
    M = np.array(root["transform"], dtype=np.float64).reshape(4, 4).T if "transform" in root else np.eye(4)
    contents = root.get("contents") or ([root["content"]] if "content" in root else [])
    out = []
    for c in contents:
        _, meshes, table = read_glb(os.path.join(os.path.dirname(tileset_path), c["uri"]))
        for m in meshes:
            g = m["positions"].astype(np.float64)                    # float32 as stored -> float64 for maths
            tile = np.stack([g[:, 0], -g[:, 2], g[:, 1]], axis=1)     # glTF Y-up -> tile Z-up
            ecef = (np.c_[tile, np.ones(len(tile))] @ M.T)[:, :3]
            lon, lat, h = geo.ecef_to_geodetic(ecef)
            E, N = geo.lonlat_to_utm(lon, lat, horizontal_crs)
            E, N = np.asarray(E), np.asarray(N)
            H = h - geoid.undulation(E, N)                           # viewer heights are ellipsoidal
            m["utm"] = np.stack([E, N, H], axis=1)
        out.append({"uri": c["uri"], "meshes": meshes, "table": table})
    return {"tileset": ts, "contents": out}


def read_usd(path):
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(path)
    meshes = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        pts = np.array(mesh.GetPointsAttr().Get(), dtype=np.float32).astype(np.float64)
        Mw = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=np.float64)
        world = (np.c_[pts, np.ones(len(pts))] @ Mw)[:, :3]           # USD uses row vectors
        idx = np.array(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64).reshape(-1, 3)
        attrs = {}
        for a in prim.GetAttributes():
            if a.GetName().startswith("hydro:"):
                attrs[a.GetName()[6:]] = a.Get()
        meshes.append({"path": str(prim.GetPath()), "utm": world, "indices": idx, "attrs": attrs})
    layer = dict(stage.GetMetadata("customLayerData") or {})
    return {"meshes": meshes, "layer_data": layer,
            "up_axis": UsdGeom.GetStageUpAxis(stage), "meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage)}


# --------------------------------------------------------------- normalise to a common structure
def split_known_layout(points, key):
    """Route A merges everything; the experiment key (not platform data) tells where each part sits."""
    n_t = key["n_terrain"]
    terrain = points[:n_t]
    structs, off = {}, n_t
    for sid, n in key["structures"]:
        structs[sid] = {"corners": points[off:off + n], "attrs": None}
        off += n
    return terrain, structs


def normalise_3dtiles(rb, key):
    cs = rb["contents"]
    if len(cs) == 1:                                   # merged (route A)
        return split_known_layout(cs[0]["meshes"][0]["utm"], key)
    terrain = cs[0]["meshes"][0]["utm"]
    sm, table = cs[1]["meshes"][0], cs[1]["table"]
    structs = {}
    for k in np.unique(sm["feature_ids"]).astype(int):
        attrs = {name: vals[k] for name, vals in table.items()} if table else None
        sid = attrs["struct_id"] if attrs else key["structures"][k][0]
        structs[sid] = {"corners": sm["utm"][sm["feature_ids"] == k], "attrs": attrs}
    return terrain, structs


def normalise_usd(rb, key):
    ms = rb["meshes"]
    if len(ms) == 1:
        return split_known_layout(ms[0]["utm"], key)
    terrain = next(m for m in ms if m["path"].endswith("/terrain"))["utm"]
    structs = {}
    for m in ms:
        if "/structures/" in m["path"]:
            sid = m["attrs"].get("struct_id") or m["path"].rsplit("/", 1)[1]
            structs[sid] = {"corners": m["utm"], "attrs": m["attrs"] or None}
    return terrain, structs
