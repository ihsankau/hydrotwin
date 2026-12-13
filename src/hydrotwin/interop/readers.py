"""
Read every exported file back the way a receiving platform would, using readers that are
INDEPENDENT of our writers:

  glb      trimesh (geometry, node transforms) + pygltflib (JSON, extras)
           + our EXT_structural_metadata decoder (checked against the spec by the validators)
  3dtiles  tileset.json walked by hand, content GLBs via trimesh; ECEF -> geodetic -> RD with PROJ
  usd      pxr (usd-core, the OpenUSD reference implementation)
  fbx/obj  assimp (C++ Open Asset Import Library; the importer behind many engine pipelines)

Every reader returns the same structure, in the source frame (RD E, N, NAP H):
  {"loaded", "error", "groups": [{"name", "V", "F"}], "attrs": {struct_id: {...}},
   "attr_channel", "georef", "stored_abs_max", "read_s"}
georef: where the receiving platform finds the placement:
  "standard" (3D Tiles root transform), "custom" (USD layer data + double xform),
  "extras" (glTF asset.extras), "sidecar" (outside the file), "implicit" (absolute numbers,
  CRS not declared), "none".
"""
import json
import os
import subprocess
import tempfile
import time

import numpy as np

from hydrotwin.interop import scene as S
from hydrotwin.translate import geo
from hydrotwin.translate.glb import read_glb as decode_glb_metadata


def gltf_to_z_up(P):
    return np.stack([P[:, 0], -P[:, 2], P[:, 1]], axis=1)


def _trimesh_groups(path):
    import trimesh
    sc = trimesh.load(path, force="scene", process=False)
    out = []
    for node in sc.graph.nodes_geometry:
        T, gname = sc.graph[node]
        g = sc.geometry[gname]
        V = trimesh.transform_points(np.asarray(g.vertices, np.float64), T)
        out.append({"name": node, "V": V, "F": np.asarray(g.faces, np.int64)})
    return out


def _gltf_json(path):
    import pygltflib
    g = pygltflib.GLTF2().load(path)
    return json.loads(g.to_json())


def _metadata_attrs(path):
    """struct_id -> attrs from EXT_structural_metadata (+ node extras as a second channel)."""
    gj, meshes, table = decode_glb_metadata(path)
    md, ex = {}, {}
    if table:
        for m in meshes:
            if m["feature_ids"] is None:
                continue
            k = int(np.round(m["feature_ids"][0]))
            row = {n: v[k] for n, v in table.items()}
            md[row.get("struct_id", m["name"])] = row
    for n in gj.get("nodes", []):
        if n.get("extras"):
            ex[n["name"]] = n["extras"]
    return md, ex


def read_glb(path, route):
    gj = _gltf_json(path)
    ax = gj.get("asset", {}).get("extras") or {}
    groups = _trimesh_groups(path)
    stored = max(float(np.abs(g["V"]).max()) for g in groups)
    o = np.array([ax.get("origin_E", 0.0), ax.get("origin_N", 0.0), ax.get("origin_H", 0.0)])
    for g in groups:
        g["V"] = gltf_to_z_up(g["V"]) + o
    md, ex = _metadata_attrs(path)
    attrs, ch = (md, "EXT_structural_metadata") if md else ((ex, "node extras") if ex else ({}, "none"))
    georef = "extras" if "origin_E" in ax else "implicit"
    return {"groups": groups, "attrs": attrs, "attr_channel": ch, "georef": georef, "stored_abs_max": stored}


def read_3dtiles(tileset, route, geoid, patch):
    ts = json.load(open(tileset))
    root = ts["root"]
    M = np.array(root["transform"], np.float64).reshape(4, 4).T if "transform" in root else np.eye(4)
    contents = root.get("contents") or [root["content"]]
    groups, attrs, ch, stored = [], {}, "none", 0.0
    for c in contents:
        p = os.path.join(os.path.dirname(tileset), c["uri"])
        for g in _trimesh_groups(p):
            stored = max(stored, float(np.abs(g["V"]).max()))
            tile = gltf_to_z_up(g["V"])
            ecef = (np.c_[tile, np.ones(len(tile))] @ M.T)[:, :3]
            lon, lat, h = geo.ecef_to_geodetic(ecef)
            E, N, H = geoid.rd_nap(np.asarray(lon), np.asarray(lat), np.asarray(h), patch)   # platform heights are ellipsoidal
            g["V"] = np.c_[E, N, H]
            groups.append(g)
        md, ex = _metadata_attrs(p)
        if md:
            attrs.update(md)
            ch = "EXT_structural_metadata"
    georef = "standard" if "transform" in root or contents else "none"
    return {"groups": groups, "attrs": attrs, "attr_channel": ch, "georef": georef, "stored_abs_max": stored,
            "tileset_metadata": ts.get("metadata", {}).get("properties", {})}


def read_usd(path, route):
    from pxr import Usd, UsdGeom
    st = Usd.Stage.Open(path)
    groups, attrs, stored = [], {}, 0.0
    for prim in st.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        m = UsdGeom.Mesh(prim)
        pts = np.array(m.GetPointsAttr().Get(), np.float64)
        stored = max(stored, float(np.abs(pts).max()))
        W = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), np.float64)
        V = (np.c_[pts, np.ones(len(pts))] @ W)[:, :3]
        cnt = np.array(m.GetFaceVertexCountsAttr().Get())
        idx = np.array(m.GetFaceVertexIndicesAttr().Get(), np.int64)
        F = idx.reshape(-1, 3) if (cnt == 3).all() else np.empty((0, 3), np.int64)
        groups.append({"name": prim.GetName(), "V": V, "F": F})
        a = {at.GetName()[6:]: at.Get() for at in prim.GetAttributes() if at.GetName().startswith("hydro:")}
        if a:
            attrs[a.get("struct_id", prim.GetName())] = a
    layer = dict(st.GetMetadata("customLayerData") or {})
    georef = "custom" if "hydrotwin:source_crs" in layer else "implicit"
    return {"groups": groups, "attrs": attrs, "attr_channel": "USD prim attributes" if attrs else "none",
            "georef": georef, "stored_abs_max": stored}


def read_assimp(path, route, sidecar=None):
    """Geometry: assimp -> binary glTF (exact float32) -> trimesh.
    Names/metadata: assimp -> assjson (its numbers have only 6 significant digits: not used for geometry)."""
    with tempfile.TemporaryDirectory() as td:
        glb, js = os.path.join(td, "x.glb"), os.path.join(td, "x.json")
        for out, f in ((glb, "-fglb2"), (js, "-fassjson")):
            r = subprocess.run(["assimp", "export", path, out, f], capture_output=True, text=True, timeout=300)
            if r.returncode != 0 or not os.path.exists(out):
                raise RuntimeError(r.stdout[-300:] + r.stderr[-300:])
        groups = _trimesh_groups(glb)
        j = json.load(open(js))
    meta = {}

    def walk(n):
        if n.get("metadata"):
            meta[n["name"]] = n["metadata"]
        for c in n.get("children", []):
            walk(c)

    walk(j["rootnode"])
    stored = max(float(np.abs(g["V"]).max()) for g in groups)
    sc = json.load(open(sidecar)) if sidecar and os.path.exists(sidecar) else None
    o = np.array([sc["origin_E"], sc["origin_N"], sc["origin_H"]]) if sc else np.zeros(3)
    for g in groups:
        g["V"] = gltf_to_z_up(g["V"]) + o
    attrs, ch = ({}, "none")
    if meta and any("struct_id" in str(v) for v in meta.values()):
        attrs, ch = meta, "node metadata"
    elif sc:
        attrs, ch = sc["structures"], "sidecar"
    return {"groups": groups, "attrs": attrs, "attr_channel": ch,
            "georef": "sidecar" if sc else "implicit", "stored_abs_max": stored}


def read(route, fmt, path, geoid, patch):
    t = time.perf_counter()
    try:
        if fmt == "glb":
            rb = read_glb(path, route)
        elif fmt == "3dtiles":
            rb = read_3dtiles(path, route, geoid, patch)
        elif fmt == "usd":
            rb = read_usd(path, route)
        else:
            side = os.path.join(os.path.dirname(path), "twin.hydro.json") if route == "C_hydro_aware" else None
            rb = read_assimp(path, route, side)
        rb.update(loaded=True, error="")
    except Exception as e:                       # a platform that cannot open the file
        rb = {"loaded": False, "error": f"{type(e).__name__}: {e}"[:300], "groups": [], "attrs": {},
              "attr_channel": "none", "georef": "none", "stored_abs_max": np.nan}
    rb["read_s"] = time.perf_counter() - t
    return rb
