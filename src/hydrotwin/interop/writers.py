"""
Automatic translation of one canonical hydro twin scene to five platform formats.

Formats (target platforms):
  glb      glTF 2.0 binary          - web viewers, Unity/Unreal glTF importers
  3dtiles  OGC 3D Tiles 1.1         - CesiumJS, Cesium for Unity/Unreal/Omniverse, ArcGIS
  usd      OpenUSD (.usdc)          - NVIDIA Omniverse, Blender, Apple tools
  fbx      Autodesk FBX (binary)    - Unity, Unreal, game engines   (written by assimp)
  obj      Wavefront OBJ            - lowest common denominator     (written by assimp)

Routes:
  A_naive        one merged mesh, absolute coordinates in float32, no attributes, no CRS or
                 datum declared, orthometric heights used as if ellipsoidal (3D Tiles).
  C_hydro_aware  terrain and each structure kept as separate named objects; local coordinates
                 with the origin kept in double precision; CRS, datum and geoid model declared;
                 attributes written in every channel the format offers (EXT_structural_metadata
                 + node extras for glTF/3D Tiles, typed prim attributes for USD).
  FBX and OBJ are produced from the route's GLB by assimp, i.e. the usual tool-chain step
  (this is 'route B' in the paper: a standard converter applied to our output).
"""
import json
import os
import subprocess
import time

import numpy as np

from hydrotwin.interop import scene as S
from hydrotwin.translate import geo
from hydrotwin.translate.glb import write_glb

VERSION = "hydrotwin-interop 1.0"
ROUTES = ("A_naive", "C_hydro_aware")
FORMATS = ("glb", "3dtiles", "usd", "fbx", "obj")


# ------------------------------------------------------------------ geoid
class Geoid:
    """RD New + NAP  <->  geographic 3D on the ellipsoid, as a 3D platform needs it.

    mode 'official': PROJ, EPSG:7415 -> EPSG:4937 (ETRS89 3D) with the best operation available:
                     RDNAPTRANS(TM) 2018 heights via the NLGEO2018 grid (nl_nsgi_nlgeo2018.tif);
                     horizontal via nl_nsgi_rdtrans2018.tif if installed (1 mm), else the EPSG
                     7-parameter transformation 'Amersfoort to ETRS89 (8)'. Refuses to run without
                     the geoid grid. ETRS89 is used as the realisation on the ellipsoid.
    mode 'table'   : per-patch N from a CSV (patch,N_m); horizontal 1 m Helmert
    mode 'constant': TEST ONLY single N; horizontal 1 m Helmert."""

    def __init__(self, mode="official", constant_n=None, table=None):
        self.mode, self.constant_n, self.table = ("official" if mode == "pyproj" else mode), constant_n, table or {}
        if self.mode == "official":
            from pyproj.transformer import TransformerGroup
            # pin the best AVAILABLE operation; no ballpark fallback (a plain Transformer picks per call)
            self.fwd = TransformerGroup("EPSG:7415", "EPSG:4937", always_xy=True, allow_ballpark=False).transformers[0]
            self.inv = TransformerGroup("EPSG:4937", "EPSG:7415", always_xy=True, allow_ballpark=False).transformers[0]
            if "nlgeo2018" not in self.fwd.definition:
                raise geo.DatumError("NLGEO2018 geoid grid not used by PROJ: install nl_nsgi_nlgeo2018.tif")
            self.operation = self.fwd.description

    def _n_fixed(self, E, patch):
        if self.mode == "constant":
            return np.full(np.shape(np.atleast_1d(E)), float(self.constant_n))
        return np.full(np.shape(np.atleast_1d(E)), float(self.table[patch]))

    def geodetic(self, E, N, H, patch=None):
        """(E, N, H_NAP) -> (lon, lat, h_ellipsoidal)."""
        E, N, H = (np.atleast_1d(np.asarray(a, float)) for a in (E, N, H))
        if self.mode == "official":
            lon, lat, h = (np.asarray(a, float) for a in self.fwd.transform(E, N, H))
            if not np.isfinite(h).all():
                raise geo.DatumError("PROJ returned non-finite heights (outside the NLGEO2018 grid?)")
            return lon, lat, h
        lon, lat = geo.utm_to_lonlat(E, N, S.HORIZONTAL_CRS)
        return np.asarray(lon), np.asarray(lat), H + self._n_fixed(E, patch)

    def rd_nap(self, lon, lat, h, patch=None):
        """(lon, lat, h_ellipsoidal) -> (E, N, H_NAP)."""
        if self.mode == "official":
            return tuple(np.asarray(a, float) for a in self.inv.transform(lon, lat, h))
        E, N = geo.lonlat_to_utm(lon, lat, S.HORIZONTAL_CRS)
        E, N = np.asarray(E), np.asarray(N)
        return E, N, np.asarray(h) - self._n_fixed(E, patch)

    def n(self, E, N, patch=None):
        return self.geodetic(E, N, np.zeros(np.shape(np.atleast_1d(E))), patch)[2]

    def describe(self):
        return {"geoid_mode": self.mode, "geoid_model": "NLGEO2018",
                "operation": getattr(self, "operation", "1 m Helmert + fixed N"),
                "test_only_constant_n_m": self.constant_n if self.mode == "constant" else None}


# ------------------------------------------------------------------ helpers
def z_up_to_gltf(P):          # (E, N, H) or (x, y, z) Z-up -> glTF Y-up
    return np.stack([P[:, 0], P[:, 2], -P[:, 1]], axis=1)


def rd_to_ecef(P, geoid, patch, naive=False):
    lon, lat, h = geoid.geodetic(P[:, 0], P[:, 1], P[:, 2], patch)
    if naive:
        h = P[:, 2]                      # NAP height written as if it were ellipsoidal
    return geo.geodetic_to_ecef(lon, lat, h)


def merged(sc):
    Vs, Fs, off = [sc["terrain"]["V"]], [sc["terrain"]["F"]], len(sc["terrain"]["V"])
    for s in sc["structures"]:
        Vs.append(s["V"])
        Fs.append(s["F"] + off)
        off += len(s["V"])
    return np.vstack(Vs), np.vstack(Fs)


def _extras(a):
    return {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in a.items()}


def _table(sc):
    props = {k: ("STRING", [s["attrs"][k] for s in sc["structures"]]) for k in S.STR_ATTRS}
    props.update({k: ("FLOAT64", [s["attrs"][k] for s in sc["structures"]]) for k in S.NUM_ATTRS})
    return {"class_name": "hydraulic_structure", "properties": props}


def _structure_meshes(sc, to_local):
    out = []
    for k, s in enumerate(sc["structures"]):
        out.append({"name": s["id"], "positions": z_up_to_gltf(to_local(s["V"])).astype(np.float32),
                    "indices": s["F"], "feature_ids": np.full(len(s["V"]), k), "extras": _extras(s["attrs"])})
    return out


def _bbox_box(P):
    lo, hi = P.min(0), P.max(0)
    c, h = (lo + hi) / 2, np.maximum((hi - lo) / 2, 0.01)
    return [*map(float, c), float(h[0]), 0, 0, 0, float(h[1]), 0, 0, 0, float(h[2])]


# ------------------------------------------------------------------ glTF (standalone)
def write_glb_route(sc, route, path):
    if route == "A_naive":
        V, F = merged(sc)
        write_glb(path, [{"name": "mesh", "positions": z_up_to_gltf(V).astype(np.float32), "indices": F}])
    else:
        o = sc["origin"]
        loc = lambda P: P - o
        meshes = [{"name": "terrain", "positions": z_up_to_gltf(loc(sc["terrain"]["V"])).astype(np.float32),
                   "indices": sc["terrain"]["F"]}] + _structure_meshes(sc, loc)
        write_glb(path, meshes, metadata=_table(sc) if sc["structures"] else None,
                  extras={"generator": VERSION, "source_crs": S.SOURCE_CRS, "height_datum": S.HEIGHT_DATUM,
                          "origin_E": float(o[0]), "origin_N": float(o[1]), "origin_H": float(o[2]),
                          "axes": "glTF Y-up; x = East, y = Up, -z = North, metres from origin"})
    return [path]


# ------------------------------------------------------------------ 3D Tiles 1.1
def write_3dtiles_route(sc, route, out_dir, geoid):
    os.makedirs(out_dir, exist_ok=True)
    if route == "A_naive":
        V, F = merged(sc)
        ecef = rd_to_ecef(V, geoid, sc["patch"], naive=True)   # NAP height used as ellipsoidal: datum error
        write_glb(os.path.join(out_dir, "scene.glb"),
                  [{"name": "mesh", "positions": z_up_to_gltf(ecef).astype(np.float32), "indices": F}])
        ts = {"asset": {"version": "1.1"}, "geometricError": 100.0,
              "root": {"boundingVolume": {"box": _bbox_box(ecef)}, "geometricError": 0.0, "refine": "ADD",
                       "content": {"uri": "scene.glb"}}}
    else:
        o = sc["origin"]
        lon0, lat0, h0 = geoid.geodetic(o[0], o[1], 0.0, sc["patch"])
        M = geo.enu_frame(float(lon0[0]), float(lat0[0]), float(h0[0]))   # origin: NAP 0 m at patch centre
        Minv = np.linalg.inv(M)

        def loc(P):
            ecef = rd_to_ecef(P, geoid, sc["patch"])
            return (np.c_[ecef, np.ones(len(ecef))] @ Minv.T)[:, :3]

        Lt = loc(sc["terrain"]["V"])
        write_glb(os.path.join(out_dir, "terrain.glb"),
                  [{"name": "terrain", "positions": z_up_to_gltf(Lt).astype(np.float32), "indices": sc["terrain"]["F"]}])
        contents, allL = [{"uri": "terrain.glb"}], [Lt]
        if sc["structures"]:
            sm = _structure_meshes(sc, loc)
            write_glb(os.path.join(out_dir, "structures.glb"), sm, metadata=_table(sc))
            contents.append({"uri": "structures.glb"})
            allL += [loc(s["V"]) for s in sc["structures"]]
        g = geoid.describe()
        ts = {"asset": {"version": "1.1", "generator": VERSION},
              "schema": {"id": "hydrotwin_tileset", "classes": {"twin": {"properties": {
                  "source_crs": {"type": "STRING"}, "height_datum": {"type": "STRING"},
                  "geoid_model": {"type": "STRING"}, "geoid_mode": {"type": "STRING"},
                  "patch": {"type": "STRING"}}}}},
              "metadata": {"class": "twin", "properties": {
                  "source_crs": S.SOURCE_CRS,
                  "height_datum": ("ellipsoidal ETRS89 (EPSG:4937) = NAP + NLGEO2018 (RDNAPTRANS 2018)"
                                   if geoid.mode == "official" else "ellipsoidal = NAP + fixed geoid height (TEST)"),
                  "geoid_model": g["geoid_model"], "geoid_mode": g["geoid_mode"], "patch": sc["patch"]}},
              "geometricError": 100.0,
              "root": {"transform": M.T.reshape(-1).tolist(), "boundingVolume": {"box": _bbox_box(np.vstack(allL))},
                       "geometricError": 0.0, "refine": "ADD", "contents": contents}}
        if g["test_only_constant_n_m"] is not None:
            ts["asset"]["extras"] = {"WARNING": f"TEST ONLY: constant geoid height {g['test_only_constant_n_m']} m"}
    p = os.path.join(out_dir, "tileset.json")
    json.dump(ts, open(p, "w"), indent=1)
    return [p] + [os.path.join(out_dir, f) for f in os.listdir(out_dir) if f.endswith(".glb")]


# ------------------------------------------------------------------ OpenUSD
def write_usd_route(sc, route, path):
    from pxr import Gf, Sdf, Usd, UsdGeom, Vt
    if os.path.exists(path):
        os.remove(path)
    st = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    world = UsdGeom.Xform.Define(st, "/World")

    def mesh(p, V, F):
        m = UsdGeom.Mesh.Define(st, p)
        pts = np.ascontiguousarray(V, dtype=np.float32)
        m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts))
        m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(F), 3, dtype=np.int32)))
        m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(F, dtype=np.int32).reshape(-1)))
        m.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, pts.min(0))), Gf.Vec3f(*map(float, pts.max(0)))]))
        m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        return m

    if route == "A_naive":
        V, F = merged(sc)
        mesh("/World/mesh", V, F)
    else:
        o = sc["origin"]
        world.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*map(float, o)))
        st.SetMetadata("customLayerData", {"hydrotwin:generator": VERSION, "hydrotwin:source_crs": S.SOURCE_CRS,
                                           "hydrotwin:height_datum": S.HEIGHT_DATUM,
                                           "hydrotwin:origin": "/World translate (double) = RD origin"})
        mesh("/World/terrain", sc["terrain"]["V"] - o, sc["terrain"]["F"])
        UsdGeom.Scope.Define(st, "/World/structures")
        for s in sc["structures"]:
            pr = mesh(f"/World/structures/{s['id']}", s["V"] - o, s["F"]).GetPrim()
            for k in S.STR_ATTRS:
                pr.CreateAttribute(f"hydro:{k}", Sdf.ValueTypeNames.String).Set(str(s["attrs"][k]))
            for k in S.NUM_ATTRS:
                v = s["attrs"][k]
                if np.isfinite(v):
                    pr.CreateAttribute(f"hydro:{k}", Sdf.ValueTypeNames.Double).Set(float(v))
    st.SetDefaultPrim(world.GetPrim())
    st.GetRootLayer().Save()
    return [path]


# ------------------------------------------------------------------ FBX / OBJ through assimp
def assimp_convert(src_glb, dst, fmt):
    for f in (dst, dst.replace(".obj", ".mtl")):
        if os.path.exists(f):
            os.remove(f)
    r = subprocess.run(["assimp", "export", src_glb, dst, "-f" + fmt], capture_output=True, text=True, timeout=300)
    if r.returncode != 0 or not os.path.exists(dst):
        raise RuntimeError(f"assimp {fmt} failed: {r.stdout[-300:]} {r.stderr[-300:]}")
    out = [dst] + ([dst[:-4] + ".mtl"] if dst.endswith(".obj") and os.path.exists(dst[:-4] + ".mtl") else [])
    return out


def write_sidecar(sc, path):
    """Route C only: what FBX/OBJ cannot hold (CRS, origin, datum, attributes), keyed by object name."""
    o = sc["origin"]
    json.dump({"generator": VERSION, "source_crs": S.SOURCE_CRS, "height_datum": S.HEIGHT_DATUM,
               "origin_E": float(o[0]), "origin_N": float(o[1]), "origin_H": float(o[2]),
               "axes": "glTF Y-up as written by assimp; x = East, y = Up, -z = North",
               "structures": {s["id"]: _extras(s["attrs"]) for s in sc["structures"]}},
              open(path, "w"), indent=1)
    return path


# ------------------------------------------------------------------ all
def export_all(sc, out_dir, geoid):
    """Returns {(route, fmt): {"path": main file, "files": [...], "write_s": seconds}}."""
    res = {}
    for route in ROUTES:
        d = os.path.join(out_dir, route)
        os.makedirs(d, exist_ok=True)
        jobs = [("glb", lambda: write_glb_route(sc, route, os.path.join(d, "twin.glb"))),
                ("3dtiles", lambda: write_3dtiles_route(sc, route, os.path.join(d, "3dtiles"), geoid)),
                ("usd", lambda: write_usd_route(sc, route, os.path.join(d, "twin.usdc"))),
                ("fbx", lambda: assimp_convert(os.path.join(d, "twin.glb"), os.path.join(d, "twin.fbx"), "fbx")),
                ("obj", lambda: assimp_convert(os.path.join(d, "twin.glb"), os.path.join(d, "twin.obj"), "obj"))]
        if route == "C_hydro_aware":
            write_sidecar(sc, os.path.join(d, "twin.hydro.json"))
        for fmt, fn in jobs:
            t = time.perf_counter()
            files = fn()
            res[(route, fmt)] = {"path": files[0], "files": files, "write_s": time.perf_counter() - t}
    return res
