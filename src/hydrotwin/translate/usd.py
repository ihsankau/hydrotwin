"""
OpenUSD export (Omniverse / any USD runtime).

Route A (naive)       : one merged Mesh, absolute UTM coordinates in float3 points, no attributes,
                        no CRS or datum declared.
Route C (hydro-aware) : /World Xform carries the UTM origin as a double-precision translate;
                        points are local float3; each structure is its own Mesh prim with custom
                        attributes; CRS and vertical datum declared in layer metadata.
USD has no geospatial CRS of its own, so route C keeps heights orthometric and says so.
"""
import os

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, Vt

VERSION = "hydrotwin-translator 0.1"


def _mesh(stage, path, pts, tris):
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(pts, dtype=np.float32)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(tris), 3, dtype=np.int32)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(tris, dtype=np.int32).reshape(-1)))
    return m


def export(terrain, structures, route, out_path, source_crs):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    stage = Usd.Stage.CreateNew(out_path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    tv, tt = terrain["vertices"], terrain["triangles"]
    if route == "A_naive":
        world = UsdGeom.Xform.Define(stage, "/World")
        verts, tris, off = [tv], [tt], len(tv)
        for s in structures:
            verts.append(s["corners"])
            tris.append(s["triangles"] + off)
            off += len(s["corners"])
        _mesh(stage, "/World/scene", np.vstack(verts), np.vstack(tris))
    elif route == "C_hydro_aware":
        origin = np.array([np.mean(tv[:, 0]), np.mean(tv[:, 1]), 0.0])
        world = UsdGeom.Xform.Define(stage, "/World")
        world.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*origin.tolist()))
        stage.SetMetadata("customLayerData", {
            "hydrotwin:generator": VERSION, "hydrotwin:source_crs": source_crs,
            "hydrotwin:height_datum": "orthometric (as in source)",
            "hydrotwin:origin_note": "/World translate holds the projected-CRS origin in double precision"})
        _mesh(stage, "/World/terrain", tv - origin, tt)
        for s in structures:
            m = _mesh(stage, f"/World/structures/{s['id']}", s["corners"] - origin, s["triangles"])
            p = m.GetPrim()
            p.CreateAttribute("hydro:struct_id", Sdf.ValueTypeNames.String).Set(s["id"])
            p.CreateAttribute("hydro:struct_type", Sdf.ValueTypeNames.String).Set(s["type"])
            for k in ("invert_m", "width_m", "height_m"):
                p.CreateAttribute(f"hydro:{k}", Sdf.ValueTypeNames.Double).Set(float(s["attrs"][k]))
            p.CreateAttribute("hydro:height_datum", Sdf.ValueTypeNames.String).Set(s["attrs"]["height_datum"])
    else:
        raise ValueError(route)
    stage.SetDefaultPrim(world.GetPrim())
    stage.GetRootLayer().Save()
    return out_path
