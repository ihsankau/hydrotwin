"""
3D Tiles 1.1 export for hydro twin content (terrain + hydraulic structures).

Route A (naive)        : absolute ECEF positions in float32, orthometric heights used as if
                         ellipsoidal, terrain and structures merged, no attributes.
Route C (hydro-aware)  : local East-North-Up frame with a float64 tile transform (RTC),
                         orthometric -> ellipsoidal heights through a checked geoid model,
                         structures as separate features with EXT_structural_metadata,
                         source CRS and datum declared in asset.extras.

glTF is Y-up; 3D Tiles rotates glTF content to Z-up: (x, y, z)_gltf -> (x, -z, y)_tile.
So tile-frame coordinates (a, b, c) are stored in glTF as (a, c, -b).
"""
import json
import os

import numpy as np

from hydrotwin.translate import geo
from hydrotwin.translate.glb import write_glb

VERSION = "hydrotwin-translator 0.1"


def _to_gltf_axes(P):
    return np.stack([P[:, 0], P[:, 2], -P[:, 1]], axis=1)


def _box_axis_aligned(P):
    lo, hi = P.min(0), P.max(0)
    c, h = (lo + hi) / 2, np.maximum((hi - lo) / 2, 0.01)
    return [float(c[0]), float(c[1]), float(c[2]), float(h[0]), 0, 0, 0, float(h[1]), 0, 0, 0, float(h[2])]


def _utm_to_ecef(P_utm, horizontal_crs, h_ell):
    lon, lat = geo.utm_to_lonlat(P_utm[:, 0], P_utm[:, 1], horizontal_crs)
    return geo.geodetic_to_ecef(np.asarray(lon), np.asarray(lat), h_ell)


def export(terrain, structures, route, out_dir, horizontal_crs, geoid, source_crs):
    """
    terrain    : dict(vertices (N,3) UTM E,N,H_orthometric float64, triangles (M,3))
    structures : list of dict(id, type, corners (8,3) UTM, triangles (12,3), attrs{...})
    geoid      : GeoidConverter (used by route C; route A ignores the datum on purpose)
    """
    os.makedirs(out_dir, exist_ok=True)
    tv, tt = terrain["vertices"], terrain["triangles"]
    if route == "A_naive":
        verts = [tv] + [s["corners"] for s in structures]
        tris, off = [tt], len(tv)
        for s in structures:
            tris.append(s["triangles"] + off)
            off += len(s["corners"])
        P = np.vstack(verts)
        ecef = _utm_to_ecef(P, horizontal_crs, P[:, 2])          # H used as h: datum error kept on purpose
        write_glb(os.path.join(out_dir, "scene.glb"),
                  [{"name": "scene", "positions": _to_gltf_axes(ecef).astype(np.float32),
                    "indices": np.vstack(tris)}])
        tileset = {"asset": {"version": "1.1"}, "geometricError": 100.0,
                   "root": {"boundingVolume": {"box": _box_axis_aligned(ecef)}, "geometricError": 0.0,
                            "refine": "ADD", "content": {"uri": "scene.glb"}}}
    elif route == "C_hydro_aware":
        E0, N0 = float(np.mean(tv[:, 0])), float(np.mean(tv[:, 1]))
        n0 = float(geoid.undulation(E0, N0)[0])
        lon0, lat0 = geo.utm_to_lonlat(E0, N0, horizontal_crs)
        M = geo.enu_frame(float(lon0), float(lat0), n0)              # ENU origin on the ellipsoid at H=0
        Minv = np.linalg.inv(M)

        def local(P):
            h = P[:, 2] + geoid.undulation(P[:, 0], P[:, 1])          # H_orthometric + N = h_ellipsoidal
            ecef = _utm_to_ecef(P, horizontal_crs, h)
            L = (np.c_[ecef, np.ones(len(ecef))] @ Minv.T)[:, :3]     # float64 until here
            return L

        Lt = local(tv)
        write_glb(os.path.join(out_dir, "terrain.glb"),
                  [{"name": "terrain", "positions": _to_gltf_axes(Lt).astype(np.float32), "indices": tt}])
        sv, st, fid, off = [], [], [], 0
        for k, s in enumerate(structures):
            Ls = local(s["corners"])
            sv.append(Ls)
            st.append(s["triangles"] + off)
            fid.append(np.full(len(Ls), k))
            off += len(Ls)
        props = {
            "struct_id": ("STRING", [s["id"] for s in structures]),
            "struct_type": ("STRING", [s["type"] for s in structures]),
            "invert_m": ("FLOAT64", [s["attrs"]["invert_m"] for s in structures]),
            "width_m": ("FLOAT64", [s["attrs"]["width_m"] for s in structures]),
            "height_m": ("FLOAT64", [s["attrs"]["height_m"] for s in structures]),
            "height_datum": ("STRING", [s["attrs"]["height_datum"] for s in structures]),
        }
        write_glb(os.path.join(out_dir, "structures.glb"),
                  [{"name": "structures", "positions": _to_gltf_axes(np.vstack(sv)).astype(np.float32),
                    "indices": np.vstack(st), "feature_ids": np.concatenate(fid)}],
                  metadata={"class_name": "hydraulic_structure", "properties": props})
        allL = np.vstack([Lt] + sv)
        tileset = {"asset": {"version": "1.1", "extras": {
                       "generator": VERSION, "source_crs": source_crs, "datum": geoid.describe(),
                       "heights_in_tiles": "ellipsoidal WGS84 (EPSG:4979)"}},
                   "geometricError": 100.0,
                   "root": {"transform": M.T.reshape(-1).tolist(),     # column-major, float64 in JSON
                            "boundingVolume": {"box": _box_axis_aligned(allL)}, "geometricError": 0.0,
                            "refine": "ADD",
                            "contents": [{"uri": "terrain.glb"}, {"uri": "structures.glb"}]}}
    else:
        raise ValueError(route)
    with open(os.path.join(out_dir, "tileset.json"), "w") as f:
        json.dump(tileset, f, indent=1)
    return os.path.join(out_dir, "tileset.json")
