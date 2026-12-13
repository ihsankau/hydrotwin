"""
Interoperability metrics: read-back twin vs source twin, all in RD E, N and NAP H (metres).

Surfaces are rebuilt the way a receiving platform would derive a terrain for flood or drainage
analysis: if the file still says which object is the terrain, use that object; otherwise the
platform only has geometry, so it takes the top surface of everything (a DSM), bridge decks and
road fills included.
"""
import numpy as np
from scipy import ndimage, sparse
from scipy.interpolate import griddata
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from hydrotwin.harness.compare import spill_elevation
from hydrotwin.interop import scene as S

PASS_M = 0.10          # connectivity pass rule (same as RQ2)
TOL = {"datum_m": 0.05, "shape_m": 0.05, "precision_m": 0.01, "invert_m": 0.05, "attr_abs": 1e-4}


# ------------------------------------------------------------------ rasterising a mesh on the source grid
def _cells(grid):
    n_r, n_c = grid["shape"]
    xs = (np.arange(n_c) + 0.5) * grid["res"]           # local x from the west edge
    ys = -(np.arange(n_r) + 0.5) * grid["res"]          # local y from the north edge (negative)
    return np.meshgrid(xs, ys)


def _components(V, F):
    if len(F) == 0:
        return []
    A = sparse.coo_matrix((np.ones(F.size), (np.repeat(F[:, 0], 3), F.reshape(-1))), shape=(len(V), len(V)))
    A = A + sparse.coo_matrix((np.ones(F.size), (F.reshape(-1), np.repeat(F[:, 0], 3))), shape=(len(V), len(V)))
    _, lab = connected_components(A, directed=False)
    flab = lab[F[:, 0]]
    return [F[flab == k] for k in np.unique(flab)]


def _raster_component(V, F, grid, X, Y):
    import matplotlib.tri as mtri
    x, y = V[:, 0] - grid["E0"], V[:, 1] - grid["N1"]
    p = np.c_[x, y]
    u, w = p[F[:, 1]] - p[F[:, 0]], p[F[:, 2]] - p[F[:, 0]]
    area = np.abs(u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]) / 2
    F = F[area > 1e-8]
    if len(F) == 0:
        return np.full(X.shape, np.nan)
    try:
        tri = mtri.Triangulation(x, y, F)
        z = mtri.LinearTriInterpolator(tri, V[:, 2])(X, Y)
        return np.ma.filled(z.astype(float), np.nan)
    except (RuntimeError, ValueError):                 # overlapping / collapsed triangles (float32 damage)
        used = np.unique(F)
        out = griddata(p[used], V[used, 2], (X, Y), method="linear")
        return out


def surface(groups, grid, only=None):
    X, Y = _cells(grid)
    R = np.full(X.shape, np.nan)
    for g in groups:
        if only is not None and g["name"] != only:
            continue
        for Fc in _components(g["V"], g["F"]):
            z = _raster_component(g["V"], Fc, grid, X, Y)
            R = np.fmax(R, z)
    return R


def source_groups(sc):
    return [{"name": "terrain", "V": sc["terrain"]["V"], "F": sc["terrain"]["F"]}] + \
           [{"name": s["id"], "V": s["V"], "F": s["F"]} for s in sc["structures"]]


# ------------------------------------------------------------------ connectivity
def cell_of(grid, xy):
    return (int((grid["N1"] - xy[1]) // grid["res"]), int((xy[0] - grid["E0"]) // grid["res"]))


def barrier(R, a, b):
    if not (np.isfinite(R[a]) and np.isfinite(R[b])):
        return float("inf")
    return float(spill_elevation(R, a, b) - max(R[a], R[b]))


# ------------------------------------------------------------------ attributes
def _same(src, got):
    if isinstance(src, str):
        return got is not None and str(got) == src
    try:
        return got is not None and abs(float(got) - src) <= TOL["attr_abs"]
    except (TypeError, ValueError):
        return False


def attribute_retention(sc, attrs):
    ok = tot = 0
    for s in sc["structures"]:
        a = attrs.get(s["id"], {}) or {}
        for k, v in s["attrs"].items():
            if isinstance(v, float) and not np.isfinite(v):
                continue
            if isinstance(v, str) and v == "":
                continue
            tot += 1
            ok += _same(v, a.get(k))
    return ok, tot


# ------------------------------------------------------------------ main
def evaluate(sc, rb, tests, ref):
    """sc: source scene; rb: read-back; tests: connectivity rows of this patch;
    ref: dict(Z=source terrain grid, DSM=source top surface, src_barrier={(structure,id): barrier}).
    Returns (patch-level dict, list of per-test dicts, R_hyd surface)."""
    out = {"loaded": rb["loaded"], "georef": rb["georef"], "attr_channel": rb["attr_channel"],
           "read_s": rb["read_s"], "error": rb["error"]}
    if not rb["loaded"]:
        return out, [], None
    grid, Z = sc["grid"], ref["Z"]
    names = {g["name"] for g in rb["groups"]}
    semantic = "terrain" in names
    R_all = surface(rb["groups"], grid)
    R_hyd = surface(rb["groups"], grid, only="terrain") if semantic else R_all
    # cells under bridge decks / road fills, plus a 1-cell band: in a merged mesh float rounding
    # moves the outline by centimetres, which flips edge cells between deck and terrain
    # (that effect is measured by connectivity, not by the terrain shape metric)
    foot = ndimage.binary_dilation(ref["DSM"] > Z + 0.01, iterations=1)
    ok = np.isfinite(Z) & np.isfinite(R_hyd) & ~foot
    dz = (R_hyd - Z)[ok]
    off = float(np.median(dz)) if dz.size else np.nan
    out.update(terrain_semantic=semantic,
               coverage=float(ok.sum() / max((np.isfinite(Z) & ~foot).sum(), 1)),
               datum_offset_m=off,
               shape_rmse_m=float(np.sqrt(np.mean((dz - off) ** 2))) if dz.size else np.nan,
               shape_max_m=float(np.max(np.abs(dz - off))) if dz.size else np.nan,
               precision_m=float(np.spacing(np.float32(rb["stored_abs_max"]))))
    # symmetric 3D Hausdorff distance (datum offset removed)
    src_V = np.vstack([g["V"] for g in source_groups(sc)])
    got_V = np.vstack([g["V"] for g in rb["groups"]]) - np.array([0, 0, off])
    d1, _ = cKDTree(src_V).query(got_V)
    d2, _ = cKDTree(got_V).query(src_V)
    out["hausdorff_m"] = float(max(d1.max(), d2.max()))
    # structures and attributes
    ids = [s["id"] for s in sc["structures"]]
    out["n_structures"] = len(ids)
    out["structures_found"] = float(np.mean([i in names for i in ids])) if ids else np.nan
    k, t = attribute_retention(sc, rb["attrs"])
    in_file = rb["attr_channel"] not in ("sidecar", "none")
    out["attr_values"] = t
    out["attr_retention_file"] = (k / t if in_file else 0.0) if t else np.nan
    out["attr_retention_any"] = k / t if t else np.nan
    # culvert invert heights read from the geometry (absolute: a wrong datum is a wrong invert)
    inv = []
    for s in sc["structures"]:
        if s["type"] != "culvert":
            continue
        g = next((g for g in rb["groups"] if g["name"] == s["id"]), None)
        if g is None:
            inv.append(np.nan)
            continue
        _, j = cKDTree(s["V"][:, :2]).query(g["V"][:, :2])
        inv.append(float(np.max(np.abs(g["V"][:, 2] - s["V"][j, 2]))))
    out["n_culverts"] = len(inv)
    out["invert_err_m"] = float(np.nanmax(inv)) if inv and np.isfinite(inv).any() else np.nan
    out["inverts_recoverable"] = float(np.mean(np.isfinite(inv))) if inv else np.nan
    # connectivity on the surface the platform would use, and on all geometry
    rows = []
    for tt in tests:
        a, b = cell_of(grid, tt["a_xy"]), cell_of(grid, tt["b_xy"])
        b_src = ref["src_barrier"][(tt["structure"], tt["id"])]
        b_hyd, b_all = barrier(R_hyd, a, b), barrier(R_all, a, b)
        rows.append({"structure": tt["structure"], "id": tt["id"], "barrier_src_m": b_src,
                     "pass_src": b_src <= PASS_M, "barrier_m": b_hyd, "pass": b_hyd <= PASS_M,
                     "barrier_allgeom_m": b_all, "pass_allgeom": b_all <= PASS_M})
    if rows:
        out["conn_agree"] = float(np.mean([r["pass"] == r["pass_src"] for r in rows]))
        out["conn_agree_allgeom"] = float(np.mean([r["pass_allgeom"] == r["pass_src"] for r in rows]))
        fin = [abs(r["barrier_m"] - r["barrier_src_m"]) for r in rows if np.isfinite(r["barrier_m"])]
        out["barrier_diff_max_m"] = float(max(fin)) if fin else np.inf
    return out, rows, R_hyd


def reference(sc, tests):
    Z = sc["grid"]["z"]
    DSM = surface(source_groups(sc), sc["grid"])
    sb = {}
    for tt in tests:
        a, b = cell_of(sc["grid"], tt["a_xy"]), cell_of(sc["grid"], tt["b_xy"])
        sb[(tt["structure"], tt["id"])] = barrier(Z, a, b)
    return {"Z": Z, "DSM": DSM, "src_barrier": sb}
