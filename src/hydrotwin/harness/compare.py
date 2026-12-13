"""
Fidelity metrics: geometry, attributes, datum and a hydrology connectivity test.
All inputs are in the source frame (UTM E, N, orthometric H, metres).
"""
import numpy as np
from scipy import ndimage
from scipy.interpolate import LinearNDInterpolator

ATTR_KEYS = ("struct_id", "struct_type", "invert_m", "width_m", "height_m", "height_datum")


def spill_elevation(dem, a, b, tol=0.005):
    """Lowest water level at which grid cells a and b connect through cells <= level."""
    def connected(level):
        lab, _ = ndimage.label(np.nan_to_num(dem, nan=1e9) <= level)
        return lab[a] != 0 and lab[a] == lab[b]
    lo, hi = max(dem[a], dem[b]), float(np.nanmax(dem))
    if connected(lo):
        return lo
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if connected(mid):
            hi = mid
        else:
            lo = mid
    return hi


def rasterize(points_local, x):
    X, Y = np.meshgrid(x, x)
    return LinearNDInterpolator(points_local[:, :2], points_local[:, 2])(X, Y)


def structure_metrics(ref, got):
    c_ref, c_got = ref["corners"], got["corners"]
    pos_cm = float(np.linalg.norm(c_got - c_ref, axis=1).max() * 100)
    h_ref = c_ref[1::2, 2].mean() - c_ref[0::2, 2].mean()
    h_got = c_got[1::2, 2].mean() - c_got[0::2, 2].mean()
    inv_got = float(c_got[0::2, 2].mean())
    out = {"pos_err_cm": round(pos_cm, 1),
           "opening_h_err_cm": round((h_got - h_ref) * 100, 1),
           "invert_err_cm": round((inv_got - ref["invert"]) * 100, 1)}
    if got["attrs"]:
        a = got["attrs"]
        kept = sum(1 for k in ATTR_KEYS if k in a and a[k] not in (None, ""))
        inv_ok = abs(float(a.get("invert_m", np.nan)) - ref["invert"]) < 0.005
        out["attrs_kept"] = f"{kept}/{len(ATTR_KEYS)}" + ("" if inv_ok else " (invert value wrong)")
    else:
        out["attrs_kept"] = f"0/{len(ATTR_KEYS)}"
    return out


def compare(ref_scene, ref_structs, terrain_utm, structs_got, origin_utm, tol):
    """ref_scene from synthetic.build_scene(); ref_structs: list with corners in UTM and invert."""
    x = ref_scene["x"]
    z = ref_scene["z"]
    local = terrain_utm - np.array([origin_utm[0], origin_utm[1], 0.0])
    dem = rasterize(local, x)
    valid = ~np.isnan(dem)
    dz = dem[valid] - z[valid]
    res = {"terrain_rmse_m": round(float(np.sqrt(np.mean(dz ** 2))), 3),
           # mean vertical offset = how wrong flood-model water levels would look when overlaid
           "datum_offset_m": round(float(np.mean(dz)), 3)}
    res_ref = {}
    for s in ref_structs:
        sid = s["id"]
        cell = lambda xm, ym: (int(round(ym / 0.5)), int(round(xm / 0.5)))
        a, b = cell(s["x"], s["y"] + 16), cell(s["x"], s["y"] - 16)
        # datum-independent: extra head relative to each surface's own seed levels
        spill_ref = spill_elevation(z, a, b) - max(z[a], z[b])
        head = (spill_elevation(dem, a, b) - max(dem[a], dem[b])) - spill_ref
        status = "passes" if head < tol["extra_head_pass_m"] else ("restricted" if head < s["h"] else "BLOCKED")
        m = structure_metrics({"corners": s["corners_utm"], "invert": s["invert"]}, structs_got[sid]) \
            if sid in structs_got else {"pos_err_cm": None, "attrs_kept": "missing"}
        m.update({"extra_head_m": round(float(head), 2), "flow": status})
        res_ref[sid] = m
    res["structures"] = res_ref
    return res
