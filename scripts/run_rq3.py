#!/usr/bin/env python
"""
RQ3: automatic translation of every patch's hydro twin to five platform formats, independent
read-back, official validation and interoperability metrics. One command, no manual steps.

  python scripts/run_rq3.py --rq2 <results>/rq2 --out <out> --geoid pyproj          (final)
  python scripts/run_rq3.py ... --geoid constant:43.0                               (TEST ONLY)
  python scripts/run_rq3.py ... --geoid table:geoid_n.csv                           (N per patch)

Writes: per_format.csv (patch x route x format), per_test.csv (connectivity per structure),
cross_format.csv, roundtrip.csv, validation.csv, run_info.json
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from hydrotwin.interop import metrics, readers, scene, writers  # noqa: E402

TOOLS = os.environ.get("RQ3_TOOLS", "/home/claude/rq3tools")


# ------------------------------------------------------------------ validators
def validate_3dtiles(path, content=False):
    with tempfile.TemporaryDirectory() as td:
        rep = os.path.join(td, "r.json")
        flag = "--tileContentFile" if content else "--tilesetFile"
        subprocess.run(["npx", "--prefix", TOOLS, "3d-tiles-validator", flag, path, "--reportFile", rep],
                       capture_output=True, text=True, timeout=600, cwd=TOOLS)
        j = json.load(open(rep))
    return {"validator": "3d-tiles-validator", "errors": j.get("numErrors", -1), "warnings": j.get("numWarnings", -1)}


def validate_usd(path):
    from pxr import Usd, UsdValidation
    vs = UsdValidation.ValidationRegistry().GetOrLoadAllValidators()
    errs = UsdValidation.ValidationContext(vs).Validate(Usd.Stage.Open(path))
    n_err = sum(1 for e in errs if "Error" in str(e.GetType()))
    return {"validator": "UsdValidation (usd-core)", "errors": n_err, "warnings": len(errs) - n_err}


def validate(route, fmt, w):
    try:
        if fmt == "3dtiles":
            return validate_3dtiles(w["path"])
        if fmt == "glb":
            return validate_3dtiles(w["path"], content=True)       # runs the Khronos glTF validator inside
        if fmt == "usd":
            return validate_usd(w["path"])
        return {"validator": "none exists (assimp load only)", "errors": np.nan, "warnings": np.nan}
    except Exception as e:
        return {"validator": "failed", "errors": np.nan, "warnings": np.nan, "verr": str(e)[:200]}


# ------------------------------------------------------------------ round trip (route C)
def to_scene(rb, sc):
    groups = {g["name"]: g for g in rb["groups"]}
    if "terrain" not in groups:
        return None
    structs = []
    for s in sc["structures"]:
        g = groups.get(s["id"])
        if g is None:
            continue
        a = scene._blank()
        got = rb["attrs"].get(s["id"], {}) or {}
        for k in scene.STR_ATTRS:
            a[k] = str(got.get(k, ""))
        for k in scene.NUM_ATTRS:
            v = got.get(k)
            a[k] = float(v) if v is not None else float("nan")
        structs.append({"id": s["id"], "type": a["struct_type"] or s["type"], "V": g["V"], "F": g["F"], "attrs": a})
    return {"patch": sc["patch"], "terrain": {"V": groups["terrain"]["V"], "F": groups["terrain"]["F"]},
            "structures": structs, "grid": sc["grid"], "origin": sc["origin"]}


def roundtrip(sc, rb1, R1, fmt, geoid, td):
    sc2 = to_scene(rb1, sc)
    if sc2 is None:
        return {"rt_ok": False}
    route = "C_hydro_aware"
    if fmt == "glb":
        p = writers.write_glb_route(sc2, route, os.path.join(td, "rt.glb"))[0]
    elif fmt == "3dtiles":
        p = writers.write_3dtiles_route(sc2, route, os.path.join(td, "rt3d"), geoid)[0]
    else:
        p = writers.write_usd_route(sc2, route, os.path.join(td, "rt.usdc"))[0]
    rb2 = readers.read(route, fmt, p, geoid, sc["patch"])
    R2 = metrics.surface(rb2["groups"], sc["grid"], only="terrain")
    k, t = metrics.attribute_retention(sc, rb2["attrs"])
    d = np.abs(R2 - R1)
    return {"rt_ok": True, "rt_surface_max_diff_m": float(np.nanmax(d)) if np.isfinite(d).any() else np.nan,
            "rt_attr_retention": k / t if t else np.nan}


# ------------------------------------------------------------------ one patch
def run_patch(args):
    pdir, out_root, geoid_spec, keep = args
    patch = os.path.basename(pdir)
    split = os.path.basename(os.path.dirname(pdir))
    region = patch.split("_" + patch.split("_")[-3])[0] if patch.count("_") >= 3 else patch
    geoid = make_geoid(geoid_spec)
    rows, trows, vrows, xrows, rtrows = [], [], [], [], []
    try:
        tests = json.load(open(os.path.join(pdir, "connectivity.json")))
        sc = scene.build(pdir)
        ref = metrics.reference(sc, tests)
        od = os.path.join(out_root, "files", patch) if keep else tempfile.mkdtemp(prefix="rq3_")
        written = writers.export_all(sc, od, geoid)
        surf = {}
        for (route, fmt), w in written.items():
            size = sum(os.path.getsize(f) for f in w["files"])
            v = validate(route, fmt, w)
            vrows.append({"patch": patch, "route": route, "fmt": fmt, **v})
            rb = readers.read(route, fmt, w["path"], geoid, sc["patch"])
            o, tr, R = metrics.evaluate(sc, rb, tests, ref)
            o.update(patch=patch, region=region, split=split, route=route, fmt=fmt, size_mb=size / 1e6,
                     write_s=w["write_s"], valid_errors=v["errors"], validator=v["validator"])
            rows.append(o)
            for t in tr:
                trows.append({"patch": patch, "region": region, "split": split, "route": route, "fmt": fmt, **t})
            surf[(route, fmt)] = (R, tr)
            if route == "C_hydro_aware" and fmt in ("glb", "3dtiles", "usd") and rb["loaded"]:
                with tempfile.TemporaryDirectory() as td:
                    rtrows.append({"patch": patch, "fmt": fmt, **roundtrip(sc, rb, R, fmt, geoid, td)})
        # cross-format agreement within each route
        for route in writers.ROUTES:
            Rs = [surf[(route, f)][0] for f in writers.FORMATS if surf.get((route, f)) and surf[(route, f)][0] is not None]
            if len(Rs) < 2:
                continue
            St = np.stack(Rs)
            spread = np.nanmax(St, 0) - np.nanmin(St, 0)
            passes = np.array([[t["pass"] for t in surf[(route, f)][1]] for f in writers.FORMATS if surf.get((route, f))])
            src = np.array([t["pass_src"] for t in surf[(route, writers.FORMATS[0])][1]])
            xrows.append({"patch": patch, "route": route, "n_formats": len(Rs),
                          "height_spread_median_m": float(np.nanmedian(spread)),
                          "height_spread_max_m": float(np.nanmax(spread)),
                          "n_tests": passes.shape[1] if passes.size else 0,
                          "tests_all_formats_agree": float(np.mean((passes == passes[0]).all(0))) if passes.size else np.nan,
                          "tests_all_formats_agree_with_source": float(np.mean((passes == src).all(0))) if passes.size else np.nan})
        if not keep:
            shutil.rmtree(od, ignore_errors=True)
        return rows, trows, vrows, xrows, rtrows, None
    except Exception:
        return rows, trows, vrows, xrows, rtrows, f"{patch}: {traceback.format_exc()[-1500:]}"


def make_geoid(spec):
    if spec.startswith("constant:"):
        return writers.Geoid("constant", float(spec.split(":")[1]))
    if spec.startswith("table:"):
        t = pd.read_csv(spec.split(":", 1)[1])
        return writers.Geoid("table", table=dict(zip(t.patch, t.N_m)))
    return writers.Geoid("official")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rq2", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--geoid", default="pyproj")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--keep", default="", help="comma list of patches whose files are kept")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pdirs = sorted(d for d in glob.glob(os.path.join(a.rq2, "*", "*")) if os.path.exists(os.path.join(d, "dem_cond.tif")))
    if a.limit:
        pdirs = pdirs[:a.limit]
    keep = set(a.keep.split(",")) - {""}
    t0 = time.time()
    res = {k: [] for k in ("rows", "trows", "vrows", "xrows", "rtrows")}
    errs = []
    with Pool(a.workers) as pool:
        for i, (r, tr, vr, xr, rt, err) in enumerate(pool.imap_unordered(
                run_patch, [(p, a.out, a.geoid, os.path.basename(p) in keep) for p in pdirs])):
            for k, v in zip(res, (r, tr, vr, xr, rt)):
                res[k] += v
            if err:
                errs.append(err)
                print("ERROR", err.splitlines()[0], flush=True)
            print(f"{i + 1}/{len(pdirs)} done  {time.time() - t0:.0f}s", flush=True)
    for k, name in (("rows", "per_format"), ("trows", "per_test"), ("vrows", "validation"),
                    ("xrows", "cross_format"), ("rtrows", "roundtrip")):
        pd.DataFrame(res[k]).to_csv(os.path.join(a.out, name + ".csv"), index=False)
    info = {"patches": len(pdirs), "errors": errs, "seconds": time.time() - t0, "geoid": make_geoid(a.geoid).describe(),
            "horizontal_transform": getattr(make_geoid(a.geoid), "operation", "EPSG:28992 -> EPSG:4326 Helmert (~1 m)"),
            "tools": {"assimp": subprocess.run(["assimp", "version"], capture_output=True, text=True).stdout.split("\n")[2:3],
                      "usd-core": __import__("pxr.Usd", fromlist=["Usd"]).GetVersion(),
                      "3d-tiles-validator": subprocess.run(["npx", "--prefix", TOOLS, "3d-tiles-validator", "--version"],
                                                           capture_output=True, text=True, cwd=TOOLS).stdout.strip()}}
    json.dump(info, open(os.path.join(a.out, "run_info.json"), "w"), indent=1, default=str)
    print("finished", len(errs), "errors")


if __name__ == "__main__":
    main()
