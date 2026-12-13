"""
End-to-end check of translator v1 on the synthetic wadi crossing:
  export (3D Tiles 1.1, OpenUSD) x (route A naive, route C hydro-aware)
  -> official 3D Tiles validator -> read back -> fidelity + hydrology metrics.

  python scripts/run_synthetic_demo.py --out outputs/synthetic_demo [--validator path/to/3d-tiles-validator]
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from hydrotwin import config, synthetic  # noqa: E402
from hydrotwin.harness import compare as cmp  # noqa: E402
from hydrotwin.harness import readback as rb  # noqa: E402
from hydrotwin.translate import geo, tiles3d, usd  # noqa: E402

TEST_N = 5.0   # TEST ONLY geoid undulation, used when no geoid grid is installed


def build_inputs():
    sc = synthetic.build_scene()
    x = sc["x"]
    n = len(x)
    X, Y = np.meshgrid(x, x)
    E0, N0 = sc["origin_utm"]
    tv = np.stack([X.ravel() + E0, Y.ravel() + N0, sc["z"].ravel()], axis=1)
    terrain = {"vertices": tv, "triangles": synthetic.grid_triangles(n)}
    structs = []
    for s in sc["structs"]:
        c = synthetic.box_corners(s) + np.array([E0, N0, 0.0])
        structs.append({"id": s["id"], "type": s["type"], "corners": c, "triangles": synthetic.box_triangles(),
                        "attrs": {"invert_m": s["invert"], "width_m": s["w"], "height_m": s["h"],
                                  "height_datum": "EGM96 orthometric"}})
        s["corners_utm"] = c
    key = {"n_terrain": len(tv), "structures": [(s["id"], 8) for s in structs]}
    return sc, terrain, structs, key


def validate(validator, tileset):
    if not validator or not os.path.exists(validator):
        return {"ran": False}
    p = subprocess.run([validator, "--tilesetFile", tileset], capture_output=True, text=True)
    txt = p.stdout.strip()
    try:
        rep = json.loads(txt[txt.index("{"):])
        return {"ran": True, "errors": rep.get("numErrors"), "warnings": rep.get("numWarnings"),
                "infos": rep.get("numInfos"),
                "issues": [i.get("type") + ": " + i.get("message", "")[:160] for i in rep.get("issues", [])][:5]}
    except ValueError:
        return {"ran": True, "raw": txt[:500]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/synthetic_demo")
    ap.add_argument("--validator", default=os.path.join(os.path.dirname(__file__), "..", "node_tools",
                                                       "node_modules", ".bin", "3d-tiles-validator"))
    a = ap.parse_args()
    cfg = config.load()
    tol = cfg["tolerances"]
    sc, terrain, structs, key = build_inputs()
    try:
        geoid = geo.GeoidConverter(synthetic.CRS_COMPOUND, synthetic.CRS_H, mode="pyproj")
        geoid.undulation(*sc["origin_utm"])
    except geo.DatumError as e:
        print(f"NOTE: {e}\n      Using TEST ONLY constant geoid N = {TEST_N} m.")
        geoid = geo.GeoidConverter(synthetic.CRS_COMPOUND, synthetic.CRS_H, mode="constant", constant_n=TEST_N)

    results = {"geoid": geoid.describe(), "runs": []}
    for route in ("A_naive", "C_hydro_aware"):
        d = os.path.join(a.out, "3dtiles", route)
        ts = tiles3d.export(terrain, structs, route, d, synthetic.CRS_H, geoid, synthetic.CRS_COMPOUND)
        val = validate(a.validator, ts)
        t_utm, s_got = rb.normalise_3dtiles(rb.read_3dtiles(ts, synthetic.CRS_H, geoid), key)
        r = cmp.compare(sc, sc["structs"], t_utm, s_got, sc["origin_utm"], tol)
        results["runs"].append({"format": "3D Tiles 1.1", "route": route, "validator": val, **r})

        up = os.path.join(a.out, "usd", route, "scene.usda")
        usd.export(terrain, structs, route, up, synthetic.CRS_COMPOUND)
        t_utm, s_got = rb.normalise_usd(rb.read_usd(up), key)
        r = cmp.compare(sc, sc["structs"], t_utm, s_got, sc["origin_utm"], tol)
        results["runs"].append({"format": "OpenUSD", "route": route, **r})

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\n{'format':13s} {'route':14s} {'datum off':>9s} {'rmse':>6s} | "
          f"{'C1 pos/inv cm':>14s} {'C1 flow':>10s} {'attrs':>6s} | {'C2 pos/inv cm':>14s} {'C2 flow':>10s} | validator")
    for r in results["runs"]:
        c1, c2 = r["structures"]["C1"], r["structures"]["C2"]
        v = r.get("validator", {})
        vs = f"{v.get('errors')} err / {v.get('warnings')} warn" if v.get("ran") else "-"
        print(f"{r['format']:13s} {r['route']:14s} {r['datum_offset_m']:9.2f} {r['terrain_rmse_m']:6.3f} | "
              f"{c1['pos_err_cm']:6.1f}/{c1['invert_err_cm']:6.1f} {c1['flow']:>10s} {c1['attrs_kept']:>6s} | "
              f"{c2['pos_err_cm']:6.1f}/{c2['invert_err_cm']:6.1f} {c2['flow']:>10s} | {vs}")


if __name__ == "__main__":
    main()
