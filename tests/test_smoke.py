"""Smoke tests: run with  PYTHONPATH=src python -m pytest -q tests  (about 30 s)."""
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))


def test_geoid_never_silent():
    from hydrotwin.translate import geo
    try:
        g = geo.GeoidConverter("EPSG:32637+5773", "EPSG:32637", mode="pyproj")
        n = g.undulation(503518.62, 2522237.37)
        assert np.all(np.isfinite(n)) and abs(n[0]) > 0.1       # grid present: real value
    except geo.DatumError:
        pass                                                     # grid missing: must raise, not return 0


def test_demo_routes(tmp_path):
    out = tmp_path / "demo"
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "run_synthetic_demo.py"), "--out", str(out)],
                   check=True, capture_output=True)
    res = json.load(open(out / "results.json"))
    runs = {(r["format"], r["route"]): r for r in res["runs"]}
    for fmt in ("3D Tiles 1.1", "OpenUSD"):
        c = runs[(fmt, "C_hydro_aware")]
        assert abs(c["datum_offset_m"]) < 0.01
        for s in c["structures"].values():
            assert s["pos_err_cm"] < 1.0 and s["flow"] == "passes" and s["attrs_kept"] == "6/6"
        a = runs[(fmt, "A_naive")]
        assert all(s["attrs_kept"].startswith("0/") for s in a["structures"].values())
