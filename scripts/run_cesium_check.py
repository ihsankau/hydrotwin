#!/usr/bin/env python
"""
Run the in-engine CesiumJS check (headless Chrome + real CesiumJS) and score it against the
source twin.

  python scripts/run_cesium_check.py --jobs <dir>/jobs.json --out <dir> [--shots patchA,patchB]

Per patch and route: tileset loads in CesiumJS; structures found through the Cesium feature
API; attribute values as Cesium returns them; heights sampled by Cesium converted back to NAP
with the official RDNAPTRANS 2018 route and compared with the source top surface.
"""
import argparse
import http.server
import json
import os
import shutil
import socketserver
import sys
import threading
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from hydrotwin.interop import writers  # noqa: E402

ROOT = "/home/claude"
PORT = 8765


def serve():
    class H(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=ROOT, **k)

        def log_message(self, *a):
            pass
    socketserver.TCPServer.allow_reuse_address = True
    httpd = socketserver.ThreadingTCPServer(("127.0.0.1", PORT), H)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def same(src, got):
    if got is None:
        return False
    if isinstance(src, str):
        return str(got) == src
    try:
        return abs(float(got) - float(src)) <= 1e-4
    except (TypeError, ValueError):
        return False


def score(job, res, geoid):
    row = {"patch": job["patch"], "route": job["route"], "loaded": bool(res.get("loaded")),
           "errors": len(res.get("errors", [])), "load_ms": res.get("load_ms"), "sample_ms": res.get("sample_ms"),
           "n_contents": res.get("n_contents"), "tileset_metadata": bool(res.get("tileset_metadata"))}
    feats = res.get("features", {}) or {}
    n_s = len(job["structures"])
    found = [s["id"] in feats for s in job["structures"]]
    ok = tot = 0
    for s in job["structures"]:
        f = feats.get(s["id"], {})
        for k, v in s["attrs"].items():
            tot += 1
            ok += same(v, f.get(k))
    row.update(n_structures=n_s, structures_found=float(np.mean(found)) if n_s else np.nan,
               attr_values=tot, attr_retention=ok / tot if tot else np.nan)
    h = np.array([np.nan if x is None else x for x in res.get("heights", [])], float)
    samp = job["samples"]
    rows = []
    if len(h) == len(samp):
        lon = np.array([s["lon"] for s in samp])
        lat = np.array([s["lat"] for s in samp])
        hit = np.isfinite(h)
        H = np.full(len(h), np.nan)
        if hit.any():
            H[hit] = geoid.rd_nap(lon[hit], lat[hit], h[hit])[2]
        for s, hh, HH in zip(samp, h, H):
            rows.append({"patch": job["patch"], "route": job["route"], "kind": s["kind"], "id": s["id"],
                         "H_src": s["H_src"], "h_cesium": hh, "H_cesium_nap": HH, "err_m": HH - s["H_src"]})
        e = np.array([r["err_m"] for r in rows])
        row["sample_hit"] = float(np.mean(np.isfinite(e)))
        if np.isfinite(e).any():
            off = float(np.nanmedian(e))
            row.update(height_offset_m=off, height_rmse_m=float(np.sqrt(np.nanmean((e - off) ** 2))),
                       height_abs_max_m=float(np.nanmax(np.abs(e))))
    return row, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shots", default="")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    from playwright.sync_api import sync_playwright
    os.makedirs(a.out, exist_ok=True)
    shutil.copy(os.path.join(os.path.dirname(__file__), "cesium_check.html"), os.path.join(ROOT, "rq3tools", "cesium_check.html"))
    jobs = json.load(open(a.jobs))
    if a.limit:
        jobs = jobs[:a.limit]
    shots = set(a.shots.split(",")) - {""}
    geoid = writers.Geoid("official")
    httpd = serve()
    rows, srows, raw = [], [], []
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path="/usr/bin/google-chrome",
                              args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist", "--no-sandbox"])
        pg = b.new_page(viewport={"width": 1280, "height": 800})
        console = []
        pg.on("console", lambda m: console.append(m.text) if m.type in ("error", "warning") and "GPU stall" not in m.text else None)
        pg.on("response", lambda r: console.append(f"HTTP {r.status} {r.url}") if r.status >= 400 else None)
        pg.goto(f"http://127.0.0.1:{PORT}/rq3tools/cesium_check.html")
        pg.wait_for_function("window.runCheck !== undefined && window.cesiumVersion !== undefined", timeout=120000)
        version = pg.evaluate("window.cesiumVersion")
        t0 = time.time()
        for i, job in enumerate(jobs):
            res = pg.evaluate("([job, o]) => window.runCheck(job, o)", [job, {"rangeM": 150} if job["patch"] in shots else {}])
            raw.append({k: v for k, v in res.items() if k != "heights"})
            r, s = score(job, res, geoid)
            rows.append(r)
            srows += s
            if job["patch"] in shots:
                pg.screenshot(path=os.path.join(a.out, f"cesium_{job['patch']}_{job['route']}.png"))
            if (i + 1) % 10 == 0:
                print(f"{i + 1}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
        b.close()
    httpd.shutdown()
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "cesium_check.csv"), index=False)
    pd.DataFrame(srows).to_csv(os.path.join(a.out, "cesium_samples.csv"), index=False)
    json.dump({"cesium_version": version, "browser": "Google Chrome headless, WebGL 2 via ANGLE/SwiftShader",
               "geoid": geoid.describe(), "console_errors": console[:50], "raw": raw},
              open(os.path.join(a.out, "cesium_run_info.json"), "w"), indent=1, default=str)
    print("done", len(rows), "jobs; CesiumJS", version)


if __name__ == "__main__":
    main()
