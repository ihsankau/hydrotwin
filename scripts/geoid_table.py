#!/usr/bin/env python
"""
Geoid height N (NLGEO2018) at the centre of every patch, for run_rq3.py --geoid table:geoid_n.csv

Needs the PROJ grid nl_nsgi_nlgeo2018.tif. On the KAU HPC (conda env 'hydrotwin'):
    conda install -c conda-forge proj-data      # or: projsync --file nl_nsgi_nlgeo2018.tif
    python scripts/geoid_table.py --rq2 <results>/rq2 --out geoid_n.csv
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rq2", required=True)
    ap.add_argument("--out", default="geoid_n.csv")
    a = ap.parse_args()
    t = Transformer.from_crs("EPSG:7415", "EPSG:4979", always_xy=True, only_best=True)
    rows = []
    for tif in sorted(glob.glob(os.path.join(a.rq2, "*", "*", "dem_cond.tif"))):
        with rasterio.open(tif) as r:
            b = r.bounds
        E, N = (b.left + b.right) / 2, (b.bottom + b.top) / 2
        _, _, h = t.transform(E, N, 0.0)                    # ellipsoidal height of NAP 0 m = N
        if not np.isfinite(h):
            raise SystemExit("NLGEO2018 grid missing: install proj-data (see header). Nothing written.")
        rows.append({"patch": os.path.basename(os.path.dirname(tif)), "E": E, "N": N, "N_m": round(float(h), 4)})
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f"{len(rows)} patches, N from {min(r['N_m'] for r in rows):.3f} to {max(r['N_m'] for r in rows):.3f} m -> {a.out}")


if __name__ == "__main__":
    main()
