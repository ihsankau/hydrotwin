#!/usr/bin/env python
"""
Turn run_rq3.py outputs into the interoperability check matrix (share of patches passing each
check, per route x format) and the summary tables used in the paper.

  python scripts/summarise_rq3.py --dir <rq3_out>
"""
import argparse
import os

import numpy as np
import pandas as pd

TOL = 0.05          # m, from project.yaml tolerances (position_cm, invert_cm)
FMT_NAME = {"3dtiles": "3D Tiles 1.1", "glb": "glTF 2.0", "usd": "OpenUSD", "fbx": "FBX", "obj": "OBJ"}
ROUTE_NAME = {"A_naive": "A", "C_hydro_aware": "C"}

CHECKS = [
    ("valid", "Official validator: 0 errors"),
    ("georef", "Placement and CRS declared in the file"),
    ("datum", "Height datum correct (|offset| <= 5 cm)"),
    ("shape", "Terrain shape kept (RMSE and Hausdorff <= 5 cm)"),
    ("precision", "Storage precision <= 1 cm"),
    ("objects", "All structures kept as separate objects"),
    ("attrs", "All structure attributes kept in the file"),
    ("inverts", "Culvert inverts recoverable within 5 cm"),
    ("connectivity", "Water connectivity same as source"),
]


def checks(P, T):
    agree = T.assign(a=T["pass"] == T.pass_src).groupby(["patch", "route", "fmt"]).a.all()
    P = P.set_index(["patch", "route", "fmt"])
    c = pd.DataFrame(index=P.index)
    c["valid"] = np.where(P.valid_errors.isna(), np.nan, P.valid_errors == 0)
    c["georef"] = P.georef.isin(["standard", "custom", "extras"])
    c["datum"] = P.datum_offset_m.abs() <= TOL
    c["shape"] = (P.shape_rmse_m <= TOL) & (P.hausdorff_m <= TOL)
    c["precision"] = P.precision_m <= 0.01
    c["objects"] = np.where(P.n_structures > 0, P.structures_found == 1, np.nan)
    c["attrs"] = np.where(P.attr_values > 0, P.attr_retention_file == 1, np.nan)
    c["inverts"] = np.where(P.n_culverts > 0, (P.inverts_recoverable == 1) & (P.invert_err_m <= TOL), np.nan)
    c["connectivity"] = agree.reindex(c.index)
    return c.astype(float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    d = ap.parse_args().dir
    P = pd.read_csv(os.path.join(d, "per_format.csv"))
    T = pd.read_csv(os.path.join(d, "per_test.csv"))
    c = checks(P, T)
    M = c.groupby(["route", "fmt"]).mean()
    M["score"] = M.mean(axis=1)                          # mean over checks that apply (NaN skipped)
    M["n_checks"] = M.drop(columns="score").notna().sum(axis=1)
    M.to_csv(os.path.join(d, "check_matrix.csv"))
    rows = [{"route": ROUTE_NAME[r], "format": FMT_NAME[f], "check": k, "share": None if np.isnan(M.loc[(r, f), k]) else round(float(M.loc[(r, f), k]), 4)}
            for (r, f) in M.index for k, _ in CHECKS]
    pd.DataFrame(rows).to_csv(os.path.join(d, "check_matrix_long.csv"), index=False)
    pd.set_option("display.width", 250)
    out = M.copy()
    out.loc[:, out.columns != "n_checks"] *= 100
    print(out.round(1).to_string())


if __name__ == "__main__":
    main()
