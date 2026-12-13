"""
Download LiDAR for the study areas (run on the KAU HPC, not in a sandbox without internet).

  python -m hydrotwin.data.download ahn4  --tiles 25BZ1_03 25BZ1_04
  python -m hydrotwin.data.download 3dep  --name ia_pilot --project IA_FullState \
         --lonlat -93.70 41.95 -93.66 41.98 --utm EPSG:26915

AHN4 sub-tiles (1 x 1.25 km, 25 m overlap) come from GeoTiles (TU Delft).
3DEP is read from the public Entwine Point Tile (EPT) bucket with PDAL readers.ept,
cropped to the box, reprojected to UTM, and written as LAZ.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import requests
from pyproj import Transformer

from hydrotwin import config


def download_file(url, dest, retries=4, chunk=1 << 20):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"skip (exists) {dest}")
        return dest
    tmp = dest + ".part"
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                total = int(r.headers.get("content-length", 0))
                done = 0
                with open(tmp, "wb") as f:
                    for block in r.iter_content(chunk):
                        f.write(block)
                        done += len(block)
                if total and done != total:
                    raise IOError(f"incomplete: {done}/{total} bytes")
            os.replace(tmp, dest)
            print(f"ok   {dest} ({done / 1e6:.1f} MB)")
            return dest
        except Exception as e:  # noqa: BLE001 - report and retry
            print(f"try {attempt}/{retries} failed for {url}: {e}")
            time.sleep(5 * attempt)
    raise RuntimeError(f"could not download {url}")


def ahn4(cfg, tiles):
    out = cfg["paths"]["raw_ahn4"]
    os.makedirs(out, exist_ok=True)
    tpl = cfg["study_areas"]["ahn4"]["url_template"]
    for t in tiles:
        download_file(tpl.format(tile=t), os.path.join(out, f"{t}.LAZ"))


def threedep(cfg, name, project, lonlat, utm):
    out = cfg["paths"]["raw_3dep"]
    os.makedirs(out, exist_ok=True)
    dest = os.path.join(out, f"{name}.laz")
    if os.path.exists(dest):
        print(f"skip (exists) {dest}")
        return dest
    to3857 = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    x0, y0 = to3857.transform(lonlat[0], lonlat[1])
    x1, y1 = to3857.transform(lonlat[2], lonlat[3])
    pipeline = [
        {"type": "readers.ept",
         "filename": cfg["study_areas"]["3dep"]["ept_template"].format(project=project),
         "bounds": f"([{min(x0, x1)}, {max(x0, x1)}], [{min(y0, y1)}, {max(y0, y1)}])"},
        {"type": "filters.reprojection", "out_srs": utm},
        {"type": "writers.las", "filename": dest, "compression": "laszip",
         "a_srs": utm, "extra_dims": "all", "minor_version": 4, "dataformat_id": 6},
    ]
    pfile = dest.replace(".laz", "_pipeline.json")
    with open(pfile, "w") as f:
        json.dump(pipeline, f, indent=2)
    print("running PDAL:", pfile)
    subprocess.run(["pdal", "pipeline", pfile], check=True)
    print(f"ok   {dest}")
    return dest


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="src", required=True)
    a = sub.add_parser("ahn4")
    a.add_argument("--tiles", nargs="*", help="sub-tile ids; default = config study_areas.ahn4.subtiles")
    b = sub.add_parser("3dep")
    b.add_argument("--name", required=True)
    b.add_argument("--project", required=True, help="EPT project folder name in usgs-lidar-public")
    b.add_argument("--lonlat", nargs=4, type=float, required=True, metavar=("W", "S", "E", "N"))
    b.add_argument("--utm", required=True, help="e.g. EPSG:26915")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    cfg = config.load(args.config)
    if args.src == "ahn4":
        tiles = args.tiles or cfg["study_areas"]["ahn4"]["subtiles"]
        if not tiles:
            sys.exit("no tiles given (use --tiles or set study_areas.ahn4.subtiles)")
        ahn4(cfg, tiles)
    else:
        threedep(cfg, args.name, args.project, args.lonlat, args.utm)


if __name__ == "__main__":
    main()
