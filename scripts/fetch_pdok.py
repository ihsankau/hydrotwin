#!/usr/bin/env python
"""
Download the Dutch water-board records of culverts (duiker) and bridges (brug) used for the
independent check in the two held-out regions, from the PDOK OGC API Features service
'Waterschappen Kunstwerken IMWA' (version 2), in RD New (EPSG:28992).

These are the same requests as in the paper (data downloaded 1 December 2026). The records are
published by PDOK; they are not redistributed with this repository or the data deposit, so
download them yourself with this script.

  python scripts/fetch_pdok.py --out pdok
  -> pdok/friesland_duiker.json, pdok/friesland_brug.json,
     pdok/krimpenerwaard_duiker.json, pdok/krimpenerwaard_brug.json

Then run scripts/pdok_validation.py --pdok pdok ...
"""
import argparse
import json
import os
import urllib.parse
import urllib.request

API = "https://api.pdok.nl/hwh/waterschappen-kunstwerken-imwa/ogc/v2/collections/{layer}/items"
RD = "http://www.opengis.net/def/crs/EPSG/0/28992"
# boxes (RD New, metres) around the test patches of the two held-out regions
BOXES = {
    "friesland": (165983, 568715, 169140, 574952),
    "krimpenerwaard": (106395, 439925, 108136, 440929),
}


def fetch(layer, bbox):
    q = {"bbox": ",".join(map(str, bbox)), "bbox-crs": RD, "crs": RD, "f": "json", "limit": 1000}
    url = API.format(layer=layer) + "?" + urllib.parse.urlencode(q)
    feats = []
    while url:
        with urllib.request.urlopen(url, timeout=120) as r:
            page = json.load(r)
        feats += page.get("features", [])
        url = next((l["href"] for l in page.get("links", []) if l.get("rel") == "next"), None)
    page["features"] = feats
    page["numberReturned"] = len(feats)
    return page


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="pdok")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for region, bbox in BOXES.items():
        for layer in ("duiker", "brug"):
            d = fetch(layer, bbox)
            path = os.path.join(a.out, f"{region}_{layer}.json")
            with open(path, "w") as f:
                json.dump(d, f)
            print(f"{path}: {len(d['features'])} records")


if __name__ == "__main__":
    main()
