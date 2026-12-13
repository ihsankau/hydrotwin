"""Find AHN sheet names (e.g. 38AZ2) for Dutch towns, using the GeoTiles town index.

  python scripts/find_sheets.py Lopik Benschop "Groot-Ammers"
  python scripts/find_sheets.py --debug Lopik      # shows the raw text around the name
"""
import html as htmllib
import re
import sys

import requests

URL = "https://geotiles.citg.tudelft.nl/index.city.html"
KIND = r"(woonkern|buurtschap|gehucht|stad|dorp)"
TILE = r"\b(\d{2}[A-H][NZ][12])\b"


def to_text(page):
    """HTML -> plain text with single spaces, so tables, lists and links all look the same."""
    t = re.sub(r"<[^>]+>", " ", page)
    return re.sub(r"\s+", " ", htmllib.unescape(t))


def sheets_for(text, town):
    out = []
    for m in re.finditer(r"(?<![\w-])" + re.escape(town) + r"(?![\w-])", text, re.I):
        seg = text[m.end(): m.end() + 400]
        k = re.match(r"\s*\W*\s*" + KIND + r"\b", seg, re.I)      # the type word must follow the name
        if not k:
            continue
        seg = seg[k.end():]
        nxt = re.search(r"\s[A-Z][\w' .-]{1,40}?\s*\W?\s*" + KIND + r"\b", seg)  # next town entry starts here
        out += re.findall(TILE, seg[: nxt.start()] if nxt else seg[:200])
    return sorted(set(out))


def main(args):
    debug = "--debug" in args
    towns = [a for a in args if a != "--debug"]
    r = requests.get(URL, headers={"User-Agent": "hydrotwin/0.1 (research, KAU)"}, timeout=120)
    print(f"index page: HTTP {r.status_code}, {len(r.text):,} characters")
    text = to_text(r.text)
    for t in towns:
        s = sheets_for(text, t)
        print(f"{t:20s} {' '.join(s) if s else 'NOT FOUND'}")
        if debug or not s:
            i = text.lower().find(t.lower())
            print(f"   text near '{t}': {text[max(0, i - 60): i + 160]!r}" if i >= 0 else f"   '{t}' does not occur in the page")


if __name__ == "__main__":
    main(sys.argv[1:])
