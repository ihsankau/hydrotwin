"""
Print the classification histogram of LAS/LAZ files BEFORE mapping labels.
Use it to confirm which code holds bridges (AHN: believed 26; 3DEP: 17) etc.

  python -m hydrotwin.data.inspect_classes /path/to/*.LAZ
"""
import sys
from collections import Counter

import laspy
import numpy as np


def histogram(path, chunk=5_000_000):
    counts = Counter()
    with laspy.open(path) as f:
        hdr = f.header
        crs = hdr.parse_crs()
        for pts in f.chunk_iterator(chunk):
            vals, n = np.unique(np.asarray(pts.classification), return_counts=True)
            counts.update(dict(zip(vals.tolist(), n.tolist())))
    return hdr, crs, counts


def main(paths):
    for p in paths:
        hdr, crs, counts = histogram(p)
        total = sum(counts.values())
        print(f"\n{p}\n  points: {total:,}   point format: {hdr.point_format.id}   version: {hdr.version}")
        print(f"  CRS: {crs.to_string() if crs else 'NOT SET'}")
        print(f"  bounds x[{hdr.mins[0]:.1f}, {hdr.maxs[0]:.1f}] y[{hdr.mins[1]:.1f}, {hdr.maxs[1]:.1f}] z[{hdr.mins[2]:.1f}, {hdr.maxs[2]:.1f}]")
        for code in sorted(counts):
            print(f"  class {code:3d}: {counts[code]:>12,}  ({100 * counts[code] / total:5.1f}%)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
