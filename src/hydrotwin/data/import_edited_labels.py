"""
After fixing weak labels by hand (e.g. in CloudCompare, editing the 'hydro_label' scalar field),
write the corrected labels back into the Pointcept patch.

  python -m hydrotwin.data.import_edited_labels PATCH_DIR [EDITED.laz]

Default edited file: PATCH_DIR/labels_edited.laz. Points must be the same and in the same order
(do not subsample or delete points while editing; set unwanted points to -1 = ignore instead).
"""
import json
import os
import sys

import laspy
import numpy as np


def main(patch_dir, edited=None):
    edited = edited or os.path.join(patch_dir, "labels_edited.laz")
    las = laspy.read(edited)
    if "hydro_label" not in las.point_format.extra_dimension_names:
        sys.exit("edited file has no 'hydro_label' field - export it with that scalar field kept")
    new = np.asarray(las.hydro_label).astype(np.int32)
    old = np.load(os.path.join(patch_dir, "segment.npy"))
    if len(new) != len(old):
        sys.exit(f"point count changed ({len(old)} -> {len(new)}); edit labels without removing points")
    coord = np.load(os.path.join(patch_dir, "coord.npy"))
    meta = json.load(open(os.path.join(patch_dir, "meta.json")))
    local = np.vstack([las.x, las.y, las.z]).T - np.array(meta["origin"])
    if np.abs(local - coord).max() > 0.01:
        sys.exit("point order or positions differ from the patch; re-export without reordering")
    np.save(os.path.join(patch_dir, "segment.npy"), new)
    changed = int((new != old).sum())
    meta["label_status"] = "manually checked"
    meta["manual_changes"] = changed
    json.dump(meta, open(os.path.join(patch_dir, "meta.json"), "w"), indent=2)
    print(f"{patch_dir}: {changed:,} labels changed; status = manually checked")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(*sys.argv[1:3])
