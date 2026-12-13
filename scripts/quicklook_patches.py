"""Class counts + a top-view / side-view picture of every patch (no GUI needed).

  python scripts/quicklook_patches.py /ddn/.../pointcept/hydro_struct  /ddn/.../outputs/quicklook
"""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = ["#c8b48c", "#1f77b4", "#d62728", "#ff7f0e", "#9467bd", "#7f7f7f", "#2ca02c", "#bcbcbc"]


def main(root, out):
    os.makedirs(out, exist_ok=True)
    rows = []
    for d in sorted(glob.glob(os.path.join(root, "*", "*"))):
        if not os.path.exists(os.path.join(d, "segment.npy")):
            continue
        xyz = np.load(os.path.join(d, "coord.npy"))
        seg = np.load(os.path.join(d, "segment.npy"))
        meta = json.load(open(os.path.join(d, "meta.json")))
        names = meta["classes"]
        cnt = np.bincount(seg[seg >= 0], minlength=len(names))
        rows.append((os.path.basename(d), meta["split"], len(seg), cnt, names))

        rng = np.random.default_rng(0)
        keep = rng.choice(len(seg), min(len(seg), 150_000), replace=False)
        keep = keep[np.argsort(xyz[keep, 2])]                   # draw low points first
        fig, ax = plt.subplots(1, 2, figsize=(14, 6.5), gridspec_kw={"width_ratios": [1, 1.4]})
        for c in range(len(names)):
            m = keep[seg[keep] == c]
            if len(m) == 0:
                continue
            s = 0.3 if names[c] in ("ground", "other", "vegetation", "building") else 2.0
            ax[0].scatter(xyz[m, 0], xyz[m, 1], s=s, c=COLORS[c % len(COLORS)], label=f"{names[c]} ({cnt[c]:,})", linewidths=0)
            band = m[np.abs(xyz[m, 1]) < 5]                   # 10 m wide strip through the crossing
            ax[1].scatter(xyz[band, 0], xyz[band, 2], s=max(s, 1), c=COLORS[c % len(COLORS)], linewidths=0)
        ax[0].set_aspect("equal"); ax[0].set_title(f"{os.path.basename(d)} - top view (m from crossing)")
        ax[0].axhline(-5, color="k", lw=0.5, ls="--"); ax[0].axhline(5, color="k", lw=0.5, ls="--")
        ax[0].legend(markerscale=6, fontsize=8, loc="upper right")
        ax[1].set_title("side view of the strip between the dashed lines (x vs height)")
        ax[1].set_xlabel("x (m)"); ax[1].set_ylabel("height relative to patch median (m)")
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"{os.path.basename(d)}.png"), dpi=110)
        plt.close(fig)

    names = rows[0][4]
    print(f"{'patch':18s} {'split':6s} {'points':>9s} " + " ".join(f"{n[:9]:>9s}" for n in names))
    for name, split, n, cnt, _ in rows:
        print(f"{name:18s} {split:6s} {n:9,d} " + " ".join(f"{v:9,d}" for v in cnt))
    print(f"\npictures: {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
