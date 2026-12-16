"""Review picture and counts for a relabelled page: old e12 labels vs relabel_strokes.npz (tools/relabel_kit.py save).

    green = labelled in both | blue = added by the relabel | red = removed by the relabel | grey = unlabelled in both
Optional box (pt) to zoom. Writes <page>/diff.png (or diff_<x0>_<y0>.png) and prints the length added / removed.

    py -3.12 tools/relabel_diff.py <page dir> [x0 y0 x1 y1]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "datasets" / "e12"


def main(d, *box):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    d = Path(d)
    info = json.loads((d / "info.json").read_text(encoding="utf-8"))
    z = np.load(DATA / f"{info['stem']}.npz")
    new = np.load(d / "relabel_strokes.npz")["label"] > 0
    old = z["label"] > 0
    L = z["length"].astype(float)
    off = z["shape_offsets"].astype(np.int64)
    seg = z["segments"].astype(float)
    owner = np.repeat(np.arange(len(L)), np.diff(off))
    kind = np.where(old & new, 0, np.where(new, 1, np.where(old, 2, 3)))
    stats = {"kept_pt": L[kind == 0].sum(), "added_pt": L[kind == 1].sum(), "removed_pt": L[kind == 2].sum()}
    if box:
        x0, y0, x1, y1 = map(float, box)
    else:   # the labelled area (old or new), with a margin
        m = (old | new)[owner]
        s2 = seg[m] if m.any() else seg
        x0, y0, x1, y1 = s2[:, [0, 2]].min() - 10, s2[:, [1, 3]].min() - 10, s2[:, [0, 2]].max() + 10, s2[:, [1, 3]].max() + 10
    w, h = x1 - x0, y1 - y0
    fig, ax = plt.subplots(figsize=(18, 18 * h / max(w, 1)), dpi=100)
    lines = seg.reshape(-1, 2, 2)
    for k, c, lw in ((3, (0.6, 0.6, 0.6, 0.5), 0.3), (0, (0.0, 0.7, 0.3, 1), 0.9), (1, (0.1, 0.4, 1.0, 1), 1.4), (2, (1.0, 0.1, 0.2, 1), 1.4)):
        m = kind[owner] == k
        if m.any():
            ax.add_collection(LineCollection(lines[m], colors=[c], linewidths=lw))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.set_aspect("equal")
    ax.set_title(f"{info['stem']}  kept {stats['kept_pt']:,.0f} pt (green)  added {stats['added_pt']:,.0f} pt (blue)  "
                 f"removed {stats['removed_pt']:,.0f} pt (red)", fontsize=12)
    out = d / ("diff.png" if not box else f"diff_{int(x0)}_{int(y0)}.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps({k: round(v) for k, v in stats.items()}), out)


if __name__ == "__main__":
    main(*sys.argv[1:])
