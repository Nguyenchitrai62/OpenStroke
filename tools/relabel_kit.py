"""Stroke-exact relabel kit for one Viewer page (user 2026-11-23: an agent relabels, labels must sit exactly on the vector strokes).

An object is a set of PDF shapes (strokes) of the page plus a class; nothing is drawn freehand. The agent looks at pictures with a pt
grid and edits with commands; ``add`` turns a rough region into the free strokes inside it, so every label is made of real strokes.
State: <page>/relabel_state.json. ``save`` writes <page>/relabel.json (AI_Takeoff ground-truth format, polygons built from the
objects' strokes) and <page>/relabel_strokes.npz (per shape: label, oinst, ocls with openstroke.objects.HVAC_CLASSES indices: the
training target, same arrays as e12).

    py -3.12 tools/relabel_kit.py init   <page dir>                 start from the Viewer labels of e12 (once)
    py -3.12 tools/relabel_kit.py show   <page dir> [x0 y0 x1 y1]   picture -> <page>/view.png (whole page, or a box in pt)
    py -3.12 tools/relabel_kit.py list   <page dir> [x0 y0 x1 y1]   objects (id, class, bbox, length)
    py -3.12 tools/relabel_kit.py add    <page dir> <class> x,y x,y [x,y ...] [--dry]
                                         2 points = axis box, >= 3 = polygon (pt); takes the free stroke-only shapes with >= 80 % of
                                         their length inside, keeps the dominant line styles (>= 15 % of the length), makes one object
    py -3.12 tools/relabel_kit.py remove <page dir> <id> [<id> ...]
    py -3.12 tools/relabel_kit.py restore <page dir> <id> [<id> ...]   bring back removed Viewer objects (reviewer)
    py -3.12 tools/relabel_kit.py cls    <page dir> <id> <class>
    py -3.12 tools/relabel_kit.py layers <page dir>                 table of the page's PDF layers (id, name, strokes, length, labelled)
    py -3.12 tools/relabel_kit.py ductlayers <page dir> <id>[,<id>...]   the layers that hold air duct walls (labelling time only:
                                         add then takes only their strokes, save drops other strokes from objects, show highlights them)
    py -3.12 tools/relabel_kit.py note   <page dir> "<text>"
    py -3.12 tools/relabel_kit.py save   <page dir>
Classes: Duct, Elbow, "Elbow vuông", Reducer, "Chân rẽ", Tee.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets" / "e12"
CLASSES = ("Duct", "Elbow", "Elbow vuông", "Reducer", "Chân rẽ", "Tee")
HVAC_CLASSES = ("other", "Duct", "Elbow", "Elbow vuông", "Concentric Reducer", "Eccentric Reducer", "Reducer vuông tròn",
                "Chân rẽ", "Chân rẽ vuông tròn", "Tee")
TO_IDX = {"Duct": 1, "Elbow": 2, "Elbow vuông": 3, "Reducer": 4, "Chân rẽ": 7, "Tee": 9}
FROM_IDX = {1: "Duct", 2: "Elbow", 3: "Elbow vuông", 4: "Reducer", 5: "Reducer", 6: "Reducer", 7: "Chân rẽ", 8: "Chân rẽ", 9: "Tee"}
COLOR = {"Duct": "#00C853", "Elbow": "#FF6D00", "Elbow vuông": "#D500F9", "Reducer": "#2979FF", "Chân rẽ": "#C6A700", "Tee": "#FF1744"}
INSIDE, STYLE_SHARE, HATCH_MIN = 0.8, 0.15, 6


def page(d: Path):
    info = json.loads((d / "info.json").read_text(encoding="utf-8"))
    z = np.load(DATA / f"{info['stem']}.npz")
    return info, z


def state_path(d: Path) -> Path:
    return d / "relabel_state.json"


def load(d: Path) -> dict:
    p = state_path(d)
    if not p.exists():
        raise SystemExit(f"no state: run  init {d}")
    return json.loads(p.read_text(encoding="utf-8"))


def dump(d: Path, st: dict) -> None:
    state_path(d).write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")


def canon(name: str) -> str:
    n = name.strip()
    for c in CLASSES:
        if n.lower() == c.lower():
            return c
    alias = {"elbow vuong": "Elbow vuông", "chan re": "Chân rẽ", "square elbow": "Elbow vuông", "branch": "Chân rẽ"}
    if n.lower() in alias:
        return alias[n.lower()]
    raise SystemExit(f"unknown class {name!r}; use one of {CLASSES}")


def owners(st: dict, n: int) -> np.ndarray:
    o = np.full(n, -1, np.int64)
    for oid, ob in st["objects"].items():
        o[np.asarray(ob["shapes"], np.int64)] = int(oid)
    return o


def duct_mask(z, st: dict) -> np.ndarray | None:
    """Shapes on the chosen duct layers, or None when none were chosen (user 2026-11-23: PDF layers may guide labelling, never training)."""
    ids = st.get("duct_layers")
    if not ids:
        return None
    lid = z["layer_id"].astype(np.int64)
    return np.isin(lid, np.asarray(ids, np.int64))


def layers(d: Path) -> None:
    _, z = page(d)
    st = load(d)
    lid, L, names = z["layer_id"].astype(np.int64), z["length"].astype(float), z["layer_names"]
    lab = owners(st, len(L)) >= 0
    chosen = set(st.get("duct_layers") or [])
    rows = []
    for k, nm in enumerate(names):
        m = lid == k
        if m.any():
            rows.append((float(L[m].sum()), k, nm, int(m.sum()), float(L[m & lab].sum())))
    print("id  strokes  length_pt  labelled_pt  name")
    for tot, k, nm, cnt, labl in sorted(rows, reverse=True):
        print(f"{k:>3} {cnt:>8} {tot:>10.0f} {labl:>12.0f}  {nm}{'   <- duct layer' if k in chosen else ''}")


def set_duct_layers(d: Path, arg: str) -> None:
    _, z = page(d)
    st = load(d)
    ids = sorted({int(v) for v in arg.replace(" ", "").split(",") if v != ""})
    names = z["layer_names"]
    st["duct_layers"] = ids
    st["log"].append(["ductlayers", ids])
    dump(d, st)
    print("duct layers:", [f"{i}={names[i]}" for i in ids if i < len(names)])


def init(d: Path) -> None:
    info, z = page(d)
    oinst, ocls = z["oinst"], z["ocls"]
    objs = {}
    for k, inst in enumerate(sorted(set(oinst[oinst >= 0].tolist())), 1):
        sh = np.flatnonzero(oinst == inst)
        c = FROM_IDX.get(int(np.bincount(ocls[sh].clip(0)).argmax()))
        if c:
            objs[str(k)] = {"cls": c, "shapes": sh.tolist(), "src": "viewer"}
    dump(d, {"stem": info["stem"], "next": len(objs) + 1, "objects": objs, "notes": [], "log": []})
    print(f"{len(objs)} objects from the Viewer labels")


def shape_xy(z, n):
    off = z["shape_offsets"].astype(np.int64)
    seg = z["segments"].astype(float)
    owner = np.repeat(np.arange(n), np.diff(off))
    return seg, owner


def show(d: Path, box=None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    info, z = page(d)
    st = load(d)
    n = len(z["length"])
    seg, owner = shape_xy(z, n)
    own = owners(st, n)
    if box:
        x0, y0, x1, y1 = box
    else:
        x0, y0, x1, y1 = seg[:, [0, 2]].min(), seg[:, [1, 3]].min(), seg[:, [0, 2]].max(), seg[:, [1, 3]].max()
    m = (np.maximum(seg[:, 0], seg[:, 2]) >= x0) & (np.minimum(seg[:, 0], seg[:, 2]) <= x1) & \
        (np.maximum(seg[:, 1], seg[:, 3]) >= y0) & (np.minimum(seg[:, 1], seg[:, 3]) <= y1)
    w, h = x1 - x0, y1 - y0
    fig, ax = plt.subplots(figsize=(16, 16 * h / max(w, 1)) if w >= h else (16 * w / max(h, 1), 16), dpi=100)
    lines = seg.reshape(-1, 2, 2)
    free = m & (own[owner] < 0)
    dm = duct_mask(z, st)
    if dm is not None:            # unlabelled strokes on the duct layers in cyan: candidates for missing ducts
        fd = free & dm[owner]
        ax.add_collection(LineCollection(lines[free & ~fd], colors=[(0.35, 0.35, 0.35, 0.6)], linewidths=0.4))
        ax.add_collection(LineCollection(lines[fd], colors=[(0.0, 0.75, 0.85, 1.0)], linewidths=0.9))
    else:
        ax.add_collection(LineCollection(lines[free], colors=[(0.35, 0.35, 0.35, 0.8)], linewidths=0.5))
    for oid, ob in st["objects"].items():
        sel = m & (own[owner] == int(oid))
        if not sel.any():
            continue
        ax.add_collection(LineCollection(lines[sel], colors=[COLOR[ob["cls"]]], linewidths=1.6))
        pts = lines[sel].reshape(-1, 2)
        cx, cy = pts.mean(0)
        if x0 <= cx <= x1 and y0 <= cy <= y1:
            ax.text(cx, cy, oid, fontsize=7 if not box else 9, color="black", ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec=COLOR[ob["cls"]], lw=0.8, alpha=0.85))
    span = max(w, h)
    step = next(s for s in (5, 10, 20, 50, 100, 200, 500, 1000, 2000) if span / s <= 16)
    ax.set_xticks(np.arange(np.floor(x0 / step) * step, x1 + step, step))
    ax.set_yticks(np.arange(np.floor(y0 / step) * step, y1 + step, step))
    ax.grid(True, color="#4FC3F7", lw=0.4, alpha=0.6)
    ax.tick_params(labelsize=8, top=True, labeltop=True, right=True, labelright=True)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.set_aspect("equal")
    ax.set_title(f"{info['stem']}  box ({x0:.0f},{y0:.0f})-({x1:.0f},{y1:.0f}) pt  grid {step} pt  |  " +
                 "  ".join(f"{c}" for c in CLASSES) + " = green / orange / magenta / blue / olive / red;  grey = unlabelled" +
                 ("; cyan = unlabelled on a duct layer" if st.get("duct_layers") else ""), fontsize=9)
    out = d / "view.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(out.resolve())


def bbox_of(z, shapes):
    b = z["bbox"][np.asarray(shapes, np.int64)]
    return [round(float(b[:, 0].min()), 1), round(float(b[:, 1].min()), 1), round(float(b[:, 2].max()), 1), round(float(b[:, 3].max()), 1)]


def list_(d: Path, box=None) -> None:
    _, z = page(d)
    st = load(d)
    for oid, ob in sorted(st["objects"].items(), key=lambda t: int(t[0])):
        bb = bbox_of(z, ob["shapes"])
        if box and (bb[2] < box[0] or bb[0] > box[2] or bb[3] < box[1] or bb[1] > box[3]):
            continue
        print(oid, ob["cls"], bb, f"{float(z['length'][ob['shapes']].sum()):.0f}pt", len(ob["shapes"]), "shapes", ob.get("src", ""))


def parse_region(args):
    pts = np.array([[float(v) for v in a.split(",")] for a in args], float)
    if len(pts) == 2:
        (a, b), (c, e) = pts
        pts = np.array([[a, b], [c, b], [c, e], [a, e]])
    if len(pts) < 3:
        raise SystemExit("give 2 points (box) or >= 3 points (polygon) as x,y in pt")
    return pts


def select_strokes(z, poly_xy: np.ndarray, free: np.ndarray, duct: np.ndarray | None = None) -> tuple[np.ndarray, str]:
    """Shapes a region stands for: free stroke-only shapes with >= INSIDE of their length inside, dominant styles only, hatch dropped.
    Shared by ``add`` and tools/sync_from_aitakeoff.py (a polygon drawn in AI_Takeoff), so both follow one rule."""
    import shapely
    n = len(z["length"])
    seg, owner = shape_xy(z, n)
    poly = shapely.Polygon(poly_xy)
    mid = (seg[:, :2] + seg[:, 2:]) / 2
    sl = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
    ins = shapely.contains_xy(poly, mid[:, 0], mid[:, 1])
    inside_len = np.bincount(owner, weights=sl * ins, minlength=n)
    tot = np.bincount(owner, weights=sl, minlength=n)
    cand = (tot > 0) & (inside_len >= INSIDE * tot) & free & (z["type_code"] == 0)
    if duct is not None:          # chosen duct layers: only their strokes (no style vote needed)
        cand &= duct
    ids = np.flatnonzero(cand)
    if not len(ids):
        return ids, "no free strokes inside this region"
    style = [f"{tuple(np.round(z['stroke_rgb'][i], 2))}|{round(float(z['width'][i]), 2)}" for i in ids]
    by = {}
    for s, i in zip(style, ids):
        by[s] = by.get(s, 0.0) + float(tot[i])
    total = sum(by.values())
    keep_styles = set(by) if duct is not None else {s for s, v in by.items() if v >= STYLE_SHARE * total}
    keep = np.array([i for s, i in zip(style, ids) if s in keep_styles], np.int64)
    dropped = len(ids) - len(keep)
    # hatching (pilot 2026-11-23: an add box over a fitting took its hatch lines): >= HATCH_MIN short one-segment shapes in the same
    # direction are fill, not walls (the labelling rule of e6 / v3 drops hatch and fill strokes too)
    off = z["shape_offsets"].astype(np.int64)
    nseg = np.diff(off)[keep]
    first = seg[off[keep]]
    ang = np.round(np.degrees(np.arctan2(first[:, 3] - first[:, 1], first[:, 2] - first[:, 0])) % 180 / 10).astype(int) % 18
    rb = np.asarray(poly.bounds)
    short = (nseg == 1) & (tot[keep] < max(4.0, 0.6 * max(rb[2] - rb[0], rb[3] - rb[1])))
    hatch = np.zeros(len(keep), bool)
    for a in np.unique(ang[short]):
        m = short & (ang == a)
        if m.sum() >= HATCH_MIN:
            hatch |= m
    keep = keep[~hatch]
    return keep, (f"{len(keep)} shapes, {float(tot[keep].sum()):.0f} pt (dropped {dropped} shapes of minor styles, "
                  f"{int(hatch.sum())} hatch lines)")


def add(d: Path, cls: str, region: list[str], dry: bool) -> None:
    _, z = page(d)
    st = load(d)
    cls = canon(cls)
    keep, info = select_strokes(z, parse_region(region), owners(st, len(z["length"])) < 0, duct_mask(z, st))
    if not len(keep):
        print(info)
        return
    msg = f"{cls}: {info}"
    if dry:
        print("[dry]", msg)
        return
    oid = str(st["next"])
    st["next"] += 1
    st["objects"][oid] = {"cls": cls, "shapes": keep.tolist(), "src": "agent"}
    st["log"].append(["add", oid, cls, region])
    dump(d, st)
    print(f"object {oid} {msg}")


def restore(d: Path, ids: list[str]) -> None:
    """Bring back Viewer objects (ids of ``init``) that were removed; used by the reviewer to undo a wrong removal."""
    _, z = page(d)
    st = load(d)
    oinst, ocls = z["oinst"], z["ocls"]
    insts = sorted(set(oinst[oinst >= 0].tolist()))
    own = owners(st, len(z["length"]))
    for i in ids:
        if i in st["objects"]:
            print(f"object {i} is there")
            continue
        sh = np.flatnonzero(oinst == insts[int(i) - 1])
        sh = sh[own[sh] < 0]
        c = FROM_IDX.get(int(np.bincount(ocls[sh].clip(0)).argmax())) if len(sh) else None
        if c is None:
            print(f"object {i}: nothing to restore")
            continue
        st["objects"][i] = {"cls": c, "shapes": sh.tolist(), "src": "viewer"}
        st["log"].append(["restore", i])
        print(f"object {i} {c} restored ({len(sh)} shapes)")
    dump(d, st)


def restore_class(d: Path, classes: list[str], share: float = 0.8) -> None:
    """Restore removed Viewer objects of these classes whose strokes lie >= ``share`` on the chosen duct layers (reviewer, 2026-11-23:
    the hand-made GT labels every branch collar as Chân rẽ; Gemini had removed them as flex collars)."""
    _, z = page(d)
    st = load(d)
    duct = duct_mask(z, st)
    if duct is None:
        raise SystemExit("choose the duct layers first (ductlayers)")
    want = {canon(c) for c in classes}
    oinst, ocls, L = z["oinst"], z["ocls"], z["length"].astype(float)
    insts = sorted(set(oinst[oinst >= 0].tolist()))
    removed = [x[1] for x in st["log"] if x[0] == "remove" and x[1] not in st["objects"]]
    back = []
    for i in removed:
        if int(i) > len(insts):   # an object the agent added and removed again: no Viewer original
            continue
        sh = np.flatnonzero(oinst == insts[int(i) - 1])
        c = FROM_IDX.get(int(np.bincount(ocls[sh].clip(0)).argmax())) if len(sh) else None
        if c in want and L[sh][duct[sh]].sum() >= share * L[sh].sum():
            back.append(i)
    if back:
        restore(d, back)
    print(f"restored {len(back)} objects of {sorted(want)} on the duct layers")


def remove(d: Path, ids: list[str]) -> None:
    st = load(d)
    for i in ids:
        if st["objects"].pop(i, None) is None:
            print(f"no object {i}")
        else:
            st["log"].append(["remove", i])
    dump(d, st)
    print(f"{len(st['objects'])} objects left")


def setcls(d: Path, oid: str, cls: str) -> None:
    st = load(d)
    st["objects"][oid]["cls"] = canon(cls)
    st["log"].append(["cls", oid, canon(cls)])
    dump(d, st)
    print(f"object {oid} -> {canon(cls)}")


def save(d: Path) -> None:
    import shapely
    info, z = page(d)
    st = load(d)
    n = len(z["length"])
    seg, owner = shape_xy(z, n)
    label = np.zeros(n, np.uint8)
    oinst = np.full(n, -1, np.int32)
    ocls = np.zeros(n, np.int8)
    objs = []
    duct = duct_mask(z, st)
    dropped_pt = 0.0
    for k, (oid, ob) in enumerate(sorted(st["objects"].items(), key=lambda t: int(t[0]))):
        sh = np.asarray(ob["shapes"], np.int64)
        if duct is not None:      # strokes of other layers (floor, grilles, equipment, water pipes, text) are not duct walls
            dropped_pt += float(z["length"][sh[~duct[sh]]].sum())
            sh = sh[duct[sh]]
            if not len(sh):
                continue
        label[sh], oinst[sh], ocls[sh] = 1, k, TO_IDX[ob["cls"]]
        pts = seg[np.isin(owner, sh)].reshape(-1, 2)
        mp = shapely.multipoints(pts)
        if ob["cls"] == "Duct":
            g = shapely.minimum_rotated_rectangle(mp)
        else:   # fittings: an outline that follows the arcs (display in AI_Takeoff), the convex hull when that fails
            g = shapely.concave_hull(mp, ratio=0.3)
            if g.geom_type != "Polygon" or not g.is_valid or g.area < 0.5 * shapely.convex_hull(mp).area:
                g = shapely.convex_hull(mp)
        if g.geom_type != "Polygon":
            g = g.buffer(0.5)
        v = np.asarray(g.exterior.coords)[:-1]
        objs.append({"shape_name": ob["cls"], "kind": "polygon", "group": "primary", "coordinate_system": "display_top_left",
                     "vertices": [[round(float(x), 2), round(float(y), 2)] for x, y in v], "relabel_id": int(oid),
                     "source": ob.get("src", "")})
    np.savez_compressed(d / "relabel_strokes.npz", label=label, oinst=oinst, ocls=ocls)
    payload = {"name": "relabel", "note": f"stroke-exact relabel of {info['stem']}", "notes": st["notes"],
               "pages": [{"page_number": int(info["page_number"]), "objects": objs}]}
    (d / "relabel.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"saved {len(objs)} objects, {int(label.sum())} labelled shapes" +
          (f", {dropped_pt:.0f} pt off the duct layers dropped" if duct is not None else "") + f" -> {d / 'relabel.json'}")


def main(argv):
    if len(argv) < 2:
        raise SystemExit(__doc__)
    cmd, d = argv[0], Path(argv[1])
    rest = argv[2:]
    box = [float(v) for v in rest[:4]] if len(rest) >= 4 and cmd in ("show", "list") else None
    if cmd == "init":
        init(d)
    elif cmd == "show":
        show(d, box)
    elif cmd == "list":
        list_(d, box)
    elif cmd == "add":
        dry = "--dry" in rest
        rest = [r for r in rest if r != "--dry"]
        add(d, rest[0], rest[1:], dry)
    elif cmd == "remove":
        remove(d, rest)
    elif cmd == "restore":
        restore(d, rest)
    elif cmd == "restoreclass":
        restore_class(d, rest)
    elif cmd == "cls":
        setcls(d, rest[0], rest[1])
    elif cmd == "layers":
        layers(d)
    elif cmd == "ductlayers":
        set_duct_layers(d, ",".join(rest))
    elif cmd == "note":
        st = load(d)
        st["notes"].append(" ".join(rest))
        dump(d, st)
    elif cmd == "save":
        save(d)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
