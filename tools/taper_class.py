"""What a tapered HVAC fitting joins, read from the drawing (rule confirmed by the user 2026-12-23, F375).

The wide end decides: on the side of a body wider than itself it is a branch (``Chân rẽ``); closing a duct end of its own width it is a
reducer (concentric when the two ends share an axis, eccentric otherwise). Used to pre-fill the review page only: a person confirms every
class, and neither training nor prediction calls this.
"""
from __future__ import annotations

import numpy as np
from shapely import contains_xy
from shapely.geometry import LineString, Point

BRANCH, CONCENTRIC, ECCENTRIC = "Chân rẽ", "Concentric Reducer", "Eccentric Reducer"
TAPERS = (BRANCH, CONCENTRIC, ECCENTRIC)


def _ends(poly):
    """The two parallel ends -> (corner, unit direction, width) of the wide one, then its outward normal, narrow width, depth, axis offset."""
    c = np.asarray(poly.simplify(0.4).exterior.coords)[:-1]
    e = np.roll(c, -1, 0) - c
    ln = np.hypot(*e.T)
    u = e / np.maximum(ln, 1e-9)[:, None]
    best = None
    for i in range(len(c)):
        for j in range(i + 1, len(c)):
            if abs(u[i] @ u[j]) > 0.998 and min(ln[i], ln[j]) > 1.2:
                d = c[j] - c[i]
                h = abs(u[i][0] * d[1] - u[i][1] * d[0])
                # the ends of a taper face each other; of several parallel pairs the ends are the pair that differs most in width
                score = abs(ln[i] - ln[j]) / max(ln[i], ln[j])
                if h > 0.6 and (best is None or score > best[0]):
                    best = (score, i, j, h)
    if best is None:
        return None
    _, i, j, h = best
    w, n = (i, j) if ln[i] >= ln[j] else (j, i)
    mid_w, mid_n = c[w] + e[w] / 2, c[n] + e[n] / 2
    out = np.array([-u[w][1], u[w][0]])
    if out @ (mid_n - mid_w) > 0:
        out = -out
    return c[w], u[w], float(ln[w]), out, float(ln[n]), h, float(abs((mid_n - mid_w) @ u[w]))


def _hatched(seg: np.ndarray, o, u, out, wide: float) -> bool:
    """Is the area just behind the wide end filled with slanted hatching (an air box), not the few lines of a machine?"""
    d = seg[:, 1] - seg[:, 0]
    ln = np.hypot(*d.T)
    slant = np.abs(d @ u) / np.maximum(ln, 1e-9)
    mid = seg.mean(1) - o
    a, b = mid @ u, mid @ out
    depth = max(0.5 * wide, 5.0)
    n = ((slant > 0.15) & (slant < 0.985) & (ln > 1.0) & (b > 0.3) & (b < depth) & (a > -0.1 * wide) & (a < 1.1 * wide)).sum()
    return bool(n >= 6)


def taper_class(poly, seg: np.ndarray, bodies: list = ()) -> dict | None:
    """``seg`` (n, 2, 2): drawn segments near ``poly``; ``bodies``: polygons already known as ducts or fittings.
    -> {class or None when the drawing does not settle it, ...}; None when the shape has no two parallel ends."""
    r = _ends(poly)
    if r is None:
        return None
    o, u, wide, out, narrow, _, off = r
    ratio, off = wide / max(narrow, 1e-9), off / max((wide - narrow) / 2, 1e-9)
    info = {"class": None, "ratio": round(ratio, 3), "off": round(min(off, 99), 2), "body": "", "past": 0.0}
    if ratio < 1.03:
        return info
    limit = max(0.4, 0.08 * wide)
    state = None
    # 1. a known duct behind the wide end: compare its width there with the width of the end
    probe = LineString([o + out * 1.0 - u * 30 * wide, o + out * 1.0 + u * 31 * wide])
    centre = Point(*(o + u * wide / 2 + out * 1.0))
    for b in bodies:
        if b.intersects(centre):
            for part in getattr(b.intersection(probe), "geoms", [b.intersection(probe)]):
                if part.length and part.distance(centre) < 0.05:
                    t = (np.asarray(part.coords) - o) @ u
                    past = max(-t.min(), t.max() - wide)
                    if state is None or past > info["past"]:
                        state, info["body"], info["past"] = ("wider" if past > limit else "same"), "label", float(past)
    # 2. otherwise the drawn lines: walls that start at both corners mean the same width, an end line running past means wider
    if state is None:
        a, b = (seg - o) @ u, (seg - o) @ out
        iv = np.sort(a[(np.abs(b) < 0.5).all(1)], 1)
        lo, hi = 0.0, wide
        for _ in range(6):
            for s, t in iv:
                if s < lo - 0.2 and t >= lo - 0.5:
                    lo = s
                if t > hi + 0.2 and s <= hi + 0.5:
                    hi = t
        past = max(-lo, hi - wide)
        ln = np.hypot(*(seg[:, 1] - seg[:, 0]).T)
        straight = (np.abs((seg[:, 1] - seg[:, 0]) @ out) / np.maximum(ln, 1e-9) > 0.95) & (b.max(1) > 1.0)
        near = np.abs(b).argmin(1)
        row = np.arange(len(a))
        tol = min(0.6, 0.06 * wide + 0.15)
        wall = [bool((straight & (np.abs(b[row, near]) < 0.8) & (np.abs(a[row, near] - t) < tol)).any()) if len(a) else False for t in (0.0, wide)]
        info["past"] = float(past)
        if all(wall):
            state = "same"
        elif past > limit:
            state = "wider"
        info["body"] = "hatched" if _hatched(seg, o, u, out, wide) else "lines"
    info["past"] = round(info["past"] / wide, 3)
    info["state"] = state
    if state == "wider" and (0.8 <= off <= 1.25 or info["body"] != "lines"):
        info["class"] = BRANCH
    elif state == "same":
        info["class"] = CONCENTRIC if off < 0.35 else ECCENTRIC if 0.8 <= off <= 1.25 else None
    return info


def round_mark(poly, seg: np.ndarray) -> bool:
    """The square-to-round mark: on a plain quadrilateral, two lines from the corners of one end meet at the middle of the other end."""
    c = np.asarray(poly.simplify(0.4).exterior.coords)[:-1]
    if len(c) != 4 or not len(seg):
        return False
    side = np.hypot(*(np.roll(c, -1, 0) - c).T)
    size = np.sqrt(poly.area)
    tol = min(0.5, 0.08 * size)
    if side.min() < max(0.33 * side.max(), 6 * tol):
        return False
    # a hatched duct also has lines from corner to middle, among many others
    mid, ln = seg.mean(1), np.hypot(*(seg[:, 1] - seg[:, 0]).T)
    if (contains_xy(poly.buffer(-0.08 * size), mid[:, 0], mid[:, 1]) & (ln > 0.35 * size)).sum() > 7:
        return False
    for i in range(4):
        a, b, far = c[i], c[(i + 1) % 4], (c[(i + 2) % 4] + c[(i + 3) % 4]) / 2
        hit = []
        for corner in (a, b):
            d0 = np.hypot(*(seg - corner).transpose(2, 0, 1))
            d1 = np.hypot(*(seg[:, ::-1] - far).transpose(2, 0, 1))
            hit.append(bool(((d0 < tol) & (d1 < 2 * tol)).any()))
        if all(hit):
            return True
    return False


def suggest_class(cls: str, poly, seg: np.ndarray, bodies: list = ()) -> str:
    """The class to pre-fill for a review: ``cls`` unless the drawing clearly says otherwise. Checked against the user's own decisions."""
    if cls == "Duct":
        return CONCENTRIC if round_mark(poly, seg) else cls
    if cls not in TAPERS:
        return cls
    t = taper_class(poly, seg, bodies)
    if t is None:
        return cls
    slanted = 0.8 <= t["off"] <= 1.25
    if t["ratio"] < 1.03:
        return CONCENTRIC if cls == BRANCH and round_mark(poly, seg) else cls
    if t.get("state") == "wider" and t["ratio"] >= 1.1 and slanted and cls == ECCENTRIC:
        return BRANCH
    if t.get("state") == "same" and cls == ECCENTRIC and t["off"] < 0.35:
        return CONCENTRIC
    return cls
