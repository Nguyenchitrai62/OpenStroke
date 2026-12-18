"""Object F2 printed at the end of training, from the model alone (user 2026-11-19: the log must carry the object numbers, no files sent).

Needs only the val pages' own arrays (``label``, ``length``, ``oinst`` / ``ocls`` of e11 / e12) and the model's outputs; no AI_Takeoff logic, no
score pack, no GT class used to build or name objects. Two protocols, both IoU >= 0.5 on stroke / piece length, one match per object:

- ``strokes``: objects = connected components of the strokes the model picks (p >= checkpoint threshold) along its same-object links
  (sigmoid >= LINK); matched without class (the stroke model has no class head). GT objects = ``oinst`` of the pipe strokes.
- ``pieces`` (OpenStroke34): objects = pipe pieces (p >= PIECE_THR) along same-object links (>= LINK) between pieces of the same predicted
  class, named by their length-majority class; matched WITH class on GT pages, without on Viewer pages (their class is not learned, F162).
  GT objects with no candidate piece count as missed (same as research/probes/piece_object_probe.py).
"""

import numpy as np

LINK = 0.5
PIECE_THR = 0.5
MATCH_IOU = 0.5


def _components(n: int, e: np.ndarray) -> np.ndarray:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    e = np.asarray(e, np.int64).reshape(-1, 2)
    _, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
    return lab


def match(pred: np.ndarray, pred_cls: np.ndarray | None, gt: np.ndarray, gt_cls: np.ndarray | None, length: np.ndarray,
          n_gt: int | None = None) -> np.ndarray:
    """-> [matched, predicted, gt]. ``pred`` / ``gt``: object id per element (-1 none); ``*_cls``: class per element (None = class-free;
    an object takes its length-majority class). ``n_gt``: GT objects on the page when some have no element here (counted as missed)."""
    L = np.asarray(length, float)
    pids, gids = np.unique(pred[pred >= 0]), np.unique(gt[gt >= 0])
    n_g = max(len(gids), n_gt or 0)
    if not len(pids) or not len(gids):
        return np.array([0, len(pids), n_g], float)

    def size_cls(lab, cls, ids):
        size = {int(i): float(L[lab == i].sum()) for i in ids}
        if cls is None:
            return size, {int(i): 0 for i in ids}
        c = np.where(cls >= 0, cls, 0)
        return size, {int(i): int(np.bincount(c[lab == i], weights=L[lab == i]).argmax()) for i in ids}

    lp, cp = size_cls(pred, pred_cls, pids)
    lg, cg = size_cls(gt, gt_cls, gids)
    both = (pred >= 0) & (gt >= 0)
    base = int(gt.max()) + 1
    u, inv = np.unique(pred[both].astype(np.int64) * base + gt[both], return_inverse=True)
    inter = np.bincount(inv, weights=L[both])
    cand = []
    for k, a in zip(u, inter):
        p, g = int(k // base), int(k % base)
        iou = a / max(lp[p] + lg[g] - a, 1e-9)
        if iou >= MATCH_IOU and cp[p] == cg[g]:
            cand.append((iou, p, g))
    used_p, used_g, tp = set(), set(), 0
    for _, p, g in sorted(cand, reverse=True):
        if p in used_p or g in used_g:
            continue
        used_p.add(p)
        used_g.add(g)
        tp += 1
    return np.array([tp, len(pids), n_g], float)


def gt_objects(page) -> tuple[np.ndarray, int]:
    """(GT object id per page shape or -1, number of GT objects): ``oinst`` of the pipe strokes whose object has a class. FIRE / PLUMBING
    pages (fire1, thin1, F213) have no HVAC class (``ocls`` 0): every true stroke with a GT line object counts."""
    oinst = getattr(page, "oinst", None)
    if oinst is None:
        return None, 0
    ocls = getattr(page, "ocls", None)
    if getattr(page, "mode", "hvac") != "hvac":
        ocls = None
    ok = (page.label > 0) & (oinst >= 0) & ((ocls > 0) if ocls is not None else True)
    g = np.where(ok, oinst, -1)
    return g, int(len(np.unique(g[g >= 0])))


def _filter_min_len(lab: np.ndarray, length: np.ndarray, min_len: float) -> np.ndarray:
    """Drop connected components / GT objects whose total stroke length is below ``min_len`` pt."""
    if min_len <= 0.0:
        return lab
    m = lab >= 0
    if not m.any():
        return lab
    _, inv = np.unique(lab[m], return_inverse=True)
    sums = np.bincount(inv, weights=np.asarray(length, float)[m])
    bad = sums < float(min_len)
    if not bad.any():
        return lab
    out = lab.copy()
    idx = np.flatnonzero(m)
    out[idx[bad[inv]]] = -1
    return out


def has_micro_objects(pages, min_len: float = 50.0, frac: float = 0.25) -> bool:
    """True when at least ``frac`` of GT objects across ``pages`` are micro-stubs shorter than ``min_len`` pt."""
    tot = micro = 0
    for p in pages:
        g, n_g = gt_objects(p)
        if g is None or n_g == 0:
            continue
        m = g >= 0
        _, inv = np.unique(g[m], return_inverse=True)
        sums = np.bincount(inv, weights=np.asarray(p.length, float)[m])
        tot += len(sums)
        micro += int((sums < float(min_len)).sum())
    return tot > 0 and (micro / tot) >= float(frac)


def stroke_counts(page, prob: np.ndarray, thr: float, edges: tuple | None, link: float = LINK,
                  signed: bool = False, min_len: float = 0.0) -> np.ndarray | None:
    """Strokes protocol for one page; ``edges`` = (E, 2) page positions and their same-object logits (predict_page edge_out).
    With ``signed=True`` uses the H142 signed mutex graph partition (openstroke.stroke_groups.stroke_instances) instead of CC.
    With ``min_len > 0`` filters both GT and predicted objects below ``min_len`` pt (F353 diagnostic for micro-stub datasets)."""
    g, _ = gt_objects(page)
    if g is None:
        return None
    n = len(prob)
    pick = prob >= thr
    if edges is not None and len(edges[0]):
        e, z = edges
        if signed:
            from .stroke_groups import stroke_instances

            pred = stroke_instances(prob, thr, e, z)
            if min_len > 0.0:
                g = _filter_min_len(g, page.length, min_len)
                pred = _filter_min_len(pred, page.length, min_len)
            return match(pred, None, g, None, page.length)
        keep = (1.0 / (1.0 + np.exp(-np.asarray(z, float))) >= link) & pick[e[:, 0]] & pick[e[:, 1]]
        lab = _components(n, e[keep])
    else:   # no link head: each picked stroke is its own object
        lab = np.arange(n)
    pred = np.where(pick, lab, -1)
    if min_len > 0.0:
        g = _filter_min_len(g, page.length, min_len)
        pred = _filter_min_len(pred, page.length, min_len)
    return match(pred, None, g, None, page.length)


def group_counts_6class(
    page,
    prob: np.ndarray,
    thr: float,
    inst: np.ndarray,
    cids: np.ndarray,
    cprobs: np.ndarray,
    by_class: dict[str, np.ndarray] | None = None,
) -> np.ndarray | None:
    """OpenStroke41 end-to-end 6-class HVAC object matching (length IoU >= 0.5 AND same 6-class, 0 AI_Takeoff logic).

    - Predicted clusters with argmax == 0 ('none', FP rejection) or 7 ('Tee', out of 6-class scope) are dropped.
    - GT objects of class 9 ('Tee') are excluded from 6-class scope; class 8 ('Chân rẽ vuông tròn') merges into 6 ('Chân rẽ').
    - GT objects of class 6 ('Reducer vuông tròn' / Viewer bare Reducer) match EITHER Concentric (4) OR Eccentric (5)
      via exact ``resolve_any_reducer`` semantics.
    """
    from .objects import HVAC_TO_OBJ8, OBJ8_CLASSES
    from .objects import ANY_REDUCER

    oinst = getattr(page, "oinst", None)
    ocls = getattr(page, "ocls", None)
    if oinst is None or ocls is None:
        return None

    L = np.asarray(page.length, float)
    # Build GT 6-class objects (excluding Tee=9 and background=0)
    gt_ok = (page.label > 0) & (oinst >= 0) & (ocls > 0) & (ocls != 9)
    gt = np.where(gt_ok, oinst, -1)
    gids = np.unique(gt[gt >= 0])
    gt_cls_of: dict[int, int] = {}
    any_red_ids: set[int] = set()
    for gi in gids:
        m = gt == gi
        # Length-majority raw HVAC class
        raw_c = int(np.bincount(ocls[m], weights=L[m]).argmax())
        if raw_c == ANY_REDUCER:
            any_red_ids.add(int(gi))
            gt_cls_of[int(gi)] = 4   # default Concentric unless matched by Eccentric
        else:
            gt_cls_of[int(gi)] = int(HVAC_TO_OBJ8[raw_c])

    # Build predicted 6-class objects (drop none=0 and Tee=7)
    pick = (prob >= thr) & (inst >= 0)
    cid_to_cls = {}
    if len(cids):
        arg = np.asarray(cprobs).argmax(1)
        for cid, k in zip(cids, arg):
            k = int(k)
            if 1 <= k <= 6:   # the 6 product HVAC classes
                cid_to_cls[int(cid)] = k
    pred = np.full(len(prob), -1, np.int64)
    pred_cls_of: dict[int, int] = {}
    if pick.any() and cid_to_cls:
        u_in = np.unique(inst[pick])
        for cid in u_in:
            k = cid_to_cls.get(int(cid))
            if k is not None:
                pred[pick & (inst == cid)] = int(cid)
                pred_cls_of[int(cid)] = k

    # Resolve ANY_REDUCER GT objects against predicted Concentric (4) or Eccentric (5)
    for gi in any_red_ids:
        sel = (gt == gi) & (pred >= 0)
        if not sel.any():
            continue
        up, inv = np.unique(pred[sel], return_inverse=True)
        sh = np.bincount(inv, weights=L[sel])
        for idx in np.argsort(-sh):
            pc = pred_cls_of[int(up[idx])]
            if pc in (4, 5):
                gt_cls_of[int(gi)] = pc
                break

    pids = np.unique(pred[pred >= 0])
    lp = {int(i): float(L[pred == i].sum()) for i in pids}
    lg = {int(i): float(L[gt == i].sum()) for i in gids}

    both = (pred >= 0) & (gt >= 0)
    cand = []
    if both.any():
        base = int(gt.max()) + 1
        u, inv = np.unique(pred[both].astype(np.int64) * base + gt[both], return_inverse=True)
        inter = np.bincount(inv, weights=L[both])
        for k, a in zip(u, inter):
            p_i, g_i = int(k // base), int(k % base)
            if pred_cls_of[p_i] != gt_cls_of[g_i]:
                continue
            iou = a / max(lp[p_i] + lg[g_i] - a, 1e-9)
            if iou >= MATCH_IOU:
                cand.append((iou, p_i, g_i))

    used_p, used_g = set(), set()
    tp_cls: dict[int, int] = {}
    for _, p_i, g_i in sorted(cand, reverse=True):
        if p_i in used_p or g_i in used_g:
            continue
        used_p.add(p_i)
        used_g.add(g_i)
        c = gt_cls_of[g_i]
        tp_cls[c] = tp_cls.get(c, 0) + 1

    if by_class is not None:
        for k in range(1, 7):
            cname = OBJ8_CLASSES[k]
            pr_k = sum(1 for v in pred_cls_of.values() if v == k)
            gt_k = sum(1 for v in gt_cls_of.values() if v == k)
            tp_k = tp_cls.get(k, 0)
            by_class[cname] = by_class.get(cname, np.zeros(3, float)) + np.array([tp_k, pr_k, gt_k], float)

    return np.array([len(used_g), len(pids), len(gids)], float)


def object_counts_multiclass(
    page,
    prob: np.ndarray,
    thr: float,
    edges: tuple | None,
    oprob: np.ndarray,
    class_names: list[str] | tuple[str, ...] | None = None,
    by_class: dict[str, np.ndarray] | None = None,
    signed: bool = True,
    link: float = LINK,
    other_thr: float = 0.50,
) -> np.ndarray | None:
    """OpenStroke67-Poly dynamic K-class end-to-end object matching (IoU >= 0.5 AND pred_cls == gt_cls, 0 hardcoded classes).

    - Clusters foreground strokes (`prob >= thr`) using H142 signed mutex partition (`signed=True`) or CC (`>= link`).
    - Votes each predicted cluster's class by length-weighted mean of `oprob` (`(N, K_obj)`, `0 = other`); drops clusters
      with `p_other >= other_thr` (built-in object-level FP rejection) and picks `1 + argmax(p[1:])` otherwise.
    - Matches against GT objects (`label > 0 & oinst >= 0 & ocls > 0`) requiring BOTH `IoU >= MATCH_IOU` and exact
      integer class equality `pred_cls == gt_cls` (works for ANY dataset and ANY `K_obj >= 2`).
    """
    oinst = getattr(page, "oinst", None)
    ocls = getattr(page, "ocls", None)
    if oinst is None or ocls is None or oprob is None or np.asarray(oprob).ndim != 2 or oprob.shape[1] < 2:
        return None

    op = np.asarray(oprob, dtype=np.float64)
    k_obj = int(op.shape[1])
    L = np.asarray(page.length, dtype=np.float64)
    oc = np.asarray(ocls, dtype=np.int64)

    # GT objects: positive strokes with valid oinst and 1 <= ocls < k_obj
    gt_ok = (page.label > 0) & (oinst >= 0) & (oc > 0) & (oc < k_obj)
    gt = np.where(gt_ok, oinst, -1)
    gids = np.unique(gt[gt >= 0])
    gt_cls_of: dict[int, int] = {}
    for gi in gids:
        m = gt == gi
        gt_cls_of[int(gi)] = int(np.bincount(oc[m], weights=L[m], minlength=k_obj).argmax())

    # Predicted clusters from stroke prob + edges
    n = len(prob)
    pick = np.asarray(prob) >= float(thr)
    if edges is not None and len(edges[0]):
        e, z = edges
        if signed:
            from .stroke_groups import stroke_instances

            raw_lab = stroke_instances(prob, thr, e, z)
        else:
            keep = (1.0 / (1.0 + np.exp(-np.clip(np.asarray(z, float), -20.0, 20.0))) >= link) & pick[e[:, 0]] & pick[e[:, 1]]
            raw_lab = np.where(pick, _components(n, e[keep]), -1)
    else:
        raw_lab = np.where(pick, np.arange(n, dtype=np.int64), -1)

    pred = np.full(n, -1, dtype=np.int64)
    pred_cls_of: dict[int, int] = {}
    valid_c = raw_lab >= 0
    if valid_c.any():
        u_c, inv_c = np.unique(raw_lab[valid_c], return_inverse=True)
        w_c = np.maximum(L[valid_c], 1e-6)
        w_sum = np.maximum(np.bincount(inv_c, weights=w_c, minlength=len(u_c)), 1e-9)
        votes = np.zeros((len(u_c), k_obj), dtype=np.float64)
        for ck in range(k_obj):
            votes[:, ck] = np.bincount(inv_c, weights=op[valid_c, ck] * w_c, minlength=len(u_c)) / w_sum
        fg_win = 1 + votes[:, 1:].argmax(axis=1)
        win = np.where(votes[:, 0] >= float(other_thr), 0, fg_win)
        keep_cid = {int(cid): int(ck) for cid, ck in zip(u_c, win) if int(ck) > 0}
        if keep_cid:
            idx_v = np.flatnonzero(valid_c)
            for pos_i, cid in zip(idx_v, raw_lab[valid_c]):
                ck = keep_cid.get(int(cid))
                if ck is not None:
                    pred[pos_i] = int(cid)
            pred_cls_of = keep_cid

    pids = np.unique(pred[pred >= 0])
    lp = {int(i): float(L[pred == i].sum()) for i in pids}
    lg = {int(i): float(L[gt == i].sum()) for i in gids}

    both = (pred >= 0) & (gt >= 0)
    cand = []
    if both.any():
        base = int(gt.max()) + 1
        u, inv = np.unique(pred[both].astype(np.int64) * base + gt[both], return_inverse=True)
        inter = np.bincount(inv, weights=L[both])
        for k, a in zip(u, inter):
            p_i, g_i = int(k // base), int(k % base)
            if pred_cls_of[p_i] != gt_cls_of[g_i]:
                continue
            iou = a / max(lp[p_i] + lg[g_i] - a, 1e-9)
            if iou >= MATCH_IOU:
                cand.append((iou, p_i, g_i))

    used_p, used_g = set(), set()
    tp_cls: dict[int, int] = {}
    for _, p_i, g_i in sorted(cand, reverse=True):
        if p_i in used_p or g_i in used_g:
            continue
        used_p.add(p_i)
        used_g.add(g_i)
        c = gt_cls_of[g_i]
        tp_cls[c] = tp_cls.get(c, 0) + 1

    if by_class is not None:
        names = list(class_names) if (class_names and len(class_names) >= k_obj) else [f"class_{k}" for k in range(k_obj)]
        for k in range(1, k_obj):
            cname = str(names[k])
            pr_k = sum(1 for v in pred_cls_of.values() if v == k)
            gt_k = sum(1 for v in gt_cls_of.values() if v == k)
            tp_k = tp_cls.get(k, 0)
            by_class[cname] = by_class.get(cname, np.zeros(3, float)) + np.array([tp_k, pr_k, gt_k], float)

    return np.array([len(used_g), len(pids), len(gids)], float)


def piece_counts(page, q: dict, link: float = LINK, thr: float = PIECE_THR, gt_fg: bool = False, gt_link: bool = False,
                 gt_cls: bool = False, same_cls: bool = True, signed_links: bool = False,
                 by_class: dict | None = None) -> np.ndarray | None:
    """Pieces protocol for one page; ``q`` = merge_pieces output (rows = npz piece rows). The ``gt_*`` switches put the label in place of one
    model output (pipe pieces / links / classes) and ``same_cls=False`` joins across predicted classes: diagnosis of which step fails
    (labels only score here, they never reach training)."""
    pc = page.pieces
    if pc is None:
        return None
    _, n_gt = gt_objects(page)
    order = np.argsort(pc["pid"])
    rows = pc["pid"][order]
    at = order[np.searchsorted(rows, q["pid"])]                       # page piece index of each output row
    P = len(pc["pid"])
    fg = np.zeros(P)
    fg[at] = q["fg"]
    cls = np.full(P, -1, np.int64)
    pcl = np.asarray(q["cls"], float).copy()
    if pcl.shape[1] > 1:
        pcl[:, 0] = -1.0                                              # class 0 = background, never a name
    if len(at):
        cls[at] = pcl.argmax(1)
    gfg = pc["pfg"].astype(bool) & (pc["pinst"] >= 0)
    gcls = pc["pcls"].astype(np.int64)
    viewer = page.stem.startswith("vw_") or (gfg.any() and not (gcls[gfg] > 0).any())
    on = gfg.copy() if gt_fg else fg >= thr
    if gt_cls and not viewer:
        cls = np.where(gcls > 0, gcls, cls)
    lab = np.arange(P)
    if len(q["pe"]):
        a = order[np.searchsorted(rows, q["pe"][:, 0])]
        b = order[np.searchsorted(rows, q["pe"][:, 1])]
        eligible = on[a] & on[b]
        if same_cls:
            eligible &= cls[a] == cls[b]
        pairs = np.c_[a, b]
        if signed_links:
            from .stroke_groups import mutex_components

            if gt_link or link != LINK:
                raise ValueError("Signed decoding uses the model logits at a fixed decision boundary of zero")
            lab = mutex_components(P, pairs[eligible], np.asarray(q["plink"])[eligible])
        else:
            if gt_link:
                ok = gfg[a] & gfg[b] & (pc["pinst"][a] == pc["pinst"][b])
            else:
                ok = 1.0 / (1.0 + np.exp(-np.asarray(q["plink"], float))) >= link
            lab = _components(P, pairs[eligible & ok])
    pred = np.where(on, lab, -1)
    gt = np.where(gfg & ((gcls > 0) | viewer), pc["pinst"], -1)
    if by_class is not None:
        if viewer or not same_cls:
            raise ValueError("Per-class breakdown requires labelled GT and within-class components")
        item_gt, _ = gt_objects(page)
        for k in np.union1d(np.union1d(cls[on], gcls[gfg]), page.ocls[page.label > 0]):
            if k <= 0:
                continue
            # Item and piece assignment can cover different GT IDs. Keep their union per class.
            ids = np.union1d(item_gt[(item_gt >= 0) & (page.ocls == k)], gt[(gt >= 0) & (gcls == k)])
            by_class[int(k)] = match(np.where(cls == k, pred, -1), None, np.where(gcls == k, gt, -1), None, pc["plen"], len(ids))
    return match(pred, None if viewer else cls, gt, None if viewer else gcls, pc["plen"], n_gt)


def group_of(stem: str) -> str:
    return "Viewer" if stem.startswith("vw_") else "GT"


def f2(c) -> tuple[float, float, float]:
    p, r = c[0] / max(c[1], 1), c[0] / max(c[2], 1)
    return 5 * p * r / max(4 * p + r, 1e-9), p, r


def summarize(per_page: dict[str, np.ndarray], groups: dict[str, str] | None = None) -> dict:
    """{group: {f2, precision, recall, matched, predicted, gt, pages}} plus 'all', micro over pages. ``groups``: {stem: group name}
    instead of GT / Viewer (the cohorts of a FIRE / PLUMBING dataset, F213)."""
    out = {}
    if groups:
        named = [(g, lambda s, g=g: groups.get(s) == g) for g in sorted(set(groups.values()))]
    else:
        named = [("GT", lambda s: group_of(s) == "GT"), ("Viewer", lambda s: group_of(s) == "Viewer")]
    for name, keep in (*named, ("all", lambda s: True)):
        pages = [s for s in per_page if keep(s)]
        if not pages:
            continue
        c = np.sum([per_page[s] for s in pages], 0)
        a, p, r = f2(c)
        out[name] = {"f2": round(a, 4), "precision": round(p, 4), "recall": round(r, 4), "matched": int(c[0]), "predicted": int(c[1]),
                     "gt": int(c[2]), "pages": len(pages)}
    return out


def thin_line_counts(page, prob: np.ndarray, thr: float, npz_path) -> np.ndarray | None:
    """Collinear pipe-length Object F2 for FIRE / PLUMBING pages via ``line_decoder.decode_lines`` (no SQLite, 0 layers).

    Reconstructs predicted pipe Lines from ``prob >= thr`` and reference GT Lines from ``label > 0`` on the same page
    (Oracle line_decoder fidelity vs SQLite GT: 0.990 FIRE / 0.961 PLUMBING) and returns
    ``[cov_gt_len, cov_pred_len, total_pred_len, total_gt_len]`` (pt) using AI_Takeoff's exact collinear tolerances
    (FIRE: 2 deg / 1.5 pt; PLUMBING: 10 deg / 2.0 pt).
    """
    from pathlib import Path

    from .line_decoder import _collinear_covered_length, _seg_dir_len, decode_lines
    from .relabel import page_segments_of

    mode = getattr(page, "mode", "hvac")
    if mode not in ("fire", "plumbing"):
        return None
    p = Path(npz_path)
    if not p.exists():
        return None
    with np.load(p) as z:
        if "segments" not in z.files or "shape_offsets" not in z.files or "label" not in z.files:
            return None
        segs = page_segments_of(z)
        y = np.asarray(z["label"], dtype=np.float64)
    n_shapes = len(y)
    full_prob = np.zeros(n_shapes, dtype=np.float64)
    idx = np.asarray(page.index, dtype=np.int64)
    ok = (idx >= 0) & (idx < n_shapes)
    full_prob[idx[ok]] = np.asarray(prob, dtype=np.float64)[ok]

    pred_lines = decode_lines(segs, full_prob, thr, mode=mode)["lines"]
    gt_lines = decode_lines(segs, y, 0.5, mode=mode)["lines"]

    def _to_arr(lines):
        rows = []
        for o in lines:
            v = o.get("vertices") or []
            if len(v) >= 2:
                for a, b in zip(v[:-1], v[1:]):
                    rows.append([a[0], a[1], b[0], b[1]])
        return np.asarray(rows, np.float64).reshape(-1, 4) if rows else np.zeros((0, 4), np.float64)

    P, G = _to_arr(pred_lines), _to_arr(gt_lines)
    _, Lp = _seg_dir_len(P) if len(P) else (np.zeros((0, 2)), np.zeros(0))
    _, Lg = _seg_dir_len(G) if len(G) else (np.zeros((0, 2)), np.zeros(0))
    ang = 10.0 if mode == "plumbing" else 2.0
    ptol = 2.0 if mode == "plumbing" else 1.5
    cov_g = _collinear_covered_length(G, P, angle_deg=ang, perp_tol=ptol)
    cov_p = _collinear_covered_length(P, G, angle_deg=ang, perp_tol=ptol)
    return np.array([cov_g, cov_p, float(Lp.sum()), float(Lg.sum())], dtype=np.float64)


def line_f2(c) -> tuple[float, float, float]:
    """(F2, precision, recall) from ``[cov_gt, cov_pred, tot_pred, tot_gt]``."""
    p = float(c[1]) / max(float(c[2]), 1e-9)
    r = float(c[0]) / max(float(c[3]), 1e-9)
    return 5.0 * p * r / max(4.0 * p + r, 1e-9), p, r


def summarize_lines(per_page: dict[str, np.ndarray], groups: dict[str, str] | None = None) -> dict:
    """Micro-length summary of ``thin_line_counts`` per cohort plus ``all``."""
    out = {}
    if groups:
        named = [(g, lambda s, g=g: groups.get(s) == g) for g in sorted(set(groups.values()))]
    else:
        named = [("GT", lambda s: group_of(s) == "GT"), ("Viewer", lambda s: group_of(s) == "Viewer")]
    for name, keep in (*named, ("all", lambda s: True)):
        pages = [s for s in per_page if keep(s)]
        if not pages:
            continue
        c = np.sum([per_page[s] for s in pages], 0)
        a, p, r = line_f2(c)
        out[name] = {"f2": round(a, 4), "precision": round(p, 4), "recall": round(r, 4),
                     "pred_len": round(float(c[2]), 1), "gt_len": round(float(c[3]), 1), "pages": len(pages)}
    return out


#: diagnosis arms printed after the pieces table: (name, piece_counts keyword arguments)
PIECE_DIAG = (("model", {}),
              ("join across classes", {"same_cls": False}),
              ("links >= 0.3", {"link": 0.3}),
              ("links >= 0.7", {"link": 0.7}),
              ("pipe >= 0.7", {"thr": 0.7}),
              ("label pipe pieces", {"gt_fg": True}),
              ("label links", {"gt_link": True}),
              ("label classes", {"gt_cls": True}),
              ("label pipe + links", {"gt_fg": True, "gt_link": True}))
