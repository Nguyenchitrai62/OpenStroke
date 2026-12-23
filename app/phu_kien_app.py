"""Hệ hậu kỳ TRAY của app xem model (``app/hvac_app.py``, ``run_logic(system="tray")``): nhận diện phụ kiện thang
máng cáp / busway trên nét model chọn, trả về object dạng đa giác như hậu kỳ HVAC.

Gọi module ``phu_kien_thang_mang`` trong repo (``<repo>/phu_kien_thang_mang``; đổi chỗ bằng biến
môi trường ``PHU_KIEN_THANG_MANG``) đúng như PDF Vector AI Studio (``pdf_vector_ai/backend/main.py``, ``/api/phu_kien``):
3 loại phụ kiện: co, tê (chữ T / chữ thập / chữ Y), côn thu.

Studio làm trên bảng nét của nó (mỗi item l / c / re / qu của một drawing PDF là một dòng). Ở đây dựng lại đúng bảng đó
từ payload của trang; shape của model là shape đã tách (``canonicalize_shapes``), nên mỗi dòng nhớ cả shape model
(để tô trên viewer) và drawing PDF gốc (``item``, để đếm theo item như Studio).
Chỉ để xem: không đổi kết quả model, không ghi gì.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOP_PHU_KIEN = ("cable_tray", "thang_mang_cap", "busway")   # lớp chạy nhận diện phụ kiện, mỗi lớp chạy riêng (như Studio)


def _mod():
    """Module phu_kien_thang_mang (và cat_manh): bản trong repo (``<repo>/phu_kien_thang_mang``, clone về là có);
    PHU_KIEN_THANG_MANG để trỏ sang bản khác (vd bản Studio đang sửa)."""
    goc = os.environ.get("PHU_KIEN_THANG_MANG", str(ROOT / "phu_kien_thang_mang"))
    if goc not in sys.path:
        sys.path.insert(0, goc)
    try:
        import phu_kien_thang_mang as pk
        from phu_kien_thang_mang import cat_manh as cm
    except ImportError as e:
        raise RuntimeError(f"Không tìm thấy module phu_kien_thang_mang ở {goc}: {e}") from e
    return pk, cm


def _pt(p) -> tuple[float, float]:
    return float(p[0]), float(p[1])


def _dong(it) -> tuple[int, tuple] | None:
    """Một item payload -> (kiểu, 4 điểm) theo quy ước bảng nét Studio (pdf_vector_ai/backend/extractor.py):
    0 đường thẳng, 1 bezier bậc 3, 2 hình chữ nhật (2 góc đối), 3 tứ giác (thứ tự đa giác)."""
    op = it[0]
    if op == "l":
        a, b = _pt(it[1]), _pt(it[2])
        return 0, (a, b, b, b)
    if op == "c":
        return 1, tuple(_pt(p) for p in it[1:5])
    if op == "re":
        r = np.asarray(it[1], float).reshape(-1)               # [x0, y0, x1, y1] hoặc [[x0, y0], [x1, y1]]
        lo, hi = (min(r[0], r[2]), min(r[1], r[3])), (max(r[0], r[2]), max(r[1], r[3]))
        return 2, (lo, hi, hi, hi)
    if op == "qu":
        q = [_pt(p) for p in it[1]]                            # ul, ur, ll, lr -> thứ tự đa giác ul, ur, lr, ll
        return 3, (q[0], q[1], q[3], q[2])
    return None


def bang_net(payload: dict, n_model: int, parent_index=None) -> dict:
    """Bảng nét kiểu Studio của cả trang, kèm shape model của từng dòng.

    payload: dict (``openstroke.sources.load_payload``). n_model: số shape model thấy (kết quả /api/result ``n``).
    parent_index: drawing PDF gốc của từng shape model (``info["parent_index"]``), để đối chiếu cách tách shape."""
    from openstroke.geometry import canonicalize_shapes

    raw = payload.get("shapes") or []
    if len(raw) == n_model:
        shapes, parents = raw, np.arange(len(raw), dtype=np.int64)
    else:
        shapes, parents = canonicalize_shapes(raw, return_parents=True)
        parents = np.asarray(parents, np.int64)
    if len(shapes) != n_model or (parent_index is not None and not np.array_equal(parents, np.asarray(parent_index))):
        raise RuntimeError(f"Không khớp shape của model ({n_model}) với payload ({len(shapes)}): chạy lại trang rồi thử lại")
    kieu, pts, shape, item, layer = [], [], [], [], []
    ten_layer: dict[str, int] = {}
    for k, s in enumerate(shapes):
        li = ten_layer.setdefault(str(s.get("layer") or ""), len(ten_layer))
        for it in s.get("items") or []:
            d = _dong(it)
            if d is None:
                continue
            kieu.append(d[0]); pts.append(d[1]); shape.append(k); item.append(int(parents[k])); layer.append(li)
    return {"kieu": np.asarray(kieu, np.uint8), "pts": np.asarray(pts, float).reshape(-1, 4, 2),
            "shape": np.asarray(shape, np.int64), "item": np.asarray(item, np.int64), "layer": np.asarray(layer, np.int64),
            "ten_layer": list(ten_layer), "off": np.searchsorted(np.asarray(shape, np.int64), np.arange(n_model + 1))}


def nhan_dien(bang: dict, class_shapes: dict[str, list[int]]) -> dict:
    """class_shapes: {tên lớp: [chỉ số shape model đang hiện]}; chỉ lấy lớp trong LOP_PHU_KIEN.
    Dùng "ghép vách theo co" (phu_kien_thang_mang.theo_co.dem_theo_co), cùng hàm với /api/phu_kien của Studio.
    Trả về {"lop": [...], "nodes": [...], "seconds": s} như /api/phu_kien của Studio; "net" của mỗi nút là chỉ số
    shape model (để tô trên viewer)."""
    pk, cm = _mod()
    from phu_kien_thang_mang.theo_co import dem_theo_co   # sau _mod(): module đã vào sys.path
    t0 = time.time()
    pts, kieu, off = bang["pts"], bang["kieu"], bang["off"]
    n_model = len(off) - 1
    chon: dict[str, np.ndarray] = {}
    for nm, idx in (class_shapes or {}).items():
        if nm not in LOP_PHU_KIEN or not idx:
            continue
        s = np.unique(np.asarray(idx, np.int64))
        if s.min() < 0 or s.max() >= n_model:
            raise ValueError("Chỉ số shape ngoài phạm vi: mở lại trang rồi thử lại")
        a = np.concatenate([np.arange(off[k], off[k + 1]) for k in s]) if len(s) else np.zeros(0, np.int64)
        if len(a):
            chon[nm] = a.astype(np.int64)
    lop, nodes = [], []
    lay_net = bang["layer"]
    for nm, a in chon.items():
        khac = [b for k, b in chon.items() if k != nm]   # nét lớp kia (busway đi qua thang và ngược lại): không chấm nhầm điểm
        ik = np.unique(np.concatenate(khac)) if khac else np.zeros(0, np.int64)
        Sk = cm.doan_cong(pts[ik], kieu[ik])[0] if len(ik) else None
        S0, net0 = pk.doan_va_net(pts[a], kieu[a], ma=a)
        S, net, dau = cm.doan_cong(pts[a], kieu[a], ma=a)
        item = bang["item"][net]
        lp = cm.nhom_theo_layer(lay_net[net], bang["ten_layer"])
        kq, phu, them = dem_theo_co(S0, net0, S, net, dau, item0=bang["item"][net0], item=item, S_khac=Sk, layer=lp)
        lop.append({"name": nm, "n_net": int(len(np.unique(bang["shape"][a]))), "dem": kq.dem(),
                    "co_theo_goc": kq.dem_co_theo_goc(), "che_do": phu.get("che_do", "cat_manh"), **them})
        for o in kq.nut:
            if o.loai in ("dau_tuyen", "noi_thang"):
                continue
            nodes.append({"lop": nm, "loai": o.loai, "kieu": o.kieu, "ten": pk.ten_hien(o), "goc": o.goc, "x": o.x, "y": o.y,
                          "r": o.r, "rong": o.rong, "ghi_chu": o.ghi_chu, "khu_day": o.khu_day, "vung": o.vung,
                          "net": sorted({int(bang["shape"][m]) for m in o.net}),
                          "net_dinh": sorted({int(bang["shape"][m]) for m in o.net_dinh}),
                          "doan": o.doan, "vach_cua": o.vach_cua})
    if not lop:
        raise ValueError("Trang chưa có nét cable_tray hay busway nào (theo ngưỡng và bộ lọc lớp đang chọn) để nhận diện phụ kiện")
    out = {"lop": lop, "nodes": nodes, "seconds": round(time.time() - t0, 2)}
    return json.loads(json.dumps(out, default=_json_default))   # số numpy -> số Python (orjson của app không tự đổi)


LOAI_TEN = {"co": "co", "tee": "tê", "con_thu": "côn thu", "can_xem": "cần xem", "di_tren_di_duoi": "đi trên đi dưới"}
THU_TU = ("co", "tê", "côn thu", "cần xem", "đi trên đi dưới")


def lop_hau_ky(node: dict) -> str:
    """Tên lớp hậu kỳ của một phụ kiện: loại (khu dày = cần xem), busway thêm hậu tố để đếm riêng."""
    ten = "cần xem" if node.get("khu_day") else LOAI_TEN.get(node["loai"], node["loai"])
    return f"{ten} busway" if node.get("lop") == "busway" else ten


def _vung(node: dict) -> list:
    """Đa giác vùng của phụ kiện; không có vùng thì lấy vòng tròn bán kính r quanh điểm nút."""
    v = node.get("vung") or []
    if len(v) >= 3:
        return [[round(float(x), 1), round(float(y), 1)] for x, y in v]
    import shapely

    c = shapely.Point(float(node["x"]), float(node["y"])).buffer(max(float(node.get("r") or 0.0), 2.0), quad_segs=4)
    return [[round(x, 1), round(y, 1)] for x, y in list(c.exterior.coords)[:-1]]


def hau_ky(bang: dict, class_shapes: dict[str, list[int]], seg: np.ndarray, owner: np.ndarray) -> dict:
    """Hệ hậu kỳ TRAY cho app: phụ kiện -> object dạng đa giác như hậu kỳ HVAC.

    seg (m, 4) / owner (m,): mọi đoạn thẳng của trang và shape model của nó (PageSegments).
    Trả về classes, polys, counts, lop (số đếm theo lớp model), cls / inst (theo shape), sinst / scls (theo đoạn), seconds.
    Đoạn nét thuộc phụ kiện: đoạn của shape thang / busway đã chọn, trung điểm nằm trong vùng phụ kiện (vùng nhỏ nhất thắng).
    Phần nét nằm ngoài mọi phụ kiện là thân máng: ``body`` (k, 4) đã cắt đúng tại mép phụ kiện, ``body_cls`` trỏ vào ``body_names``."""
    import shapely

    class_shapes = {k: v for k, v in (class_shapes or {}).items() if k in LOP_PHU_KIEN and len(v)}
    res = nhan_dien(bang, class_shapes) if class_shapes else {"nodes": [], "lop": [], "seconds": 0.0}
    nodes = res["nodes"]
    classes = ["khác", *THU_TU, *(f"{t} busway" for t in THU_TU)]
    ci = {c: i for i, c in enumerate(classes)}
    n_shape = len(bang["off"]) - 1
    seg = np.asarray(seg, float).reshape(-1, 4)
    owner = np.asarray(owner, np.int64)
    sinst = np.full(len(seg), -1, np.int32)
    scls = np.zeros(len(seg), np.int8)
    chon = np.zeros(n_shape, bool)
    for idx in class_shapes.values():
        chon[np.asarray(idx, np.int64)] = True
    ung = np.flatnonzero(chon[owner])                       # đoạn của nét thang / busway đã chọn
    mx = (seg[ung, 0] + seg[ung, 2]) / 2
    my = (seg[ung, 1] + seg[ung, 3]) / 2
    polys, counts, dien_tich = [], {}, []
    for k, n in enumerate(nodes):
        c = lop_hau_ky(n)
        v = _vung(n)
        counts[c] = counts.get(c, 0) + 1
        ten = n.get("ten") or c
        polys.append({"c": c, "name": f"{ten} ({n['lop']})" if n.get("lop") else ten, "score": None,
                      "note": n.get("ghi_chu") or "", "v": v})
        dien_tich.append(abs(float(shapely.Polygon(v).area)) if len(v) >= 3 else 0.0)
    for k in np.argsort(dien_tich)[::-1]:                    # vùng to trước, vùng nhỏ ghi đè sau
        v = polys[k]["v"]
        if len(v) < 3 or not len(ung):
            continue
        P = shapely.Polygon(v).buffer(0.6)
        x0, y0, x1, y1 = P.bounds
        cand = np.flatnonzero((mx >= x0) & (mx <= x1) & (my >= y0) & (my <= y1))
        if not len(cand):
            continue
        trong = cand[shapely.contains_xy(P, mx[cand], my[cand])]
        sinst[ung[trong]] = k
        scls[ung[trong]] = ci[polys[k]["c"]]
    cls = np.zeros(n_shape, np.int8)
    inst = np.full(n_shape, -1, np.int32)
    co = np.flatnonzero(sinst >= 0)
    if len(co):                                              # shape -> phụ kiện chiếm nhiều đoạn nhất của nó
        pair = np.stack([owner[co], sinst[co]], 1)
        u, cnt = np.unique(pair, axis=0, return_counts=True)
        for (s, k), _ in sorted(zip(map(tuple, u), cnt), key=lambda t: t[1]):
            inst[s] = k
            cls[s] = ci[polys[k]["c"]]
    body_names = ["", "thân máng", "thân busway"]
    loai = np.zeros(n_shape, np.int8)
    for ten, idx in class_shapes.items():
        loai[np.asarray(idx, np.int64)] = 2 if ten == "busway" else 1
    ln = shapely.linestrings(seg[ung].reshape(-1, 2, 2))
    vung = [shapely.Polygon(p["v"]).buffer(0.15) for p in polys if len(p["v"]) >= 3 and not p["c"].startswith("đi trên")]
    if vung and len(ln):
        ln = shapely.difference(ln, shapely.unary_union(vung))
    manh, chu = shapely.get_parts(ln, return_index=True)
    dai = shapely.length(manh) > 0.05
    manh, chu = manh[dai], chu[dai]
    body = shapely.get_coordinates(manh).reshape(-1, 4).astype(np.float32)
    body_cls = loai[owner[ung[chu]]] if len(chu) else np.zeros(0, np.int8)
    return {"classes": classes, "polys": polys, "counts": counts, "lop": res["lop"], "cls": cls, "inst": inst,
            "sinst": sinst, "scls": scls, "body": body, "body_cls": body_cls, "body_names": body_names, "seconds": res["seconds"]}


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"không đổi được {type(o).__name__} sang JSON")
