"""Bước cuối: dựng hình phụ kiện từ chính nét vẽ (23/12).

Các bước trước tìm đúng chỗ rẽ nhưng khi item không khép được thì chỉ cho vùng ước lượng (vung.py: bao lồi quanh giao điểm
đường tim, nới 0,8 pt), và bỏ sót phụ kiện có nhánh chờ hay chỗ 2 ống thẳng gãy góc. Ở đây:

    1. Đan mọi nét của lớp thành lưới, lấy các mặt khép kín nhỏ (polygonize). Mặt chữ nhật = ống thẳng, mặt khác = ứng viên phụ kiện.
    2. Cửa của một mặt = cạnh giáp mặt bên cạnh; thêm "nhánh chờ" = miệng ống có cổ thẳng, không nối gì, thân loe ra phía sau.
       Tên phụ kiện lấy theo cửa (cat_manh._ten), như các bước trước.
    3. Mặt trùng nút đã có: thay vùng ước lượng bằng viền thật. Mặt chưa có nút: thêm phụ kiện.
    4. Nút không có mặt riêng (cả tuyến vẽ một viền liền): cắt vùng ước lượng theo viền thật của tuyến.
    5. 2 ống thẳng nối đầu, lệch hướng >= GOC_GAY_MIN mà chưa có nút: co.

Không thêm nét, không dùng ngưỡng theo bản vẽ: mọi kích thước tính theo bề rộng ống của trang.
"""
from __future__ import annotations

import numpy as np

from . import cat_manh as CM
from .ket_qua import Nut

CHAP = 0.12            # 2 đầu nét cách <= 0,12 pt: cùng một điểm (sai số làm tròn của PDF)
LUOI = 0.02            # lưới toạ độ khi đan nét
MAT_TO = 2.2           # mặt dày hơn 2,2 x ống rộng nhất: khoảng trống giữa các tuyến, không phải máng
DAI_TO = 9.0           # mặt dài hơn 9 x ống rộng nhất: cả tuyến vẽ một viền, không phải một phụ kiện
CUA_MIN = 0.4          # cửa hẹp hơn 0,4 x ống bên cạnh: chỉ chạm góc
CO_THAN = 1.15         # nhánh chờ: thân phía sau miệng rộng hơn miệng >= 15%
GOC_GAY_MIN = 8.0      # 2 ống thẳng nối đầu lệch hướng >= 8°: co
VUONG_DO = 0.97        # cos góc giữa cạnh cổ và pháp tuyến miệng ống


def mat_khep(S) -> list:
    """Các mặt khép kín của lưới nét S (N x 4)."""
    import shapely
    from scipy.spatial import cKDTree

    S = np.asarray(S, float).reshape(-1, 4)
    S = S[np.hypot(S[:, 2] - S[:, 0], S[:, 3] - S[:, 1]) > LUOI]
    if len(S) < 3:
        return []
    P = S.reshape(-1, 2)
    cha = np.arange(len(P))

    def goc(i):
        while cha[i] != i:
            i = cha[i]
        return i
    for i, j in cKDTree(P).query_pairs(CHAP):
        a, b = goc(i), goc(j)
        if a != b:
            cha[max(a, b)] = min(a, b)
    P = P[[goc(i) for i in range(len(P))]]
    ln = shapely.set_precision(shapely.linestrings(P.reshape(-1, 2, 2)), LUOI)
    luoi = shapely.unary_union(ln[~shapely.is_empty(ln)])
    return [f for f in shapely.get_parts(shapely.polygonize(shapely.get_parts(luoi))) if f.area > 0.3]


class _Mat:
    """Một mặt: đa giác, bề rộng, là ống thẳng hay không, trục, chiều dài."""

    def __init__(self, poly, r_in):
        import shapely

        self.poly = poly
        hcn = shapely.minimum_rotated_rectangle(poly)
        c = np.asarray(hcn.exterior.coords)
        e = np.diff(c[:3], axis=0)
        ln = np.hypot(e[:, 0], e[:, 1])
        k = int(ln.argmax())
        self.u, self.dai = e[k] / max(ln[k], 1e-9), float(ln.max())
        self.ong = poly.area >= 0.93 * hcn.area and len(poly.simplify(0.15).exterior.coords) == 5
        self.rong = float(ln.min()) if self.ong else 2 * float(r_in)


def _vach_song_song(poly, cua) -> bool:
    """Các cạnh không phải cửa đều song song (hay không còn cạnh nào): khúc ống thẳng cắt xiên, hoặc chỗ 2 ống bắt chéo."""
    v = np.asarray(poly.simplify(0.1).exterior.coords)
    e = np.diff(v, axis=0)
    L = np.hypot(e[:, 0], e[:, 1])
    m = (v[1:] + v[:-1]) / 2
    u = e / np.maximum(L, 1e-9)[:, None]
    vach = np.array([L[k] > 0.3 and not any(abs(float(u[k] @ c[2])) < 0.2 and abs(float((m[k] - c[0]) @ c[2])) < 0.6
                                           and np.hypot(*(m[k] - c[0])) < 0.75 * c[1] for c in cua) for k in range(len(e))])
    if vach.sum() == 0:
        return True
    w = u[vach]
    return len(e) == 4 and bool((np.abs(w[:, 0] * w[0, 1] - w[:, 1] * w[0, 0]) < 0.05).all())


def _mieng_cho(poly, cua, W, loe=True) -> list:
    """Miệng ống chưa nối gì: cạnh có 2 cạnh kề vuông góc đi vào trong (cổ ống), thân phía sau loe rộng ra.
    loe=False: chỉ cần miệng rộng bằng W, thân phía sau không hẹp lại (đầu kia của co ở mép trang)."""
    import shapely

    v = np.asarray(shapely.geometry.polygon.orient(poly.simplify(0.1), 1.0).exterior.coords)[:-1]
    n, out = len(v), []
    for i in range(n):
        p, q = v[i], v[(i + 1) % n]
        a, b = p - v[i - 1], v[(i + 2) % n] - q
        L = float(np.hypot(*(q - p)))
        la, lb = float(np.hypot(*a)), float(np.hypot(*b))
        if not (0.35 if loe else 0.8) * W <= L <= (1.3 if loe else 1.2) * W or min(la, lb) < 0.08 * L:
            continue
        t = (q - p) / L
        ra = np.array([t[1], -t[0]])                      # pháp tuyến ra ngoài (đa giác ngược chiều kim đồng hồ)
        if a @ ra < VUONG_DO * la or -(b @ ra) < VUONG_DO * lb:
            continue
        m = (p + q) / 2
        if any(np.hypot(*(np.asarray(c[0]) - m)) < 0.6 * L and c[2] @ ra > 0.5 for c in cua):
            continue
        rong = []                                          # bề ngang thân, đo song song miệng, đi dần vào trong
        for s in np.linspace(0.05, 1.3, 14) * L:
            g = shapely.LineString([m - ra * s - t * 20 * W, m - ra * s + t * 20 * W]).intersection(poly)
            g = [x for x in shapely.get_parts(g) if x.distance(shapely.Point(m - ra * s)) < 0.05]
            if not g:
                break
            rong.append(g[0].length)
        r = np.array(rong)
        if not loe:
            if len(r) >= 3 and r[:3].min() >= 0.9 * L and r[0] <= 1.1 * L:
                out.append((m, L, ra))
        elif len(r) >= 3 and (np.diff(r) >= -0.05 * L).all() and r[-1] >= CO_THAN * L and r[0] <= 1.1 * L:
            out.append((m, L, ra))
    return out


def _cua_cua_mat(i, mat, ds, cay, cho_phep) -> list:
    """Cửa của mặt i: (tâm, rộng, pháp tuyến ra, mặt bên kia)."""
    A, out = mat[i], []
    for j in cay.query(A.poly.buffer(CM.SAT)):
        j = int(j)
        B = mat[j]
        if j == i or not cho_phep[j]:
            continue
        if A.poly.intersection(B.poly).area > 0.05 * min(A.poly.area, B.poly.area):
            continue
        c = CM._cua_hai(A.poly, B.poly, CM.SAT)
        if c is None or c["rong"] < CUA_MIN * B.rong:
            continue
        if B.ong and B.dai > 1.2 * B.rong and abs(float(c["n"] @ B.u)) < 0.5:
            continue                                       # chạm hông ống thẳng
        out.append((np.asarray(c["tam"], float), float(c["rong"]), np.asarray(c["n"], float), j))
    return out


def _phu(a, b) -> float:
    return a.intersection(b).area / max(min(a.area, b.area), 1e-9)


def _dat_vung(o: Nut, poly, S, net) -> None:
    """Gán vùng cho nút, tính lại tâm và nét nằm trong vùng."""
    import shapely

    o.vung = np.round(np.asarray(poly.exterior.coords), 2).tolist()
    p = poly.representative_point()
    o.x, o.y, o.r = round(p.x, 1), round(p.y, 1), round(float(np.sqrt(poly.area / np.pi)) + 1, 2)
    vb = poly.buffer(0.3)
    ln = shapely.linestrings(S.reshape(-1, 2, 2))
    trong = shapely.length(shapely.intersection(ln, vb))
    k = np.flatnonzero(trong >= 0.3)
    o.doan = [np.round([*xy[0], *xy[-1]], 2).tolist() for g in shapely.intersection(ln[k], vb) for x in shapely.get_parts(g)
              if x.length >= 0.3 and len(xy := shapely.get_coordinates(x)) >= 2]
    o.net = sorted({int(x) for x in net[k[trong[k] >= 0.8 * shapely.length(ln[k])]]})


def _ghi(o: Nut, s: str) -> None:
    cu = [x for x in o.ghi_chu.split("; ") if x and x not in ("hàm cũ", "phụ kiện chỉ nối 1 phía", s)]
    o.ghi_chu = "; ".join([*cu, s])


def tinh_chinh(nut: list[Nut], S, net, rong_trang=()) -> list[Nut]:
    """Danh sách nút sau khi dựng hình theo nét. S, net: đoạn + mã nét của lớp (cung chia khúc)."""
    import shapely

    S, net = np.asarray(S, float).reshape(-1, 4), np.asarray(net, int)
    ds = mat_khep(S)
    if not ds:
        return nut
    r_in = shapely.length(shapely.maximum_inscribed_circle(np.array(ds, dtype=object), 0.05))
    mat = [_Mat(p, r) for p, r in zip(ds, r_in)]
    ong = [m.rong for m in mat if m.ong and m.dai >= 1.5 * m.rong]
    w_ung = [w for w in (ong or [float(x) for x in rong_trang]) if w > 0]
    if not w_ung:
        return nut
    # ống rộng nhất: phân vị cao, để một hình chữ nhật lạ (phòng, khung) không kéo ngưỡng lên
    W = float(np.percentile(w_ung, 90)) if len(w_ung) >= 5 else float(np.median(w_ung))
    W = max([W, *(float(x) for x in rong_trang)])          # bề rộng chính theo cặp vách: tuyến vẽ một viền liền không có mặt chữ nhật
    nho = np.array([m.rong <= MAT_TO * W for m in mat])
    cay = shapely.STRtree(ds)
    co_vung = {id(o): shapely.Polygon(o.vung).buffer(0) for o in nut if o.vung and len(o.vung) >= 3}
    bo, them = set(), []

    def trung(poly):
        """Nút đã có nằm trên mặt này."""
        out = []
        for o in nut:
            if id(o) in bo or o.loai in ("dau_tuyen", "noi_thang", "di_tren_di_duoi"):
                continue
            v = co_vung.get(id(o))
            if v is not None and _phu(v, poly) > 0.5 or v is None and poly.buffer(0.3).contains(shapely.Point(o.x, o.y)):
                out.append(o)
        return out

    # 2-3. mặt không phải ống thẳng
    theo_mat = set()
    for i, m in enumerate(mat):
        if m.ong or not nho[i] or m.dai > DAI_TO * W or m.rong < 0.25 * min(w_ung):
            continue
        cua = _cua_cua_mat(i, mat, ds, cay, nho)
        if not cua:
            continue
        that = len(cua)
        cc = [c[:3] for c in cua]
        if _vach_song_song(m.poly, cc):
            continue
        cho = _mieng_cho(m.poly, cc, max(c[1] for c in cc), loe=that > 1)
        co_nut = trung(m.poly)
        if that == 1:                                      # 1 đầu nối, 1 đầu chờ: chỉ sửa nút đang "cần xem"
            if len(cho) != 1 or abs(cho[0][1] - cc[0][1]) > 0.25 * cc[0][1] or not any(o.loai == "can_xem" for o in co_nut):
                continue
        ten = CM._ten(cc + cho)
        if ten is None or ten[0] == "noi_thang":
            continue
        loai, kieu, goc, gc = ten
        if loai == "can_xem" and not co_nut:
            continue
        if any("gộp" in o.ghi_chu or co_vung.get(id(o)) is not None and "theo item" in o.ghi_chu
               and m.poly.area < 0.8 * co_vung[id(o)].area for o in co_nut):
            continue                                       # mặt chỉ là một phần của phụ kiện đã gộp từ nhiều item
        giu = next((o for o in co_nut if "theo item" in o.ghi_chu and o.loai != "can_xem"), None)
        if giu is not None and not (cho and giu.loai != loai):
            theo_mat.add(id(giu))                          # item đã khép đúng hình này
            continue
        if co_nut:
            o = max(co_nut, key=lambda x: _phu(co_vung[id(x)], m.poly) if id(x) in co_vung else 0.0)
            bo.update(id(x) for x in co_nut if x is not o)
        else:
            o = Nut(loai, kieu, 0.0, 0.0, 0, 0, None, [], 0.0)
            them.append(o)
        if o.loai != loai or o.loai == "co" or not co_nut:
            o.loai, o.kieu, o.goc = loai, kieu, goc
        o.so_nhanh, o.rong = len(cc) + len(cho), [round(float(c[1]), 2) for c in cc + cho]
        if gc and gc not in o.ghi_chu:
            _ghi(o, gc)
        if cho:
            _ghi(o, "1 đầu chờ" if len(cho) == 1 else f"{len(cho)} đầu chờ")
        _ghi(o, "theo nét")
        _dat_vung(o, m.poly, S, net)
        co_vung[id(o)] = m.poly
        theo_mat.add(id(o))

    con = [o for o in nut if id(o) not in bo] + them
    # 4. nút còn dùng vùng ước lượng: cắt theo viền thật
    for o in con:
        v = co_vung.get(id(o))
        if v is None or id(o) in theo_mat or "theo item" in o.ghi_chu or o.loai == "di_tren_di_duoi":
            continue
        gan = [int(j) for j in cay.query(v, predicate="intersects") if nho[j]]
        if not gan:
            continue
        g = shapely.unary_union([ds[j].buffer(LUOI) for j in gan]).intersection(v)
        g = max(shapely.get_parts(g), key=lambda x: x.area, default=None)
        if g is None or g.geom_type != "Polygon" or g.area < 0.35 * v.area:
            continue
        _dat_vung(o, g.simplify(0.05), S, net)
        co_vung[id(o)] = g

    # 5. hai ống thẳng nối đầu, lệch hướng
    dau = []
    for i, m in enumerate(mat):
        if m.ong and nho[i] and m.dai >= 1.2 * m.rong:
            c = np.asarray(m.poly.centroid.coords[0])
            dau += [(i, c + m.u * m.dai / 2, m.u), (i, c - m.u * m.dai / 2, -m.u)]

    def chay_tiep(i, p, u):
        """Phía trước đầu ống này còn ống thẳng hàng: tuyến chạy tiếp (đi qua tuyến khác), không phải chỗ gãy."""
        d = mat[i].rong
        return any(k != i and u @ w < -np.cos(np.radians(GOC_GAY_MIN)) and abs(float((q - p) @ np.array([-u[1], u[0]]))) < 0.25 * d
                   and -0.1 * d < float((q - p) @ u) < 4 * d for k, q, w in dau)
    dau = [x for x in dau if not chay_tiep(*x)]
    for a in range(len(dau)):
        i, p, u = dau[a]
        for j, q, w in dau[a + 1:]:
            A, B = mat[i], mat[j]
            d = max(A.rong, B.rong)
            if j == i or np.hypot(*(p - q)) > 0.6 * d or abs(A.rong - B.rong) > 0.2 * d or ds[i].distance(ds[j]) > CM.SAT:
                continue
            goc = 180.0 - float(np.degrees(np.arccos(np.clip(u @ w, -1, 1))))
            if not GOC_GAY_MIN <= goc <= 135:
                continue
            tam = shapely.Point(*((p + q) / 2))
            if any(co_vung[id(o)].distance(tam) < 0.5 * d for o in con if id(o) in co_vung):
                continue
            khuc = []                                      # 0,6 bề rộng cuối của mỗi ống + phần chêm giữa 2 miệng
            for mm, e, h in ((A, p, u), (B, q, w)):
                n_ = np.array([-h[1], h[0]]) * mm.rong
                khuc.append(mm.poly.intersection(shapely.Polygon([e + n_ + h * d, e - n_ + h * d, e - n_ - h * 0.6 * mm.rong,
                                                                  e + n_ - h * 0.6 * mm.rong])))
            mieng = np.vstack([e + s * np.array([-h[1], h[0]]) * mm.rong / 2 for mm, e, h in ((A, p, u), (B, q, w)) for s in (-1, 1)])
            g = shapely.unary_union([*khuc, shapely.convex_hull(shapely.multipoints(mieng))]).buffer(LUOI).buffer(-LUOI)
            g = max(shapely.get_parts(g), key=lambda x: x.area)
            o = Nut("co", "co_gay", 0.0, 0.0, 2, 0, round(goc, 1), [round(A.rong, 2), round(B.rong, 2)], 0.0, "2 ống thẳng gãy góc; theo nét")
            _dat_vung(o, g.simplify(0.05), S, net)
            co_vung[id(o)] = g
            con.append(o)
    return con
