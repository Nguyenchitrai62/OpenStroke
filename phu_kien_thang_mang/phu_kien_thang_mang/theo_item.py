"""BẢN THỬ (17/12): đếm phụ kiện THEO ITEM (drawing của PDF), không đoán vạch cắt.

Nhiều bản vẽ vẽ mỗi phụ kiện thành 1 item (viền kín 5-10 nét), mỗi đoạn ống thẳng thành 1 item (tứ giác,
2 vách song song, hay chữ U hở 1 đầu). Khi đó:
    1. Mỗi item khép thành 1 đa giác (viền hở 1 cạnh thì nối 2 đầu hở; 2 vách song song thì nối 2 đầu).
    2. Ống thẳng = đa giác hình chữ nhật. Còn lại = phụ kiện.
    3. Cửa = chỗ 2 đa giác giáp nhau (cạnh chung).
       - 2 ống song song chạm hông nhau: không phải cửa (bó nhiều ống sát nhau).
       - Phụ kiện chạm hông ống thẳng: không phải cửa (2 tuyến đồng tâm sát nhau).
       - 2 đa giác chồng lên nhau (ống đi qua ống): không phải cửa -> chỗ đi trên đi dưới không thành phụ kiện.
    4. Gọi tên theo cửa như cat_manh._ten: 2 cửa đối diện = ống thẳng; lệch góc = co; khác rộng = côn thu;
       3 cửa = tê; 4 = tê chữ thập. Ống thẳng có nhánh cắm vào hông cũng thành tê.
    5. 2 co nhỏ (< 50°) liền nhau = 1 co (co cong vẽ 2 item).
Trang không vẽ theo item (mỗi nét 1 item, layer Repair...) -> trả None, dùng cách cắt mảnh.
"""
from __future__ import annotations

import numpy as np

from .ket_qua import KetQua, Nut

SAT = 0.45          # 2 đa giác cách nhau <= 0,45 pt: giáp nhau
KHE = 1.3           # cách nhau <= 1,3 pt, đầu đối đầu (khe giữa 2 vạch nối): vẫn là cửa
ITEM_TO = 40        # item hơn 40 đoạn: cả mạng ống vẽ 1 item, không phải từng mảnh
LE_TOI_DA = 0.4     # nét lẻ 1 nét chiếm > 40% chiều dài: trang không vẽ theo item
PHU_TOI_THIEU = 0.8  # >= 80% chiều dài nét thang thuộc item khép được đa giác thì mới đếm theo item
CHONG = 0.1         # 2 đa giác chồng nhau > 0,1 x (bề rộng nhỏ)^2: đi qua nhau, không phải cửa
MONG = 0.25         # mảnh rộng < 0,25 x bề rộng ống chính của trang: không phải thang
VUONG = 0.95        # diện tích / hình chữ nhật bao >= 0,95 và 4 đỉnh: ống thẳng
GOP_DAU_NET = True  # item hở nối đầu nhau (1 nét vách + chữ U của cùng 1 đoạn ống): gộp rồi khép chung
LAP_KHE = True      # nét hở kẹp giữa các mảnh đã khép: polygonize cùng viền mảnh lân cận thành mảnh mới
GOP_DAU_TOI_DA = 3  #   chỉ nhóm <= 3 item (nhóm to hơn = cả mạng ống vẽ nét lẻ nối liền, khép ra 1 mảnh khổng lồ)


def _khoa(p):
    return (round(float(p[0]), 2), round(float(p[1]), 2))


def _chuoi(Sx):
    """Các chuỗi nét liền nhau: list (đầu, cuối) của chuỗi hở; chuỗi kín không trả."""
    from collections import defaultdict
    ke = defaultdict(list)
    for k, s in enumerate(Sx):
        a, b = _khoa(s[:2]), _khoa(s[2:])
        if a == b:
            continue
        ke[a].append(k); ke[b].append(k)
    dau = [p for p, ks in ke.items() if len(ks) == 1]
    # gom đầu theo thành phần liên thông
    cha = {}

    def goc(x):
        while cha.setdefault(x, x) != x:
            x = cha[x]
        return x
    for s in Sx:
        a, b = goc(_khoa(s[:2])), goc(_khoa(s[2:]))
        if a != b:
            cha[a] = b
    tp = {}
    for p in dau:
        tp.setdefault(goc(p), []).append(p)
    return list(tp.values()), len({goc(p) for p in ke})


def _da_giac(Sx):
    """Khép các nét của 1 item thành đa giác. Trả list đa giác (item gồm nhiều hình rời thì nhiều đa giác)."""
    import shapely
    if len(Sx) < 2:
        return []
    Sx = np.round(np.asarray(Sx, float), 2)               # cùng độ tròn với khoá đầu nét (_khoa)
    lines = shapely.linestrings(Sx.reshape(-1, 2, 2))
    u = shapely.unary_union(lines)
    mat = [m for m in shapely.get_parts(shapely.polygonize(shapely.get_parts(u))) if m.area > 0.3]
    if not mat:
        dau, so_tp = _chuoi(Sx)
        them = []
        if so_tp == 1 and len(dau) == 1 and len(dau[0]) == 2:          # viền hở 1 cạnh: nối 2 đầu hở
            them = [[*dau[0][0], *dau[0][1]]]
        elif so_tp == 2 and len(dau) == 2 and all(len(d) == 2 for d in dau):   # 2 vách: nối đầu với đầu
            (a0, a1), (b0, b1) = (np.asarray(x, float) for x in dau[0]), (np.asarray(x, float) for x in dau[1])
            p1 = np.hypot(*(a0 - b0)) + np.hypot(*(a1 - b1))
            p2 = np.hypot(*(a0 - b1)) + np.hypot(*(a1 - b0))
            them = [[*a0, *b0], [*a1, *b1]] if p1 <= p2 else [[*a0, *b1], [*a1, *b0]]
        if not them:
            return []
        S2 = np.vstack([Sx, np.asarray(them, float)])
        u = shapely.unary_union(shapely.linestrings(S2.reshape(-1, 2, 2)))
        mat = [m for m in shapely.get_parts(shapely.polygonize(shapely.get_parts(u))) if m.area > 0.3]
        if mat:
            # nét khép phải ngắn so với nét vẽ (cạnh hở của phụ kiện / đầu ống) và hình phải dày cỡ nét khép;
            # đường dẫn chữ L khép thành tam giác dài, mỏng thì không phải thang
            g = shapely.unary_union(mat)
            d_in = 2 * float(shapely.maximum_inscribed_circle(g, 0.05).length)
            dai_khep = max(np.hypot(x[2] - x[0], x[3] - x[1]) for x in them)
            dai_ve = float(np.hypot(Sx[:, 2] - Sx[:, 0], Sx[:, 3] - Sx[:, 1]).sum())
            if dai_khep > 0.7 * dai_ve or d_in < 0.2 * dai_khep:
                return []
    if not mat:
        return []
    g = shapely.unary_union(mat)
    return [p for p in shapely.get_parts(g) if p.geom_type == "Polygon" and p.area > 0.3]


def _hinh(poly):
    """(la_ong_thang, bề rộng, trục dài u, dài L)."""
    import shapely
    hcn = shapely.minimum_rotated_rectangle(poly)
    c = np.asarray(hcn.exterior.coords)
    e = np.diff(c[:3], axis=0)
    ln = np.hypot(e[:, 0], e[:, 1])
    k = int(ln.argmax())
    u = e[k] / max(ln[k], 1e-9)
    L, W = float(ln.max()), float(ln.min())
    don = poly.simplify(0.15)
    so_dinh = len(don.exterior.coords) - 1
    vuong = hcn.area > 0 and poly.area / hcn.area >= VUONG and so_dinh == 4
    return vuong, W, u, L


def _ghep_vach(S, don, lo_w, hi_w, layer=None):
    """Ghép từng cặp vách đơn song song (cùng layer), cách nhau lo_w..hi_w, chồng nhau >= 60% đoạn ngắn,
    mỗi vách lấy bạn gần nhất (2 bên chọn nhau). Trả list (đa giác, đoạn 1, đoạn 2, layer)."""
    import shapely
    if len(don) < 2:
        return []
    V = S[don, 2:] - S[don, :2]
    L = np.hypot(V[:, 0], V[:, 1])
    U = V / np.maximum(L, 1e-9)[:, None]
    M = (S[don, :2] + S[don, 2:]) / 2
    ban = {}
    for i in range(len(don)):
        best = None
        for j in range(len(don)):
            if i == j or abs(U[i, 0] * U[j, 1] - U[i, 1] * U[j, 0]) > 0.02:
                continue
            if layer is not None and layer[don[i]] != layer[don[j]]:
                continue
            n = np.array([-U[i, 1], U[i, 0]])
            d = abs(float((M[j] - M[i]) @ n))
            if not lo_w <= d <= hi_w:
                continue
            t = sorted([float((S[don[j], :2] - S[don[i], :2]) @ U[i]), float((S[don[j], 2:] - S[don[i], :2]) @ U[i])])
            chung = min(t[1], L[i]) - max(t[0], 0.0)
            if chung < 0.6 * min(L[i], L[j]):
                continue
            if best is None or d < best[0]:
                best = (d, j)
        if best:
            ban[i] = best[1]
    out = []
    for i, j in ban.items():
        if i < j and ban.get(j) == i:
            u, n = U[i], np.array([-U[i, 1], U[i, 0]])
            p0 = S[don[i], :2]
            t = [0.0, float(L[i]), float((S[don[j], :2] - p0) @ u), float((S[don[j], 2:] - p0) @ u)]
            a0, a1 = max(min(t[:2]), min(t[2:])), min(max(t[:2]), max(t[2:]))
            s0, s1 = 0.0, float((M[j] - p0) @ n)
            poly = shapely.Polygon([p0 + u * a0 + n * s0, p0 + u * a1 + n * s0, p0 + u * a1 + n * s1, p0 + u * a0 + n * s1])
            if poly.is_valid and poly.area > 0.3:
                out.append((poly, int(don[i]), int(don[j]), int(layer[don[i]]) if layer is not None else -1))
    return out


def _tim(poly, u, L):
    """Tâm c0 và 2 đầu ống đo theo đường tim (t0 < t1, tính từ c0 theo u): ống vẽ hình bình hành thì hình chữ
    nhật bao dài hơn ống thật."""
    import shapely
    c0 = np.asarray(poly.centroid.coords[0])
    g = shapely.LineString([c0 - u * L, c0 + u * L]).intersection(poly)
    xy = shapely.get_coordinates(g)
    if len(xy) < 2:
        return c0, -L / 2, L / 2
    t = (xy - c0) @ u
    return c0, float(t.min()), float(t.max())


def dem_phu_kien_theo_item(S, net, item, ket_qua_cu: KetQua | None = None,
                           layer=None) -> tuple[KetQua, dict] | None:
    """S: N x 4 đoạn (doan_cong), net: mã nét từng đoạn, item: mã item (drawing PDF) từng đoạn.
    layer: mã layer CAD từng đoạn (None = PDF không có layer thật). Có thì ống thẳng cắm vào hông ống thẳng
    khác layer (2 hệ khác nhau, vd thang LV chạm máng ELV) không thành tê.
    Trả None khi trang không vẽ theo item (để dùng cách cắt mảnh)."""
    import shapely
    from . import cat_manh as CM
    S = np.asarray(S, float).reshape(-1, 4)
    net = np.asarray(net, int)
    item = np.asarray(item)
    if len(S) < 2 or len(item) != len(S):
        return None
    S2, _, _ = CM._gop_dau(S, np.ones((len(S), 2), bool))
    giu = np.hypot(S2[:, 2] - S2[:, 0], S2[:, 3] - S2[:, 1]) > 1e-6   # chỉ bỏ đoạn rỗng; cạnh chung 2 item giữ ở cả 2
    dai = np.hypot(S[:, 2] - S[:, 0], S[:, 3] - S[:, 1])

    manh, cua_item, ma_doan, lop_cad = [], [], [], []
    hong_k = []                                           # đoạn của item không khép được đa giác
    le_k = []                                             # đoạn của item 1 nét
    hong_item = []
    phu = 0.0
    le = 0.0                                              # nét lẻ 1 nét (vạch nối, vách đơn): không tính vào mẫu
    for g in np.unique(item):
        k = np.flatnonzero(item == g)
        kk = k[giu[k]]
        ps = _da_giac(S2[kk]) if len(kk) >= 2 else []
        if not ps:
            if len(np.unique(net[k])) == 1 and len(k) <= 1:
                le += dai[k].sum()
                le_k.extend(k.tolist())
            else:
                hong_k.extend(k.tolist())
                hong_item.append(k)
            continue
        phu += dai[k].sum()
        for p in ps:
            manh.append(p); cua_item.append(g); ma_doan.append(k)
            lop_cad.append(int(np.bincount(np.asarray(layer)[k]).argmax()) if layer is not None else -1)
    # 1 đoạn ống vẽ thành nhiều item hở nối đầu nhau (vd 1 nét vách + 1 chữ U): gộp theo đầu nét trùng, khép chung
    if GOP_DAU_NET and hong_item:
        from scipy.spatial import cKDTree
        nhom_h = hong_item + [np.array([k]) for k in le_k]
        dau_h = np.vstack([S2[k[giu[k]]].reshape(-1, 2) for k in nhom_h])
        chu = np.concatenate([np.full(2 * int(giu[k].sum()), i) for i, k in enumerate(nhom_h)])
        cha_h = list(range(len(nhom_h)))

        def goc_d(i):
            while cha_h[i] != i:
                i = cha_h[i]
            return i
        for p, q in cKDTree(dau_h).query_pairs(0.05):
            a, b = goc_d(chu[p]), goc_d(chu[q])
            if a != b and (layer is None or np.asarray(layer)[nhom_h[a][0]] == np.asarray(layer)[nhom_h[b][0]]):
                cha_h[max(a, b)] = min(a, b)
        bo_h = set()
        gom_h = {}
        for i in range(len(nhom_h)):
            gom_h.setdefault(goc_d(i), []).append(i)
        for ids in gom_h.values():
            if len(ids) < 2 or len(ids) > GOP_DAU_TOI_DA or not any(i < len(hong_item) for i in ids):
                continue                                  # chỉ toàn nét lẻ, hay cả mạng ống nối liền: không gộp
            k = np.concatenate([nhom_h[i] for i in ids])
            ps = _da_giac(S2[k[giu[k]]])
            if not ps:
                continue
            for p in ps:
                manh.append(p); cua_item.append(-2); ma_doan.append(k)
                lop_cad.append(int(np.bincount(np.asarray(layer)[k]).argmax()) if layer is not None else -1)
            phu += dai[k].sum()
            le -= sum(dai[nhom_h[i]].sum() for i in ids if i >= len(hong_item))
            bo_h.update(k.tolist())
        if bo_h:
            hong_item = [k for k in hong_item if not bo_h.intersection(k.tolist())]
            hong_k = [k for k in hong_k if k not in bo_h]
            le_k = [k for k in le_k if k not in bo_h]
    tong = dai.sum() - le
    if not manh or tong <= 0 or phu / tong < PHU_TOI_THIEU:
        return None
    # item không phải từng mảnh: cả mạng ống 1 item (p12), hay phần lớn là nét lẻ 1 nét (p13) -> cắt mảnh
    _, so = np.unique(item, return_counts=True)
    to = np.isin(item, np.unique(item)[so > ITEM_TO])
    if dai[to].sum() > 0.2 * dai.sum() or le > LE_TOI_DA * dai.sum():
        return None
    hinh0 = [_hinh(p) for p in manh]
    w_ong = [h[1] for h in hinh0 if h[0] and h[3] >= 2 * h[1]]
    # phụ kiện vẽ thành nhiều item hở (vd miệng loe 2 nửa): gộp các item hở sát nhau, cùng layer, rồi khép chung
    if w_ong and len(hong_item) >= 2:
        gan = max(KHE, float(np.median(w_ong)))
        hg = [shapely.unary_union(shapely.linestrings(S[k].reshape(-1, 2, 2))) for k in hong_item]
        cha = list(range(len(hg)))

        def goc_h(i):
            while cha[i] != i:
                i = cha[i]
            return i
        ht = shapely.STRtree(hg)
        for i, j in zip(*ht.query(hg, predicate="dwithin", distance=gan)):
            if i < j and (layer is None or np.asarray(layer)[hong_item[i][0]] == np.asarray(layer)[hong_item[j][0]]):
                a, b = goc_h(i), goc_h(j)
                if a != b:
                    cha[max(a, b)] = min(a, b)
        nh = {}
        for i in range(len(hg)):
            nh.setdefault(goc_h(i), []).append(i)
        da = set()
        for ids in nh.values():
            if len(ids) < 2:
                continue
            k = np.concatenate([hong_item[i] for i in ids])
            ps = _da_giac(S2[k[giu[k]]])
            for p in ps:
                manh.append(p); cua_item.append(-2); ma_doan.append(k)
                lop_cad.append(int(np.bincount(np.asarray(layer)[k]).argmax()) if layer is not None else -1)
                hinh0.append(_hinh(p))
            if ps:
                da.update(k.tolist())
        hong_k = [k for k in hong_k if k not in da]
    # vách đơn (mỗi vách 1 item): ghép 2 vách song song cách nhau cỡ bề rộng ống thành 1 đoạn ống
    if w_ong and (le_k or hong_k):
        lo_w, hi_w = 0.5 * min(w_ong), 1.5 * max(w_ong)
        don = np.array([k for k in le_k + hong_k if dai[k] >= 2 * lo_w], int)
        da_ghep = set()
        for p, k1, k2, lop in _ghep_vach(S, don, lo_w, hi_w, layer):
            manh.append(p); cua_item.append(-1); ma_doan.append(np.array([k1, k2])); lop_cad.append(lop)
            da_ghep.update((k1, k2))
        hong_k = [k for k in hong_k if k not in da_ghep]
    # lấp khe: nét hở kẹp giữa các mảnh đã khép (vd côn thu hình thang vẽ 2 item vách rời, 2 đầu là cạnh của tê
    # và của ống bên cạnh): polygonize nét hở cùng viền mảnh lân cận, nhận mặt mới có viền phần lớn là nét hở
    mo = list(hong_k) + list(le_k)
    if LAP_KHE and w_ong and mo and manh:
        lm = shapely.linestrings(np.round(S2[mo], 2).reshape(-1, 2, 2))
        gmo = shapely.unary_union(lm)
        tm = shapely.STRtree(manh)
        vien = [manh[i].exterior for i in tm.query(gmo.buffer(SAT), predicate="intersects")]
        moc = gmo.buffer(0.05)
        rmax = 1.2 * max(w_ong)
        da_lap = set()
        luoi = shapely.unary_union(shapely.set_precision(np.array(list(lm) + vien, dtype=object), 0.01))
        for f in shapely.get_parts(shapely.polygonize(shapely.get_parts(luoi))):
            if f.area < 0.3 or any(f.intersection(manh[i]).area > 0.2 * f.area
                                   for i in tm.query(f, predicate="intersects")):
                continue
            bo = f.exterior
            if bo.intersection(moc).length < 0.5 * bo.length:
                continue                                  # viền phần lớn là cạnh mảnh khác: khe giữa các ống
            if 2 * float(shapely.maximum_inscribed_circle(f, 0.05).length) > rmax:
                continue
            ks = np.asarray(mo)[shapely.covered_by(lm, bo.buffer(0.1))]
            if not len(ks):
                continue
            manh.append(f); cua_item.append(-3); ma_doan.append(ks)
            lop_cad.append(int(np.bincount(np.asarray(layer)[ks]).argmax()) if layer is not None else -1)
            hinh0.append(_hinh(f))
            da_lap.update(ks.tolist())
        hong_k = [k for k in hong_k if k not in da_lap]
        le_k = [k for k in le_k if k not in da_lap]
    # 1 mảnh vẽ 2 lần chồng khít (cùng layer): giữ 1, không thì mảnh bên cạnh có 2 cửa trùng nhau và thành tê
    if len(manh) > 1:
        td = shapely.STRtree(manh)
        lap = set()
        for i_, j_ in zip(*td.query(manh, predicate="intersects")):
            if i_ < j_ and i_ not in lap and lop_cad[i_] == lop_cad[j_] \
                    and manh[i_].intersection(manh[j_]).area > 0.98 * max(manh[i_].area, manh[j_].area):
                lap.add(int(j_))
        if lap:
            manh, cua_item, ma_doan, lop_cad = ([x for k_, x in enumerate(v_) if k_ not in lap]
                                                for v_ in (manh, cua_item, ma_doan, lop_cad))
    mat = np.array(manh, dtype=object)
    hinh = [_hinh(p) for p in mat]
    r_in = shapely.length(shapely.maximum_inscribed_circle(mat, 0.05))
    rong = np.array([h[1] if h[0] else 2 * r for h, r in zip(hinh, r_in)])
    la_ong = np.array([h[0] for h in hinh])
    if la_ong.all():
        return None                                       # cả trang chỉ có tứ giác (mỗi đoạn ống 1 item): không có item phụ kiện
    dai_ong = np.array([h[0] and h[3] >= 2 * h[1] for h in hinh])
    Wmin = float(np.median(rong[dai_ong])) if dai_ong.any() else float(np.median(rong))
    mong = rong < MONG * Wmin                             # mảnh quá mảnh so với ống của trang: không phải thang

    tree = shapely.STRtree(mat)
    # mảnh phụ kiện nằm gần trọn trong mảnh khác (dấu X trong hộp ký hiệu...): không phải thang
    for a_, b_ in zip(*tree.query(mat, predicate="intersects")):
        if a_ != b_ and not la_ong[a_] and mat[a_].area <= mat[b_].area \
                and mat[a_].intersection(mat[b_]).area > 0.8 * mat[a_].area:
            mong[a_] = True
    ki, kj = tree.query(mat, predicate="dwithin", distance=KHE)
    cua = {i: [] for i in range(len(mat))}
    duong = {}
    cho_hong = []                                         # (phụ kiện, ống, cửa, pháp tuyến phụ kiện -> ống)
    chong_ong = []                                        # (ống, ống, phần chồng): 2 ống khác hướng chồng nhau
    khe_cap = []                                          # cặp mảnh nối qua khe (không chạm thẳng)
    for a, b in zip(ki, kj):
        if a >= b or mong[a] or mong[b]:
            continue
        if cua_item[a] == cua_item[b] and cua_item[a] >= 0:
            continue                                      # 2 mảnh của cùng 1 item (hộp ký hiệu dấu X...)
        A, B = mat[a], mat[b]
        chong = A.intersection(B).area
        if chong > CHONG * min(rong[a], rong[b]) ** 2:
            # phụ kiện vẽ đè lên ống chạy liền (cùng layer): phần ống thò ra 2 bên phụ kiện là cửa của phụ kiện
            if la_ong[a] != la_ong[b] and lop_cad[a] == lop_cad[b]:
                f_, r_ = (a, b) if not la_ong[a] else (b, a)
                F = mat[f_]
                for q in shapely.get_parts(mat[r_].difference(F.buffer(0.02))):
                    if q.area < 0.3 or q.distance(F) > SAT:
                        continue
                    c = CM._cua_hai(F, q, SAT)
                    if c is not None and c["rong"] >= 0.4 * rong[r_]:
                        cua[f_].append((c["tam"], c["rong"], c["n"], r_, False))
            if la_ong[a] and la_ong[b] and abs(float(hinh[a][2] @ hinh[b][2])) < 0.5 \
                    and (layer is None or lop_cad[a] == lop_cad[b]):
                chong_ong.append((a, b, A.intersection(B)))
            continue                                      # ống đi qua ống: chỗ đi trên đi dưới
        khe = A.distance(B) > SAT
        c = CM._cua_hai(A, B, KHE if khe else SAT)
        if c is None or c["rong"] < 0.4 * min(rong[a], rong[b]) or c["rong"] < 0.3 * Wmin:
            continue
        if khe and any(hinh[x][0] and abs(float(c["n"] @ hinh[x][2])) < 0.87 and hinh[x][3] > 1.2 * hinh[x][1]
                       for x in (a, b)):
            continue                                      # qua khe chỉ nhận đầu đối đầu
        song, hong = [], []
        for x in (a, b):
            vuong, W, u, L = hinh[x]
            song.append(vuong and L > 1.2 * W and abs(float(c["n"] @ u)) < 0.5)
            # cửa phủ gần hết cạnh dài: đoạn ống cụt ngắn mà rộng, cạnh dài chính là miệng ống
            hong.append(song[-1] and c["rong"] < 0.9 * L)
        if song[0] and song[1]:
            continue                                      # 2 ống song song chạm hông
        if (hong[0] and not la_ong[b]) or (hong[1] and not la_ong[a]):
            if lop_cad[a] == lop_cad[b] and not khe:      # có thể là miệng loe của nhánh: xét sau
                cho_hong.append((b, a, c, -c["n"]) if hong[0] else (a, b, c, c["n"]))
            continue                                      # phụ kiện chạm hông ống thẳng
        if (hong[0] or hong[1]) and lop_cad[a] != lop_cad[b]:
            continue                                      # ống cắm vào hông ống khác layer: 2 hệ khác nhau
        cua[a].append((c["tam"], c["rong"], c["n"], b, hong[0]))
        cua[b].append((c["tam"], c["rong"], -c["n"], a, hong[1]))
        duong[(a, b)] = duong[(b, a)] = c["dau"]
        if khe:
            khe_cap.append((a, b))
    # cửa qua khe mà giữa khe có mảnh khác chạm thẳng cả 2 (mảnh nhỏ nằm trong khe): bỏ, chỉ giữ cửa trực tiếp
    if khe_cap:
        kc = set(khe_cap)
        ke = {i: {x[3] for x in c if (min(i, x[3]), max(i, x[3])) not in kc} for i, c in cua.items()}
        for a, b in khe_cap:
            if ke[a] & ke[b]:
                cua[a] = [x for x in cua[a] if x[3] != b]
                cua[b] = [x for x in cua[b] if x[3] != a]

    # 2 mảnh vẽ đè nhau cùng giáp 1 miệng (ống vẽ luồn dưới tê): 2 cửa trùng chỗ, trùng hướng là 1 cửa
    for i_, c_ in cua.items():
        giu_c = []
        for x in sorted(c_, key=lambda x: -x[1]):
            if all(np.hypot(*(x[0] - y[0])) > 0.5 * x[1] or float(x[2] @ y[2]) < 0.95 for y in giu_c):
                giu_c.append(x)
        cua[i_] = giu_c

    # ống thẳng có nhánh cắm vào hông: mỗi cụm nhánh là 1 phụ kiện tại chỗ rẽ. Ống chính còn chạy qua chỗ rẽ về
    # phía nào (dù đầu đó nối tiếp hay cụt) thì phía đó là 1 cửa -> qua cả 2 phía = tê, rẽ ngay ở đầu ống = co.
    # Vùng phụ kiện = khúc ống quanh chỗ rẽ, không phải cả đoạn ống.
    # miệng loe: phụ kiện chạm hông ống thẳng, phía đối diện nối 1 ống nhánh -> là đầu nhánh cắm vào hông ống,
    # gộp vào tê tại chỗ rẽ (không gọi riêng là côn thu)
    nuot = {}
    for f_, r_, c, n_fr in cho_hong:
        o = cua[f_]
        if len(o) == 1 and float(o[0][2] @ n_fr) <= -CM.THANG_COS:
            cua[r_].append((c["tam"], o[0][1], -n_fr, f_, True))
            nuot[f_] = r_
    ao = []                                                # (cửa, đa giác, mã mảnh)
    co_nhanh = set()
    for i, c in cua.items():
        if mong[i] or not la_ong[i] or not any(x[4] for x in c):
            continue
        co_nhanh.add(i)
        _, W, u, L = hinh[i]
        c0, t0, t1 = _tim(mat[i], u, L)
        n_ = np.array([-u[1], u[0]])
        nh = sorted((float((x[0] - c0) @ u), x) for x in c if x[4])
        cum = [[nh[0]]]
        for t, x in nh[1:]:
            if t - cum[-1][-1][0] > 2 * W:
                cum.append([])
            cum[-1].append((t, x))
        for k in cum:
            lo = min(t - x[1] / 2 for t, x in k)
            hi = max(t + x[1] / 2 for t, x in k)
            cc = [x[:3] for _, x in k]
            if hi < t1 - W:                                # ống chính chạy tiếp quá chỗ rẽ >= 1 bề rộng
                cc.append((c0 + u * t1, W, u))
            if lo > t0 + W:
                cc.append((c0 + u * t0, W, -u))
            a0, a1 = max(lo - 0.5 * W, t0 - W), min(hi + 0.5 * W, t1 + W)
            h = W / 2
            poly = shapely.Polygon([c0 + u * a0 + n_ * h, c0 + u * a1 + n_ * h, c0 + u * a1 - n_ * h,
                                    c0 + u * a0 - n_ * h]).intersection(mat[i].buffer(0.01))
            loe = [x[3] for _, x in k if x[3] in nuot]
            if loe:
                poly = shapely.unary_union([poly] + [mat[j].buffer(0.01) for j in loe])
            if poly.geom_type != "Polygon":
                continue
            t = CM._ten(cc)
            if t is not None:
                ao.append((cc, poly, [i] + loe, (*t[:3], (t[3] + "; " if t[3] else "") + "nhánh cắm vào hông ống")))

    ten = {}
    for i, c in cua.items():
        if mong[i] or i in co_nhanh or i in nuot:
            continue
        if len(c) < 2:
            if len(c) == 1 and not la_ong[i]:
                ten[i] = ("can_xem", "1_cua", None, "phụ kiện chỉ nối 1 phía")
            continue
        t = CM._ten([x[:3] for x in c])
        if t is not None:
            ten[i] = t

    # 2 co nhỏ liền nhau = 1 co
    cha = {i: i for i in ten}

    def goc_(i):
        while cha[i] != i:
            i = cha[i]
        return i
    for i, c in cua.items():
        if i in ten and ten[i][0] == "co" and (ten[i][2] or 90) < 50:
            for x in c:
                j = x[3]
                if j in ten and ten[j][0] == "co" and (ten[j][2] or 90) < 50:
                    a, b = goc_(i), goc_(j)
                    if a != b:
                        cha[max(a, b)] = min(a, b)
    gom = {}
    for i in ten:
        gom.setdefault(goc_(i), []).append(i)

    pk = []                                                # (loai, kieu, goc, gc, đa giác, cửa, mã mảnh, cắt theo vùng)
    for g, ids in gom.items():
        ss = set(ids)
        cc = [x[:3] for i in ids for x in cua[i] if x[3] not in ss]
        if len(ids) == 1:
            loai, kieu, goc, gc = ten[ids[0]]
            poly = mat[ids[0]]
        else:
            loai, kieu, goc, gc = CM._ten(cc) or ("co", "co", None, "")
            gc = (gc + "; " if gc else "") + f"gộp {len(ids)} item"
            poly = shapely.unary_union([mat[i] for i in ids])
            if poly.geom_type != "Polygon":
                poly = shapely.convex_hull(poly)
        pk.append((loai, kieu, goc, gc, poly, cc, ids, False))
    # ống thẳng chồng nhau (góc vẽ bằng 2 tứ giác chồng đầu nhau): vùng chồng là phụ kiện; ống nào còn chạy ra
    # khỏi vùng về phía nào thì phía đó 1 cửa. Mọi ống đều chạy xuyên qua = đi trên đi dưới (không đếm).
    if chong_ong:
        cha = {}

        def goc_c(x):
            while cha.setdefault(x, x) != x:
                x = cha[x]
            return x
        for k, (a, b, g) in enumerate(chong_ong):
            for k2 in range(k):
                a2, b2, g2 = chong_ong[k2]
                if {a, b} & {a2, b2} and g.distance(g2) <= SAT:
                    x, y = goc_c(k), goc_c(k2)
                    if x != y:
                        cha[max(x, y)] = min(x, y)
        nhom_c = {}
        for k in range(len(chong_ong)):
            nhom_c.setdefault(goc_c(k), []).append(k)
        for ks in nhom_c.values():
            vung = shapely.unary_union([chong_ong[k][2] for k in ks])
            ong = sorted({x for k in ks for x in chong_ong[k][:2]})
            cc, xuyen = [], []
            for i in ong:
                _, W, u, L = hinh[i]
                c0, t0, t1 = _tim(mat[i], u, L)
                t = shapely.get_coordinates(vung) @ u - c0 @ u
                lo, hi = float(t.min()), float(t.max())
                ra = 0
                if hi < t1 - W:
                    cc.append((c0 + u * hi, W, u)); ra += 1
                if lo > t0 + W:
                    cc.append((c0 + u * lo, W, -u)); ra += 1
                xuyen.append(ra == 2)
            if all(xuyen) or len(cc) < 2:
                continue
            poly = vung if vung.geom_type == "Polygon" else shapely.convex_hull(vung)
            t = CM._ten(cc)
            if t is not None and t[0] != "noi_thang":
                ao.append((cc, poly, ong, (*t[:3], (t[3] + "; " if t[3] else "") + "ống thẳng chồng nhau")))
    # ống bẻ góc không vẽ phụ kiện: 2 đoạn ống thẳng nối nhau lệch trục -> co tại vạch nối
    if CM.GOC_GAY:
        for poly, t, ids, cc in CM._gay_khuc(cua, {i: x for i, x in ten.items() if la_ong[i]}, mat):
            ao.append((cc, poly, ids, t))
    for cc, poly, ids, (loai, kieu, goc, gc) in ao:
        pk.append((loai, kieu, goc, gc, poly, cc, ids, True))

    if not any(x[0] != "noi_thang" for x in pk):
        return None                                       # item không cho ra phụ kiện nào: để cắt mảnh làm
    out, manh_ve = [], []
    manh_nut = []                                          # (nút, mã mảnh) để biết 2 phụ kiện nối nhau trên tuyến
    cu_lay = []                                            # nút hàm cũ thay cho vùng dài bất thường
    for i in range(len(mat)):
        if i not in ten:
            manh_ve.append(dict(vung=np.round(np.asarray(mat[i].exterior.coords), 2).tolist(),
                                loai="le" if mong[i] or not la_ong[i] else "ong", cua=[]))
    for loai, kieu, goc, gc, poly, cc, ids, cat in pk:
        manh_ve.append(dict(vung=np.round(np.asarray(poly.exterior.coords), 2).tolist(), loai=loai,
                            cua=[[float(x[0][0]), float(x[0][1]), float(x[1])] for x in cc]))
        if loai == "noi_thang":
            continue
        if CM._vung_dai(poly, cc, Wmin):
            # vùng dài bất thường (cả đoạn ống, vd vách vẽ thành dải mảnh): hàm cũ có phụ kiện trong vùng thì lấy
            # của hàm cũ; không có thì thành cần xem, chỉ tô khúc quanh điểm đánh dấu
            vb = poly.buffer(0.6)
            cu_trong = [n for n in (ket_qua_cu.nut if ket_qua_cu is not None else [])
                        if n.loai not in ("noi_thang", "dau_tuyen") and vb.contains(shapely.Point(n.x, n.y))]
            if cu_trong:
                for n in cu_trong:
                    if all(n is not x for x in cu_lay):
                        cu_lay.append(n)
                continue
            gc = (gc + "; " if gc else "") + f"vùng dài bất thường (trước: {kieu})"
            loai, kieu, goc = "can_xem", "vung_dai", None
            poly = CM._thu_gon(poly, CM._rong_vung(cc, Wmin))
            cat = True
        p = np.asarray(poly.representative_point().coords[0])
        r = float(np.sqrt(poly.area / np.pi)) + 1
        o = Nut(loai, kieu, round(float(p[0]), 1), round(float(p[1]), 1), len(cc), 0, goc,
                [round(float(x[1]), 2) for x in cc], round(r, 2), (gc + "; " if gc else "") + "theo item")
        o.vung = np.round(np.asarray(poly.exterior.coords), 2).tolist()
        kd = np.unique(np.concatenate([ma_doan[i] for i in ids]))
        if cat:                                            # chỉ phần nét trong khúc ống quanh chỗ rẽ
            vb = poly.buffer(0.3)
            doan = []
            for k in kd:
                gk = shapely.LineString(S[k].reshape(2, 2)).intersection(vb)
                for q in shapely.get_parts(gk):
                    xy = shapely.get_coordinates(q)
                    if len(xy) >= 2 and q.length >= 0.3:
                        doan.append(np.round([*xy[0], *xy[-1]], 2).tolist())
            o.doan = doan
        else:
            o.doan = np.round(S[kd], 2).tolist()
        o.net = sorted({int(x) for x in net[kd]})
        out.append(o)
        manh_nut.append((o, set(ids)))

    # nét của item không khép được: lấy hàm cũ chỗ đó (chỉ nút sát các nét này, ngoài vùng đã đếm)
    so_cu = 0
    for n in cu_lay:
        n.ghi_chu = (n.ghi_chu + "; " if n.ghi_chu else "") + "hàm cũ"
        out.append(n)
        so_cu += 1
    if ket_qua_cu is not None and hong_k:
        phu_v = shapely.unary_union(list(mat)).buffer(0.6)
        g_hong = shapely.unary_union(shapely.linestrings(S[hong_k].reshape(-1, 2, 2))).buffer(1.5 * Wmin)
        for n in ket_qua_cu.nut:
            if n.loai in ("noi_thang", "dau_tuyen"):
                continue
            q = shapely.Point(n.x, n.y)
            if g_hong.contains(q) and not phu_v.contains(q) and all(n is not x for x in cu_lay):
                n.ghi_chu = (n.ghi_chu + "; " if n.ghi_chu else "") + "hàm cũ"
                out.append(n)
                so_cu += 1
    from . import _danh_dau_khu_day
    # 2 phụ kiện nối nhau qua <= 3 bước cửa (tê kẹp côn thu, co ngay sau côn): cùng tuyến, không tính khu dày
    ke = {i: {x[3] for x in c} for i, c in cua.items()}
    lien = set()
    for o, ids in manh_nut:
        toi, bien = set(ids), set(ids)
        for _ in range(3):
            bien = {j for i in bien for j in ke.get(i, ())} - toi
            toi |= bien
        for o2, ids2 in manh_nut:
            if o2 is not o and toi & ids2:
                lien.add((id(o), id(o2))); lien.add((id(o2), id(o)))
    _danh_dau_khu_day(out, lien)                          # cụm nhiều phụ kiện sát nhau (tủ, bó tuyến): cần xem
    W = sorted({round(float(x), 2) for x in rong[la_ong]}) if la_ong.any() else []
    return KetQua(nut=out, rong_trang=W), dict(manh=manh_ve, vach=[], so_cu=so_cu, so_item=len(np.unique(item)),
                                               so_manh=len(mat), phu=round(phu / tong, 3), che_do="item")
