"""BẢN THỬ (17/12): cách "chấm điểm, cắt mảnh, đếm cửa". Chạy song song với dem_phu_kien() cũ để so.

Các bước:
    1. Gộp đầu nét sát nhau (nét trùng lệch 0,1 pt), bỏ nét trùng.
    2. Chấm điểm: mọi đầu nét (đầu cung tròn cũng là điểm; điểm lấy mẫu giữa cung thì không).
    3. Vạch cắt: từ mỗi điểm bắn tia vuông góc với nét đi qua điểm đó; tia chạm vách song song cách 1 bề rộng
       -> vạch cắt. Đầu ống hở: nối 2 điểm cụt đối diện thành nắp.
    4. Cắt thành mảnh: mọi nét + vạch cắt + nắp -> các mặt kín (polygonize).
    5. Mảnh thang máng: mảnh nằm trong tuyến (lấy từ hàm cũ) hoặc mảnh nhỏ chạm >= 2 mảnh thang.
    6. Cửa: chỗ 2 mảnh thang giáp nhau. Đoạn vách nằm giữa 2 mảnh thang (nhánh cắm vào hông) cũng là cửa.
    7. Đặt tên theo cửa: 2 cửa đối diện cùng rộng = ống thẳng; khác rộng = côn thu; lệch góc = co;
       3 cửa = tê; 4 = tê chữ thập (vách 2 tuyến chạy xuyên qua = đi trên đi dưới); hơn 4 = cần xem.
    8. Gộp: 2 mảnh co liền nhau (co cong bị cắt đôi) -> 1 co.
    9. Chỗ không cắt được mảnh (không có vạch, không có điểm): lấy kết quả hàm cũ, ghi chú "hàm cũ".

Cần shapely >= 2.1.
"""
from __future__ import annotations

import numpy as np

from . import nguong as NG
from .hinh_hoc import be_rong, ghep_cap, gom_dai
from .ket_qua import KetQua, Nut
from .tuyen import doan_tuyen

DAI_CHUOI = 10.0   #   nét dài (pt) để xét chia cụm
VACH_DAY = 0       # vách vẽ dày (2 nét cách <= 0,8): tia giữa 2 nét trong được ngắn hơn tuyến tới 2 x VACH_DAY. Thử 0,8 cho p20 DEV_251_300: ra vạch cắt nhưng chưa ra tê (vách vụn chồng nhau) -> tạm tắt
GOP_CHUOI = 0.6    # cụm gộp đầu nét không dài quá 0,6 pt (chặn gộp bắc cầu qua chuỗi đầu nét sát nhau; 0 = tắt)
GOP = 0.3          # đầu nét cách nhau <= 0,3 pt: coi là một điểm
KEO = 0.3          # kéo dài mỗi đầu nét 0,3 pt khi cắt mặt, để chỗ hở nhỏ vẫn khép kín
SAT = 0.45         # 2 mảnh cách nhau <= 0,45 pt: coi là giáp nhau
THANG_COS = np.cos(np.radians(10))   # 2 cửa lệch <= 10° so với đối diện: thẳng hàng
THAN_LOE = 1.25                       # thân tê vai loe: r_in tới 1,25 x Wmax vẫn nhận nếu chạm đầu >= 2 mảnh thang (0 = tắt)
VACH_DOI = True                       # vách vẽ 2 nét sát nhau: chỉ 1 nét khi tính tuyến (_vach_doi)
KHE_GIUA = True                       # dải kẹp giữa 2 tuyến (chung vách 2 phía) là khe, không phải tuyến
UNG_CHAM_DAU = False                  # chỉ đếm chạm ĐẦU khi lan mảnh ứng viên: tắt (ống vẽ nhiều nét song song thì mảnh lòng chạm hông là thường, DEV_101_150_V43_p35 ra côn giả); thay bằng chặn mảnh trong dải khe (khe_R)
XUYEN_MOT_CAP = True                  # ngã tư: 1 cặp cửa đối diện nằm trên vách liền là đủ gọi đi trên đi dưới
GOC_GAY = 5.0                         # 2 mảnh ống thẳng nối nhau, trục lệch >= 5°: co tại vạch nối (_gay_khuc)
LECH_RONG = 0.15   # 2 cửa lệch bề rộng > 15%: đổi cỡ
NOI_KHE = False    # nối khe chỗ lớp kia đè ngang: thử p13 làm hỏng 1 tê, không sửa được chỗ nào -> tạm tắt
TACH_GIAO = True   # tách mảnh giao cắt (2 tuyến đi qua nhau) khỏi phụ kiện bên cạnh
BO_VACH_TRUNG = True  # không dựng vạch cắt chồng lên vạch nối đã vẽ (lệch vài độ -> khe mỏng, mất cửa)
GOP_TUI = True    # túi nhỏ ở miệng nhánh (thành ống chính vẽ chạy qua miệng) hoà vào mảnh bên cạnh
GOP_NGA_TU = True  # ngã tư có vát, thành ống vẽ liền qua tâm: lòng ngã tư không phải chỗ 2 tuyến đi qua nhau
KHONG_GOP_HONG = True  # không hoà qua đường giáp dọc hông đoạn ống dài (bó nhiều ống sát nhau, p46)
DINH_GAY = False  # đỉnh gãy vuông của nét gấp khúc làm điểm bắn vạch cắt (thang vẽ polyline liền, p48)
VUNG_TO_DAI = 10.0  # vùng phụ kiện dài hơn 10 lần bề rộng ống (trung vị bề rộng cửa): bỏ, dùng hàm cũ chỗ đó (0 = tắt)
GIU_ONG_DAI = False  # đầu ống thẳng dài chồng vào lòng ống kia: giữ đầu ống làm cửa (sửa p29 nhưng làm đổi nhiều chỗ p7, p13, p12 -> tắt)
THEO_ITEM = True  # có mã item (drawing PDF) thì đếm theo item trước (theo_item.py); trang không vẽ theo item mới cắt mảnh
NOI_NET_DUT = False  # nối cả khe ngắn không có lớp kia (nét đứt): thử trên p13 làm hỏng 1 tê, tạm tắt
PHU_CHI_MANH_RA = False  # (theo_co.che_do_co bật; Studio + openstroke đều chạy qua theo_co) chỗ "đã cắt được" (chặn nút hàm cũ) chỉ gồm mảnh ra phụ kiện / ống thẳng 2 cửa; mảnh 0-1 cửa,
#                         mảnh rò thành vùng lớn không chặn (OKR2711_BOSUNG_ELC_V39_p2: mảnh rò chặn mất tê + 4 co của hàm cũ)


def doan_cong(pts, kieu, ma=None, so_khuc: int = 6):
    """Như hinh_hoc.doan_va_net nhưng cung tròn (kiểu 1) chia thành so_khuc đoạn theo đường cong thật.
    Trả về (S, net, la_dau): la_dau[k] = (đầu 0 là đầu nét thật, đầu 1 là đầu nét thật)."""
    pts = np.asarray(pts, float)
    ma = np.arange(len(pts)) if ma is None else np.asarray(ma)
    S, net, dau = [], [], []
    for q, k, m in zip(pts, np.asarray(kieu), ma):
        if k == 0:
            S.append([*q[0], *q[1]]); net.append(m); dau.append((True, True))
        elif k == 1:
            t = np.linspace(0, 1, so_khuc + 1)[:, None]
            B = ((1 - t) ** 3) * q[0] + 3 * ((1 - t) ** 2) * t * q[1] + 3 * (1 - t) * t ** 2 * q[2] + t ** 3 * q[3]
            for i in range(so_khuc):
                S.append([*B[i], *B[i + 1]]); net.append(m); dau.append((i == 0, i == so_khuc - 1))
        elif k == 2:
            (x0, y0), (x1, y1) = q[0], q[1]
            S.extend([[x0, y0, x1, y0], [x1, y0, x1, y1], [x1, y1, x0, y1], [x0, y1, x0, y0]])
            net += [m] * 4; dau += [(True, True)] * 4
        else:
            S.extend([*q[i], *q[(i + 1) % 4]] for i in range(4)); net += [m] * 4; dau += [(True, True)] * 4
    return np.asarray(S, float).reshape(-1, 4), np.asarray(net, int), np.asarray(dau, bool).reshape(-1, 2)


def _tach_chuoi(P, r):
    """Cụm gộp bắc cầu (A gần B, B gần C...) dài quá GOP_CHUOI: chia lại bằng liên kết đầy đủ (mọi cặp trong cụm
    cách nhau <= GOP_CHUOI). Không thì chuỗi đầu nét nhỏ ở góc co nối cả 2 vách của ống hẹp (p35: 503 và 505)."""
    from scipy.cluster.hierarchy import fcluster, linkage
    r = r.copy()
    Ld = np.hypot(*(P[0::2] - P[1::2]).T)                 # độ dài nét của từng đầu (P = S.reshape(-1, 2))
    _, inv, so = np.unique(r, return_inverse=True, return_counts=True)
    for k in np.flatnonzero(so > 2):
        idx = np.flatnonzero(inv == k)
        Q = P[idx]
        if np.hypot(*(Q.max(0) - Q.min(0))) <= GOP_CHUOI:
            continue
        # chỉ chia khi cụm nối đầu của >= 2 nét dài cách xa nhau (vách 2 ống); cụm toàn nét vụn (ký hiệu tròn
        # gạch dày, DEV_51_100_V43_p8) giữ gộp như cũ, không thì ra hàng loạt phụ kiện giả
        dai = Q[Ld[idx // 2] >= DAI_CHUOI]
        if len(dai) < 2 or np.hypot(*(dai.max(0) - dai.min(0))) <= GOP_CHUOI:
            continue
        nh = fcluster(linkage(Q, "complete"), GOP_CHUOI, "distance")
        for g in np.unique(nh):
            m = idx[nh == g]
            r[m] = m.min()
    return r


def _gop_dau(S, dau):
    """Gom đầu nét cách nhau <= GOP về 1 điểm, bỏ đoạn rỗng và đoạn trùng."""
    P = S.reshape(-1, 2)
    from scipy.spatial import cKDTree
    cap = cKDTree(P).query_pairs(GOP, output_type="ndarray")
    cha = np.arange(len(P))

    def goc(i):
        while cha[i] != i:
            cha[i] = cha[cha[i]]
            i = cha[i]
        return i
    for a, b in cap:
        ra, rb = goc(a), goc(b)
        if ra != rb:
            cha[max(ra, rb)] = min(ra, rb)
    r = np.array([goc(i) for i in range(len(P))])
    if GOP_CHUOI:
        r = _tach_chuoi(P, r)
    tb = np.zeros_like(P)
    np.add.at(tb, r, P)
    so = np.bincount(r, minlength=len(P))[:, None]
    P2 = (tb / np.maximum(so, 1))[r]
    S2 = P2.reshape(-1, 4)
    giu = np.hypot(S2[:, 2] - S2[:, 0], S2[:, 3] - S2[:, 1]) > 1e-6
    k = np.sort(r.reshape(-1, 2), axis=1)
    _, dau_tien = np.unique(k, axis=0, return_index=True)
    trung = np.zeros(len(S2), bool)
    trung[dau_tien] = True
    giu &= trung
    return S2, giu, dau


def _noi_khe(S, giu, Wmin, Wmax, S_khac=None):
    """Nối khe trên vách của CHÍNH lớp đang đếm: 2 đầu hở thẳng hàng, quay mặt vào nhau, và
      - khe ngắn <= 0,6 x bề rộng nhỏ (nét đứt), hoặc
      - khe <= 1,5 x bề rộng lớn mà có nét của lớp kia đi ngang qua (busway đè lên thang, hay ngược lại).
    Trả về (đoạn nối N x 4, chỉ số đầu nét đã nối trong S.reshape(-1, 2))."""
    import shapely
    from scipy.spatial import cKDTree
    idx = np.flatnonzero(giu)
    if len(idx) < 2:
        return np.zeros((0, 4)), np.zeros(0, int)
    P = S.reshape(-1, 2)
    Pi = np.concatenate([2 * idx, 2 * idx + 1])
    kd = cKDTree(P[Pi])
    so = np.array([len(x) for x in kd.query_ball_point(P[Pi], 0.05)])
    geom = shapely.linestrings(S[idx].reshape(-1, 2, 2))
    tr = shapely.STRtree(geom)
    gi, _ = tr.query(shapely.points(P[Pi]), predicate="dwithin", distance=0.3)
    cham = np.bincount(gi, minlength=len(Pi))
    mo = Pi[(so == 1) & (cham == 1)]                      # đầu hở: không chạm đầu nét hay nét nào khác
    if len(mo) < 2:
        return np.zeros((0, 4)), np.zeros(0, int)
    v = S[:, 2:] - S[:, :2]
    u = v / np.maximum(np.hypot(v[:, 0], v[:, 1]), 1e-9)[:, None]
    ra = np.where((mo % 2 == 1)[:, None], u[mo // 2], -u[mo // 2])   # hướng ra ngoài nét
    tb = None
    if S_khac is not None and len(S_khac):
        tb = shapely.STRtree(shapely.linestrings(np.asarray(S_khac, float).reshape(-1, 2, 2)))
    xa = 1.5 * Wmax if tb is not None else 0.6 * Wmin
    kd2 = cKDTree(P[mo])
    ung = {}
    for i, js in enumerate(kd2.query_ball_point(P[mo], xa)):
        p, d = P[mo[i]], ra[i]
        best = None
        for j in js:
            if j == i or ra[j] @ d > -0.995:
                continue
            w = P[mo[j]] - p
            l = np.hypot(*w)
            if l < 1e-6 or w @ d < 0.995 * l:
                continue
            if l > 0.6 * Wmin or not NOI_NET_DUT:         # khe dài: chỉ nối khi lớp kia đi ngang qua
                if tb is None or not len(tb.query(shapely.linestrings([p, P[mo[j]]]), predicate="intersects")):
                    continue
            if best is None or l < best[0]:
                best = (l, j)
        if best is not None:
            ung[i] = best[1]
    noi, dau = [], []
    for i, j in ung.items():
        if i < j and ung.get(j) == i:                     # 2 đầu chọn nhau
            noi.append([*P[mo[i]], *P[mo[j]]]); dau += [mo[i], mo[j]]
    return np.asarray(noi, float).reshape(-1, 4), np.asarray(dau, int)


def _diem_cheo(geom, Sg, R):
    """Điểm 2 vách cắt chéo qua nhau (cả 2 nét đi tiếp qua điểm đó), nằm trong một tuyến dài.
    Đây là góc trong của chỗ 2 ống vẽ chồng lên nhau: chấm điểm ở viền ngoài vùng."""
    import shapely
    tr = shapely.STRtree(geom)
    a_, b_ = tr.query(geom, predicate="crosses")
    m = a_ < b_
    a_, b_ = a_[m], b_[m]
    if not len(a_):
        return np.zeros((0, 2))
    X = shapely.intersection(geom[a_], geom[b_])
    ok = shapely.get_type_id(X) == 0
    a_, b_, X = a_[ok], b_[ok], X[ok]
    if not len(X):
        return np.zeros((0, 2))
    p = shapely.get_coordinates(X)
    d = np.minimum.reduce([np.hypot(*(p - Sg[k][:, :2]).T) for k in (a_, b_)] +
                          [np.hypot(*(p - Sg[k][:, 2:]).T) for k in (a_, b_)])
    p = p[d > 2 * SAT]                                     # sát đầu nét: chữ T, đã có điểm rồi
    if not len(p) or not R:
        return p
    hcn = [shapely.Polygon([q["p0"] - q["u"] * 0.5 + q["n"] * (q["d"] / 2 + 0.5),
                            q["p1"] + q["u"] * 0.5 + q["n"] * (q["d"] / 2 + 0.5),
                            q["p1"] + q["u"] * 0.5 - q["n"] * (q["d"] / 2 + 0.5),
                            q["p0"] - q["u"] * 0.5 - q["n"] * (q["d"] / 2 + 0.5)]) for q in R]
    i, _ = shapely.STRtree(np.array(hcn, dtype=object)).query(shapely.points(p), predicate="intersects")
    return p[np.unique(i)]


def _tia(S, nguon, Wmin, Wmax, tree, R, them=None, rong_trang=()):
    """Bắn tia vuông góc từ mỗi điểm nguồn. Trả về list vạch cắt [x0,y0,x1,y1].

    Giữ vạch khi: tia chạm vách song song cách 0,45 x bề rộng nhỏ .. 1,4 x bề rộng lớn, và
      - chạm đúng một điểm của vách bên kia (2 điểm đối diện = vạch cắt chắc), hoặc
      - tia đi từ điểm chạm (đầu nét này nằm giữa một nét khác: nhánh cắm vào hông), hoặc
      - tia đi từ điểm cắt chéo (them: 2 vách chồng nhau)."""
    import shapely
    from scipy.spatial import cKDTree
    P = S.reshape(-1, 2)
    kd = cKDTree(P)
    v = S[:, 2:] - S[:, :2]
    L = np.hypot(v[:, 0], v[:, 1])
    u = v / np.maximum(L, 1e-9)[:, None]
    xa = 1.4 * Wmax
    ra, goc_tia, huong, cham, rong_tia, xuyen, gay = [], [], [], [], [], [], []
    Pn = P[nguon]
    so_dau = len(Pn)
    if them is not None and len(them):
        Pn = np.vstack([Pn, them])
    pt = shapely.points(Pn)
    gan_i, gan_j = tree.query(pt, predicate="dwithin", distance=SAT)
    # vách dọc tuyến: nét song song với trục một tuyến chứa điểm nguồn
    hcn = [shapely.Polygon([q["p0"] - q["u"] * q["d"] / 2 + q["n"] * (q["d"] / 2 + 0.5),
                            q["p1"] + q["u"] * q["d"] / 2 + q["n"] * (q["d"] / 2 + 0.5),
                            q["p1"] + q["u"] * q["d"] / 2 - q["n"] * (q["d"] / 2 + 0.5),
                            q["p0"] - q["u"] * q["d"] / 2 - q["n"] * (q["d"] / 2 + 0.5)]) for q in R]
    truc_diem = {}
    if hcn:
        a_, b_ = shapely.STRtree(np.array(hcn, dtype=object)).query(pt, predicate="intersects")
        for a, b in zip(a_, b_):
            truc_diem.setdefault(a, []).append((R[b]["u"], R[b]["d"]))
    def dinh_gay(e):
        """Đầu nét e trùng đầu một nét khác gần vuông góc (|sin| > 0,9)."""
        k = e // 2
        for f in kd.query_ball_point(P[e], 0.05):
            if f // 2 != k and abs(u[k, 0] * u[f // 2, 1] - u[k, 1] * u[f // 2, 0]) > 0.9:
                return True
        return False

    for ii, j in zip(gan_i, gan_j):
        rong_ok = [dd for uu, dd in truc_diem.get(ii, []) if abs(u[j] @ uu) >= 0.98]
        if not rong_ok:
            continue
        p = Pn[ii]
        giua = ii >= so_dau or min(np.hypot(*(p - S[j, :2])), np.hypot(*(p - S[j, 2:]))) > 2 * SAT   # p nằm giữa nét j
        la_gay = not giua and DINH_GAY and ii < so_dau and dinh_gay(nguon[ii])
        if la_gay:
            giua = True           # đỉnh gãy gần vuông của nét gấp khúc (góc trong co, chân tê): vạch cắt không cần điểm đối diện
        n = np.array([-u[j, 1], u[j, 0]])
        for sg in (1.0, -1.0):
            ra.append(shapely.linestrings([p + sg * n * 0.4, p + sg * n * xa]))
            goc_tia.append(p); huong.append((sg * n, u[j])); cham.append(giua); rong_tia.append(rong_ok)
            xuyen.append(ii >= so_dau); gay.append(la_gay)
    if not ra:
        return []
    ra = np.array(ra, dtype=object)
    ti, sj = tree.query(ra, predicate="intersects")
    cham_tia, doc = {}, {}
    for a, b in zip(ti, sj):
        p = goc_tia[a]; n, ud = huong[a]
        q0, w = S[b, :2], v[b]
        den = n[0] * w[1] - n[1] * w[0]
        if abs(den) < 0.02 * max(L[b], 1e-9):      # nét nằm dọc theo tia
            tc = max(0.0, min((S[b, :2] - p) @ n, (S[b, 2:] - p) @ n))
            doc[a] = min(doc.get(a, np.inf), tc)
            continue
        d = q0 - p
        t = (d[0] * w[1] - d[1] * w[0]) / den
        if t >= 0.4:
            cham_tia.setdefault(a, []).append((t, b))
    best = {}
    for a, ds in cham_tia.items():
        ds.sort()
        ud = huong[a][1]
        if xuyen[a]:
            # tia từ điểm cắt chéo: đi xuyên nét chồng bên trong, dừng ở vách song song đầu tiên
            ds = [x for x in ds if abs(ud[0] * u[x[1], 1] - ud[1] * u[x[1], 0]) <= 0.1] or ds
        best[a] = ds[0]
    out = []
    for a, (t, b) in best.items():
        if doc.get(a, np.inf) <= t:                # tia chạy dọc một nét trước khi tới vách: góc vách, bỏ
            continue
        p = goc_tia[a]; n, ud = huong[a]
        if not any(abs(t - dd) <= 0.15 * dd + 0.2 or VACH_DAY and dd - min(2 * VACH_DAY, 0.3 * dd) <= t <= dd
                   for dd in rong_tia[a]) and not (   # vách dày 2 nét: tia nét trong -> nét trong ngắn hơn tuyến
                gay[a] and any(abs(t - dd) <= 0.1 * dd + 0.2 for dd in rong_trang)):   # vạch dài đúng bề rộng tuyến
            # (tia từ đỉnh gãy: được khớp bề rộng bất kỳ ống nào của trang, vì bó ống sát nhau hay bị ghép
            #  nhầm thành 1 tuyến rộng)
            continue
        if abs(ud[0] * u[b, 1] - ud[1] * u[b, 0]) > 0.1:      # vách bên kia phải song song
            continue
        q = p + n * t
        if not cham[a] and kd.query(q)[0] > 2 * SAT:          # không có điểm đối diện, không phải điểm chạm
            continue
        if BO_VACH_TRUNG and _co_net_noi(p, q, P, kd):                          # vạch nối đã vẽ sẵn (hơi xiên): không dựng chồng
            continue
        out.append([*p, *q])
    return out


def _co_net_noi(p, q, P, kd, tol=2 * SAT):
    """Có nét vẽ đi từ gần p tới gần q không (vạch nối của bản vẽ trùng vạch cắt). Dựng chồng một vạch lệch
    vài độ lên nó sẽ tạo khe mỏng giữa 2 mảnh, làm mất cửa."""
    v = q - p
    lv = np.hypot(*v)
    for e in kd.query_ball_point(p, tol):
        w = P[e ^ 1] - P[e]
        lw = np.hypot(*w)
        if np.hypot(*(P[e ^ 1] - q)) > tol or lw < 1e-9 or abs(v[0] * w[1] - v[1] * w[0]) > 0.1 * lv * lw:
            continue                                       # phải cùng hướng tia (lệch <= ~6°), 2 đầu sát 2 đầu vạch
        nn = np.array([-w[1], w[0]]) / lw
        lech = max(abs((p - P[e]) @ nn), abs((q - P[e]) @ nn))
        if 0.1 < lech <= 0.6:
            return True       # lệch 0,1..0,6: tạo khe mỏng -> bỏ tia. Trùng khít thì giữ (tia chạm hẳn 2 vách, giúp khép
            #                   mặt); xa hơn 0,6 là vạch cắt riêng
    return False


def _nap(S, giu, tree, Wmin, Wmax):
    """Nối 2 điểm cụt đối diện (đầu ống hở) thành nắp."""
    import shapely
    P = S.reshape(-1, 2)
    v = S[:, 2:] - S[:, :2]
    L = np.hypot(v[:, 0], v[:, 1])
    u = v / np.maximum(L, 1e-9)[:, None]
    idx = np.flatnonzero(giu)
    dau, huong = [], []
    for k in idx:
        for e in (0, 1):
            p = P[2 * k + e]
            ch = tree.query(shapely.points(p), predicate="dwithin", distance=SAT)
            if len(ch) <= 1:                          # chỉ chạm chính nó
                dau.append(p); huong.append(u[k])
    if len(dau) < 2:
        return []
    from scipy.spatial import cKDTree
    D = np.array(dau)
    out = []
    for a, b in cKDTree(D).query_pairs(1.4 * Wmax):
        w = D[b] - D[a]
        l = np.hypot(*w)
        if l < 0.45 * Wmin:
            continue
        if abs(huong[a][0] * huong[b][1] - huong[a][1] * huong[b][0]) > 0.1:
            continue
        if abs(w @ huong[a]) / l > 0.2:
            continue
        out.append([*D[a], *D[b]])
    return out


def _cua(A, B, tol=SAT):
    """Cửa giữa mảnh A và B: (tâm, bề rộng, pháp tuyến hướng ra khỏi A) hoặc None."""
    c = _cua_ct(A, B, tol)
    return None if c is None else (c["tam"], c["rong"], c["n"])


def _cua_hai(A, B, tol=SAT):
    """Tính cửa từ cả 2 phía (phía mảnh mỏng hay ra bề rộng sai), lấy phía rộng hơn.
    Trả dict như _cua_ct, pháp tuyến n hướng ra khỏi A; hoặc None."""
    ca, cb = _cua_ct(A, B, tol), _cua_ct(B, A, tol)
    if ca is None and cb is None:
        return None
    if cb is not None and (ca is None or cb["rong"] > ca["rong"]):
        cb = dict(cb)
        cb["n"] = -cb["n"]
        return cb
    return ca


def _cua_ct(A, B, tol=SAT):
    """Như _cua nhưng trả dict: tam, rong, n, dau (2 đầu cửa), dai_giap (tổng chiều dài phần giáp)."""
    import shapely
    g = A.boundary.intersection(B.buffer(tol))
    if g.is_empty:
        return None
    ds = [s for s in getattr(g, "geoms", [g]) if s.length > 0]
    if not ds:
        return None
    # hướng cửa = đoạn thẳng dài nhất trong phần giáp nhau (bỏ đuôi dọc vách, góc vát)
    best = None
    for s in ds:
        c = np.asarray(s.coords)
        dv = c[1:] - c[:-1]
        ln = np.hypot(dv[:, 0], dv[:, 1])
        k = int(ln.argmax())
        if best is None or ln[k] > best[0]:
            best = (ln[k], dv[k] / max(ln[k], 1e-12))
    if best is None or best[0] < 1e-9:
        return None
    truc = best[1]
    allc = np.vstack([np.asarray(s.coords) for s in ds])
    t = allc @ truc
    s_ = allc @ np.array([-truc[1], truc[0]])
    # bỏ phần đuôi dọc vách: chỉ lấy điểm nằm trên đường cửa
    m = np.abs(s_ - np.median(s_)) <= tol + 0.05
    if m.sum() < 2:
        return None
    lo, hi = t[m].min(), t[m].max()
    # phần dư do nới tol: chỉ lấy đoạn nằm trong cả A và B (đỉnh của 2 mảnh nằm trên đường cửa)
    s0 = np.median(s_)
    for P_ in (np.asarray(A.exterior.coords), np.asarray(B.exterior.coords)):
        sp = P_ @ np.array([-truc[1], truc[0]])
        tp = P_ @ truc
        k = np.abs(sp - s0) <= tol + 0.05
        if k.sum() >= 2:
            lo, hi = max(lo, tp[k].min()), min(hi, tp[k].max())
    rong = float(hi - lo)
    if rong <= 0:
        return None
    tam = allc[m].mean(0)
    n = np.array([-truc[1], truc[0]])
    dau = (truc * lo + n * s0, truc * hi + n * s0)
    rp = np.asarray(A.representative_point().coords[0])
    if (tam - rp) @ n < 0:
        n = -n
    return dict(tam=tam, rong=rong, n=n, dau=dau, dai_giap=float(sum(s.length for s in ds)))


def _ten(cua):
    """cua: list (tâm, rộng, pháp tuyến ra). Trả về (loai, kieu, goc, ghi_chu)."""
    k = len(cua)
    if k < 2:
        return None
    if k == 2:
        (_, w1, n1), (_, w2, n2) = cua
        lech = abs(w1 - w2) / max(w1, w2)
        cos = float(n1 @ n2)
        if cos <= -THANG_COS:
            if lech > LECH_RONG:
                return "con_thu", "con_thu", None, f"{max(w1, w2):.1f} -> {min(w1, w2):.1f}"
            return "noi_thang", "ong_thang", None, ""
        goc = 180.0 - float(np.degrees(np.arccos(np.clip(cos, -1, 1))))
        if goc > 135:
            return "can_xem", "quay_dau", round(goc, 1), "2 cửa cùng phía"
        if lech > LECH_RONG:
            return "co", "co_thu", round(goc, 1), "co + đổi cỡ"
        return "co", "co", round(goc, 1), ""
    if k == 3:
        N = [c[2] for c in cua]
        doi = any(N[i] @ N[j] <= -THANG_COS for i in range(3) for j in range(i + 1, 3))
        return ("tee", "tee", None, "") if doi else ("tee", "tee_chu_y", None, "chạc chữ Y")
    if k == 4:
        return "tee", "tee_chu_thap", None, "ngã tư"
    return "can_xem", f"{k}_cua", None, f"{k} cửa"


def _vach_doi(S, giu, gan: float = 0.6):
    """Vách vẽ 2 nét song song sát nhau (cách < 0,6, chồng >= 80% nét ngắn): đánh dấu nét ngắn hơn để bỏ khi
    tính tuyến (không thì 2 nét tạo ra hàng loạt dải cùng bề rộng, bị coi là gạch chéo, mất cả tuyến)."""
    bo = np.zeros(len(S), bool)
    idx = np.flatnonzero(giu)
    a, b = S[idx, :2], S[idx, 2:]
    v = b - a
    L = np.hypot(v[:, 0], v[:, 1])
    ok = L >= 1.0
    dai = L >= 3.0          # chỉ nét dài mới xét vách đôi (nét vụn ở miệng nhánh, nét tim ngắn thì giữ)
    u = np.zeros_like(v)
    u[ok] = v[ok] / L[ok, None]
    for i in np.flatnonzero(ok):
        if bo[idx[i]]:
            continue
        j = np.flatnonzero(ok)
        j = j[(j != i) & ~bo[idx[j]]]
        cr = np.abs(u[i, 0] * u[j, 1] - u[i, 1] * u[j, 0])
        j = j[cr <= 0.02]
        if not len(j):
            continue
        n = np.array([-u[i, 1], u[i, 0]])
        ds = ((a[j] + b[j]) / 2 - a[i]) @ n
        pa, pb = (a[j] - a[i]) @ u[i], (b[j] - a[i]) @ u[i]
        chung = np.minimum(L[i], np.maximum(pa, pb)) - np.maximum(0, np.minimum(pa, pb))
        song = j[(chung >= 0.5 * np.minimum(L[i], L[j])) & (np.abs(ds) < 3 * gan)]   # nét song song kề bên
        dsong = ((a[song] + b[song]) / 2 - a[i]) @ n
        j, ds, chung = j[np.abs(ds) < gan], ds[np.abs(ds) < gan], chung[np.abs(ds) < gan]
        for k, g, ch in zip(j, ds, chung):
            if abs(g) <= 0.02 or ch < 0.8 * min(L[i], L[k]) or not (dai[i] and dai[k]):
                continue
            # có nét song song khác trong 3 x khe (ống hẹp có nét tim, nét lip): không phải vách đôi
            khac = (np.abs(dsong) > 0.02) & (np.abs(dsong - g) > 0.02)
            if np.any(khac & ((np.abs(dsong) < 3 * abs(g)) | (np.abs(dsong - g) < 3 * abs(g)))):
                continue
            bo[idx[k] if L[k] <= L[i] else idx[i]] = True
    return bo


def _bo_khe_giua(R):
    """Khe giữa 2 tuyến song song sát nhau: dải có dải khác chung vách ở CẢ 2 phía (chồng >= 50%) và không rộng
    hơn hẳn 2 dải đó -> khe, không phải tuyến (tuyến thật vẽ vách riêng; khe có thể rộng bằng 1 tuyến)."""
    if len(R) < 3:
        return R, []
    bo = set()
    for i, r in enumerate(R):
        phia = {1: [], -1: []}
        for j, q in enumerate(R):
            if j == i or abs(float(q["u"] @ r["u"])) < 0.999:
                continue
            lech = float((q["p0"] + q["p1"]) / 2 @ r["n"] - r["c"])
            if abs(abs(lech) - (q["d"] + r["d"]) / 2) > 0.3 + 0.1 * min(q["d"], r["d"]):
                continue
            a0, a1 = sorted((q["p0"] @ r["u"], q["p1"] @ r["u"]))
            if min(a1, r["t1"]) - max(a0, r["t0"]) < 0.5 * min(r["L"], q["L"]):
                continue
            phia[1 if lech > 0 else -1].append(q["d"])
        if phia[1] and phia[-1] and r["d"] <= 1.2 * max(max(phia[1]), max(phia[-1])):
            bo.add(i)
    return [r for i, r in enumerate(R) if i not in bo], [R[i] for i in sorted(bo)]


def _vung_dai(poly, cc, Wmin):
    """Vùng phụ kiện dài > VUNG_TO_DAI lần bề rộng (_rong_vung): cả đoạn ống, không phải phụ kiện."""
    import shapely
    if not VUNG_TO_DAI or not cc:
        return False
    hcn = shapely.minimum_rotated_rectangle(poly)
    canh = np.hypot(*np.diff(np.asarray(hcn.exterior.coords)[:3], axis=0).T)
    return float(canh.max()) > VUNG_TO_DAI * _rong_vung(cc, Wmin)


def _rong_vung(cc, Wmin):
    """Thước đo bề rộng của 1 phụ kiện: trung vị bề rộng các cửa (1 cửa rộng bất thường, vd 42 pt ở vách vẽ dải
    mảnh, không làm vùng dài thành hợp lệ; côn thu / co đổi cỡ không bị đo theo cửa nhỏ), không nhỏ hơn ống nhỏ nhất."""
    return max(float(np.median([float(x[1]) for x in cc])), Wmin)


def _thu_gon(poly, W):
    """Vùng dài bất thường giữ lại làm cần xem: chỉ tô khúc quanh điểm đánh dấu (bán kính 1,5 W), không tô cả ống."""
    import shapely
    p = poly.representative_point()
    W = min(W, max(2 * float(shapely.maximum_inscribed_circle(poly, 0.05).length), 1.0))   # cửa rộng giả: theo bề dày vùng
    g = poly.intersection(p.buffer(1.5 * W))
    if g.geom_type != "Polygon":
        parts = [x for x in shapely.get_parts(g) if x.geom_type == "Polygon"]
        g = max(parts, key=lambda x: x.area) if parts else p.buffer(W)
    return g


def _gay_khuc(cua, ten, mat):
    """Ống bẻ góc không vẽ phụ kiện: 2 mảnh ống thẳng (mỗi mảnh 2 cửa đối nhau, dài >= bề rộng) nối nhau qua
    1 vạch mà trục lệch >= GOC_GAY -> 1 co tại vạch nối (mỗi mảnh chỉ lệch nửa góc nên không mảnh nào thành co).
    cua: {i: [(tâm, rộng, pháp tuyến, j, ...)]}; ten: {i: (loai, ...)}.
    Trả list (đa giác vùng, (loai, kieu, goc, ghi_chu), [i, j], cửa)."""
    import shapely
    truc = {}
    for i, c in cua.items():
        if ten.get(i, ("",))[0] != "noi_thang" or len(c) != 2:
            continue
        p0, p1 = (np.asarray(x[0], float) for x in c)
        L = float(np.hypot(*(p1 - p0)))
        if L < max(c[0][1], c[1][1]):
            continue
        truc[i] = (p1 - p0) / L
    out = []
    for i in truc:
        for x in cua[i]:
            j = x[3]
            if j <= i or j not in truc:
                continue
            tam = np.asarray(x[0], float)
            xa = [y for y in cua[i] if y[3] != j]
            xb = [y for y in cua[j] if y[3] != i]
            if len(xa) != 1 or len(xb) != 1:
                continue
            # góc bẻ đo bằng pháp tuyến 2 cửa xa (hướng trục từng ống), không bằng tâm cửa (cửa phủ 1 phần cạnh
            # thì tâm lệch, ống thẳng thành gãy giả)
            na, nb = np.asarray(xa[0][2], float), np.asarray(xb[0][2], float)
            goc = 180.0 - float(np.degrees(np.arccos(np.clip(float(na @ nb), -1, 1))))
            if goc < GOC_GAY:
                continue
            cc = [(tam, xa[0][1], na), (tam, xb[0][1], nb)]
            w = max(cc[0][1], cc[1][1])
            vung = shapely.Point(*tam).buffer(0.75 * w).intersection(shapely.unary_union([mat[i], mat[j]]))
            if vung.geom_type != "Polygon":
                vung = shapely.convex_hull(vung)
            lech = abs(cc[0][1] - cc[1][1]) / max(w, 1e-9) > LECH_RONG
            out.append((vung, ("co", "co_thu" if lech else "co", round(goc, 1),
                               "ống bẻ góc tại vạch nối" + ("; co + đổi cỡ" if lech else "")), [i, j], cc))
    return out


def _xuyen_qua(A, cua, S_geom, tree, d):
    """Ngã tư mà vách 2 tuyến chạy xuyên qua mảnh (mỗi cửa nằm trên 1 nét dài vươn ra 2 bên): đi trên đi dưới."""
    import shapely
    qua = []
    for tam, w, n in cua:
        truc = np.array([-n[1], n[0]])
        ok = False
        for j in tree.query(shapely.points(tam), predicate="dwithin", distance=SAT):
            c = np.asarray(S_geom[j].coords)
            v = c[1] - c[0]
            l = np.hypot(*v)
            if l < 1e-9 or abs(v @ truc) / l < 0.98:
                continue
            t = (c - tam) @ truc
            if t.min() < -w / 2 - 0.5 * d and t.max() > w / 2 + 0.5 * d:
                ok = True
                break
            if t.min() < -0.8 * w and t.max() > 0.8 * w:
                ok = ok or 0.5                 # vươn quá cửa 0,3 x bề rộng cửa: chỉ dùng cho luật 1 cặp
        qua.append(ok)
    if all(q is True for q in qua):
        return True
    if not XUYEN_MOT_CAP:
        return False
    # 1 cặp cửa đối diện đều nằm trên vách liền: vách tuyến kia chạy liền qua 2 miệng nhánh -> không thông nhau
    # (ngã tư thật không có vách chạy qua miệng nhánh; vách tuyến kia có thể chỉ bắt đầu ở mép phụ kiện sát bên)
    for i in range(len(cua)):
        for j in range(i + 1, len(cua)):
            if qua[i] and qua[j] and float(np.asarray(cua[i][2]) @ np.asarray(cua[j][2])) < -0.9:
                return True
    return False


def _gop_khe_mong(mat, R):
    """Khe mỏng nằm trong tuyến (giữa 2 vạch nối kép, giữa thanh ngang vẽ 2 nét): gộp vào mảnh bên cạnh
    giáp dài nhất, để 2 mảnh hai bên khe giáp thẳng nhau."""
    import shapely
    if not R or len(mat) < 2:
        return mat
    hcn, dd = [], []
    for q in R:
        h = q["d"] / 2 - 0.25
        if h > 0:
            a, b, n = q["p0"], q["p1"], q["n"]
            hcn.append(shapely.Polygon([a + n * h, b + n * h, b - n * h, a - n * h])); dd.append(q["d"])
    if not hcn:
        return mat
    r_in = shapely.length(shapely.maximum_inscribed_circle(mat, 0.02))
    rp = shapely.point_on_surface(mat)
    a_, b_ = shapely.STRtree(np.array(hcn, dtype=object)).query(rp, predicate="dwithin", distance=0.5)
    d_loc = np.full(len(mat), np.inf)
    np.minimum.at(d_loc, a_, np.array(dd)[b_])
    # khe mỏng, hoặc mảnh tam giác nhỏ ở chỗ gãy góc cắt vát
    mong = np.isfinite(d_loc) & (r_in < 0.15 * d_loc) & (r_in > 0.01)
    so_dinh = shapely.get_num_coordinates(shapely.simplify(mat, 0.15)) - 1
    tam_giac = np.isfinite(d_loc) & (so_dinh <= 3) & (shapely.area(mat) < 0.6 * d_loc ** 2)
    mong |= tam_giac
    if not mong.any():
        return mat
    mt = shapely.STRtree(mat)
    cha = np.arange(len(mat))
    for i in np.flatnonzero(mong):
        best, bl = None, 0.0
        for j in mt.query(mat[i], predicate="dwithin", distance=0.05):
            if j == i or mong[j]:
                continue
            l = mat[i].boundary.intersection(mat[j].buffer(0.05)).length
            if l > bl:
                best, bl = j, l
        if best is not None:
            cha[i] = best
    nhom = {}
    for i, c in enumerate(cha):
        nhom.setdefault(int(c), []).append(i)
    out = []
    for c, ids in nhom.items():
        if len(ids) == 1:
            out.append(mat[ids[0]])
        else:
            g = shapely.unary_union([mat[i].buffer(0.02) for i in ids]).buffer(-0.02)
            if g.geom_type != "Polygon":
                g = max(g.geoms, key=lambda x: x.area)
            out.append(g)
    return np.array(out, dtype=object)


def _cat_that(c, Ub, R):
    """Đường giáp 2 mảnh có phải vạch cắt thật không: thẳng, 2 đầu nằm trên viền ngoài vùng thang,
    và (nếu nằm trong một tuyến) vuông góc với tuyến đó."""
    import shapely
    w = c["rong"]
    if c["dai_giap"] > 1.2 * w + 4 * SAT:              # phần giáp gãy khúc: mép chồng, đầu ống thò vào
        return False
    tol = max(0.3, min(0.6, 0.2 * w))
    for e in c["dau"]:
        if Ub.distance(shapely.Point(e)) > tol:          # đầu vạch nằm lọt trong lòng ống: không phải vạch cắt
            return False
    co_tuyen, hop = False, False
    for q in R:
        rel = c["tam"] - q["p0"]
        t, s = rel @ q["u"], rel @ q["n"]
        if -0.5 <= t <= q["L"] + 0.5 and abs(s) <= q["d"] / 2 + 0.5:
            co_tuyen = True
            if abs(c["n"] @ q["u"]) >= 0.9:      # vạch vuông góc tuyến (bề rộng không so: côn thu 2 bên khác rộng)
                hop = True
                break
    return hop or not co_tuyen


def _mat_giao(mat, R_dai, R, Sg, tree):
    """Mảnh giao cắt (2 tuyến đi chồng, đi trên đi dưới): mảnh nằm trong lòng 2 tuyến dài khác hướng A, B mà
      - tuyến A có ống ở cả 2 phía của B, và B có ống ở cả 2 phía của A (2 tuyến đi qua nhau), và
      - ít nhất 1 tuyến có 2 vách chạy liền qua mảnh (ngã tư vẽ thật thì vách bị ngắt ở cả 4 góc).
    Góc co 2 ống chồng (p7) không phải: ống đứng dừng ở góc, không có ống phía bên kia. Trả mảng bool."""
    import shapely
    out = np.zeros(len(mat), bool)
    if len(R_dai) < 2 or not len(mat):
        return out
    rp = shapely.get_coordinates(shapely.point_on_surface(mat))
    U = shapely.unary_union([m.buffer(0.05) for m in mat])
    shapely.prepare(U)

    def trong(q, p, le=0.0):
        rel = p - q["p0"]
        t, s = rel @ q["u"], rel @ q["n"]
        return -le <= t <= q["L"] + le and abs(s) <= q["d"] / 2 + le

    def hai_phia(p, A, B):
        """Đi dọc trục A từ p, vượt qua 2 vách của B: cả 2 bên đều còn là thang máng (trong một tuyến song song A,
        hoặc trong một mảnh thang bất kỳ, vd thân tê ngay sau chỗ giao)."""
        den = A["u"] @ B["n"]
        if abs(den) < 0.2:
            return False
        sB = (p - B["p0"]) @ B["n"]
        lam = sorted(((w - sB) / den for w in (B["d"] / 2, -B["d"] / 2)))
        vuot = max(0.5, 0.3 * A["d"])
        for x in (lam[0] - vuot, lam[1] + vuot):
            q2 = p + A["u"] * x
            if not any(abs(q["u"] @ A["u"]) > 0.98 and trong(q, q2, 0.3) for q in R) \
                    and not U.contains(shapely.Point(q2)):
                return False
        return True

    def lien(A, poly):
        """2 vách của A chạy liền qua mảnh (phủ hết bề dài mảnh theo trục A, dư mỗi đầu 0,3 x rộng)."""
        c = np.asarray(poly.exterior.coords)
        tt = (c - A["p0"]) @ A["u"]
        lo, hi = tt.min() - 0.3 * A["d"], tt.max() + 0.3 * A["d"]
        for w in (A["d"] / 2, -A["d"] / 2):
            a = A["p0"] + A["u"] * lo + A["n"] * w
            b = A["p0"] + A["u"] * hi + A["n"] * w
            ds = []
            for j in tree.query(shapely.linestrings([a, b]), predicate="dwithin", distance=0.3):
                s = Sg[j]
                v = s[2:] - s[:2]
                l = np.hypot(*v)
                if l < 1e-9 or abs(v @ A["u"]) / l < 0.98 or abs((s[:2] - A["p0"]) @ A["n"] - w) > 0.3:
                    continue
                ds.append(sorted(((s[:2] - A["p0"]) @ A["u"], (s[2:] - A["p0"]) @ A["u"])))
            ds.sort()
            toi = lo
            for x0, x1 in ds:
                if x0 > toi + GOP:
                    break
                toi = max(toi, x1)
            if toi < hi:
                return False
        return True

    for i in range(len(mat)):
        p = rp[i]
        ch = [q for q in R_dai if trong(q, p)]
        xong = False
        for a in range(len(ch)):
            for b in range(a + 1, len(ch)):
                A, B = ch[a], ch[b]
                if abs(A["u"] @ B["u"]) > 0.9:
                    continue
                if hai_phia(p, A, B) and hai_phia(p, B, A) and (lien(A, mat[i]) or lien(B, mat[i])):
                    out[i] = xong = True
                    break
            if xong:
                break
    return out


def _ong_dai_cat(poly, tr, c, khac):
    """Mảnh là đoạn ống thẳng dài (> 3 lần bề rộng theo trục), đường giáp vuông góc trục, và mảnh bên kia chỉ là
    mẩu chồng ngắn (theo trục ống < bề rộng ống): đầu ống chồng vào lòng ống kia, thành ống kia là vạch cắt.
    Giữ làm cửa để không hoà cả đoạn ống vào phụ kiện."""
    import shapely
    if tr is None:
        return False
    u, d = tr
    t = shapely.get_coordinates(poly) @ u
    tk = shapely.get_coordinates(khac) @ u
    return float(np.ptp(t)) > 3 * d and abs(c["n"] @ u) >= 0.9 and float(np.ptp(tk)) < d


def _giap_hong(poly, tr, c):
    """Đường giáp chạy dọc hông một đoạn ống thẳng dài (> 2 lần bề rộng theo trục): 2 bên là 2 ống khác nhau
    nằm sát nhau (bó tuyến), không hoà."""
    import shapely
    if tr is None:
        return False
    u, d = tr
    t = shapely.get_coordinates(poly) @ u
    return abs(c["n"] @ u) < 0.5 and float(np.ptp(t)) > 2 * d


def _gop_vung(mat, truc, R, Wmin, Wmax, giao=None):
    """Hoà các mảnh thang thành vùng: 2 mảnh giáp nhau mà đường giáp không phải vạch cắt thật
    (mép 2 ống vẽ chồng, đầu ống thò vào lòng ống kia, chỗ gãy vát) thì gộp làm 1. Lặp tới khi ổn định.
    mat: mảnh thang; truc: {i: (u, d)}. Trả về (mảnh mới, trục mới, list thành viên)."""
    import shapely
    nhom = [[i] for i in range(len(mat))]
    poly = list(mat)
    tr = [truc.get(i) for i in range(len(mat))]
    nho = {}                                               # quyết định đã tính cho cặp nhóm không đổi
    for _ in range(10):
        P = np.array(poly, dtype=object)
        U = shapely.unary_union([p.buffer(0.05) for p in poly])
        Ub = U.boundary
        r_in = shapely.length(shapely.maximum_inscribed_circle(P, 0.05))
        ki_i, ki_j = shapely.STRtree(P).query(P, predicate="dwithin", distance=SAT)
        gop = []
        for a, b in zip(ki_i, ki_j):
            if a >= b:
                continue
            key = (tuple(nhom[a]), tuple(nhom[b]))
            if key not in nho:
                c = _cua_hai(P[a], P[b])
                kq = "bo"
                if c is not None:
                    w = c["rong"]
                    tui = [k for k in (a, b) if tr[k] is None and r_in[k] < 0.35 * Wmin]
                    if GOP_TUI and w > 1.5 * Wmax and tui and w <= 2.5 * Wmax and not (giao is not None and any(
                            giao[k] for k in nhom[a] + nhom[b])):
                        kq = "gop"                         # túi nhỏ ở miệng nhánh (thành ống chính vẽ chạy qua): hoà vào
                    elif w < 0.3 * Wmin or w > 1.5 * Wmax or w < 0.5 * min(2 * r_in[a], 2 * r_in[b]):
                        kq = "bo"                          # chạm góc, hoặc giáp quá dài
                    elif tr[a] is not None and tr[b] is not None and abs(tr[a][0] @ tr[b][0]) > 0.9 \
                            and abs(c["n"] @ tr[a][0]) < 0.87:
                        kq = "bo"                          # 2 tuyến song song giáp hông
                    elif KHONG_GOP_HONG and (_giap_hong(P[a], tr[a], c) or _giap_hong(P[b], tr[b], c)):
                        kq = "bo"                          # giáp dọc hông một đoạn ống dài (bó nhiều ống sát nhau)
                    elif giao is not None and (any(giao[k] for k in nhom[a]) or any(giao[k] for k in nhom[b])):
                        # mảnh giao cắt (đi trên đi dưới): chỉ hoà với mảnh giao cắt, với mảnh khác là cửa
                        kq = "gop" if (any(giao[k] for k in nhom[a]) and any(giao[k] for k in nhom[b])) else "cua"
                    elif _cat_that(c, Ub, R) or (GIU_ONG_DAI and (_ong_dai_cat(P[a], tr[a], c, P[b]) or
                                                                  _ong_dai_cat(P[b], tr[b], c, P[a]))):
                        kq = "cua"
                    else:
                        kq = "gop"
                nho[key] = kq
            if nho[key] == "gop":
                gop.append((a, b))
        if not gop:
            break
        cha = list(range(len(poly)))

        def goc(i):
            while cha[i] != i:
                cha[i] = cha[cha[i]]
                i = cha[i]
            return i
        for a, b in gop:
            ra, rb = goc(a), goc(b)
            if ra != rb:
                cha[max(ra, rb)] = min(ra, rb)
        moi = {}
        for i in range(len(poly)):
            moi.setdefault(goc(i), []).append(i)
        nhom2, poly2, tr2 = [], [], []
        for g, ids in moi.items():
            if len(ids) == 1:
                nhom2.append(nhom[g]); poly2.append(poly[g]); tr2.append(tr[g])
                continue
            nhom2.append(sorted(sum((nhom[i] for i in ids), [])))
            gg = shapely.unary_union([poly[i].buffer(0.02) for i in ids]).buffer(-0.02)
            if gg.geom_type != "Polygon":
                gg = max(gg.geoms, key=lambda x: x.area)
            poly2.append(gg)
            uu = [tr[i] for i in ids if tr[i] is not None]
            ok = uu and all(abs(uu[0][0] @ x[0]) > 0.9 for x in uu)
            tr2.append(uu[0] if ok else None)
        nhom, poly, tr = nhom2, poly2, tr2
    return np.array(poly, dtype=object), {i: t for i, t in enumerate(tr) if t is not None}, nhom


def _theo_nhom(S, net, la_dau, ket_qua_cu, S_khac, nhom):
    """Cắt mảnh riêng từng nhóm tuyến rồi gộp kết quả; chỗ không nhóm nào cắt được thì lấy hàm cũ."""
    import shapely
    out, manh, vach, so = [], [], [], dict(so_mat=0, so_manh_thang=0, so_vung=0)
    W = []
    for g in np.unique(nhom):
        m = nhom == g
        if m.sum() < 3:                                   # 1-2 nét lẻ (gạch nét đứt, nét rời): không thành tuyến
            continue
        kq, phu = dem_phu_kien_cat_manh(S[m], net[m], la_dau[m], None, S_khac, chia_tuyen=False)
        for n in kq.nut:
            n.tuyen = int(g)
        out += kq.nut; manh += phu.get("manh", []); vach += phu.get("vach", [])
        W += list(kq.rong_trang or [])
        for k in so:
            so[k] += phu.get(k, 0)
    so_cu = 0
    if ket_qua_cu is not None:
        ps = [shapely.Polygon(x["vung"]) for x in manh if len(x["vung"]) >= 3]
        phu_v = shapely.unary_union([p.buffer(0.6) for p in ps]) if ps else shapely.Polygon()
        for n in ket_qua_cu.nut:
            if n.loai in ("noi_thang", "dau_tuyen"):
                continue
            if not phu_v.contains(shapely.Point(n.x, n.y)):
                n.ghi_chu = (n.ghi_chu + "; " if n.ghi_chu else "") + "hàm cũ"
                out.append(n)
                so_cu += 1
    for n in out:
        n.khu_day = False
    from . import _danh_dau_khu_day
    _danh_dau_khu_day(out)
    return KetQua(nut=out, rong_trang=sorted(set(W))), dict(manh=manh, vach=vach, so_cu=so_cu, **so)


CHIA_TUYEN = False  # tự chia tuyến theo cách nét chạm nhau: thử 17/12, cả trang p8 chỉ 2 mạng liền (các tuyến nối nhau ở chỗ khác) nên không tách được chỗ giao, lại làm lệch p3, p7, p13 -> tắt


def chia_tuyen(S, la_dau=None) -> np.ndarray:
    """Tự nhận diện tuyến: mã tuyến từng đoạn. 2 đoạn cùng tuyến khi chạm đầu (đầu trùng nhau, hoặc đầu
    đoạn này nằm trên thân đoạn kia, chữ T); chỉ cắt chéo nhau (chữ X, không đầu nào chạm) thì không nối.
    Nhờ vậy 2 tuyến đi chồng / đi trên đi dưới thành 2 tuyến riêng; phụ kiện vẽ khác layer vẫn chạm đầu với ống."""
    import shapely
    from scipy.spatial import cKDTree
    S = np.asarray(S, float).reshape(-1, 4)
    n = len(S)
    cha = np.arange(n)

    def goc(i):
        while cha[i] != i:
            cha[i] = cha[cha[i]]
            i = cha[i]
        return i

    def noi(i, j):
        a, b = goc(i), goc(j)
        if a != b:
            cha[max(a, b)] = min(a, b)
    P = S.reshape(-1, 2)
    for a, b in cKDTree(P).query_pairs(GOP):              # đầu trùng nhau (cả các khúc của một cung tròn)
        noi(a // 2, b // 2)
    g = shapely.linestrings(S.reshape(-1, 2, 2))
    tr = shapely.STRtree(g)
    i_, j_ = tr.query(shapely.points(P), predicate="dwithin", distance=0.3)   # đầu nằm trên thân nét khác (chữ T)
    for a, j in zip(i_, j_):
        if a // 2 != j:
            noi(a // 2, j)
    return np.array([goc(i) for i in range(n)])


LAYER_GIA = ("Repair",)   # tên layer Studio tự đặt khi PDF không có layer (theo bút vẽ): không dùng để tách tuyến


def nhom_theo_layer(layer_net, ten_layer) -> np.ndarray | None:
    """Mã nhóm tuyến theo layer CAD của từng nét. PDF không có layer thật (tên Studio tự đặt) -> None."""
    layer_net = np.asarray(layer_net)
    if not len(layer_net):
        return None
    ten = [str(ten_layer[k]) if 0 <= k < len(ten_layer) else "" for k in np.unique(layer_net)]
    if all(t.startswith(LAYER_GIA) or not t for t in ten):
        return None
    return layer_net.astype(int)


def dem_phu_kien_cat_manh(S, net=None, la_dau=None, ket_qua_cu: KetQua | None = None,
                          S_khac=None, nhom=None, chia_tuyen: bool | None = None,
                          item=None, layer=None) -> tuple[KetQua, dict]:
    """S: N x 4 (cung tròn nên chia nhỏ bằng doan_cong); net: mã nét; la_dau: N x 2 (đầu nét thật).
    Đếm từng lớp riêng: S chỉ gồm nét của một lớp (thang hoặc busway); S_khac = nét của lớp kia,
    chỉ dùng để nhận ra chỗ vách lớp này bị lớp kia đè ngang (nối liền, không chấm điểm ở đó).
    nhom: mã tuyến từng đoạn: mỗi tuyến cắt mảnh riêng, 2 tuyến khác nhau không bao giờ thành cửa nối nhau
    (2 tuyến đi chồng lên nhau không bị nhận là rẽ nhánh). Không truyền thì tự chia (chia_tuyen()), trừ khi
    chia_tuyen=False. Layer CAD (nhom_theo_layer) KHÔNG dùng được làm tuyến: có bản vẽ để phụ kiện ở layer riêng.
    ket_qua_cu: kết quả dem_phu_kien() cũ của cùng trang, để lấp chỗ không cắt được mảnh.
    item: mã item (drawing PDF) từng đoạn: có thì thử đếm theo item trước (theo_item.py).
    layer: mã layer CAD từng đoạn cho chế độ item (nhom_theo_layer(); None = PDF không có layer thật).
    Trả về (KetQua, phu) với phu = dict(manh=[...], vach=[...]) để vẽ."""
    import shapely
    S = np.asarray(S, float).reshape(-1, 4)
    net = np.arange(len(S)) if net is None else np.asarray(net, int)
    la_dau = np.ones((len(S), 2), bool) if la_dau is None else np.asarray(la_dau, bool)
    if len(S) < 2:
        return KetQua(), dict(manh=[], vach=[])
    if item is not None and THEO_ITEM:
        from .theo_item import dem_phu_kien_theo_item
        r = dem_phu_kien_theo_item(S, net, item, ket_qua_cu, layer=layer)
        if r is not None:
            return r
    if nhom is None and (CHIA_TUYEN if chia_tuyen is None else chia_tuyen):
        nhom = globals()["chia_tuyen"](S, la_dau)          # tự nhận diện tuyến
    if nhom is not None and len(np.unique(nhom)) > 1:
        return _theo_nhom(S, net, la_dau, ket_qua_cu, S_khac, np.asarray(nhom))

    S2, giu, _ = _gop_dau(S, la_dau)
    giu_t = giu & ~_vach_doi(S2, giu) if VACH_DOI else giu   # vách vẽ 2 nét sát nhau: 1 nét khi tính tuyến
    W = be_rong(ghep_cap(S2[giu_t])[0]) if giu_t.sum() >= 2 else []
    if not W:
        return KetQua(), dict(manh=[], vach=[])
    # nối khe: nét đứt, và chỗ vách bị lớp kia (busway / thang) đè ngang qua
    noi, da_noi = _noi_khe(S2, giu, min(W), max(W), S_khac) if NOI_KHE else (np.zeros((0, 4)), [])
    if len(noi):
        la_dau = la_dau.copy()
        la_dau.reshape(-1)[da_noi] = False                # đầu đã nối: không còn là điểm chấm
        S2 = np.vstack([S2, noi])
        giu = np.concatenate([giu, np.ones(len(noi), bool)])
        giu_t = np.concatenate([giu_t, np.ones(len(noi), bool)])
        la_dau = np.vstack([la_dau, np.zeros((len(noi), 2), bool)])
    _, nhom = gom_dai(S2[giu_t])
    R = doan_tuyen(nhom, S2[giu_t]) if nhom else []
    khe_R = []
    if KHE_GIUA:
        R, khe_R = _bo_khe_giua(R)
    dR = [q["d"] for q in R if q["L"] >= 2 * q["d"]]
    Wmin, Wmax = min(W + dR), max(W + dR)          # bề rộng chính của trang + bề rộng các tuyến (thang ít gặp)

    idx = np.flatnonzero(giu)
    geom = shapely.linestrings(S2[idx].reshape(-1, 2, 2))
    tree = shapely.STRtree(geom)
    Sg = S2[idx]
    nguon = np.unique(np.concatenate([2 * np.flatnonzero(la_dau[idx, 0]), 2 * np.flatnonzero(la_dau[idx, 1]) + 1]))
    R_dai = [q for q in R if q["L"] >= 2 * q["d"]]      # tuyến thật (dài >= 2 lần rộng); cặp vạch nối kép không tính
    cheo = _diem_cheo(geom, Sg, R_dai)
    vach = _tia(Sg, nguon, Wmin, Wmax, tree, R_dai, them=cheo, rong_trang=W)
    nap = _nap(S2, giu, tree, Wmin, Wmax)

    # cắt mặt
    def keo(a):
        a = np.asarray(a, float).reshape(-1, 4)
        if not len(a):
            return a
        v = a[:, 2:] - a[:, :2]
        l = np.maximum(np.hypot(v[:, 0], v[:, 1]), 1e-9)[:, None]
        e = v / l * KEO
        return np.hstack([a[:, :2] - e, a[:, 2:] + e])
    tat_ca = np.vstack([keo(Sg), keo(vach), keo(nap)])
    luoi = shapely.unary_union(shapely.linestrings(tat_ca.reshape(-1, 2, 2)))
    mat = list(shapely.get_parts(shapely.polygonize(shapely.get_parts(luoi))))
    if not mat:
        return KetQua(rong_trang=W), dict(manh=[], vach=vach + nap)
    mat = np.array(mat, dtype=object)
    mat = _gop_khe_mong(mat, R)
    mic = shapely.maximum_inscribed_circle(mat, 0.05)
    r_in = shapely.length(mic)
    rp = shapely.point_on_surface(mat)

    # mảnh thang: trong tuyến
    if R:
        hcn = []
        for q in R:
            h = q["d"] / 2 - 0.25
            if h <= 0:
                continue
            a, b, n = q["p0"], q["p1"], q["n"]
            hcn.append(shapely.Polygon([a + n * h, b + n * h, b - n * h, a - n * h]))
        tuyen = shapely.unary_union(hcn)
    else:
        tuyen = shapely.Polygon()
    min_r, max_r = max(0.2, 0.06 * Wmin), 0.8 * Wmax
    thang = shapely.contains(tuyen, rp) & (r_in >= min_r) & (r_in <= max_r)
    # hướng tuyến của mảnh nằm trong tuyến (tuyến hẹp nhất chứa nó)
    truc = {}
    if R:
        hcn_arr = np.array(hcn, dtype=object)
        ht = shapely.STRtree(hcn_arr)
        a_, b_ = ht.query(rp, predicate="within")
        dq = [q for q in R if q["d"] / 2 - 0.25 > 0]
        nhieu = set()
        for i, k in zip(a_, b_):
            if not thang[i] or dq[k]["L"] < 2 * dq[k]["d"]:
                continue
            if i in truc and abs(truc[i][0] @ dq[k]["u"]) < 0.9:
                nhieu.add(i)              # nằm ở chỗ 2 tuyến khác hướng chồng nhau (nút): không gán hướng
            truc.setdefault(i, (dq[k]["u"], dq[k]["d"]))
        for i in nhieu:
            truc.pop(i, None)
    ung = (r_in >= 0.15 * Wmin) & (r_in <= max_r) & ~thang
    if khe_R:   # mảnh nằm trong khe giữa 2 tuyến song song: không phải ống, không lan thành ống
        hk = []
        for q in khe_R:
            h = q["d"] / 2 - 0.25
            if h > 0:
                a, b, n = q["p0"], q["p1"], q["n"]
                hk.append(shapely.Polygon([a + n * h, b + n * h, b - n * h, a - n * h]))
        if hk:
            ung &= ~(shapely.contains(shapely.unary_union(hk), rp) & ~shapely.contains(tuyen, rp))
    mtree = shapely.STRtree(mat)
    ki_i, ki_j = mtree.query(mat, predicate="dwithin", distance=SAT)
    m = ki_i != ki_j
    ki_i, ki_j = ki_i[m], ki_j[m]
    # ứng viên chỉ tính chạm ĐẦU mảnh ống (cạnh chạm cỡ bề rộng ống); chạm dọc hông = khe giữa 2 ống song song
    cham = np.ones(len(ki_i), bool)
    if UNG_CHAM_DAU:
        for k in np.flatnonzero(ung[ki_i]):
            i, j = ki_i[k], ki_j[k]
            canh = mat[i].boundary.intersection(mat[j].buffer(SAT)).length - 2 * SAT
            rong_j = truc[j][1] if j in truc else 2 * r_in[j]      # mảnh ống ngắn: r_in nhỏ, lấy bề rộng tuyến
            cham[k] = canh <= max(1.5 * rong_j, 0.6 * Wmin)
    for _ in range(4):
        so = np.bincount(ki_i[thang[ki_j] & cham], minlength=len(mat))
        hong = np.bincount(ki_i[thang[ki_j] & ~cham], minlength=len(mat))
        moi = ung & (so >= 2) & (hong == 0)
        if not moi.any():
            break
        thang |= moi
        ung &= ~moi
    # thân tê/ngã tư có vai loe rộng hơn ống (r_in > 0,8 Wmax): vẫn là thang nếu chạm ĐẦU >= 2 mảnh thang
    # (cạnh chạm ngắn cỡ bề rộng ống); khe giữa 2 ống song song chạm dọc hông thì không
    if THAN_LOE:
        to = np.flatnonzero((r_in > max_r) & (r_in <= THAN_LOE * Wmax) & ~thang)
        for i in to:
            dau_cham, hong_cham, rong_dau = 0, 0, 0.0
            for j in ki_j[ki_i == i]:
                if not thang[j]:
                    continue
                canh = mat[i].boundary.intersection(mat[j].buffer(SAT)).length - 2 * SAT   # bỏ phần nới 2 đầu
                if canh < 0.3 * Wmin:
                    continue
                if canh <= 1.5 * 2 * r_in[j]:
                    dau_cham += 1
                    rong_dau = max(rong_dau, 2 * r_in[j])
                else:
                    hong_cham += 1                        # chạm dọc hông ống: khe giữa các ống, không phải thân tê
            if dau_cham >= 2 and not hong_cham and r_in[i] <= rong_dau:
                thang[i] = True
                ung[i] = False
        for _ in range(4):                                # mảnh ứng viên chạm thân tê vừa nhận (côn thu sát tê)
            so = np.bincount(ki_i[thang[ki_j] & cham], minlength=len(mat))
            hong = np.bincount(ki_i[thang[ki_j] & ~cham], minlength=len(mat))
            moi = ung & (so >= 2) & (hong == 0)
            if not moi.any():
                break
            thang |= moi
            ung &= ~moi

    # hoà mảnh: chỉ giữ vạch cắt thật giữa các mảnh thang, còn lại gộp
    so_truoc_gop = int(thang.sum())
    la_giao = set()
    if thang.any():
        it = np.flatnonzero(thang)
        giao0 = _mat_giao(mat[it], R_dai, R, Sg, tree) if TACH_GIAO else np.zeros(len(it), bool)
        mat, truc, tv = _gop_vung(mat[it], {k: truc[i] for k, i in enumerate(it) if i in truc}, R_dai, Wmin, Wmax,
                                  giao=giao0)
        la_giao = {g for g, ids in enumerate(tv) if any(giao0[k] for k in ids)}
        thang = np.ones(len(mat), bool)
        r_in = shapely.length(shapely.maximum_inscribed_circle(mat, 0.05))
        ki_i, ki_j = shapely.STRtree(mat).query(mat, predicate="dwithin", distance=SAT)
        m = ki_i != ki_j
        ki_i, ki_j = ki_i[m], ki_j[m]

    # cửa
    cua = {i: [] for i in np.flatnonzero(thang)}
    duong = {}                                             # (a, b) -> 2 đầu vạch cửa
    for a, b in zip(ki_i, ki_j):
        if a < b and thang[a] and thang[b]:
            c = _cua_hai(mat[a], mat[b])
            if c is None:
                continue
            ca, cb = (c["tam"], c["rong"], c["n"]), (c["tam"], c["rong"], -c["n"])
            if ca[1] < 0.3 * Wmin or ca[1] > 1.5 * Wmax or ca[1] < 0.5 * min(2 * r_in[a], 2 * r_in[b]):
                continue          # cửa quá hẹp so với mảnh: 2 mảnh chỉ chạm góc
            if a in truc and b in truc and abs(truc[a][0] @ truc[b][0]) > 0.9 \
                    and abs(ca[2] @ truc[a][0]) < 0.87:
                continue          # 2 mảnh của 2 tuyến song song giáp nhau theo hông: không phải cửa
            cua[a].append((*ca, b)); cua[b].append((*cb, a))
            duong[(a, b)] = duong[(b, a)] = c["dau"]

    def ve_san(a, b):
        """Cửa a|b có nét vẽ (vạch nối của bản vẽ) chạy dọc theo không; không có = vạch cắt tự dựng."""
        e0, e1 = (np.asarray(x, float) for x in duong[(a, b)])
        w = float(np.hypot(*(e1 - e0)))
        if w < 1e-9:
            return False
        t = (e1 - e0) / w
        for j in tree.query(shapely.linestrings([e0, e1]), predicate="dwithin", distance=0.3):
            s = Sg[j]
            v = s[2:] - s[:2]
            l = np.hypot(*v)
            if l < 1e-9 or abs(v[0] * t[1] - v[1] * t[0]) / l > 0.1:
                continue
            if abs((s[:2] - e0) @ np.array([-t[1], t[0]])) > 0.3:
                continue
            lo, hi = sorted(((s[:2] - e0) @ t, (s[2:] - e0) @ t))
            if min(hi, w) - max(lo, 0.0) >= 0.6 * w:
                return True
        return False

    # tên từng mảnh
    ten = {}
    for i, c in cua.items():
        t = _ten([x[:3] for x in c])
        if t is None:
            continue
        if t[1] == "tee_chu_thap" and _xuyen_qua(mat[i], [x[:3] for x in c], geom, tree, Wmax):
            t = ("di_tren_di_duoi", "cat_qua", None, "vách 2 tuyến chạy xuyên qua")
        ten[i] = t
    for i in la_giao:                                      # mảnh giao cắt: 2 tuyến đi qua nhau, không phải phụ kiện
        if i in cua:
            ten[i] = ("di_tren_di_duoi", "cat_qua", None, "2 tuyến đi qua nhau")
    # ngã tư vẽ thành ống chạy liền qua tâm: vùng vát bao quanh mảnh giao có đúng 4 cửa ngoài, đối nhau từng cặp
    # -> mảnh giao là lòng ngã tư, gộp vào (tê chữ thập), không phải 2 tuyến đi qua nhau
    nga_tu = []
    if GOP_NGA_TU:
        for i, c in cua.items():
            if i not in ten or i in la_giao:
                continue
            gi = [x for x in c if x[3] in la_giao]
            ng = [x for x in c if x[3] not in la_giao]
            if len(gi) == 1 and len(ng) == 4 and all(
                    any(x[2] @ y[2] <= -THANG_COS for y in ng if y is not x) for x in ng):
                nga_tu.append((i, gi[0][3]))

    # gộp 2 mảnh co liền nhau (co cong bị cắt làm nhiều mảnh)
    nhom_id = {i: i for i in ten}
    def goc_(i):
        while nhom_id[i] != i:
            i = nhom_id[i]
        return i
    for i, j in nga_tu:
        a, b = goc_(i), goc_(j)
        if a != b:
            nhom_id[max(a, b)] = min(a, b)
    for i, c in cua.items():
        if i in ten and ten[i][0] == "co":
            for x in c:
                j = x[3]
                if j in ten and ten[j][0] == "co" and (ten[i][2] or 90) < 50 and (ten[j][2] or 90) < 50:
                    a, b = goc_(i), goc_(j)
                    if a != b:
                        nhom_id[max(a, b)] = min(a, b)
    # đoạn thẳng ngắn kẹp giữa phụ kiện (cửa = vạch tự dựng) và vạch nối có vẽ: thuộc phụ kiện (cho khít tới vạch nối)
    for i, c in cua.items():
        if i not in ten or ten[i][0] != "noi_thang" or len(c) != 2:
            continue
        (t1, w1, n1, j1), (t2, w2, _, j2) = c
        if abs((np.asarray(t2) - np.asarray(t1)) @ n1) > 1.2 * max(w1, w2):
            continue
        v1, v2 = ve_san(i, j1), ve_san(i, j2)
        for j, vj, vk in ((j1, v1, v2), (j2, v2, v1)):
            if not vj and vk and j in ten and ten[j][0] in ("co", "tee", "con_thu"):
                a, b = goc_(i), goc_(j)
                if a != b:
                    nhom_id[max(a, b)] = min(a, b)
                break
    gom = {}
    for i in ten:
        gom.setdefault(goc_(i), []).append(i)

    out, manh_ve = [], []
    phu_vung = []
    vung_bo = []
    ong_thang = []                                         # mảnh ống thẳng 2 cửa: vẫn tính là "đã cắt được"
    lines_goc = shapely.linestrings(S.reshape(-1, 2, 2))
    tree_goc = shapely.STRtree(lines_goc)

    def doan_trong(poly):
        """Nét của phụ kiện = phần nét nằm trong vùng (nét dài đi xuyên qua thì chỉ lấy đoạn trong vùng).
        Trả về (đoạn [x0,y0,x1,y1], mã nét)."""
        vb = poly.buffer(0.3)
        ks = tree_goc.query(vb, predicate="intersects")
        doan, ma = [], set()
        for k, g in zip(ks, shapely.intersection(lines_goc[ks], vb)):
            for p in shapely.get_parts(g):
                c = shapely.get_coordinates(p)
                if len(c) >= 2 and p.length >= 0.3:
                    doan.append(np.round([*c[0], *c[-1]], 2).tolist()); ma.add(int(net[k]))
        return doan, sorted(ma)
    for g, ids in gom.items():
        if len(ids) == 1:
            i = ids[0]
            loai, kieu, goc, gc = ten[i]
            poly = mat[i]
            cc = [x[:3] for x in cua[i]]
            ngoai = [(i, x[3]) for x in cua[i]]
        else:
            poly = shapely.unary_union([mat[i] for i in ids])
            ss = set(ids)
            cc = [x[:3] for i in ids for x in cua[i] if x[3] not in ss]
            ngoai = [(i, x[3]) for i in ids for x in cua[i] if x[3] not in ss]
            t = _ten(cc) or ("co", "co", None, "")
            loai, kieu, goc, gc = t
            gc = (gc + "; " if gc else "") + f"gộp {len(ids)} mảnh"
        if poly.geom_type != "Polygon":
            poly = max(poly.geoms, key=lambda p: p.area)
        p = np.asarray(poly.representative_point().coords[0])
        r = float(np.sqrt(poly.area / np.pi)) + 1
        manh_ve.append(dict(vung=np.round(np.asarray(poly.exterior.coords), 2).tolist(), loai=loai,
                            cua=[[float(x[0][0]), float(x[0][1]), float(x[1])] for x in cc]))
        if loai == "noi_thang":
            ong_thang.append(poly)
            continue
        if _vung_dai(poly, cc, Wmin):
            if True:
                # vùng phụ kiện dài bất thường (cả cụm ống không cắt được): hàm cũ có phụ kiện trong vùng thì lấy
                # của hàm cũ; không có thì giữ, ghi chú để người xem
                vb = poly.buffer(0.6)
                if ket_qua_cu is not None and any(n.loai not in ("noi_thang", "dau_tuyen") and
                                                  vb.contains(shapely.Point(n.x, n.y)) for n in ket_qua_cu.nut):
                    vung_bo.append(poly)
                    continue
                gc = (gc + "; " if gc else "") + f"vùng dài bất thường (trước: {kieu})"
                loai, kieu, goc = "can_xem", "vung_dai", None
                poly = _thu_gon(poly, _rong_vung(cc, Wmin))
        o = Nut(loai, kieu, round(float(p[0]), 1), round(float(p[1]), 1), len(cc), 0, goc,
                [round(float(x[1]), 2) for x in cc], round(r, 2), gc)
        o.vung = np.round(np.asarray(poly.exterior.coords), 2).tolist()
        o.doan, o.net = doan_trong(poly)
        o.vach_cua = [np.round([*duong[k][0], *duong[k][1]], 2).tolist() for k in ngoai if not ve_san(*k)]
        out.append(o)
        phu_vung.append(poly)

    # ống bẻ góc không vẽ phụ kiện: co tại vạch nối 2 mảnh ống thẳng lệch trục
    if GOC_GAY:
        don = {i for i in ten if len(gom.get(goc_(i), [])) <= 1}
        for vung, (loai, kieu, goc, gc), ij, cc in _gay_khuc({i: c for i, c in cua.items() if i in don},
                                                             {i: ten[i] for i in don}, mat):
            p = np.asarray(vung.representative_point().coords[0])
            o = Nut(loai, kieu, round(float(p[0]), 1), round(float(p[1]), 1), 2, 0, goc,
                    [round(float(x[1]), 2) for x in cc], round(float(np.sqrt(vung.area / np.pi)) + 1, 2), gc)
            o.vung = np.round(np.asarray(vung.exterior.coords), 2).tolist()
            o.doan, o.net = doan_trong(vung)
            out.append(o)
            phu_vung.append(vung)
            manh_ve.append(dict(vung=o.vung, loai=loai, cua=[[float(x[0][0]), float(x[0][1]), float(x[1])] for x in cc]))

    # chỗ không cắt được mảnh: lấy hàm cũ
    so_cu = so_cu_mo = 0
    if ket_qua_cu is not None:
        phu_tat_ca = shapely.unary_union([mat[i] for i in np.flatnonzero(thang)]).buffer(0.6) if thang.any() \
            else shapely.Polygon()
        if PHU_CHI_MANH_RA:
            ra = phu_vung + ong_thang
            phu = shapely.unary_union(ra).buffer(0.6) if ra else shapely.Polygon()
        else:
            phu = phu_tat_ca
        if vung_bo:
            bo = shapely.unary_union(vung_bo).buffer(0.6)
            phu, phu_tat_ca = phu.difference(bo), phu_tat_ca.difference(bo)
        da_co = [(o.x, o.y, o.r) for o in out]
        for n in ket_qua_cu.nut:
            if n.loai in ("noi_thang", "dau_tuyen"):
                continue
            if not phu.contains(shapely.Point(n.x, n.y)):
                if phu_tat_ca.contains(shapely.Point(n.x, n.y)):
                    # trước PHU_CHI_MANH_RA bị mảnh này chặn; sát 1 phụ kiện đã có (<= 2 x bán kính) thì là trùng, bỏ
                    if any(np.hypot(n.x - x, n.y - y) <= 2 * max(n.r, r) for x, y, r in da_co):
                        continue
                    n.ghi_chu = (n.ghi_chu + "; " if n.ghi_chu else "") + "hàm cũ (mảnh không ra phụ kiện)"
                    so_cu_mo += 1
                else:
                    n.ghi_chu = (n.ghi_chu + "; " if n.ghi_chu else "") + "hàm cũ"
                da_co.append((n.x, n.y, n.r))
                if n.vung and len(n.vung) >= 3:
                    n.doan, _ = doan_trong(shapely.Polygon(n.vung).buffer(0))
                out.append(n)
                so_cu += 1
    from . import _danh_dau_khu_day
    _danh_dau_khu_day(out)
    kq = KetQua(nut=out, rong_trang=W, so_doan_tuyen=len(R))
    return kq, dict(manh=manh_ve, vach=[list(map(float, x)) for x in vach + nap], so_mat=len(mat),
                    so_manh_thang=so_truoc_gop, so_vung=int(thang.sum()), so_cu=so_cu, so_cu_mo=so_cu_mo)
