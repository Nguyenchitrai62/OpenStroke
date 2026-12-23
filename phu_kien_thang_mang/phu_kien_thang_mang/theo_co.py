"""Chế độ thử "ghép vách theo co" (19/12) cho nhận diện phụ kiện thang máng / busway.

Chỉ thay bước ghép cặp vách của module phu_kien_thang_mang; đường tim, nút, phân loại, vùng dùng lại module.

Vấn đề của cách cũ: mọi cặp nét song song cách nhau 0,8..25 pt đều thành "dải" ứng viên. Bó nhiều tuyến
song song (vd 6 nét = 3 thang) có cả dải thật (1-2, 3-4, 5-6) lẫn dải khe (2-3, 4-5) và dải bao (1-4, 1-6...).
Cách cũ lọc bằng luật hình dạng (_bo_bao, _lot_trong, _bo_khe_giua): dải có hàng xóm chung vách ở cả 2 phía
bị coi là khe -> ống giữa bó (3-4) cũng bị bỏ.

Cách mới (cách người dùng nhìn bản vẽ: nét nào rẽ cùng nhau ở co là cùng một ống):
    1. Ghép cặp như cũ, gom thành dải (nhóm cùng trục, cùng bề rộng), nhớ đoạn nét của 2 vách từng dải.
    2. Dải A "rẽ tiếp" sang dải B (khác hướng >= 5°, bề rộng gần bằng) nếu đi dọc nét từ 2 vách ở đầu A
       (qua đầu nét nối nhau, tối đa ~4 lần bề rộng) chạm được 2 vách khác nhau của B. Dải khe giữa 2 ống
       không rẽ được: một vách của nó đi theo ống này, vách kia đi theo ống kia.
    3. Điểm dải = chiều dài (x 1,3 nếu rẽ tiếp được qua co; x 0,6 nếu bề rộng lạ; x 0,3 nếu quá hẹp)
       + vạch ngang nối đúng 2 vách (vạch nối, nắp đầu ống chỉ nối 2 vách của cùng 1 ống) + 2 vách cùng item.
       Thang có nét tim: dải rộng ăn điểm 2 nửa.
    4. Các dải tranh nhau (song song, chồng dọc, chồng hoặc chung vách theo phương ngang): chọn tập dải không
       tranh nhau có TỔNG điểm lớn nhất. Bó k thang có k dải thật nhưng chỉ k-1 dải khe, nên kể cả khi cả bó
       rẽ cùng lúc (dải khe cũng "rẽ cùng") thì cách chọn đúng vẫn có tổng lớn hơn. Dải bị loại = khe.
    5. Cách chọn khác (đổi sang 1 dải bị loại) gần bằng điểm (>= 1/1,2) -> "mơ hồ": phụ kiện trên đó thành cần xem.

Dùng chung cho Studio (pdf_vector_ai /api/phu_kien) và openstroke (hậu kỳ TRAY): gọi dem_theo_co().
Viết ở openstroke (app/phu_kien_co.py, 19/12), chuyển vào module 22/12 để 2 bên chạy cùng một logic.
Bên trong: with che_do_co(...): gọi module như cũ (dem_phu_kien, dem_phu_kien_cat_manh).
Module bị thay tạm 3 hàm (gom_dai của __init__ và cat_manh, _bo_khe_giua của cat_manh) trong khối with,
có khoá: 2 luồng không chạy chen nhau.
"""
from __future__ import annotations

import contextlib
import threading
from collections import defaultdict, deque

import numpy as np

import phu_kien_thang_mang as pk
from phu_kien_thang_mang import cat_manh as cm
from phu_kien_thang_mang import hinh_hoc as hh
from phu_kien_thang_mang import nguong as NG
from phu_kien_thang_mang.theo_mat import tinh_chinh
from phu_kien_thang_mang.tuyen import doan_tuyen

GOC_RE = 5.0          # 2 dải lệch hướng >= 5°: chỗ rẽ (cung co chia 6 khúc lệch nhau ~15°)
LECH_RONG_RE = 0.2    # 2 dải nối qua chỗ rẽ lệch bề rộng <= 20%
DI_TOI = 4.0          # đi dọc nét từ đầu dải tối đa 4 x bề rộng (cung co ngoài dài ~1,6 x (r + d))
BUOC_TOI = 12         # tối đa 12 đoạn nét
NOI = 0.5             # 2 đầu nét cách <= 0,5 pt: nối nhau
TRANH_CHAM = 0.4      # 2 dải song song cách nhau <= 0,4 pt theo phương ngang: chung vách -> tranh nhau
DIEM_NGANG = 3.0      # mỗi vạch ngang nối đúng 2 vách: cộng 3 x bề rộng vào điểm dải
DIEM_ITEM = 0.5       # cặp vách cùng item (drawing PDF): cộng 0,5 x chiều dài cặp
HE_RE = 0.3           # dải rẽ tiếp được qua co: điểm chiều dài x 1,3
HE_LA = 0.6           # bề rộng không khớp bề rộng chính nào của trang: điểm chiều dài x 0,6
MANH, HE_MANH = 0.35, 0.3   # dải hẹp hơn 0,35 x bề rộng chính nhỏ nhất (khe, nét lip sát vách): x 0,3
VACH_DAY = 0.25       # dải hẹp < 0,25 x dải chứa nó, sát mép trong (chung vách): vách dày, tổng điểm x HE_MANH
MO_HO = 1.2           # dải bị loại đạt >= 1/1,2 tổng điểm các dải đã chọn mà nó tranh: mơ hồ

_khoa = threading.Lock()
_ctx = threading.local()


# ---------------------------------------------------------------- 1. dải + đoạn vách của dải

def _gom(S, cap, u):
    """Như hinh_hoc.gom_dai (giữ nguyên luật gom) nhưng nhớ cặp đoạn (i, j) của từng dải."""
    a = S[:, :2]
    nhom, ngan_sau = [], []
    for i, j, d, lo, hi in cap:
        if hi - lo < NG.CHONG_TOI_THIEU * d:
            ngan_sau.append((i, j, d, lo, hi))
            continue
        n = np.array([-u[i, 1], u[i, 0]])
        sg = float(np.sign(((S[j, :2] + S[j, 2:]) / 2 - a[i]) @ n) or 1.0)
        tam = a[i] + u[i] * lo + n * d * sg / 2
        g = np.arctan2(u[i, 1], u[i, 0]) % np.pi
        uu = np.array([np.cos(g), np.sin(g)])
        nn = np.array([-uu[1], uu[0]])
        c = float(tam @ nn)
        t0, t1 = sorted([float((a[i] + u[i] * lo) @ uu), float((a[i] + u[i] * hi) @ uu)])
        for gp in nhom:
            if abs(((g - gp["ang"] + np.pi / 2) % np.pi) - np.pi / 2) < np.radians(1) and abs(c - gp["c"]) < 0.8 \
                    and abs(d - gp["d"]) <= NG.LECH_RONG * gp["d"]:
                gp["iv"].append((t0, t1))
                gp["cap"].append((i, j, hi - lo))
                break
        else:
            nhom.append(dict(ang=g, uu=uu, nn=nn, c=c, d=d, iv=[(t0, t1)], iv_ngan=[], cap=[(i, j, hi - lo)]))
    for i, j, d, lo, hi in ngan_sau:
        g = np.arctan2(u[i, 1], u[i, 0]) % np.pi
        n = np.array([-u[i, 1], u[i, 0]])
        sg = float(np.sign(((S[j, :2] + S[j, 2:]) / 2 - a[i]) @ n) or 1.0)
        uu = np.array([np.cos(g), np.sin(g)])
        nn = np.array([-uu[1], uu[0]])
        c = float((a[i] + u[i] * lo + n * d * sg / 2) @ nn)
        for gp in nhom:
            if abs(((g - gp["ang"] + np.pi / 2) % np.pi) - np.pi / 2) < np.radians(1) and abs(c - gp["c"]) < 0.8 \
                    and abs(d - gp["d"]) <= NG.LECH_RONG * gp["d"]:
                t0, t1 = sorted([float((a[i] + u[i] * lo) @ uu), float((a[i] + u[i] * hi) @ uu)])
                gp["iv_ngan"].append((t0, t1))
                break
    return nhom


def _gop_iv(iv):
    iv = sorted(iv)
    m = [list(iv[0])]
    for t0, t1 in iv[1:]:
        if t0 <= m[-1][1]:
            m[-1][1] = max(m[-1][1], t1)
        else:
            m.append([t0, t1])
    return m


def _vach(S, gp):
    """Tách đoạn của dải thành 2 vách (phía -nn, phía +nn) theo vị trí trung điểm so với đường tim."""
    seg = {k for i, j, _ in gp["cap"] for k in (i, j)}
    am, duong = set(), set()
    for k in seg:
        m = (S[k, :2] + S[k, 2:]) / 2
        (duong if m @ gp["nn"] > gp["c"] else am).add(k)
    return am, duong


# ---------------------------------------------------------------- 2. đi dọc nét

class _DoThi:
    """Đầu nét nối nhau (<= NOI pt): đoạn k có 2 đầu 2k, 2k+1."""

    def __init__(self, S):
        import shapely
        self.S = S
        P = S.reshape(-1, 2)
        self.L = np.hypot(S[:, 2] - S[:, 0], S[:, 3] - S[:, 1])
        tree = shapely.STRtree(shapely.points(P))
        a, b = tree.query(shapely.points(P), predicate="dwithin", distance=NOI)
        m = (a // 2) != (b // 2)
        self.ke = defaultdict(set)
        for x, y in zip(a[m] // 2, b[m] // 2):
            self.ke[int(x)].add(int(y))

    def toi(self, goc: set, han: float) -> set:
        """Mọi đoạn chạm được từ các đoạn goc: quãng đi qua các đoạn trung gian (không tính đoạn gốc, đoạn đích)
        <= han, <= BUOC_TOI bước."""
        da = {k: 0.0 for k in goc}           # quãng đã đi trước khi vào đoạn k
        q = deque((k, 0.0, 0) for k in goc)
        while q:
            k, l, b = q.popleft()
            if b >= BUOC_TOI:
                continue
            l_ra = 0.0 if k in goc else l + self.L[k]   # ra khỏi đoạn k (đoạn gốc: đi từ đầu nét)
            if l_ra > han:
                continue
            for x in self.ke.get(k, ()):
                if x not in da or da[x] > l_ra:
                    da[x] = l_ra
                    q.append((x, l_ra, b + 1))
        return set(da)


# ---------------------------------------------------------------- 3. điểm tuyến

def _ngang(S, gp, am, duong):
    """Số vạch ngang nối đúng 2 vách dải (vuông góc, dài ~ bề rộng, 2 đầu nằm trên 2 đường vách)."""
    if not len(S):
        return 0
    d, uu, nn, c = gp["d"], gp["uu"], gp["nn"], gp["c"]
    v = S[:, 2:] - S[:, :2]
    L = np.maximum(np.hypot(v[:, 0], v[:, 1]), 1e-9)
    vuong = np.abs(v @ uu) / L < 0.15
    dai = (L >= 0.85 * d) & (L <= 1.15 * d)
    k = np.flatnonzero(vuong & dai)
    if not len(k):
        return 0
    tol = 0.3 + 0.05 * d
    n0, n1 = S[k, :2] @ nn - c, S[k, 2:] @ nn - c
    hai_vach = (np.abs(np.abs(n0) - d / 2) <= tol) & (np.abs(np.abs(n1) - d / 2) <= tol) & (np.sign(n0) != np.sign(n1))
    t = (S[k, :2] + S[k, 2:]) / 2 @ uu
    m = _gop_iv(gp["iv"])
    trong = np.zeros(len(k), bool)
    for t0, t1 in m:
        trong |= (t >= t0 - 0.5 * d) & (t <= t1 + 0.5 * d)
    return int((hai_vach & trong).sum())


def _tranh(A, B):
    """2 dải song song chồng dọc đủ dài, chồng hoặc chung vách theo phương ngang: chỉ 1 dải là ống thật."""
    if abs(((A["ang"] - B["ang"] + np.pi / 2) % np.pi) - np.pi / 2) >= np.radians(1):
        return False
    sg = 1.0 if A["uu"] @ B["uu"] > 0 else -1.0
    cb = B["c"] * sg
    if cb - B["d"] / 2 > A["c"] + A["d"] / 2 + TRANH_CHAM or cb + B["d"] / 2 < A["c"] - A["d"] / 2 - TRANH_CHAM:
        return False
    ivb = [sorted((t0 * sg, t1 * sg)) for t0, t1 in B["m"]]
    ov = 0.0
    for a0, a1 in A["m"]:
        for b0, b1 in ivb:
            ov += max(0.0, min(a1, b1) - max(a0, b0))
    return ov >= max(1.0, 0.5 * min(A["d"], B["d"])) and ov >= 0.3 * min(A["Lt"], B["Lt"])


def chon_dai(S, nhom, item=None, W=None):
    """Chọn dải ống thật trong các dải ứng viên. Trả về (giữ, khe, mơ hồ) - 3 danh sách dải."""
    if len(nhom) < 2:
        return nhom, [], []
    dt = _DoThi(S)
    for gp in nhom:
        gp["m"] = _gop_iv(gp["iv"])
        gp["Lt"] = sum(t1 - t0 for t0, t1 in gp["m"])
        gp["am"], gp["duong"] = _vach(S, gp)
    # đoạn -> các dải có đoạn đó là vách (để tìm dải rẽ tiếp)
    cua_doan = defaultdict(list)
    for k, gp in enumerate(nhom):
        for s in gp["am"]:
            cua_doan[s].append((k, -1))
        for s in gp["duong"]:
            cua_doan[s].append((k, 1))
    # 2. rẽ tiếp: đi từ vách âm và vách dương của A, chạm 2 vách khác nhau của B
    canh = defaultdict(set)
    for k, A in enumerate(nhom):
        han = DI_TOI * A["d"]
        ta = dt.toi(A["am"], han)
        td = dt.toi(A["duong"], han)
        cham_a, cham_d = defaultdict(set), defaultdict(set)
        for s in ta:
            for b, ph in cua_doan.get(s, ()):
                cham_a[b].add(ph)
        for s in td:
            for b, ph in cua_doan.get(s, ()):
                cham_d[b].add(ph)
        for b in set(cham_a) & set(cham_d):
            if b == k or b in canh[k]:
                continue
            # 2 vách của A chạm 2 vách KHÁC nhau của B
            if not any(pa != pd for pa in cham_a[b] for pd in cham_d[b]):
                continue
            B = nhom[b]
            lech = abs(((A["ang"] - B["ang"] + np.pi / 2) % np.pi) - np.pi / 2)
            if lech < np.radians(GOC_RE) or abs(A["d"] - B["d"]) > LECH_RONG_RE * max(A["d"], B["d"]):
                continue
            canh[k].add(b)
            canh[b].add(k)
    # 3. điểm từng dải
    W = list(W or [])
    w = np.zeros(len(nhom))
    for k, gp in enumerate(nhom):
        gp["ngang"] = _ngang(S, gp, gp["am"], gp["duong"])
        cung = 0.0
        if item is not None:
            for i, j, ov in gp["cap"]:
                if item[i] == item[j] and item[i] >= 0:
                    cung += ov
        cung = min(cung, gp["Lt"])          # cặp trùng lặp (vách vẽ nhiều đoạn chồng nhau) không cộng quá chiều dài dải
        gp["cung_item"] = cung
        gp["so_re"] = len(canh[k])
        q = 1.0
        if W:
            if gp["d"] < MANH * min(W):
                q = HE_MANH
            elif not any(abs(gp["d"] - x) <= NG.LECH_RONG * x for x in W):
                q = HE_LA
        w[k] = gp["Lt"] * q * (1 + HE_RE * (gp["so_re"] > 0)) + DIEM_NGANG * gp["d"] * gp["ngang"] + DIEM_ITEM * cung
    # 4. đồ thị tranh nhau (chỉ xét dải cùng phương)
    ke = defaultdict(set)
    theo_goc = defaultdict(list)
    for k, gp in enumerate(nhom):
        theo_goc[int(round(np.degrees(gp["ang"]))) % 180].append(k)
    for g, ks in theo_goc.items():
        ung = ks + theo_goc.get((g + 1) % 180, []) + theo_goc.get((g - 1) % 180, [])
        for a in ks:
            for b in ung:
                if a < b and _tranh(nhom[a], nhom[b]):
                    ke[a].add(b)
                    ke[b].add(a)
    # thang có nét tim: dải rộng X chứa đúng 2 nửa (bằng nhau, chung vách ngoài + nét tim) -> X ăn điểm 2 nửa
    for x in list(ke):
        X = nhom[x]
        nua = [y for y in ke[x] if abs(nhom[y]["d"] - X["d"] / 2) <= 0.05 * X["d"]]
        lech = {y: (nhom[y]["c"] * (1.0 if nhom[y]["uu"] @ X["uu"] > 0 else -1.0)) - X["c"] for y in nua}
        tr = [y for y in nua if abs(lech[y] + X["d"] / 4) <= 0.2 + 0.05 * X["d"]]
        ph = [y for y in nua if abs(lech[y] - X["d"] / 4) <= 0.2 + 0.05 * X["d"]]
        cap_nua = [(a, b) for a in tr for b in ph if abs(nhom[a]["d"] - nhom[b]["d"]) <= 0.05 * X["d"]]
        if cap_nua and _so_vach_trong(X, [nhom[y] for y in ke[x]]) == 1:   # đúng 1 nét giữa lòng (nét tim)
            w[x] = max(w[x], 1.05 * max(w[a] + w[b] for a, b in cap_nua))
    # vách dày (vách vẽ 2 nét cách 1-3 pt, thường là 1 hình chữ nhật mảnh): dải mảnh < VACH_DAY x bề rộng dải chứa nó,
    # nằm sát mép trong dải đó (chung 1 vách) -> không phải ống
    for x in list(ke):
        X = nhom[x]
        for y in ke[x]:
            Y = nhom[y]
            if X["d"] >= VACH_DAY * Y["d"]:
                continue
            sg = 1.0 if X["uu"] @ Y["uu"] > 0 else -1.0
            lo, hi = X["c"] * sg - X["d"] / 2, X["c"] * sg + X["d"] / 2
            ylo, yhi = Y["c"] - Y["d"] / 2, Y["c"] + Y["d"] / 2
            if lo >= ylo - 0.3 and hi <= yhi + 0.3 and (abs(lo - ylo) <= 0.3 or abs(hi - yhi) <= 0.3):
                w[x] *= HE_MANH
                X["vach_day"] = True
                break
    # 5. chọn tập dải không tranh nhau có tổng điểm lớn nhất (từng cụm tranh nhau)
    chon = np.ones(len(nhom), bool)
    mo_ho_k = set()
    da = set()
    for k0 in range(len(nhom)):
        if k0 in da or not ke[k0]:
            continue
        cum, st = [], [k0]
        da.add(k0)
        while st:
            x = st.pop()
            cum.append(x)
            for y in ke[x]:
                if y not in da:
                    da.add(y)
                    st.append(y)
        tot = _mwis(cum, ke, w)
        for x in cum:
            chon[x] = x in tot
        for r in cum:      # đổi 1 dải bị loại vào chỗ các dải đã chọn nó tranh: gần bằng điểm -> mơ hồ
            if r in tot:
                continue
            bi = [c for c in tot if c in ke[r]]
            if bi and w[r] * MO_HO >= sum(w[c] for c in bi):
                mo_ho_k |= set(bi)
    giu = [gp for k, gp in enumerate(nhom) if chon[k]]
    khe = [gp for k, gp in enumerate(nhom) if not chon[k]]
    return giu, khe, [nhom[k] for k in sorted(mo_ho_k)]


def _so_vach_trong(X, ds):
    """Số vách (đường song song, gộp các đường cách <= 0,3) nằm trong lòng dải X, lấy từ vách các dải ds."""
    lo, hi = X["c"] - X["d"] / 2, X["c"] + X["d"] / 2
    v = []
    for Y in ds:
        sg = 1.0 if Y["uu"] @ X["uu"] > 0 else -1.0
        for x in (Y["c"] * sg - Y["d"] / 2, Y["c"] * sg + Y["d"] / 2):
            if lo + 0.3 < x < hi - 0.3:
                v.append(x)
    v = sorted(v)
    return sum(1 for k, x in enumerate(v) if k == 0 or x - v[k - 1] > 0.3)


def _mwis(cum, ke, w, toi_da=18):
    """Tập độc lập trọng số lớn nhất trên cụm (cụm nhỏ: tìm hết có cắt nhánh; cụm to: tham lam)."""
    thu_tu = sorted(cum, key=lambda k: -w[k])
    if len(thu_tu) > toi_da:
        tot, cam = set(), set()
        for k in thu_tu:
            if k not in cam:
                tot.add(k)
                cam |= ke[k]
        return tot
    con = np.concatenate([np.cumsum([w[k] for k in thu_tu][::-1])[::-1], [0.0]])
    tot = [0.0, set()]

    def di(i, chon, cur, cam):
        if cur + con[i] <= tot[0] + 1e-9:
            return
        if i == len(thu_tu):
            tot[0], tot[1] = cur, set(chon)
            return
        v = thu_tu[i]
        if v not in cam:
            chon.append(v)
            di(i + 1, chon, cur + w[v], cam | ke[v])
            chon.pop()
        di(i + 1, chon, cur, cam)

    di(0, [], 0.0, frozenset())
    return tot[1]


# ---------------------------------------------------------------- 4. thay tạm vào module

def gom_dai_co(S):
    """Thay hinh_hoc.gom_dai: như cũ + chọn dải theo co. Ghi dải khe / mơ hồ vào ngữ cảnh luồng."""
    S = np.asarray(S, float).reshape(-1, 4)
    cap, u, _ = hh.ghep_cap(S)
    W = hh.be_rong(cap)
    if not W:
        return [], []
    nhom = _gom(S, cap, u)
    item = _item_cho(S)
    giu, khe, mo_ho = chon_dai(S, nhom, item, W)
    ctx = getattr(_ctx, "v", None)
    if ctx is not None:
        ctx["khe"] = khe
        ctx["mo_ho"] = ctx.get("mo_ho", []) + mo_ho
        ctx["so_khe"] = ctx.get("so_khe", 0) + len(khe)
    return W, giu


def _item_cho(S):
    """Item của từng đoạn S: tra theo toạ độ đoạn trong bảng (đoạn gốc -> item) của ngữ cảnh."""
    ctx = getattr(_ctx, "v", None)
    if not ctx or ctx.get("bang_item") is None:
        return None
    bang = ctx["bang_item"]
    out = np.full(len(S), -1, np.int64)
    for k, s in enumerate(np.round(S, 1)):
        out[k] = bang.get(tuple(s), bang.get((s[2], s[3], s[0], s[1]), -1))
    return out


def _bo_khe_giua_co(R):
    """Thay cat_manh._bo_khe_giua: khe đã chọn ở bước ghép vách; trả về đoạn tuyến của dải khe."""
    ctx = getattr(_ctx, "v", None)
    khe = (ctx or {}).get("khe") or []
    return R, (doan_tuyen(khe) if khe else [])


@contextlib.contextmanager
def che_do_co(S_goc=None, item_goc=None):
    """Trong khối with: module dùng cách ghép vách theo co. S_goc, item_goc: đoạn gốc + item để tính điểm cùng item."""
    with _khoa:
        bang = None
        if S_goc is not None and item_goc is not None:
            bang = {tuple(s): int(i) for s, i in zip(np.round(np.asarray(S_goc, float), 1), item_goc)}
        _ctx.v = dict(bang_item=bang)
        cu = (pk.gom_dai, cm.gom_dai, cm._bo_khe_giua, getattr(cm, "PHU_CHI_MANH_RA", None))
        pk.gom_dai, cm.gom_dai, cm._bo_khe_giua = gom_dai_co, gom_dai_co, _bo_khe_giua_co
        cm.PHU_CHI_MANH_RA = True      # mảnh rò / mảnh 0-1 cửa không chặn nút hàm cũ (đánh giá cùng chế độ này, 21/12)
        try:
            yield _ctx.v
        finally:
            pk.gom_dai, cm.gom_dai, cm._bo_khe_giua = cu[:3]
            if cu[3] is not None:
                cm.PHU_CHI_MANH_RA = cu[3]
            _ctx.v = None


def danh_dau_mo_ho(nodes_kq, mo_ho):
    """Phụ kiện có tâm nằm trên dải mơ hồ (thắng sát nút) -> cần xem. nodes_kq: list Nut của KetQua."""
    if not mo_ho:
        return 0
    so = 0
    for o in nodes_kq:
        if o.loai not in ("co", "tee", "con_thu"):
            continue
        p = np.array([o.x, o.y])
        for gp in mo_ho:
            t = p @ gp["uu"]
            if abs(p @ gp["nn"] - gp["c"]) <= gp["d"] and any(t0 - gp["d"] <= t <= t1 + gp["d"] for t0, t1 in gp["m"]):
                o.ghi_chu = (o.ghi_chu + "; " if o.ghi_chu else "") + "bó song song không rõ cặp vách"
                o.loai = "can_xem"
                so += 1
                break
    return so


def dem_theo_co(S0, net0, S, net, dau, item0=None, item=None, S_khac=None, layer=None):
    """Nhận diện phụ kiện của 1 lớp (thang hoặc busway) theo cách ghép vách theo co.
    S0, net0: đoạn + mã nét cho hàm cũ (doan_va_net); S, net, dau: cho bản cắt mảnh (cat_manh.doan_cong);
    item0, item: mã item (drawing PDF) theo net0 / net, None nếu không có; S_khac: đoạn của lớp kia; layer: nhom_theo_layer.
    Trả về (KetQua, phu của dem_phu_kien_cat_manh, them = {so_khe, mo_ho})."""
    it = None if item0 is None or item is None else np.concatenate([np.asarray(item0), np.asarray(item)])
    with che_do_co(np.vstack([S0, S]), it) as ctx:
        cu = pk.dem_phu_kien(S0, net=net0)               # hàm cũ: chỗ bản cắt mảnh không cắt được thì lấy của hàm này
        kq, phu = cm.dem_phu_kien_cat_manh(S, net, dau, ket_qua_cu=cu, S_khac=S_khac, item=item, layer=layer)
        kq.nut = tinh_chinh(kq.nut, S, net, kq.rong_trang)     # viền thật của phụ kiện, phụ kiện có nhánh chờ, chỗ gãy góc
        them = {"so_khe": int(ctx.get("so_khe", 0)), "mo_ho": danh_dau_mo_ho(kq.nut, ctx.get("mo_ho"))}
    return kq, phu, them
