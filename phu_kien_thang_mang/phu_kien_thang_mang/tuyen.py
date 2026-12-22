"""Bước 2: nhóm dải -> đoạn tuyến (đường tim + bề rộng), bỏ dải hẹp nằm lọt trong dải rộng hơn."""
from __future__ import annotations

import numpy as np

from . import nguong as NG


def doan_tuyen(nhom: list[dict], S=None) -> list[dict]:
    """Mỗi đoạn tuyến: p0, p1 (2 đầu đường tim), u (hướng), n, c, t0, t1, d (bề rộng), L (dài).

    Khe dọc tuyến: <= 0,6 x bề rộng luôn nối liền (thanh ngang, mối nối). Khe tới KHE_GACH x bề rộng
    (vách nét đứt) chỉ nối khi trong khe không có tuyến khác phương đi qua hay dừng lại: khe đó là nút."""
    R0, khe = [], []
    for gi, gp in enumerate(nhom):
        d = gp["d"]
        iv = sorted(gp["iv"])
        m = [list(iv[0])]
        for t0, t1 in iv[1:]:
            if t0 <= m[-1][1] + max(0.5, 0.6 * d):
                m[-1][1] = max(m[-1][1], t1)
            else:
                m.append([t0, t1])
        m = _lap_khe_bang_cap_ngan(m, gp.get("iv_ngan", []), d)
        for k in range(len(m) - 1):
            if m[k + 1][0] - m[k][1] <= NG.KHE_GACH * d:
                khe.append((gi, m[k][1], m[k + 1][0]))
        R0.append(m)
    goc = [_doan(gp, t0, t1) for gp, m in zip(nhom, R0) for t0, t1 in m]
    goc = _bo_bao(goc)
    goc = [r for r in goc if not _lot_trong(r, goc)]
    noi = {(gi, a) for gi, a, b in khe if not _co_tuyen_trong_khe(nhom[gi], a, b, goc)}
    R = []
    for gi, (gp, m) in enumerate(zip(nhom, R0)):
        g = [list(m[0])]
        for t0, t1 in m[1:]:
            if (gi, g[-1][1]) in noi:
                g[-1][1] = t1
            else:
                g.append([t0, t1])
        R += [_doan(gp, t0, t1) for t0, t1 in g]
    R = _bo_gach_cheo(_bo_bao(R))
    if S is not None and len(S):
        R = [r for r in R if not _gach_trong_long(r, S)]
    return [r for r in R if not _lot_trong(r, R)]


def _gach_trong_long(r: dict, S) -> bool:
    """Dải có >= GACH_TRONG_SO nét song song chạy giữa lòng (cách 2 vách > 20% bề rộng), mỗi nét phủ
    >= 25% chiều dài: dải ghép từ mảng gạch chéo. Thang thật nhiều lắm 1 nét tim ở giữa."""
    S = np.asarray(S, float)
    v = S[:, 2:] - S[:, :2]
    ln = np.hypot(v[:, 0], v[:, 1])
    ok = ln > 1e-9
    cos = np.abs(v @ r["u"]) / np.where(ok, ln, 1.0)
    s0 = S[:, :2] @ r["n"] - r["c"]
    s1 = S[:, 2:] @ r["n"] - r["c"]
    sm = (s0 + s1) / 2
    m = ok & (cos >= np.sqrt(1 - NG.GOC_SONG_SONG ** 2)) & (np.abs(sm) <= 0.3 * r["d"]) & (np.abs(s0 - s1) <= 0.1 * r["d"] + 0.2)
    if m.sum() < NG.GACH_TRONG_SO:
        return False
    a = np.minimum(S[m, :2] @ r["u"], S[m, 2:] @ r["u"])
    b = np.maximum(S[m, :2] @ r["u"], S[m, 2:] @ r["u"])
    phu = np.clip(np.minimum(b, r["t1"]) - np.maximum(a, r["t0"]), 0, None)
    buoc = max(0.1 * r["d"], 0.2)
    tong = {}
    for o, p in zip(np.round(sm[m] / buoc), phu):
        tong[o] = tong.get(o, 0.0) + p
    trong = [o * buoc for o, p in tong.items() if p >= 0.25 * r["L"]]
    if len(trong) < NG.GACH_TRONG_SO:
        return False
    # gạch chéo: các nét cách đều nhau (kể cả 2 vách); vách vẽ 2 nét (busway, vách dày) thì không đều
    k = np.diff(sorted([-r["d"] / 2, r["d"] / 2] + trong))
    return k.min() > 0 and k.max() <= 1.5 * k.min()


def _bo_gach_cheo(R: list[dict]) -> list[dict]:
    """Bỏ mảng gạch chéo (hatch): >= GACH_CHEO_SO dải song song cùng bề rộng xếp sát nhau, dải này
    chung vách với dải kia (lệch ngang ~ 1 bề rộng). Thang thật không xếp liền 3 dải chung vách như vậy."""
    m = len(R)
    if m < NG.GACH_CHEO_SO:
        return R
    cha = list(range(m))

    def goc(i):
        while cha[i] != i:
            cha[i] = cha[cha[i]]
            i = cha[i]
        return i

    U = np.array([r["u"] for r in R]); C = np.array([r["c"] for r in R]); D = np.array([r["d"] for r in R])
    T0 = np.array([r["t0"] for r in R]); T1 = np.array([r["t1"] for r in R]); L = T1 - T0
    for i in range(m - 1):
        j = np.arange(i + 1, m)
        dot = U[j] @ U[i]
        sg = np.where(dot > 0, 1.0, -1.0)
        a0 = np.minimum(T0[j] * sg, T1[j] * sg); a1 = np.maximum(T0[j] * sg, T1[j] * sg)
        ok = (np.abs(dot) >= 0.999) & (np.abs(D[j] - D[i]) <= NG.LECH_RONG * np.maximum(D[j], D[i])) \
            & (np.abs(np.abs(C[j] * sg - C[i]) - D[i]) <= NG.LECH_RONG * D[i]) \
            & (np.minimum(a1, T1[i]) - np.maximum(a0, T0[i]) >= 0.5 * np.minimum(L[j], L[i]))
        for k in j[ok]:
            cha[goc(i)] = goc(int(k))
    cum = {}
    for i in range(m):
        cum.setdefault(goc(i), []).append(i)
    bo = set()
    for ids in cum.values():
        if len(ids) < NG.GACH_CHEO_SO:
            continue
        bo.update(ids)
        r0 = R[ids[0]]                       # khối gạch chéo: dải ngang [c_lo, c_hi] x dọc [t_lo, t_hi]
        u, n, h = r0["u"], r0["n"], r0["d"] / 2 + 0.5
        cs = [R[i]["c"] * (1.0 if R[i]["u"] @ u > 0 else -1.0) for i in ids]
        c_lo, c_hi = min(cs) - h, max(cs) + h
        ts = [R[i][k] @ u for i in ids for k in ("p0", "p1")]
        t_lo, t_hi = min(ts), max(ts)
        for j, q in enumerate(R):
            if j in bo or abs(q["u"] @ u) < 0.999:
                continue
            cq = q["p0"] @ n
            a0, a1 = sorted((q["p0"] @ u, q["p1"] @ u))
            if c_lo <= cq - q["d"] / 2 and cq + q["d"] / 2 <= c_hi and min(a1, t_hi) - max(a0, t_lo) >= 0.5 * q["L"]:
                bo.add(j)
    return [r for i, r in enumerate(R) if i not in bo]


def _lap_khe_bang_cap_ngan(m: list[list[float]], ngan: list, d: float) -> list[list[float]]:
    """Khe giữa 2 khúc liền nhau được các cặp chồng ngắn (mẩu vách vẽ vụn ở mối nối) phủ kín thì nối liền.
    Cặp chồng ngắn không kéo dài đầu tuyến, không tự tạo tuyến."""
    if not ngan or len(m) < 2:
        return m
    ngan = sorted(ngan)
    tol = max(0.5, 0.6 * d)
    out = [m[0]]
    for t0, t1 in m[1:]:
        a, b = out[-1][1], t0                     # khe (a, b)
        x = a
        for s0, s1 in ngan:                       # quét các mẩu ngắn phủ từ a tới b
            if s0 <= x + tol and s1 > x:
                x = s1
            if x >= b - tol:
                break
        if x >= b - tol:
            out[-1][1] = t1
        else:
            out.append([t0, t1])
    return out


def _doan(gp: dict, t0: float, t1: float) -> dict:
    p0 = gp["uu"] * t0 + gp["nn"] * gp["c"]
    p1 = gp["uu"] * t1 + gp["nn"] * gp["c"]
    return dict(p0=p0, p1=p1, u=gp["uu"], n=gp["nn"], c=gp["c"], t0=t0, t1=t1, d=gp["d"], L=t1 - t0)


def _co_tuyen_trong_khe(gp: dict, a: float, b: float, R: list[dict], tol: float = 0.5) -> bool:
    """Có đường tim tuyến khác phương cắt hoặc chạm hình chữ nhật khe [a,b] x bề rộng (Liang-Barsky)."""
    u, n, c, h = gp["uu"], gp["nn"], gp["c"], gp["d"] / 2 + tol
    for q in R:
        if abs(q["u"] @ u) > 0.999:
            continue
        t0, s0 = q["p0"] @ u, q["p0"] @ n - c
        t1, s1 = q["p1"] @ u, q["p1"] @ n - c
        lo, hi, dt, ds = 0.0, 1.0, t1 - t0, s1 - s0
        ok = True
        for p, qq in ((-dt, t0 - (a - tol)), (dt, (b + tol) - t0), (-ds, s0 + h), (ds, h - s0)):
            if abs(p) < 1e-12:
                if qq < 0:
                    ok = False
                    break
            else:
                r = qq / p
                if p < 0:
                    lo = max(lo, r)
                else:
                    hi = min(hi, r)
        if ok and lo <= hi:
            return True
    return False


BO_BAO = True   # dải "bao" ghép vách ngoài của 2 tuyến song song cạnh nhau: bỏ dải bao, giữ 2 tuyến (p35)


def _bo_bao(R: list[dict]) -> list[dict]:
    """Dải "bao" ghép vách của các tuyến song song cạnh nhau (khoảng cách 2 nét trùng bề rộng 1 tuyến khác):
    trong chồng dải song song chồng nhau >= 50% chiều dài, gom các vách (cạnh liền cách <= 0,8 là 1 vách). Chồng có >= 4 vách
    (tuyến - khe - tuyến, p35) thì dải nào trùm qua vách bên trong là dải bao -> bỏ, nếu mọi dải con của nó rộng
    >= 1,2 pt và >= 10% nó (không phải nét lip sát vách). Chồng 3 vách (thang có vách ngăn hay 2 thang dính nhau,
    DEV_201_250_V43_p44) giữ như cũ: không rõ là 1 hay 2 tuyến. Không thì _lot_trong bỏ ngược tuyến thật."""
    if not BO_BAO or len(R) < 3:
        return R
    bo = set()
    for k, q in enumerate(R):
        lo, hi = q["c"] - q["d"] / 2, q["c"] + q["d"] / 2
        vach = [lo, hi]
        for r in R:
            if r is q or abs(r["u"] @ q["u"]) < 0.999 or r["L"] < 2 * r["d"]:   # dải ngắn (miệng nhánh): bỏ qua
                continue
            sg = 1.0 if r["u"] @ q["u"] > 0 else -1.0
            a0, a1 = sorted((r["t0"] * sg, r["t1"] * sg))
            ov = min(a1, q["t1"]) - max(a0, q["t0"])
            if ov < 0.5 * min(q["L"], r["L"]) or ov < 2 * q["d"]:
                continue
            c = r["c"] * sg
            if c + r["d"] / 2 < lo - 0.5 or c - r["d"] / 2 > hi + 0.5:
                continue                                   # không chạm dải q
            vach += [c - r["d"] / 2, c + r["d"] / 2]
        vach = np.sort(np.array(vach))
        cum = [[vach[0], vach[0]]]                         # gom theo chuỗi: 2 cạnh liền cách <= 0,8 = 1 vách (vách đôi)
        for x in vach[1:]:
            if x - cum[-1][1] > 0.8:
                cum.append([x, x])
            else:
                cum[-1][1] = x
        if len(cum) < 4:
            continue
        trong = [(a + b) / 2 for a, b in cum if a > lo + 0.5 and b < hi - 0.5]
        if not trong:
            continue
        moc = np.concatenate([[lo], trong, [hi]])
        if np.diff(moc).min() >= max(1.2, 0.1 * q["d"]):
            bo.add(k)
    return [r for k, r in enumerate(R) if k not in bo]


def _lot_trong(r: dict, R: list[dict]) -> bool:
    """Dải hẹp nằm lọt trong 1 dải rộng hơn: vách vẽ 2 nét, khe giữa thanh ngang và vách (cùng phương),
    hoặc 2 thanh ngang của thang cáp ghép thành dải (khác phương, nằm gọn trong lòng thang)."""
    for q in R:
        if q is r or q["d"] < NG.DAI_RONG_HON * r["d"]:
            continue
        if q["L"] < q["d"] and r["L"] < r["d"]:   # cả 2 đều ngắn hơn bề rộng (góc bậc chữ Z vẽ vụn): không nuốt nhau
            continue
        if abs(r["u"] @ q["u"]) < 0.999:
            if _trong_than(r["p0"], q) and _trong_than(r["p1"], q):
                return True
            continue
        sg = 1.0 if r["u"] @ q["u"] > 0 else -1.0
        if abs(r["c"] * sg - q["c"]) > q["d"] / 2 + 0.5:
            continue
        a0, a1 = sorted((r["t0"] * sg, r["t1"] * sg))
        if min(a1, q["t1"]) - max(a0, q["t0"]) >= 0.5 * r["L"]:
            return True
    return False


def _trong_than(p, q: dict, tol: float = 0.5) -> bool:
    """Điểm p nằm trong thân dải q (hình chữ nhật đường tim x bề rộng)."""
    t = p @ q["u"]
    return q["t0"] - tol <= t <= q["t1"] + tol and abs(p @ q["n"] - q["c"]) <= q["d"] / 2 + tol
