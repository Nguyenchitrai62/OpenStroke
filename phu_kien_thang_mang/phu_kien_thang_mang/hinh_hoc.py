"""Bước 1: từ các đoạn thẳng vách thang máng, ghép 2 vách song song thành dải và gom dải cùng trục.

Đầu vào chung của cả module là mảng đoạn thẳng ``S`` dạng N x 4 ``[x0, y0, x1, y1]`` (pt).
Lấy từ PDF, từ Studio hay từ nguồn nào khác đều phải đưa về dạng này (xem ``nguon/``).
"""
from __future__ import annotations

import numpy as np

from . import nguong as NG


def doan_va_net(pts, kieu, ma=None) -> tuple[np.ndarray, np.ndarray]:
    """Tách nét thành đoạn thẳng, kèm mã nét của từng đoạn.

    pts: N x 4 x 2 (quy ước bảng vector Studio); kieu: 0 đường thẳng, 1 cong (lấy dây cung),
    2 hình chữ nhật (q[0], q[1] là 2 góc đối) -> 4 cạnh, 3 tứ giác 4 đỉnh -> 4 cạnh.
    ma: mã của từng nét (mặc định 0..N-1). Trả về (S N' x 4, net N')."""
    pts = np.asarray(pts, float)
    ma = np.arange(len(pts)) if ma is None else np.asarray(ma)
    S, net = [], []
    for q, k, m in zip(pts, np.asarray(kieu), ma):
        if k == 0:
            S.append([*q[0], *q[1]]); net.append(m)
        elif k == 1:
            S.append([*q[0], *q[3]]); net.append(m)
        elif k == 2:
            (x0, y0), (x1, y1) = q[0], q[1]
            S.extend([[x0, y0, x1, y0], [x1, y0, x1, y1], [x1, y1, x0, y1], [x0, y1, x0, y0]]); net += [m] * 4
        else:
            S.extend([*q[i], *q[(i + 1) % 4]] for i in range(4)); net += [m] * 4
    return np.asarray(S, float).reshape(-1, 4), np.asarray(net, int)


def doan_tu_net(pts, kieu) -> np.ndarray:
    """Như doan_va_net nhưng chỉ lấy đoạn."""
    return doan_va_net(pts, kieu)[0]


def ghep_cap(S):
    """Cặp đoạn song song cách nhau RONG_MIN..RONG_MAX, chồng hình chiếu đủ dài.

    Trả về (cặp, u, L): cặp = (i, j, khoảng cách, t_đầu, t_cuối) theo trục đoạn i."""
    a, b = S[:, :2], S[:, 2:]
    v = b - a
    L = np.hypot(v[:, 0], v[:, 1])
    ok = L >= 1.0
    u = np.zeros_like(v)
    u[ok] = v[ok] / L[ok, None]
    out = []
    idx = np.flatnonzero(ok)
    for ii, i in enumerate(idx):
        j = idx[ii + 1:]
        cr = np.abs(u[i, 0] * u[j, 1] - u[i, 1] * u[j, 0])
        j = j[cr <= NG.GOC_SONG_SONG]
        if not len(j):
            continue
        n = np.array([-u[i, 1], u[i, 0]])
        d = np.abs(((a[j] + b[j]) / 2 - a[i]) @ n)
        m = (d >= NG.RONG_MIN) & (d <= NG.RONG_MAX)
        j, d = j[m], d[m]
        if not len(j):
            continue
        pa = (a[j] - a[i]) @ u[i]
        pb = (b[j] - a[i]) @ u[i]
        lo = np.maximum(0, np.minimum(pa, pb))
        hi = np.minimum(L[i], np.maximum(pa, pb))
        need = np.maximum(2.0, 0.3 * np.minimum(L[i], L[j]))
        for jj, dd, l0, h0, nd in zip(j, d, lo, hi, need):
            if h0 - l0 >= nd:
                out.append((i, int(jj), float(dd), float(l0), float(h0)))
    return out, u, L


def be_rong(cap) -> list[float]:
    """Bề rộng thang máng của trang = các đỉnh histogram khoảng cách cặp (trọng số = chiều dài chồng)."""
    if not cap:
        return []
    d = np.array([p[2] for p in cap])
    w = np.array([p[4] - p[3] for p in cap])
    h, e = np.histogram(d, bins=np.arange(NG.RONG_MIN, NG.RONG_MAX + 0.2, 0.2), weights=w)
    dinh = []
    for k in np.argsort(-h):
        if h[k] < 0.15 * h.max():
            break
        c = (e[k] + e[k + 1]) / 2
        if all(abs(c - p) > 0.3 * p for p in dinh):
            dinh.append(round(float(c), 2))
    return dinh


def gom_dai(S) -> tuple[list[float], list[dict]]:
    """Ghép cặp vách -> dải, gom dải cùng trục + cùng bề rộng.

    Trả về (W, nhom): W = bề rộng chính của trang; mỗi nhóm có
    ``uu`` (hướng trục), ``nn`` (pháp tuyến), ``c`` (vị trí đường tim theo nn), ``d`` (bề rộng), ``iv`` (các khoảng t dọc trục).
    """
    cap, u, _ = ghep_cap(S)
    W = be_rong(cap)
    if not W:
        return [], []
    a = S[:, :2]
    nhom: list[dict] = []
    ngan_sau = []
    for i, j, d, lo, hi in cap:
        if hi - lo < NG.CHONG_TOI_THIEU * d:   # chồng ngắn: mẩu vách ở mối nối, hay 2 thanh ngang ghép nhầm -> xét sau
            ngan_sau.append((i, j, d, lo, hi))
            continue
        ngan = False
        if NG.LOC_THEO_DINH and not any(abs(d - w) <= NG.LECH_RONG * w for w in W):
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
                break
        else:
            nhom.append(dict(ang=g, uu=uu, nn=nn, c=c, d=d, iv=[(t0, t1)], iv_ngan=[]))
    # cặp chồng ngắn chỉ gắn vào nhóm đã có (cùng trục, cùng bề rộng), không mở nhóm mới; tuyen.py chỉ dùng để lấp khe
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
    return W, nhom
