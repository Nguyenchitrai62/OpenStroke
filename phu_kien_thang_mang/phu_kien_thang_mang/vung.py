"""Bước 5: khoanh vùng phụ kiện và tìm nét của phụ kiện. Chỉ dùng numpy.

Vùng: kéo đầu mỗi ống thẳng tới giao điểm các đường tim, cộng thêm nửa bề rộng, lấy bao lồi.
- co vuông / vát / bo cung đều nằm gọn trong vùng (cung nằm trong góc tạo bởi 2 tiếp tuyến);
- tee cắm hông: thêm phần ống chính rộng bằng nhánh, quanh chỗ cắm.

Nét của phụ kiện (tính theo chiều dài nằm trong vùng):
- ``net``: >= NET_TRONG (vát, cung, gạch tô, nắp...) -> thuộc phụ kiện;
- ``net_dinh``: NET_DINH..NET_TRONG -> vách chạy liền từ ống thẳng vào tới góc; một nét thuộc cả hai,
  không tách được nếu không cắt nét: để nguyên là ống thẳng, chỉ báo ra.
"""
from __future__ import annotations

import numpy as np

from . import nguong as NG


def giao_diem(duong: list[tuple]) -> np.ndarray | None:
    """Điểm gần mọi đường (p, u) nhất (bình phương nhỏ nhất). None nếu các đường song song."""
    M = np.zeros((2, 2))
    v = np.zeros(2)
    for p, u in duong:
        Q = np.eye(2) - np.outer(u, u)
        M += Q
        v += Q @ p
    if abs(np.linalg.det(M)) < 1e-3:
        return None
    return np.linalg.solve(M, v)


def bao_loi(P: np.ndarray) -> np.ndarray:
    """Bao lồi (monotone chain), đa giác ngược chiều kim đồng hồ, không lặp điểm đầu."""
    P = np.unique(np.round(P, 4), axis=0)
    if len(P) < 3:
        return P
    P = P[np.lexsort((P[:, 1], P[:, 0]))]

    def nua(pts):
        h = []
        for q in pts:
            while len(h) >= 2 and _cheo(h[-1] - h[-2], q - h[-2]) <= 0:
                h.pop()
            h.append(q)
        return h

    lo, hi = nua(P), nua(P[::-1])
    return np.array(lo[:-1] + hi[:-1])


def vung_nut(n: dict) -> np.ndarray | None:
    """Đa giác vùng phụ kiện (K x 2) của một nút từ nut.tim_nut."""
    dau, hong = n["dau"], n.get("tuyen_hong", [])
    if not dau:
        return None
    dmax = max(d for _, _, d in dau)
    X = giao_diem([(p, u) for p, u, _ in dau] + [(p, u) for p, u, _ in hong])
    if X is None:                                       # thẳng hàng (nối thẳng, côn thu): giữa các đầu
        X = np.mean([p for p, _, _ in dau], axis=0)
    pts = []
    for p, u, d in dau:
        nn = np.array([-u[1], u[0]])
        s = float(np.clip((X - p) @ u, 0, NG.VUNG_KEO_MAX * dmax)) + d / 2
        for q in (p, p + u * s):
            pts += [q + nn * d / 2, q - nn * d / 2]
    for _, u, d in hong:                                # phần ống chính quanh chỗ cắm, rộng bằng nhánh
        nn = np.array([-u[1], u[0]])
        for a in (-1, 1):
            for b in (-1, 1):
                pts.append(X + u * a * dmax / 2 + nn * b * d / 2)
    r = NG.VUNG_NOI
    lech = np.array([[r, 0], [-r, 0], [0, r], [0, -r], [r, r], [r, -r], [-r, r], [-r, -r]])
    P = (np.array(pts)[:, None, :] + lech[None]).reshape(-1, 2)
    return bao_loi(P)


def phan_trong(S: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Chiều dài phần nằm trong đa giác lồi (ngược chiều kim đồng hồ) của từng đoạn S (N x 4). Cyrus–Beck."""
    a, b = S[:, :2], S[:, 2:]
    v = b - a
    t0 = np.zeros(len(S))
    t1 = np.ones(len(S))
    for i in range(len(poly)):
        p, q = poly[i], poly[(i + 1) % len(poly)]
        e = q - p
        nin = np.array([-e[1], e[0]])                   # pháp tuyến hướng vào trong (đa giác CCW)
        num = (a - p) @ nin                             # >= 0: điểm a ở trong cạnh này
        den = v @ nin
        song = np.abs(den) < 1e-12
        t1 = np.where(song & (num < 0), -1.0, t1)       # song song và nằm ngoài
        t = np.where(song, 0.0, -num / np.where(song, 1.0, den))
        vao = ~song & (den > 0)
        ra = ~song & (den < 0)
        t0 = np.where(vao, np.maximum(t0, t), t0)
        t1 = np.where(ra, np.minimum(t1, t), t1)
    return np.clip(t1 - t0, 0, None) * np.hypot(v[:, 0], v[:, 1])


def do_dai_net(S: np.ndarray, net: np.ndarray) -> dict[int, float]:
    """Tổng chiều dài từng nét (mọi đoạn của nét)."""
    L = np.hypot(S[:, 2] - S[:, 0], S[:, 3] - S[:, 1])
    out: dict[int, float] = {}
    for m, l in zip(net.tolist(), L):
        out[m] = out.get(m, 0.0) + float(l)
    return out


def net_trong_vung(S: np.ndarray, net: np.ndarray, poly: np.ndarray,
                   dai_net: dict[int, float]) -> tuple[list[int], list[int]]:
    """(nét của phụ kiện, nét dính). net: mã nét của từng đoạn (cùng độ dài S); dai_net: do_dai_net(S, net)."""
    lo, hi = poly.min(0), poly.max(0)
    gan = ~((np.maximum(S[:, 0], S[:, 2]) < lo[0]) | (np.minimum(S[:, 0], S[:, 2]) > hi[0])
            | (np.maximum(S[:, 1], S[:, 3]) < lo[1]) | (np.minimum(S[:, 1], S[:, 3]) > hi[1]))
    if not gan.any():
        return [], []
    idx = np.flatnonzero(gan)
    trong = phan_trong(S[idx], poly)
    tong_trong: dict[int, float] = {}
    for m, x in zip(net[idx].tolist(), trong):
        tong_trong[m] = tong_trong.get(m, 0.0) + float(x)
    co, dinh = [], []
    for m, x in tong_trong.items():                     # tỉ lệ tính trên cả nét, kể cả đoạn ở xa
        if x <= 0:
            continue
        fr = x / max(dai_net[m], 1e-9)
        if fr >= NG.NET_TRONG:
            co.append(m)
        elif fr > NG.NET_DINH:
            dinh.append(m)
    return sorted(co), sorted(dinh)


def _cheo(a, b) -> float:
    return float(a[0] * b[1] - a[1] * b[0])
