"""Bước 3: tìm chỗ các đoạn tuyến gặp nhau (nút) và đếm số nhánh ở mỗi nút. Chưa đặt tên phụ kiện (xem phan_loai.py).

Một nút = các đầu đoạn tuyến gặp nhau tại một điểm:
- 2 đầu "gặp nhau" khi đường tim cắt nhau ngay tại 2 đầu, hoặc 2 đầu thẳng hàng, đối mặt, cách nhau một khe nhỏ;
- đầu chạm hông một đoạn chạy xuyên qua (vách không mở) được ghi vào ``hong``;
- các đầu cùng hướng nằm sát nhau (dải phụ trong lòng thang) gộp thành 1 nhánh.
Ngoài ra tìm chỗ 2 đoạn dài cắt ngang nhau ở giữa cả hai, không có nút nào gần (``cat_qua``).
"""
from __future__ import annotations

import numpy as np

from . import nguong as NG


def goc_giua(a, b) -> float:
    """Góc giữa 2 phương (0..90°)."""
    return float(np.degrees(np.arccos(np.clip(abs(a @ b), 0, 1))))


def tim_nut(R: list[dict]) -> tuple[list[dict], list[dict], int]:
    """R: đoạn tuyến (tuyen.doan_tuyen). Trả về (nut, cat_qua, số đoạn dài).

    nut: dict(xy, huong=[vector đi ra của từng nhánh], rong=[bề rộng từng nhánh], hong=số đoạn bị cắm vào hông, r,
         dau=[(điểm cuối, hướng ra, bề rộng) của mọi đầu đoạn tại nút],
         tuyen_hong=[(điểm, hướng, bề rộng) của đoạn chạy xuyên bị cắm vào hông])
    cat_qua: dict(xy, goc, rong=[2 bề rộng], r)
    """
    dai = [r for r in R if r["L"] >= NG.DAI_TOI_THIEU * r["d"]]
    ngan = [r for r in R if r["L"] < NG.DAI_TOI_THIEU * r["d"]]
    them = [r for r in ngan if r["L"] >= NG.NGAN_TOI_THIEU * r["d"] and _cham_doan_dai(r, dai)]
    them += [r for r in ngan if NG.BAC_TOI_THIEU * r["d"] <= r["L"] and _noi_hai_dau(r, dai)]
    dai += [r for i, r in enumerate(them) if all(r is not q for q in them[:i])]
    E = []  # (điểm đầu, hướng đi ra, chỉ số đoạn)
    for i, r in enumerate(dai):
        E.append((r["p0"], -r["u"], i))
        E.append((r["p1"], r["u"], i))
    n = len(E)
    if not n:
        return [], [], 0
    P = np.array([e[0] for e in E])
    D = np.array([dai[e[2]]["d"] for e in E])
    U = np.array([e[1] for e in E])

    def gap(i, j):
        """2 đầu thuộc cùng 1 phụ kiện: đường tim gặp nhau ngay tại đó, hoặc thẳng hàng đối mặt."""
        dm = max(D[i], D[j])
        if np.hypot(*(P[i] - P[j])) > NG.KHE_THANG * dm + D[i] + D[j] + 4:
            return False
        cr = U[i, 0] * U[j, 1] - U[i, 1] * U[j, 0]
        if abs(cr) < 0.05:                               # song song
            if U[i] @ U[j] > -NG.DOI_MAT_COS:            # cùng chiều: 2 tuyến chạy cạnh nhau
                return False
            v = P[j] - P[i]
            ngang = abs(v @ np.array([-U[i, 1], U[i, 0]]))
            doc = v @ U[i]
            return ngang <= abs(D[i] - D[j]) / 2 + 0.25 * dm + 0.5 and -1 <= doc <= NG.KHE_THANG * dm + 2
        s, t = np.linalg.solve(np.array([U[i], -U[j]]).T, P[j] - P[i])   # X = P_i + s U_i = P_j + t U_j
        v = NG.VUON_GIAO * dm + 2
        return -0.5 * D[j] - 1 <= s <= 0.5 * D[j] + v and -0.5 * D[i] - 1 <= t <= 0.5 * D[i] + v

    cha = list(range(n))

    def goc(x):
        while cha[x] != x:
            cha[x] = cha[cha[x]]
            x = cha[x]
        return x

    for i in range(n):
        for j in range(i + 1, n):
            if E[i][2] != E[j][2] and gap(i, j):
                cha[goc(i)] = goc(j)
    cum: dict[int, list[int]] = {}
    for i in range(n):
        cum.setdefault(goc(i), []).append(i)

    def cam_hong(m):
        """Đầu m cắm vào hông các đoạn chạy xuyên qua -> chỉ số các đoạn đó."""
        res = []
        for k, r in enumerate(dai):
            if k == E[m][2] or abs(U[m] @ r["u"]) > 0.95:
                continue
            s, t = np.linalg.solve(np.array([U[m], -r["u"]]).T, r["p0"] - P[m])
            if -0.5 * r["d"] - 1 <= s <= 0.5 * r["d"] + 0.9 * D[m] + 2 and 0.3 * r["d"] < t < r["L"] - 0.3 * r["d"]:
                res.append(k)
        return res

    def nhanh(mem):
        """Gộp các đầu cùng hướng, nằm sát / lọt nhau thành 1 nhánh."""
        bs: list[list[int]] = []
        for m in sorted(mem, key=lambda m: -D[m]):
            for b in bs:
                if U[m] @ U[b[0]] > 0.98:
                    nrm = np.array([-U[b[0]][1], U[b[0]][0]])
                    if abs((P[m] - P[b[0]]) @ nrm) <= (D[m] + D[b[0]]) / 2 + 1.0:
                        b.append(m)
                        break
            else:
                bs.append([m])
        return [b[0] for b in bs]

    def gop_song_song(ks):
        """Các đoạn chạy xuyên song song, sát / chồng nhau theo bề ngang = cùng 1 thang (vẽ nhiều nét) -> 1 nhóm."""
        ks = sorted(ks, key=lambda k: -dai[k]["d"])
        nhom: list[list[int]] = []
        for k in ks:
            r = dai[k]
            for g in nhom:
                q = dai[g[0]]
                if abs(r["u"] @ q["u"]) > 0.99:
                    sg = 1.0 if r["u"] @ q["u"] > 0 else -1.0
                    if abs(r["c"] * sg - q["c"]) <= (r["d"] + q["d"]) / 2 + 1.0:
                        g.append(k)
                        break
            else:
                nhom.append([k])
        return nhom

    nut = []
    for mem0 in cum.values():
        hong = {k for m in mem0 for k in cam_hong(m)} - {E[m][2] for m in mem0}
        mem = nhanh(mem0)
        nut.append(dict(xy=P[mem0].mean(0), huong=[U[m] for m in mem], rong=[float(D[m]) for m in mem],
                        hong=len(gop_song_song(hong)), r=float(D[mem].max()),
                        dau=[(P[m], U[m], float(D[m])) for m in mem0],     # (điểm cuối đường tim, hướng ra, bề rộng)
                        tuyen_hong=[(dai[g[0]]["p0"], dai[g[0]]["u"], dai[g[0]]["d"]) for g in gop_song_song(hong)]))

    # 2 đoạn dài cắt nhau ở giữa cả hai, không có nút gần: một tuyến đi trên, một tuyến đi dưới
    NP = np.array([o["xy"] for o in nut]) if nut else np.zeros((0, 2))
    cat = []
    for i in range(len(dai)):
        for j in range(i + 1, len(dai)):
            a, b = dai[i], dai[j]
            if goc_giua(a["u"], b["u"]) < NG.GOC_CAT_QUA:
                continue
            try:
                s, t = np.linalg.solve(np.array([a["u"], -b["u"]]).T, b["p0"] - a["p0"])
            except np.linalg.LinAlgError:
                continue
            if 0.3 * a["d"] < s < a["L"] - 0.3 * a["d"] and 0.3 * b["d"] < t < b["L"] - 0.3 * b["d"]:
                q = a["p0"] + a["u"] * s
                if len(NP) and np.hypot(*(NP - q).T).min() < max(a["d"], b["d"]) * 1.5:
                    continue
                cat.append(dict(xy=q, goc=goc_giua(a["u"], b["u"]), rong=[a["d"], b["d"]], r=max(a["d"], b["d"])))
    return nut, cat, len(dai)


def _kc_diem_doan(p, a, b) -> float:
    v = b - a
    t = float(np.clip((p - a) @ v / max(v @ v, 1e-12), 0, 1))
    return float(np.hypot(*(p - (a + v * t))))


def _noi_hai_dau(r: dict, dai: list[dict]) -> bool:
    """Đoạn ngắn nối ĐẦU 2 tuyến dài song song lệch nhau (bậc chữ Z, chữ U): mỗi đầu r sát đầu mút của 1 tuyến,
    phương r lệch phương tuyến, cùng bề rộng (<= 15%), 2 tuyến song song và lệch ngang >= nửa bề rộng. Mẩu ngang miệng tee nối 2 tuyến
    thẳng hàng (lệch ngang ~0) thì không nhận."""
    ai = []
    for p in (r["p0"], r["p1"]):
        k = [i for i, q in enumerate(dai) if abs(r["u"] @ q["u"]) < 0.9 and
             min(np.hypot(*(p - q["p0"])), np.hypot(*(p - q["p1"]))) <= (r["d"] + q["d"]) / 2 + 2.0]
        if not k:
            return False
        ai.append(set(k))
    for i in ai[0]:
        for j in ai[1]:
            q1, q2 = dai[i], dai[j]
            if i == j or abs(q1["u"] @ q2["u"]) < 0.98:
                continue
            if any(abs(r["d"] - q["d"]) > NG.LECH_RONG * max(r["d"], q["d"]) for q in (q1, q2)):
                continue                                      # bậc thật cùng bề rộng với 2 tuyến nó nối
            lech = abs((q2["p0"] - q1["p0"]) @ np.array([-q1["u"][1], q1["u"][0]]))
            if lech >= 0.5 * max(q1["d"], q2["d"]):
                return True
    return False


def _cham_doan_dai(r: dict, dai: list[dict]) -> bool:
    """Nhánh cụt: đúng MỘT đầu của đoạn ngắn r chạm một đoạn dài, đầu kia để trống (vào thiết bị).
    Hai đầu cùng chạm (dải giữa các thanh ngang trong lòng thang, mẩu nối giữa 2 tuyến) thì không nhận."""
    cham = []
    for p in (r["p0"], r["p1"]):
        cham.append(any(_kc_diem_doan(p, q["p0"], q["p1"]) <= (r["d"] + q["d"]) / 2 + 2.0 for q in dai))
    return cham[0] != cham[1]
