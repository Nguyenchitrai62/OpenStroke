"""Space-filling-curve serialization (Point Transformer V3): z-order and Hilbert codes of 2-D points.

Codes are int64 over a ``2**BITS`` grid. A token set sorted by z-order keeps every grid cell of size
``2**s`` contiguous, which is what makes pooling by ``code >> 2*s`` a contiguous-segment reduction.
"""

from __future__ import annotations

import numpy as np

BITS = 16  # 65536 cells per axis: 1 pt quantization covers any drawing sheet


def quantize(xy: np.ndarray, grid: float = 1.0) -> np.ndarray:
    q = np.floor((xy - xy.min(axis=0, keepdims=True)) / grid).astype(np.int64) if len(xy) else np.zeros((0, 2), np.int64)
    return np.clip(q, 0, (1 << BITS) - 1)


def _spread(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.uint64)
    v = (v | (v << np.uint64(16))) & np.uint64(0x0000FFFF0000FFFF)
    v = (v | (v << np.uint64(8))) & np.uint64(0x00FF00FF00FF00FF)
    v = (v | (v << np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    v = (v | (v << np.uint64(2))) & np.uint64(0x3333333333333333)
    v = (v | (v << np.uint64(1))) & np.uint64(0x5555555555555555)
    return v


def _build_luts():
    # 8-bit Morton bit-spread LUT (uint32)
    z_lut = np.zeros(256, dtype=np.uint32)
    for b in range(8):
        z_lut |= ((np.arange(256, dtype=np.uint32) >> b) & 1) << (2 * b)

    # 1-bit Hilbert state machine over states 0:(x,y), 1:(y,x), 2:(~x,~y), 3:(~y,~x)
    # Indexed by (state << 2) | (bx << 1) | by
    h1_d = np.zeros(16, dtype=np.uint8)
    h1_s = np.zeros(16, dtype=np.uint8)
    for st in range(4):
        for bx in range(2):
            for by in range(2):
                if st == 0:
                    rx, ry = bx, by
                elif st == 1:
                    rx, ry = by, bx
                elif st == 2:
                    rx, ry = 1 - bx, 1 - by
                else:
                    rx, ry = 1 - by, 1 - bx
                q = (rx * 3) ^ ry
                if ry == 1:
                    ns = st
                elif rx == 0:
                    ns = (1, 0, 3, 2)[st]
                else:
                    ns = (3, 2, 1, 0)[st]
                idx = (st << 2) | (bx << 1) | by
                h1_d[idx] = q
                h1_s[idx] = ns

    # 4-bit-per-axis Hilbert LUT (1024 entries -> 2 KB total, fits in L1 cache)
    # Indexed by (state << 8) | (x_nibble << 4) | y_nibble
    idx4 = np.arange(1024, dtype=np.int32)
    st = idx4 >> 8
    xn = (idx4 >> 4) & 15
    yn = idx4 & 15
    d4 = np.zeros(1024, dtype=np.int32)
    for bit in (3, 2, 1, 0):
        k = (st << 2) | (((xn >> bit) & 1) << 1) | ((yn >> bit) & 1)
        d4 = (d4 << 2) | h1_d[k]
        st = h1_s[k]
    return z_lut, h1_d.astype(np.int32), h1_s.astype(np.int32), d4.astype(np.uint8), st.astype(np.int32)


_Z_LUT, _H1_D, _H1_S, _H4_D, _H4_S = _build_luts()


def zorder(q: np.ndarray) -> np.ndarray:
    """(n, 2) int grid coords -> (n,) int64 Morton code (x on even bits)."""
    if len(q) == 0:
        return np.zeros(0, dtype=np.int64)
    x = np.asarray(q[:, 0], dtype=np.int64)
    y = np.asarray(q[:, 1], dtype=np.int64)
    if int(x.max()) < 65536 and int(y.max()) < 65536 and int(x.min()) >= 0 and int(y.min()) >= 0:
        zx = _Z_LUT[x & 255] | (_Z_LUT[(x >> 8) & 255] << np.uint32(16))
        zy = _Z_LUT[y & 255] | (_Z_LUT[(y >> 8) & 255] << np.uint32(16))
        return (zx | (zy << np.uint32(1))).astype(np.int64)
    return (_spread(x) | (_spread(y) << np.uint64(1))).astype(np.int64)


def hilbert(q: np.ndarray, bits: int = BITS) -> np.ndarray:
    """(n, 2) int grid coords -> (n,) int64 Hilbert index (4-bit LUT xy2d, bit-exact for all bits=1..BITS)."""
    n_pts = len(q)
    if n_pts == 0:
        return np.zeros(0, dtype=np.int64)
    x = np.asarray(q[:, 0], dtype=np.int32)
    y = np.asarray(q[:, 1], dtype=np.int32)
    state = np.zeros(n_pts, dtype=np.int32)
    d = np.zeros(n_pts, dtype=np.uint32 if bits <= 16 else np.int64)
    shift = bits - 1
    rem = bits & 3
    for _ in range(rem):
        k = (state << 2) | (((x >> shift) & 1) << 1) | ((y >> shift) & 1)
        d = (d << 2) | _H1_D[k]
        state = _H1_S[k]
        shift -= 1
    while shift >= 3:
        s4 = shift - 3
        idx = (state << 8) | (((x >> s4) & 15) << 4) | ((y >> s4) & 15)
        d = (d << 8) | _H4_D[idx]
        state = _H4_S[idx]
        shift -= 4
    return d.astype(np.int64)


ORDERS = ("z", "z-trans", "hilbert", "hilbert-trans")


def codes(q: np.ndarray, order: str) -> np.ndarray:
    """Code of ``order`` for grid coords ``q``. Hilbert uses just enough bits for the extent (an order-k curve
    is itself a Hilbert curve; 12 bits instead of 16 on a sheet saves a quarter of the work)."""

    if order.startswith("hilbert"):
        bits = max(1, int(q.max()).bit_length()) if len(q) else 1
        return hilbert(q if order == "hilbert" else q[:, ::-1], bits=bits)
    if order == "z":
        return zorder(q)
    if order == "z-trans":
        return zorder(q[:, ::-1])
    if order == "hilbert":
        return hilbert(q)
    if order == "hilbert-trans":
        return hilbert(q[:, ::-1])
    raise ValueError(order)
