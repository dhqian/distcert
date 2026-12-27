"""Compiled construction of the hypergraph product certificate described in hgp_certificate, used by
hgp_certificate.try_sparse. plan_values() computes the kernels of the classical matrices, the least projected weights
and the layout-5 header in one pass, and certificate() appends the single level (SPLIT_CLASS and one CLOSE_PROJ per
class) and returns the certificate with the bound it proves."""

import struct

import numpy as np
from numba import njit

from .hgp_certificate import _encode, _rref_native, _varint


@njit(cache=True)
def kernel(R, piv, n):
    used = np.zeros(n, dtype=np.uint8)
    used[piv] = 1
    free = np.empty(n - piv.size, dtype=np.int64)
    pos = 0
    for q in range(n):
        if not used[q]:
            free[pos] = q
            pos += 1
    K = np.zeros((free.size, n), dtype=np.uint8)
    for i in range(free.size):
        f = free[i]
        K[i, f] = 1
        for j in range(piv.size):
            K[i, piv[j]] = R[j, f]
    return K, free


@njit(cache=True)
def minima(K, free):
    k, n = K.shape
    values = np.full(free.size, n + 1, dtype=np.int64)
    word = np.zeros(n, dtype=np.uint8)
    weight = 0
    for i in range(1, 1 << k):
        bit, j = i & -i, 0
        while bit > 1:
            bit >>= 1
            j += 1
        for q in range(n):
            if K[j, q]:
                word[q] ^= 1
                weight += 2 * int(word[q]) - 1
        for t in range(free.size):
            if word[free[t]] and weight < values[t]:
                values[t] = weight
    return values


@njit(cache=True)
def plan_values(H1, H2, left, right, n, m):
    m1, n1 = H1.shape
    m2, n2 = H2.shape
    R1, p1 = _rref_native(H1)
    R2, p2 = _rref_native(H2)
    R1t, p1t = _rref_native(np.ascontiguousarray(H1.T))
    R2t, p2t = _rref_native(np.ascontiguousarray(H2.T))
    kb, _ = kernel(R1, p1, n1)
    kc, _ = kernel(R2t, p2t, m2)
    ku, kt = n2 - p2.size, m1 - p1t.size
    nb = kb.shape[0] if ku else 0
    nc = kc.shape[0] if kt else 0
    count = nb * ku + nc * kt
    if not count or count >= 1 << 16:
        return None
    if (nb and (ku > 20 or (1 << ku) * n2 > 1 << 26)) or (nc and (kt > 20 or (1 << kt) * m1 > 1 << 26)):
        return None
    wb, wc = kb.sum(), kc.sum()
    if (
        wb * ku + wc * kt > 1 << 22
        or (wb * n2 if nb else 0) + (wc * m1 if nc else 0) > 1 << 22
        or nb * H2.sum() + nc * H1.sum() > 1 << 22
    ):
        return None
    U, T = np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    d2, d1 = np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if nb:
        K2, U = kernel(R2, p2, n2)
        d2 = minima(K2, U)
    if nc:
        K1t, T = kernel(R1t, p1t, m1)
        d1 = minima(K1t, T)
    bound = n + 1
    for d in d2:
        bound = min(bound, d)
    for d in d1:
        bound = min(bound, d)
    values = [
        np.int64(n),
        np.int64(m),
        np.int64(0),
        np.int64(0),
        np.int64(0),
        np.int64(0),
        np.int64(0),
        np.int64(count),
    ]
    for i in range(nb):
        weight = int(kb[i].sum())
        for u in U:
            values.append(weight)
            for s in range(n1):
                if kb[i, s]:
                    values.append(left[s, u])
    for i in range(nc):
        weight = int(kc[i].sum())
        for t in T:
            values.append(weight)
            for r in range(m2):
                if kc[i, r]:
                    values.append(right[t, r])
    values.append(0)
    values.append(nb + nc)
    sub2 = 0
    for r in range(m2):
        sub2 += int(np.any(H2[r]))
    sub1 = 0
    for s in range(n1):
        sub1 += int(np.any(H1[:, s]))
    for i in range(nb):
        weight = int(kb[i].sum())
        values.append(n2)
        for u in range(n2):
            values.append(weight)
            for s in range(n1):
                if kb[i, s]:
                    values.append(left[s, u])
        values.append(sub2)
        for r in range(m2):
            weight2 = int(H2[r].sum())
            if weight2:
                values.append(weight2)
                for u in range(n2):
                    if H2[r, u]:
                        values.append(u)
    for i in range(nc):
        weight = int(kc[i].sum())
        values.append(m1)
        for t in range(m1):
            values.append(weight)
            for r in range(m2):
                if kc[i, r]:
                    values.append(right[t, r])
        values.append(sub1)
        for s in range(n1):
            weight1 = int(H1[:, s].sum())
            if weight1:
                values.append(weight1)
                for t in range(m1):
                    if H1[t, s]:
                        values.append(t)
    values.append(count)
    cls = 0
    for i in range(nb):
        for j in range(U.size):
            cls += 1
            values.extend((i, cls, d2[j], 1, U[j]))
    for i in range(nc):
        for j in range(T.size):
            cls += 1
            values.extend((nb + i, cls, d1[j], 1, T[j]))
    return _encode(values), bound, count


def certificate(desc, n, m, upper):
    result = plan_values(desc["H1"], desc["H2"], desc["left"], desc["right"], n, m)
    if result is None:
        return None
    body, bound, count = result
    bound = min(int(bound), int(upper))
    if bound < 2 or body.size > 1 << 26:
        return None
    head = b"FDLB\x05" + struct.pack("<I", body.size) + body.tobytes()
    level = b"\x01" + _varint(bound - 1) + b"\x14"
    level += b"".join(b"\x28" + _varint(i) for i in range(count)) + b"\x02"
    return head + level, bound


def warm():
    A = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.uint8)
    left = np.arange(9, dtype=np.int64).reshape(3, 3)
    right = np.arange(9, 13, dtype=np.int64).reshape(2, 2)
    plan_values(A, A, left, right, 13, 6)
