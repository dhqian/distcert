"""Binary linear algebra on Python integers used as bit vectors: row packing, supports, echelon bases keyed by the
lowest set bit, null spaces and logical rows (a basis of ker(G) modulo rowspace(H))."""

import numpy as np


def as_ints(a):
    return [int.from_bytes(row.tobytes(), "little") for row in np.packbits(a, axis=1, bitorder="little")]


def support(v):
    out = []
    while v:
        b = v & -v
        out.append(b.bit_length() - 1)
        v ^= b
    return out


def reduce(v, basis):
    while v:
        p = (v & -v).bit_length() - 1
        if p not in basis:
            break
        v ^= basis[p]
    return v


def echelon(rows):
    basis = {}
    for v in rows:
        v = reduce(v, basis)
        if v:
            basis[(v & -v).bit_length() - 1] = v
    return basis


def nullspace(rows, n):
    basis = echelon(rows)
    free = [j for j in range(n) if j not in basis]
    keys = sorted(basis, reverse=True)
    out = []
    for j in free:
        v = 1 << j
        for p in keys:
            if (basis[p] & v).bit_count() & 1:
                v |= 1 << p
        out.append(v)
    return out


def logical_basis(hrows, grows, n):
    basis = echelon(hrows)
    logicals = []
    for v in nullspace(grows, n):
        r = reduce(v, basis)
        if r:
            basis[(r & -r).bit_length() - 1] = r
            logicals.append(v)
    return logicals
