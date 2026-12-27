"""GF(2) linear algebra on bit-packed rows (Python ints; bit j = column j).

Trusted code: the verifier, the data checks and the certificate checker depend on it.
"""

from __future__ import annotations

import numpy as np


def as_gf2(M) -> np.ndarray:
    A = np.asarray(M)
    if A.ndim == 1:
        A = A.reshape(1, -1)
    return A.astype(np.uint8) & 1


def pack_rows(M) -> list[int]:
    A = as_gf2(M)
    if A.shape[0] == 0:
        return []
    packed = np.packbits(A, axis=1, bitorder="little")
    return [int.from_bytes(r.tobytes(), "little") for r in packed]


def pack_support(support) -> int:
    v = 0
    for q in support:
        v ^= 1 << int(q)
    return v


def unpack(v: int, n: int) -> np.ndarray:
    out = np.zeros(n, dtype=np.uint8)
    j = 0
    while v:
        if v & 1:
            out[j] = 1
        v >>= 1
        j += 1
    return out


class Basis:
    """Echelon basis keyed by leading bit; supports insertion and span membership."""

    __slots__ = ("rows",)

    def __init__(self, rows=()):
        self.rows: dict[int, int] = {}
        for r in rows:
            self.add(r)

    def reduce(self, v: int) -> int:
        rows = self.rows
        while v:
            p = v.bit_length() - 1
            r = rows.get(p)
            if r is None:
                return v
            v ^= r
        return 0

    def add(self, v: int) -> bool:
        v = self.reduce(v)
        if v:
            self.rows[v.bit_length() - 1] = v
            return True
        return False

    def contains(self, v: int) -> bool:
        return self.reduce(v) == 0

    @property
    def rank(self) -> int:
        return len(self.rows)


def rref_ints(rows: list[int], n: int) -> tuple[list[int], list[int]]:
    """Fully reduced row echelon form; returns (pivot rows, pivot columns) with pivots ascending."""
    work = [r for r in rows if r]
    pivots: list[int] = []
    out: list[int] = []
    for col in range(n):
        bit = 1 << col
        idx = next((i for i, r in enumerate(work) if r & bit), None)
        if idx is None:
            continue
        prow = work.pop(idx)
        work = [r ^ prow if r & bit else r for r in work]
        out = [r ^ prow if r & bit else r for r in out]
        out.append(prow)
        pivots.append(col)
        work = [r for r in work if r]
        if not work:
            break
    return out, pivots


def kernel_basis(M) -> np.ndarray:
    """Rows spanning {v : M v = 0}."""
    A = as_gf2(M)
    n = A.shape[1]
    rows, pivots = rref_ints(pack_rows(A), n)
    pivot_set = set(pivots)
    basis = []
    for f in range(n):
        if f in pivot_set:
            continue
        v = 1 << f
        fb = 1 << f
        for r, p in zip(rows, pivots):
            if r & fb:
                v |= 1 << p
        basis.append(v)
    out = np.zeros((len(basis), n), dtype=np.uint8)
    for i, v in enumerate(basis):
        out[i] = unpack(v, n)
    return out
