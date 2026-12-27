"""Transpose of a compressed sparse incidence. transpose_csr() turns one index list per qubit into one list per row for
the rows 0..m-1; the fiber stage uses it to get the row lists of G."""

import numpy as np
from numba import njit


@njit(cache=True)
def transpose_csr(cp, ci, m):
    rp = np.zeros(m + 1, dtype=np.int64)
    for g in ci:
        if g < m:
            rp[g + 1] += 1
    for g in range(m):
        rp[g + 1] += rp[g]
    ri = np.empty(rp[-1], dtype=np.int64)
    cursor = rp[:-1].copy()
    for q in range(cp.size - 1):
        for j in range(cp[q], cp[q + 1]):
            g = ci[j]
            if g < m:
                ri[cursor[g]] = q
                cursor[g] += 1
    return rp, ri
