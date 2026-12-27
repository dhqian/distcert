"""Numba encoder of certificate headers. put() writes one varint and body() the header payload with an explicit
priority order, the extra checks and the symmetries; many searches build their headers from them."""

import numpy as np
from numba import njit


@njit(cache=True)
def put(out, pos, value):
    while value >= 128:
        out[pos] = (value & 127) | 128
        pos += 1
        value >>= 7
    out[pos] = value
    return pos + 1


@njit(cache=True)
def body(n, m, order, eptr, eidx, permutations):
    count = 5 + order.size + eptr.size - 1 + eidx.size + permutations.size
    out = np.empty(5 * count, np.uint8)
    pos = put(out, 0, n)
    pos = put(out, pos, m)
    pos = put(out, pos, 1)
    for q in order:
        pos = put(out, pos, q)
    pos = put(out, pos, eptr.size - 1)
    for j in range(eptr.size - 1):
        pos = put(out, pos, eptr[j + 1] - eptr[j])
        for k in range(eptr[j], eptr[j + 1]):
            pos = put(out, pos, eidx[k])
    pos = put(out, pos, permutations.shape[0])
    for j in range(permutations.shape[0]):
        for q in permutations[j]:
            pos = put(out, pos, q)
    return out[:pos]
