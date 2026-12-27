"""Reduced row echelon form over GF(2) of bit-packed rows, with pivot columns tried in a given order.

Pivots are taken in panels of up to six; the 64 combinations of a panel's pivot rows are tabulated, so each other
row is reduced by one table lookup per panel (the method of four Russians). During the pivot search each row's
partial table key is cached. rref stops at `rank_hint` pivots when it is given.
"""

import numpy as np
from numba import njit


@njit(cache=True)
def rref(a, n, order, rank_hint=-1):
    a = a.copy()
    m, w = a.shape
    target = min(m, n) if rank_hint < 0 else rank_hint
    piv = np.empty(min(m, n), np.int64)
    table = np.zeros((64, w), np.uint64)
    keys = np.zeros(m, np.int64)
    progress = np.zeros(m, np.int64)
    blocks = np.empty(6, np.int64)
    masks = np.empty(6, np.uint64)
    shifts = np.empty(6, np.uint64)
    r = 0
    cursor = 0
    while r < target and cursor < len(order):
        table[0, :] = 0
        keys[:] = 0
        progress[:] = 0
        count = 0
        while count < 6 and r + count < target and cursor < len(order):
            c = order[cursor]
            cursor += 1
            cb = c // 64
            cm = np.uint64(1) << np.uint64(c % 64)
            p = -1
            pkey = 0
            for i in range(r + count, m):
                key = keys[i]
                for j in range(progress[i], count):
                    if a[i, blocks[j]] & masks[j]:
                        key |= 1 << j
                keys[i] = key
                progress[i] = count
                if (a[i, cb] ^ table[key, cb]) & cm:
                    p = i
                    pkey = key
                    break
            if p < 0:
                continue
            rr = r + count
            # Row rr moves to position p and takes its cached partial key with it.
            keys[p] = keys[rr]
            progress[p] = progress[rr]
            for z in range(w):
                a[p, z], a[rr, z] = a[rr, z], a[p, z]
                a[rr, z] ^= table[pkey, z]
            size = 1 << count
            for key in range(size):
                if table[key, cb] & cm:
                    for z in range(w):
                        table[key + size, z] = table[key, z]
                        table[key, z] ^= a[rr, z]
                else:
                    for z in range(w):
                        table[key + size, z] = table[key, z] ^ a[rr, z]
            piv[rr] = c
            blocks[count] = cb
            masks[count] = cm
            shifts[count] = np.uint64(c % 64)
            count += 1
        if count == 0:
            break
        # Full panels use a straight-line extraction of the six pivot bits.
        if count == 6:
            b0, b1, b2 = blocks[0], blocks[1], blocks[2]
            b3, b4, b5 = blocks[3], blocks[4], blocks[5]
            s0, s1, s2 = shifts[0], shifts[1], shifts[2]
            s3, s4, s5 = shifts[3], shifts[4], shifts[5]
            one = np.uint64(1)
            for i in range(m):
                if r <= i < r + count:
                    for z in range(w):
                        a[i, z] = table[1 << (i - r), z]
                    continue
                key = (
                    ((a[i, b0] >> s0) & one)
                    | (((a[i, b1] >> s1) & one) << np.uint64(1))
                    | (((a[i, b2] >> s2) & one) << np.uint64(2))
                    | (((a[i, b3] >> s3) & one) << np.uint64(3))
                    | (((a[i, b4] >> s4) & one) << np.uint64(4))
                    | (((a[i, b5] >> s5) & one) << np.uint64(5))
                )
                if key:
                    for z in range(w):
                        a[i, z] ^= table[key, z]
        else:
            # A partial panel (rank target reached or column order exhausted) completes the cached keys.
            for i in range(m):
                if r <= i < r + count:
                    for z in range(w):
                        a[i, z] = table[1 << (i - r), z]
                    continue
                key = keys[i]
                for j in range(progress[i], count):
                    if a[i, blocks[j]] & masks[j]:
                        key |= 1 << j
                if key:
                    for z in range(w):
                        a[i, z] ^= table[key, z]
        r += count
    return a[:r], piv[:r]
