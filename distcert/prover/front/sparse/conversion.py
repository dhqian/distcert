"""Conversion of a dense 0/1 matrix into sparse incidence lists. sparse_matrix() reads the matrix as 64-bit words,
skipping zero words, and returns the row pointers and qubit lists (each list sorted by priority), the column pointers
and row lists, the row weights and the highest-priority qubit of every row."""

import numpy as np
from numba import njit

from .kernels import leading_zeros, transpose_layout


def sparse_matrix(A, priority):
    transposed = A.flags.f_contiguous and not A.flags.c_contiguous
    B = A.T if transposed else np.ascontiguousarray(A, dtype=np.uint8)
    flat = B.reshape(-1)
    size = flat.size - flat.size % 8
    words = flat[:size].view(np.uint64)
    nonzero = word_nonzeros(words)
    scan_order = np.arange(A.shape[0], dtype=np.int64) if transposed else priority
    rp, ri, cp, ci, weights, tops = sparse_nonzero(words, flat[size:], B.shape[0], B.shape[1], scan_order, nonzero)
    if transposed:
        return transpose_layout(rp, ri, cp, ci, priority)
    return rp, ri, cp, ci, weights, tops


@njit(cache=True)
def word_nonzeros(words):
    # Room for one entry per word; only the first count entries are filled.
    result = np.empty(words.size, np.int64)
    count = 0
    stop = words.size - words.size % 4
    for start in range(0, stop, 4):
        if words[start] | words[start + 1] | words[start + 2] | words[start + 3]:
            for slot in range(4):
                result[count] = start + slot
                count += words[start + slot] != 0
    for i in range(stop, words.size):
        if words[i]:
            result[count] = i
            count += 1
    return result[:count]


@njit(cache=True)
def sparse_nonzero(words, tail, m, n, priority, nonzero):
    total = 0
    for z in nonzero:
        bits = words[z]
        while bits:
            bits &= bits - np.uint64(1)
            total += 1
    for value in tail:
        total += int(value != 0)
    rp = np.zeros(m + 1, dtype=np.int64)
    cp = np.zeros(n + 1, dtype=np.int64)
    top = np.zeros(m, dtype=np.int64)
    ri = np.empty(total, dtype=np.int64)
    used = 0
    for z in nonzero:
        bits = words[z]
        while bits:
            bit = bits & (np.uint64(0) - bits)
            bits ^= bit
            offset = 8 * z + (63 - leading_zeros(bit)) // 8
            r, q = offset // n, offset % n
            ri[used] = q
            used += 1
            rp[r + 1] += 1
            cp[q + 1] += 1
            if priority[q] < priority[top[r]] or rp[r + 1] == 1:
                top[r] = q
    for z in range(tail.size):
        if tail[z]:
            offset = 8 * words.size + z
            r, q = offset // n, offset % n
            ri[used] = q
            used += 1
            rp[r + 1] += 1
            cp[q + 1] += 1
            if priority[q] < priority[top[r]] or rp[r + 1] == 1:
                top[r] = q
    weights = rp[1:].copy()
    for r in range(m):
        rp[r + 1] += rp[r]
    for q in range(n):
        cp[q + 1] += cp[q]
    ci = np.empty(rp[-1], dtype=np.int64)
    cursor = cp[:-1].copy()
    for r in range(m):
        for j in range(rp[r], rp[r + 1]):
            q = ri[j]
            ci[cursor[q]] = r
            cursor[q] += 1
        for j in range(rp[r] + 1, rp[r + 1]):
            q = ri[j]
            k = j
            while k > rp[r] and priority[q] < priority[ri[k - 1]]:
                ri[k] = ri[k - 1]
                k -= 1
            ri[k] = q
    return rp, ri, cp, ci, weights, top
