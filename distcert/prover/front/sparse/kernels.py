"""Numba kernels shared by the sparse searches: GF(2) elimination on packed 64-bit rows (packed_basis, ones_in_span,
is_stab), re-sorting of row and column incidence lists by priority (transpose_layout), random column hashes with an
open-addressing lookup table, and the varint writer put()."""

import numpy as np
from numba import njit, types
from numba.extending import intrinsic
from llvmlite import ir


@intrinsic
def leading_zeros(typingctx, value):
    if value != types.uint64:
        return None
    signature = types.int64(types.uint64)

    def codegen(context, builder, sig, args):
        return builder.ctlz(args[0], ir.Constant(ir.IntType(1), 0))

    return signature, codegen


@njit(cache=True)
def packed_basis(rows, n):
    echelon = np.zeros((n, rows.shape[1]), dtype=np.uint64)
    rank = 0
    for i in range(rows.shape[0]):
        x = rows[i].copy()
        high = (n + 63) // 64 - 1
        while high >= 0:
            if x[high] == 0:
                high -= 1
                continue
            p = high * 64 + 63 - leading_zeros(x[high])
            if echelon[p, high] == 0:
                echelon[p] = x
                rank += 1
                break
            for j in range(high + 1):
                x[j] ^= echelon[p, j]
    return rank, echelon


@njit(cache=True)
def ones_in_span(echelon, n):
    x = np.full(echelon.shape[1], np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    if n % 64:
        x[-1] = (np.uint64(1) << np.uint64(n % 64)) - np.uint64(1)
    high = x.size - 1
    while high >= 0:
        if x[high] == 0:
            high -= 1
            continue
        p = high * 64 + 63 - leading_zeros(x[high])
        if echelon[p, high] == 0:
            return False
        for j in range(high + 1):
            x[j] ^= echelon[p, j]
    return True


@njit(cache=True)
def transpose_layout(cp, ci, rp, ri, priority):
    weights = np.diff(rp)
    tops = np.zeros(rp.size - 1, dtype=np.int64)
    for r in range(rp.size - 1):
        for j in range(rp[r] + 1, rp[r + 1]):
            q, k = ri[j], j
            while k > rp[r] and priority[q] < priority[ri[k - 1]]:
                ri[k] = ri[k - 1]
                k -= 1
            ri[k] = q
        if rp[r] < rp[r + 1]:
            tops[r] = ri[rp[r]]
    return rp, ri, cp, ci, weights, tops


@njit(cache=True)
def make_hashes(cp, ci, rowhash):
    hashes = np.zeros(cp.size - 1, dtype=np.int64)
    for q in range(hashes.size):
        for j in range(cp[q], cp[q + 1]):
            hashes[q] ^= rowhash[ci[j]]
    return hashes


@njit(cache=True)
def make_table(hashes):
    size = 4
    while size < 4 * hashes.size:
        size *= 2
    table = np.zeros(size, dtype=np.int64)
    for q in range(hashes.size):
        j = int(hashes[q] & (size - 1))
        while table[j]:
            j = (j + 1) & (size - 1)
        table[j] = q + 1
    return table


@njit(cache=True)
def put(out, pos, v):
    while v >= 128:
        out[pos] = (v & 127) | 128
        pos += 1
        v >>= 7
    out[pos] = v
    return pos + 1


@njit(cache=True)
def is_stab(state, echelon, temp):
    temp[:] = 0
    for q in range(state.size):
        if state[q] == 1:
            temp[q // 64] ^= np.uint64(1) << np.uint64(q % 64)
    high = temp.size - 1
    while high >= 0:
        if temp[high] == 0:
            high -= 1
            continue
        q = high * 64 + 63 - leading_zeros(temp[high])
        if echelon[q, high] == 0:
            return False
        for j in range(high + 1):
            temp[j] ^= echelon[q, j]
    return True
