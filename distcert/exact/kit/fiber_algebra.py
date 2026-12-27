"""GF(2) linear algebra on bit-packed rows (bit q % 64 of word q // 64) used by the exact search.

It packs sparse rows, computes ranks and echelon bases in place, computes the rank of sparse rows restricted to
the non-pivot coordinates of an echelon basis, and selects vectors that extend a basis modulo the row space of
an echelon basis.
"""

import numpy as np
from numba import njit
from .encoding import leading_zeros


@njit(cache=True, no_cfunc_wrapper=True)
def row_words(rp, ri, n):
    result = np.zeros((rp.size - 1, (n + 63) // 64), np.uint64)
    for r in range(rp.size - 1):
        for t in range(rp[r], rp[r + 1]):
            q = ri[t]
            result[r, q // 64] |= np.uint64(1) << np.uint64(q % 64)
    return result


@njit(cache=True, no_cfunc_wrapper=True)
def restricted_rank(rp, ri, hp, index=None):
    """Rank of the sparse rows (rp, ri) restricted to the coordinates that are not pivots of hp.

    Without index, row q of hp is taken to be the pivot row with leading bit q or zero, and q is kept when it is
    zero; with index (index[p] = the row of hp with leading bit p, or -1), q is kept when index[q] < 0. Rows that
    reduce to one or two coordinate classes are eliminated first with a union-find structure (at most two sweeps);
    the other rows are then packed on the remaining classes and reduced. Returns (rank, number of remaining classes).
    """
    n = hp.shape[0] if index is None else index.size
    mapping = np.full(n, -1, np.int64)
    initial = 0
    for q in range(n):
        if (index is None and hp[q, q // 64] == 0) or (index is not None and index[q] < 0):
            mapping[q] = initial
            initial += 1
    filtered_ptr = np.zeros_like(rp)
    filtered_idx = np.empty_like(ri)
    used = 0
    for row in range(rp.size - 1):
        for s in range(rp[row], rp[row + 1]):
            q = mapping[ri[s]]
            if q >= 0:
                filtered_idx[used] = q
                used += 1
        filtered_ptr[row + 1] = used
    rp, ri, n = filtered_ptr, filtered_idx, initial
    parent = np.arange(n + 1, dtype=np.int64)
    remaining = initial
    touched = np.empty(n + 1, np.int64)
    for sweep in range(2):
        before = remaining
        for row in range(rp.size - 1):
            zero = n
            while parent[zero] != zero:
                parent[zero] = parent[parent[zero]]
                zero = parent[zero]
            count = 0
            for s in range(rp[row], rp[row + 1]):
                q = ri[s]
                r = q
                while parent[r] != r:
                    parent[r] = parent[parent[r]]
                    r = parent[r]
                if r == zero:
                    continue
                found = -1
                for t in range(count):
                    if touched[t] == r:
                        found = t
                        break
                if found >= 0:
                    count -= 1
                    touched[found] = touched[count]
                else:
                    touched[count] = r
                    count += 1
            if count == 1:
                parent[touched[0]] = zero
                remaining -= 1
            elif count == 2:
                a, b = touched[:2]
                parent[max(a, b)] = min(a, b)
                remaining -= 1
        if remaining == before:
            break
    labels = np.full(n + 1, -1, np.int64)
    zero = n
    while parent[zero] != zero:
        zero = parent[zero]
    labels[zero] = -2
    count = 0
    for q in range(n):
        r = q
        while parent[r] != r:
            parent[r] = parent[parent[r]]
            r = parent[r]
        if labels[r] == -1:
            labels[r] = count
            count += 1
    rows = np.zeros((rp.size - 1, (count + 63) // 64), np.uint64)
    for row in range(rp.size - 1):
        for s in range(rp[row], rp[row + 1]):
            q = ri[s]
            r = q
            while parent[r] != r:
                r = parent[r]
            p = labels[r]
            if p >= 0:
                rows[row, p // 64] ^= np.uint64(1) << np.uint64(p % 64)
    return initial - remaining + rank_owned(rows, count), count


@njit(cache=True, no_cfunc_wrapper=True)
def rank_owned(rows, n):
    """Rank of the packed rows (n columns); the rows are reduced in place, each to zero or to a new leading bit."""
    where = np.full(n, -1, np.int64)
    rank = 0
    for i in range(len(rows)):
        high = rows.shape[1] - 1
        while high >= 0:
            if rows[i, high] == 0:
                high -= 1
                continue
            p = high * 64 + 63 - leading_zeros(rows[i, high])
            r = where[p]
            if r < 0:
                where[p] = i
                rank += 1
                break
            for j in range(high + 1):
                rows[i, j] ^= rows[r, j]
    return rank


@njit(cache=True, no_cfunc_wrapper=True)
def basis_owned(rows, n):
    """Echelon basis of the packed rows (n columns), reduced in place; returns (rank, where).

    where[p] is the row whose leading bit is p, or -1. For each leading bit that occurs among the input rows, the
    smallest input row with that leading bit (comparing rows as binary numbers) is kept unchanged as its pivot row;
    every other row is reduced against the pivot rows and becomes a new pivot row or zero.
    """
    width = rows.shape[1]
    where = np.full(n, -1, np.int64)
    leading = np.full(len(rows), -1, np.int64)
    rank = 0
    for i in range(len(rows)):
        high = width - 1
        while high >= 0 and rows[i, high] == 0:
            high -= 1
        if high < 0:
            continue
        p = high * 64 + 63 - leading_zeros(rows[i, high])
        leading[i] = p
        r = where[p]
        if r < 0:
            where[p] = i
            rank += 1
        else:
            for j in range(high, -1, -1):
                if rows[i, j] != rows[r, j]:
                    if rows[i, j] < rows[r, j]:
                        where[p] = i
                    break
    reserved = np.zeros(len(rows), np.bool_)
    for p in range(n):
        if where[p] >= 0:
            reserved[where[p]] = True
    for i in range(len(rows)):
        if reserved[i] or leading[i] < 0:
            continue
        high = leading[i] // 64
        while high >= 0:
            if rows[i, high] == 0:
                high -= 1
                continue
            p = high * 64 + 63 - leading_zeros(rows[i, high])
            r = where[p]
            if r < 0:
                where[p] = i
                rank += 1
                break
            for j in range(high + 1):
                rows[i, j] ^= rows[r, j]
    return rank, where


@njit(cache=True, no_cfunc_wrapper=True)
def extend_basis(vectors, hp, extra, where, count, dimension, index=None):
    selected = np.zeros(len(vectors), np.bool_)
    if count == dimension:
        return selected, count
    for i in range(len(vectors)):
        x = vectors[i].copy()
        high = x.size - 1
        while high >= 0:
            if x[high] == 0:
                high -= 1
                continue
            p = high * 64 + 63 - leading_zeros(x[high])
            r = p if index is None else index[p]
            if r >= 0 and hp[r, high] != 0:
                for j in range(high + 1):
                    x[j] ^= hp[r, j]
                continue
            e = where[p]
            if e < 0:
                extra[count] = x
                where[p] = count
                selected[i] = True
                count += 1
                break
            for j in range(high + 1):
                x[j] ^= extra[e, j]
        if count == dimension:
            break
    return selected, count


def warm():
    rank_owned(np.ones((1, 1), np.uint64), 1)
    rows = np.ones((1, 1), np.uint64)
    _, index = basis_owned(rows, 2)
    restricted_rank(np.array([0, 2], np.int64), np.array([0, 1], np.int64), rows, index)
    extend_basis(np.ones((1, 1), np.uint64), rows, np.zeros((1, 1), np.uint64), np.full(2, -1, np.int64), 0, 1, index)
