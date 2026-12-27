"""Matrix data, the first information set and the first kernel basis of the upper-bound search.

matrix_data returns the packed rows and the row and column incidence lists of a check matrix, traversal a
breadth-first column order of the Tanner graph from random roots, initialize_packed the systematic kernel basis of
H for a column order with labels in ker H / rowspace(G), and combine_graph the incidence lists of H and G stacked
into one graph.
"""

import numpy as np
from numba import njit
from .fast_basis import trailing, make_basis
from .fast_rref import rref


@njit(cache=True)
def matrix_data(a):
    m, n = a.shape
    packed = np.zeros((m, (n + 63) // 64), np.uint64)
    rl = np.zeros(m, np.int64)
    cl = np.zeros(n, np.int64)
    for i in range(m):
        for c in range(n):
            if a[i, c]:
                packed[i, c // 64] |= np.uint64(1) << np.uint64(c % 64)
                rl[i] += 1
                cl[c] += 1
    ri = np.zeros((m, max(1, np.max(rl) if m else 0)), np.int64)
    ci = np.zeros((n, max(1, np.max(cl) if n else 0)), np.int64)
    cursor = np.zeros(n, np.int64)
    for i in range(m):
        z = 0
        for b in range(packed.shape[1]):
            bits = packed[i, b]
            while bits:
                c = 64 * b + trailing(bits)
                bits &= bits - np.uint64(1)
                ri[i, z] = c
                z += 1
                ci[c, cursor[c]] = i
                cursor[c] += 1
    return packed, ri, rl, ci, cl


@njit(cache=True)
def traversal(ri, rl, ci, cl, n, mode):
    seen = np.zeros(n, np.uint8)
    rows = np.zeros(len(rl), np.uint8)
    order = np.empty(n, np.int64)
    roots = np.random.permutation(n)
    count = 0
    for root in roots:
        if seen[root]:
            continue
        start = count
        seen[root] = 1
        order[count] = root
        count += 1
        cursor = start
        while cursor < count:
            c = order[cursor]
            cursor += 1
            degree = cl[c]
            offset = np.random.randint(max(1, degree))
            for j in range(degree):
                i = ci[c, (j + offset) % degree]
                if rows[i]:
                    continue
                rows[i] = 1
                length = rl[i]
                off = np.random.randint(max(1, length))
                for t in range(length):
                    q = ri[i, (t + off) % length]
                    if not seen[q]:
                        seen[q] = 1
                        order[count] = q
                        count += 1
    if mode:
        return order[::-1].copy()
    return order


@njit(cache=True)
def initialize_packed(hp, s, n, order):
    hr, piv = rref(hp, n, order)
    d = n - len(piv)
    used = np.zeros(n, np.uint8)
    for c in piv:
        used[c] = 1
    free = np.empty(d, np.int64)
    z = 0
    for c in range(n):
        if not used[c]:
            free[z] = c
            z += 1
    # Restrict stabilizers to the information coordinates of the kernel.
    sf = np.zeros((s.shape[0], (d + 63) // 64), np.uint64)
    for i in range(s.shape[0]):
        for j in range(d):
            c = free[j]
            if s[i, c // 64] & (np.uint64(1) << np.uint64(c % 64)):
                sf[i, j // 64] |= np.uint64(1) << np.uint64(j % 64)
    sr, spiv = rref(sf, d, np.arange(d))
    k = d - len(spiv)
    tw = (k + 63) // 64
    labels = np.zeros((d, tw), np.uint64)
    flag = np.zeros(d, np.uint8)
    for c in spiv:
        flag[c] = 1
    t = 0
    for c in range(d):
        if not flag[c]:
            labels[c, t // 64] |= np.uint64(1) << np.uint64(t % 64)
            for i in range(len(spiv)):
                if sr[i, c // 64] & (np.uint64(1) << np.uint64(c % 64)):
                    labels[spiv[i], t // 64] |= np.uint64(1) << np.uint64(t % 64)
            t += 1
    qmap = np.zeros((n, tw), np.uint64)
    for i in range(d):
        qmap[free[i]] = labels[i]
    g, free, weights = make_basis(hr, piv, n, qmap)
    return g, free, weights, k


@njit(cache=True)
def seed_search(seed):
    np.random.seed(seed)


@njit(cache=True)
def combine_graph(hi, hl, hci, hcl, si, sl, sci, scl):
    mh = len(hl)
    ms = len(sl)
    n = len(hcl)
    width = max(hi.shape[1], si.shape[1])
    ri = np.zeros((mh + ms, width), np.int64)
    ri[:mh, : hi.shape[1]] = hi
    ri[mh:, : si.shape[1]] = si
    rl = np.concatenate((hl, sl))
    cl = hcl + scl
    ci = np.zeros((n, max(1, np.max(cl) if n else 0)), np.int64)
    for c in range(n):
        for z in range(hcl[c]):
            ci[c, z] = hci[c, z]
        for z in range(scl[c]):
            ci[c, hcl[c] + z] = mh + sci[c, z]
    return ri, rl, ci, cl
