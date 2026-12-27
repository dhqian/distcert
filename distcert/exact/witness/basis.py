"""Packed GF(2) linear algebra for the upper-bound search.

rref reduces a check matrix H in panels of six pivot columns. initialize_packed computes quotient labels, the
coordinates of a kernel vector in ker H / rowspace(G), and make_basis builds the kernel basis of a reduced matrix,
one vector per non-pivot column, with its label appended. A kernel vector is a nontrivial logical operator exactly
when its label is nonzero.
"""

import numpy as np
from numba import njit, types
from numba.extending import intrinsic
from llvmlite import ir


@intrinsic
def trailing(typingctx, x):
    sig = types.int64(types.uint64)

    def codegen(context, builder, signature, args):
        return builder.cttz(args[0], ir.Constant(ir.IntType(1), 0))

    return sig, codegen


@intrinsic
def countbits(typingctx, x):
    sig = types.int64(types.uint64)

    def codegen(context, builder, signature, args):
        return builder.ctpop(args[0])

    return sig, codegen


@njit(cache=True, no_cfunc_wrapper=True)
def make_basis(hr, piv, n, qmap):
    w = (n + 63) // 64
    tw = qmap.shape[1]
    used = np.zeros(n, np.uint8)
    for c in piv:
        used[c] = 1
    d = n - len(piv)
    g = np.zeros((d, w + tw), np.uint64)
    weights = np.zeros(d, np.int64)
    free = np.empty(d, np.int64)
    index = np.empty(n, np.int64)
    masks = np.zeros(w, np.uint64)
    row = 0
    for c in range(n):
        if used[c]:
            continue
        free[row] = c
        index[c] = row
        bit = np.uint64(1) << np.uint64(c % 64)
        masks[c // 64] |= bit
        g[row, c // 64] |= bit
        for t in range(tw):
            g[row, w + t] = qmap[c, t]
        row += 1
    for i in range(len(piv)):
        c = piv[i]
        b = c // 64
        bit = np.uint64(1) << np.uint64(c % 64)
        for z in range(w):
            remaining = hr[i, z] & masks[z]
            while remaining:
                q = z * 64 + trailing(remaining)
                remaining &= remaining - np.uint64(1)
                row = index[q]
                g[row, b] |= bit
                for t in range(tw):
                    g[row, w + t] ^= qmap[c, t]
    for i in range(d):
        for z in range(w):
            weights[i] += countbits(g[i, z])
    return g, free, weights


@njit(cache=True, no_cfunc_wrapper=True)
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
            # Row rr moves to position p and takes its partially computed panel key with it.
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
            # A panel with fewer than six pivots is the last one: the column order is exhausted or the target
            # rank has been reached.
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


@njit(cache=True, no_cfunc_wrapper=True)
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


@njit(cache=True, no_cfunc_wrapper=True)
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


@njit(cache=True, no_cfunc_wrapper=True)
def initialize_packed(hp, s, n, order):
    hr, piv = rref(hp, n, order)
    d = n - len(piv)
    used = np.zeros(n, np.uint8)
    for c in piv:
        used[c] = 1
    free = np.empty(d, np.int64)
    free_map = np.full(n, -1, np.int64)
    z = 0
    for c in range(n):
        if not used[c]:
            free[z] = c
            free_map[c] = z
            z += 1
    # Restrict stabilizers to the information coordinates of the kernel.
    sf = np.zeros((s.shape[0], (d + 63) // 64), np.uint64)
    for i in range(s.shape[0]):
        for block in range(s.shape[1]):
            bits = s[i, block]
            while bits:
                j = free_map[64 * block + trailing(bits)]
                bits &= bits - np.uint64(1)
                if j >= 0:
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


@njit(cache=True, no_cfunc_wrapper=True)
def seed_search(seed):
    np.random.seed(seed)


@njit(cache=True, no_cfunc_wrapper=True)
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
