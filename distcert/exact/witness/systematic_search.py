"""Light combinations of systematic kernel vectors, scored on the pivot coordinates only.

For a reduced H, a kernel vector is fixed by its non-pivot coordinates, so a sum of t basis vectors has weight t plus
the weight of the sum of their pivot parts. parity_basis stores only those parts and the quotient labels,
pair_combinations and triple_combinations find light nontrivial sums, and lift_combination rebuilds the full vector.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit
from .basis import countbits, trailing


@register_jitable(cache=True, no_cfunc_wrapper=True)
def parity_basis(hr, piv, n, qmap):
    rank = len(piv)
    pw = (rank + 63) // 64
    tw = qmap.shape[1]
    used = np.zeros(n, np.uint8)
    for c in piv:
        used[c] = 1
    d = n - rank
    free = np.empty(d, np.int64)
    index = np.empty(n, np.int64)
    masks = np.zeros((n + 63) // 64, np.uint64)
    g = np.zeros((d, pw + tw), np.uint64)
    row = 0
    for c in range(n):
        if used[c]:
            continue
        free[row] = c
        index[c] = row
        masks[c // 64] |= np.uint64(1) << np.uint64(c % 64)
        g[row, pw:] = qmap[c]
        row += 1
    for i in range(rank):
        c = piv[i]
        b = i // 64
        bit = np.uint64(1) << np.uint64(i % 64)
        for z in range(len(masks)):
            remaining = hr[i, z] & masks[z]
            while remaining:
                q = z * 64 + trailing(remaining)
                remaining &= remaining - np.uint64(1)
                row = index[q]
                g[row, b] |= bit
                for t in range(tw):
                    g[row, pw + t] ^= qmap[c, t]
    weights = np.ones(d, np.int64)
    for i in range(d):
        for z in range(pw):
            weights[i] += countbits(g[i, z])
    return g, free, weights


@register_jitable(cache=True, no_cfunc_wrapper=True)
def pair_combinations(g, weights, pw, count, limit):
    ids = np.full((count, 3), -1, np.int64)
    costs = np.full(count, 1 << 30, np.int64)
    worst = 0
    bound = limit
    for i in range(len(weights)):
        if weights[i] >= bound:
            continue
        nonzero = False
        for z in range(pw, g.shape[1]):
            if g[i, z]:
                nonzero = True
                break
        if nonzero:
            ids[worst, 0] = i
            costs[worst] = weights[i]
            worst = np.argmax(costs)
            bound = min(limit, costs[worst])
    for i in range(len(weights)):
        for j in range(i):
            if abs(weights[i] - weights[j]) >= bound:
                continue
            nonzero = False
            for z in range(pw, g.shape[1]):
                if g[i, z] != g[j, z]:
                    nonzero = True
                    break
            if not nonzero:
                continue
            wt = 2
            for z in range(pw):
                wt += countbits(g[i, z] ^ g[j, z])
            if wt >= bound:
                continue
            ids[worst, 0] = i
            ids[worst, 1] = j
            costs[worst] = wt
            worst = np.argmax(costs)
            bound = min(limit, costs[worst])
    return ids, costs


@register_jitable(cache=True, no_cfunc_wrapper=True)
def triple_combinations(g, weights, pw, rank, count, limit, bits):
    d = len(weights)
    ids = np.full((count, 3), -1, np.int64)
    costs = np.full(count, 1 << 30, np.int64)
    if d < 3 or rank == 0:
        return ids, costs
    worst = 0
    bound = limit
    keys = np.zeros(d, np.int64)
    chosen = np.zeros(rank, np.uint8)
    for t in range(bits):
        c = np.random.randint(rank)
        for attempt in range(24):
            cc = np.random.randint(rank)
            if chosen[cc]:
                continue
            cnt = 0
            for i in range(d):
                if g[i, cc // 64] & (np.uint64(1) << np.uint64(cc % 64)):
                    cnt += 1
            c = cc
            if d // 5 < cnt < 4 * d // 5:
                break
        chosen[c] = 1
        for i in range(d):
            if g[i, c // 64] & (np.uint64(1) << np.uint64(c % 64)):
                keys[i] |= 1 << t
    size = 1 << bits
    counts = np.zeros(size, np.int64)
    for a in range(d):
        key = keys[a]
        counts[key] += 1
        for t in range(bits):
            counts[key ^ (1 << t)] += 1
    ptr = np.zeros(size + 1, np.int64)
    for key in range(size):
        ptr[key + 1] = ptr[key] + counts[key]
    cursor = ptr[:-1].copy()
    rows = np.empty(d * (bits + 1), np.int32)
    for a in range(d):
        key = keys[a]
        rows[cursor[key]] = a
        cursor[key] += 1
        for t in range(bits):
            kk = key ^ (1 << t)
            rows[cursor[kk]] = a
            cursor[kk] += 1
    for i in range(d):
        for j in range(i):
            key = keys[i] ^ keys[j]
            for pos in range(ptr[key], ptr[key + 1]):
                a = rows[pos]
                if a >= j:
                    break
                nonzero = False
                for z in range(pw, g.shape[1]):
                    if g[i, z] ^ g[j, z] ^ g[a, z]:
                        nonzero = True
                        break
                if not nonzero:
                    continue
                wt = 3
                for z in range(pw):
                    wt += countbits(g[i, z] ^ g[j, z] ^ g[a, z])
                if wt >= bound:
                    continue
                ids[worst, 0] = i
                ids[worst, 1] = j
                ids[worst, 2] = a
                costs[worst] = wt
                worst = np.argmax(costs)
                bound = min(limit, costs[worst])
    return ids, costs


@njit(cache=True, no_cfunc_wrapper=True)
def lift_combination(g, ids, piv, free, n):
    pw = (len(piv) + 63) // 64
    v = np.zeros((n + 63) // 64, np.uint64)
    parity = np.zeros(pw, np.uint64)
    for row in ids:
        if row < 0:
            continue
        c = free[row]
        v[c // 64] ^= np.uint64(1) << np.uint64(c % 64)
        for z in range(pw):
            parity[z] ^= g[row, z]
    for z in range(pw):
        remaining = parity[z]
        while remaining:
            p = z * 64 + trailing(remaining)
            remaining &= remaining - np.uint64(1)
            c = piv[p]
            v[c // 64] |= np.uint64(1) << np.uint64(c % 64)
    return v
