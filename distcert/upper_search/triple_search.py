"""Shortlist of light nontrivial sums of three rows of a packed, labelled kernel basis.

Each row is keyed by its bits on `bits` sampled columns. For a pair i, j only the rows a whose key is within
Hamming distance one of key_i XOR key_j are tried, that is, the triples whose sum has at most one 1 on the sampled
columns.
"""

import numpy as np
from numba import njit
from .fast_basis import countbits


@njit(cache=True)
def triple_shortlist(g, weights, w, piv, n, count, limit, bits):
    d = len(weights)
    vectors = np.zeros((count, w), np.uint64)
    costs = np.full(count, 1 << 30, np.int64)
    worst = 0
    bound = limit
    if d < 3 or len(piv) == 0:
        return vectors, costs
    keys = np.zeros(d, np.int64)
    chosen = np.zeros(n, np.uint8)
    for t in range(bits):
        c = piv[np.random.randint(len(piv))]
        for _ in range(24):
            cc = piv[np.random.randint(len(piv))]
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
    # Bucket every row under its key and the keys at distance one; each pair then reads a single bucket.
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
                wt = 0
                for z in range(w):
                    wt += countbits(g[i, z] ^ g[j, z] ^ g[a, z])
                if wt >= bound:
                    continue
                nonzero = False
                for z in range(w, g.shape[1]):
                    if g[i, z] ^ g[j, z] ^ g[a, z]:
                        nonzero = True
                        break
                if not nonzero:
                    continue
                costs[worst] = wt
                for z in range(w):
                    vectors[worst, z] = g[i, z] ^ g[j, z] ^ g[a, z]
                worst = np.argmax(costs)
                bound = min(limit, costs[worst])
    return vectors, costs
