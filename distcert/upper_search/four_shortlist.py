"""Shortlist of light nontrivial combinations of up to four rows of a systematic kernel basis.

The basis is in the parity coordinates of systematic_search. Single rows and pairs come from pair_combinations.
Four-row sums i > j > a > b are found by matching the keys of the pairs (i, j) and (a, b), their bits on randomly
sampled pivot positions, so that only sums that vanish on those positions are compared.
"""

import numpy as np
from numba import njit
from .fast_basis import countbits
from .systematic_search import pair_combinations


@njit(cache=True)
def four_shortlist(g, weights, pw, rank, count, limit, preferred):
    d = len(weights)
    ids = np.full((count, 4), -1, np.int64)
    pids, costs = pair_combinations(g, weights, pw, count, limit)
    ids[:, :3] = pids
    if d < 4 or rank == 0:
        return ids, costs
    total = d * (d - 1) // 2
    bits = 10
    # About total / 3 buckets: a four-set is matched in only one of its three splits into two pairs.
    while (1 << bits) < total // 3 and bits < 21:
        bits += 1
    keys = np.zeros(d, np.int64)
    chosen = np.zeros(rank, np.uint8)
    pool = preferred
    if len(pool) < bits:
        pool = np.arange(rank)
    for t in range(bits):
        c = pool[np.random.randint(len(pool))]
        for attempt in range(24):
            cc = pool[np.random.randint(len(pool))]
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
    head = np.full(1 << bits, -1, np.int32)
    nxt = np.empty(total, np.int32)
    ai = np.empty(total, np.int32)
    aj = np.empty(total, np.int32)
    pos = 0
    comparisons = 0
    budget = max(5000, 3 * total)
    worst = np.argmax(costs)
    bound = min(limit, costs[worst])
    # Insert a,b only when a < j; every joined tuple has i > j > a > b.
    for j in range(2, d - 1):
        a = j - 1
        for b in range(a):
            key = keys[a] ^ keys[b]
            ai[pos] = a
            aj[pos] = b
            nxt[pos] = head[key]
            head[key] = pos
            pos += 1
        for i in range(j + 1, d):
            key = keys[i] ^ keys[j]
            rec = head[key]
            scanned = 0
            while rec >= 0 and scanned < 64 and comparisons < budget:
                scanned += 1
                comparisons += 1
                a = ai[rec]
                b = aj[rec]
                rec = nxt[rec]
                nonzero = False
                for z in range(pw, g.shape[1]):
                    if g[i, z] ^ g[j, z] ^ g[a, z] ^ g[b, z]:
                        nonzero = True
                        break
                if not nonzero:
                    continue
                wt = 4
                for z in range(pw):
                    wt += countbits(g[i, z] ^ g[j, z] ^ g[a, z] ^ g[b, z])
                    if wt >= bound:
                        break
                if wt < bound:
                    costs[worst] = wt
                    ids[worst, 0] = i
                    ids[worst, 1] = j
                    ids[worst, 2] = a
                    ids[worst, 3] = b
                    worst = np.argmax(costs)
                    bound = min(limit, costs[worst])
    return ids, costs
