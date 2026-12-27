"""Shortlists of light combinations of up to four systematic kernel vectors.

Pairs of basis vectors are hashed by their parity bits on a few random pivot coordinates, and two pairs with equal
keys are joined into a combination of four vectors, each set of four being formed once. The multiprobe variant uses
longer keys and also joins pairs whose keys differ in one of their six lowest bits.
"""

import numpy as np
from numba.extending import register_jitable
from .basis import countbits, trailing
from .systematic_search import pair_combinations


@register_jitable(cache=True, no_cfunc_wrapper=True)
def four_shortlist(g, weights, pw, rank, count, limit, preferred):
    d = len(weights)
    ids = np.full((count, 4), -1, np.int64)
    pids, costs = pair_combinations(g, weights, pw, count, limit)
    ids[:, :3] = pids
    if d < 4 or rank == 0:
        return ids, costs
    total = d * (d - 1) // 2
    bits = 10
    # Each set of four rows is joined in only one of its three splittings into two pairs, so size the hash table for
    # a third of all pairs.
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
    # Before the queries for j, the table holds every pair (a, b) with b < a < j, so each joined tuple has
    # i > j > a > b.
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


@register_jitable(cache=True, no_cfunc_wrapper=True)
def projection_keys(g, rank, preferred, bits):
    keys = np.zeros(len(g), np.int64)
    if len(preferred) < bits:
        preferred = np.arange(rank)
    choices = preferred.copy()
    for bit in range(bits):
        best_index = bit
        best_balance = -1
        for _ in range(min(20, len(choices) - bit)):
            index = np.random.randint(bit, len(choices))
            column = choices[index]
            mask = np.uint64(1) << np.uint64(column % 64)
            ones = 0
            for row in range(len(g)):
                ones += bool(g[row, column // 64] & mask)
            balance = min(ones, len(g) - ones)
            if balance > best_balance:
                best_balance = balance
                best_index = index
            if balance > len(g) // 5:
                break
        column = choices[best_index]
        choices[best_index] = choices[bit]
        mask = np.uint64(1) << np.uint64(column % 64)
        for row in range(len(g)):
            if g[row, column // 64] & mask:
                keys[row] |= 1 << bit
    return keys


@register_jitable(cache=True, no_cfunc_wrapper=True)
def neighbors():
    result = np.empty(64, np.uint64)
    for key in range(64):
        mask = np.uint64(1) << np.uint64(key)
        for bit in range(6):
            mask |= np.uint64(1) << np.uint64(key ^ (1 << bit))
        result[key] = mask
    return result


@register_jitable(cache=True, no_cfunc_wrapper=True)
def join(g, pw, keys, bits, ids, costs, limit, budget, per_query):
    rows = len(g)
    head = np.full(1 << bits, -1, np.int32)
    occupied = np.zeros(1 << (bits - 6), np.uint64)
    max_records = (rows - 2) * (rows - 3) // 2
    next_record = np.empty(max_records, np.int32)
    pair_record = np.empty(max_records, np.int32)
    neighbor_mask = neighbors()
    position, comparisons = 0, 0
    worst = np.argmax(costs)
    bound = min(limit, costs[worst])
    scratch = np.empty(g.shape[1], np.uint64)
    for upper_inner in range(2, rows - 1):
        lower_outer = upper_inner - 1
        for lower_inner in range(lower_outer):
            key = keys[lower_outer] ^ keys[lower_inner]
            pair_record[position] = lower_outer * rows + lower_inner
            next_record[position] = head[key]
            head[key] = position
            position += 1
            occupied[key >> 6] |= np.uint64(1) << np.uint64(key & 63)
        for upper_outer in range(upper_inner + 1, rows):
            key = keys[upper_outer] ^ keys[upper_inner]
            prefix = key & ~63
            suffixes = occupied[key >> 6] & neighbor_mask[key & 63]
            if not suffixes:
                continue
            for word in range(len(scratch)):
                scratch[word] = g[upper_outer, word] ^ g[upper_inner, word]
            scanned = 0
            while suffixes and scanned < per_query:
                suffix = trailing(suffixes)
                suffixes &= suffixes - np.uint64(1)
                record = head[prefix | suffix]
                while record >= 0 and scanned < per_query:
                    pair = pair_record[record]
                    lower_outer, lower_inner = pair // rows, pair % rows
                    record = next_record[record]
                    scanned += 1
                    comparisons += 1
                    wt = 4
                    for word in range(pw):
                        wt += countbits(scratch[word] ^ g[lower_outer, word] ^ g[lower_inner, word])
                        if wt >= bound:
                            break
                    if wt < bound:
                        for word in range(pw, len(scratch)):
                            if scratch[word] ^ g[lower_outer, word] ^ g[lower_inner, word]:
                                costs[worst] = wt
                                ids[worst, 0] = upper_outer
                                ids[worst, 1] = upper_inner
                                ids[worst, 2] = lower_outer
                                ids[worst, 3] = lower_inner
                                worst = np.argmax(costs)
                                bound = min(limit, costs[worst])
                                break
                    if comparisons >= budget or bound <= 4:
                        return


@register_jitable(cache=True, no_cfunc_wrapper=True)
def multiprobe_shortlist(g, weights, pw, rank, count, limit, preferred):
    rows = len(weights)
    ids = np.full((count, 4), -1, np.int64)
    pids, costs = pair_combinations(g, weights, pw, count, limit)
    ids[:, :3] = pids
    if rows < 4 or rank < 6 or np.max(costs) <= 4:
        return ids, costs
    total = rows * (rows - 1) // 2
    bits = 10
    while (1 << bits) < total // 3 and bits < 21:
        bits += 1
    bits = min(bits + 3, rank, 21)
    keys = projection_keys(g, rank, preferred, bits)
    join(g, pw, keys, bits, ids, costs, limit, max(5000, 3 * total), 64)
    return ids, costs
