"""Ring-shaped extra checks for the regular36_dual search.

A ring is the sum of a central check and one further check through each of five of its six qubits. static picks rings
around the checks of highest charge, dictionary picks rings that cover the nodes sampled during a level at which the
odd checks leave no slack, and bank precomputes the bit tables for packing with rings. incident builds the overlap
tables of the checks and returns None if two checks share two qubits.
"""

import numpy as np
from numba import njit
from .witness import bottom, pop


@njit(cache=True, no_cfunc_wrapper=True)
def incident(rows, cols):
    cross = np.zeros((len(rows), len(rows)), np.uint8)
    edge = np.empty((len(cols), 3), np.uint8)
    back = np.zeros((len(cols), len(rows)), np.uint8)
    for row in range(len(rows)):
        for slot in range(6):
            bit = rows[row, slot]
            for pos in range(3):
                other = cols[bit, pos]
                if row != other:
                    if cross[row, other]:
                        return None
                    cross[row, other] = 1 << slot
                else:
                    edge[bit, pos] = 1 << slot
                    back[bit, row] = 1 << pos
    reach = np.zeros_like(cross)
    for row in range(len(rows)):
        for adj in range(len(rows)):
            if cross[row, adj]:
                for target in range(len(rows)):
                    if cross[adj, target] and cross[adj, target] != cross[adj, row]:
                        reach[row, target] |= cross[row, adj]
    return cross, edge, back, reach


@njit(cache=True, no_cfunc_wrapper=True)
def static(rows, cols, charge, limit):
    ranked = np.argsort(-charge)
    output = np.empty((limit, 6), np.uint16)
    for index in range(limit):
        center = ranked[index]
        output[index, 0] = center
        first = 0
        high = -1e30
        for slot in range(6):
            score = 0.0
            for row in cols[rows[center, slot]]:
                score += charge[row]
            if score > high:
                first, high = slot, score
        for dist in range(1, 6):
            low = 1e30
            for row in cols[rows[center, (first + dist) % 6]]:
                if row != center and charge[row] < low:
                    low = charge[row]
                    output[index, dist] = row
    return output


@njit(cache=True, no_cfunc_wrapper=True)
def bank(rows, size, output):
    words = (len(output) + 63) // 64
    source = np.zeros((words, len(rows)), np.uint64)
    hits = np.zeros((words, size), np.uint64)
    support = np.zeros((len(output), size), np.uint8)
    for idx in range(len(output)):
        part = idx >> 6
        mask = np.uint64(1) << np.uint64(idx & 63)
        for row in output[idx]:
            source[part, row] |= mask
            for bit in rows[row]:
                hits[part, bit] ^= mask
                support[idx, bit] ^= 1
    compatible = np.zeros((len(output), words), np.uint64)
    for idx in range(len(output)):
        for part in range(words):
            blocked = np.uint64(0)
            for bit in range(size):
                if support[idx, bit]:
                    blocked |= hits[part, bit]
            blocked |= np.uint64(idx >> 6 == part) << np.uint64(idx & 63)
            compatible[idx, part] = ~blocked
    clash = np.zeros((words, len(rows), 64, 2), np.uint64)
    for part in range(words):
        for row in range(len(rows)):
            for positions in range(1, 64):
                prev = positions & (positions - 1)
                mask = hits[part, rows[row, bottom(positions)]]
                once = clash[part, row, prev, 0]
                clash[part, row, positions, 0] = once | mask
                clash[part, row, positions, 1] = clash[part, row, prev, 1] | (once & mask)
    return source, clash, hits, compatible


@njit(cache=True, no_cfunc_wrapper=True)
def dictionary(rows, cols, samples, used, limit, beta):
    words = (used + 63) // 64
    odd = np.zeros((len(rows), words), np.uint64)
    filled = np.zeros((len(cols), words), np.uint64)
    for index in range(used):
        mask = np.uint64(1) << np.uint64(index & 63)
        for slot in range(samples[index, 0]):
            row = samples[index, slot * 2 + 1]
            free = samples[index, slot * 2 + 2]
            odd[row, index >> 6] |= mask
            for pos in range(6):
                if (free >> pos) & 1:
                    filled[rows[row, pos], index >> 6] |= mask
    proposals = np.zeros((192, words), np.uint64)
    match = np.zeros((len(rows) * 6, words), np.uint64)
    pool = np.zeros((len(rows) * 6, 6), np.uint16)
    options = np.zeros((6, 2, words), np.uint64)
    ref = np.zeros((6, 2), np.uint16)
    covered = np.zeros(words, np.uint64)
    caps = np.zeros(len(pool), np.int32)
    weights = np.zeros(len(pool), np.int32)
    local_caps = np.zeros(192, np.int32)
    candidates = 0
    for center in range(len(rows)):
        for slot in range(6):
            bit = rows[center, slot]
            pos = 0
            for other in cols[bit]:
                if other == center:
                    continue
                ref[slot, pos] = other
                for part in range(words):
                    veto = odd[other, part]
                    for outer in rows[other]:
                        if outer != bit:
                            veto |= filled[outer, part]
                    options[slot, pos, part] = ~veto
                pos += 1
        local_caps.fill(0)
        for part in range(words):
            live = odd[center, part]
            if not live:
                for index in range(192):
                    proposals[index, part] = 0
                continue
            for skip in range(6):
                start = skip * 32
                proposals[start, part] = live & ~filled[rows[center, skip], part]
                for dist in range(1, 6):
                    slot = (skip + dist) % 6
                    for index in range(start, start + (1 << (dist - 1))):
                        val = proposals[index, part]
                        proposals[index, part] = val & options[slot, 0, part]
                        proposals[index + (1 << (dist - 1)), part] = val & options[slot, 1, part]
                for index in range(start, start + 32):
                    local_caps[index] += pop(proposals[index, part])
        covered.fill(0)
        for attempt in range(6):
            chosen = -1
            high = 0
            for index in range(192):
                if local_caps[index] <= high:
                    continue
                score = 0
                for part in range(words):
                    score += pop(proposals[index, part] & ~covered[part])
                local_caps[index] = score
                if score > high:
                    chosen, high = index, score
            if chosen < 0:
                break
            local_caps[chosen] = 0
            total = 0
            for part in range(words):
                mask = proposals[chosen, part]
                match[candidates, part] = mask
                total += pop(mask)
                covered[part] |= mask
            pool[candidates, 0] = center
            for dist in range(1, 6):
                slot = (chosen // 32 + dist) % 6
                pool[candidates, dist] = ref[slot, (chosen >> (dist - 1)) & 1]
            weights[candidates] = int(total * beta * 1024)
            caps[candidates] = total * 1024 + weights[candidates]
            candidates += 1
    covered.fill(0)
    output = np.empty((limit, 6), np.uint16)
    for slot in range(limit):
        high = 0
        chosen = -1
        for index in range(candidates):
            if caps[index] <= high:
                continue
            score = weights[index]
            for part in range(words):
                score += pop(match[index, part] & ~covered[part]) * 1024
            caps[index] = score
            if score > high:
                chosen, high = index, score
        if chosen < 0:
            return output[:slot]
        output[slot] = pool[chosen]
        caps[chosen] = 0
        for part in range(words):
            covered[part] |= match[chosen, part]
    return output
