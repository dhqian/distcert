"""Extra checks for the regular36_symmetric search, and a qubit order derived from search statistics.

candidates chooses sums of a check and one further check through each of five of its six qubits, greedily, so that
they cover many of the nodes sampled during a training search at which the number of odd checks equals the remaining
budget. banks precomputes the bit tables for packing with these extra checks, and prioritize computes a qubit
priority order from the stabilizer statistics collected by the search.
"""

import numpy as np
from numba import njit


@njit(cache=True, inline="always")
def pop(value):
    count = 0
    while value:
        value &= value - np.uint64(1)
        count += 1
    return count


@njit(cache=True, no_cfunc_wrapper=True)
def candidates(rows, cols, samples, limit, repeat, bonus):
    height = len(rows)
    words = (len(samples) + 63) // 64
    occupied = np.zeros((len(cols), words), np.uint64)
    demand = np.zeros((height, words), np.uint64)
    cleared = np.zeros((height, 6, words), np.uint64)
    for index in range(len(samples)):
        bit = np.uint64(1) << np.uint64(index % 64)
        block = index // 64
        for slot in range(samples[index, 0]):
            row = samples[index, 1 + 2 * slot]
            mask = samples[index, 2 + 2 * slot]
            demand[row, block] |= bit
            for pos in range(6):
                if mask & (1 << pos):
                    occupied[rows[row, pos], block] |= bit
                else:
                    cleared[row, pos, block] |= bit
    allowed = np.empty((6, 2, words), np.uint64)
    adjacent = np.empty((6, 2), np.int32)
    offered = np.empty((height * repeat, words), np.uint64)
    sources = np.empty((height * repeat, 6), np.int32)
    table = np.empty((192, words), np.uint64)
    counters = np.empty(192, np.int32)
    relevant = np.empty(words, np.int32)
    reserve = np.empty(words, np.uint64)
    count = 0
    for center in range(height):
        if not demand[center].any():
            continue
        for pos in range(6):
            vertex = rows[center, pos]
            pair = 0
            for other in cols[vertex]:
                if other == center:
                    continue
                adjacent[pos, pair] = other
                for block in range(words):
                    bad = demand[other, block]
                    for end in rows[other]:
                        if end != vertex:
                            bad |= occupied[end, block]
                    allowed[pos, pair, block] = ~bad
                pair += 1
        reserve[:] = demand[center]
        for skip in range(6):
            length = 0
            for block in range(words):
                if cleared[center, skip, block]:
                    relevant[length] = block
                    length += 1
            if not length:
                counters[skip * 32 : skip * 32 + 32] = 0
                continue
            for code in range(32):
                variant = skip * 32 + code
                mask = (code & ((1 << skip) - 1)) | ((code >> skip) << (skip + 1))
                total = 0
                table[variant, :] = 0
                for idx in range(length):
                    block = relevant[idx]
                    hit = cleared[center, skip, block]
                    for pos in range(6):
                        if pos != skip:
                            hit &= allowed[pos, (mask >> pos) & 1, block]
                    total += pop(hit)
                    table[variant, block] = hit
                counters[variant] = total
        for step in range(repeat):
            best = 0.0
            which = -1
            for variant in range(192):
                if counters[variant] <= best / (1.0 + bonus):
                    continue
                score = counters[variant] * bonus
                for block in range(words):
                    score += pop(table[variant, block] & reserve[block])
                if score > best:
                    best = score
                    which = variant
            if which == -1:
                break
            counters[which] = 0
            for block in range(words):
                offered[count, block] = table[which, block]
                reserve[block] &= ~table[which, block]
            sources[count, 0] = center
            offset = 1
            code = which % 32
            for pos in range(6):
                if pos != which // 32:
                    sources[count, offset] = adjacent[pos, code & 1]
                    code >>= 1
                    offset += 1
            count += 1
    result = np.empty((min(count, limit), 6), np.int32)
    covered = np.zeros(words, np.uint64)
    totals = np.zeros(count, np.int32)
    for variant in range(count):
        for block in range(words):
            totals[variant] += pop(offered[variant, block])
    potential = totals.copy()
    for step in range(len(result)):
        best = -1.0
        which = -1
        for idx in range(count):
            if totals[idx] < 0 or potential[idx] + totals[idx] * bonus <= best:
                continue
            fresh = 0
            for block in range(words):
                fresh += pop(offered[idx, block] & ~covered[block])
            score = fresh + bonus * totals[idx]
            potential[idx] = fresh
            if score > best:
                best = score
                which = idx
        totals[which] = -1
        covered |= offered[which]
        result[step, :] = sources[which]
    return result


@njit(cache=True, no_cfunc_wrapper=True)
def banks(rows, cols, sources):
    height = len(rows)
    parity = np.zeros((height, 4), np.uint64)
    percol = np.zeros((len(cols), 4), np.uint64)
    meet = np.zeros((height, 64, 4), np.uint64)
    multiple = np.zeros((height, 64, 4), np.uint64)
    common = np.full((len(sources), len(sources)), -1, np.int16)
    for idx in range(len(sources)):
        block = idx // 64
        bit = np.uint64(1) << np.uint64(idx % 64)
        for center in sources[idx]:
            parity[center, block] ^= bit
            for vertex in rows[center]:
                percol[vertex, block] ^= bit
    for row in range(height):
        for mask in range(1, 64):
            pos = pop(np.uint64((mask & -mask) - 1))
            prev = mask & (mask - 1)
            for block in range(4):
                member = percol[rows[row, pos], block]
                current = meet[row, prev, block]
                meet[row, mask, block] = current | member
                multiple[row, mask, block] = multiple[row, prev, block] | (member & current)
    for vertex in range(len(cols)):
        for idx in range(len(sources)):
            if (percol[vertex, idx // 64] >> np.uint64(idx % 64)) & np.uint64(1):
                for prev in range(idx):
                    if (percol[vertex, prev // 64] >> np.uint64(prev % 64)) & np.uint64(1):
                        mark = vertex if common[prev, idx] == -1 else -2
                        common[idx, prev] = common[prev, idx] = mark
    return parity, percol, meet, multiple, common


@njit(cache=True, no_cfunc_wrapper=True)
def prioritize(grows, gcols, freq, fixed, power, iterations):
    size = len(gcols)
    order = np.arange(size)
    rank = np.zeros(size, np.int32)
    total = np.zeros(len(grows))
    available = np.ones(len(grows), np.uint8)
    loss = np.zeros((size, 3))
    for row in range(len(grows)):
        total[row] = 1.0 + freq[row].sum() / 3
        for slot in range(6):
            vertex = grows[row, slot]
            for idx in range(3):
                if gcols[vertex, idx] == row:
                    loss[vertex, idx] = freq[row, slot]
    for pos in range(size):
        if pos >= fixed:
            best = 1e30
            winner = pos
            for other in range(pos, size):
                vertex = order[other]
                weight = 0.0
                penalty = 0.0
                for idx in range(3):
                    row = gcols[vertex, idx]
                    if available[row]:
                        weight += total[row]
                        penalty += loss[vertex, idx]
                price = (penalty + 1) / (weight + 1) ** power
                if price < best:
                    best = price
                    winner = other
            order[pos], order[winner] = order[winner], order[pos]
        vertex = order[pos]
        for row in gcols[vertex]:
            available[row] = 0
        rank[vertex] = pos
    for sweep in range(iterations):
        changed = False
        for vertex in range(fixed, size):
            current = rank[vertex]
            best = 0.0
            winner = current
            for row in gcols[vertex]:
                after = size
                for adjacent in grows[row]:
                    if adjacent != vertex:
                        after = min(after, rank[adjacent])
                if after < fixed:
                    continue
                cost = 0.0
                for idx in range(3):
                    check = gcols[vertex, idx]
                    earliest = size
                    value = 0.0
                    for offset in range(6):
                        adjacent = grows[check, offset]
                        if adjacent != vertex and rank[adjacent] < earliest:
                            earliest = rank[adjacent]
                            value = freq[check, offset]
                    if current < earliest <= after:
                        cost += value - loss[vertex, idx]
                    if after <= earliest < current:
                        cost += loss[vertex, idx] - value
                if cost < best:
                    best = cost
                    winner = after
            if winner != current:
                changed = True
                step = 1 if current < winner else -1
                for pos in range(current, winner, step):
                    order[pos] = order[pos + step]
                    rank[order[pos]] = pos
                order[winner] = vertex
                rank[vertex] = winner
        if not changed:
            break
    return order
