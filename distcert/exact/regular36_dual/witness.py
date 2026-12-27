"""Witness search of regular36_dual.

heat gives column orders by diffusion on the Tanner graph, paired eliminates the columns of H in such an order and
returns the lightest dependency, or sum of two dependencies, whose random stabilizer hash is nonzero, and
reduce_support lightens a support by adding stabilizers that overlap it in at least half of their qubits.
"""

import numpy as np
from numba import njit


@njit(inline="always")
def lowbit(word):
    return np.uint64(word) & (np.uint64(0) - np.uint64(word))


@njit(inline="always")
def pop(word):
    word = np.uint64(word)
    count = 0
    while word:
        word &= word - np.uint64(1)
        count += 1
    return count


@njit(inline="always")
def bottom(word):
    return pop(lowbit(word) - np.uint64(1))


@njit(cache=True, no_cfunc_wrapper=True)
def packed(rows, width):
    words = np.zeros((len(rows), (width + 63) // 64), np.uint64)
    for row in range(len(rows)):
        for pos in range(1, rows[row, 0] + 1):
            bit = rows[row, pos]
            words[row, bit >> 6] |= np.uint64(1) << np.uint64(bit & 63)
    return words


@njit(cache=True, no_cfunc_wrapper=True)
def elimination(rows, tags):
    size = len(tags)
    words = rows.shape[1]
    pivots = np.zeros((size, words), np.uint64)
    for line in range(len(rows)):
        for part in range(words):
            while rows[line, part]:
                bit = 64 * part + bottom(rows[line, part])
                if not pivots[bit, part]:
                    for tail in range(part, words):
                        pivots[bit, tail] = rows[line, tail]
                    break
                for tail in range(part, words):
                    rows[line, tail] ^= pivots[bit, tail]
            if rows[line, part]:
                break
    for bit in range(size - 1, -1, -1):
        if pivots[bit, bit // 64]:
            tags[bit] = 0
            for part in range(bit // 64, words):
                mask = pivots[bit, part]
                while mask:
                    tags[bit] ^= tags[part * 64 + bottom(mask)]
                    mask ^= lowbit(mask)
    return pivots


@njit(cache=True, no_cfunc_wrapper=True)
def paired(cols, tags, order, cutoff):
    size, words = cols.shape
    span = (size + 63) // 64
    lead = np.full(words * 64, -1, np.int32)
    combos = np.zeros((size, span), np.uint64)
    free = np.empty(size, np.int32)
    count = 0
    best = size + 1
    support = np.zeros(span, np.uint64)
    work = cols.copy()
    signal = tags.copy()
    for idx in range(size):
        bit = order[idx]
        combos[bit, idx // 64] = np.uint64(1) << np.uint64(idx % 64)
        done = False
        for part in range(words):
            while work[bit, part]:
                row = 64 * part + bottom(work[bit, part])
                other = lead[row]
                if other < 0:
                    lead[row] = bit
                    done = True
                    break
                for tail in range(part, words):
                    work[bit, tail] ^= work[other, tail]
                for tail in range(idx // 64 + 1):
                    combos[bit, tail] ^= combos[other, tail]
                signal[bit] ^= signal[other]
            if done:
                break
        if done:
            continue
        for earlier in range(-1, min(count, cutoff)):
            other = free[earlier] if earlier >= 0 else -1
            if signal[bit] == (signal[other] if other >= 0 else np.uint64(0)):
                continue
            weight = 0
            for part in range(idx // 64 + 1):
                mask = combos[bit, part]
                if other >= 0:
                    mask ^= combos[other, part]
                weight += pop(mask)
            if weight < best:
                best = weight
                for part in range(span):
                    support[part] = combos[bit, part]
                    if other >= 0:
                        support[part] ^= combos[other, part]
        free[count] = bit
        count += 1
    return order[np.array([bool((support[idx // 64] >> np.uint64(idx % 64)) & np.uint64(1)) for idx in range(size)])]


@njit(cache=True, no_cfunc_wrapper=True)
def heat(rows, bits, size, root, steps):
    value = np.zeros(size)
    value[root] = 1
    acc = np.empty(len(rows))
    for step in range(steps):
        acc.fill(0)
        for idx in range(len(rows)):
            acc[rows[idx]] += value[bits[idx]]
        value.fill(0)
        for idx in range(len(rows)):
            value[bits[idx]] += acc[rows[idx]]
    return value


@njit(cache=True, no_cfunc_wrapper=True)
def reduce_support(bits, rows, cols, steps, seed):
    state = np.zeros(len(cols), np.int8)
    counts = np.zeros(len(rows), np.int32)
    for bit in bits:
        state[bit] = 1
        for row in cols[bit]:
            counts[row] += 1
    best = state.copy()
    weight = len(bits)
    low = weight
    last = -1
    for turn in range(steps):
        top = rows.shape[1] // 2
        chosen = -1
        ties = 0
        for row in range(len(rows)):
            if counts[row] < top or row == last:
                continue
            if counts[row] > top:
                chosen = row
                ties = 1
                top = counts[row]
            else:
                ties += 1
                seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
                if seed % ties == 0:
                    chosen = row
        if chosen == -1:
            break
        last = chosen
        for bit in rows[chosen]:
            state[bit] ^= 1
            delta = state[bit] * 2 - 1
            weight += delta
            for other in cols[bit]:
                counts[other] += delta
        if weight < low:
            low = weight
            best[:] = state
    return np.flatnonzero(best)
