"""CLOSE_LP closures over class terms for triangle_tree. At a node, the odd terms are the odd checks and the logical
strings that meet the selected qubits an even number of times; quick() weights them with reweight.fit and writes
CLOSE_LP if the packing exceeds the remaining budget, and shave() does the same with unit weights for the strings alone,
discarding strings that cover overloaded qubits."""

import numpy as np
from numba import njit
from .front.header_fast import put
from .reweight import restrict, integral, fit


@njit(cache=True)
def prepare(pool):
    words = np.zeros((pool.shape[1], (len(pool) + 63) // 64), np.uint64)
    for index in range(len(pool)):
        for site in range(pool.shape[1]):
            if pool[index, site]:
                words[site, index >> 6] |= np.uint64(1) << np.uint64(index & 63)
    return words


@njit(cache=True)
def shave(ptr, sites, words, points, blocked, bound, base, buf, pos, stats, fast):
    count = len(ptr) - 1
    if count <= bound or pos + 10 * count + 16 >= len(buf):
        return pos
    parity = np.zeros(words.shape[1], np.uint64)
    for point in points:
        for word in range(len(parity)):
            parity[word] ^= words[point, word]
    load = np.zeros(len(blocked), np.int32)
    valid = np.empty(count, np.int32)
    size = 0
    peak = 1
    for index in range(count):
        if (parity[index >> 6] >> np.uint64(index & 63)) & np.uint64(1):
            continue
        valid[size] = index
        size += 1
        for slot in range(ptr[index], ptr[index + 1]):
            point = sites[slot]
            load[point] += 1
    stats[len(points), 4] += 1
    for point in range(len(load)):
        if blocked[point]:
            load[point] = -count
        peak = max(peak, load[point])
    if size <= bound * peak:
        for cap in range(min(peak - 1, (size - 1) // bound), 0, -1):
            left = 0
            for offset in range(size):
                index = valid[offset]
                excess = 0
                for slot in range(ptr[index], ptr[index + 1]):
                    excess += load[sites[slot]] > cap
                    if excess >= fast:
                        break
                if excess >= fast:
                    for slot in range(ptr[index], ptr[index + 1]):
                        load[sites[slot]] -= 1
                else:
                    valid[left] = index
                    left += 1
            size = left
            if fast > 1:
                left = 0
                for offset in range(size):
                    index = valid[offset]
                    remove = False
                    for slot in range(ptr[index], ptr[index + 1]):
                        if load[sites[slot]] > cap:
                            remove = True
                            break
                    if remove:
                        for slot in range(ptr[index], ptr[index + 1]):
                            load[sites[slot]] -= 1
                    else:
                        valid[left] = index
                        left += 1
                size = left
            peak = cap
            if size > bound * peak:
                break
    if size <= bound * peak:
        return pos
    stats[len(points), 5] += 1
    buf[pos] = 33
    pos = put(buf, pos + 1, peak)
    pos = put(buf, pos, size)
    for offset in range(size):
        pos = put(buf, pos, valid[offset] + base)
        pos = put(buf, pos, 1)
    return pos


@njit(cache=True)
def quick(bank, points, blocked, odd, bound, buf, pos, stats):
    pool, ptr, sites, fast, words = bank
    height = len(odd)
    if fast:
        return shave(ptr, sites, words, points, blocked, bound, height + 1, buf, pos, stats, fast)
    if not len(pool) or pos + 10 * (height + len(pool)) + 16 >= len(buf):
        return pos
    valid = np.empty(height + len(pool), np.int64)
    short = 0
    for row in range(height):
        if odd[row]:
            valid[short] = row
            short += 1
    count = short
    for index in range(len(pool)):
        parity = 0
        for point in points:
            parity ^= pool[index, point]
        if not parity:
            valid[count] = height + index
            count += 1
    if count <= short or count <= bound:
        return pos
    stats[len(points), 4] += 1
    offsets, support = restrict(ptr, sites, valid[:count], blocked)
    initial = np.full(count, (bound + 0.03 - 0.2 * short) / (count - short))
    initial[:short] = 0.2
    result, score, _ = fit(offsets, support, len(blocked), bound, 20, 4.8, initial, short, 20.0)
    if score <= bound or not np.isfinite(result).all() or result.max() > 1.1:
        return pos
    weights, den = integral(offsets, support, len(blocked), result)
    if not 0 < den <= 1 << 20 or weights.max() > 1 << 20 or weights.sum() <= den * bound:
        return pos
    stats[len(points), 5] += 1
    buf[pos] = 33
    pos = put(buf, pos + 1, den)
    pos = put(buf, pos, (weights > 0).sum())
    for index in range(count):
        if weights[index]:
            pos = put(buf, pos, valid[index] + (index >= short))
            pos = put(buf, pos, weights[index])
    return pos
