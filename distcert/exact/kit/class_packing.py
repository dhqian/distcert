"""CLOSE_LP closures over odd checks and odd class terms for the colour-code search of triangle_tree.traverse.

quick looks for positive weights y on the terms that are odd at the current node with w + ⌈∑ y / D⌉ > W, where D
bounds the total weight on any free qubit. In fast mode, shave uses unit weights on class terms and drops the terms
that cover the most loaded qubits; otherwise fit computes fractional weights on odd checks and class terms, which
integral scales to integers. quick appends the record to buf and returns the new end position, or the old one when
it finds no closure.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit
from .encoding import put


@njit(cache=True, no_cfunc_wrapper=True)
def sparse(pool):
    """Supports of the rows of pool in CSR form (ptr, support)."""
    ptr = np.empty(len(pool) + 1, np.uint32)
    support = np.empty(int(pool.sum()), np.uint32)
    end = 0
    for idx in range(len(pool)):
        ptr[idx] = end
        for site in range(pool.shape[1]):
            if pool[idx, site]:
                support[end] = site
                end += 1
    ptr[len(pool)] = end
    return ptr, support


@register_jitable(cache=True, no_cfunc_wrapper=True)
def restrict(ptr, support, valid, blocked):
    """Supports of the rows `valid`, without the blocked qubits, in CSR form."""
    offsets = np.empty(len(valid) + 1, np.uint32)
    sites = np.empty_like(support)
    end = 0
    for pos in range(len(valid)):
        idx = valid[pos]
        offsets[pos] = end
        for loc in range(ptr[idx], ptr[idx + 1]):
            site = support[loc]
            if not blocked[site]:
                sites[end] = site
                end += 1
    offsets[len(valid)] = end
    return offsets, sites[:end]


@register_jitable(cache=True, no_cfunc_wrapper=True)
def integral(ptr, sites, size, weights):
    """Integer weights (the fractional ones times 900000, rounded) and D, the largest load they put on a qubit."""
    load = np.zeros(size, np.int64)
    values = np.rint(np.maximum(weights, 0.0) * 900000.0).astype(np.int64)
    for idx in range(len(values)):
        for pos in range(ptr[idx], ptr[idx + 1]):
            load[sites[pos]] += values[idx]
    return values, max(1, load.max())


@register_jitable(cache=True, fastmath=True, no_cfunc_wrapper=True)
def fit(ptr, sites, size, bound, steps, factor, initial, short, bonus):
    """Fractional weights on the rows with total weight above `bound` and load at most 1 on every qubit.

    Projected gradient descent with momentum on the excess load above 1, keeping the total weight at bound + 0.03;
    the first `short` rows (the odd checks) take steps scaled by `bonus`. Returns (weights, value, steps used), where
    value is the total weight of the integer weights divided by their largest load; the search stops as soon as
    value exceeds `bound`.
    """
    target = bound + 0.03
    rows = len(initial)
    test = initial.copy()
    weights = initial.copy()
    load = np.zeros(size)
    step = factor / rows
    best = 0.0
    result = weights.copy()
    for turn in range(steps):
        load[:] = 0.0
        for row in range(rows):
            amount = test[row]
            for pos in range(np.uint64(ptr[row]), np.uint64(ptr[row + 1])):
                load[sites[pos]] += amount
        peak = 0.0
        for site in range(size):
            peak = max(peak, load[site])
            load[site] = max(0.0, load[site] - 1.0)
        if peak <= 1.001 or turn % 30 == 0 or turn == steps - 1:
            if peak <= 1.001 and test.min() >= 0.0:
                values, den = integral(ptr, sites, size, test)
                if values.sum() > den * bound:
                    return test, values.sum() / den, turn
            values, den = integral(ptr, sites, size, weights)
            score = values.sum() / den
            if score > best:
                result[:] = weights
                best = score
                if best > bound:
                    return result, best, turn
        scale = turn / (turn + 3.0)
        for row in range(rows):
            gradient = 0.0
            for pos in range(np.uint64(ptr[row]), np.uint64(ptr[row + 1])):
                gradient += load[sites[pos]]
            test[row] -= gradient * step * (bonus if row < short else 1.0)
        threshold = (test.sum() - target) / (rows + (bonus - 1) * short)
        for attempt in range(30):
            mass = 0.0
            count = 0.0
            for idx in range(rows):
                multiplier = bonus if idx < short else 1.0
                if test[idx] > threshold * multiplier:
                    mass += test[idx]
                    count += multiplier
            if not count:
                return result, best, turn
            fresh = (mass - target) / count
            if fresh - threshold < 1.0e-12:
                break
            threshold = fresh
        for idx in range(rows):
            update = max(0.0, test[idx] - threshold * (bonus if idx < short else 1.0))
            test[idx] = update + (update - weights[idx]) * scale
            weights[idx] = update
    return result, best, steps


@njit(cache=True, no_cfunc_wrapper=True)
def prepare(pool):
    """For each qubit, the bit set of the rows of pool that contain it."""
    words = np.zeros((pool.shape[1], (len(pool) + 63) // 64), np.uint64)
    for index in range(len(pool)):
        for site in range(pool.shape[1]):
            if pool[index, site]:
                words[site, index >> 6] |= np.uint64(1) << np.uint64(index & 63)
    return words


@register_jitable(cache=True, no_cfunc_wrapper=True)
def shave(ptr, sites, words, points, blocked, bound, base, buf, pos, stats, fast):
    """CLOSE_LP with unit weights on the class terms that are odd at In = points (term index base + row).

    D is the largest number of chosen terms on a free qubit. The cap on D is lowered step by step, dropping the terms
    that meet qubits above the cap, while more than bound * D terms remain. Writes the record if the final number of
    terms exceeds bound * D.
    """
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


@register_jitable(cache=True, no_cfunc_wrapper=True)
def quick(bank, points, blocked, odd, bound, buf, pos, stats):
    """Try to close the node In = points with CLOSE_LP for bound = W - |In|; see the module docstring."""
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
