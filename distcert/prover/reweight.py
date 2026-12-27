"""Fractional packing weights for sets of qubits stored as sparse index lists, used by classproof and quotient.
fit() runs accelerated projected gradient descent with a fixed total weight on the overloads of the qubits, and
integral() rounds the weights to integers and returns them with their largest qubit load, the denominator of a
CLOSE_LP record."""

import numpy as np
from numba import njit


@njit(cache=True)
def sparse(pool):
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


@njit(cache=True)
def restrict(ptr, support, valid, blocked):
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


@njit(cache=True)
def integral(ptr, sites, size, weights):
    load = np.zeros(size, np.int64)
    values = np.rint(np.maximum(weights, 0.0) * 900000.0).astype(np.int64)
    for idx in range(len(values)):
        for pos in range(ptr[idx], ptr[idx + 1]):
            load[sites[pos]] += values[idx]
    return values, max(1, load.max())


@njit(cache=True, fastmath=True)
def fit(ptr, sites, size, bound, steps, factor, initial, short, bonus):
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
