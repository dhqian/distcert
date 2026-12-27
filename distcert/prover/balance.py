"""Fractional packing weights for a list of qubit masks, used by classproof. balance() looks for nonnegative
weights with sum `goal` under which every qubit is covered at most once, by accelerated projected gradient descent on
the squared overloads, and returns integer weights, their largest qubit load (the denominator of a CLOSE_LP record)
and the remaining overloads."""

import numpy as np
from numba import njit


@njit(cache=True)
def project(values, target):
    active = len(values)
    error = values.sum() - target
    while active > 0:
        shift = error / active
        error = 0.0
        removed = False
        first = active == len(values)
        for idx in range(len(values)):
            if values[idx] > 0.0 or first:
                adjusted = values[idx] - shift
                if adjusted <= 0.0:
                    error -= adjusted
                    active -= 1
                    removed = True
                    values[idx] = 0.0
                else:
                    values[idx] = adjusted
        if not removed:
            break


@njit(cache=True)
def balance(masks, goal, iterations):
    terms, bits = masks.shape
    starts = np.zeros(terms + 1, np.int32)
    support = np.empty(int(masks.sum()), np.int32)
    loads = np.zeros(bits)
    coeff = np.full(terms, goal / terms)
    prev = coeff.copy()
    grad = np.empty(terms)
    candidate = np.empty(terms)
    peak = np.zeros(bits)
    pos = 0
    for idx in range(terms):
        for bit in range(bits):
            if masks[idx, bit]:
                support[pos] = bit
                peak[bit] += 1.0
                pos += 1
        starts[idx + 1] = pos
    best = coeff.copy()
    best_max = goal
    rate = 1.0 / peak.max()
    for step in range(iterations):
        momentum = step / (step + 3.0)
        loads[:] = 0.0
        for idx in range(terms):
            candidate[idx] = coeff[idx] + momentum * (coeff[idx] - prev[idx])
            for addr in range(starts[idx], starts[idx + 1]):
                loads[support[addr]] += candidate[idx]
        obj = 0.0
        for bit in range(bits):
            loads[bit] = max(0.0, loads[bit] - 1.0)
            obj += loads[bit] ** 2
        for idx in range(terms):
            change = 0.0
            for addr in range(starts[idx], starts[idx + 1]):
                change += loads[support[addr]]
            grad[idx] = change
        prev, coeff = coeff, prev
        while True:
            for idx in range(terms):
                coeff[idx] = candidate[idx] - rate * grad[idx]
            project(coeff, goal)
            test = obj
            loads[:] = 0.0
            for idx in range(terms):
                delta = coeff[idx] - candidate[idx]
                test += delta * (2 * grad[idx] + delta / rate)
                for addr in range(starts[idx], starts[idx + 1]):
                    loads[support[addr]] += coeff[idx]
            cur = 0.0
            for bit in range(bits):
                cur += max(0.0, loads[bit] - 1.0) ** 2
            if cur <= test + 1e-15 or rate < 1.0e-10:
                break
            rate *= 0.5
        rate *= 1.02
        top = loads.max()
        if top < best_max:
            best_max = top
            best[:] = coeff
            if top <= 1.0 + 1.0e-8:
                break
    integer = np.round(best * 900000.0 / best_max).astype(np.int64)
    exact = np.zeros(bits, np.int64)
    for idx in range(terms):
        for addr in range(starts[idx], starts[idx + 1]):
            exact[support[addr]] += integer[idx]
    return integer, exact.max(), np.maximum(0.0, loads - 1.0)
