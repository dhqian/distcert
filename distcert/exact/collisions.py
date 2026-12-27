"""Witness search by collisions: light nontrivial logicals as sums of three or four kernel basis vectors.

join groups the pairs of vectors of a systematic kernel basis by the XOR of their values on a few pivot columns, and
combines two pairs of the same group, whose sum then vanishes on those columns. search runs it on the whole code.
Stream runs it on run.patch, with information sets ordered by diffusion from one representative of each orbit of qubit
pairs under run.component_group.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit
from .witness_algebra import popcount, bit, forward
from .spread import diffuse


@njit(cache=True, no_cfunc_wrapper=True)
def join(state, bits, upper, work):
    basis, labels, free, pivots = state
    dim, width = basis.shape
    if bits < 0:
        bits = -bits
        signature = np.zeros(dim, np.int32)
        needed = bits
        for col in range(len(pivots) - 1, -1, -1):
            count = 0
            for row in range(dim):
                count += int(bool(basis[row, col >> 6] & bit(col)))
            if 4 * min(count, dim - count) < dim:
                continue
            for row in range(dim):
                signature[row] = 2 * signature[row] + int(bool(basis[row, col >> 6] & bit(col)))
            needed -= 1
            if not needed:
                break
        if needed:
            return np.empty(0, np.int32)
    else:
        signature = (basis[:, 0] & np.uint64((1 << bits) - 1)).astype(np.int32)
    offsets = np.zeros((1 << bits) + 1, np.int32)
    for row in range(dim):
        for other in range(row):
            offsets[signature[row] ^ signature[other]] += 1
    total = 0
    peak = 0
    for key in range(len(offsets)):
        peak = max(peak, offsets[key])
        total += offsets[key]
        offsets[key] = total
    large = np.empty(total, np.int32)
    small = np.empty(total, np.int32)
    for row in range(dim - 1, -1, -1):
        for other in range(row):
            key = signature[row] ^ signature[other]
            offsets[key] -= 1
            pos = offsets[key]
            large[pos], small[pos] = row, other
    best = upper
    first = second = -1
    table = np.empty((peak, width), np.uint64)
    keys = np.empty(peak, np.uint64)
    for key in range(len(offsets) - 1):
        start, stop = offsets[key], offsets[key + 1]
        for loc in range(stop - start):
            pos = start + loc
            row, other = large[pos], small[pos]
            keys[loc] = labels[row] ^ labels[other]
            for idx in range(width):
                table[loc, idx] = basis[row, idx] ^ basis[other, idx]
            for prev in range(loc):
                if large[start + prev] >= other:
                    break
                work -= 1
                weight = 3 if free[small[start + prev]] < 0 else 4
                if width == 4:
                    for idx in range(4):
                        weight += popcount(table[loc, idx] ^ table[prev, idx])
                elif width == 5:
                    for idx in range(5):
                        weight += popcount(table[loc, idx] ^ table[prev, idx])
                else:
                    for idx in range(width):
                        weight += popcount(table[loc, idx] ^ table[prev, idx])
                if weight < best and keys[prev] != keys[loc]:
                    first, second, best = pos, start + prev, weight
            if work < 0:
                break
        if work < 0:
            break
    if first < 0:
        return np.empty(0, np.int32)
    answer = np.empty(best, np.int32)
    top, high = large[first], small[first]
    low, last = large[second], small[second]
    answer[0], answer[1] = free[top], free[high]
    answer[2] = free[low]
    count = 3
    if free[last] >= 0:
        answer[3] = free[last]
        count = 4
    for col in range(len(pivots)):
        idx = col >> 6
        if (basis[top, idx] ^ basis[high, idx] ^ basis[low, idx] ^ basis[last, idx]) & bit(col):
            answer[count] = pivots[col]
            count += 1
    return answer


def eligible(run):
    return (
        run.dual is not None
        and len(np.unique(run.degrees[0])) == 2
        and (run.size - run.fac[1][2]) ** 2 <= 250000
        and run.fac[1][2] >= 64
    )


def search(run, bits):
    order = np.argsort(run.degrees[0] + run.rng.random(run.size)).astype(np.int32)
    state = forward(run.adj[0][0], run.fac[1][3], order)
    run.submit(0, join(state, bits, int(run.upper), 5000000))


@register_jitable(cache=True, no_cfunc_wrapper=True)
def representative(parent, index):
    while parent[index] != index:
        parent[index] = parent[parent[index]]
        index = parent[index]
    return index


@njit(cache=True, no_cfunc_wrapper=True)
def pairs(gens):
    size = gens.shape[1]
    count = size * (size - 1) // 2
    parent = np.arange(count, dtype=np.int32)
    for gen in gens:
        for top in range(size):
            for low in range(top):
                large = max(gen[top], gen[low])
                small = min(gen[top], gen[low])
                root = representative(parent, top * (top - 1) // 2 + low)
                other = representative(parent, large * (large - 1) // 2 + small)
                if root != other:
                    parent[root] = other
    result = np.empty((count, 2), np.int64)
    used = 0
    for top in range(size):
        for low in range(top):
            slot = top * (top - 1) // 2 + low
            if parent[slot] == slot:
                result[used, 0], result[used, 1] = top, low
                used += 1
    return result[:used]


@njit(cache=True, no_cfunc_wrapper=True)
def coverage(rows, cols, sources):
    fields = np.empty((len(cols), len(cols)))
    seed = np.zeros(1, np.int64)
    for col in range(len(cols)):
        seed[0] = col
        fields[col] = diffuse(rows, cols, seed, 5, 0)
    score = np.empty(len(sources))
    for idx in range(len(sources)):
        left, right = sources[idx, 0], sources[idx, 1]
        floor = np.inf
        for col in range(len(cols)):
            floor = min(floor, fields[left, col] + fields[right, col])
        score[idx] = floor
    return score


def attempt(rows, cols, tags, source, upper, bits, depth):
    field = diffuse(rows, cols, source, depth, 0)
    order = np.argsort(field, kind="stable").astype(np.int32)
    basis, labels, free, pivots = forward(rows, tags, order)
    table = np.zeros((len(free) + 1, basis.shape[1]), np.uint64)
    table[1:] = basis
    labels = np.concatenate((np.zeros(1, np.uint64), labels))
    free = np.concatenate((np.full(1, -1, np.int32), free))
    return join((table, labels, free, pivots), bits, upper, 1500000)


class Stream:
    def __init__(self, run):
        self.run = run
        self.rows, self.cols, self.chosen, self.tags = run.patch
        self.sources = pairs(run.component_group)
        run.rng.shuffle(self.sources)
        self.cursor = 0
        self.spent = 0.0
        order = np.arange(len(self.chosen), dtype=np.int32)
        _, labels, free, pivots = forward(self.rows, self.tags, order)
        if not np.any(labels) or len(free) ** 2 > 90000 or len(pivots) < 32:
            self.sources = self.sources[:0]
        elif (
            len(self.chosen) ** 2 <= 1000000
            and self.rows.size * len(self.chosen) < 4000000
            and len(self.sources) * len(self.chosen) <= 4000000
        ):
            score = coverage(self.rows, self.cols, self.sources)
            self.sources = self.sources[np.argsort(-score, kind="stable")]

    def advance(self, deadline):
        run = self.run
        start = run.ctx.elapsed()
        while self.cursor < len(self.sources) and run.ctx.elapsed() < deadline:
            seeds = self.sources[self.cursor]
            self.cursor += 1
            answer = attempt(self.rows, self.cols, self.tags, seeds, int(run.upper), -12, 5)
            if len(answer):
                run.submit(0, self.chosen[answer].astype(np.int32))
        self.spent += run.ctx.elapsed() - start
        return self.cursor < len(self.sources) and self.spent < 3.5
