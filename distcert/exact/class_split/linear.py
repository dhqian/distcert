"""GF(2) linear algebra and witness sampling for class_split.

Space holds a check matrix with a basis of its kernel and random class hashes of the qubits; the hash of a vector,
taken with respect to the other matrix, is nonzero (with high probability) exactly when the vector is not in the row
space of that matrix. multiple and light eliminate the columns in a given order and return light kernel vectors with
a nonzero hash, and shorten lightens a vector by adding rows that overlap it in more than half of their qubits.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit


def sparse(matrix):
    rows, cols = matrix.nonzero()
    starts = np.empty(len(matrix) + 1, np.int64)
    starts[0] = 0
    starts[1:] = np.bincount(rows, minlength=len(matrix)).cumsum()
    return starts, np.ascontiguousarray(cols)


@njit(inline="always", cache=True)
def count(word):
    word -= (word >> np.uint64(1)) & np.uint64(0x5555555555555555)
    word = (word & np.uint64(0x3333333333333333)) + ((word >> np.uint64(2)) & np.uint64(0x3333333333333333))
    return np.int64(
        (((word + (word >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)) * np.uint64(0x0101010101010101))
        >> np.uint64(56)
    )


@njit(inline="always", cache=True)
def firstbit(word):
    return count((word & -word) - np.uint64(1))


@register_jitable(cache=True, no_cfunc_wrapper=True)
def echelon(csr, order, size):
    ptr, ids = csr
    width = (len(order) + 63) // 64
    position = np.full(size, -1, np.int64)
    pivot = np.full(len(order), -1, np.int64)
    for idx, col in enumerate(order):
        position[col] = idx
    packed = np.zeros((len(ptr) - 1, width), np.uint64)
    for row in range(len(ptr) - 1):
        low = width
        for idx in range(ptr[row], ptr[row + 1]):
            col = position[ids[idx]]
            if col >= 0:
                low = min(low, col >> 6)
                packed[row, col >> 6] |= np.uint64(1) << np.uint64(col & 63)
        while low < width:
            word = packed[row, low]
            if word == 0:
                low += 1
                continue
            col = (low << 6) + firstbit(word)
            prior = pivot[col]
            if prior < 0:
                pivot[col] = row
                break
            for chunk in range(low, width):
                packed[row, chunk] ^= packed[prior, chunk]
    return packed, pivot


@njit(cache=True, no_cfunc_wrapper=True)
def kernel(csr, size):
    packed, pivot = echelon(csr, np.arange(size), size)
    dim = np.sum(pivot < 0)
    width = (dim + 63) >> 6
    coords = np.zeros((size, width), np.uint64)
    rank = 0
    for col in range(size - 1, -1, -1):
        row = pivot[col]
        if row < 0:
            coords[col, rank >> 6] = np.uint64(1) << np.uint64(rank & 63)
            rank += 1
            continue
        packed[row, col >> 6] ^= np.uint64(1) << np.uint64(col & 63)
        for idx in range(col >> 6, packed.shape[1]):
            word = packed[row, idx]
            while word:
                other = 64 * idx + firstbit(word)
                for chunk in range(width):
                    coords[col, chunk] ^= coords[other, chunk]
                word &= word - np.uint64(1)
    return coords, dim


@njit(cache=True, no_cfunc_wrapper=True)
def labels(coords, seed):
    tags = np.zeros(len(coords), np.uint64)
    for col in range(len(coords)):
        for idx in range(coords.shape[1]):
            word = coords[col, idx]
            while word:
                tags[col] ^= seed[64 * idx + firstbit(word)]
                word &= word - np.uint64(1)
    return tags


@register_jitable(cache=True, no_cfunc_wrapper=True)
def circuits(csr, order, tags, limit):
    packed, pivot = echelon(csr, order, len(tags))
    rank = np.sum(pivot >= 0)
    length = min(len(order) - rank, limit)
    width = (rank + 63) >> 6
    combos = np.zeros((len(order), width), np.uint64)
    parity = tags[order]
    basis = np.empty(rank, np.int64)
    free = np.empty(length, np.int64)
    left = 0
    right = 0
    for col in range(len(order)):
        row = pivot[col]
        if row < 0:
            if left < length:
                free[left] = col
                left += 1
            continue
        basis[right] = order[col]
        combos[col, right >> 6] |= np.uint64(1) << np.uint64(right & 63)
        right += 1
        packed[row, col >> 6] ^= np.uint64(1) << np.uint64(col & 63)
        for idx in range(col >> 6, packed.shape[1]):
            word = packed[row, idx]
            while word:
                other = 64 * idx + firstbit(word)
                parity[other] ^= parity[col]
                for chunk in range((right + 63) >> 6):
                    combos[other, chunk] ^= combos[col, chunk]
                word &= word - np.uint64(1)
    return basis, order[free], combos[free], parity[free]


@register_jitable(cache=True, no_cfunc_wrapper=True)
def remember(scores, ids, fields, weight, tag, first, second):
    if not tag or weight >= scores[-1]:
        return
    pos = len(scores) - 1
    for idx in range(len(scores)):
        if fields[idx] == tag:
            if weight >= scores[idx]:
                return
            pos = idx
            break
    while pos and weight < scores[pos - 1]:
        fields[pos] = fields[pos - 1]
        scores[pos] = scores[pos - 1]
        ids[pos, 0] = ids[pos - 1, 0]
        ids[pos, 1] = ids[pos - 1, 1]
        pos -= 1
    fields[pos] = tag
    scores[pos] = weight
    ids[pos, 0] = first
    ids[pos, 1] = second


@njit(cache=True, no_cfunc_wrapper=True)
def multiple(csr, order, tags, limit, count_best):
    basis, free, rows, parity = circuits(csr, order, tags, limit)
    scores = np.full(count_best, len(tags) + 1, np.int64)
    ids = np.empty((count_best, 2), np.int64)
    fields = np.zeros(count_best, np.uint64)
    for idx in range(len(free)):
        if parity[idx] != 0:
            weight = 1
            for chunk in range(rows.shape[1]):
                weight += count(rows[idx, chunk])
            remember(scores, ids, fields, weight, parity[idx], idx, -1)
    table = np.ascontiguousarray(rows.T)
    weights = np.empty(len(free), np.int64)
    for idx in range(1, len(free)):
        weights[:idx] = 2
        for chunk in range(rows.shape[1]):
            word = rows[idx, chunk]
            for before in range(idx):
                weights[before] += count(word ^ table[chunk, before])
        for before in range(idx):
            if weights[before] < scores[-1] and parity[idx] != parity[before]:
                remember(scores, ids, fields, weights[before], parity[idx] ^ parity[before], before, idx)
    results = []
    for rank in range(count_best):
        if not fields[rank]:
            break
        lhs, rhs = ids[rank]
        support = np.empty(scores[rank], np.int64)
        support[0] = free[lhs]
        pos = 1
        if rhs != -1:
            support[1] = free[rhs]
            pos = 2
        for chunk in range(rows.shape[1]):
            word = rows[lhs, chunk]
            if rhs != -1:
                word ^= rows[rhs, chunk]
            while word:
                support[pos] = basis[64 * chunk + firstbit(word)]
                pos += 1
                word &= word - np.uint64(1)
        results.append(support)
    return results


def light(csr, order, tags, limit):
    results = multiple(csr, order, tags, limit, 1)
    return results[0] if results else np.empty(0, np.int64)


@njit(cache=True, no_cfunc_wrapper=True)
def spread(csr, degrees, heat, rounds):
    ptr, ids = csr
    for step in range(rounds):
        result = np.zeros(len(heat))
        for row in range(len(ptr) - 1):
            avg = 0.0
            for idx in range(ptr[row], ptr[row + 1]):
                avg += heat[ids[idx]]
            avg /= max(1, ptr[row + 1] - ptr[row])
            for idx in range(ptr[row], ptr[row + 1]):
                result[ids[idx]] += avg
        heat = result / degrees
    return heat


@njit(cache=True, no_cfunc_wrapper=True)
def shorten(csr, support, size):
    ptr, ids = csr
    active = np.zeros(size, np.uint8)
    active[support] = 1
    modified = True
    while modified:
        modified = False
        for row in range(len(ptr) - 1):
            overlap = 0
            for idx in range(ptr[row], ptr[row + 1]):
                overlap += active[ids[idx]]
            if 2 * overlap > ptr[row + 1] - ptr[row]:
                modified = True
                for idx in range(ptr[row], ptr[row + 1]):
                    active[ids[idx]] ^= 1
    return np.flatnonzero(active)


class Space:
    def __init__(self, matrix, rng):
        self.matrix = matrix
        self.csr = sparse(matrix)
        self.size = matrix.shape[1]
        self.degree = np.maximum(1, matrix.sum(axis=0)).astype(np.float64)
        self.coords, self.dim = kernel(self.csr, self.size)
        self.even = not np.bitwise_xor.reduce(self.coords, axis=0).any()
        self.tags = labels(self.coords, rng.bit_generator.random_raw(self.dim))
        self.rng = rng

    def order(self, seeds, rounds, cold):
        heat = np.zeros(self.size)
        heat[seeds] = 1.0
        heat = spread(self.csr, self.degree, heat, rounds)
        noise = self.rng.random(self.size)
        return np.lexsort((noise, heat if cold else -heat))

    def find(self, other, order, limit=2048):
        result = light(self.csr, order, other.tags, limit)
        if len(result):
            return shorten(other.csr, result, self.size)
        return result
