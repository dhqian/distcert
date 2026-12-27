"""Pools of light logical operators for the class terms of the two_logical search.

Sampler holds the Tanner graph of one matrix and a random class hash of its qubits. catalog computes kernel bases
under column orders from heat diffusion on the Tanner graph (diffuse); harvest keeps light kernel vectors and sums of
two of them whose random class hash is nonzero, and lightens them by adding rows of the other matrix. catalog then
closes the vectors under the symmetry group, groups them by logical class (signatures), and keeps a balanced pool of
at most 2496 vectors for every class with at least 64 of them.
"""

import numpy as np
from numba import njit
from ..binary import low, one, pop
from .geometry import words, adjacent


@njit(cache=True, no_cfunc_wrapper=True)
def nullspace(rows, order):
    size = len(order)
    width = (size + 63) // 64
    pivot = np.full(size, -1, np.int32)
    eq = np.zeros((len(rows), width), np.uint64)
    inverse = np.empty_like(order)
    for idx, bit in enumerate(order):
        inverse[bit] = idx
    for rid in range(len(rows)):
        for bit in rows[rid]:
            if bit < 0:
                break
            pos = inverse[bit]
            eq[rid, pos >> 6] |= one << (pos & 63)
        for part in range(width):
            lead = -1
            while eq[rid, part]:
                lead = part * 64 + low(eq[rid, part])
                other = pivot[lead]
                if other < 0:
                    pivot[lead] = rid
                    break
                for slot in range(part, width):
                    eq[rid, slot] ^= eq[other, slot]
                lead = -1
            if lead >= 0:
                break
    count = np.sum(pivot < 0)
    values = np.zeros((size, (count + 63) // 64), np.uint64)
    used = 0
    for idx in range(size - 1, -1, -1):
        rid = pivot[idx]
        if rid < 0:
            values[idx, used >> 6] = one << (used & 63)
            used += 1
            continue
        eq[rid, idx >> 6] ^= one << (idx & 63)
        for part in range(idx >> 6, width):
            hits = eq[rid, part]
            while hits:
                peer = part * 64 + low(hits)
                for slot in range(values.shape[1]):
                    values[idx, slot] ^= values[peer, slot]
                hits &= hits - one
    result = np.zeros((count, width), np.uint64)
    for idx, bit in enumerate(order):
        for part in range(values.shape[1]):
            bits = values[idx, part]
            while bits:
                row = count - 1 - (part * 64 + low(bits))
                result[row, bit >> 6] |= one << (bit & 63)
                bits &= bits - one
    return result


@njit(cache=True, no_cfunc_wrapper=True)
def diffuse(rows, seed, perturb, rounds, visits):
    hot = np.zeros(len(perturb))
    hot[seed] = 1.0
    for step in range(rounds):
        nxt = np.zeros_like(hot)
        for row in rows:
            value = 0.0
            for bit in row:
                if bit < 0:
                    break
                value += hot[bit]
            if value:
                for bit in row:
                    if bit < 0:
                        break
                    nxt[bit] += value
        hot = nxt
    visits += hot / (1e-10 + hot.sum())
    return np.argsort(-hot * perturb).astype(np.int32)


def kernel(rows, size):
    packed = nullspace(rows, np.arange(size, dtype=np.int32))
    return np.ascontiguousarray(np.unpackbits(packed.view(np.uint8), axis=1, bitorder="little")[:, :size])


class Sampler:
    def __init__(self, original, full, rng):
        self.size = original.shape[1]
        self.rows = adjacent(original)
        self.graph = adjacent(full)
        self.stab = words(full)
        self.kernel = kernel(self.rows, self.size)
        codes = rng.bit_generator.random_raw(len(self.kernel))
        self.labels = np.bitwise_xor.reduce(self.kernel * codes[:, None], axis=0)
        self.even = not np.any(self.kernel.sum(1) % 2)
        self.visits = np.zeros(self.size)


@njit(cache=True, no_cfunc_wrapper=True)
def classify(packed, columns):
    tags = np.zeros((len(packed), columns.shape[1]), np.uint64)
    for idx in range(len(packed)):
        for part in range(packed.shape[1]):
            bits = packed[idx, part]
            while bits:
                col = 64 * part + low(bits)
                for slot in range(columns.shape[1]):
                    tags[idx, slot] ^= columns[col, slot]
                bits &= bits - one
    return tags


def signatures(vectors, basis):
    return classify(words(vectors), words(basis.T)).view(np.uint8)


@njit(inline="always")
def distance(left, right, width):
    score = 0
    if width == 4:
        for word in range(4):
            score += pop(left[word] ^ right[word])
    else:
        for word in range(width):
            score += pop(left[word] ^ right[word])
    return score


@njit(cache=True, no_cfunc_wrapper=True)
def harvest(basis, labels, stab, limit):
    count, width = basis.shape
    tags = np.zeros(count, np.uint64)
    for idx in range(count):
        for part in range(width):
            word = basis[idx, part]
            while word:
                tags[idx] ^= labels[part * 64 + low(word)]
                word &= word - one
    out = np.zeros((limit, width), np.uint64)
    zero = np.zeros(width, np.uint64)
    costs = np.full(limit, 42, np.int32)
    worst = 0
    for idx in range(count):
        for peer in range(-1, idx):
            if tags[idx] == (tags[peer] if peer >= 0 else np.uint64(0)):
                continue
            score = distance(basis[idx], basis[peer] if peer >= 0 else zero, width)
            if score < costs[worst]:
                for word in range(width):
                    out[worst, word] = basis[idx, word]
                    if peer >= 0:
                        out[worst, word] ^= basis[peer, word]
                costs[worst] = score
                worst = np.argmax(costs)
    for idx in range(limit):
        if costs[idx] == 42:
            continue
        changed = True
        while changed:
            changed = False
            for row in stab:
                score = distance(out[idx], row, width)
                if score < costs[idx]:
                    costs[idx] = score
                    changed = True
                    for part in range(width):
                        out[idx, part] ^= row[part]
    return out


@njit(cache=True, no_cfunc_wrapper=True)
def balance(order, ptr, bits, limit, exponent):
    price = np.ones(1 + bits.max())
    load = np.zeros(len(price))
    chosen = np.empty(limit, np.int32)
    for step in range(limit):
        value = 1.0e40
        best = step
        for pos in range(step, min(len(order), step + 600)):
            rid = order[pos]
            total = 0.0
            for slot in range(ptr[rid], ptr[rid + 1]):
                total += price[bits[slot]]
            if total < value:
                value = total
                best = pos
        rid = order[best]
        chosen[step] = rid
        order[best] = order[step]
        for slot in range(ptr[rid], ptr[rid + 1]):
            load[bits[slot]] += 1
        for col in range(len(price)):
            price[col] = (1 + load[col] / (5.0 + 0.1 * step)) ** exponent
    return chosen


def catalog(opp, core, gens, rng, count, exponent, cap=2496):
    size = opp.size
    maps = [np.arange(size, dtype=np.int32)]
    for perm in maps:
        for generator in gens:
            action = perm[generator]
            if not any(np.array_equal(action, seen) for seen in maps):
                if len(maps) == 32:
                    return []
                maps.append(action)
    raw = []
    for step in range(count):
        graph = opp if step % 2 == 0 else core
        perturb = 1 + 0.25 * rng.random(size)
        seed = int(graph.visits.argmin()) if step % 4 < 2 else int(rng.integers(size))
        order = diffuse(graph.graph, seed, perturb, 3 + step % 3, graph.visits)
        if step % 7 == 6:
            rng.shuffle(order)
        raw.append(harvest(nullspace(opp.rows, order), core.labels, core.stab, 16))
    packed = np.unique(np.vstack(raw), axis=0)
    base = np.unpackbits(packed.view(np.uint8), axis=1, bitorder="little")[:, :size]
    weight = base.sum(1)
    good = np.flatnonzero(weight > 0)
    if not len(good):
        return []
    base = base[good[np.argsort(weight[good])[: max(500, 32000 // len(maps))]]]
    vectors = np.vstack([base[:, perm] for perm in maps])
    packed = np.unique(np.packbits(vectors, axis=1), axis=0)
    vectors = np.unpackbits(packed, axis=1)[:, :size].copy()
    keys = signatures(vectors, core.kernel)
    sets = []
    for key in np.unique(keys, axis=0):
        if not key.any():
            continue
        group = vectors[np.all(keys == key, axis=1)]
        if len(group) < 64:
            continue
        lengths = group.sum(1, dtype=np.int64)
        order = np.argsort(lengths)
        if exponent:
            order = balance(order, np.r_[0, lengths.cumsum()], np.nonzero(group)[1], min(len(order), cap), exponent)
        sets.append(group[order[:cap]])
    return sorted(sets, key=lambda arr: (arr.sum(1).mean(), -len(arr)))


def library(left, right, mat, stab, gens, rng, count, exponent):
    return catalog(Sampler(left, stab[0], rng), Sampler(right, mat[0], rng), gens, rng, count, exponent)
