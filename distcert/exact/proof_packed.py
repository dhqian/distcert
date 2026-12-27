"""Helpers of block_proof: extra checks, bit-packed rows, and orbit branching at inner nodes.

short_pairs proposes extra checks that are sums of two rows. The packed functions are the 64-bit-word variants of the
choices made by block_proof.advance, and orbit_prefix with OrbitFrames computes the orbits of the free qubits under the
generators that preserve the current node.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit
from .binary import popcount, support, trailing


@njit(cache=True, no_cfunc_wrapper=True)
def short_window(words, lengths, window):
    count, width = words.shape
    neighbors = np.empty((count * min(count, window), 3), np.int32)
    cursor = 0
    for index in range(count):
        for other in range(max(0, index - window), index):
            ceiling = max(lengths[index], lengths[other])
            weight = 0
            for word in range(width):
                weight += popcount(words[index, word] ^ words[other, word])
                if weight > ceiling:
                    break
            if weight <= ceiling:
                neighbors[cursor, 0] = index
                neighbors[cursor, 1] = other
                neighbors[cursor, 2] = weight
                cursor += 1
    return neighbors[:cursor]


def short_pairs(rows, size, rng, capacity):
    """Return up to capacity sums of two rows, each as (sum, (i, j)) with the indices i < j of the two input rows.

    A sum qualifies if it is no heavier than the heavier of its two rows and is not itself a row; lighter sums come
    first.
    """
    distinct = {}
    for idx, row in enumerate(rows):
        if row:
            distinct.setdefault(row, idx)
    count = len(distinct)
    if count < 2 or not capacity:
        return []
    data = list(distinct)
    ids = list(distinct.values())
    lengths = [row.bit_count() for row in data]
    candidates = {}
    if sum(lengths) <= 12 * count:
        supports = list(map(support, data))
        incidence = [[] for _ in range(size)]
        for idx, bits in enumerate(supports):
            for bit in bits:
                incidence[bit].append(idx)
        pairs = (
            (idx, other, (data[idx] ^ data[other]).bit_count())
            for idx, bits in enumerate(supports)
            for other in set().union(*(incidence[bit] for bit in bits))
            if other < idx
        )
    else:
        permutation = rng.permutation(count).tolist()
        data = [data[idx] for idx in permutation]
        ids = [ids[idx] for idx in permutation]
        lengths = [lengths[idx] for idx in permutation]
        window = max(8, min(count, 320_000 // count))
        stride = (size + 63) // 64 * 8
        words = np.frombuffer(b"".join(row.to_bytes(stride, "little") for row in data), np.uint64)
        pairs = short_window(words.reshape(count, -1), np.array(lengths, np.int32), window).tolist()
    for idx, other, weight in pairs:
        maximum = max(lengths[idx], lengths[other])
        if weight > maximum:
            continue
        pair = data[idx] ^ data[other]
        if pair not in distinct and pair not in candidates:
            candidates[pair] = ((weight, weight - maximum), tuple(sorted((ids[idx], ids[other]))))
    return [(row, source) for row, (_, source) in sorted(candidates.items(), key=lambda item: item[1][0])[:capacity]]


def warmup():
    short_pairs([(1 << 15) - 1, (1 << 16) - 2], 24, np.random.default_rng(0), 2)


@njit(cache=True, inline="always")
def bit_mask(bit):
    return np.uint64(1) << np.uint64(bit & 63)


@njit(cache=True, no_cfunc_wrapper=True)
def pack_checks(row_ptr, row_bits, width):
    packed = np.zeros((len(row_ptr) - 1, width), np.uint64)
    for row in range(len(packed)):
        for pos in range(row_ptr[row], row_ptr[row + 1]):
            bit = row_bits[pos]
            packed[row, bit >> 6] |= bit_mask(bit)
    return packed


@njit(cache=True, inline="always")
def set_free(mask, bit, available):
    if available:
        mask[bit >> 6] |= bit_mask(bit)
    else:
        mask[bit >> 6] &= ~bit_mask(bit)


@register_jitable(cache=True, no_cfunc_wrapper=True)
def tight_check(odd, odd_count, rows, union, marked_rows, clock, cutoff):
    best = -1
    for index in range(odd_count):
        row = odd[index]
        if marked_rows[row] == clock:
            continue
        overlap = 0
        for word in range(len(union)):
            overlap += popcount(rows[row, word] & union[word])
            if overlap >= cutoff:
                break
        if overlap < cutoff:
            best, cutoff = row, overlap
            if overlap == 0:
                break
    return best, cutoff


@register_jitable(cache=True, no_cfunc_wrapper=True)
def tight_pair(odd, odd_count, rows, free, union, marked_rows, clock, maximum, choices, candidates, trial):
    count = 0
    for index in range(odd_count):
        row = odd[index]
        if marked_rows[row] == clock:
            continue
        clashes = 0
        for word in range(len(union)):
            clashes += popcount(rows[row, word] & union[word])
            if clashes > maximum:
                break
        if clashes <= maximum:
            candidates[count] = row
            count += 1
            if count == len(candidates):
                break
    best_width, first, second = maximum + 1, -1, -1
    for index in range(1, count):
        row = candidates[index]
        for other in range(index):
            peer = candidates[other]
            width = 0
            for word in range(len(union)):
                left, right = rows[row, word], rows[peer, word]
                collisions = ((left | right) & union[word]) | (left & right & free[word])
                clashes = popcount(collisions)
                if width + clashes >= best_width:
                    width = best_width
                    break
                while collisions:
                    trial[width] = 64 * word + trailing(collisions)
                    collisions &= collisions - np.uint64(1)
                    width += 1
            if width < best_width:
                best_width, first, second = width, row, peer
                for pos in range(width):
                    choices[pos] = trial[pos]
                if width <= 1:
                    return width, first, second
    return best_width, first, second


@njit(cache=True, inline="always")
def find(parents, bit):
    while parents[bit] != bit:
        parents[bit] = parents[parents[bit]]
        bit = parents[bit]
    return bit


@register_jitable(cache=True, no_cfunc_wrapper=True)
def orbit_prefix(
    images, move_ptr, moves, free, included, pick, depth, row, width, parents, labels, members, generators, ptr, bits
):
    used = 0
    for index in range(len(images)):
        image = images[index]
        valid = True
        for pos in range(1, depth + 1):
            if not included[image[pick[pos]]]:
                valid = False
                break
        if not valid:
            continue
        moved_free = False
        for pos in range(move_ptr[index], move_ptr[index + 1]):
            bit = moves[pos]
            if free[bit] != free[image[bit]]:
                valid = False
                break
            moved_free |= free[bit]
        if valid and moved_free:
            generators[used] = index
            used += 1
    if used == 0:
        return 0, 0
    for bit in range(len(free)):
        parents[bit] = bit
        labels[bit] = -1
    selected = 0
    for slot in range(used):
        index = generators[slot]
        image = images[index]
        merged = False
        for pos in range(move_ptr[index], move_ptr[index + 1]):
            bit = moves[pos]
            if free[bit]:
                first, second = find(parents, bit), find(parents, image[bit])
                if first != second:
                    parents[second] = first
                    merged = True
        if merged:
            generators[selected] = index
            selected += 1
    count = 0
    for bit in range(len(free)):
        if free[bit]:
            root = find(parents, bit)
            parents[bit] = root
            if labels[root] < 0:
                labels[root] = count
                members[count] = 0
                count += 1
            members[labels[root]] += 1
    prefix = 0
    for bit in row:
        if free[bit]:
            prefix = max(prefix, labels[find(parents, bit)] + 1)
    if prefix >= width or 2 * prefix > width + 1:
        return 0, 0
    ptr[0] = 0
    for index in range(count):
        ptr[index + 1] = ptr[index] + members[index]
        members[index] = 0
    for bit in range(len(free)):
        if free[bit]:
            index = labels[parents[bit]]
            bits[ptr[index] + members[index]] = bit
            members[index] += 1
    return count, selected


class OrbitFrames:
    def __init__(self, images, max_depth, max_probes):
        images = np.asarray(images, dtype=np.int32)
        count, size = images.shape
        generators, moves = np.nonzero(images != np.arange(size, dtype=np.int32))
        move_ptr = np.concatenate(([0], np.cumsum(np.bincount(generators, minlength=count)))).astype(np.int32)
        self.max_probes = max_probes
        self.state = np.zeros(2, np.int32)
        self.data = (
            images,
            move_ptr,
            moves.astype(np.int32),
            self.state,
            np.zeros(max_depth + 1, np.int32),
            np.empty((max_depth + 1, size + 1), np.int32),
            np.empty((max_depth + 1, size), np.int32),
            *(np.empty(size, np.int32) for _ in range(3)),
            np.empty(count, np.int32),
        )

    def reset(self):
        self.state[0] = self.max_probes
        self.state[1] = 0
