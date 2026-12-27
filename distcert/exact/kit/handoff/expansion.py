"""Extra checks for deg3_w6: shells and pairs, with their supports as bit masks or overlap tables.

A shell is the sum of a check and, for five of its six qubits, one of the two other checks through that qubit;
generate() picks, for each check and each omitted qubit, cheap sums with light and mutually different supports.
A pair is the sum of two checks that share a qubit. mask_width() gives the number of 64-bit words of the packed
masks (one of WIDTHS, or 0 when n > 64 * WIDTHS[-1]).
"""

import numpy as np
from numba import njit


@njit(inline="always")
def popcount(value):
    value -= (value >> np.uint64(1)) & np.uint64(0x5555555555555555)
    value = (value & np.uint64(0x3333333333333333)) + ((value >> np.uint64(2)) & np.uint64(0x3333333333333333))
    value = (value + (value >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return int((value * np.uint64(0x0101010101010101)) >> np.uint64(56))


@njit(cache=True)
def generate(hrows, hcols, quota, style, radial, penalty):
    best = np.empty((quota.sum(), 6), np.int32)
    centers = np.empty_like(quota)
    seen = np.full(len(hcols), -1, np.int32)
    location = np.empty(len(hcols), np.uint64)
    neighbors = np.empty((6, 2), np.int32)
    masks = np.empty((6, 2), np.uint64)
    supports = np.empty(32, np.uint64)
    costs = np.empty(32, np.int32)
    slots = np.empty(5, np.int32)
    used = 0
    planes = np.empty(32, np.uint64)
    for base in range(len(hrows)):
        count = 0
        planes.fill(0)
        height = 0
        for slot in range(6):
            point = hrows[base, slot + 1]
            other = 0
            for index in range(1, 4):
                row = hcols[point, index]
                if row == base:
                    continue
                mask = np.uint64(0)
                for pos in range(1, 7):
                    bit = hrows[row, pos]
                    if bit == point:
                        continue
                    if seen[bit] != base:
                        seen[bit] = base
                        location[bit] = np.uint64(1) << np.uint64(count)
                        if len(radial):
                            value = int(radial[bit])
                            depth = 0
                            while value > 0:
                                if value & 1:
                                    planes[depth] |= location[bit]
                                depth += 1
                                value >>= 1
                            height = max(height, depth)
                        count += 1
                    mask |= location[bit]
                neighbors[slot, other] = row
                masks[slot, other] = mask
                other += 1
        for gap in range(6):
            centers[base, gap] = used
            avoid = masks[gap, 0] | masks[gap, 1]
            supports[0] = 0
            for index in range(5):
                slot = index + int(index >= gap)
                slots[index] = slot
                for code in range(1 << index):
                    supports[code + (1 << index)] = supports[code] ^ masks[slot, 1]
                    supports[code] ^= masks[slot, 0]
            for code in range(32):
                costs[code] = 2 * popcount(supports[code]) + penalty * popcount(supports[code] & avoid)
            for depth in range(height):
                if planes[depth]:
                    for code in range(32):
                        costs[code] += popcount(supports[code] & planes[depth]) << depth
            for pick in range(quota[base, gap]):
                leader = np.argmin(costs)
                best[used, 0] = base
                for index in range(5):
                    best[used, index + 1] = neighbors[slots[index], (leader >> index) & 1]
                if pick + 1 < quota[base, gap]:
                    for code in range(32):
                        shared = popcount(supports[code] & supports[leader])
                        if count == 60:
                            costs[code] += style * shared * shared // 25
                        else:
                            costs[code] += style * shared
                    costs[leader] = 1 << 24
                used += 1
    return best, centers, quota


@njit
def build_masks(hrows, hcols, bits, extra, centers, numbers):
    height, stride = hrows.shape
    width = stride - 1
    size = len(hcols)
    overlap = np.zeros((height * width, height), np.int64)
    supports = np.zeros((len(extra), width * width + 1), np.int32)
    marked = np.zeros(size, np.int32)
    for base in range(height):
        for gap in range(width):
            offset = base * width + gap
            for pick in range(numbers[base, gap]):
                code = centers[base, gap] + pick
                for part in range(width):
                    row = extra[code, part]
                    overlap[offset, row] |= 1 << (56 + pick)
                    for idx in range(1, width + 1):
                        marked[hrows[row, idx]] ^= 1
                length = 0
                for part in range(width):
                    row = extra[code, part]
                    for idx in range(1, width + 1):
                        bit = hrows[row, idx]
                        if marked[bit]:
                            marked[bit] = 0
                            length += 1
                            supports[code, length] = bit
                            for slot in range(hcols[bit, 0]):
                                overlap[offset, hcols[bit, slot + 1]] |= bits[bit, slot] << (pick * 8)
                supports[code, 0] = length
    return centers, numbers, overlap, supports


def empty_shells():
    stub = np.empty((0, 0), np.int32)
    return stub, stub, np.empty((0, 0), np.int64), stub, stub, stub


WIDTHS = (10, 12, 14, 21)


def mask_width(size):
    return next((limit for limit in WIDTHS if size <= 64 * limit), 0)


@njit
def vectorize(hrows, extra, pair_list, words):
    height = len(hrows)
    masks = np.zeros((height + len(extra) + len(pair_list), words), np.int64)
    for row in range(height):
        for slot in range(1, hrows[row, 0] + 1):
            point = hrows[row, slot]
            masks[row, point >> 6] |= 1 << (point & 63)
    for code in range(len(extra)):
        for part in extra[code]:
            for word in range(words):
                masks[height + code, word] ^= masks[part, word]
    for index in range(len(pair_list)):
        left, right = pair_list[index]
        for word in range(words):
            masks[height + len(extra) + index, word] = masks[left, word] ^ masks[right, word]
    return masks


def candidates(graph):
    hrows, hcols = graph[:2]
    quota = np.full((len(hrows), 6), 32, np.int32)
    refs, _, _ = generate(hrows, hcols, quota, 2, np.empty(0, np.int32), 5)
    masks = vectorize(hrows, refs, np.empty((0, 2), np.int32), mask_width(len(hcols)))
    return refs, masks[len(hrows) :]


def paired_shells(graph, weights, full_rows, ranking):
    hrows, hcols = graph[:2]
    height = len(hrows)
    ceiling = 24
    paircost = 6 * len(hcols)
    capacity = min(len(weights) * ceiling, (128 * full_rows - paircost) // 6)
    quality = ((1 + weights.sum(axis=1)) ** 0.6)[:, None] / np.arange(1, 1 + ceiling)
    order = np.argpartition(-quality.ravel(), capacity - 1)[:capacity]
    quota = np.bincount(order // ceiling, minlength=len(weights)).reshape(height, 6).astype(np.int32)
    centers = np.cumsum(quota).reshape(quota.shape).astype(np.int32) - quota
    ranking = (ranking[:, :, None] + np.arange(2)).reshape(-1, 32)
    picks = (ranking + np.arange(len(weights))[:, None] * 32)[np.arange(32) < quota.reshape(-1, 1)]
    refs = candidates(graph)[0][picks]
    pairs, pair_list = adjacent(hcols, height, height + len(refs))
    masks = vectorize(hrows, refs, pair_list, mask_width(len(hcols)))
    return (refs, pair_list), (centers, quota, masks, refs, pairs, np.zeros_like(quota))


@njit
def adjacent(hcols, height, offset):
    pairs = np.zeros((height, height), np.int32)
    source = np.empty((height * 64, 2), np.int32)
    count = 0
    for point in range(len(hcols)):
        for left in range(1, hcols[point, 0] + 1):
            row = hcols[point, left]
            for right in range(left + 1, hcols[point, 0] + 1):
                near = hcols[point, right]
                if pairs[row, near]:
                    pairs[row, near] = -1
                    pairs[near, row] = -1
                elif count < len(source):
                    pairs[row, near] = offset + count
                    pairs[near, row] = offset + count
                    source[count, 0] = row
                    source[count, 1] = near
                    count += 1
    return pairs, source[:count].copy()


def shells(graph, style=3, prior=None, power=0.4, full_rows=None, radial=None, cap=0, reserve=1):
    hrows, hcols, bits = graph[:3]
    width = hrows.shape[1] - 1
    quota = np.full((len(hrows), width), min(3, 128 // (width * width)), np.int32)
    if prior is not None:
        paircost = int((hcols[:, 0] * (hcols[:, 0] - 1)).sum())
        capacity = (128 * (full_rows or len(hrows)) - paircost) // width
        if capacity > quota.size:
            maximum = 8 if radial is not None else 6
            if cap:
                maximum = cap - reserve
            quality = (prior.reshape(-1, 1) + 1.0) ** power / np.arange(1, maximum + 1)
            take = min(quality.size, capacity - reserve * quota.size)
            threshold = np.partition(quality.ravel(), quality.size - take)[quality.size - take]
            keep = quality > threshold
            tied = np.flatnonzero(quality == threshold)
            keep.ravel()[tied[: take - np.count_nonzero(keep)]] = True
            quota[:] = reserve + keep.sum(axis=1).reshape(quota.shape)
    penalty = 5
    if radial is not None:
        penalty = 32 if mask_width(len(hcols)) == WIDTHS[-1] else 19
    if radial is None:
        radial = np.empty(0, np.int32)
    extra, centers, numbers = generate(hrows, hcols, quota, style, radial, penalty)
    height = len(hrows)
    pairs, pair_list = adjacent(hcols, height, height + len(extra))
    pool = extra, pair_list
    words = mask_width(len(hcols))
    if words:
        return pool, (centers, numbers, vectorize(hrows, extra, pair_list, words), extra, pairs, np.zeros_like(quota))
    table = build_masks(hrows, hcols, bits, extra, centers, numbers)
    return pool, (*table, pairs, np.zeros_like(quota))
