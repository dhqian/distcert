"""Extra checks and header of the wide search. linear() tests that two rows share at most one qubit; stars() builds the
three pair sums at every qubit and, for every row, star checks that add one other row through each of its qubits (one
qubit may be skipped), with their bit masks; header() writes the layout-5 header."""

import numpy as np
from numba import njit
from .blocks import LANES


@njit(cache=True, inline="always")
def put(buffer, offset, number):
    while number >= 128:
        buffer[offset] = number | 128
        number >>= 7
        offset += 1
    buffer[offset] = number
    return offset + 1


@njit(cache=True)
def serialize(buffer, checks, order, sums, perms):
    offset = put(buffer, 0, len(order))
    offset = put(buffer, offset, checks)
    offset = put(buffer, offset, 1)
    for bit in order:
        offset = put(buffer, offset, bit)
    offset = put(buffer, offset, len(sums))
    for values in sums:
        offset = put(buffer, offset, values[0])
        for pos in range(1, values[0] + 1):
            offset = put(buffer, offset, values[pos])
    offset = put(buffer, offset, len(perms))
    for perm in perms:
        for bit in perm:
            offset = put(buffer, offset, bit)
    for pos in range(6):
        offset = put(buffer, offset, 0)
    return offset


def header(count, order, sums, perms):
    buffer = np.empty(64 + 5 * (len(order) + sums.size + perms.size), np.uint8)
    used = serialize(buffer, count, order, sums, perms)
    return b"FDLB\x05" + used.to_bytes(4, "little") + buffer[:used].tobytes()


@njit(cache=True)
def linear(rows, cols):
    stamps = np.full(len(rows), -1, np.int32)
    for center in range(len(rows)):
        for bit in rows[center]:
            for neighbor in cols[bit]:
                if neighbor != center:
                    if stamps[neighbor] == center:
                        return False
                    stamps[neighbor] = center
    return True


@njit(cache=True)
def stars(rows, cols, count, gaps, seed, heat, paired):
    height, width = rows.shape
    words = ((len(cols) + 64 * LANES - 1) // (64 * LANES)) * LANES
    pair_count = 3 * len(cols)
    sums = np.empty((pair_count + count * height, width + 2), np.int32)
    masks = np.zeros((height * (count + 1), words), np.uint64)
    source = np.zeros((height, 2 * width), np.int32)
    use = np.zeros_like(source)
    assigned = np.zeros((height, width), np.int32)
    prices = np.zeros(len(sums), np.int32)
    for bit in range(len(cols)):
        for first in range(2):
            for second in range(first + 1, 3):
                index = 3 * bit + first + second - 1
                sums[index, 0] = 2
                sums[index, 1] = cols[bit, first]
                sums[index, 2] = cols[bit, second]
    positions = np.empty(width, np.int32)
    choices = np.empty(width, np.int32)
    for center in range(height):
        for pos in range(width):
            bit = rows[center, pos]
            masks[center, bit >> 6] |= np.uint64(1) << np.uint64(bit & 63)
            index = 2 * pos
            for other in cols[bit]:
                if other != center:
                    source[center, index] = other
                    index += 1
            positions[pos] = pos
        total = 0
        if paired:
            for pos in range(width):
                total += heat[center, pos]
            for pos in range(width):
                bit = rows[center, pos]
                for slot in range(3):
                    if cols[bit, 2 - slot] != center:
                        prices[3 * bit + slot] += total
        for pos in range(width - 1, 0, -1):
            seed = (seed * 1103515245 + 12345) & 0x7FFFFFFF
            dest = (seed >> 12) % (pos + 1)
            positions[pos], positions[dest] = positions[dest], positions[pos]
        if paired:
            for pos in range(1, width):
                current = positions[pos]
                slot = pos
                while slot > 0 and heat[center, positions[slot - 1]] < heat[center, current]:
                    positions[slot] = positions[slot - 1]
                    slot -= 1
                positions[slot] = current
        for form in range(count):
            index = center * count + form
            label = pair_count + index
            sums[label, 1] = center
            masks[height + index, :] = masks[center, :]
            used = 1
            for pos in range(width):
                if form % 2 == 0:
                    seed = (seed * 1103515245 + 12345) & 0x7FFFFFFF
                    choices[pos] = seed >> 30
                gap_index = form // 2 if form < paired * 2 else form - paired
                if form < gaps and positions[gap_index % width] == pos:
                    prices[label] = 3 * total + 12 * heat[center, pos]
                    assigned[center, pos] += 1
                    continue
                slot = 2 * pos + (choices[pos] ^ (form & 1))
                other = source[center, slot]
                use[center, slot] |= 1 << form
                used += 1
                sums[label, used] = other
                for bit in rows[other]:
                    masks[height + index, bit >> 6] ^= np.uint64(1) << np.uint64(bit & 63)
            sums[label, 0] = used
    wire = np.arange(height + len(sums), dtype=np.int32)
    if paired:
        order = np.argsort(-prices)
        for rank in range(len(order)):
            wire[height + order[rank]] = height + rank
        sums = sums[order]
    return sums, (masks, source, use, wire, assigned)


def empty():
    return np.empty((0, 1), np.int32), (
        np.empty((0, 1), np.uint64),
        np.empty((0, 1), np.int32),
        np.empty((0, 1), np.int32),
        np.empty(0, np.int32),
        np.empty((0, 1), np.int32),
    )
