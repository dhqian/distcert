"""Certificate header of class_split.

header writes a layout-5 header with the logical class rows and the class terms of the library. For codes with
rows of weight six and qubits of degree three, assemble also builds rings, the lightest sums of a check with one
further check through each of five of its qubits. They are declared as class terms of an extra first class whose
class row is the first row of H. No logical operator lies in that class, so a trivial projection term closes its
subtree (CLOSE_PROJ), and in every other class context the rings act as extra checks.
"""

import numpy as np
from numba import njit
from .allocation import emit
from .linear import count as popcount, firstbit


@njit(cache=True, no_cfunc_wrapper=True)
def assemble(rows, cols, count):
    total = rows.size * count
    width = 26
    supports = np.empty((total, width + 1), np.int32)
    positions = np.zeros(len(cols), np.uint64)
    sources = np.empty(51, np.int32)
    choices = np.empty((5, 2), np.uint64)
    scores = np.empty(32, np.int64)
    masks = np.empty(32, np.uint64)
    for row in range(len(rows)):
        for omit in range(6):
            sources[0] = rows[row, omit]
            positions[sources[0]] = 1
            length = 1
            slot = 0
            for point in range(6):
                if point == omit:
                    continue
                pivot = rows[row, point]
                pick = 0
                for neighbor in cols[pivot]:
                    if neighbor == row:
                        continue
                    mask = np.uint64(0)
                    for col in rows[neighbor]:
                        if col != pivot:
                            if not positions[col]:
                                sources[length] = col
                                positions[col] = np.uint64(1) << np.uint64(length)
                                length += 1
                            mask ^= positions[col]
                    choices[slot, pick] = mask
                    pick += 1
                slot += 1
            for index in range(32):
                pattern = (index // 2) ^ (31 * (index & 1))
                mask = np.uint64(1)
                for slot in range(5):
                    mask ^= choices[slot, pattern & 1]
                    pattern >>= 1
                masks[index] = mask
                scores[index] = popcount(mask) * 32 + index
            for index in range(count):
                number = (6 * row + omit) * count + index
                best = scores.min()
                mask = masks[best & 31]
                scores[best & 31] = 1024
                supports[number, 0] = best >> 5
                offset = 1
                while mask:
                    supports[number, offset] = sources[firstbit(mask)]
                    mask &= mask - np.uint64(1)
                    offset += 1
            for index in range(length):
                positions[sources[index]] = 0
    return supports


@njit(cache=True, no_cfunc_wrapper=True)
def encode_shell(supports):
    data = np.empty(supports.size * 5, np.uint8)
    pos = 0
    for support in supports:
        data[pos] = 1
        pos += 1
        for offset in range(support[0] + 1):
            pos = emit(data, pos, support[offset])
    return data[:pos]


def prepare(geometry, remaining, copies):
    rows, cols = geometry[:2]
    count = min(copies, remaining // (26 * len(rows[1]))) if len(rows[1]) else 0
    if count < 1 or not np.all(np.diff(rows[0]) == 6) or not np.all(np.diff(cols[0]) == 3):
        return np.empty((0, 27), np.int32)
    return assemble(rows[1].reshape(-1, 6), cols[1].reshape(-1, 3), count)


def varint(number):
    number = int(number)
    result = bytearray()
    while number >= 128:
        result.append(128 | (number & 127))
        number >>= 7
    result.append(number)
    return bytes(result)


def encoded(values):
    return b"".join(map(varint, values))


def record(values):
    return varint(len(values)) + encoded(values)


@njit(cache=True, no_cfunc_wrapper=True)
def encode_terms(groups, ptr, ids, shift):
    buf = np.empty(5 * (len(ids) + 2 * len(ptr)), np.uint8)
    pos = 0
    for label in range(1, len(groups)):
        for term in range(groups[label - 1], groups[label]):
            pos = emit(buf, pos, label + shift)
            pos = emit(buf, pos, ptr[term + 1] - ptr[term])
            for idx in range(ptr[term], ptr[term + 1]):
                pos = emit(buf, pos, ids[idx])
    return buf[:pos]


def header(matrix, order, generators, library, extras, classes, shells):
    rows, size = matrix.shape
    data = bytearray(encoded((size, rows, 1)) + encoded(order))
    data += varint(len(extras))
    for extra in extras:
        data += record(extra)
    data += varint(len(generators))
    for gen in generators:
        data += encoded(gen)
    data += b"\0\0"
    shift = int(len(shells) > 0)
    data += varint(len(library) + shift)
    if shift:
        group = record(np.flatnonzero(matrix[0]))
        data += group
    for entries in library:
        data += record(entries.first())
    data += varint(sum(map(len, library)) + len(shells))
    if library:
        data += encode_terms(*classes[1:4], shift).tobytes()
    if shift:
        data += encode_shell(shells).tobytes()
        data += b"\1\1" + group + encoded((1, 1, 0, 1, 0, 1, size, 1, 0))
    else:
        data += b"\0\0"
    return b"FDLB\x05" + len(data).to_bytes(4, "little") + data
