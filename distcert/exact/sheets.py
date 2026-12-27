"""Distance of codes whose qubits split into sheets.

A sheet is a connected component of the graph that joins two qubits sharing a check of one type but no check of the
other type, and every check of the first type must meet every sheet an even number of times. Sheets with the same
intersection parities with the sheets of the other type are disjoint representatives of one logical class. When every
class has at least d of them and the lightest sheet has weight d, prove submits that sheet and certifies d in both
sectors with SPLIT_CLASS and one CLOSE_PACK per class.
"""

import numpy as np
from numba import njit
from .kit.fiber_algebra import row_words, basis_owned, restricted_rank
from .kit.encoding import put


def compact(check, stab):
    limit = max(len(array) for matrix in (check, stab) for array in matrix[:4])
    dtype = np.uint16 if limit <= np.iinfo(np.uint16).max else np.uint32
    return tuple(tuple(array.astype(dtype) for array in matrix[:4]) for matrix in (check, stab))


@njit(cache=True, no_cfunc_wrapper=True)
def components(check, stab):
    size = len(check[2]) - 1
    labels = np.full(size, -1, np.int32)
    neighbors = np.full(size, -1, np.int32)
    order = np.empty(size, np.uint32)
    offsets = np.empty(size + 1, np.int64)
    start = end = groups = 0
    for root in range(size):
        if labels[root] >= 0:
            continue
        offsets[groups] = start
        labels[root] = groups
        order[end] = root
        end += 1
        while start < end:
            point = order[start]
            start += 1
            for idx in range(check[2][point], check[2][point + 1]):
                row = check[3][idx]
                for pos in range(check[0][row], check[0][row + 1]):
                    neighbors[check[1][pos]] = point
            for idx in range(stab[2][point], stab[2][point + 1]):
                row = stab[3][idx]
                for pos in range(stab[0][row], stab[0][row + 1]):
                    other = stab[1][pos]
                    if (labels[other] < 0) & (neighbors[other] != point):
                        labels[other] = groups
                        order[end] = other
                        end += 1
        groups += 1
    offsets[groups] = end
    return labels, order, offsets[: groups + 1]


@njit(cache=True, no_cfunc_wrapper=True)
def closed_sheets(ptr, bits, labels):
    previous = np.full(len(labels), -1, np.int64)
    for row in range(len(ptr) - 1):
        odd = 0
        for pos in range(ptr[row], ptr[row + 1]):
            label = labels[bits[pos]]
            if previous[label] == row:
                previous[label] = -1
                odd -= 1
            else:
                previous[label] = row
                odd += 1
        if odd:
            return False
    return True


def partition(check, stab):
    labels, order, offsets = components(check, stab)
    if not closed_sheets(*stab[:2], labels):
        return None
    if len(offsets) < 3 or (len(offsets) - 1) ** 2 > 4_000_000:
        return None
    groups = [order[begin:end] for begin, end in zip(offsets, offsets[1:])]
    return labels, groups


@njit(cache=True, no_cfunc_wrapper=True)
def intersections(left, right, height, width):
    pairing = np.zeros((height, width), np.uint8)
    for site in range(len(left)):
        pairing[left[site], right[site]] ^= 1
    return pairing


def families(pairing, groups):
    lookup = {}
    claimed = 0
    for row, sites in zip(np.packbits(pairing, axis=1), groups):
        key = int.from_bytes(row.tobytes(), "little")
        if key not in lookup:
            if not key or claimed & key:
                return []
            claimed |= key
            lookup[key] = []
        lookup[key].append(sites)
    return list(lookup.values())


@njit(cache=True, no_cfunc_wrapper=True)
def encode(size, rows, distance, offsets, sites):
    count = len(offsets) - 1
    dimension = count // distance
    buf = np.empty(40 * size + 128, np.uint8)
    pos = put(buf, 0, size)
    pos = put(buf, pos, rows)
    for _ in range(5):
        pos = put(buf, pos, 0)
    for stage in range(2):
        stride = 1 if stage else distance
        pos = put(buf, pos, count // stride)
        for index in range(0, count, stride):
            if stage:
                pos = put(buf, pos, index // distance + 1)
            pos = put(buf, pos, offsets[index + 1] - offsets[index])
            for slot in range(offsets[index], offsets[index + 1]):
                pos = put(buf, pos, sites[slot])
    pos = put(buf, pos, 0)
    end = put(buf, pos, 0)
    pos = put(buf, end, 1)
    pos = put(buf, pos, distance - 1)
    pos = put(buf, pos, 0x14)
    for index in range(dimension):
        pos = put(buf, pos, 0x20)
        pos = put(buf, pos, distance)
        for slot in range(distance):
            pos = put(buf, pos, rows + index * distance + slot)
    pos = put(buf, pos, 2)
    return end, buf[:pos]


def certificate(size, rows, groups, distance):
    terms = [sites for group in groups for sites in group[:distance]]
    offsets = np.cumsum([0] + list(map(len, terms)), dtype=np.int64)
    end, stream = encode(size, rows, distance, offsets, np.concatenate(terms))
    return b"FDLB\5" + end.to_bytes(4, "little") + stream.tobytes()


def prove(check, stab, ctx):
    if np.dot(check[4], check[4]) > 4_000_000 or np.dot(stab[4], stab[4]) > 4_000_000:
        return False
    first, second = compact(check, stab)
    left = partition(first, second)
    if left is None:
        return False
    right = partition(second, first)
    if right is None:
        return False
    pairing = intersections(left[0], right[0], len(left[1]), len(right[1]))
    sectors = families(pairing, left[1]), families(pairing.T, right[1])
    dimension = len(sectors[0])
    size = len(left[0])
    if not dimension or len(sectors[1]) != dimension or size > 1 << 22:
        return False
    distance = min(len(group) for groups in sectors for group in groups)
    side, support = min(
        ((side, sites) for side, groups in zip("ZX", sectors) for group in groups for sites in group),
        key=lambda item: len(item[1]),
    )
    if distance != len(support):
        return False
    ctx.submit(side, support.tolist())
    order = np.empty(size, np.int64)
    order[np.concatenate([sites for group in sectors[0] for sites in group])] = np.arange(size)
    basis = row_words(check[0], order[check[1]], size)
    rank, index = basis_owned(basis, size)
    other, _ = restricted_rank(stab[0], order[stab[1]], basis, index)
    if size - rank - other != dimension:
        return False
    for side, groups, matrix in zip("XZ", sectors, (check, stab)):
        ctx.proof(side, certificate(size, len(matrix[4]), groups, distance))
    return True


def warmup():
    empty = np.zeros(2, np.int64)
    labels = np.zeros(2, np.int32)
    for index_type in (np.uint16, np.uint32):
        graph = (np.zeros(2, index_type),) * 4
        components(graph, graph)
        closed_sheets(*graph[:2], labels)
    intersections(labels, labels, 1, 1)
    encode(1, 1, 1, empty, np.zeros(2, np.uint32))
