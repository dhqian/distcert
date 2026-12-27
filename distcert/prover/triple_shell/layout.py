"""Setup of the triple-shell search. prepare() builds the incidence tables, the Tanner-graph automorphisms (igraph), a
priority order that takes the orbits one at a time, preferring orbits whose qubits lie in rows with few remaining
qubits, the pair extra checks of rows that share a qubit, counts of short paths between rows, the halo checks, the
layout-5 header and the root SPLIT_SYM record, and decides whether even- or odd-weight rounding applies."""

import igraph
import numpy as np
from numba import njit
from .halo import make_halos


def var(number):
    number = int(number)
    if number < 128:
        return bytes((number,))
    return bytes((128 | (number & 127),)) + var(number >> 7)


@njit(cache=True)
def encode(seq):
    data = np.empty(len(seq) * 5, np.uint8)
    pos = 0
    for element in seq:
        number = int(element)
        while number >= 128:
            data[pos] = number | 128
            number >>= 7
            pos += 1
        data[pos] = number
        pos += 1
    return data[:pos]


def series(seq):
    return encode(np.ascontiguousarray(seq, dtype=np.int32).ravel()).tobytes()


def basis(matrix):
    pivots = {}
    for bits in np.packbits(matrix, axis=1, bitorder="little"):
        value = reduce_vector(pivots, int.from_bytes(bits, "little"))
        if value:
            pivots[value.bit_length()] = value
    return pivots


def reduce_vector(pivots, value):
    while value:
        row = pivots.get(value.bit_length())
        if not row:
            break
        value ^= row
    return value


@njit(cache=True)
def sparse(matrix):
    height, width = matrix.shape
    row_degrees = np.zeros(height, np.int32)
    col_degrees = np.zeros(width, np.int32)
    for row in range(height):
        for col in range(width):
            if matrix[row, col]:
                row_degrees[row] += 1
                col_degrees[col] += 1
    rows = np.full((height, row_degrees.max() + 1), -1, np.int32)
    cols = np.full((width, col_degrees.max() + 1), -1, np.int32)
    edges = np.empty((row_degrees.sum(), 2), np.int32)
    col_degrees[:] = 0
    pos = 0
    for row in range(height):
        start = pos
        for col in range(width):
            if matrix[row, col]:
                edges[pos, 0] = col
                edges[pos, 1] = width + row
                rows[row, pos - start] = col
                cols[col, col_degrees[col]] = row
                col_degrees[col] += 1
                pos += 1
    return rows, cols, row_degrees, col_degrees, edges


def automorphisms(width, height, count, edges, stabilizers):
    links = np.vstack((edges, stabilizers + np.array([0, height], np.int32)))
    graph = igraph.Graph(width + height + count, links.tolist())
    gens = graph.automorphism_group(color=[0] * width + [1] * height + [2] * count)
    gens = [perm[:width] for perm in gens[:256]]
    orbits = igraph.Graph(
        width, [(src, dst) for perm in gens for src, dst in enumerate(perm) if src != dst]
    ).connected_components()
    return np.array(gens, np.int32), np.array(orbits.membership, np.int32)


@njit(cache=True)
def order_orbits(part, cols, degrees):
    width = len(part)
    count = part.max() + 1
    reps = np.empty(count, np.int32)
    used = np.zeros(count, np.uint8)
    order = np.empty(width, np.int32)
    ends = np.empty(width, np.int32)
    for col in range(width - 1, -1, -1):
        reps[part[col]] = col
    remain = degrees.copy()
    pos = 0
    for step in range(count):
        best = -1.0
        selected = -1
        for index in range(count):
            if used[index]:
                continue
            score = 0.0
            for row in cols[reps[index]]:
                if row < 0:
                    break
                score += 1.0 / remain[row] ** 2
            if score > best:
                selected, best = index, score
        used[selected] = 1
        start = pos
        for col in range(width):
            if part[col] == selected:
                order[pos] = col
                pos += 1
                for row in cols[col]:
                    if row < 0:
                        break
                    remain[row] -= 1
        ends[start] = pos
    return order, ends


@njit(cache=True)
def sort_rows(rows, rank):
    for row in range(len(rows)):
        for pos in range(1, rows.shape[1]):
            col = rows[row, pos]
            if col < 0:
                break
            cur = pos
            while cur > 0 and rank[rows[row, cur - 1]] > rank[col]:
                rows[row, cur] = rows[row, cur - 1]
                cur -= 1
            rows[row, cur] = col


@njit(cache=True)
def intersections(cols, height):
    cross = np.full((height, height), -1, np.int32)
    labels = np.zeros((height, height), np.int32)
    pairs = np.empty((height * 64, 3), np.int32)
    neighbors = np.zeros((height, 8), np.uint64)
    size = 0
    simple = height <= 512
    for col in range(len(cols)):
        for slot in range(cols.shape[1]):
            row = cols[col, slot]
            if row < 0:
                break
            for other in cols[col, slot + 1 :]:
                if other < 0:
                    break
                if cross[row, other] != -1:
                    simple = False
                    cross[row, other] = cross[other, row] = -2
                else:
                    cross[row, other] = cross[other, row] = col
    for row in range(height):
        for other in range(row):
            if cross[row, other] < 0:
                continue
            if size >= len(pairs):
                simple = False
                break
            pairs[size, 0] = 2
            pairs[size, 1] = row
            pairs[size, 2] = other
            labels[row, other] = labels[other, row] = height + size
            if simple:
                neighbors[row, other >> 6] |= np.uint64(1) << np.uint64(other & 63)
                neighbors[other, row >> 6] |= np.uint64(1) << np.uint64(row & 63)
            size += 1
    return cross, labels, pairs[:size], neighbors, simple


@njit(cache=True)
def walks(rows, cols, height):
    paths = np.zeros((height, height), np.int32)
    for row in range(height):
        for first in rows[row]:
            if first < 0:
                break
            for middle in cols[first]:
                if middle < 0:
                    break
                if middle == row:
                    continue
                for second in rows[middle]:
                    if second < 0:
                        break
                    if first == second:
                        continue
                    for target in cols[second]:
                        if target < 0:
                            break
                        if target != middle:
                            paths[row, target] += 1
    return paths


def prepare(checks, stabilizers, options):
    height, width = checks.shape
    rows, cols, lens, weights, edges = sparse(checks)
    grows, gcols, glens, _, gedges = sparse(stabilizers)
    gens, part = automorphisms(width, height, len(stabilizers), edges, gedges)
    order, ends = order_orbits(part, cols, lens)
    rank = order.argsort().astype(np.int32)
    sort_rows(rows, rank)
    sort_rows(grows, rank)
    cross, labels, pairs, neighbors, simple = intersections(cols, height)
    path = walks(rows, cols, height)
    active = bool(
        options[17]
        and simple
        and width <= 18 * 64
        and weights.min() == weights.max() == 3
        and lens.min() == lens.max() == 8
    )
    refs, masks, allowed, incidence = make_halos(rows, cols, pairs, active, options[18])
    halo = (
        refs,
        masks,
        np.full(18, ~np.uint64(0)),
        np.empty(18, np.uint64),
        np.empty(18, np.uint64),
        np.empty(height, np.int32),
        np.empty(6, np.int32),
        np.empty(height, np.int32),
        np.empty(48, np.int32),
        incidence,
        allowed,
    )
    head = (
        var(width) + var(height) + b"\x01" + series(order) + var(len(pairs) + len(refs)) + series(pairs) + series(refs)
    )
    head += var(len(gens)) + series(gens) + bytes(6)
    header = b"FDLB\x05" + len(head).to_bytes(4, "little") + head
    root = b"\x13" + var(len(gens)) + series(range(len(gens)))
    if np.all(weights % 2):
        even = True
        odd = False
    else:
        span = basis(checks)
        even = not reduce_vector(span, (1 << width) - 1)
        odd = not even and not np.any(glens % 2) and width - len(span) - len(basis(stabilizers)) == 1
    return (
        (rows, cols, lens, grows, gcols, glens, order, ends, cross, labels, neighbors, path, simple, options, halo),
        header,
        root,
        even,
        odd,
    )
