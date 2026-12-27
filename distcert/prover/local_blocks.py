"""Local check spaces for vertex_search. blocks() groups the rows of H into vertices (connected components of rows
that share at least three qubits) and accepts the grouping when every qubit lies on exactly two vertices, so that the
qubits are the edges of a multigraph. light_local() lists for every vertex the lightest nonzero sums of its rows (the
light local words), edge_tables() builds per-vertex bit masks of these words over the vertex's qubits, and
compact_order() computes a greedy qubit order."""

import numpy as np
from numba import njit
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .popcount import popcount
from ..common.bitops import trailing_zeros


@njit(cache=True)
def enumerate_local(packed, extra):
    width = len(packed)
    limit = 1 << width
    values = np.zeros(limit, np.uint64)
    weights = np.zeros(limit, np.int32)
    minimum = 65
    for mask in range(1, limit):
        values[mask] = values[mask & (mask - 1)] ^ packed[trailing_zeros(np.uint64(mask))]
        weights[mask] = popcount(values[mask])
        minimum = min(minimum, weights[mask])
    result = np.empty(40, np.int64)
    if not minimum:
        return result[:0]
    rank = 0
    count = 0
    pivots = np.zeros(width, np.int64)
    for mask in range(1, limit):
        if weights[mask] != minimum:
            continue
        if count == 16:
            return result[:0]
        result[count] = mask
        count += 1
        selector = mask
        while selector:
            index = trailing_zeros(np.uint64(selector))
            if not pivots[index]:
                pivots[index] = selector
                rank += 1
                break
            selector ^= pivots[index]
    if rank < width:
        return result[:0]
    if extra and count == 16:
        for mask in range(1, limit):
            if minimum < weights[mask] and 3 * weights[mask] <= 4 * minimum:
                result[count] = mask
                count += 1
                if count == 40:
                    break
    return result[:count]


def blocks(matrix):
    sparse = csr_matrix(matrix)
    graph = sparse @ sparse.T
    count, labels = connected_components(graph >= 3, directed=False)
    if count < 2 or count > 64:
        return
    sizes = np.bincount(labels)
    if sizes.min() < 3 or sizes.max() > 10:
        return
    group = csr_matrix((np.ones(len(matrix), np.uint8), (labels, np.arange(len(matrix)))))
    incidence = (group @ sparse).toarray().astype(bool)
    if not np.all(incidence.sum(0) == 2) or incidence.sum(1).max() > 64:
        return
    return [np.flatnonzero(labels == vertex) for vertex in range(count)], incidence


@njit(cache=True)
def local_words(matrix, order, starts, extra_rows):
    capacity = 40 * (len(starts) - 1)
    refs = np.zeros((capacity, 11), np.int32)
    identifiers = np.empty(capacity, np.int32)
    supports = np.zeros((capacity, matrix.shape[1]), np.uint8)
    end = np.zeros_like(starts)
    bits = np.empty(64, np.int32)
    total = 0
    added = 0
    for vertex in range(len(starts) - 1):
        group = order[starts[vertex] : starts[vertex + 1]]
        packed = np.zeros(len(group), np.uint64)
        size = 0
        for bit in range(matrix.shape[1]):
            used = False
            for idx in range(len(group)):
                if matrix[group[idx], bit]:
                    used = True
                    packed[idx] |= np.uint64(1) << np.uint64(size)
            if used:
                bits[size] = bit
                size += 1
        selectors = enumerate_local(packed, extra_rows)
        if not len(selectors):
            return refs[:0], identifiers[:0], supports[:0], end
        for mask in selectors:
            word = np.uint64(0)
            count = 0
            for idx in range(len(group)):
                if mask & (1 << idx):
                    count += 1
                    refs[added, count] = group[idx]
                    word ^= packed[idx]
            if count == 1:
                identifiers[total] = refs[added, 1]
            else:
                identifiers[total] = len(matrix) + added
                refs[added, 0] = count
                added += 1
            while word:
                supports[total, bits[trailing_zeros(word)]] = 1
                word &= word - np.uint64(1)
            total += 1
        end[vertex + 1] = total
    return refs[:added], identifiers[:total], supports[:total], end


def light_local(matrix, groups, extra_rows=True):
    starts = np.cumsum([0] + list(map(len, groups)), dtype=np.int64)
    result = local_words(np.ascontiguousarray(matrix), np.concatenate(groups).astype(np.int64), starts, extra_rows)
    refs, identifiers, supports, end = result
    if not len(identifiers):
        return
    return refs, identifiers, supports, end


@njit(cache=True)
def reference_offsets(refs, initial):
    offsets = np.arange(initial + len(refs) + 1, dtype=np.int32)
    values = np.arange(initial + 10 * len(refs), dtype=np.int32)
    used = initial
    for row in range(len(refs)):
        for pos in range(1, refs[row, 0] + 1):
            values[used] = refs[row, pos]
            used += 1
        offsets[initial + row + 1] = used
    return offsets, values[:used]


def tables(layout, incidence, priority):
    refs, identifiers, spaces, starts = layout
    return edge_tables(np.ascontiguousarray(incidence), priority.astype(np.int64), starts, identifiers, spaces)


@njit(cache=True)
def edge_tables(incidence, priority, starts, identifiers, spaces):
    count, length = incidence.shape
    width = np.diff(starts).max()
    side = np.zeros((length, 2), np.int32)
    assigned = np.zeros(length, np.int32)
    column = np.zeros((length, 2), np.uint64)
    edge = np.zeros_like(column)
    masks = np.zeros((count, width), np.uint64)
    ids = np.zeros((count, width), np.int32)
    bits = np.zeros((count, 64), np.int32)
    other = np.zeros_like(bits)
    remote = np.zeros_like(bits, np.uint64)
    available = np.zeros(count, np.uint64)
    for vertex in range(count):
        size = 0
        for bit in priority:
            if not incidence[vertex, bit]:
                continue
            slot = assigned[bit]
            flag = np.uint64(1) << np.uint64(size)
            bits[vertex, size] = bit
            side[bit, slot] = vertex
            assigned[bit] += 1
            available[vertex] |= flag
            edge[bit, slot] = flag
            size += 1
            for index in range(starts[vertex], starts[vertex + 1]):
                if spaces[index, bit]:
                    row = index - starts[vertex]
                    masks[vertex, row] |= flag
                    column[bit, slot] |= np.uint64(1) << np.uint64(row)
                    ids[vertex, row] = identifiers[index]
    for vertex in range(count):
        for pos in range(64):
            bit = bits[vertex, pos]
            slot = int(side[bit, 0] == vertex)
            other[vertex, pos] = side[bit, slot]
            remote[vertex, pos] = column[bit, slot]
    return (side, column, edge), (masks, ids, bits, other, remote), available


@njit(cache=True)
def compact_order(columns, rows, weights):
    left = weights.copy()
    price = 1.0 / (np.arange(65) + 0.01)
    order = np.empty(len(columns) - 1, np.int32)
    available = np.ones(len(order), np.uint8)
    for step in range(len(order)):
        best = -1.0
        selected = 0
        for bit in range(len(order)):
            if not available[bit]:
                continue
            score = 0.0
            for pos in range(columns[bit], columns[bit + 1]):
                score += price[left[rows[pos]]]
            if score > best:
                selected = bit
                best = score
        for pos in range(columns[selected], columns[selected + 1]):
            left[rows[pos]] -= 1
        available[selected] = 0
        order[step] = selected
    return order
