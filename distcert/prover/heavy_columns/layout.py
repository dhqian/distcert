"""Setup of the heavy_columns search. prepare() computes the symmetries and orbits with igraph unless they are given, a
priority order that takes the orbit groups in turn, favouring qubits in rows with few remaining qubits (and, when all
column weights are at least 5, qubits of large column weight), the split into stages, the isomorphisms between
consecutive components (pair_components), the pair extra checks of rows that share a qubit, the layout-5 header and
the root SPLIT_SYM record."""

import igraph as ig
import numpy as np
from numba import njit
from ..front.header_fast import body


def encode(values):
    data = bytearray()
    for value in values:
        value = int(value)
        while value >= 128:
            data.append(128 | (value & 127))
            value >>= 7
        data.append(value)
    return data


def header(order, rows, symmetries, pairs):
    ptr = np.arange(len(pairs) + 1, dtype=np.int64) * 2
    indices = pairs[:, 1:].astype(np.int64).ravel()
    perms = np.asarray(symmetries, np.int64).reshape(len(symmetries), len(order))
    payload = body(len(order), rows, order.astype(np.int64), ptr, indices, perms).tobytes() + bytes(6)
    return b"FDLB\x05" + len(payload).to_bytes(4, "little") + payload


def orbits(check, stabilizer):
    size = check.shape[1]
    colors = [0] * size + [1] * len(check) + [2] * len(stabilizer)
    edges = []
    for matrix, offset in ((check, size), (stabilizer, size + len(check))):
        rows, bits = np.nonzero(matrix)
        edges.extend(zip(bits.tolist(), (rows + offset).tolist()))
    graph = ig.Graph(n=len(colors), edges=edges)
    gens = [perm[:size] for perm in graph.automorphism_group(color=colors)[:256]]
    groups = ig.Graph(n=size, edges=[(src, dst) for gen in gens for src, dst in enumerate(gen) if src != dst])
    return gens, list(groups.connected_components())


@njit(cache=True)
def adjacency(matrix):
    sizes = np.zeros(len(matrix), np.int32)
    width = 0
    for row in range(len(matrix)):
        for col in range(matrix.shape[1]):
            sizes[row] += matrix[row, col]
        width = max(width, sizes[row])
    result = np.full((len(matrix), width + 1), -1, np.int32)
    for row in range(len(matrix)):
        result[row, 0] = sizes[row]
        idx = 1
        for col in range(matrix.shape[1]):
            if matrix[row, col]:
                result[row, idx] = col
                idx += 1
    return result


@njit(cache=True)
def pair_labels(cols, count):
    labels = np.zeros((count, count), np.int32)
    pairs = np.empty((64 * count, 3), np.int32)
    num = 0
    for bit in range(len(cols)):
        for idx in range(1, cols[bit, 0] + 1):
            left = cols[bit, idx]
            for pos in range(1, idx):
                right = cols[bit, pos]
                if not labels[left, right] and num < len(pairs):
                    labels[left, right] = labels[right, left] = count + num
                    pairs[num, 0] = 2
                    pairs[num, 1] = left
                    pairs[num, 2] = right
                    num += 1
    return labels, pairs[:num]


@njit(cache=True)
def peel(cols, rows, grouping, owner, count, prefer_degree):
    live = rows[:, 0].copy()
    scores = np.zeros(len(cols))
    for bit in range(len(cols)):
        for idx in range(1, cols[bit, 0] + 1):
            scores[bit] += 1.0 / live[cols[bit, idx]]
        scores[bit] += prefer_degree * cols[bit, 0]
    used = np.zeros(count, np.bool_)
    order = np.empty(len(cols), np.int32)
    starts = np.empty(count + 1, np.int32)
    cursor = 0
    for step in range(count):
        best = -1e20
        winner = 0
        for bit in range(len(cols)):
            if not used[owner[bit]] and scores[bit] > best:
                best = scores[bit]
                winner = bit
        group = owner[winner]
        used[group] = True
        starts[step] = cursor
        order[cursor] = winner
        cursor += 1
        for pos in range(1, grouping[group, 0] + 1):
            bit = grouping[group, pos]
            if bit != winner:
                order[cursor] = bit
                cursor += 1
            for idx in range(1, cols[bit, 0] + 1):
                row = cols[bit, idx]
                live[row] -= 1
                if live[row] > 0:
                    diff = 1.0 / (live[row] * (live[row] + 1))
                    for val in range(1, rows[row, 0] + 1):
                        scores[rows[row, val]] += diff
    starts[count] = cursor
    return order, starts


def plan(matrix, groups, reverse=False):
    rows, cols = adjacency(matrix), adjacency(matrix.T.copy())
    degree = cols[:, 0]
    grouping = np.zeros((len(groups), 1 + max(map(len, groups))), np.int32)
    owner = np.empty(len(degree), np.int32)
    for idx, group in enumerate(groups):
        grouping[idx, 0] = len(group)
        grouping[idx, 1 : 1 + len(group)] = group
        owner[group] = idx
    prefer_degree = 100.0 if degree.min() >= 5 else 0.06
    order, starts = peel(cols, rows, grouping, owner, len(groups), prefer_degree)
    if len(groups) == 2 and len(degree) <= 256 and len(matrix) < 256 and np.all(degree == 5):

        def energy(root):
            support = matrix[:, root].astype(np.int64) @ matrix
            demand = (matrix @ support) @ matrix
            return demand @ demand

        reverse ^= energy(order[0]) > energy(order[starts[1]])
    if reverse:
        order = np.concatenate([order[left:right] for left, right in zip(starts[:-1], starts[1:])][::-1])
        starts = len(order) - starts[::-1]
    blocks = [(order, starts[:-1])]
    if degree.min() < degree.max() and degree.min() >= 5:
        cut = int((degree == degree.max()).sum())
        low = order[cut:]
        indices = np.nonzero(matrix[:, low])
        graph = ig.Graph(
            n=len(matrix) + len(low), edges=list(zip(indices[0].tolist(), (indices[1] + len(matrix)).tolist()))
        )
        ids = np.asarray(graph.connected_components().membership[len(matrix) :])
        component = np.full(len(degree), -1, np.int32)
        component[low] = ids
        if len(np.unique(ids)) > 1 and all(
            len(group) == 1 or (component[group] == component[group[0]]).all() for group in groups
        ):
            blocks = []
            for label in np.unique(ids):
                mask = ids == label
                subset = low[mask]
                roots = np.flatnonzero(np.isin(subset, order[starts[:-1]]))
                if len(roots):
                    blocks.append((subset, roots))
            order = np.concatenate([order[:cut], *(subset for subset, roots in blocks)])
            blocks.insert(0, (order, starts[starts < cut]))
    return order, blocks, cols


@njit(cache=True)
def masks(rows, size, width):
    bits = np.zeros((len(rows), width), np.uint64)
    neighborhood = np.zeros((2 * size, width), np.uint64)
    for row in range(len(rows)):
        for idx in range(1, rows[row, 0] + 1):
            bit = rows[row, idx]
            bits[row, bit // 64] |= np.uint64(1) << np.uint64(bit % 64)
        for idx in range(1, rows[row, 0] + 1):
            bit = rows[row, idx]
            for chunk in range(width):
                neighborhood[size + bit, chunk] |= neighborhood[bit, chunk] & bits[row, chunk]
                neighborhood[bit, chunk] |= bits[row, chunk]
    for bit in range(size):
        neighborhood[size + bit, bit // 64] |= np.uint64(1) << np.uint64(bit % 64)
    return bits, neighborhood


class Stages(list):
    def __init__(self):
        super().__init__()
        self.copies = {}


def pair_components(matrix, order, blocks, labels, stages):
    for idx in range(1, len(blocks) - 1):
        left, roots = blocks[idx]
        right, targets = blocks[idx + 1]
        if idx - 1 in stages.copies or len(stages.copies) >= 8:
            continue
        if len(left) != len(right) or len(roots) != len(left) or len(targets) != len(right):
            continue
        first = np.flatnonzero(matrix[:, left].any(axis=1))
        second = np.flatnonzero(matrix[:, right].any(axis=1))
        if len(first) != len(second) or len(first) == 0 or len(np.intersect1d(first, second)):
            continue
        source = matrix[np.ix_(first, left)]
        dest = matrix[np.ix_(second, right)]
        origin = ig.Graph.Biadjacency(source.tolist())
        image = ig.Graph.Biadjacency(dest.tolist())
        ok, mapping, _ = origin.isomorphic_bliss(
            image, color1=origin.vs["type"], color2=image.vs["type"], return_mapping_12=True
        )
        if not ok:
            continue
        moved = right[np.asarray(mapping[len(first) :]) - len(first)]
        mapped_rows = second[mapping[: len(first)]]
        if not np.array_equal(source, matrix[np.ix_(mapped_rows, moved)]):
            continue
        old = labels[np.ix_(first, first)]
        new = labels[np.ix_(mapped_rows, mapped_rows)]
        active = (old > 0) & ((source.astype(np.int32) @ source.T) > 0)
        if np.any(active & (new == 0)):
            continue
        row_map = np.full(65 * len(matrix) + 1, -1, np.int32)
        row_map[old[active]] = new[active]
        row_map[first] = mapped_rows
        bit_map = np.full(len(order), -1, np.int32)
        bit_map[left] = moved
        slots = np.flatnonzero(np.isin(order, right))
        if not np.array_equal(order[slots], right):
            continue
        order[slots] = moved
        blocks[idx + 1] = moved, targets
        stages.copies[idx] = (row_map, bit_map)


def prepare(check, stab, reverse=False, partition=None):
    gens, groups = orbits(check, stab) if partition is None else partition
    order, blocks, cols = plan(check, groups, reverse)
    labels, pairs = pair_labels(cols, len(check))
    incidence = cols[:, 0].astype(np.int64)
    single = (incidence * (incidence - 1)).sum() == 2 * len(pairs)
    stages = Stages()
    pair_components(check, order, blocks, labels, stages)
    top = order[stab[:, order].argmax(axis=1)] if len(stab) else np.empty(0, np.int32)
    weight = stab.sum(axis=1).astype(np.int32)
    for subset, roots in blocks:
        matrix = np.ascontiguousarray(check[:, subset])
        rows, columns = adjacency(matrix), adjacency(matrix.T.copy())
        gcols = adjacency(np.ascontiguousarray(stab[:, subset].T))
        width = 4 if single and len(subset) <= 256 else max(8, (len(subset) + 63) // 64)
        if len(subset) <= 192:
            width = 3
        bits, neighborhood = masks(rows, len(subset), width)
        lookup = np.full(check.shape[1], len(subset), np.int32)
        lookup[subset] = np.arange(len(subset), dtype=np.int32)
        stages.append(
            (
                np.ascontiguousarray(roots, dtype=np.int32),
                np.ascontiguousarray(subset),
                rows,
                columns,
                gcols,
                lookup[top],
                weight,
                labels,
                bits,
                neighborhood,
            )
        )
    return header(order, len(check), gens, pairs), bytes([0x13]) + encode([len(gens), *range(len(gens))]), stages
