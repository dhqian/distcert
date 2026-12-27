"""Isomorphisms between connected components of the Tanner graph, found with bliss through igraph. align() looks at
the components formed by the qubits after the heaviest columns in the search order and returns, for each component
isomorphic to the first one, the maps of check indices (rows and pair extra checks) and of qubits with which stepped
translates the records of the first component."""

import numpy as np
import igraph as ig
from . import prepare as prep


def local_graph(columns, positions):
    ranks = np.arange(columns.shape[1] - 1)
    valid = ranks < columns[positions, :1]
    entries = columns[positions, 1:][valid]
    rows, slots = np.unique(entries, return_inverse=True)
    matrix = np.zeros((len(rows), len(positions)), np.uint8)
    matrix[slots, np.nonzero(valid)[0]] = 1
    graph = ig.Graph.Biadjacency(matrix.tolist())
    colors = [0] * len(rows) + [2] + [1] * (len(positions) - 1)
    return graph, colors, rows, matrix


def align(checks, columns, order, roots, pairs):
    weights = columns[order, 0]
    cuts = roots[weights[roots] < weights[0]]
    if not len(cuts):
        return {}
    start = int(cuts[0])
    if not np.ptp(weights[start:]):
        return {}
    ids, _, _, masks, _ = prep.components(prep.relabel(checks, order.argsort().astype(np.int32)), columns[order], start)
    if masks.shape[1] != 3 or not 1 <= ids.max() <= 12:
        return {}
    owner = np.searchsorted(roots, np.arange(len(order)), side="right") - 1
    if np.any(ids != ids[roots[owner]]):
        return {}
    source = np.flatnonzero(ids == 0)
    ref, colors, rows, matrix = local_graph(columns, order[source])
    copies = {}
    for comp in range(1, ids.max() + 1):
        dest = np.flatnonzero(ids == comp)
        if len(dest) != len(source):
            continue
        graph, shade, active, other = local_graph(columns, order[dest])
        if len(active) != len(rows):
            continue
        ok, mapping, _ = ref.isomorphic_bliss(graph, color1=colors, color2=shade, return_mapping_12=True)
        if not ok:
            continue
        matched = np.asarray(mapping[: len(rows)])
        moved = np.asarray(mapping[len(rows) :]) - len(rows)
        if moved[0] != 0 or not np.array_equal(matrix, other[np.ix_(matched, moved)]):
            continue
        blocks = owner[dest[moved]]
        if not np.array_equal(blocks[:, None] == blocks[None, :], owner[dest, None] == owner[dest][None, :]):
            continue
        mapped = active[matched]
        old = pairs[np.ix_(rows, rows)]
        new = pairs[np.ix_(mapped, mapped)]
        valid = (old >= 0) & (new >= 0)
        tags = np.full(65 * len(checks), -1, np.int32)
        tags[rows] = mapped
        tags[old[valid]] = new[valid]
        order[dest] = order[dest[moved]]
        bitmap = np.full(len(order), -1, np.int32)
        bitmap[order[source]] = order[dest]
        copies[int(dest[0])] = (tags, bitmap)
    return copies
