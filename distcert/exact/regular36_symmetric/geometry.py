"""Symmetry data, qubit orders and certificate headers for the regular36_symmetric search.

geometry computes generators of the Tanner-graph automorphism group, an isomorphism that exchanges checks and
stabilizers, the qubit orbits and a canonical labelling. arrange orders the qubits by breadth-first distance from the
first orbit representative, and header writes a layout-5 certificate header with extra checks and symmetries.
"""

import igraph as ig
import numpy as np
from numba import njit
from ..binary import row_ints as packed


def encode(values):
    body = bytearray()
    for number in values:
        value = int(number)
        while value >= 128:
            body.append((value & 127) | 128)
            value >>= 7
        body.append(value)
    return bytes(body)


def header(order, height, generators, extras):
    data = [len(order), height, 1, *order, len(extras)]
    for source in extras:
        data.extend([len(source), *source])
    data.append(len(generators))
    for perm in generators:
        data.extend(perm)
    body = encode(data) + bytes(6)
    return b"FDLB\x05" + len(body).to_bytes(4, "little") + body


def geometry(checks, stabs, canonical=True, board=None):
    size = checks.shape[1]
    height = len(checks)
    if board is None:
        rows, cols = np.nonzero(np.vstack((checks, stabs)))
    else:
        rows = np.repeat(np.arange(height + len(stabs)), 6)
        cols = np.concatenate((board[0].ravel(), board[2].ravel()))
    graph = ig.Graph(size + height + len(stabs), list(zip(cols.tolist(), (rows + size).tolist())))
    colors = [0] * size + [1] * height + [2] * len(stabs)
    generators = []
    for perm in graph.automorphism_group(color=colors):
        if not all(idx == image for idx, image in enumerate(perm[:size])):
            generators.append(perm[:size])
        if len(generators) >= 256:
            break
    dual = None
    if height == len(stabs):
        flipped = [0] * size + [2] * height + [1] * height
        match, image, _ = graph.isomorphic_bliss(graph, color1=colors, color2=flipped, return_mapping_12=True)
        if match:
            dual = image[:size]
    if canonical:
        labels = np.asarray(graph.canonical_permutation(color=colors))
    else:
        labels = np.arange(graph.vcount())
    colrank = labels[:size]
    horig = np.argsort(labels[size : size + height])
    gorig = np.argsort(labels[size + height :])
    orbit_graph = ig.Graph(size, [(idx, dest) for perm in generators for idx, dest in enumerate(perm)])
    orbits = sorted(
        (sorted(part, key=colrank.__getitem__) for part in orbit_graph.components()), key=lambda part: colrank[part[0]]
    )
    return generators, dual, orbits, colrank, horig, gorig


def eliminate(basis, vector):
    while vector:
        pivot = vector.bit_length() - 1
        if not basis[pivot]:
            break
        vector ^= basis[pivot]
    return vector


def span(matrix):
    basis = [0] * matrix.shape[1]
    for row in packed(matrix):
        reduced = eliminate(basis, row)
        if reduced:
            basis[reduced.bit_length() - 1] = reduced
    return basis


@njit(cache=True, no_cfunc_wrapper=True)
def breadth(rows, cols, root):
    size = len(cols)
    distance = np.full(size, size, np.int32)
    distance[root] = 0
    queue = np.empty(size, np.int32)
    queue[0] = root
    tail = 1
    for pos in range(size):
        if pos == tail:
            break
        vertex = queue[pos]
        for row in cols[vertex]:
            for nxt in rows[row]:
                if distance[nxt] == size:
                    distance[nxt] = distance[vertex] + 1
                    queue[tail] = nxt
                    tail += 1
    return distance


def incidence(matrix, degree):
    return np.nonzero(matrix)[1].astype(np.int32).reshape(-1, degree)


def arrange(stabs, parts, rank, board=None):
    roots = [part[0] for part in parts]
    if board is None:
        board = (incidence(stabs, 6), incidence(stabs.T, 3))
    distance = breadth(*board[-2:], int(roots[0]))
    distance[roots] = np.arange(-len(parts), 0)
    return np.lexsort((rank, distance))
