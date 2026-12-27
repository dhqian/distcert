"""Fast automorphism search for codes in which H and G both have n/2 rows of weight 6 and every qubit lies on three
rows of each, used by the runner before deg3_w6. paint() spreads hash colours from a single root qubit over seven
rounds of refinement, and find() keeps the permutations read off by align() between the colourings from qubit 0 and
from another root that preserve the rows of H and G. It returns them with their orbit labels, or None."""

import numpy as np
from numba import njit
from .refine_automorphisms import mix, preserves
from .front.sparse.symmetry import orbit_generators


@njit(cache=True)
def paint(rows, columns, dual, links, root):
    size = len(columns) // 3
    colors = np.zeros(size, np.uint64)
    colors[root] = np.uint64(1)
    left = np.empty(size // 2, np.uint64)
    right = np.empty_like(left)
    for step in range(7):
        for row in range(size // 2):
            first = np.uint64(0)
            second = np.uint64(0)
            for slot in range(6):
                first += colors[rows[6 * row + slot]]
                second += colors[dual[6 * row + slot]]
            left[row] = mix(first)
            right[row] = mix(second * np.uint64(113))
        for bit in range(size):
            total = colors[bit] * np.uint64(17)
            for slot in range(3):
                total += left[columns[3 * bit + slot]] + right[links[3 * bit + slot]]
            colors[bit] = mix(total)
    return colors


@njit(cache=True)
def align(source, dest, slots):
    size = len(source)
    result = np.arange(size)
    if not len(slots):
        width = 4
        while width < 3 * size:
            width *= 2
        slots = np.full(width, -1, np.int32)
        for bit in range(size):
            if not source[bit]:
                continue
            index = np.int64(source[bit]) & (width - 1)
            while slots[index] != -1:
                if source[slots[index]] == source[bit]:
                    return result[:0], slots
                index = (index + 1) & (width - 1)
            slots[index] = bit
    used = np.zeros(size, np.uint8)
    for bit in range(size):
        if dest[bit]:
            index = np.int64(dest[bit]) & (len(slots) - 1)
            while slots[index] != -1 and source[slots[index]] != dest[bit]:
                index = (index + 1) & (len(slots) - 1)
            origin = slots[index]
            if origin == -1:
                return result[:0], slots
            result[origin] = bit
            if not source[bit]:
                result[bit] = origin
    for bit in result:
        if used[bit]:
            return result[:0], slots
        used[bit] = 1
    return result, slots


def warmup():
    rows = np.tile(np.arange(6), 3)
    cols = np.tile(np.arange(3), 6)
    source = paint(rows, cols, rows, cols, 0)
    align(source, source, np.empty(0, np.int32))


def find(check, stab):
    graph = check[1], check[3], stab[1], stab[3]
    source = paint(*graph, 0)
    identity, slots = align(source, source, np.empty(0, np.int32))
    if not len(identity):
        return None
    labels = identity
    syms = []
    signatures = {int(source[0])}
    count = len(identity)
    for root in range(1, min(22, len(labels))):
        if labels[0] == labels[root]:
            continue
        dest = paint(*graph, root)
        if source[0] != dest[root]:
            signatures.add(int(dest[root]))
            if len(signatures) > 4:
                return None
            if count == len(signatures):
                return syms, labels
            continue
        perm, _ = align(source, dest, slots)
        if len(perm) and perm[0] == root and preserves(perm, check) and preserves(perm, stab):
            syms.append(perm)
            _, labels = orbit_generators(np.stack(syms))
            count = np.count_nonzero(np.bincount(labels))
            if count == len(signatures):
                return syms, labels
    return None
