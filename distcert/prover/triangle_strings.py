"""Logical strings for triangle. generate() layers the check graph of strings.pair_edges by distance from the boundary
and draws `count` strings, each made of shortest paths from a central qubit to the boundary; after each string the
cost of its qubits is multiplied by `rate`, so that later strings use other qubits."""

import numpy as np
from numba import njit
from .strings import pair_edges


@njit(cache=True)
def generate(rows, cols, count, rate):
    ptr, edges = pair_edges(rows, cols)
    root = len(rows)
    size = len(cols)
    output = np.zeros((count, size), np.uint8)
    dist = np.full(root + 1, root + 1, np.int32)
    dist[root] = 0
    queue = np.empty(root + 1, np.int32)
    queue[0] = root
    stop = 1
    for pos in range(root + 1):
        if pos >= stop:
            return output[:0]
        row = queue[pos]
        for slot in range(ptr[row], ptr[row + 1]):
            other = edges[slot, 0]
            if dist[other] > dist[row] + 1:
                dist[other] = dist[row] + 1
                queue[stop] = other
                stop += 1
    degree = np.zeros(root, np.int32)
    back = np.empty((root, 8, 3), np.int32)
    for site in range(root + 1):
        for slot in range(ptr[site], ptr[site + 1]):
            dest = edges[slot, 0]
            if dest < root and dist[dest] == dist[site] + 1 and degree[dest] < 8:
                edge = degree[dest]
                back[dest, edge, 0] = site
                back[dest, edge, 1] = edges[slot, 1]
                back[dest, edge, 2] = edges[slot, 2]
                degree[dest] += 1
    if degree.min() == 0:
        return output[:0]
    length = np.ones(size, np.int32)
    for point in range(size):
        for row in cols[point]:
            if row >= 0:
                length[point] += dist[row] * 2
    centers = np.flatnonzero(length == length.min())
    cost = np.ones(size)
    value = np.zeros(root + 1)
    choose = np.zeros(root, np.int32)
    for index in range(count):
        for pos in range(1, stop):
            row = queue[pos]
            best = 1.0e100
            for slot in range(degree[row]):
                price = value[back[row, slot, 0]] + cost[back[row, slot, 1]] + cost[back[row, slot, 2]]
                if price < best:
                    best = price
                    choose[row] = slot
            value[row] = best
        best = 1.0e100
        center = -1
        for point in centers:
            price = cost[point]
            for row in cols[point]:
                if row >= 0:
                    price += value[row]
            if price < best:
                best, center = price, point
        if center < 0:
            return output[:0]
        mask = output[index]
        mask[center] = 1
        for row in cols[center]:
            while 0 <= row < root:
                slot = choose[row]
                mask[back[row, slot, 1]] ^= 1
                mask[back[row, slot, 2]] ^= 1
                row = back[row, slot, 0]
        for point in range(size):
            if mask[point]:
                cost[point] *= rate
    return output
